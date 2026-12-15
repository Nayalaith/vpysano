"""
Training entry point for vpysano on FLUX.2 Klein.

The model uses the native Diffusers transformer forward with a masked scene
reference followed by a rendered glyph reference.
"""

from datetime import timedelta
import builtins
import logging
import os
import re
import time

import lightning as L
import torch
import torch.distributed as dist
import yaml

from .callbacks import TrainingCallback
from .checkpointing import (
    load_sampler_state,
    load_training_state,
    save_run_config,
)
try:
    # Forward worker tracebacks to the torchrun launcher.
    from torch.distributed.elastic.multiprocessing.errors import record as _elastic_record
except Exception:  # pragma: no cover
    def _elastic_record(fn):
        return fn
from ..data.factory import build_training_dataloader, build_training_dataset
from ..models.model import VpysanoModel


def get_rank():
    try:
        rank = int(os.environ.get("LOCAL_RANK"))
    except Exception:
        rank = 0
    return rank


def get_global_rank():
    return int(os.environ.get("RANK", "0"))


def get_world_size():
    return int(os.environ.get("WORLD_SIZE", "1"))


def configure_rank_zero_output(is_main_process: bool):
    if is_main_process:
        return

    def _rank_silent_print(*args, **kwargs):
        return None

    builtins.print = _rank_silent_print
    logging.getLogger().setLevel(logging.ERROR)
    for logger_name in ("lightning", "pytorch_lightning", "transformers", "diffusers"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


def get_shared_run_name(preferred_name: str | None = None):
    run_name = preferred_name
    if run_name is None and get_global_rank() == 0:
        run_name = time.strftime("%Y%m%d-%H%M%S")
    if dist.is_available() and dist.is_initialized() and get_world_size() > 1:
        run_name_list = [run_name]
        dist.broadcast_object_list(run_name_list, src=0)
        return run_name_list[0]
    return run_name


def get_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def _normalize_resume_checkpoint_path(resume_path):
    if resume_path is None:
        return None, None
    resume_path = os.fspath(resume_path)
    ext = os.path.splitext(os.path.basename(resume_path))[1].lower()
    if ext == ".safetensors":
        return os.path.dirname(resume_path) or ".", resume_path
    return resume_path, None


def _infer_run_name_from_resume_dir(ckpt_dir):
    norm_dir = os.path.normpath(ckpt_dir)
    parent_dir = os.path.dirname(norm_dir)
    if os.path.basename(parent_dir) == "ckpt":
        run_dir = os.path.dirname(parent_dir)
        run_name = os.path.basename(run_dir)
        return run_name or None
    return None


def _infer_resume_counters_from_path(ckpt_dir, training_config):
    basename = os.path.basename(os.path.normpath(ckpt_dir))
    accum = max(1, int(training_config.get("accumulate_grad_batches", 1)))
    opt_match = re.fullmatch(r"opt_(\d+)", basename)
    if opt_match:
        optimizer_step = int(opt_match.group(1))
        return optimizer_step * accum, optimizer_step
    if basename.isdigit():
        total_steps = int(basename)
        return total_steps, total_steps // accum
    return 0, 0


def _build_vae_precompute_plan(sampler):
    """
    Build a (dataset_index, height, width) list from the sampler bucket assignment.

    Reusing the sampler grouping means the cache is warmed at exactly the
    resolutions training will ask for. Images land in different aspect-ratio
    buckets inside one resolution class, so a single fixed size would warm
    entries that never get hit.
    """
    if sampler is None:
        return []
    bucket = getattr(sampler, "bucket", None)
    group_by_bucket = getattr(sampler, "group_by_bucket", None)
    if bucket is None or group_by_bucket is None:
        return []

    bucket_sample_dict, _ = group_by_bucket()
    plan = []
    for bucket_id, indices in bucket_sample_dict.items():
        try:
            hw_id, t_id, ar_key = bucket_id
            height, width = bucket.ar_criteria[hw_id][t_id][ar_key]
        except Exception as exc:
            print(f"[vae-cache] skipping bucket {bucket_id!r}: {exc}")
            continue
        for index in indices:
            plan.append((int(index), int(height), int(width)))

    plan.sort()
    return plan


def setup_device():
    """Bind this process to its CUDA device and initialize NCCL."""
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    local_rank = get_rank()
    torch.cuda.set_device(local_rank)
    # Bind NCCL collectives to this process's CUDA device.
    try:
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(hours=24),
            device_id=torch.device(f"cuda:{local_rank}"),
        )
    except TypeError:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=24))


def _seed_everything(seed: int, rank: int = 0):
    """
    Seed random sources with a distinct offset for each distributed rank.
    """
    import random
    import numpy as np
    effective_seed = seed + rank
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    # In one-process-per-GPU DDP, seeding every visible CUDA device from every
    # rank creates extra CUDA contexts on peer GPUs. Seed only this rank's
    # current device to preserve the per-rank RNG split without wasting memory.
    torch.cuda.manual_seed(effective_seed)
    # Request deterministic cuDNN kernels; other operations can still vary.
    deterministic = bool(int(os.environ.get("VPYSANO_DETERMINISTIC", "0")))
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


@_elastic_record
def main(
    config_path: str,
    resume_from_checkpoint: str | None = None,
    run_name: str | None = None,
):
    rank = get_rank()
    global_rank = get_global_rank()
    world_size = get_world_size()
    is_main_process = global_rank == 0
    configure_rank_zero_output(is_main_process)
    config = get_config(config_path)
    training_config = config["train"]
    if resume_from_checkpoint:
        training_config["resume_from_checkpoint"] = resume_from_checkpoint
        if is_main_process:
            print(
                "[resume] Overriding train.resume_from_checkpoint from the "
                f"command line: {resume_from_checkpoint}"
            )

    # Seed all RNG sources before model init and training loop.
    # Controls: LoRA weight initialisation, t sampling, x_1 noise per step.
    global_seed = training_config.get("seed", 1024)
    _seed_everything(global_seed, rank=global_rank)
    if is_main_process:
        print(f"[seed] global_seed={global_seed}  rank_seed={global_seed + global_rank}  "
              f"deterministic={torch.backends.cudnn.deterministic}")

    raw_resume_ckpt_path = training_config.get("resume_from_checkpoint", None)
    resume_ckpt_path, resume_lora_path = _normalize_resume_checkpoint_path(raw_resume_ckpt_path)
    if resume_lora_path is not None:
        # An explicit weights file is a warm start, without parent-directory
        # counters, sampler position, or optimizer state.
        resume_ckpt_path = None
        print(f"[warm-start] Loading adapter weights only: {resume_lora_path}")
    resume_step = 0
    resume_optimizer_step = 0
    resume_run_name = None
    if resume_ckpt_path is not None:
        saved_state = load_training_state(resume_ckpt_path)
        if saved_state is not None:
            resume_step = int(saved_state.get("total_microbatches", saved_state.get("total_steps", 0)) or 0)
            resume_optimizer_step = int(
                saved_state.get("optimizer_step", saved_state.get("trainer_global_step", 0)) or 0
            )
            resume_run_name = saved_state.get("run_name", None)
            saved_accum = saved_state.get("accumulate_grad_batches")
            if saved_accum is not None and int(saved_accum) != int(training_config["accumulate_grad_batches"]):
                raise ValueError("Full resume requires the saved gradient accumulation; use an explicit LoRA file for a warm start")
            if saved_state.get("world_size", world_size) != world_size:
                raise ValueError("Full resume requires the saved GPU count; use an explicit LoRA file for a warm start")
        else:
            resume_step, resume_optimizer_step = _infer_resume_counters_from_path(
                resume_ckpt_path, training_config
            )
            resume_run_name = _infer_run_name_from_resume_dir(resume_ckpt_path)
        if resume_optimizer_step <= 0 and resume_step > 0:
            accum = max(1, int(training_config.get("accumulate_grad_batches", 1)))
            resume_optimizer_step = resume_step // accum
        if resume_run_name is None:
            resume_run_name = _infer_run_name_from_resume_dir(resume_ckpt_path)
        if is_main_process:
            print(
                f"[resume] checkpoint={resume_ckpt_path}  lora_file={resume_lora_path or 'auto'}  "
                f"step={resume_step}  optimizer_step={resume_optimizer_step}  "
                f"run_name={resume_run_name}"
            )

    # Explicit names win; otherwise resume into the original run directory.
    run_name = get_shared_run_name(run_name or resume_run_name)
    print(f"Run name: {run_name}")
    save_path = training_config.get("save_path", "./output")
    run_dir = os.path.join(save_path, run_name)
    if is_main_process:
        saved_config = save_run_config(run_dir, config)
        print(f"[config] Saved launch configuration: {saved_config}")

    print(f"Local rank: {rank}, Global rank: {global_rank}, World size: {world_size}")
    if is_main_process:
        print("Config:", config)

    dataset = build_training_dataset(training_config)

    print("Dataset length:", len(dataset))

    train_loader, sampler = build_training_dataloader(training_config, dataset)
    if len(train_loader) == 0:
        raise ValueError("No complete training batches; check dataset filtering and bucket batch sizes")

    if resume_ckpt_path is not None and sampler is not None:
        steps_per_epoch = len(train_loader)

        def _infer_sampler_position():
            if steps_per_epoch > 0:
                epoch = resume_step // steps_per_epoch
                step_in_epoch = resume_step % steps_per_epoch
                sampler.set_epoch(epoch)
                if step_in_epoch > 0:
                    sampler.set_step(step_in_epoch)
                sampler.load_state_dict(sampler.state_dict(step_in_epoch))
                if is_main_process:
                    print(f"[resume] Inferred sampler: epoch={epoch}  step_in_epoch={step_in_epoch}")

        sampler_state = load_sampler_state(resume_ckpt_path)
        if sampler_state is not None:
            saved_epoch = int(sampler_state.get("epoch", 0))
            saved_micro_batch_idx = int(sampler_state.get("last_micro_batch_access_index", 0))
            max_micro_batch_idx = steps_per_epoch * world_size

            # Validate saved sampler progress against the current epoch length.
            if steps_per_epoch <= 0:
                if is_main_process:
                    print("[resume] Sampler length is zero; skipping sampler restore")
            elif saved_micro_batch_idx == max_micro_batch_idx:
                sampler.load_state_dict({**sampler_state, "epoch": saved_epoch + 1,
                                         "last_micro_batch_access_index": 0})
            elif saved_micro_batch_idx > max_micro_batch_idx:
                if is_main_process:
                    print(
                        f"[resume] Ignoring stale sampler_state.json "
                        f"(epoch={saved_epoch}, micro_batch_idx={saved_micro_batch_idx}, "
                        f"max_valid={max_micro_batch_idx - 1}); falling back to inferred position"
                    )
                _infer_sampler_position()
            else:
                sampler.load_state_dict(sampler_state)
                if is_main_process:
                    print(
                        f"[resume] Restored sampler: epoch={saved_epoch}  "
                        f"micro_batch_idx={saved_micro_batch_idx}"
                    )
        else:
            _infer_sampler_position()

    model_options = dict(config.get("model", {}) or {})
    unsupported_model_options = sorted(set(model_options) - {"vae_cache"})
    if unsupported_model_options:
        raise ValueError(
            "Unsupported model options: " + ", ".join(unsupported_model_options)
        )
    vae_cache_config = dict(model_options.get("vae_cache", {}) or {})

    trainable_model = VpysanoModel(
        flux_pipe_id=config["flux_path"],
        resume_ckpt_path=resume_ckpt_path,
        resume_lora_path=resume_lora_path,
        resume_optimizer_step=resume_optimizer_step,
        lora_config=training_config["lora_config"],
        device="cuda",
        dtype=getattr(torch, config["dtype"]),
        optimizer_config=training_config["optimizer"],
        vae_cache_config=vae_cache_config,
        gradient_checkpointing=training_config.get("gradient_checkpointing", False),
        odm_loss_config=training_config.get("odm_loss", None),
    )

    if bool(vae_cache_config.get("enabled", False)) and bool(vae_cache_config.get("precompute", True)):
        precompute_batch_size = int(vae_cache_config.get("precompute_batch_size", 8))
        precompute_start = time.time()
        plan = _build_vae_precompute_plan(sampler)
        if is_main_process:
            print(
                f"[vae-cache] precompute starting before training (whole dataset; "
                f"{len(plan)} planned samples across {world_size} rank(s))",
                flush=True,
            )
        trainable_model.precompute_vae_cache(
            dataset,
            plan,
            batch_size=precompute_batch_size,
            rank=global_rank,
            world_size=world_size,
        )
        # Every rank must finish writing before the first training step, so a
        # rank that reads a sample another rank cached always sees a complete
        # file rather than a partial one.
        if dist.is_available() and dist.is_initialized() and world_size > 1:
            dist.barrier()
        if is_main_process:
            print(
                f"[vae-cache] precompute finished in {time.time() - precompute_start:.1f}s; "
                "sampler resume position preserved",
                flush=True,
            )

    training_callbacks = [
        TrainingCallback(
            run_name,
            training_config=training_config,
            resume_step=resume_step,
            resume_optimizer_step=resume_optimizer_step,
            resume_sampler_state={
                "epoch": sampler.epoch,
                "last_micro_batch_access_index": sampler.last_micro_batch_access_index,
            },
        )
    ]

    node_num = int(os.environ.get("NODE_NUM", 1))
    devices_per_node = max(1, world_size // max(1, node_num))
    print(f"World size: {world_size}")
    print(f"Number of nodes: {node_num}")
    print(f"Devices per node: {devices_per_node}")

    # Public limits and schedules count optimizer updates, including on resume.
    configured_max_steps = int(training_config.get("max_steps", -1))
    accum = training_config["accumulate_grad_batches"]
    if configured_max_steps > 0:
        adjusted_max_steps = max(0, configured_max_steps - resume_optimizer_step)
        if adjusted_max_steps == 0:
            print(f"[steps] Checkpoint has already reached max_steps={configured_max_steps}")
            return
        print(f"[steps] Target={configured_max_steps} optimizer updates; remaining={adjusted_max_steps}")
    else:
        if configured_max_steps != -1:
            raise ValueError("train.max_steps must be a positive optimizer-step limit or -1")
        adjusted_max_steps = configured_max_steps

    trainer = L.Trainer(
        accelerator="gpu",
        devices=devices_per_node,
        strategy="ddp" if world_size > 1 else "auto",
        num_nodes=node_num,
        accumulate_grad_batches=accum,
        callbacks=training_callbacks,
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=False,
        max_steps=adjusted_max_steps,
        max_epochs=training_config.get("max_epochs", -1),
        gradient_clip_val=training_config.get("gradient_clip_val", 0.5),
        use_distributed_sampler=False,
    )

    trainer.fit(trainable_model, train_loader)


def run(
    config_path: str,
    resume_from_checkpoint: str | None = None,
    run_name: str | None = None,
):
    """Initialize distributed training and always release its process group."""
    setup_device()
    try:
        main(
            config_path=config_path,
            resume_from_checkpoint=resume_from_checkpoint,
            run_name=run_name,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
