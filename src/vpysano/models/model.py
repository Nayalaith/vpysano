"""FLUX.2 Klein LoRA training with masked-scene and glyph references.

The transformer predicts flow for target tokens conditioned on two ordered
reference images. Training combines global and masked flow MSE with optional
ODM image-space loss. The VAE and text encoder remain frozen.
"""

import os
import time

from diffusers import Flux2KleinPipeline
import lightning as L
import prodigyopt
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .pipeline_tools import (
    encode_images,
    encode_images_cached,
    prepare_text_input,
    cache_entry_present,
    purge_stale_cache_temps,
    vae_cache_key,
    vae_cache_path,
)
from ..inference.prompting import prepare_prompts_for_batch
from .conditioning import (
    build_masked_reference_image,
    concat_reference_tokens,
    encode_ordered_reference_images,
    slice_target_tokens,
)
from .lora import initialize_lora_layers
from ..training.checkpointing import (
    find_lora_file,
    load_lora_weights,
    load_optimizer_state,
    save_lora_weights,
    save_optimizer_state,
)
from ..losses import ODMLoss


_FLUX2_PIPELINE_ENV_PATHS = {
    "black-forest-labs/FLUX.2-klein-4B": "KLEIN_4B_MODEL_PATH",
    "black-forest-labs/FLUX.2-klein-9B": "KLEIN_9B_MODEL_PATH",
    "black-forest-labs/FLUX.2-klein-base-4B": "KLEIN_4B_BASE_MODEL_PATH",
    "black-forest-labs/FLUX.2-klein-base-9B": "KLEIN_9B_BASE_MODEL_PATH",
}
_SUPPORTED_VAE_CACHE_OPTIONS = {
    "enabled",
    "dir",
    "precompute",
    "precompute_batch_size",
}


def _validate_vae_cache_config(config: dict | None) -> dict:
    """Normalize and validate the optional on-disk VAE cache settings."""
    normalized = dict(config or {})
    unsupported = sorted(set(normalized) - _SUPPORTED_VAE_CACHE_OPTIONS)
    if unsupported:
        raise ValueError("Unsupported VAE-cache options: " + ", ".join(unsupported))
    for option in ("enabled", "precompute"):
        if option in normalized and not isinstance(normalized[option], bool):
            raise TypeError(f"model.vae_cache.{option} must be a boolean")
    cache_dir = normalized.get("dir")
    if cache_dir is not None and not isinstance(cache_dir, str):
        raise TypeError("model.vae_cache.dir must be a string")
    if normalized.get("enabled", False) and not cache_dir:
        raise ValueError("model.vae_cache.dir is required when VAE caching is enabled")
    if int(normalized.get("precompute_batch_size", 8)) <= 0:
        raise ValueError("model.vae_cache.precompute_batch_size must be positive")
    return normalized


def _env_flag(name: str) -> bool:
    """Read a boolean environment flag; unset values are false."""
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_flux_pipe_source(flux_pipe_id: str):
    """Return the model source, local-path flag, and associated path variable."""
    source = str(flux_pipe_id)
    if os.path.exists(source):
        return source, True, None

    env_name = _FLUX2_PIPELINE_ENV_PATHS.get(source)
    if env_name is not None:
        env_path = os.environ.get(env_name)
        if env_path:
            if not os.path.exists(env_path):
                raise FileNotFoundError(
                    f"{env_name} points to {env_path!r}, but that path does not exist."
                )
            return env_path, True, env_name
    return source, False, env_name


class VpysanoModel(L.LightningModule):
    """Lightning model shared by training and inference initialization.

    ``flux_pipe_id`` accepts a Hugging Face model ID or a local pipeline path.
    ``lora_config`` specifies the PEFT adapter. A checkpoint directory restores
    adapter and optimizer state; an explicit LoRA file loads weights only.
    ``resume_optimizer_step`` offsets schedules after a full resume.
    VAE caching and ODM are configured independently and are optional.
    """

    def __init__(
        self,
        flux_pipe_id: str,
        resume_ckpt_path: str = None,
        resume_lora_path: str = None,
        resume_optimizer_step: int = 0,
        lora_config: dict = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        vae_cache_config: dict | None = None,
        optimizer_config: dict = None,
        gradient_checkpointing: bool = False,
        odm_loss_config: dict = None,
        ):
        """Load the base pipeline, attach LoRA, and initialize optional ODM/cache settings."""
        super().__init__()
        self.vae_cache_config = _validate_vae_cache_config(vae_cache_config)
        self.vae_cache_enabled = bool(self.vae_cache_config.get("enabled", False))
        self.vae_cache_dir = self.vae_cache_config.get("dir", None)
        self.vae_cache_log_interval = 100
        self._vae_cache_stats = {}
        self._last_vae_cache_log_step = -1
        self.optimizer_config = optimizer_config
        self.resume_optimizer_step = int(resume_optimizer_step or 0)

        resolved_flux_pipe_id, using_local_flux_path, suggested_env_name = _resolve_flux_pipe_source(
            flux_pipe_id
        )
        from_pretrained_kwargs = {}
        if using_local_flux_path or _env_flag("VPYSANO_LOCAL_FILES_ONLY") or _env_flag("HF_HUB_OFFLINE"):
            from_pretrained_kwargs["local_files_only"] = True
        load_target = (
            f"{flux_pipe_id} -> {resolved_flux_pipe_id}"
            if resolved_flux_pipe_id != flux_pipe_id
            else resolved_flux_pipe_id
        )
        print(f"[load] Loading Flux2KleinPipeline from {load_target}")
        try:
            self.flux_pipe: Flux2KleinPipeline = (
                Flux2KleinPipeline.from_pretrained(
                    resolved_flux_pipe_id,
                    **from_pretrained_kwargs,
                ).to(dtype=dtype).to(device)
            )
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            env_hint = (
                f" Set `{suggested_env_name}` to a local snapshot directory for this model,"
                if suggested_env_name is not None
                else ""
            )
            local_hint = (
                " or change `flux_path` in the config to a local pipeline directory."
                if not using_local_flux_path
                else ""
            )
            offline_hint = (
                " If the machine is offline but the model is already cached, set "
                "`VPYSANO_LOCAL_FILES_ONLY=1` (or `HF_HUB_OFFLINE=1`) before launching."
            )
            raise RuntimeError(
                "Failed to load the FLUX.2 pipeline."
                f"{env_hint}{local_hint}{offline_hint}"
                f" Original source: {flux_pipe_id!r}. Resolved source: {resolved_flux_pipe_id!r}."
            ) from exc
        self.transformer = self.flux_pipe.transformer
        guidance_embeds = bool(getattr(self.transformer.config, "guidance_embeds", False))
        is_distilled = bool(getattr(self.flux_pipe.config, "is_distilled", False))
        print(
            "[guidance] transformer.config.guidance_embeds="
            f"{guidance_embeds}; pipeline.config.is_distilled={is_distilled}; "
            f"inference_cfg={'on' if not is_distilled else 'off'} (guidance_scale>1); "
            f"training_guidance={'1.0' if guidance_embeds else 'None'}"
        )
        if gradient_checkpointing:
            self.transformer.enable_gradient_checkpointing()
        else:
            self.transformer.disable_gradient_checkpointing()
        self.transformer.train()

        # Frozen encoders still participate in input preparation and ODM decoding.
        self.flux_pipe.text_encoder.requires_grad_(False).eval()
        self.flux_pipe.vae.requires_grad_(False).eval()

        self.lora_layers = initialize_lora_layers(self.transformer, lora_config)

        self._resume_ckpt_path = resume_ckpt_path
        _lora_file = None
        if resume_lora_path is not None:
            _lora_file = resume_lora_path
            print(f"[resume] Loading LoRA weights from file: {_lora_file}")
        elif resume_ckpt_path is not None:
            _lora_file = find_lora_file(resume_ckpt_path)
            print(f"[resume] Loading LoRA weights from checkpoint: {_lora_file}")
        if _lora_file is not None:
            load_lora_weights(self.transformer, _lora_file)

        if odm_loss_config is not None:
            odm_loss_config = dict(odm_loss_config)
            self.odm_gradient_checkpointing = bool(
                odm_loss_config.pop("gradient_checkpointing", False)
            )
            self.odm_loss_chunk_size = int(odm_loss_config.pop("chunk_size", 0))
            if self.odm_loss_chunk_size < 0:
                raise ValueError("odm_loss.chunk_size must be zero or positive")
            # Component weights switch at an absolute optimizer-step threshold.
            self.odm_component_weight_switch_step = int(
                odm_loss_config.pop("w_loss_ramp_start", 0)
            )
            odm_component_after_overrides = {}
            odm_component_weight_keys = (
                "w_loss_f",
                "w_loss_1",
                "w_loss_2",
                "w_loss_3",
                "w_loss_4",
            )
            for key in odm_component_weight_keys:
                after_key = f"{key}_after"
                if after_key in odm_loss_config:
                    odm_component_after_overrides[key] = float(
                        odm_loss_config.pop(after_key)
                    )
            self.odm_loss = ODMLoss(**odm_loss_config)
            self.odm_component_weight_base = {
                key: float(getattr(self.odm_loss, key))
                for key in odm_component_weight_keys
            }
            self.odm_component_weight_after = {}
            for key, base_value in self.odm_component_weight_base.items():
                after_value = odm_component_after_overrides.get(key, base_value)
                self.odm_component_weight_after[key] = float(after_value)
        else:
            self.odm_gradient_checkpointing = False
            self.odm_loss_chunk_size = 0
            self.odm_component_weight_switch_step = 0
            self.odm_component_weight_base = {}
            self.odm_component_weight_after = {}
            self.odm_loss = None

        self.to(device=device, dtype=dtype)
        self._last_logged_odm_component_weights = None
        if self.vae_cache_enabled:
            print(f"[vae-cache] enabled dir={self.vae_cache_dir}")

    def _is_global_zero(self) -> bool:
        """Identify rank zero for model-side console messages."""
        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            return bool(getattr(trainer, "is_global_zero", True))
        return int(os.environ.get("RANK", "0")) == 0

    def _cached_encode_images(self, images: torch.Tensor, cache_tag: str, identities=None):
        """Encode target images, optionally reusing path-and-resolution cache entries.

        Do not use this cache for augmented glyphs or masked references.
        """
        if not self.vae_cache_enabled or not identities:
            return encode_images(self.flux_pipe, images)
        return encode_images_cached(
            self.flux_pipe,
            images,
            cache_dir=self.vae_cache_dir,
            cache_tag=cache_tag,
            identities=identities,
            stats=self._vae_cache_stats,
        )

    def _log_vae_cache_stats(self, prefix="[vae-cache]"):
        """Print this rank's cache counters on rank zero."""
        if not self.vae_cache_enabled or not self._is_global_zero():
            return
        if not self._vae_cache_stats:
            return
        parts = []
        for tag, stat in sorted(self._vae_cache_stats.items()):
            total = int(stat.get("hits", 0) + stat.get("misses", 0))
            hit_rate = 100.0 * float(stat.get("hits", 0)) / max(total, 1)
            entry = (
                f"{tag}: hit={stat.get('hits', 0)} miss={stat.get('misses', 0)} "
                f"write={stat.get('writes', 0)} err={stat.get('errors', 0)} "
                f"hit_rate={hit_rate:.1f}% time={float(stat.get('seconds', 0.0)):.1f}s"
            )
            parts.append(entry)
        print(f"{prefix} " + " | ".join(parts), flush=True)

    def _load_precompute_image(self, path, height, width):
        """Decode RGB and resize with OpenCV, matching dataset image loading."""
        import cv2
        import numpy as np
        from PIL import Image

        array = np.array(Image.open(path).convert("RGB"))
        if array.shape[0] != height or array.shape[1] != width:
            array = cv2.resize(array, (width, height))
        tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
        return tensor

    @torch.no_grad()
    def precompute_vae_cache(
        self,
        dataset,
        plan,
        batch_size=8,
        rank=0,
        world_size=1,
    ):
        """Pre-encode dataset images at their assigned bucket resolutions.

        ``plan`` contains ``(dataset_index, height, width)`` tuples. Work is
        sharded across ranks into a shared cache without consuming the sampler.
        Target and raw-reference entries are written; the training step reads
        target entries and encodes masked references live. Returns cache counters.
        """
        if not self.vae_cache_enabled or not self.vae_cache_dir:
            return {}

        data_list = getattr(dataset, "data_list", None)
        if not data_list:
            print("[vae-cache] precompute skipped: dataset exposes no data_list", flush=True)
            return {}
        if not plan:
            print("[vae-cache] precompute skipped: empty resolution plan", flush=True)
            return {}

        shard = [plan[i] for i in range(rank, len(plan), max(1, int(world_size)))]
        if int(rank) == 0:
            orphans = purge_stale_cache_temps(self.vae_cache_dir)
            if orphans:
                print(
                    f"[vae-cache] removed {orphans} stale temp file(s) from an interrupted run",
                    flush=True,
                )
        start = time.perf_counter()
        stats = {}
        # Each VAE batch must share a resolution and cache tag.
        pending = {}
        processed = 0
        failures = 0

        def _flush(bucket_key):
            """Encode and cache one pending resolution group."""
            entry = pending.get(bucket_key)
            if not entry or not entry["tensors"]:
                return
            tag = bucket_key[0]
            images = torch.stack(entry["tensors"], dim=0)
            encode_images_cached(
                self.flux_pipe,
                images,
                cache_dir=self.vae_cache_dir,
                cache_tag=tag,
                identities=entry["ids"],
                stats=stats,
            )
            entry["tensors"].clear()
            entry["ids"].clear()

        print(
            f"[vae-cache] precompute rank={rank} shard={len(shard)}/{len(plan)} samples "
            f"batch={batch_size} dir={self.vae_cache_dir}",
            flush=True,
        )

        for index, height, width in shard:
            if index >= len(data_list):
                continue
            item = data_list[index]
            for tag, key in (("target", "img_path"), ("reference_raw", "ref_path")):
                path = item.get(key)
                if not path:
                    continue
                cache_key = vae_cache_key(str(path), tag=tag, height=height, width=width)
                # Reuse existing entries when restarting precomputation.
                if cache_entry_present(vae_cache_path(self.vae_cache_dir, tag, cache_key)):
                    bucket = stats.setdefault(
                        tag,
                        {"hits": 0, "misses": 0, "errors": 0, "writes": 0,
                         "seconds": 0.0},
                    )
                    bucket["hits"] += 1
                    continue
                bucket_key = (tag, int(height), int(width))
                entry = pending.setdefault(bucket_key, {"tensors": [], "ids": []})
                try:
                    entry["tensors"].append(self._load_precompute_image(path, height, width))
                    entry["ids"].append(str(path))
                except Exception as exc:
                    failures += 1
                    if failures <= 10:
                        print(f"[vae-cache] precompute failed to read {path}: {exc}", flush=True)
                    continue
                if len(entry["tensors"]) >= int(batch_size):
                    _flush(bucket_key)
            processed += 1
            if (
                self.vae_cache_log_interval > 0
                and processed % max(1, int(self.vae_cache_log_interval)) == 0
            ):
                elapsed = time.perf_counter() - start
                rate = processed / max(elapsed, 1e-6)
                remaining = (len(shard) - processed) / max(rate, 1e-6)
                print(
                    f"[vae-cache] precompute rank={rank} {processed}/{len(shard)} "
                    f"({100.0 * processed / max(len(shard), 1):.1f}%) "
                    f"{rate:.1f} samples/s elapsed={elapsed:.1f}s eta={remaining:.1f}s",
                    flush=True,
                )

        for bucket_key in list(pending.keys()):
            _flush(bucket_key)

        elapsed = time.perf_counter() - start
        summary = " | ".join(
            f"{tag}: skipped={s.get('hits', 0)} encoded={s.get('writes', 0)} err={s.get('errors', 0)}"
            for tag, s in sorted(stats.items())
        )
        print(
            f"[vae-cache] precompute rank={rank} done samples={processed} "
            f"failures={failures} elapsed={elapsed:.1f}s {summary}",
            flush=True,
        )
        return stats

    def _optimizer_schedule_step(self) -> int:
        """Return completed optimizer updates, including updates before resume."""
        return self.resume_optimizer_step + int(self.global_step)

    def _current_odm_component_weights(self) -> dict:
        """Return the released run's base or post-switch ODM component weights."""
        switch_step = self.odm_component_weight_switch_step
        if switch_step > 0 and self._optimizer_schedule_step() >= switch_step:
            return self.odm_component_weight_after
        return self.odm_component_weight_base

    def on_train_start(self):
        """Restore optimizer state for a full checkpoint resume."""
        if self._resume_ckpt_path is not None:
            opt = self.optimizers()
            if isinstance(opt, (list, tuple)):
                opt = opt[0]
            load_optimizer_state(self._resume_ckpt_path, opt)

    def save_lora(self, path: str):
        """Write adapter weights and optimizer state into a checkpoint directory."""
        save_lora_weights(self.flux_pipe, self.transformer, path)
        opt = self.optimizers()
        if isinstance(opt, (list, tuple)):
            opt = opt[0]
        save_optimizer_state(opt, path)

    def configure_optimizers(self):
        """Optimize LoRA parameters with Prodigy and report trainable counts."""
        self.transformer.requires_grad_(False)
        opt_config = self.optimizer_config
        if not opt_config or "params" not in opt_config:
            raise ValueError("optimizer.params is required for training")

        trainable_params = list(self.lora_layers)

        for p in trainable_params:
            p.requires_grad_(True)

        # Report tensor counts and parameter elements separately.
        trainable_count = sum(p.requires_grad for p in self.parameters())
        total_count = sum(1 for _ in self.parameters())
        trainable_numel = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_numel = sum(p.numel() for p in self.parameters())
        print(f"[configure_optimizers] Trainable params: {trainable_count}/{total_count} tensors, "
              f"{trainable_numel:,}/{total_numel:,} elements "
              f"({100*trainable_numel/total_numel:.2f}%)")

        params = dict(opt_config["params"])
        # Scale the Prodigy learning rate by the distributed world size.
        _world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if _world_size > 1:
            params = dict(params)
            params["lr"] = params.get("lr", 1.0) / _world_size
            print(
                f"[optimizer] Prodigy DDP: lr scaled "
                f"{opt_config['params'].get('lr', 1.0)} -> {params['lr']:.4f} "
                f"(world_size={_world_size})"
            )
        optimizer = prodigyopt.Prodigy(
            trainable_params,
            **params,
        )

        return optimizer

    def training_step(self, batch, batch_idx):
        """Return the scalar loss used by Lightning's automatic optimization."""
        return self.step(batch)

    def _decode_packed_latents(self, packed, image_ids):
        """Decode packed FLUX.2 tokens back to image space for ODM loss."""
        image_ids = image_ids.to(packed.device, non_blocking=True)
        latents = self.flux_pipe._unpack_latents_with_ids(packed, image_ids)
        bn = self.flux_pipe.vae.bn
        bn_mean = bn.running_mean.view(1, -1, 1, 1).to(
            latents.device, latents.dtype
        )
        bn_std = torch.sqrt(
            bn.running_var.view(1, -1, 1, 1)
            + self.flux_pipe.vae.config.batch_norm_eps
        ).to(latents.device, latents.dtype)
        latents = latents * bn_std + bn_mean
        latents = self.flux_pipe._unpatchify_latents(latents)
        return self.flux_pipe.vae.decode(latents, return_dict=False)[0]

    def step(self, batch):
        """Compute flow-matching and optional ODM losses for one microbatch.

        Required batch fields are BCHW ``image``, ``ref_image``, ``condition``
        (glyph image), and ``hint`` (first channel is the edit mask), plus
        ``description`` prompts. Optional ``texts`` supply target strings;
        ``img_path`` supplies stable cache identities. Metrics are exposed in
        ``self.res`` for the training callback. Encoder preparation has no
        gradients; ODM decoding remains differentiable with respect to predictions.
        """
        imgs = batch["image"]
        ref_imgs = batch["ref_image"]
        conditions = batch["condition"]
        hints = batch["hint"]
        prompts = batch["description"]

        mask_image = hints[:, 0, :, :]

        batch_size = imgs.shape[0]
        with torch.no_grad():
            x_0, img_ids = self._cached_encode_images(
                imgs, "target", identities=batch.get("img_path")
            )
            prompts = prepare_prompts_for_batch(
                prompts,
                batch.get("texts"),
            )
            prompt_embeds, text_ids = prepare_text_input(
                self.flux_pipe, prompts
            )
            # Interpolate clean target tokens and Gaussian noise at sampled t.
            t = torch.sigmoid(torch.randn((imgs.shape[0],), device=self.device))
            x_1 = torch.randn_like(x_0).to(self.device)
            t_ = t.unsqueeze(1).unsqueeze(1)
            x_t = ((1 - t_) * x_0 + t_ * x_1).to(self.dtype)

            imgs_proc = self.flux_pipe.image_processor.preprocess(
                imgs, height=imgs.shape[2], width=imgs.shape[3]
            )
            ref_imgs_proc = self.flux_pipe.image_processor.preprocess(
                ref_imgs, height=imgs.shape[2], width=imgs.shape[3]
            )
            # Normalize each mask before spatial resizing.
            mask_proc = mask_image.unsqueeze(1).float()
            mask_min = mask_proc.amin(dim=(1, 2, 3), keepdim=True)
            mask_max = mask_proc.amax(dim=(1, 2, 3), keepdim=True)
            mask_proc = (mask_proc - mask_min) / (mask_max - mask_min + 1e-8)
            mask_proc = F.interpolate(
                mask_proc,
                size=(imgs_proc.shape[2], imgs_proc.shape[3]),
                mode='nearest'
            )

            reference_image_for_tokens = build_masked_reference_image(
                ref_imgs_proc, mask_proc
            )

            # Reference order is masked scene first, glyph second.
            encoded_references = encode_ordered_reference_images(
                self.flux_pipe,
                [reference_image_for_tokens, conditions],
                generator=None,
            )
            masked_image_latents = encoded_references.latents.to(self.dtype)
            masked_image_ids = encoded_references.image_ids
            guidance = (
                torch.ones_like(t).to(self.device)
                if getattr(self.transformer.config, "guidance_embeds", False)
                else None
            )

        # Append the two native references and use the Diffusers transformer forward.
        id_device = x_t.device
        img_ids = img_ids.to(id_device)
        masked_image_ids = masked_image_ids.to(device=id_device, dtype=img_ids.dtype)
        hidden_states_cat, img_ids_cat = concat_reference_tokens(
            x_t,
            img_ids,
            masked_image_latents,
            masked_image_ids,
        )
        transformer_out = self.transformer(
            hidden_states=hidden_states_cat.detach(),
            timestep=t,
            guidance=guidance,
            encoder_hidden_states=prompt_embeds.detach(),
            txt_ids=text_ids,
            img_ids=img_ids_cat,
            joint_attention_kwargs=None,
            return_dict=False,
        )
        # Reference tokens condition the target but have no direct prediction loss.
        pred = slice_target_tokens(
            transformer_out[0],
            x_t.shape[1],
        )
        res = {}
        loss = torch.nn.functional.mse_loss(pred, (x_1 - x_0), reduction="mean")
        res['loss_sd'] = loss

        # Full-tensor averaging weights the mask term by editable area.
        loss_mask = F.interpolate(mask_proc, scale_factor=0.0625, mode='nearest')
        loss_mask = loss_mask.reshape(batch_size, -1)
        loss_mask = loss_mask[:, :, None]
        # Align the flattened mask with the packed target-token count.
        if loss_mask.shape[1] != pred.shape[1]:
            loss_mask = F.interpolate(
                loss_mask.float().transpose(1, 2),
                size=pred.shape[1],
                mode='nearest',
            ).transpose(1, 2).to(pred.dtype)
        loss_mask = loss_mask.to(device=pred.device, dtype=pred.dtype)
        target = x_1 - x_0
        masked_diff = pred - target
        masked_diff.mul_(loss_mask)
        loss_mask = masked_diff.square_().mean()
        loss = loss + loss_mask
        res['loss_mask'] = loss_mask
        if self.odm_loss is not None:
            optimizer_schedule_step = self._optimizer_schedule_step()
            _odm_component_weights = self._current_odm_component_weights()
            for _odm_component_name, _odm_component_weight in _odm_component_weights.items():
                setattr(self.odm_loss, _odm_component_name, _odm_component_weight)
            _odm_component_signature = tuple(
                (key, float(_odm_component_weights[key]))
                for key in sorted(_odm_component_weights)
            )
            if self._last_logged_odm_component_weights != _odm_component_signature:
                if self._is_global_zero():
                    component_text = ", ".join(
                        f"{key}={value:g}" for key, value in _odm_component_signature
                    )
                    print(
                        "[odm] "
                        f"optimizer_schedule_step={optimizer_schedule_step} "
                        f"component weights now {component_text} "
                        f"(switch_step={self.odm_component_weight_switch_step})"
                    )
                self._last_logged_odm_component_weights = _odm_component_signature
            image_pred = self._decode_packed_latents(x_1 - pred, img_ids)
            # Align decoded predictions with target dimensions for ODM.
            image_pred = F.interpolate(
                image_pred, size=imgs.shape[-2:], mode="bilinear", align_corners=False
            )
            odm_mask = mask_proc.squeeze(1)
            chunk_size = self.odm_loss_chunk_size
            if chunk_size <= 0 or chunk_size >= image_pred.shape[0]:
                chunk_size = image_pred.shape[0]

            chunk_losses = []
            for start in range(0, image_pred.shape[0], chunk_size):
                end = min(start + chunk_size, image_pred.shape[0])
                predicted_chunk = image_pred[start:end]
                target_chunk = imgs_proc[start:end]
                mask_chunk = odm_mask[start:end]
                if self.odm_gradient_checkpointing:
                    chunk_loss = checkpoint(
                        lambda predicted, target, mask: self.odm_loss.loss(
                            predicted, target, mask
                        ),
                        predicted_chunk,
                        target_chunk,
                        mask_chunk,
                        use_reentrant=False,
                    )
                else:
                    chunk_loss = self.odm_loss.loss(
                        predicted_chunk, target_chunk, mask_chunk
                    )
                chunk_losses.append(chunk_loss * (end - start))
            odm_loss = torch.stack(chunk_losses).sum() / image_pred.shape[0]
            loss = loss + odm_loss
            res['loss_odm'] = odm_loss

        optimizer_step = int(self._optimizer_schedule_step())
        if (
            self.vae_cache_enabled
            and self.vae_cache_log_interval > 0
            and optimizer_step > 0
            and optimizer_step % self.vae_cache_log_interval == 0
            and optimizer_step != self._last_vae_cache_log_step
        ):
            self._log_vae_cache_stats()
            self._last_vae_cache_log_step = optimizer_step

        res['loss'] = loss
        self.res = res

        self.last_t = t.mean().item()
        return loss
