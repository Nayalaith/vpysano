"""Training logging and checkpoint scheduling in completed optimizer steps."""

import os

import lightning as L
import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from .checkpointing import checkpoint_directory, save_sampler_state, save_training_state


SYNC_LOSS_KEYS = ("loss", "loss_sd", "loss_mask", "loss_odm")
LOSS_PRINT_KEYS = (("loss_sd", "sd"), ("loss_mask", "mask"), ("loss_odm", "odm"))


def _interval_due(step, interval):
    interval = int(interval or 0)
    return interval > 0 and int(step) > 0 and int(step) % interval == 0


class TrainingCallback(L.Callback):
    """Log once per optimizer update and publish complete checkpoints."""

    def __init__(
        self, run_name, training_config=None, resume_step=0,
        resume_optimizer_step=0, resume_sampler_state=None,
    ):
        config = training_config or {}
        self.run_name = run_name
        self.print_every_n_steps = int(config.get("print_every_n_steps", 10) or 0)
        self.scalar_log_interval = int(config.get("scalar_log_interval", 1) or 0)
        self.save_interval_optimizer_steps = int(
            config.get("save_interval_optimizer_steps", 1000) or 0
        )
        for interval in (self.print_every_n_steps, self.scalar_log_interval,
                         self.save_interval_optimizer_steps):
            if interval < 0:
                raise ValueError("Training intervals must be nonnegative optimizer steps")
        self.save_path = config.get("save_path", "runs")
        self.total_microbatches = int(resume_step)
        self.resume_optimizer_step = int(resume_optimizer_step)
        self._last_processed_optimizer_step = self.resume_optimizer_step
        self._last_saved_optimizer_step = self.resume_optimizer_step
        self._resume_sampler_state = resume_sampler_state or {}
        self._epoch_start_batches = 0
        self._completed_batches = 0
        self._last_epoch = 0
        self._metric_sums = {}
        self._metric_counts = {}
        self.writer = None

    def _scalar_metric_value(self, value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            return float(value.detach().float().mean().item())
        return float(value)

    def _accumulate_metrics(self, pl_module, batch_size):
        for key in SYNC_LOSS_KEYS:
            value = self._scalar_metric_value((getattr(pl_module, "res", {}) or {}).get(key))
            if value is not None:
                self._metric_sums[key] = self._metric_sums.get(key, 0.0) + value * batch_size
                self._metric_counts[key] = self._metric_counts.get(key, 0) + batch_size

    def _sync_loss_metrics(self, pl_module):
        values = [self._metric_sums.get(key, 0.0) for key in SYNC_LOSS_KEYS]
        counts = [self._metric_counts.get(key, 0) for key in SYNC_LOSS_KEYS]
        packed = torch.tensor(
            values + counts, device=pl_module.device, dtype=torch.float32,
        )
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        n = len(SYNC_LOSS_KEYS)
        return {
            key: float((packed[i] / packed[n + i]).item())
            if packed[n + i].item() > 0 else None
            for i, key in enumerate(SYNC_LOSS_KEYS)
        }

    def _optimizer_step(self, trainer):
        return self.resume_optimizer_step + int(trainer.global_step)

    def _is_global_zero(self, trainer):
        return bool(trainer.is_global_zero)

    def _barrier(self, trainer, name):
        trainer.strategy.barrier(name)

    def _sampler(self, trainer):
        loaders = trainer.train_dataloader
        loader = loaders[0] if isinstance(loaders, list) else loaders
        return getattr(loader, "batch_sampler", None)

    def _log_scalars(self, trainer, pl_module, batch, metrics, step):
        if self.writer is None:
            return
        for key, value in metrics.items():
            if value is not None:
                self.writer.add_scalar("loss/train" if key == "loss" else key, value, step)
        self.writer.add_scalar("t", float(pl_module.last_t), step)
        self.writer.add_scalar("batch_size_per_gpu", int(batch["image"].shape[0]), step)
        self.writer.add_scalar("epoch", self._last_epoch, step)
        odm = getattr(pl_module, "odm_loss", None)
        if odm is not None:
            for key in ("w_loss_f", "w_loss_1", "w_loss_2", "w_loss_3", "w_loss_4"):
                if hasattr(odm, key):
                    self.writer.add_scalar(f"odm/{key}", float(getattr(odm, key)), step)

    def _print_progress(self, metrics, step):
        parts = [f"{label}={metrics[key]:.4f}" for key, label in LOSS_PRINT_KEYS
                 if metrics.get(key) is not None]
        loss = metrics.get("loss")
        loss_text = "n/a" if loss is None else f"{loss:.4f}"
        print(f"Epoch: {self._last_epoch}, Optimizer step: {step}, "
              f"Loss: {loss_text}, Components: {' | '.join(parts)}")

    def _save_checkpoint(self, trainer, pl_module, step):
        destination = os.path.join(self.save_path, self.run_name, "ckpt", f"opt_{step}")
        with checkpoint_directory(destination) as staging:
            pl_module.save_lora(staging)
            save_training_state(staging, {
                "format_version": 2,
                "step_unit": "optimizer",
                "optimizer_step": step,
                "total_microbatches": self.total_microbatches,
                "run_name": self.run_name,
                "epoch": self._last_epoch,
                "completed_batches_in_epoch": self._completed_batches,
                "accumulate_grad_batches": int(trainer.accumulate_grad_batches),
                "world_size": int(trainer.world_size),
            })
            save_sampler_state(staging, self._sampler(trainer), self._completed_batches)
        print(f"[checkpoint] Saved optimizer step {step} to {destination}")

    def _save_distributed(self, trainer, pl_module, step):
        self._barrier(trainer, f"before_checkpoint_{step}")
        error = None
        if self._is_global_zero(trainer):
            try:
                self._save_checkpoint(trainer, pl_module, step)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            status = [error]
            dist.broadcast_object_list(status, src=0)
            error = status[0]
        if error is not None:
            raise RuntimeError(f"Checkpoint save failed at optimizer step {step}: {error}")
        self._barrier(trainer, f"after_checkpoint_{step}")
        self._last_saved_optimizer_step = step

    def on_train_start(self, trainer, pl_module):
        sampler = self._sampler(trainer)
        replicas = max(1, int(getattr(sampler, "num_replicas", 1)))
        self._epoch_start_batches = (
            int(self._resume_sampler_state.get("last_micro_batch_access_index", 0)) // replicas
        )
        if self._is_global_zero(trainer):
            self.writer = SummaryWriter(log_dir=os.path.join(
                self.save_path, self.run_name, "logs",
            ))

    def on_train_epoch_start(self, trainer, pl_module):
        if int(trainer.current_epoch) > 0:
            self._epoch_start_batches = 0
        sampler = self._sampler(trainer)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(int(trainer.current_epoch))
        self._last_epoch = int(getattr(sampler, "epoch", trainer.current_epoch))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.total_microbatches += 1
        self._completed_batches = self._epoch_start_batches + int(batch_idx) + 1
        self._accumulate_metrics(pl_module, int(batch["image"].shape[0]))
        step = self._optimizer_step(trainer)
        # Lightning's global_step advances only when the optimizer updates.
        if step <= self._last_processed_optimizer_step:
            return
        self._last_processed_optimizer_step = step
        should_log = _interval_due(step, self.scalar_log_interval)
        should_print = _interval_due(step, self.print_every_n_steps)
        metrics = self._sync_loss_metrics(pl_module) if should_log or should_print else {}
        self._metric_sums.clear()
        self._metric_counts.clear()
        if self._is_global_zero(trainer):
            if should_log:
                self._log_scalars(trainer, pl_module, batch, metrics, step)
            if should_print:
                self._print_progress(metrics, step)
        if _interval_due(step, self.save_interval_optimizer_steps):
            self._save_distributed(trainer, pl_module, step)

    def _close_writer(self):
        if self.writer is not None:
            try:
                self.writer.flush()
            finally:
                self.writer.close()
                self.writer = None

    def on_train_end(self, trainer, pl_module):
        try:
            step = self._optimizer_step(trainer)
            if step > self._last_saved_optimizer_step:
                self._save_distributed(trainer, pl_module, step)
        finally:
            self._close_writer()

    def on_exception(self, trainer, pl_module, exception):
        # Do not enter collectives or save potentially partial optimizer updates.
        self._close_writer()

    def teardown(self, trainer, pl_module, stage):
        self._close_writer()
