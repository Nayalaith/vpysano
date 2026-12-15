from collections import OrderedDict, defaultdict
import random
from typing import Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from .aspect import get_num_pexels_from_name
from .bucket import Bucket
from .parallel import pandarallel
from .sampler_utils import sync_object_across_devices

from .dataset import FluxTextDataset

def format_numel_str(numel: int) -> str:
    """
    Format a number of elements to a human-readable string.

    Args:
        numel (int): The number of elements.

    Returns:
        str: The formatted string.
    """
    B = 1024**3
    M = 1024**2
    K = 1024
    if numel >= B:
        return f"{numel / B:.2f} B"
    elif numel >= M:
        return f"{numel / M:.2f} M"
    elif numel >= K:
        return f"{numel / K:.2f} K"
    else:
        return f"{numel}"


# use pandarallel to accelerate bucket processing
# NOTE: pandarallel should only access local variables
def apply(data, method=None, seed=None, num_bucket=None, fps_max=16):
    return method(
        data["num_frames"],
        data["height"],
        data["width"],
        data["fps"],
        data["path"],
        seed + data["id"] * num_bucket,
        fps_max,
    )


class BucketBatchSampler(DistributedSampler):
    def __init__(
        self,
        dataset: FluxTextDataset,
        bucket_config: dict,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        verbose: bool = False,
        num_bucket_build_workers: int = 1,
    ) -> None:
        super().__init__(
            dataset=dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed, drop_last=drop_last
        )
        self.dataset = dataset
        assert dataset.bucket_class == "Bucket", "Only support Bucket class for now"
        self.bucket = Bucket(bucket_config)
        self.verbose = verbose
        self.last_micro_batch_access_index = 0
        self.num_bucket_build_workers = num_bucket_build_workers
        self._cached_bucket_sample_dict = None
        self._cached_num_total_batch = None

        if rank == 0:
            pandarallel.initialize(
                nb_workers=self.num_bucket_build_workers,
                progress_bar=False,
                verbose=0,
                use_memory_fs=False,
            )
        self.rank = rank

    def __iter__(self) -> Iterator[list[int]]:
        bucket_sample_dict, _ = self.group_by_bucket()
        bucket_sample_dict = {bucket_id: list(data_list) for bucket_id, data_list in bucket_sample_dict.items()}

        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        bucket_micro_batch_count = OrderedDict()
        bucket_last_consumed = OrderedDict()

        for bucket_id, data_list in bucket_sample_dict.items():
            bs_per_gpu = self.bucket.get_batch_size(bucket_id)
            remainder = len(data_list) % bs_per_gpu

            if remainder > 0:
                if not self.drop_last:
                    data_list += data_list[: bs_per_gpu - remainder]
                else:
                    data_list = data_list[:-remainder]
            bucket_sample_dict[bucket_id] = data_list

            if self.shuffle:
                data_indices = torch.randperm(len(data_list), generator=g).tolist()
                data_list = [data_list[i] for i in data_indices]
                bucket_sample_dict[bucket_id] = data_list

            num_micro_batches = len(data_list) // bs_per_gpu
            bucket_micro_batch_count[bucket_id] = num_micro_batches

        # Schedule one bucket access per batch.
        bucket_id_access_order = []
        for bucket_id, num_micro_batch in bucket_micro_batch_count.items():
            bucket_id_access_order.extend([bucket_id] * num_micro_batch)

        if self.shuffle:
            bucket_id_access_order_indices = torch.randperm(len(bucket_id_access_order), generator=g).tolist()
            bucket_id_access_order = [bucket_id_access_order[i] for i in bucket_id_access_order_indices]

        # Keep distributed ranks aligned on the number of batches.
        remainder = len(bucket_id_access_order) % self.num_replicas
        if remainder > 0:
            if self.drop_last:
                bucket_id_access_order = bucket_id_access_order[: len(bucket_id_access_order) - remainder]
            else:
                bucket_id_access_order += bucket_id_access_order[: self.num_replicas - remainder]

        num_iters = len(bucket_id_access_order) // self.num_replicas
        start_iter_idx = self.last_micro_batch_access_index // self.num_replicas

        # Reconstruct consumed bucket samples from completed distributed batches.
        self.last_micro_batch_access_index = start_iter_idx * self.num_replicas
        for i in range(self.last_micro_batch_access_index):
            bucket_id = bucket_id_access_order[i]
            bucket_bs = self.bucket.get_batch_size(bucket_id)
            if bucket_id in bucket_last_consumed:
                bucket_last_consumed[bucket_id] += bucket_bs
            else:
                bucket_last_consumed[bucket_id] = bucket_bs

        for i in range(start_iter_idx, num_iters):
            bucket_access_list = bucket_id_access_order[i * self.num_replicas : (i + 1) * self.num_replicas]
            self.last_micro_batch_access_index += self.num_replicas

            bucket_access_boundaries = []
            for bucket_id in bucket_access_list:
                bucket_bs = self.bucket.get_batch_size(bucket_id)
                last_consumed_index = bucket_last_consumed.get(bucket_id, 0)
                bucket_access_boundaries.append([last_consumed_index, last_consumed_index + bucket_bs])

                if bucket_id in bucket_last_consumed:
                    bucket_last_consumed[bucket_id] += bucket_bs
                else:
                    bucket_last_consumed[bucket_id] = bucket_bs

            bucket_id = bucket_access_list[self.rank]
            boundary = bucket_access_boundaries[self.rank]
            cur_micro_batch = bucket_sample_dict[bucket_id][boundary[0] : boundary[1]]

            # Include bucket dimensions in the index consumed by the dataset.
            real_t, real_h, real_w = self.bucket.get_thw(bucket_id)
            cur_micro_batch = [f"{idx}-{real_t}-{real_h}-{real_w}" for idx in cur_micro_batch]
            yield cur_micro_batch

        self.reset()

    def __len__(self) -> int:
        if self._cached_num_total_batch is not None:
            return self._cached_num_total_batch // self.num_replicas
        return self.get_num_batch() // self.num_replicas

    def get_num_batch(self) -> int:
        _, num_total_batch = self.group_by_bucket()
        return num_total_batch

    def clear_cache(self):
        self._cached_bucket_sample_dict = None
        self._cached_num_total_batch = None

    def group_by_bucket(self) -> dict:
        """
        Group the dataset samples into buckets.
        This method will set `self._cached_bucket_sample_dict` to the bucket sample dict.

        Returns:
            dict: a dictionary with bucket id as key and a list of sample indices as value
        """
        if self._cached_bucket_sample_dict is not None:
            return self._cached_bucket_sample_dict, self._cached_num_total_batch

        print(f"Building buckets using {self.num_bucket_build_workers} workers...")
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else self.rank
        bucket_ids = None
        if rank == 0:
            data = self.dataset.data.copy(deep=True)
            data["id"] = data.index
            bucket_ids = data.parallel_apply(
                apply,
                axis=1,
                method=self.bucket.get_bucket_id,
                seed=self.seed + self.epoch,
                num_bucket=self.bucket.num_bucket,
                fps_max=self.dataset.fps_max,
            )
        if distributed:
            dist.barrier()
            bucket_ids = sync_object_across_devices(bucket_ids)
            dist.barrier()

        # Each sample is placed in a bucket with a similar image size.
        bucket_sample_dict = defaultdict(list)
        bucket_ids_np = np.array(bucket_ids)
        valid_indices = np.where(bucket_ids_np != None)[0]
        for i in valid_indices:
            bucket_sample_dict[bucket_ids_np[i]].append(i)

        self._cached_bucket_sample_dict = bucket_sample_dict

        num_total_batch = self.print_bucket_info(bucket_sample_dict)
        self._cached_num_total_batch = num_total_batch

        return bucket_sample_dict, num_total_batch

    def print_bucket_info(self, bucket_sample_dict: dict) -> int:
        """Report bucket occupancy and return the number of complete batches."""
        num_total_samples = num_total_batch = 0
        num_aspect_dict = defaultdict(lambda: [0, 0])
        num_hwt_dict = defaultdict(lambda: [0, 0])
        for k, v in bucket_sample_dict.items():
            size = len(v)
            num_batch = size // self.bucket.get_batch_size(k[:-1])

            num_total_samples += size
            num_total_batch += num_batch

            num_aspect_dict[k[-1]][0] += size
            num_aspect_dict[k[-1]][1] += num_batch
            num_hwt_dict[k[:-1]][0] += size
            num_hwt_dict[k[:-1]][1] += num_batch

        num_aspect_dict = dict(sorted(num_aspect_dict.items(), key=lambda x: x[0]))
        num_hwt_dict = dict(
            sorted(num_hwt_dict.items(), key=lambda x: (get_num_pexels_from_name(x[0][0]), x[0][1]), reverse=True)
        )

        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else self.rank
        if rank == 0 and self.verbose:
            print("Bucket Info:")
            print("Bucket [#sample, #batch] by aspect ratio:")
            for k, v in num_aspect_dict.items():
                print(
                    f"({k}): #sample: {format_numel_str(v[0])}, "
                    f"#batch: {format_numel_str(v[1])}"
                )
            print("Bucket by HxWxT:")
            for k, v in num_hwt_dict.items():
                print(
                    f"{k}: #sample: {format_numel_str(v[0])}, "
                    f"#batch: {format_numel_str(v[1])}"
                )
            print("--------------------------------")
            print(f"#non-empty buckets: {len(bucket_sample_dict)}")
            print(
                f"#training sample: {format_numel_str(num_total_samples)}, "
                f"#training batch: {format_numel_str(num_total_batch)}"
            )
        return num_total_batch

    def reset(self):
        self.last_micro_batch_access_index = 0

    def set_epoch(self, epoch: int) -> None:
        # Lightning restarts its epoch counter at zero for our manual resume.
        effective_epoch = epoch + getattr(self, "_resume_epoch_offset", 0)
        pending = getattr(self, "_pending_resume_position", None)
        if effective_epoch == self.epoch:
            if pending is not None:
                self.last_micro_batch_access_index = pending
            self._pending_resume_position = None
            return
        super().set_epoch(effective_epoch)
        self.clear_cache()
        self.reset()
        if pending is not None and effective_epoch == self._resume_epoch_offset:
            self.last_micro_batch_access_index = pending
        self._pending_resume_position = None

    def set_step(self, start_step: int):
        self.last_micro_batch_access_index = start_step * self.num_replicas

    def state_dict(self, num_steps: int) -> dict:
        # Prefetching can advance iteration beyond completed training batches.
        return {"seed": self.seed, "epoch": self.epoch, "last_micro_batch_access_index": num_steps * self.num_replicas}

    def load_state_dict(self, state_dict: dict) -> None:
        self.seed = int(state_dict.get("seed", self.seed))
        self.epoch = int(state_dict.get("epoch", self.epoch))
        self.last_micro_batch_access_index = int(
            state_dict.get("last_micro_batch_access_index", 0)
        )
        self._resume_epoch_offset = self.epoch
        self._pending_resume_position = self.last_micro_batch_access_index
        self.clear_cache()


def get_seed_worker(seed):
    """Build the deterministic worker initializer used by training."""

    def seed_worker(worker_id):
        # DataLoader workers inherit the main process signal mask. Restore the
        # shutdown signals so workers terminate cleanly when training exits.
        try:
            import signal as _signal

            if hasattr(_signal, "pthread_sigmask"):
                _signal.pthread_sigmask(
                    _signal.SIG_UNBLOCK,
                    {
                        signal
                        for signal in (
                            getattr(_signal, name, None)
                            for name in ("SIGTERM", "SIGINT", "SIGHUP")
                        )
                        if signal is not None
                    },
                )
            _signal.signal(_signal.SIGTERM, _signal.SIG_DFL)
        except Exception:
            pass

        if seed is None:
            return

        worker_seed = torch.initial_seed() % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    return seed_worker


def collate_fn_default(batch):
    """Collate vpysano samples using PyTorch's default behavior."""
    return torch.utils.data.default_collate(batch)


def prepare_dataloader(
    dataset,
    shuffle=False,
    seed=1024,
    drop_last=False,
    pin_memory=False,
    num_workers=0,
    process_group=None,
    bucket_config=None,
    num_bucket_build_workers=1,
    prefetch_factor=None,
):
    """Create the bucketed DataLoader used by vpysano training.

    Accepts ``FluxTextDataset`` and constructs a PyTorch DataLoader with a
    distributed bucket batch sampler.
    """
    if not isinstance(dataset, FluxTextDataset):
        raise ValueError(f"Unsupported dataset type: {type(dataset)}")
    if process_group is None:
        raise ValueError("process_group must contain the distributed size and rank")
    batch_sampler = BucketBatchSampler(
        dataset,
        bucket_config,
        num_replicas=process_group.get("size"),
        rank=process_group.get("rank"),
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
        verbose=True,
        num_bucket_build_workers=num_bucket_build_workers,
    )
    dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        worker_init_fn=get_seed_worker(seed),
        pin_memory=pin_memory,
        num_workers=num_workers,
        collate_fn=collate_fn_default,
        prefetch_factor=prefetch_factor,
    )
    return dataloader, batch_sampler
