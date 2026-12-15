"""Frame-rate mapping and distributed synchronization for bucket construction."""

import math
from typing import Any


def map_target_fps(fps: float, max_fps: float) -> tuple[float, int]:
    """Map an input FPS to a value no greater than ``max_fps``."""
    if math.isnan(fps):
        return 0, 1
    if fps < max_fps:
        return fps, 1
    sampling_interval = math.ceil(fps / max_fps)
    new_fps = math.floor(fps / sampling_interval)
    return new_fps, sampling_interval


def sync_object_across_devices(obj: Any, rank: int = 0):
    """Broadcast a picklable object from ``rank`` to all training ranks."""
    import torch.distributed as dist

    object_list = [obj]
    dist.broadcast_object_list(object_list, src=rank, device="cuda")
    return object_list[0]
