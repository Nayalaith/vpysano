"""Construction of vpysano training datasets and data loaders."""

import os

from .dataset import FluxTextDataset
from .preprocessing import training_text_settings
from .sampler import prepare_dataloader


def build_training_dataset(training_config: dict) -> FluxTextDataset:
    """Build the dataset described by a ``train`` configuration section."""
    dataset_config = training_config["dataset"]
    return FluxTextDataset(
        drop_text_prob=dataset_config["drop_text_prob"],
        drop_image_prob=dataset_config["drop_image_prob"],
        json_paths=dataset_config.get("json_paths"),
        wm_thresh=dataset_config.get("wm_thresh", 0.5),
        allowed_languages=dataset_config.get("allowed_languages"),
        font_path=dataset_config.get("font_path", "./font/Arial_Unicode.ttf"),
        **training_text_settings(dataset_config.get("allowed_languages")),
        target_size=dataset_config.get("target_size"),
        scan_limit=dataset_config.get("scan_limit"),
        missing_image_log_limit=dataset_config.get("missing_image_log_limit", 5),
        accepted_sample_limit=dataset_config.get("accepted_sample_limit"),
    )


def build_training_dataloader(
    training_config: dict,
    dataset: FluxTextDataset,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    num_workers: int | None = None,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = True,
):
    """Build the bucketed loader used by training and data validation."""
    if rank is None:
        rank = int(os.environ.get("RANK", "0"))
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if num_workers is None:
        num_workers = training_config.get("dataloader_workers", 4)

    return prepare_dataloader(
        dataset=dataset,
        num_workers=num_workers,
        seed=training_config.get("seed", 1024),
        shuffle=shuffle,
        drop_last=drop_last,
        pin_memory=pin_memory,
        process_group={"size": world_size, "rank": rank},
        prefetch_factor=(
            training_config.get("prefetch_factor") if num_workers > 0 else None
        ),
        bucket_config=training_config.get("bucket_config"),
        num_bucket_build_workers=training_config.get("num_bucket_build_workers", 1),
    )
