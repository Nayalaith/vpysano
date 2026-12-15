"""Validate real vpysano samples without loading the diffusion model."""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from src.vpysano.data.factory import (
    build_training_dataloader,
    build_training_dataset,
)


REQUIRED_BATCH_KEYS = {
    "image",
    "ref_image",
    "condition",
    "hint",
    "description",
    "texts",
}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--json-path", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--font-path", type=Path)
    parser.add_argument(
        "--limit",
        type=positive_int,
        default=32,
        help="Maximum accepted images loaded per annotation source (1 means one image).",
    )
    parser.add_argument("--batches", type=positive_int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--scan-limit",
        type=positive_int,
        default=10000,
        help="Maximum metadata entries inspected during a smoke test.",
    )
    parser.add_argument("--missing-image-log-limit", type=int, default=5)
    return parser.parse_args()


def require_path(path: Path, label: str, *, directory: bool = False):
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if directory and not path.is_dir():
        raise NotADirectoryError(f"{label} is not a directory: {path}")
    if not directory and not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def apply_overrides(config: dict, args):
    dataset_config = config["train"]["dataset"]
    if (args.json_path is None) != (args.image_root is None):
        raise ValueError("--json-path and --image-root must be provided together")
    if args.json_path is not None:
        dataset_config["json_paths"] = [
            [str(args.json_path), str(args.image_root), 1.0]
        ]
    dataset_config["accepted_sample_limit"] = args.limit
    if args.font_path is not None:
        dataset_config["font_path"] = str(args.font_path)
    dataset_config["scan_limit"] = args.scan_limit
    dataset_config["missing_image_log_limit"] = args.missing_image_log_limit


def validate_paths(config: dict):
    dataset_config = config["train"]["dataset"]
    font_path = Path(dataset_config["font_path"])
    require_path(font_path, "Font")
    for source in dataset_config["json_paths"]:
        require_path(Path(source[0]), "Annotation JSON")
        require_path(Path(source[1]), "Image root", directory=True)


def validate_batch(batch: dict, batch_index: int):
    missing = REQUIRED_BATCH_KEYS.difference(batch)
    if missing:
        raise KeyError(f"Batch {batch_index} is missing keys: {sorted(missing)}")
    shapes = {}
    for key in ("image", "ref_image", "condition", "hint"):
        value = batch[key]
        if not torch.is_tensor(value):
            raise TypeError(f"Batch field {key!r} is not a tensor")
        if not torch.isfinite(value).all():
            raise ValueError(f"Batch field {key!r} contains non-finite values")
        shapes[key] = tuple(value.shape)
    print(f"batch={batch_index} shapes={shapes}")


def main():
    args = parse_args()
    require_path(args.config, "Config")
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    apply_overrides(config, args)
    validate_paths(config)

    seed = int(config["train"].get("seed", 1024))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = build_training_dataset(config["train"])
    if len(dataset) == 0:
        raise RuntimeError("No samples survived dataset preprocessing")
    print(f"dataset_samples={len(dataset)}")

    loader, sampler = build_training_dataloader(
        config["train"],
        dataset,
        rank=0,
        world_size=1,
        num_workers=args.workers,
        shuffle=False,
        drop_last=True,
        pin_memory=False,
    )
    print(f"batches={len(loader)} buckets={len(sampler.bucket)}")
    if len(loader) < args.batches:
        raise RuntimeError(
            f"Requested {args.batches} complete batches, but only {len(loader)} "
            "are available. Increase --limit (and --scan-limit if necessary); "
            "each aspect bucket needs enough images for its configured batch size. "
            "--limit counts images, not batches."
        )

    validated = 0
    for batch_index, batch in enumerate(loader):
        validate_batch(batch, batch_index)
        validated += 1
        if validated >= args.batches:
            break
    if validated < args.batches:
        raise RuntimeError(
            f"Requested {args.batches} batches, but only {validated} were available"
        )
    print(f"data validation passed: {validated} batches")


if __name__ == "__main__":
    main()
