"""Shared paths for the benchmark files."""
import json
from pathlib import Path


def load_lines(data_dir):
    lines = json.loads((Path(data_dir) / "lines.json").read_text(encoding="utf-8"))
    if not lines:
        raise SystemExit(f"no lines in {data_dir}")
    return lines


def stem_of(sample):
    name = sample["img_name"]
    if name.endswith("_0.jpg"):
        return name[:-6]
    return Path(name).stem


def gt_path(data_dir, sample):
    path = Path(data_dir) / "gt512" / f"{stem_of(sample)}.jpg"
    if not path.is_file():
        raise SystemExit(f"missing original photo {path}")
    return path


def pred_path(pred_dir, sample):
    pred_dir = Path(pred_dir)
    stem = stem_of(sample)
    for name in (sample["img_name"], f"{stem}.jpg", f"{stem}.png", f"{stem}_0.jpg", f"{stem}_0.png"):
        path = pred_dir / name
        if path.is_file():
            return path
    raise SystemExit(f"missing prediction for {stem} in {pred_dir}")
