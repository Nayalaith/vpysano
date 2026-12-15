"""Paired LPIPS-Alex and FID between original photos and model predictions.

LPIPS uses AlexNet, each image resized to 256 and normalized to [-1, 1].
FID uses Inception pool3 features (2048). Both sides are compared at the
512 pixel benchmark size.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import lpips
from PIL import Image
from torchvision import transforms
from pytorch_fid.fid_score import calculate_fid_given_paths

from .data_io import gt_path, load_lines, pred_path, stem_of


LPIPS_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


def ensure_512(src, dest):
    image = Image.open(src).convert("RGB")
    if image.size == (512, 512) and src.suffix.lower() in {".jpg", ".jpeg"}:
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        os.symlink(src.resolve(), dest)
        return
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.BILINEAR)
    image.save(dest, quality=95)


def lpips_mean(pairs, model, device):
    scores = []
    batch_a, batch_b = [], []

    def flush():
        if not batch_a:
            return
        a = torch.stack(batch_a).to(device)
        b = torch.stack(batch_b).to(device)
        with torch.no_grad():
            dist = model(a, b).view(-1).detach().cpu()
        scores.extend(float(x) for x in dist)
        batch_a.clear()
        batch_b.clear()

    for gt, pred in pairs:
        batch_a.append(LPIPS_TRANSFORM(Image.open(gt).convert("RGB")))
        batch_b.append(LPIPS_TRANSFORM(Image.open(pred).convert("RGB")))
        if len(batch_a) == 32:
            flush()
    flush()
    return sum(scores) / len(scores)


def fid_value(pairs, device):
    with tempfile.TemporaryDirectory(prefix="bench_fid_") as work:
        work = Path(work)
        gt_dir = work / "gt"
        pred_dir = work / "pred"
        gt_dir.mkdir()
        pred_dir.mkdir()
        for gt, pred in pairs:
            stem = gt.stem
            ensure_512(gt, gt_dir / f"{stem}.jpg")
            ensure_512(pred, pred_dir / f"{stem}.jpg")
        value = calculate_fid_given_paths(
            [str(gt_dir), str(pred_dir)],
            batch_size=32,
            device=device,
            dims=2048,
            num_workers=4,
        )
    return float(value)


def main():
    parser = argparse.ArgumentParser(description="LPIPS and FID for a prediction folder")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    lines = load_lines(args.data_dir)
    seen = {}
    for sample in lines:
        seen.setdefault(stem_of(sample), (gt_path(args.data_dir, sample), pred_path(args.pred_dir, sample)))
    pairs = list(seen.values())

    device = args.device
    model = lpips.LPIPS(net="alex").to(device)
    model.eval()
    print(f"LPIPS n={len(pairs)}", flush=True)
    summary = {
        "images": len(pairs),
        "lpips": lpips_mean(pairs, model, device),
        "fid": None,
    }
    print("FID", flush=True)
    summary["fid"] = fid_value(pairs, device)
    print(json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
