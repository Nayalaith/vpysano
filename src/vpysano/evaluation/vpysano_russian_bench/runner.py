"""Run Russian text and image metrics in their respective environments."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .data_io import gt_path, load_lines, pred_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="vpysano Russian bench")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--ocr-model", type=Path)
    parser.add_argument("--ocr-python", default=sys.executable)
    parser.add_argument("--image-python", default=sys.executable)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metrics", choices=("all", "text", "image"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.metrics in {"all", "text"} and args.ocr_model is None:
        parser.error("--ocr-model is required for text metrics")
    data_dir, prediction_dir = args.data_dir.resolve(), args.pred_dir.resolve()
    for sample in load_lines(data_dir):
        gt_path(data_dir, sample)
        pred_path(prediction_dir, sample)
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.parent / (output.stem + "_parts")
    work.mkdir(parents=True, exist_ok=True)
    report = {"data_dir": str(data_dir), "pred_dir": str(prediction_dir)}
    env = os.environ.copy()
    env["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    env.setdefault("PYTHONNOUSERSITE", "1")
    project_root = Path(__file__).resolve().parents[4]
    package = "src.vpysano.evaluation.vpysano_russian_bench"
    common = ["--data-dir", str(data_dir), "--pred-dir", str(prediction_dir)]
    if args.metrics in {"all", "text"}:
        text_output = work / "text.json"
        subprocess.run([
            args.ocr_python, "-m", package + ".text_metrics", *common,
            "--ocr-model", str(args.ocr_model.resolve()),
            "--out", str(text_output), "--records", str(work / "text_records.json"),
        ], check=True, env=env, cwd=project_root)
        report["text"] = json.loads(text_output.read_text(encoding="utf-8"))
    if args.metrics in {"all", "image"}:
        image_output = work / "image.json"
        subprocess.run([
            args.image_python, "-m", package + ".image_metrics", *common,
            "--device", args.device, "--out", str(image_output),
        ], check=True, env=env, cwd=project_root)
        report["image"] = json.loads(image_output.read_text(encoding="utf-8"))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
