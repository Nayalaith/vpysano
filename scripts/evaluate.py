"""Build one evaluation manifest and run selected metrics."""

import argparse
import json

from src.vpysano.evaluation import build_manifest, load_manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("anytext", "vpysano_russian_bench"), default="anytext",
                        help="Select a benchmark; use --benchmark vpysano_russian_bench --help for Russian options")
    parser.add_argument("--manifest", help="Existing JSONL manifest")
    parser.add_argument("--target-dir", help="Ground-truth image directory")
    parser.add_argument("--prediction-dir", help="Generated image directory")
    parser.add_argument("--write-manifest", default="outputs/evaluation_manifest.jsonl")
    parser.add_argument("--metrics", nargs="+", choices=("fid", "lpips", "ocr"), default=("fid", "lpips"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--annotation-json")
    parser.add_argument("--ocr-model")
    return parser.parse_args(argv)


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--benchmark", choices=("anytext", "vpysano_russian_bench"), default="anytext")
    selection, remaining = selector.parse_known_args()
    if selection.benchmark == "vpysano_russian_bench":
        from src.vpysano.evaluation.vpysano_russian_bench.runner import main as russian_main
        return russian_main(remaining)
    args = parse_args(remaining)
    if args.manifest:
        manifest = args.manifest
        load_manifest(manifest)
    else:
        if not args.target_dir or not args.prediction_dir:
            raise ValueError("Provide --manifest or both --target-dir and --prediction-dir")
        manifest = build_manifest(args.target_dir, args.prediction_dir, args.write_manifest)
    results = {"manifest": str(manifest), "samples": len(load_manifest(manifest))}
    if "fid" in args.metrics:
        from src.vpysano.evaluation.anytext.fid import evaluate_fid
        results.update(evaluate_fid(manifest, device=args.device, batch_size=args.batch_size))
    if "lpips" in args.metrics:
        from src.vpysano.evaluation.anytext.lpips import evaluate_lpips
        results.update(evaluate_lpips(manifest, device=args.device, batch_size=args.batch_size))
    if "ocr" in args.metrics:
        if not args.annotation_json or not args.ocr_model:
            raise ValueError("OCR requires --annotation-json and --ocr-model")
        from src.vpysano.evaluation.anytext.ocr import evaluate_ocr
        results.update(evaluate_ocr(
            manifest,
            annotation_json=args.annotation_json,
            ocr_model=args.ocr_model,
        ))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
