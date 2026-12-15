"""Public training entry point for vpysano."""

import argparse

from src.vpysano.training.trainer import run


def parse_args():
    parser = argparse.ArgumentParser(description="Train a vpysano LoRA")
    parser.add_argument("--config", required=True, help="Training YAML path")
    parser.add_argument(
        "--resume-from-checkpoint",
        help="Full-resume checkpoint directory, or an explicit LoRA .safetensors file for a weights-only restart",
    )
    parser.add_argument(
        "--run-name",
        help="Output run directory name (defaults to timestamp or resumed run)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        config_path=args.config,
        resume_from_checkpoint=args.resume_from_checkpoint,
        run_name=args.run_name,
    )
