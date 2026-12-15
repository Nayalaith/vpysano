"""Checkpoint artifact helpers used by vpysano training."""

import glob
import json
import os
from contextlib import contextmanager
from pathlib import Path
import tempfile


def validate_checkpoint(checkpoint: str) -> None:
    """Require the completion marker and all artifacts for format-version 2 checkpoints."""
    root = Path(checkpoint)
    state_path = root / "training_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("format_version", 1) >= 2:
            required = (
                "checkpoint_complete.json", "pytorch_lora_weights.safetensors",
                "optimizer.pt", "training_state.json", "sampler_state.json",
            )
            missing = [name for name in required if not (root / name).is_file()]
            if missing:
                raise ValueError(f"Incomplete checkpoint {root}: missing {missing}")


@contextmanager
def checkpoint_directory(checkpoint: str):
    """Publish a checkpoint only after all artifacts have been written.

    A failed save leaves its hidden staging directory for diagnosis. Existing
    checkpoint directories are never overwritten.
    """
    destination = Path(checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    staging = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.incomplete-", dir=destination.parent,
    ))
    yield str(staging)
    required = ("pytorch_lora_weights.safetensors", "optimizer.pt",
                "training_state.json", "sampler_state.json")
    missing = [name for name in required if not (staging / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete checkpoint staging directory {staging}: {missing}")
    (staging / "checkpoint_complete.json").write_text(
        json.dumps({"format_version": 2, "files": list(required)}, indent=2),
        encoding="utf-8",
    )
    os.rename(staging, destination)


def save_run_config(run_dir: str, config: dict) -> str:
    """Preserve the original configuration and record each subsequent launch."""
    import yaml

    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(config, sort_keys=False)
    original = root / "config.yaml"
    try:
        with original.open("x", encoding="utf-8") as handle:
            handle.write(text)
        return str(original)
    except FileExistsError:
        resumes = root / "resume_configs"
        resumes.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="resume_", suffix=".yaml",
            dir=resumes, delete=False,
        ) as handle:
            handle.write(text)
            return handle.name


def save_training_state(checkpoint: str, state: dict) -> str:
    os.makedirs(checkpoint, exist_ok=True)
    path = os.path.join(checkpoint, "training_state.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
    return path


def save_sampler_state(checkpoint: str, sampler, completed_batches: int) -> str | None:
    if sampler is None or not hasattr(sampler, "state_dict"):
        return None
    os.makedirs(checkpoint, exist_ok=True)
    path = os.path.join(checkpoint, "sampler_state.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(sampler.state_dict(completed_batches), handle, indent=2)
    return path


def load_training_state(checkpoint: str) -> dict | None:
    validate_checkpoint(checkpoint)
    path = os.path.join(checkpoint, "training_state.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_sampler_state(checkpoint: str) -> dict | None:
    validate_checkpoint(checkpoint)
    path = os.path.join(checkpoint, "sampler_state.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def find_lora_file(checkpoint: str) -> str:
    if os.path.isfile(checkpoint):
        if not checkpoint.endswith(".safetensors"):
            raise ValueError("LoRA weights must be a .safetensors file")
        return checkpoint
    validate_checkpoint(checkpoint)
    preferred = os.path.join(checkpoint, "pytorch_lora_weights.safetensors")
    if os.path.exists(preferred):
        return preferred
    matches = sorted(glob.glob(os.path.join(checkpoint, "*.safetensors")))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous LoRA weights in {checkpoint}; select an explicit file")
    raise FileNotFoundError(f"No .safetensors file found in {checkpoint}")


def load_lora_weights(transformer, path: str) -> int:
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from ..models.lora import normalize_lora_state_dict_keys

    state_dict = normalize_lora_state_dict_keys(load_file(path))
    expected = normalize_lora_state_dict_keys(get_peft_model_state_dict(transformer))
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    if not expected or missing or unexpected:
        raise ValueError(
            f"LoRA checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    for key, tensor in state_dict.items():
        if tensor.shape != expected[key].shape:
            raise ValueError(f"LoRA shape mismatch for {key}: {tensor.shape} != {expected[key].shape}")
    transformer.load_state_dict(state_dict, strict=False)
    return len(state_dict)


def save_lora_weights(pipeline, transformer, path: str) -> None:
    from peft import get_peft_model_state_dict

    os.makedirs(path, exist_ok=True)
    pipeline.save_lora_weights(
        save_directory=path,
        transformer_lora_layers=get_peft_model_state_dict(transformer),
        safe_serialization=True,
    )


def load_optimizer_state(checkpoint: str, optimizer) -> bool:
    import torch

    validate_checkpoint(checkpoint)
    optimizer_path = os.path.join(checkpoint, "optimizer.pt")
    if not os.path.exists(optimizer_path):
        raise FileNotFoundError(
            f"Full resume requires {optimizer_path}. For a weights-only restart, "
            "pass the explicit LoRA .safetensors file instead of the directory."
        )
    state = torch.load(optimizer_path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state)
    print(f"[resume] Loaded optimizer state from {optimizer_path}")
    return True


def save_optimizer_state(optimizer, path: str) -> str:
    """Save optimizer state or raise, so incomplete checkpoints are visible."""
    import torch

    os.makedirs(path, exist_ok=True)
    optimizer_path = os.path.join(path, "optimizer.pt")
    torch.save(optimizer.state_dict(), optimizer_path)
    print(f"[checkpoint] Saved optimizer state -> {optimizer_path}")
    return optimizer_path
