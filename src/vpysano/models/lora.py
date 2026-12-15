"""PEFT adapter initialization and checkpoint-key normalization."""

from peft import LoraConfig
import re


def normalize_lora_state_dict_keys(state_dict: dict) -> dict:
    """Remove the pipeline prefix and qualify LoRA A/B keys with ``default``.

    Already-qualified keys are preserved. Tensor values are not copied.
    """
    return {
        re.sub(r"(lora_[AB])(?:\.default)?\.", r"\1.default.",
               key.removeprefix("transformer.")): value
        for key, value in state_dict.items()
    }


def initialize_lora_layers(transformer, config: dict):
    """Attach a PEFT adapter and return parameters currently requiring gradients.

    ``config`` is forwarded to ``LoraConfig``. Training subsequently freezes the
    transformer and explicitly enables these parameters in ``configure_optimizers``.
    """
    if not config:
        raise ValueError("A LoRA configuration is required.")
    transformer.add_adapter(LoraConfig(**config))
    return [parameter for parameter in transformer.parameters() if parameter.requires_grad]
