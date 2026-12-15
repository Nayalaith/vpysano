"""Scoped LoRA activation control for base-model inference comparisons."""

from contextlib import contextmanager

from peft.tuners.tuners_utils import BaseTunerLayer


@contextmanager
def lora_enabled(modules, enabled: bool):
    """Temporarily zero active adapter scales when ``enabled`` is false.

    ``modules`` is an iterable of model modules; only PEFT tuner layers are
    affected. Original active-adapter scales are restored even if inference
    raises. When enabled, scales are left unchanged.
    """
    if enabled:
        yield
        return

    lora_modules = [module for module in modules if isinstance(module, BaseTunerLayer)]
    original_scales = [
        {
            adapter: module.scaling[adapter]
            for adapter in module.active_adapters
        }
        for module in lora_modules
    ]
    try:
        for module in lora_modules:
            module.scale_layer(0)
        yield
    finally:
        for module, scales in zip(lora_modules, original_scales):
            for adapter in module.active_adapters:
                module.scaling[adapter] = scales[adapter]
