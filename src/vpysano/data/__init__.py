"""Dataset and preprocessing utilities used by vpysano.

Dataset classes are loaded lazily so lightweight preprocessing helpers do not
require the full PyTorch/torchvision training stack at import time.
"""

__all__ = ["AnnotatedTextDataset", "FluxTextDataset"]


def __getattr__(name):
    if name in __all__:
        from .dataset import AnnotatedTextDataset, FluxTextDataset

        return {
            "AnnotatedTextDataset": AnnotatedTextDataset,
            "FluxTextDataset": FluxTextDataset,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
