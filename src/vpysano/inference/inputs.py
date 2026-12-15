"""Inputs used by the fixed vpysano text-editing inference path."""

import os
from typing import Any, Optional


def inference_dataset_settings(language: str) -> dict:
    """Return the annotation preprocessing settings for a checkpoint language."""
    if language not in {"english", "russian"}:
        raise ValueError("Inference language must be 'english' or 'russian'")
    return {
        "filter_recognition_invalid": False,
        "allowed_languages": None,
        "max_chars": 20 if language == "english" else None,
        "long_text_policy": "truncate",
        "wm_thresh": 0.5,
        "filter_annotations": language == "english",
    }


def resolve_dataset_image_root(json_path: str, image_root: Optional[str] = None) -> str:
    """Use an explicit image root or fall back to ``imgs`` beside the JSON file.

    Explicit roots expand ``~`` and are resolved against the working directory.
    This helper resolves paths without checking their existence.
    """
    if image_root:
        return os.path.abspath(os.path.expanduser(image_root))
    return os.path.join(os.path.dirname(os.path.abspath(json_path)), "imgs")


class Condition:
    """Hold ordered ``[glyph_image, edit_mask, scene_reference]`` inputs.

    The scene reference is unmasked on input; generation applies the edit mask.
    Payload elements may represent a single sample or a batch.
    """

    def __init__(self, condition: Any) -> None:
        """Store a non-None payload; shape conversion happens during generation."""
        if condition is None:
            raise ValueError("condition must contain glyph, mask, and reference inputs")
        self.condition = condition
