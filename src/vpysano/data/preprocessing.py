"""Annotation filtering and training text policies."""

from dataclasses import dataclass

import cv2
import numpy as np


def is_allowed_language(language: str, allowed_languages) -> bool:
    """Return whether a dataset language label is enabled."""
    return allowed_languages is None or language in allowed_languages


def training_text_settings(allowed_languages) -> dict:
    """Select training annotation policies from the dataset's language labels."""
    if set(allowed_languages or ()) == {"Russian"}:
        return {
            "max_chars": 24,
            "long_text_policy": "skip_annotation",
            "min_text_height_at_target": 24,
            "min_pixels_per_character": 10,
        }
    return {"max_chars": 20, "long_text_policy": "truncate"}


@dataclass(frozen=True)
class AnnotationFilterConfig:
    """Rules applied to individual text annotations."""

    max_chars: int | None = 20
    long_text_policy: str = "truncate"
    min_text_height_at_target: float | None = None
    min_pixels_per_character: float | None = None
    target_size: float | None = None

    def __post_init__(self):
        if self.long_text_policy not in {"truncate", "skip_annotation"}:
            raise ValueError(
                "long_text_policy must be 'truncate' or 'skip_annotation', "
                f"got {self.long_text_policy!r}"
            )
        geometry_filtering = (
            self.min_text_height_at_target is not None
            or self.min_pixels_per_character is not None
        )
        if geometry_filtering and (self.target_size is None or self.target_size <= 0):
            raise ValueError(
                "target_size must be positive when text geometry filtering is enabled"
            )

    @property
    def skip_samples_without_eligible_annotations(self) -> bool:
        return (
            self.long_text_policy == "skip_annotation"
            or self.min_text_height_at_target is not None
            or self.min_pixels_per_character is not None
        )


def text_geometry_at_target(
    polygon, source_width, source_height, target_size
) -> tuple[float, float] | None:
    """Return the short and long box edges after resizing to ``target_size``."""
    if target_size is None or source_width <= 0 or source_height <= 0:
        return None
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        return None
    points = points.copy()
    points[:, 0] *= float(target_size) / float(source_width)
    points[:, 1] *= float(target_size) / float(source_height)
    edge_a, edge_b = cv2.minAreaRect(points)[1]
    return min(edge_a, edge_b), max(edge_a, edge_b)


def annotation_filter_reason(
    text, polygon, source_width, source_height, config: AnnotationFilterConfig
) -> str | None:
    """Return why an annotation is ineligible, or ``None`` when it is usable."""
    if (
        config.max_chars is not None
        and len(text) > config.max_chars
        and config.long_text_policy == "skip_annotation"
    ):
        return "long_text"
    if (
        config.min_text_height_at_target is None
        and config.min_pixels_per_character is None
    ):
        return None
    geometry = text_geometry_at_target(
        polygon, source_width, source_height, config.target_size
    )
    if geometry is None:
        return "invalid_geometry"
    text_height, text_span = geometry
    if (
        config.min_text_height_at_target is not None
        and text_height < config.min_text_height_at_target
    ):
        return "small_text"
    if (
        config.min_pixels_per_character is not None
        and text_span / max(len(text), 1) < config.min_pixels_per_character
    ):
        return "dense_text"
    return None


def apply_long_text_policy(text: str, config: AnnotationFilterConfig) -> str:
    """Return the supervised text after applying the configured length policy.

    ``skip_annotation`` is enforced by :func:`annotation_filter_reason`; this
    helper preserves eligible strings in that mode and truncates strings to
    ``max_chars`` in ``truncate`` mode.
    """
    if (
        config.max_chars is not None
        and len(text) > config.max_chars
        and config.long_text_policy == "truncate"
    ):
        return text[: config.max_chars]
    return text


__all__ = [
    "AnnotationFilterConfig",
    "annotation_filter_reason",
    "apply_long_text_policy",
    "is_allowed_language",
    "text_geometry_at_target",
    "training_text_settings",
]
