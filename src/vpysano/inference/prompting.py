"""Shared training and inference prompts for scene-and-glyph reference editing.

Prompt construction follows Black Forest Labs' FLUX.2 prompting guidelines:
https://docs.bfl.ml/guides/prompting_guide_flux2
"""

from __future__ import annotations

from typing import Any, Iterable


def _as_clean_texts(texts: Any) -> list[str]:
    """Convert scalar/iterable text values to stripped, nonempty strings."""
    if texts is None:
        return []
    if isinstance(texts, str):
        items = [texts]
    elif isinstance(texts, Iterable):
        items = list(texts)
    else:
        items = [str(texts)]

    clean = []
    for item in items:
        text = str(item).strip()
        if text:
            clean.append(text)
    return clean


def extract_sample_texts(batch_texts: Any, index: int) -> list[str]:
    """Extract target strings using the supported batch-layout heuristics.

    A flat string list is treated as one sample's text lines. Nested sequences
    are interpreted as collated line-major data when every line contains the
    requested sample index, otherwise the outer index is used as a fallback.
    """
    if batch_texts is None:
        return []
    if isinstance(batch_texts, str):
        return _as_clean_texts(batch_texts)
    if not isinstance(batch_texts, (list, tuple)):
        return _as_clean_texts(batch_texts)

    if all(isinstance(item, str) for item in batch_texts):
        return _as_clean_texts(batch_texts)

    if all(isinstance(item, (list, tuple)) for item in batch_texts):
        # default_collate transposes per-sample text lists into line-major tuples.
        if batch_texts and all(index < len(item) for item in batch_texts):
            return _as_clean_texts([item[index] for item in batch_texts])
        if index < len(batch_texts):
            return _as_clean_texts(batch_texts[index])

    if index < len(batch_texts):
        return _as_clean_texts(batch_texts[index])
    return _as_clean_texts(batch_texts)


def _quote_texts(texts: list[str]) -> str:
    """Format target strings as a comma-separated, double-quoted prompt fragment."""
    return ", ".join(f'"{text}"' for text in texts)


def build_text_edit_prompt(
    texts: Any,
    fallback_prompt: str | None = None,
) -> str:
    """Build the scene-first, glyph-second instruction from target strings.

    When strings are available, the caption is not included. Otherwise append
    the scene-preservation instruction to ``fallback_prompt``, if provided.
    """
    instruction = (
        "Use the masked reference image as the background source. Preserve the "
        "unmasked background, scene layout, lighting, colors, camera angle, "
        "texture, and non-text details. Edit only the masked text region."
    )
    clean_texts = _as_clean_texts(texts)
    if clean_texts:
        return (
            "Use the first reference image as the scene/background source. "
            "Use the second reference image only as the glyph/layout guide "
            f"for the target text {_quote_texts(clean_texts)}. Replace only "
            "the masked text region, keep the unmasked scene unchanged, and "
            "match the local text style, color, lighting, perspective, and "
            "surface texture."
        )

    fallback = (fallback_prompt or "").strip()
    if fallback:
        return f"{fallback}. {instruction}"
    return instruction


def build_prompt_for_sample(
    batch_texts: Any,
    index: int,
    fallback_prompt: str | None = None,
) -> str:
    """Extract one sample's strings and construct its reference-editing prompt."""
    return build_text_edit_prompt(
        extract_sample_texts(batch_texts, index),
        fallback_prompt=fallback_prompt,
    )


def prepare_prompts_for_batch(
    original_prompts: Any,
    batch_texts: Any,
) -> Any:
    """Build prompts for a string input or a batch of original captions.

    Empty original captions suppress target-string insertion for that sample.
    Returns a string for a string input, otherwise a list of prompt strings.
    """
    if isinstance(original_prompts, str):
        batch_texts = [] if not original_prompts.strip() else batch_texts
        return build_prompt_for_sample(
            batch_texts,
            0,
            fallback_prompt=original_prompts,
        )

    prompts = list(original_prompts)
    return [
        build_prompt_for_sample(
            [] if not str(prompt).strip() else batch_texts,
            index,
            fallback_prompt=prompt,
        )
        for index, prompt in enumerate(prompts)
    ]
