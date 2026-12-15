"""Native FLUX.2 reference conditioning shared by training and inference.

The released English and Russian checkpoints use two ordered FLUX.2 reference
images: the masked scene first and the rendered glyph image second.
"""

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class EncodedReferences:
    """Reference tokens ``[B, N, D]`` and matching position IDs ``[B, N, K]``."""

    latents: Tensor
    image_ids: Tensor


def ensure_vae_image_range(images: Tensor) -> Tensor:
    """Infer image range from extrema and convert to VAE input values.

    Nonnegative values up to 1 are treated as unit-range images; otherwise
    nonnegative values up to 255 are treated as byte-range images. Other inputs
    are returned unchanged. This heuristic cannot distinguish an already
    normalized image whose values all happen to fall within ``[0, 1]``.
    """
    if not torch.is_floating_point(images):
        images = images.float()
    image_min = float(images.detach().amin().cpu())
    image_max = float(images.detach().amax().cpu())
    if image_min >= 0.0 and image_max <= 1.0:
        return images * 2.0 - 1.0
    if image_min >= 0.0 and image_max <= 255.0:
        return images / 127.5 - 1.0
    return images


def build_masked_reference_image(reference_images: Tensor, masks: Tensor) -> Tensor:
    """Apply a BCHW single-channel edit mask to normalized reference images.

    Mask value 1 replaces a pixel with -1 (black); value 0 preserves it.
    Fractional values blend the two. Image and mask batch/spatial sizes must match.
    """
    if reference_images.ndim != 4 or masks.ndim != 4:
        raise ValueError("Reference images and masks must both be BCHW tensors.")
    if masks.shape[1] != 1:
        raise ValueError(f"Expected a single-channel mask, got shape={tuple(masks.shape)}")
    if reference_images.shape[0] != masks.shape[0]:
        raise ValueError("Reference-image and mask batch sizes must match.")
    if reference_images.shape[-2:] != masks.shape[-2:]:
        raise ValueError("Reference-image and mask spatial sizes must match.")
    masks = masks.to(device=reference_images.device, dtype=reference_images.dtype)
    return reference_images * (1 - masks) - masks


def encode_ordered_reference_images(
    pipeline: Any,
    image_batches: Sequence[Tensor],
    generator=None,
) -> EncodedReferences:
    """Encode ordered BCHW reference batches with FLUX.2 position IDs.

    All references must have the same batch size; their spatial sizes may differ.
    Each sample is encoded separately to preserve reference-image IDs. A CHW
    input is treated as a batch of one. ``generator`` may be shared or contain
    one generator per sample. Returns concatenated tokens and IDs per sample.
    """
    if not image_batches:
        raise ValueError("At least one reference-image batch is required.")

    normalized = []
    batch_size = None
    for images in image_batches:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4:
            raise ValueError(
                f"Expected reference images with shape [B,C,H,W], got {tuple(images.shape)}"
            )
        if batch_size is None:
            batch_size = int(images.shape[0])
        elif int(images.shape[0]) != batch_size:
            raise ValueError("All ordered reference-image batches must have the same batch size.")
        normalized.append(
            ensure_vae_image_range(images)
            .to(pipeline._execution_device)
            .to(pipeline.vae.dtype)
        )

    packed_refs = []
    packed_ids = []
    for batch_index in range(batch_size):
        refs_for_sample = [images[batch_index : batch_index + 1] for images in normalized]
        sample_generator = (
            generator[batch_index]
            if isinstance(generator, (list, tuple))
            else generator
        )
        sample_latents, sample_ids = pipeline.prepare_image_latents(
            images=refs_for_sample,
            batch_size=1,
            generator=sample_generator,
            device=pipeline._execution_device,
            dtype=pipeline.vae.dtype,
        )
        if sample_ids.ndim == 2:
            sample_ids = sample_ids.unsqueeze(0)
        if sample_ids.ndim != 3 or sample_ids.shape[0] != 1:
            raise ValueError(
                "Expected one reference-ID batch per sample, got "
                f"shape={tuple(sample_ids.shape)}"
            )
        packed_refs.append(sample_latents)
        packed_ids.append(sample_ids)

    latents = torch.cat(packed_refs, dim=0)
    image_ids = torch.cat(packed_ids, dim=0).to(latents.device)
    return EncodedReferences(latents=latents, image_ids=image_ids)


def concat_reference_tokens(
    target_latents: Tensor,
    target_image_ids: Tensor,
    reference_latents: Tensor,
    reference_image_ids: Tensor,
):
    """Append reference tokens and position IDs after target tokens along axis 1."""
    latents = torch.cat((target_latents, reference_latents), dim=1)
    image_ids = torch.cat((target_image_ids, reference_image_ids), dim=1)
    return latents, image_ids


def slice_target_tokens(
    sequence: Tensor,
    target_token_count: int,
) -> Tensor:
    """Keep the leading target predictions from a target-plus-reference sequence."""
    return sequence[:, : int(target_token_count), :]

