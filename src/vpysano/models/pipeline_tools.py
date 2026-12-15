"""Image/text encoding and optional on-disk latent caching for FLUX.2 Klein.

Encoding uses the Diffusers pipeline's packing, normalization, and position-ID helpers.
"""

from diffusers.pipelines import Flux2KleinPipeline
from diffusers.utils import logging
from diffusers.pipelines.flux2.pipeline_flux2_klein import logger
import hashlib
import os
import threading
import time
import torch
from torch import Tensor

from .conditioning import ensure_vae_image_range


def encode_images(pipeline: Flux2KleinPipeline, images: Tensor, generator=None):
    """Return packed VAE tokens and position IDs for a batch of images.

    Accept BCHW tensors or individual CHW/HWC images. Single images are batched;
    image range is inferred by ``ensure_vae_image_range``. Encoding uses the
    pipeline execution device and VAE dtype. Callers control gradient tracking.
    """
    if images.ndim == 3:
        if not isinstance(images, Tensor):
            images = torch.as_tensor(images)
        if images.shape[-1] in (1, 3, 4):
            images = images.permute(2, 0, 1).unsqueeze(0)
        else:
            images = images.unsqueeze(0)
    if images.ndim != 4:
        raise ValueError(f"Expected images with 4 dims (B,C,H,W), got ndim={images.ndim}.")
    images = ensure_vae_image_range(images)
    images = images.to(pipeline._execution_device).to(pipeline.vae.dtype)
    latents = pipeline._encode_vae_image(images, generator=generator)
    images_tokens = pipeline._pack_latents(latents)
    images_ids = pipeline._prepare_latent_ids(latents)
    return images_tokens, images_ids


def _cache_safe_tag(tag: str) -> str:
    """Convert a cache tag to a directory-safe name."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(tag or "image"))


# Manually increment when changing the encoding format or normalization.
VAE_CACHE_VERSION = "flux2klein_vae_v2"


def vae_cache_key(
    identity: str,
    *,
    tag: str,
    height: int,
    width: int,
    version: str = VAE_CACHE_VERSION,
) -> str:
    """Hash identity, tag, resolution, and cache-format version.

    Pixel contents and VAE weights are not fingerprinted. Use a fresh cache
    directory after changing source images, preprocessing, or the VAE. Only
    deterministic image inputs are suitable; augmented glyphs and masked
    references must be encoded live.
    """
    payload = f"{version}|{tag}|{identity}|{int(height)}x{int(width)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def vae_cache_path(cache_dir: str, tag: str, key: str) -> str:
    """Locate an entry under a tag directory and two-character hash shard."""
    safe_tag = _cache_safe_tag(tag)
    return os.path.join(cache_dir, safe_tag, key[:2], f"{key}.pt")


def cache_entry_present(path: str) -> bool:
    """Check that an entry is nonempty; this does not validate its contents."""
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


def purge_stale_cache_temps(cache_dir: str, older_than_seconds: float = 3600.0) -> int:
    """Delete cache files containing ``.tmp.`` older than the threshold.

    Returns the number removed. Use only a dedicated cache directory; age is a
    cleanup heuristic, not proof that a writer has exited.
    """
    if not cache_dir or not os.path.isdir(cache_dir):
        return 0
    now = time.time()
    removed = 0
    for root, _dirs, files in os.walk(cache_dir):
        for name in files:
            if ".tmp." not in name:
                continue
            candidate = os.path.join(root, name)
            try:
                if now - os.path.getmtime(candidate) > older_than_seconds:
                    os.remove(candidate)
                    removed += 1
            except OSError:
                continue
    return removed


def _atomic_torch_save(obj, path: str):
    """Serialize beside the destination, then replace the final file atomically."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _stat_bucket(stats: dict | None, tag: str) -> dict | None:
    """Get or initialize per-tag counters when statistics collection is enabled."""
    if stats is None:
        return None
    return stats.setdefault(
        _cache_safe_tag(tag),
        {"hits": 0, "misses": 0, "errors": 0, "writes": 0, "seconds": 0.0},
    )


def encode_images_cached(
    pipeline: Flux2KleinPipeline,
    images: Tensor,
    *,
    cache_dir: str | None,
    cache_tag: str = "image",
    identities=None,
    generator=None,
    stats: dict | None = None,
):
    """Return VAE tokens and IDs, reusing per-image entries when available.

    Inputs follow ``encode_images``. ``identities`` supplies one stable source
    path per image; missing or mismatched identities bypass the cache. Misses
    are encoded together and stored on CPU. Returned tensors retain the device
    types recorded during encoding. Optional ``stats`` collects per-tag counters.
    Cache files use PyTorch serialization and must come from a trusted directory.
    """
    if not cache_dir or not identities:
        return encode_images(pipeline, images, generator=generator)

    if images.ndim == 3:
        if not isinstance(images, Tensor):
            images = torch.as_tensor(images)
        if images.shape[-1] in (1, 3, 4):
            images = images.permute(2, 0, 1).unsqueeze(0)
        else:
            images = images.unsqueeze(0)
    if images.ndim != 4:
        raise ValueError(f"Expected images with 4 dims (B,C,H,W), got ndim={images.ndim}.")

    batch = images.shape[0]
    identities = list(identities)
    if len(identities) != batch:
        # Without one identity per image, encode without caching.
        return encode_images(pipeline, images, generator=generator)

    height, width = int(images.shape[2]), int(images.shape[3])
    safe_tag = _cache_safe_tag(cache_tag)
    stat = _stat_bucket(stats, safe_tag)
    start = time.perf_counter()
    device = pipeline._execution_device

    tokens: list = [None] * batch
    ids: list = [None] * batch
    missing: list = []
    # Default placement when an entry does not specify output device types.
    token_device_type = "cuda"
    id_device_type = "cpu"

    for idx in range(batch):
        key = vae_cache_key(identities[idx], tag=safe_tag, height=height, width=width)
        path = vae_cache_path(cache_dir, safe_tag, key)
        entry = None
        if cache_entry_present(path):
            try:
                entry = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                entry = None
                if stat is not None:
                    stat["errors"] += 1
        if entry is None:
            missing.append((idx, key, path))
        else:
            tokens[idx] = entry["tokens"]
            ids[idx] = entry["ids"]
            token_device_type = entry.get("token_device_type", token_device_type)
            id_device_type = entry.get("id_device_type", id_device_type)
            if stat is not None:
                stat["hits"] += 1

    # Encode cache misses together, preserving their original batch positions.
    if missing:
        miss_idx = [item[0] for item in missing]
        miss_images = images[miss_idx]
        encoded_tokens, encoded_ids = encode_images(pipeline, miss_images, generator=generator)
        # Preserve each output's native device type, including CPU position IDs.
        native_token_device = encoded_tokens.device.type
        native_id_device = encoded_ids.device.type
        token_device_type = native_token_device
        id_device_type = native_id_device
        for slot, (idx, key, path) in enumerate(missing):
            token_cpu = encoded_tokens[slot : slot + 1].detach().to("cpu")
            id_cpu = encoded_ids[slot : slot + 1].detach().to("cpu")
            tokens[idx] = token_cpu
            ids[idx] = id_cpu
            try:
                _atomic_torch_save(
                    {
                        "tokens": token_cpu,
                        "ids": id_cpu,
                        "tag": safe_tag,
                        "identity": identities[idx],
                        "height": height,
                        "width": width,
                        "version": VAE_CACHE_VERSION,
                        "token_device_type": native_token_device,
                        "id_device_type": native_id_device,
                    },
                    path,
                )
                if stat is not None:
                    stat["writes"] += 1
            except Exception:
                if stat is not None:
                    stat["errors"] += 1
            if stat is not None:
                stat["misses"] += 1

    # Restore native placement from CPU cache storage.
    token_device = device if token_device_type == "cuda" else "cpu"
    id_device = device if id_device_type == "cuda" else "cpu"
    out_tokens = torch.cat([t.to(token_device) for t in tokens], dim=0)
    out_ids = torch.cat([i.to(id_device) for i in ids], dim=0)

    if stat is not None:
        stat["seconds"] += time.perf_counter() - start

    return out_tokens, out_ids


def prepare_text_input(pipeline: Flux2KleinPipeline, prompts, max_sequence_length=512):
    """Return prompt embeddings and text IDs for a string or batch of strings.

    Temporarily suppress pipeline messages below ERROR and restore the logger
    level on exit. Sequence length is passed to the pipeline text encoder.
    """
    previous_level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        prompt_embeds, text_ids = pipeline.encode_prompt(
            prompt=prompts,
            prompt_embeds=None,
            device=pipeline.device,
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length,
        )
    finally:
        logger.setLevel(previous_level)
    return prompt_embeds, text_ids
