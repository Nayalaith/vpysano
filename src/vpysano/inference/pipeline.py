"""FLUX.2 Klein text editing with native scene-and-glyph reference tokens.

Uses the native Diffusers Flux.2 Klein transformer forward with a masked scene
and rendered glyph supplied as ordered image references.
"""

from typing import List, Union, Optional, Dict, Any, Callable

import numpy as np
import torch
from diffusers.pipelines import Flux2KleinPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import (
    compute_empirical_mu,
    retrieve_timesteps,
)
from diffusers.pipelines.flux2.pipeline_output import Flux2PipelineOutput
import torch.nn.functional as F

from .inputs import Condition
from ..models.lora_controller import lora_enabled
from ..models.conditioning import (
    build_masked_reference_image,
    concat_reference_tokens,
    encode_ordered_reference_images,
    slice_target_tokens,
)


def _all_lora_modules(module):
    """Collect adapter layers exposing scale control for optional base inference."""
    wrapped = []
    for child in module.modules():
        if hasattr(child, "scale_layer") and hasattr(child, "active_adapters"):
            wrapped.append(child)
    return tuple(wrapped)


def prepare_params(
    prompt: Union[str, List[str]] = None,
    height: Optional[int] = 512,
    width: Optional[int] = 512,
    num_inference_steps: int = 50,
    sigmas: Optional[List[float]] = None,
    guidance_scale: float = 4.0,
    num_images_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    return_dict: bool = True,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
    callback_on_step_end_tensor_inputs: tuple[str, ...] = ("latents",),
    max_sequence_length: int = 512,
    text_encoder_out_layers: tuple = (9, 18, 27),
    **kwargs: dict,
):
    """Apply generation defaults and return the fixed internal parameter tuple.

    Fields mirror the FLUX.2 Klein call interface. Additional keyword arguments
    are accepted but ignored; this helper does not validate parameter values.
    """
    return (
        prompt,
        height,
        width,
        num_inference_steps,
        sigmas,
        guidance_scale,
        num_images_per_prompt,
        generator,
        latents,
        prompt_embeds,
        output_type,
        return_dict,
        attention_kwargs,
        callback_on_step_end,
        callback_on_step_end_tensor_inputs,
        max_sequence_length,
        text_encoder_out_layers,
    )


def _condition_image_to_tensor(condition_img, device):
    """Convert glyph arrays/tensors to float BCHW on the execution device.

    Supports grayscale, CHW/HWC, and batched layouts. Values with maximum above
    1 are divided by 255; other values retain their existing range.
    """
    if isinstance(condition_img, torch.Tensor):
        image = condition_img.detach().float()
    else:
        image = torch.as_tensor(condition_img).float()
    if image.ndim == 2:
        image = image[None, None]
    elif image.ndim == 3:
        if image.shape[0] in (1, 3):
            image = image[None]
        else:
            image = image.permute(2, 0, 1)[None]
    elif image.ndim == 4 and image.shape[-1] in (1, 3, 4) and image.shape[1] not in (1, 3, 4):
        image = image.permute(0, 3, 1, 2)
    if image.max() > 1.0:
        image = image / 255.0
    return image.to(device)


def _mask_to_bchw_tensor(mask_image, device, size):
    """Convert an edit mask to single-channel BCHW and resize with nearest sampling.

    Accepts 2D, channel-first/last 3D, or batched 4D inputs. Each sample is
    min/max normalized before resizing; constant-valued masks become zero.
    """
    if isinstance(mask_image, torch.Tensor):
        mask = mask_image.detach().float()
    else:
        mask = torch.as_tensor(mask_image).float()

    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        if mask.shape[0] in (1, 3, 4) and mask.shape[-1] not in (1, 3, 4):
            mask = mask[None, :1]
        else:
            mask = mask[..., :1].permute(2, 0, 1)[None]
    elif mask.ndim == 4:
        if mask.shape[1] in (1, 3, 4):
            mask = mask[:, :1]
        elif mask.shape[-1] in (1, 3, 4):
            mask = mask[..., :1].permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Could not infer mask channel dimension from shape={tuple(mask.shape)}")
    else:
        raise ValueError(f"Expected mask with 2, 3, or 4 dims, got ndim={mask.ndim}.")

    mask = mask.to(device)
    mask = mask[:, :1]
    mask = (mask - mask.amin(dim=(1, 2, 3), keepdim=True)) / (
        mask.amax(dim=(1, 2, 3), keepdim=True) - mask.amin(dim=(1, 2, 3), keepdim=True) + 1e-8
    )
    return F.interpolate(mask, size=size, mode="nearest")


@torch.no_grad()
def generate_text_edit(
    pipeline: Flux2KleinPipeline,
    conditions: List[Condition] = None,
    default_lora: Optional[bool] = None,
    **params: dict,
):
    """Generate text edits conditioned on a masked scene and a glyph/layout image.

    ``conditions[0].condition`` is ``[glyph, mask, unmasked_reference]``; further
    conditions are not consumed. Image batches must align with the prompt batch.
    Generation parameters follow ``prepare_params``. ``default_lora=False``
    temporarily sets adapter scales to zero.

    Reference tokens follow noisy target tokens at each denoising step. Guidance
    uses conditional/unconditional passes for non-distilled models when scale > 1.
    A step callback receives ``(pipeline, index, timestep, tensors)`` and returns
    a mapping optionally replacing latents or prompt embeddings.

    Returns ``Flux2PipelineOutput`` or a one-element tuple when ``return_dict``
    is false. ``output_type='latent'`` returns packed latents instead of images.
    """

    self = pipeline
    (
        prompt,
        height,
        width,
        num_inference_steps,
        sigmas,
        guidance_scale,
        num_images_per_prompt,
        generator,
        latents,
        prompt_embeds,
        output_type,
        return_dict,
        attention_kwargs,
        callback_on_step_end,
        callback_on_step_end_tensor_inputs,
        max_sequence_length,
        text_encoder_out_layers,
    ) = prepare_params(**params)

    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor
    self.check_inputs(
        prompt=prompt,
        height=height,
        width=width,
        prompt_embeds=prompt_embeds,
        callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
        guidance_scale=guidance_scale,
    )

    self._guidance_scale = guidance_scale
    self._attention_kwargs = attention_kwargs
    self._interrupt = False

    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    device = self._execution_device

    prompt_embeds, text_ids = self.encode_prompt(
        prompt=prompt,
        prompt_embeds=prompt_embeds,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=max_sequence_length,
        text_encoder_out_layers=text_encoder_out_layers,
    )

    # Non-distilled models use a second, empty-prompt pass for classifier-free guidance.
    do_cfg = guidance_scale > 1 and not bool(getattr(self.config, "is_distilled", False))
    if do_cfg:
        negative_prompt = [""] * len(prompt) if isinstance(prompt, list) else ""
        negative_prompt_embeds, negative_text_ids = self.encode_prompt(
            prompt=negative_prompt,
            prompt_embeds=None,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            text_encoder_out_layers=text_encoder_out_layers,
        )
    else:
        negative_prompt_embeds = None
        negative_text_ids = None

    num_channels_latents = self.transformer.config.in_channels // 4
    latents, latent_image_ids = self.prepare_latents(
        batch_size=batch_size * num_images_per_prompt,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=prompt_embeds.dtype,
        device=device,
        generator=generator,
        latents=latents,
    )

    # Mask the scene before encoding it as the first reference.
    condition_img, hint, imgs = conditions[0].condition

    imgs = self.image_processor.preprocess(imgs, height=height, width=width)
    mask_image = _mask_to_bchw_tensor(
        hint,
        device=imgs.device,
        size=(imgs.shape[2], imgs.shape[3]),
    )
    reference_mask_image = mask_image
    reference_image_for_tokens = build_masked_reference_image(
        imgs, reference_mask_image
    )

    glyph_reference_image = _condition_image_to_tensor(condition_img, device)
    generation_batch_size = int(latents.shape[0])
    if glyph_reference_image.shape[0] == 1 and generation_batch_size > 1:
        glyph_reference_image = glyph_reference_image.expand(
            generation_batch_size, -1, -1, -1
        )
    if glyph_reference_image.shape[0] != generation_batch_size:
        raise ValueError(
            "Glyph reference batch size does not match generation batch size: "
            f"{glyph_reference_image.shape[0]} != {generation_batch_size}"
        )
    encoded_references = encode_ordered_reference_images(
        self,
        [reference_image_for_tokens, glyph_reference_image],
        generator=generator,
    )
    masked_image_latents = encoded_references.latents
    masked_image_ids = encoded_references.image_ids
    masked_image_latents = masked_image_latents.to(self.dtype)

    # Use the pipeline's sequence-length-dependent flow schedule.
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
    if hasattr(self.scheduler.config, "use_flow_sigmas") and self.scheduler.config.use_flow_sigmas:
        sigmas = None
    image_seq_len = latents.shape[1]
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)
    timesteps, num_inference_steps = retrieve_timesteps(
        self.scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    num_warmup_steps = max(
        len(timesteps) - num_inference_steps * self.scheduler.order, 0
    )
    self._num_timesteps = len(timesteps)

    use_lora = True if default_lora is None else bool(default_lora)
    lora_modules = _all_lora_modules(self.transformer)

    # Denoising loop using the native Diffusers Flux.2 forward.
    with lora_enabled(lora_modules, use_lora):
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                if self.config.is_distilled:
                    guidance = None
                elif getattr(self.transformer.config, "guidance_embeds", False):
                    guidance = torch.tensor([guidance_scale], device=device)
                    guidance = guidance.expand(latents.shape[0])
                else:
                    guidance = None

                latent_image_ids = latent_image_ids.to(latents.device)
                masked_image_latents = masked_image_latents.to(latents.device)
                masked_image_ids = masked_image_ids.to(latents.device)
                if masked_image_ids.dtype != latent_image_ids.dtype:
                    masked_image_ids = masked_image_ids.to(latent_image_ids.dtype)
                hidden_cat, latent_image_ids_cat = concat_reference_tokens(
                    latents,
                    latent_image_ids,
                    masked_image_latents,
                    masked_image_ids,
                )

                _fwd_kwargs = dict(
                    hidden_states=hidden_cat,
                    timestep=timestep / 1000,
                    guidance=guidance,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids_cat,
                    joint_attention_kwargs=self.attention_kwargs,
                    return_dict=False,
                )
                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(**_fwd_kwargs)[0]
                noise_pred = slice_target_tokens(
                    noise_pred,
                    latents.size(1),
                )

                if do_cfg:
                    _neg_kwargs = dict(_fwd_kwargs)
                    _neg_kwargs["encoder_hidden_states"] = negative_prompt_embeds
                    _neg_kwargs["txt_ids"] = negative_text_ids
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(**_neg_kwargs)[0]
                    neg_noise_pred = slice_target_tokens(
                        neg_noise_pred,
                        latents.size(1),
                    )
                    noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)

                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()

    if output_type == "latent":
        image = latents
    else:
        # Reverse latent packing and batch normalization before VAE decoding.
        latents = self._unpack_latents_with_ids(latents, latent_image_ids)
        latents_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        latents_bn_std = torch.sqrt(
            self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps
        ).to(latents.device, latents.dtype)
        latents = latents * latents_bn_std + latents_bn_mean
        latents = self._unpatchify_latents(latents)
        image = self.vae.decode(latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)

    self.maybe_free_model_hooks()

    if not return_dict:
        return (image,)
    return Flux2PipelineOutput(images=image)
