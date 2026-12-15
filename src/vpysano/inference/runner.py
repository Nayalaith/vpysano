import argparse
import os
import os.path as osp
import random
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
import torchvision.transforms as T
from tqdm import tqdm
import yaml

from .inputs import Condition, inference_dataset_settings, resolve_dataset_image_root
from .pipeline import generate_text_edit
from .prompting import build_prompt_for_sample
from ..data.dataset import AnnotatedTextDataset
from ..training.checkpointing import load_lora_weights
from ..models.model import VpysanoModel

def get_rank():
    """Return the local process rank from the launcher environment."""
    return int(os.environ.get("LOCAL_RANK", "0"))


class EvaluationShardSampler(Sampler):
    """Partition evaluation indices across ranks without padding or duplicates."""

    def __init__(self, sample_count, rank=0, world_size=1):
        """Assign every world_size-th index starting at the global rank."""
        self.indices = list(range(int(rank), int(sample_count), int(world_size)))

    def __iter__(self):
        """Yield this rank's indices in ascending dataset order."""
        return iter(self.indices)

    def __len__(self):
        """Return this rank's sample count, without distributed padding."""
        return len(self.indices)


class TextEditInferenceDataset(AnnotatedTextDataset):
    """Adapt annotations to square image, glyph, and mask tensors.

    Uses the shared annotation loader and glyph renderer.
    Masks are filled directly from annotation polygons.
    Returned ``image``/``ref_image`` tensors retain the parent image range;
    ``condition`` and ``hint`` are channel-first glyph/mask tensors.
    """

    def __init__(
        self,
        json_path,
        image_root: Optional[str] = None,
        target_size: int = 512,
        glyph_scale: int = 1,
        max_lines: int = -1,
        font_path: str = "./font/Arial_Unicode.ttf",
        max_chars: int = 20,
        allowed_languages=None,
        long_text_policy: str = "truncate",
        min_text_height_at_target=None,
        min_pixels_per_character=None,
        wm_thresh: float = 0.5,
        filter_annotations: bool = True,
        filter_recognition_invalid: bool = False,
    ):
        """Configure annotation filters, image resolution, and glyph font."""
        self.target_size = target_size
        self.to_tensor = T.ToTensor()

        json_root = resolve_dataset_image_root(json_path, image_root)
        json_paths = [[json_path, json_root, 1.0]]

        super().__init__(
            json_paths,
            max_lines=max_lines,
            max_chars=max_chars,
            glyph_scale=glyph_scale,
            percent=1.0,
            wm_thresh=wm_thresh,
            font_path=font_path,
            allowed_languages=allowed_languages,
            long_text_policy=long_text_policy,
            min_text_height_at_target=min_text_height_at_target,
            min_pixels_per_character=min_pixels_per_character,
            target_size=target_size,
            filter_annotations=filter_annotations,
            filter_recognition_invalid=filter_recognition_invalid,
        )

    def draw_pos(self, polygon, fullimg_size):
        """Fill an annotation polygon into a unit-range, single-channel mask."""
        mask = np.zeros(fullimg_size, dtype=np.uint8)
        cv2.fillPoly(mask, [polygon.reshape(-1, 1, 2)], color=255)
        return mask[..., None].astype(np.float32) / 255.0

    def __getitem__(self, item):
        """Return one inference sample from an integer index or bucket-index string."""
        if isinstance(item, str):
            item_idx = int(item.split("-")[0])
            bucket_item = item
        else:
            item_idx = int(item)
            bucket_item = f"{item_idx}-1-{self.target_size}-{self.target_size}"

        item_dict = super().__getitem__(bucket_item)

        image = item_dict['img']
        ref_image = item_dict['refimg']
        description = item_dict['caption']
        texts = item_dict['texts']
        for text in texts:
            description = description.replace('*', text, 1)
        
        if item_dict['glyphs']:
            glyph_img = np.sum(item_dict['glyphs'], axis=0)
            glyph_img = np.tile(glyph_img, (1, 1, 3))
        else:
            glyph_img = np.zeros((self.target_size, self.target_size, 3), dtype=np.float32)

        hint = item_dict['hint']
        hint = np.tile(hint, (1,1,3))

        if image.shape[0] != self.target_size or image.shape[1] != self.target_size:
            image = cv2.resize(image, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)
        if ref_image.shape[0] != self.target_size or ref_image.shape[1] != self.target_size:
            ref_image = cv2.resize(ref_image, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)
        if hint.shape[0] != self.target_size or hint.shape[1] != self.target_size:
            hint = cv2.resize(hint, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST)
        return {
            "img_path": self.data_list[item_idx]["img_path"],
            "image": self.to_tensor(image),
            "ref_image": self.to_tensor(ref_image),
            "condition": self.to_tensor(glyph_img),
            "hint": self.to_tensor(hint),
            "description": description,
            "texts": item_dict['texts'],
        }

def parse_args():
    """Parse benchmark or single-image options; config defaults are resolved in main."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json_path",
        type=str,
        default=None,
        help="json path for evaluation dataset",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default=None,
        help=(
            "Root directory containing benchmark images. Defaults to an imgs "
            "directory beside --json_path."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/inference",
        help="Directory for generated images.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to a safetensors file or a directory containing LoRA weights (e.g. pytorch_lora_weights.safetensors).",
    )
    parser.add_argument(
        '--config_path',
        type=str,
        required=True,
        help="Path to the inference YAML configuration.",
    )
    parser.add_argument(
        "--font_path",
        type=str,
        default=os.environ.get("VPYSANO_FONT_PATH", "./font/Arial_Unicode.ttf"),
        help="Unicode TrueType/OpenType font used to render benchmark glyphs.",
    )
    parser.add_argument(
        '--target_size',
        type=int,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. Defaults to generation.seed in the config.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable stricter deterministic behavior for reproducible eval runs.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Diffusion steps. Defaults to generation.num_inference_steps.",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=None,
        help="Guidance scale. Defaults to generation.guidance_scale.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on number of dataset samples to evaluate.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Images per GPU process. Defaults to generation.batch_size in the config.",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=None,
        help="Single-image mode: path to source RGB image.",
    )
    parser.add_argument(
        "--mask_path",
        type=str,
        default=None,
        help="Single-image mode: path to mask image (white = editable text region).",
    )
    parser.add_argument(
        "--glyph_path",
        type=str,
        default=None,
        help="Single-image mode: path to glyph/condition image.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single-image mode: text prompt used for generation.",
    )
    parser.add_argument(
        "--single_output_name",
        type=str,
        default="single_eval.jpg",
        help="Output filename for single-image mode.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip samples whose output image already exists in output_dir (resume a partial run).",
    )
    parser.add_argument(
        "--save-inputs",
        "--save_inputs",
        dest="save_inputs",
        action="store_true",
        help=(
            "Save source, masked reference, glyph, mask, prediction, and a "
            "comparison grid under output_dir/visuals for inspection."
        ),
    )
    parser.add_argument(
        "--no_lora",
        action="store_true",
        help="Run the base FLUX.2 model with LoRA adapters disabled and without loading LoRA weights.",
    )
    args = parser.parse_args()
    return args

def _is_distributed() -> bool:
    """Check whether the launcher requests more than one process."""
    try:
        return int(os.environ.get("WORLD_SIZE", "1")) > 1
    except Exception:
        return False


def _setup_device_and_dist() -> Tuple[int, int]:
    """Bind the local CUDA device and return global ``(rank, world_size)``.

    Initialize a process group for distributed launches, using NCCL on Linux
    CUDA and Gloo otherwise. Single-process inference does not create a group.
    """
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        if local_rank >= device_count:
            raise RuntimeError(
                f"LOCAL_RANK={local_rank}, but only {device_count} CUDA device(s) are visible. "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
            )
        # Bind the device before the first NCCL collective.
        torch.cuda.set_device(local_rank)

    if _is_distributed() and dist.is_available() and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() and os.name != "nt" else "gloo"
        # Allow uneven shard completion times before the final barrier.
        from datetime import timedelta
        dist.init_process_group(backend=backend, timeout=timedelta(hours=2))
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    return rank, world_size


def _configure_reproducibility(seed: int, rank: int, deterministic: bool) -> None:
    """Seed Python, NumPy, and PyTorch using a rank offset.

    Deterministic mode requests deterministic kernels, with warnings where
    supported; it does not guarantee identical outputs across software/hardware.
    Per-sample diffusion generators are configured separately.
    """
    rank_seed = int(seed) + int(rank)
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(rank_seed)
        torch.cuda.manual_seed_all(rank_seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def _resolve_weights_path(model_path: str) -> str:
    """Resolve an explicit LoRA file or a directory containing recognized weights.

    Prefer standard pipeline filenames. Otherwise require exactly one
    safetensors candidate, rejecting ambiguous directories.
    """
    if model_path is None:
        raise ValueError("--model_path is required.")
    model_path = os.path.expanduser(model_path)
    if os.path.isdir(model_path):
        candidates = [
            osp.join(model_path, "pytorch_lora_weights.safetensors"),
            osp.join(model_path, "transformer_lora_weights.safetensors"),
        ]
        for c in candidates:
            if osp.isfile(c):
                return c
        st_files = [osp.join(model_path, f) for f in os.listdir(model_path) if f.endswith(".safetensors")]
        if len(st_files) == 1:
            return st_files[0]
        if len(st_files) > 1:
            raise ValueError(f"Multiple .safetensors files found in {model_path}; please pass the file path explicitly.")
        raise FileNotFoundError(f"No .safetensors found in directory: {model_path}")
    if not osp.isfile(model_path):
        raise FileNotFoundError(f"LoRA checkpoint not found: {model_path}")
    if not model_path.endswith(".safetensors"):
        raise ValueError("The release inference path requires a .safetensors LoRA checkpoint")
    return model_path


def init_pipeline(args, config):
    """Load the base pipeline and configured adapters, then set transformer eval mode.

    Accepts release inference configs or training configs with ``train.lora_config``.
    ``--no_lora`` skips checkpoint loading; generation also disables adapter scales.
    """
    training_config = config.get("train", {})
    lora_config = training_config.get("lora_config", config.get("lora_config"))
    if lora_config is None:
        raise ValueError("Inference config must define lora_config or train.lora_config")
    trainable_model = VpysanoModel(
        flux_pipe_id=config.get("flux_path", config.get("base_model")),
        lora_config=lora_config,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype=getattr(torch, config["dtype"]),
    )
    
    if args.no_lora:
        if get_rank() == 0:
            print("Running with LoRA disabled: no checkpoint weights loaded.")
    else:
        weights_path = _resolve_weights_path(args.model_path)
        loaded_count = load_lora_weights(trainable_model.transformer, weights_path)
        if get_rank() == 0:
            print(f"Loaded {loaded_count} LoRA tensors from: {weights_path}")

    pipe = trainable_model.flux_pipe
    pipe.transformer.eval()
    
    return pipe

def load_dataset(args, target_size, language):
    """Build benchmark inputs with glyph scale 2 at 1024px, else 1."""
    if target_size == 1024:
        glyph_scale = 2
    else:
        glyph_scale = 1
    dataset = TextEditInferenceDataset(
            args.json_path,
            image_root=args.image_root,
            target_size=target_size,
            glyph_scale=glyph_scale,
            max_lines=-1,
            font_path=args.font_path,
            **inference_dataset_settings(language),
    )
    return dataset


def _to_hwc_numpy(value: Any) -> np.ndarray:
    """Convert tensor/array images to float32 HWC without changing their value range."""
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().float().numpy()
    else:
        array = np.asarray(value)

    if array.ndim == 2:
        array = array[:, :, None]
    elif array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))

    return array.astype(np.float32, copy=False)


def _as_rgb_image(value: Any) -> Image.Image:
    """Convert PIL or normalized tensor/array input to an 8-bit RGB inspection image.

    Negative values trigger conversion from signed to unit range; values are
    then clipped to ``[0, 1]``. This helper is for visualization, not model encoding.
    """
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    array = _to_hwc_numpy(value)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.min() < 0:
        array = (array + 1.0) / 2.0
    array = (np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def _save_input_visuals(
    output_dir: str,
    sample_name: str,
    source: Any,
    reference: Any,
    glyph: Any,
    mask: Any,
    prediction: Any,
) -> None:
    """Save source, masked reference, glyph, mask, prediction, and a horizontal grid.

    Files use ``<sample-stem>_<panel>.png`` under ``output_dir/visuals``. Panels
    are resized to source dimensions. The masked-reference panel is reconstructed
    for inspection, rather than captured from the VAE input tensor.
    """
    visual_dir = os.path.join(output_dir, "visuals")
    os.makedirs(visual_dir, exist_ok=True)
    stem = osp.splitext(osp.basename(sample_name))[0]

    source_image = _as_rgb_image(source)
    size = source_image.size
    reference_image = _as_rgb_image(reference).resize(size, Image.BICUBIC)
    glyph_image = _as_rgb_image(glyph).resize(size, Image.BICUBIC)
    prediction_image = _as_rgb_image(prediction).resize(size, Image.BICUBIC)

    mask_array = _to_hwc_numpy(mask)
    if mask_array.shape[-1] > 1:
        mask_array = mask_array[..., 0]
    else:
        mask_array = mask_array[..., 0]
    mask_image = Image.fromarray(
        (np.clip(mask_array, 0.0, 1.0) * 255.0).round().astype(np.uint8),
        mode="L",
    ).resize(size, Image.NEAREST)
    reference_array = np.asarray(reference_image, dtype=np.float32) / 255.0
    resized_mask = np.asarray(mask_image, dtype=np.float32)[..., None] / 255.0
    masked_reference_image = Image.fromarray(
        (reference_array * (1.0 - resized_mask) * 255.0).round().astype(np.uint8)
    )

    panels = {
        "source": source_image,
        "masked_reference": masked_reference_image,
        "glyph": glyph_image,
        "mask": mask_image,
        "prediction": prediction_image,
    }
    for label, image in panels.items():
        image.save(os.path.join(visual_dir, f"{stem}_{label}.png"))

    grid = Image.new("RGB", (size[0] * len(panels), size[1]), "white")
    for index, image in enumerate(panels.values()):
        grid.paste(image.convert("RGB"), (index * size[0], 0))
    grid.save(os.path.join(visual_dir, f"{stem}_grid.png"))


def _single_image_mode(args) -> bool:
    """Select single-image mode when any individual-edit argument is supplied."""
    return any(
        x is not None for x in (args.image_path, args.mask_path, args.glyph_path, args.prompt)
    )


def _assert_single_mode_args(args) -> None:
    """Require source, mask, glyph, and prompt together for individual edits."""
    required = {
        "--image_path": args.image_path,
        "--mask_path": args.mask_path,
        "--glyph_path": args.glyph_path,
        "--prompt": args.prompt,
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise ValueError(
            "Single-image mode requires all of: "
            + ", ".join(required.keys())
            + f". Missing: {', '.join(missing)}"
        )


def _run_single_image_eval(args, pipe, target_size):
    """Generate and save one square edit from explicit image/mask/glyph inputs.

    Uses the provided prompt and base seed directly. Optional panels are saved
    beside the prediction under ``visuals/``.
    """
    _assert_single_mode_args(args)

    img = Image.open(args.image_path).convert("RGB").resize((target_size, target_size), Image.BICUBIC)
    ref_img = img
    mask = Image.open(args.mask_path).convert("L").resize((target_size, target_size), Image.NEAREST)
    glyph = Image.open(args.glyph_path).convert("RGB").resize((target_size, target_size), Image.BICUBIC)

    mask_np = np.array(mask).astype(np.float32) / 255.0
    hint = np.expand_dims(mask_np, axis=-1)
    condition_img = np.array(glyph).astype(np.float32) / 255.0

    condition = Condition(
        condition=[condition_img, hint, ref_img],
    )
    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
    generator.manual_seed(args.seed)
    res = generate_text_edit(
        pipe,
        prompt=args.prompt,
        conditions=[condition],
        height=target_size,
        width=target_size,
        generator=generator,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        default_lora=not args.no_lora,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, args.single_output_name)
    res.images[0].save(out_path)
    if args.save_inputs:
        _save_input_visuals(
            args.output_dir,
            args.single_output_name,
            ref_img,
            ref_img,
            condition_img,
            hint,
            res.images[0],
        )
    print(f"Single-image result saved to: {out_path}")

def main():
    """Resolve CLI/config settings, load the model, and dispatch inference.

    Dataset mode applies language-specific preprocessing, shards samples, groups
    them into per-process generation batches, and saves predictions by source
    stem. Resume skips existing prediction paths without validating their contents.
    Single-image mode bypasses dataset filtering and glyph rendering.
    """
    args = parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("--max_samples must be positive")
    with open(args.config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    generation_config = config.get("generation", {})
    language = config.get("language", "english")
    inference_dataset_settings(language)
    args.batch_size = int(
        args.batch_size if args.batch_size is not None
        else generation_config.get("batch_size", 1)
    )
    if args.batch_size < 1:
        raise ValueError(f"Generation batch_size must be >= 1, got {args.batch_size}.")
    args.seed = int(
        args.seed if args.seed is not None else generation_config.get("seed", 42)
    )
    args.steps = int(
        args.steps
        if args.steps is not None
        else generation_config.get("num_inference_steps", 50)
    )
    args.guidance_scale = float(
        args.guidance_scale
        if args.guidance_scale is not None
        else generation_config.get("guidance_scale", 4.0)
    )
    if args.steps <= 0:
        raise ValueError("Inference steps must be positive")
    configured_width = int(generation_config.get("width", 512))
    configured_height = int(generation_config.get("height", configured_width))
    if args.target_size is None:
        if configured_width != configured_height:
            raise ValueError(
                "Inference currently requires equal generation.width and generation.height"
            )
        target_size = configured_width
    else:
        target_size = int(args.target_size)
    if target_size <= 0:
        raise ValueError("Target size must be positive")
    if args.model_path is None:
        args.model_path = config.get("checkpoint")
    if not args.no_lora and not args.model_path:
        raise ValueError("Provide --model_path or set checkpoint in the inference config")
    if args.font_path == os.environ.get("VPYSANO_FONT_PATH", "./font/Arial_Unicode.ttf"):
        args.font_path = config.get("font_path", args.font_path)
    args.target_size = target_size
    rank, world_size = _setup_device_and_dist()
    _configure_reproducibility(args.seed, rank, args.deterministic)
    if rank == 0:
        print(
            "Eval architecture: "
            f"no_lora={args.no_lora}, "
            "masked scene + glyph references, suffix token order"
        )
        print("Eval prompt: fixed glyph-reference prompt")
        print(f"Eval guidance scale: guidance_scale={args.guidance_scale}")
        print(
            "Eval reproducibility: "
            f"seed={args.seed}, "
            f"deterministic={args.deterministic}, world_size={world_size}"
        )
        print(f"Eval generation batch size per process: {args.batch_size}")

    pipe = init_pipeline(args, config)

    if _single_image_mode(args):
        _run_single_image_eval(args, pipe, target_size)
        if dist.is_initialized():
            dist.barrier()
        return

    if not args.json_path:
        raise ValueError("Benchmark inference requires --json_path")
    dataset = load_dataset(args, target_size, language)
    print("Dataset length:", len(dataset))
    selected_samples = (
        min(len(dataset), args.max_samples)
        if args.max_samples is not None
        else len(dataset)
    )
    evaluation_sampler = EvaluationShardSampler(
        selected_samples,
        rank=rank,
        world_size=world_size,
    )
    train_loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=evaluation_sampler,
        shuffle=False,
    )
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        pbar = tqdm(total=len(evaluation_sampler), desc="rank 0 generation")
    processed = 0

    def _tensor_to_pil_image(image_tensor_or_pil):
        """Convert CHW image tensors to RGB PIL, preserving PIL inputs as supplied."""
        if isinstance(image_tensor_or_pil, torch.Tensor):
            image_np = image_tensor_or_pil.detach().cpu().permute(1, 2, 0).numpy()
            # Support signed and unit-range image tensors.
            if image_np.min() < 0:
                image_np = (image_np + 1.0) / 2.0
            image_np = (image_np * 255.0).clip(0, 255).astype(np.uint8)
            return Image.fromarray(image_np).convert("RGB")
        return image_tensor_or_pil

    def _sample_from_loader_row(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Prepare one collated sample, output name, and prompt.

        Returns None for an existing prediction when resume is enabled.
        """
        img = _tensor_to_pil_image(data["image"][0])
        ref_img = _tensor_to_pil_image(data["ref_image"][0]) if "ref_image" in data else img

        condition_glyph = _to_hwc_numpy(data["condition"][0])
        hint = _to_hwc_numpy(data["hint"][0])
        condition_glyph = np.clip(condition_glyph, 0.0, 1.0)
        hint = np.clip(hint, 0.0, 1.0)
        prompt = data["description"][0]
        img_path = data["img_path"][0] if isinstance(data["img_path"], (list, tuple)) else data["img_path"]
        img_stem = osp.splitext(osp.basename(img_path))[0]
        img_name = f"{img_stem}_0.jpg"

        if args.resume and os.path.exists(os.path.join(args.output_dir, img_name)):
            return None

        # Match training prompt construction when target strings are available.
        prompt = build_prompt_for_sample(
            data.get("texts"),
            0,
            fallback_prompt=prompt,
        )
        return {
            "img": img,
            "ref_img": ref_img,
            "condition_glyph": condition_glyph,
            "hint": hint,
            "prompt": prompt,
            "img_path": img_path,
            "img_name": img_name,
        }

    def _to_bchw_batch(arrays: List[np.ndarray]) -> torch.Tensor:
        """Stack equal-sized HWC arrays as a contiguous BCHW tensor."""
        return torch.from_numpy(np.stack(arrays, axis=0)).permute(0, 3, 1, 2).contiguous()

    def _run_generation_batch(samples: List[Dict[str, Any]]) -> None:
        """Generate pending samples with individual RNGs and save predictions/panels."""
        nonlocal processed
        if not samples:
            return

        condition_payload = [
            _to_bchw_batch([sample["condition_glyph"] for sample in samples]),
            _to_bchw_batch([sample["hint"] for sample in samples]),
            [sample["ref_img"] for sample in samples],
        ]
        condition = Condition(
            condition=condition_payload,
        )
        generators = [
            torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(args.seed)
            for _ in samples
        ]
        res = generate_text_edit(
            pipe,
            prompt=[sample["prompt"] for sample in samples],
            conditions=[condition],
            height=target_size,
            width=target_size,
            generator=generators,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            default_lora=not args.no_lora,
        )
        os.makedirs(args.output_dir, exist_ok=True)

        for sample, pred_image in zip(samples, res.images):
            pred_image.save(os.path.join(args.output_dir, sample["img_name"]))
            if args.save_inputs:
                _save_input_visuals(
                    args.output_dir,
                    sample["img_name"],
                    sample["img"],
                    sample["ref_img"],
                    sample["condition_glyph"],
                    sample["hint"],
                    pred_image,
                )

        processed += len(samples)
        if rank == 0:
            pbar.update(len(samples))

    pending_samples: List[Dict[str, Any]] = []
    for data in train_loader:
        sample = _sample_from_loader_row(data)
        if sample is None:
            processed += 1
            if rank == 0:
                pbar.update(1)
            continue

        pending_samples.append(sample)
        if len(pending_samples) >= args.batch_size:
            _run_generation_batch(pending_samples)
            pending_samples = []

    if pending_samples:
        _run_generation_batch(pending_samples)
    if rank == 0:
        pbar.close()
    if dist.is_initialized():
        dist.barrier()

if __name__ == '__main__':
    main()



