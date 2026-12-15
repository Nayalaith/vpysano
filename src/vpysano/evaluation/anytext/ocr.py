"""OCR metrics over the exact entries in an evaluation manifest."""

import json
import math
import os
from functools import lru_cache
from pathlib import Path

from ..manifest import load_manifest


EVALUATION_SIZE = 512
ENGLISH_CHARACTER_DICTIONARY = Path(__file__).parents[1] / "dictionaries" / "en_dict.txt"


def _annotation_index(annotation_json):
    with Path(annotation_json).open(encoding="utf-8") as handle:
        content = json.load(handle)
    records = {}
    for item in content["data_list"]:
        sample_id = Path(item["img_name"]).stem.casefold()
        if sample_id in records:
            raise ValueError(f"Duplicate annotation sample_id: {sample_id}")
        records[sample_id] = item
    return records


def _source_size(record, target_path):
    try:
        width, height = int(record.get("width")), int(record.get("height"))
        if width > 0 and height > 0:
            return width, height
    except (TypeError, ValueError):
        pass
    from PIL import Image

    with Image.open(target_path) as image:
        return image.size


def _scaled_polygon(polygon, source_width, source_height):
    import numpy as np

    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2).copy()
    points[:, 0] *= EVALUATION_SIZE / float(source_width)
    points[:, 1] *= EVALUATION_SIZE / float(source_height)
    return points.astype(np.int32)


def _crop_text_region(image, polygon):
    """Rectify one annotated polygon using the benchmark's crop geometry."""
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from skimage.transform._geometric import _umeyama

    mask = np.zeros((EVALUATION_SIZE, EVALUATION_SIZE), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.reshape(-1, 1, 2)], color=255)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Annotation polygon produced an empty OCR crop")
    rectangle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    box = cv2.boxPoints(rectangle).astype(np.int32)
    x_sorted = sorted(box, key=lambda point: point[0])
    left = sorted(x_sorted[:2], key=lambda point: point[1])
    right = sorted(x_sorted[2:], key=lambda point: point[1])
    top_left, bottom_left = left
    top_right, bottom_right = right
    ordered = np.asarray([top_left, top_right, bottom_right, bottom_left])

    width = max(
        np.linalg.norm(ordered[0] - ordered[1]),
        np.linalg.norm(ordered[2] - ordered[3]),
    )
    height = max(
        np.linalg.norm(ordered[0] - ordered[3]),
        np.linalg.norm(ordered[1] - ordered[2]),
    )
    destination = np.float32(
        [[0, 0], [width, 0], [width, height], [0, height]]
    )
    transform = _umeyama(ordered.astype(np.float32), destination, estimate_scale=True)
    _, image_height, image_width = image.shape
    normalize = np.asarray(
        [[2 / image_width, 0, -1], [0, 2 / image_height, -1], [0, 0, 1]]
    )
    theta = np.linalg.inv(normalize @ transform @ np.linalg.inv(normalize))
    theta = torch.from_numpy(theta[:2]).unsqueeze(0).float()
    grid = functional.affine_grid(
        theta,
        torch.Size([1, image.shape[0], image_height, image_width]),
        align_corners=True,
    )
    crop = functional.grid_sample(image.unsqueeze(0), grid, align_corners=True)
    crop = crop.squeeze(0).clamp(0, 255)
    return crop[:, : max(1, int(height)), : max(1, int(width))]


def _prepare_ocr_input(crop, shape=(3, 48, 320)):
    import torch

    channels, target_height, target_width = shape
    if channels != crop.shape[0]:
        raise ValueError(f"Expected {channels} OCR channels, got {crop.shape[0]}")
    height, width = crop.shape[1:]
    if height > width * 1.2:
        crop = torch.transpose(crop, 1, 2).flip(dims=[1])
        height, width = crop.shape[1:]
    resized_width = min(target_width, int(math.ceil(target_height * width / height)))
    resized = torch.nn.functional.interpolate(
        crop.unsqueeze(0),
        size=(target_height, resized_width),
        mode="bilinear",
        align_corners=True,
    )[0]
    padded = torch.zeros((channels, target_height, target_width), dtype=torch.float32)
    padded[:, :, :resized_width] = resized
    return padded.permute(1, 2, 0).cpu().numpy()


@lru_cache(maxsize=1)
def _load_character_dictionary():
    """Map characters to AnyText English recognizer dictionary IDs."""
    with ENGLISH_CHARACTER_DICTIONARY.open("rb") as handle:
        characters = [line.decode("utf-8").strip("\n").strip("\r\n") for line in handle]
    characters = ["sos"] + characters + [" "]
    return {character: index for index, character in enumerate(characters)}, len(characters) - 1


def _normalized_edit_similarity(prediction, target):
    """Compute English benchmark NED similarity with unknown-to-space mapping."""
    import Levenshtein

    character_ids, unknown_id = _load_character_dictionary()
    predicted_ids = [character_ids.get(character, unknown_id) for character in prediction]
    target_ids = [character_ids.get(character, unknown_id) for character in target]
    return 1.0 - Levenshtein.distance(predicted_ids, target_ids) / (
        max(len(predicted_ids), len(target_ids)) + 1e-5
    )


def _resolve_ocr_model(model):
    expanded = os.path.abspath(os.path.expanduser(str(model)))
    looks_local = os.path.isabs(str(model)) or str(model).startswith((".", "~"))
    if looks_local:
        if not os.path.isdir(expanded):
            raise FileNotFoundError(f"OCR model directory not found: {expanded}")
        return expanded
    return str(model)


def evaluate_ocr(manifest_path, *, annotation_json, ocr_model):
    """Return exact accuracy and dictionary-based English NED similarity."""
    import cv2
    import numpy as np
    import torch
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    from tqdm import tqdm

    samples = load_manifest(manifest_path)
    annotations = _annotation_index(annotation_json)
    missing = [
        sample.sample_id
        for sample in samples
        if sample.sample_id.casefold() not in annotations
    ]
    if missing:
        raise ValueError(
            "Evaluation manifest entries are absent from the annotation JSON: "
            f"{missing[:10]}"
        )

    recognizer = pipeline(
        Tasks.ocr_recognition,
        model=_resolve_ocr_model(ocr_model),
    )
    line_exact = []
    line_ned = []
    sample_exact = []
    sample_ned = []

    for sample in tqdm(samples, desc="OCR evaluation"):
        record = annotations[sample.sample_id.casefold()]
        source_width, source_height = _source_size(record, sample.target_path)
        image = cv2.imread(sample.prediction_path)
        if image is None:
            raise FileNotFoundError(f"Unable to read prediction: {sample.prediction_path}")
        if image.shape[:2] != (EVALUATION_SIZE, EVALUATION_SIZE):
            image = cv2.resize(image, (EVALUATION_SIZE, EVALUATION_SIZE))
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()

        results = []
        for annotation in record.get("annotations", []):
            if not annotation.get("valid", True) or not annotation.get("polygon"):
                continue
            polygon = _scaled_polygon(
                annotation["polygon"], source_width, source_height
            )
            crop = _crop_text_region(image_tensor, polygon)
            prediction = recognizer(_prepare_ocr_input(crop))["text"]
            if isinstance(prediction, (list, tuple)):
                prediction = prediction[0] if prediction else ""
            prediction = str(prediction)
            # The published AnyText OCR protocol evaluates at most 20
            # characters from each annotated line.
            target = str(annotation.get("text", ""))[:20]
            exact = prediction == target
            ned = _normalized_edit_similarity(prediction, target)
            line_exact.append(float(exact))
            line_ned.append(float(ned))
            results.append((exact, ned))

        if results:
            sample_exact.append(float(all(exact for exact, _ in results)))
            sample_ned.append(float(np.mean([ned for _, ned in results])))

    if not line_exact or not sample_exact:
        raise RuntimeError("No valid annotated text regions were evaluated")
    return {
        "ocr_sentence_accuracy": float(np.mean(line_exact)),
        "ocr_ned": float(np.mean(line_ned)),
        "ocr_sample_accuracy": float(np.mean(sample_exact)),
        "ocr_sample_ned": float(np.mean(sample_ned)),
        "ocr_lines": len(line_exact),
        "ocr_samples": len(sample_exact),
    }
