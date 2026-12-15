"""Create an exact prediction/target pairing manifest."""

from pathlib import Path

from .manifest import EvaluationSample, write_manifest


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _key(path, *, prediction=False):
    stem = path.stem
    if prediction and stem.endswith("_0"):
        stem = stem[:-2]
    return stem.casefold()


def _images(directory, *, prediction=False):
    result = {}
    for path in Path(directory).iterdir():
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS:
            key = _key(path, prediction=prediction)
            if key in result:
                raise ValueError(f"Ambiguous image name {key!r} in {directory}")
            result[key] = path.resolve()
    return result


def build_manifest(target_dir, prediction_dir, output_path):
    targets = _images(target_dir)
    predictions = _images(prediction_dir, prediction=True)
    missing = sorted(set(targets) - set(predictions))
    extra = sorted(set(predictions) - set(targets))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing predictions={len(missing)} (first: {missing[:5]})")
        if extra:
            details.append(f"extra predictions={len(extra)} (first: {extra[:5]})")
        raise ValueError("Incomplete evaluation pairing: " + "; ".join(details))
    samples = [
        EvaluationSample(key, str(predictions[key]), str(targets[key]))
        for key in sorted(targets)
    ]
    return write_manifest(samples, output_path)
