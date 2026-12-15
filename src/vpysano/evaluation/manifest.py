"""Schema and I/O for the shared evaluation sample set."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class EvaluationSample:
    sample_id: str
    prediction_path: str
    target_path: str

    def validate(self) -> None:
        if not self.sample_id:
            raise ValueError("Evaluation sample_id cannot be empty")
        for label, value in (
            ("prediction", self.prediction_path),
            ("target", self.target_path),
        ):
            if not Path(value).is_file():
                raise FileNotFoundError(f"Missing {label} image for {self.sample_id}: {value}")


def write_manifest(samples, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = list(samples)
    seen = set()
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            sample.validate()
            if sample.sample_id in seen:
                raise ValueError(f"Duplicate evaluation sample_id: {sample.sample_id}")
            seen.add(sample.sample_id)
            handle.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
    if not samples:
        raise ValueError("Evaluation manifest cannot be empty")
    return path


def load_manifest(path, *, validate=True):
    path = Path(path)
    samples = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            sample = EvaluationSample(**json.loads(line))
            if sample.sample_id in seen:
                raise ValueError(f"Duplicate sample_id at {path}:{line_number}: {sample.sample_id}")
            seen.add(sample.sample_id)
            if validate:
                sample.validate()
            samples.append(sample)
    if not samples:
        raise ValueError(f"Evaluation manifest is empty: {path}")
    return samples
