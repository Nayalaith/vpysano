"""FID over the exact entries in an evaluation manifest."""

from pathlib import Path
import shutil
import tempfile

from ..manifest import load_manifest


def evaluate_fid(manifest_path, *, device="cuda:0", batch_size=50, dims=2048):
    from pytorch_fid.fid_score import calculate_fid_given_paths

    samples = load_manifest(manifest_path)
    with tempfile.TemporaryDirectory(prefix="vpysano_fid_") as temp:
        root = Path(temp)
        target_dir, prediction_dir = root / "target", root / "prediction"
        target_dir.mkdir()
        prediction_dir.mkdir()
        for index, sample in enumerate(samples):
            suffix = Path(sample.target_path).suffix or ".png"
            name = f"{index:08d}{suffix}"
            shutil.copyfile(sample.target_path, target_dir / name)
            shutil.copyfile(sample.prediction_path, prediction_dir / name)
        value = calculate_fid_given_paths(
            [str(target_dir), str(prediction_dir)], batch_size, device, dims, 8
        )
    return {"fid": float(value), "samples": len(samples)}
