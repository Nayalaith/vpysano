"""LPIPS over the exact entries in an evaluation manifest."""

from PIL import Image

from ..manifest import load_manifest


def evaluate_lpips(manifest_path, *, device="cuda:0", batch_size=64):
    import lpips
    import torch
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    samples = load_manifest(manifest_path)
    transform = Compose([Resize((256, 256)), ToTensor(), Normalize((.5,) * 3, (.5,) * 3)])
    metric = lpips.LPIPS(net="alex").to(device).eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            targets = torch.stack([
                transform(Image.open(item.target_path).convert("RGB")) for item in batch
            ]).to(device)
            predictions = torch.stack([
                transform(Image.open(item.prediction_path).convert("RGB")) for item in batch
            ]).to(device)
            values.extend(metric(targets, predictions).reshape(-1).float().cpu().tolist())
    return {"lpips": float(torch.tensor(values).mean()), "samples": len(samples)}
