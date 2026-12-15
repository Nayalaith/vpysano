"""Sen.ACC and NED for benchmark lines.

Each line is the text inside one polygon. The crop is a straightened strip of
that polygon. Metrika reads the strip upright and upside down; the reading
with the higher score is kept. Sen.ACC is the fraction of lines whose reading
equals the annotation. NED is the mean of 1 - Levenshtein / (max length + 1e-5).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .data_io import gt_path, load_lines, pred_path


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def crop_line(image, polygon):
    pts = np.round(np.array(polygon, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        x, y, w, h = cv2.boundingRect(pts)
        return image[y:y + max(h, 1), x:x + max(w, 1)]
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    box = cv2.boxPoints(rect).astype(np.float32)
    xs = sorted(box, key=lambda p: p[0])
    left = sorted(xs[:2], key=lambda p: p[1])
    right = sorted(xs[2:], key=lambda p: p[1])
    tl, bl = left
    tr, br = right
    width = max(int(round(max(np.linalg.norm(tl - tr), np.linalg.norm(bl - br)))), 1)
    height = max(int(round(max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br)))), 1)
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (width, height))
    if height > width:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped


def recognize(rec, crops):
    rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
    flipped = [cv2.rotate(c, cv2.ROTATE_180) for c in rgb]
    upright = list(rec.predict(rgb, batch_size=len(rgb)))
    turned = list(rec.predict(flipped, batch_size=len(flipped)))
    texts = []
    for left, right in zip(upright, turned):
        chosen = left if float(left["rec_score"]) >= float(right["rec_score"]) else right
        texts.append(str(chosen["rec_text"]).strip())
    return texts


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {path}")
    if image.shape[0] != 512 or image.shape[1] != 512:
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
    return image


def summarize(records):
    n = len(records)
    exact = sum(r["exact"] for r in records)
    return {
        "lines": n,
        "images": len({r["img_name"] for r in records}),
        "exact": exact,
        "sen_acc": exact / n,
        "ned": sum(r["ned"] for r in records) / n,
    }


def score_source(rec, source, lines, data_dir, pred_dir):
    records = []
    batch = []
    meta = []

    def flush():
        if not batch:
            return
        texts = recognize(rec, batch)
        for (sample, gt), pred in zip(meta, texts):
            dist = levenshtein(pred, gt)
            records.append({
                "img_name": sample["img_name"],
                "subset": sample["subset"],
                "gt": gt,
                "ocr": pred,
                "exact": int(pred == gt),
                "ned": 1.0 - dist / (max(len(pred), len(gt)) + 1e-5),
            })
        batch.clear()
        meta.clear()

    for sample in lines:
        if source == "gt":
            path = gt_path(data_dir, sample)
        else:
            path = pred_path(pred_dir, sample)
        image = load_image(path)
        for text, polygon in zip(sample["texts"], sample["polygons"]):
            batch.append(crop_line(image, polygon))
            meta.append((sample, text.strip()))
            if len(batch) == 16:
                flush()
    flush()
    return records


def main():
    parser = argparse.ArgumentParser(description="Sen.ACC and NED on benchmark lines")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--ocr-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--sources", nargs="+", default=["gt", "pred"], choices=["gt", "pred"])
    args = parser.parse_args()

    from paddlex.inference.models import create_predictor

    lines = load_lines(args.data_dir)
    rec = create_predictor("eslav_PP-OCRv5_mobile_rec", model_dir=str(args.ocr_model), device="cpu")
    summary = {}
    records = {}
    for source in args.sources:
        rows = score_source(rec, source, lines, args.data_dir, args.pred_dir)
        summary[source] = summarize(rows)
        records[source] = rows
        print(source, json.dumps(summary[source], ensure_ascii=False), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.records:
        args.records.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
