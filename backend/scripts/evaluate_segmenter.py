"""Dice of the app's own adapter on a labelled split, to compare with the training metrics.

docker compose run --rm --no-deps -v ./backend/scripts:/app/scripts:ro -v ./data:/data:ro worker \
    python -m scripts.evaluate_segmenter --model qwen --checkpoint /models/qwen/qwen_seg.pth \
    --images /data/syntax/test/images --masks /data/masks/test
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ADAPTERS = {"unet": "app.unet", "qwen": "app.qwen"}
METRICS = ("dice", "iou", "precision", "recall", "px_acc")


def metrics(prediction, target, smooth=1e-6):
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    tp = np.sum(prediction & target)
    fp = np.sum(prediction & ~target)
    fn = np.sum(~prediction & target)
    tn = np.sum(~prediction & ~target)
    return {
        "dice": (2 * tp + smooth) / (2 * tp + fp + fn + smooth),
        "iou": (tp + smooth) / (tp + fp + fn + smooth),
        "precision": (tp + smooth) / (tp + fp + smooth),
        "recall": (tp + smooth) / (tp + fn + smooth),
        "px_acc": (tp + tn) / (tp + tn + fp + fn + smooth),
    }


def mean(rows):
    return {name: round(float(np.mean([row[name] for row in rows])), 4) for name in METRICS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(ADAPTERS))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    module = __import__(ADAPTERS[args.model], fromlist=["get_segmenter"])
    started = perf_counter()
    segmenter = module.get_segmenter(str(args.checkpoint), "evaluation", args.device, args.threshold)
    print(f"Model loaded in {perf_counter() - started:.1f} s")

    pairs = [(image, args.masks / image.name) for image in sorted(args.images.glob("*.png"))
             if (args.masks / image.name).is_file()]
    if not pairs:
        raise SystemExit("No image-mask pairs found")
    pairs = pairs[:args.limit] if args.limit else pairs

    at_input, at_original, timings = [], [], []
    for index, (image_path, mask_path) in enumerate(pairs, start=1):
        target = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127
        started = perf_counter()
        inputs, size = segmenter.preprocess(image_path)
        mask = segmenter.predict(inputs)
        restored = np.asarray(segmenter.restore_mask(mask, size))
        timings.append(perf_counter() - started)
        resized_target = cv2.resize(target.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
        at_input.append(metrics(mask > 127, resized_target > 0))
        at_original.append(metrics(restored > 127, target))
        if index % 25 == 0 or index == len(pairs):
            print(f"{index}/{len(pairs)}  dice@512={mean(at_input)['dice']:.4f}  {np.mean(timings):.2f} s/image")

    report = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "threshold": args.threshold,
        "n_images": len(pairs),
        "seconds_per_image": round(float(np.mean(timings)), 3),
        "at_512": mean(at_input),
        "at_original_size": mean(at_original),
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
