"""
Traffic light color detector (proof of concept).

Step 1: YOLO (pretrained on COCO) finds traffic lights in an image.
Step 2: Each detected light is cropped out.
Step 3: The crop is converted to HSV and pixels are counted per color.
Step 4: The winning color (or UNKNOWN) is printed.

Usage:
    python traffic_light.py test_images/                       # a folder
    python traffic_light.py test_images/red1.jpg               # one image
    python traffic_light.py test_images/ --labels labels.csv   # also score it
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

#settings
TRAFFIC_LIGHT_CLASS = 9      # COCO class id for "traffic light"
DETECT_CONF = 0.25           # minimum YOLO confidence to keep a detection
MIN_SAT = 100                # ignore washed-out pixels
MIN_VAL = 120                # ignore dark pixels
MIN_COLOR_FRACTION = 0.01    # winning color must cover >= 1% of the crop
DOMINANCE = 0.6              # runner-up must have < 60% of the winner's count

# Green-over-yellow(GY) rule: green hues 
# never come from yellow paint or a yellow lamp, so a good bit of green
# is strong evidence of a lit green lamp even if yellow pixels outnumber it.
GREEN_MIN_PIXELS = 40        # need at least this many green pixels
GREEN_VS_YELLOW = 0.04       # and at least 4% as many as yellow pixels

# OpenCV HSV: hue is 0-179, saturation and value are 0-255.
# Red wraps around the hue scale, so it needs two ranges.
HUE_RANGES = {
    "RED": [(0, 12), (170, 179)],
    "YELLOW": [(15, 35)],
    "GREEN": [(40, 95)],
}
BOX_COLORS = {  # BGR (for results)
    "RED": (0, 0, 255), "YELLOW": (0, 255, 255), "GREEN": (0, 200, 0),
    "UNKNOWN": (200, 200, 200),
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# color step
def classify_color(crop_bgr):
    """Return (label, confidence, pixel_counts) for a cropped traffic light."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    counts = {}
    for name, hue_ranges in HUE_RANGES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for hue_lo, hue_hi in hue_ranges:
            mask |= cv2.inRange(hsv,
                                np.array((hue_lo, MIN_SAT, MIN_VAL)),
                                np.array((hue_hi, 255, 255)))
        counts[name] = int(cv2.countNonZero(mask))

    # `counts' is what gets printed (the raw pixel counts)
    # `scored' is what the decision uses, after the G>Y rule below.
    scored = dict(counts)
    if (counts["GREEN"] >= GREEN_MIN_PIXELS
            and counts["GREEN"] >= GREEN_VS_YELLOW * counts["YELLOW"]
            and counts["GREEN"] > counts["RED"]):
        scored["YELLOW"] = 0

    total_pixels = hsv.shape[0] * hsv.shape[1]
    ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
    (best, best_n), (_, second_n) = ranked[0], ranked[1]

    # Not enough colored pixels at all -> can't tell.
    if best_n / total_pixels < MIN_COLOR_FRACTION:
        return "UNKNOWN", 0.0, counts
    # Two colors too close to call -> can't tell.
    if second_n > DOMINANCE * best_n:
        return "UNKNOWN", 0.0, counts

    confidence = best_n / sum(scored.values())
    return best, confidence, counts


# detection step
def detect_lights(model, image_bgr, conf):
    """Return a list of (x1, y1, x2, y2, det_conf) for traffic lights."""
    results = model(image_bgr, conf=conf, classes=[TRAFFIC_LIGHT_CLASS],
                    verbose=False)
    h, w = image_bgr.shape[:2]
    boxes = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2, float(box.conf[0])))
    return boxes


# pipeline 
def process_image(model, path, conf, save_dir):
    """Run the full pipeline on one image. Returns the image-level label."""
    image = cv2.imread(str(path))
    if image is None:
        print(f"{path.name}: could not read image")
        return "ERROR"

    boxes = detect_lights(model, image, conf)
    if not boxes:
        print(f"{path.name}: no traffic light detected")
        if save_dir:
            cv2.imwrite(str(save_dir / path.name), image)
        return "NO_LIGHT"

    annotated = image.copy()
    best_det_conf, image_label = -1.0, "UNKNOWN"

    for i, (x1, y1, x2, y2, det_conf) in enumerate(boxes, start=1):
        crop = image[y1:y2, x1:x2]
        label, color_conf, counts = classify_color(crop)
        print(f"{path.name}: light {i} -> {label} "
              f"(detector {det_conf:.2f}, color {color_conf:.2f}, "
              f"crop {x2 - x1}x{y2 - y1}px, pixels {counts})")

        # for scoring, does the most confidently detected thats a real color
        # represents the image (unlit / backwards lights are skipped)
        if label != "UNKNOWN" and det_conf > best_det_conf:
            best_det_conf, image_label = det_conf, label

        color = BOX_COLORS[label]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if save_dir:
        cv2.imwrite(str(save_dir / path.name), annotated)
    return image_label


def load_labels(csv_path):
    """Read an answer key: rows of filename,label (RED / YELLOW / GREEN)."""
    labels = {}
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip().lower() != "filename":
                labels[row[0].strip()] = row[1].strip().upper()
    return labels


def collect_images(target):
    target = Path(target)
    if target.is_dir():
        return sorted(p for p in target.iterdir()
                      if p.suffix.lower() in IMAGE_EXTS)
    return [target]


def main():
    parser = argparse.ArgumentParser(description="Traffic light color detector")
    parser.add_argument("input", help="image file or folder of images")
    parser.add_argument("--labels", help="CSV answer key (filename,label)")
    parser.add_argument("--conf", type=float, default=DETECT_CONF,
                        help="YOLO confidence threshold (default 0.25)")
    parser.add_argument("--save-dir", default="results",
                        help="where to save annotated images ('' to skip)")
    args = parser.parse_args()

    images = collect_images(args.input)
    if not images:
        sys.exit("No images found.")

    save_dir = None
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(exist_ok=True)

    model = YOLO("yolov8n.pt")

    predictions = {}
    for path in images:
        predictions[path.name] = process_image(model, path, args.conf, save_dir)

    # scoring against answer key
    if args.labels:
        answers = load_labels(args.labels)
        correct, failures = 0, []
        for name, truth in answers.items():
            guess = predictions.get(name, "MISSING")
            if guess == truth:
                correct += 1
            else:
                failures.append((name, truth, guess))
        total = len(answers)
        print(f"\nAccuracy: {correct}/{total}"
              f" ({100 * correct / total:.0f}%)" if total else "\nNo labels.")
        if failures:
            print("Failures (file, expected, got):")
            for name, truth, guess in failures:
                print(f"  {name}: expected {truth}, got {guess}")


if __name__ == "__main__":
    main()