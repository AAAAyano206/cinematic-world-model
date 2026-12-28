"""Recompute same-time boundary support or replay the archived CSV measurements."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import cv2 as cv
import numpy as np

OBJECTS = {1: "yellow", 2: "blue", 3: "vault", 4: "police"}
SIZE = (832, 386)


def frame_support(frame, labels):
    """Return edge density and support for the visible inner object boundaries."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 1.0), 25, 65)
    near = cv.dilate(edges, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))) > 0
    kernel = np.ones((3, 3), np.uint8)
    result = {}
    for object_id, name in OBJECTS.items():
        mask = (labels == object_id).astype(np.uint8)
        inner = mask > cv.erode(mask, kernel)
        count = int(inner.sum())
        if count >= 25:
            result[name] = (count, float(near[inner].mean()))
    return float((edges > 0).mean()), result


def summarize(rows):
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        values[row["version"]][row["object"]].append(float(row["fraction_near_edge"]))
    return {
        version: {
            "support_pct": {name: round(mean(scores) * 100, 2) for name, scores in objects.items()},
            "samples": {name: len(scores) for name, scores in objects.items()},
        }
        for version, objects in values.items()
    }


def video_measure(path, labels):
    if labels.ndim != 3 or len(labels) != 120 or labels.dtype != np.uint8:
        raise ValueError("expected 120 synchronized uint8 ID planes at 30 fps")
    capture = cv.VideoCapture(str(path))
    try:
        fps = capture.get(cv.CAP_PROP_FPS)
        if fps not in (24, 30):
            raise ValueError(f"{path}: expected a 24 or 30 fps decoded video")
        stride = int(fps) // 6
        densities, rows = [], []
        for number in range(23 * stride + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{path}: cannot decode frame {number}")
            if number % stride:
                continue
            mask = cv.resize(labels[(number // stride) * 5], SIZE, interpolation=cv.INTER_NEAREST)
            if frame.shape[1::-1] != SIZE:
                frame = cv.resize(frame, SIZE, interpolation=cv.INTER_AREA)
            density, support = frame_support(frame, mask)
            densities.append(density)
            for name, (pixels, fraction) in support.items():
                rows.append({"version": path.stem, "object": name, "boundary_pixels": pixels,
                             "fraction_near_edge": fraction})
        return {**summarize(rows).get(path.stem, {"samples": {}, "support_pct": {}}),
                "edge_density_pct": round(mean(densities) * 100, 2)}
    finally:
        capture.release()


def main():
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    archive = commands.add_parser("archive")
    archive.add_argument("csv", type=Path)
    video = commands.add_parser("video")
    video.add_argument("ids", type=Path)
    video.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "archive":
        with args.csv.open(newline="") as handle:
            result = summarize(csv.DictReader(handle))
    else:
        with np.load(args.ids, allow_pickle=False) as bundle:
            labels = bundle["ids"]
        if len({path.stem for path in args.videos}) != len(args.videos):
            parser.error("video basenames must be unique")
        result = {path.stem: video_measure(path, labels) for path in args.videos}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
