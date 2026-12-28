"""Frame transforms from the Cosmos and Forge single-control experiments."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

PALETTE = np.array([
    [70, 130, 180], [255, 190, 30], [0, 92, 225], [160, 60, 170], [0, 0, 142],
    [128, 64, 128], [70, 70, 70], [102, 102, 156], [220, 220, 0], [255, 255, 255],
    [0, 210, 180], [255, 100, 0], [0, 0, 70],
], dtype=np.uint8)


def inverse_depth(depth_m):
    """Encode optical-axis distance in metres with one scale for the whole shot."""
    depth_m = np.asarray(depth_m)
    if np.any(np.isnan(depth_m)) or np.any(depth_m <= 0):
        raise ValueError("depth must be positive; +inf is permitted for far background")
    normalized = np.clip((1 / depth_m - 1 / 130) / (1 / 4 - 1 / 130), 0, 1)
    return np.rint(255 * normalized ** 0.64).astype(np.uint8)


def rebar_depth(left, right, fraction):
    """W2: read depth from channel 2, with visibility chosen at the nearest tick."""
    if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 4:
        raise ValueError("expected two equally sized H x W x 4 Rebar buffers")
    if left.dtype != np.uint8 or right.dtype != np.uint8 or not 0 <= fraction <= 1:
        raise ValueError("expected uint8 buffers and interpolation fraction in [0, 1]")
    picked = left if fraction < 0.5 else right
    visible = picked[..., 3] > 0
    height, width = left.shape[:2]
    rows = np.arange(height, dtype=np.float32)[:, None]
    background = 130 - 124 * np.clip((rows - height * .38) / (height * .62), 0, 1) ** 1.35
    depth = np.broadcast_to(background, (height, width)).copy()
    za = left[..., 2].astype(np.float32) * 65 / 255
    zb = right[..., 2].astype(np.float32) * 65 / 255
    depth[visible] = ((1 - fraction) * za + fraction * zb)[visible]
    return inverse_depth(np.maximum(depth, .1))


def segmentation(ids):
    """Map exact object IDs to the historical RGB control palette."""
    ids = np.asarray(ids)
    if not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= len(PALETTE))):
        raise ValueError("segmentation IDs must be integers in [0, 12]")
    return PALETTE[ids]


def edge_control(bgr):
    return cv.Canny(cv.cvtColor(bgr, cv.COLOR_BGR2GRAY), 75, 155, L2gradient=True)


def fit_control(frame, mode):
    """Match the model canvas while retaining the original framing."""
    if frame.shape[:2] != (624, 1344):
        raise ValueError("expected a 1344 x 624 native control frame")
    canvas = np.zeros((480, 832, *frame.shape[2:]), dtype=frame.dtype)
    method = cv.INTER_NEAREST if mode == "seg" else cv.INTER_AREA
    canvas[47:433] = cv.resize(frame, (832, 386), interpolation=method)
    return canvas


def enhance_depth(depth, ids):
    """W3: preserve existing structure with a high-pass residual and cable band."""
    if depth.shape != ids.shape or depth.ndim != 2 or depth.dtype != np.uint8:
        raise ValueError("expected equally sized H x W depth and IDs, with uint8 depth")
    plane = depth.astype(np.float32)
    high = np.clip(plane - cv.GaussianBlur(plane, (0, 0), 2.2), -6, 6)
    structural = np.isin(ids, [1, 2, 3, 4, 6])
    enhanced = plane.copy()
    enhanced[structural] = np.clip(plane[structural] + high[structural], 0, 255)
    kernel = np.ones((3, 3), np.uint8)
    cable_band = cv.dilate((ids == 6).astype(np.uint8), kernel) > 0
    cable_value = cv.dilate(enhanced.astype(np.uint8), kernel)
    enhanced[cable_band] = np.maximum(enhanced[cable_band], cable_value[cable_band])
    return np.rint(enhanced).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("depth", "seg", "edge", "w2", "w3"))
    parser.add_argument("input", type=Path, help="input frame as NPY")
    parser.add_argument("output", type=Path, help="output frame as NPY")
    parser.add_argument("--ids", type=Path, help="W3 object IDs as NPY")
    parser.add_argument("--right", type=Path, help="W2 next input frame as NPY")
    parser.add_argument("--fraction", type=float, default=0)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    frame = np.load(args.input, allow_pickle=False)
    if args.mode == "w3":
        if args.ids is None:
            parser.error("w3 requires --ids")
        result = enhance_depth(frame, np.load(args.ids, allow_pickle=False))
    elif args.mode == "w2":
        right = frame if args.right is None else np.load(args.right, allow_pickle=False)
        result = rebar_depth(frame, right, args.fraction)
    else:
        transform = {"depth": inverse_depth, "seg": segmentation, "edge": edge_control}[args.mode]
        result = transform(frame)
    np.save(args.output, fit_control(result, args.mode) if args.fit else result)


if __name__ == "__main__":
    main()
