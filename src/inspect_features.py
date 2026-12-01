"""Contact sheet of sampled moments with flow and estimated heading drawn on, plus usability stats.

Usage: python -I src/inspect_features.py outputs/features data/raw outputs/heading_check.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

GRID_W, GRID_H = 32, 18
MIN_RADIAL, MIN_SPEED = 0.6, 0.02


def usable(motion):
    cx, cy, radial, _, speed, _ = motion.T
    return (radial > MIN_RADIAL) & (speed > MIN_SPEED) & (cx > 0.2) & (cx < 0.8) & (cy > 0.2) & (cy < 0.8)


def frame_at(clip, t):
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    return cv2.resize(frame, (640, 360)) if ok else None


def annotate(frame, grids, i, row, t):
    mean_flow = grids[i:i + 5].mean(0)
    for gy in range(0, GRID_H, 2):
        for gx in range(0, GRID_W, 2):
            x, y = (gx + 0.5) / GRID_W * 640, (gy + 0.5) / GRID_H * 360
            u, v = mean_flow[gy, gx] * 640 * 0.25
            cv2.arrowedLine(frame, (int(x), int(y)), (int(x + u), int(y + v)), (0, 255, 255), 1, tipLength=0.3)
    cx, cy, radial, _, speed, pan = row
    if np.isfinite(cx):
        cv2.circle(frame, (int(cx * 640), int(cy * 360)), 9, (0, 0, 255), 2)
    label = f"t={t:.0f}s rad={radial:.2f} sp={speed:.3f} pan={pan:.3f}"
    cv2.putText(frame, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(frame, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    for path in sorted(args.features.glob("*.npz")):
        city = path.stem
        data = np.load(path)
        motion, grids, t = data["motion"], data["grids"], data["t_motion"]
        good = usable(motion)
        cx, cy, radial, _, speed, pan = motion.T
        print(f"{city:10s} usable {good.mean():5.1%}  median speed {np.median(speed):.3f}  "
              f"radial>0.6 {(radial > 0.6).mean():5.1%}  heading x {np.nanmedian(cx):.2f} y {np.nanmedian(cy):.2f}")
        # Two moments we would keep and two we would reject, to see whether the gate is sensible.
        picks = list(rng.choice(np.flatnonzero(good), 2)) if good.any() else []
        picks += list(rng.choice(np.flatnonzero(~good), 2)) if (~good).any() else []
        tiles = []
        for i in picks:
            frame = frame_at(args.raw / city / "clip.mp4", t[i])
            if frame is not None:
                tiles.append(annotate(frame, grids, i, motion[i], t[i]))
        while len(tiles) < 4:
            tiles.append(np.zeros((360, 640, 3), np.uint8))
        rows.append(np.hstack(tiles))
    sheet = np.vstack(rows)
    cv2.imwrite(str(args.out), sheet)
    print("wrote", args.out, sheet.shape)


if __name__ == "__main__":
    main()
