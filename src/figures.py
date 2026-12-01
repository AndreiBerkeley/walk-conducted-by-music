"""Proposal figures for one cut: heading on the full frames, overlays before and after alignment, filmstrip.

Usage: python -I src/figures.py outputs/plan.json data/raw outputs/render/ours.mp4 outputs/figures 1 9
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SRC_W, SRC_H = 1920, 1080
OUT_W, OUT_H, OUT_FPS = 1280, 720, 30


def source_frame(raw, city, t):
    cap = cv2.VideoCapture(str(raw / city / "clip.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read {city} at {t}")
    return frame


def crop(frame, cx, cy):
    x0 = int(np.clip(cx * SRC_W - OUT_W / 2, 0, SRC_W - OUT_W))
    y0 = int(np.clip(cy * SRC_H - OUT_H / 2, 0, SRC_H - OUT_H))
    return frame[y0:y0 + OUT_H, x0:x0 + OUT_W], (x0, y0)


def labeled(image, text):
    image = image.copy()
    cv2.putText(image, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5)
    cv2.putText(image, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return image


def marked(frame, heading):
    """Full source frame with the crop window and heading point drawn on, scaled to output size."""
    image = frame.copy()
    _, (x0, y0) = crop(frame, *heading)
    cv2.rectangle(image, (x0, y0), (x0 + OUT_W, y0 + OUT_H), (255, 255, 255), 3)
    cv2.circle(image, (int(heading[0] * SRC_W), int(heading[1] * SRC_H)), 18, (0, 0, 255), 5)
    return cv2.resize(image, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("cuts", nargs="+", type=int)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text())
    bars = plan["bars"]

    for number in args.cuts:
        a, b = plan["chain"][number - 1], plan["chain"][number]
        frame_a = source_frame(args.raw, a["city"], a["end"])
        frame_b = source_frame(args.raw, b["city"], b["start"])
        plain = cv2.addWeighted(crop(frame_a, 0.5, 0.5)[0], 0.5, crop(frame_b, 0.5, 0.5)[0], 0.5, 0)
        aligned = cv2.addWeighted(crop(frame_a, *a["exit_heading"])[0], 0.5,
                                  crop(frame_b, *b["entry_heading"])[0], 0.5, 0)
        sheet = np.vstack([
            np.hstack([labeled(marked(frame_a, a["exit_heading"]), f"End of shot: {a['city']}"),
                       labeled(marked(frame_b, b["entry_heading"]), f"Start of next shot: {b['city']}")]),
            np.hstack([labeled(plain, "Overlay, center crops"), labeled(aligned, "Overlay, heading-aligned crops")]),
        ])
        cv2.imwrite(str(args.out / f"cut_{number:02d}_alignment.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Output frames either side of the cut, a third of a second apart, then the frames touching it.
        cut_frame = int(round((bars[number] - bars[0]) * OUT_FPS))
        cap = cv2.VideoCapture(str(args.video))
        tiles = []
        for offset in (-20, -10, -1, 0, 10, 20):
            cap.set(cv2.CAP_PROP_POS_FRAMES, cut_frame + offset)
            ok, frame = cap.read()
            if ok:
                small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
                tiles.append(labeled(small, f"{offset / OUT_FPS:+.2f}s"))
        cap.release()
        cv2.imwrite(str(args.out / f"cut_{number:02d}_filmstrip.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote figures for cut", number, a["city"], "to", b["city"])


if __name__ == "__main__":
    main()
