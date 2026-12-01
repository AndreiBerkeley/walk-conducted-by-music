"""Show what the search picked for the quietest and the loudest stretches of the song.

The top row is the footage chosen for the eight quietest shots and the bottom row for the eight
loudest, each taken from the middle of the shot before any color grading.

Usage: python -I src/matching_sheet.py outputs/conduct/plan.json data/raw outputs/conduct/matching_sheet.jpg
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from render import crop, source_frames

PER_ROW = 8
TILE_W, TILE_H = 320, 180


def tile(raw, shot):
    frames = source_frames(raw / shot["city"] / "clip.mp4", (shot["entry_time"] + shot["exit_time"]) / 2, 0.05)
    heading = (np.array(shot["entry_heading"]) + np.array(shot["exit_heading"])) / 2
    image = cv2.resize(crop(next(frames), *heading), (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    frames.close()
    label = f"energy {shot['arousal']:.2f}  {shot['city']}"
    cv2.putText(image, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(image, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    shots = sorted(json.loads(args.plan.read_text())["shots"], key=lambda shot: shot["arousal"])
    rows = [np.hstack([tile(args.raw, shot) for shot in group]) for group in (shots[:PER_ROW], shots[-PER_ROW:])]
    cv2.imwrite(str(args.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
