"""Measure how each clip looks over time: its colors, and what is in the picture.

Color is lightness, colorfulness and warmth. Content is how many people are in view, how much
fine detail the picture has, and how open the view is (the share of it that is sky or far away).
Only keyframes are decoded, about one every five seconds, so a clip takes a few seconds.

Usage: python -I src/footage_look.py data/raw outputs/features outputs/look
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large

sys.path.insert(0, str(Path(__file__).parent))
from render import FFMPEG
from walk_tokens import PERSON_LABEL, PERSON_SCORE

W, H = 640, 360
FAR = 0.15  # depth values under this share of a frame's nearest ones count as far away


def keyframes(clip):
    with tempfile.TemporaryFile() as log:
        cmd = [FFMPEG, "-v", "info", "-skip_frame", "nokey", "-i", str(clip), "-vf", f"scale={W}:{H},showinfo",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, check=True).stdout
        log.seek(0)
        times = [float(t) for t in re.findall(r"pts_time:([\d.]+)", log.read().decode(errors="replace"))]
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(frames) == len(times), (len(frames), len(times))
    return np.array(times), frames


@torch.no_grad()
def people_in(frames, detector):
    counts = []
    for start in range(0, len(frames), 16):
        batch = [torch.from_numpy(f[..., ::-1].copy()).permute(2, 0, 1).float() / 255 for f in frames[start:start + 16]]
        for found in detector(batch):
            counts.append(int(((found["labels"] == PERSON_LABEL) & (found["scores"] > PERSON_SCORE)).sum()))
    return np.array(counts, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("features", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detector = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT).eval()

    for clip in sorted(args.raw.glob("*/clip.mp4")):
        name = clip.parent.name
        times, frames = keyframes(clip)
        small = [cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA) for f in frames]
        lab = np.stack([cv2.cvtColor(f.astype(np.float32) / 255, cv2.COLOR_BGR2Lab) for f in small])
        light = lab[..., 0].mean((1, 2))
        chroma = np.hypot(lab[..., 1], lab[..., 2]).mean((1, 2))
        warm = lab[..., 2].mean((1, 2))  # Lab's b axis runs from blue to yellow
        detail = np.array([np.abs(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_32F)).mean() for f in frames])
        crowd = people_in(frames, detector)

        stored = np.load(args.features / f"{name}.npz")
        depth = stored["depth"]  # the model gives larger values to nearer things, and about zero to the sky
        near = np.percentile(depth, 95, axis=(1, 2), keepdims=True)
        open_ = (depth < FAR * near).mean((1, 2))
        np.savez(args.out / f"{name}.npz", t=times, light=light, chroma=chroma, warm=warm, detail=detail, crowd=crowd,
                 t_open=stored["t_look"], open=open_)
        print(f"{name:12s} {len(times)} keyframes: lightness {light.mean():.0f}, colorfulness {chroma.mean():.1f}, "
              f"warmth {warm.mean():+.1f}, people {crowd.mean():.1f} (most {crowd.max():.0f}), detail {detail.mean():.1f}, "
              f"open {open_.mean():.0%}", flush=True)


if __name__ == "__main__":
    main()
