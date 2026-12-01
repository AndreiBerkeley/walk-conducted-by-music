"""Build panoramas from camera sweeps by laying thin center strips side by side.

Feature-based stitching assumes a camera rotating in place, which fails on walking footage with
close pedestrians. Taking only a narrow strip from each frame sidesteps that, because each strip
needs to line up with its neighbor over just a few pixels (Peleg's manifold mosaics).

Usage: python -I src/strip_panos.py outputs/pans.json data/raw outputs/strips
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.ndimage import uniform_filter1d

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SRC_W, SRC_H, SRC_FPS = 1920, 1080, 60
FLOW_W, FLOW_H = 480, 270
SCALE = SRC_W / FLOW_W
FEATHER = 6  # pixels of overlap each side of a strip, hides steps between neighbors
PANS_PER_CITY = 4


def read_frames(clip, start, seconds):
    cmd = [FFMPEG, "-v", "quiet", "-ss", f"{start:.3f}", "-i", str(clip), "-t", f"{seconds:.3f}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = SRC_W * SRC_H * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(SRC_H, SRC_W, 3)
    proc.wait()


def center_motion(prev, frame, dis):
    """Shift of the middle of the image, the only part the strips come from."""
    flow = dis.calc(prev, frame, None)
    band = flow[FLOW_H // 8:-FLOW_H // 8, int(FLOW_W * 0.4):int(FLOW_W * 0.6)]
    return float(np.median(band[..., 0])) * SCALE, float(np.median(band[..., 1])) * SCALE


def build(clip, pan):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    strips, motions = [], []
    prev = None
    for frame in read_frames(clip, pan["start"], pan["end"] - pan["start"]):
        small = cv2.cvtColor(cv2.resize(frame, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            motions.append(center_motion(prev, small, dis))
        prev = small
        # Keep a band wide enough for any strip, and let the first pass decide the actual width.
        strips.append(frame[:, SRC_W // 2 - 90:SRC_W // 2 + 90].copy())
    motions = np.array(motions)
    u, v = motions[:, 0], motions[:, 1]

    # Scene moving left means the camera turned right, so new content lands on the right.
    turning_right = pan["direction"] == "right"
    step = np.clip(-u if turning_right else u, 0, 60)
    # Remove head bob, but leave slow changes in camera tilt alone.
    bob = np.cumsum(v)
    bob = bob - uniform_filter1d(bob, 181, mode="nearest")

    width = int(step.sum()) + 200
    canvas = np.zeros((SRC_H, width, 3), np.float32)
    weight = np.zeros((SRC_H, width), np.float32)
    x = 100.0
    positions = np.full(len(step), np.nan)
    for i, s in enumerate(step):
        positions[i] = x if turning_right else width - 100 - x
        if s < 0.2:
            continue
        half = int(np.ceil(s / 2)) + FEATHER
        half = min(half, 90)
        strip = strips[i + 1][:, 90 - half:90 + half].astype(np.float32)
        shift = int(round(bob[i]))
        strip = np.roll(strip, -shift, axis=0)
        ramp = np.minimum(1, (np.minimum(np.arange(2 * half), np.arange(2 * half)[::-1]) + 1) / (FEATHER + 1))
        px = int(round(x if turning_right else width - 100 - x)) - half
        if px < 0 or px + 2 * half > width:
            continue
        canvas[:, px:px + 2 * half] += strip * ramp[None, :, None]
        weight[:, px:px + 2 * half] += ramp[None, :]
        x += s
    columns = np.flatnonzero(weight[SRC_H // 2] > 0)
    if len(columns) < 400:
        return None
    filled = weight[:, columns[0]:columns[-1] + 1]
    image = canvas[:, columns[0]:columns[-1] + 1] / np.maximum(filled, 1e-3)[..., None]
    margin = int(np.ceil(np.abs(bob).max())) + 2
    # Where each source frame's center lands in the panorama, for playing the turn back as video.
    meta = {"positions": positions - columns[0], "bob": bob, "margin": margin, "fps": SRC_FPS, "start": pan["start"]}
    return np.clip(image[margin:-margin], 0, 255).astype(np.uint8), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pans", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-city", type=int, default=PANS_PER_CITY)
    ap.add_argument("--min-sweep", type=float, default=0.0)
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    made = []
    for city, found in json.loads(args.pans.read_text()).items():
        if city in args.skip:
            continue
        for pan in found[:args.per_city]:
            start = time.time()
            if pan["sweep"] < args.min_sweep:
                continue
            built = build(args.raw / city / "clip.mp4", pan)
            name = f"{city}_{round(pan['start'])}"
            if built is None:
                print(f"{name}: too narrow", flush=True)
                continue
            image, meta = built
            cv2.imwrite(str(args.out / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            np.savez(args.out / f"{name}.npz", **meta)
            made.append({"name": name, "city": city, "width": image.shape[1], "height": image.shape[0],
                         "direction": pan["direction"]})
            print(f"{name}: {image.shape[1]}x{image.shape[0]} {pan['direction']} {time.time() - start:.0f}s", flush=True)
    (args.out / "panos.json").write_text(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
