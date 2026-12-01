"""Stitch each city's widest camera sweeps into panoramas.

Usage: python -I src/build_panos.py outputs/features outputs/pans.json data/raw outputs/pano
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FRAME_W, FRAME_H = 1280, 720
PAIR_SECONDS = 0.1
STEP_WIDTHS = 0.22  # sweep between stitched frames, leaving generous overlap
PANS_PER_CITY = 4


def frames_for_pan(clip, grids, pan):
    """Sample the sweep evenly by how far the camera turned, not by time."""
    a, b = int(pan["start"] / PAIR_SECONDS), int(pan["end"] / PAIR_SECONDS)
    u = np.median(grids[a:b].reshape(b - a, -1, 2), axis=1)[:, 0]
    swept = np.cumsum(np.abs(u)) * PAIR_SECONDS
    wanted = sorted({int(np.searchsorted(swept, s)) for s in np.arange(0, swept[-1], STEP_WIDTHS)})
    cmd = [FFMPEG, "-v", "quiet", "-ss", f"{pan['start']:.2f}", "-i", str(clip), "-t", f"{pan['end'] - pan['start']:.2f}",
           "-vf", f"fps={1 / PAIR_SECONDS:.0f},scale={FRAME_W}:{FRAME_H}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = FRAME_W * FRAME_H * 3
    frames, index = [], 0
    keep = set(wanted)
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        if index in keep:
            frames.append(np.frombuffer(buf, np.uint8).reshape(FRAME_H, FRAME_W, 3).copy())
        index += 1
    proc.wait()
    return frames


def trim_borders(pano):
    """Crop away the black regions a stitched panorama leaves around its curved edges."""
    valid = cv2.erode((pano.max(axis=2) > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    tops = valid.argmax(axis=0)
    bottoms = valid.shape[0] - valid[::-1].argmax(axis=0)
    has_pixels = valid.any(axis=0)
    top, bottom = int(np.percentile(tops[has_pixels], 85)), int(np.percentile(bottoms[has_pixels], 15))
    band = valid[top:bottom].all(axis=0)
    columns = np.flatnonzero(band)
    if bottom - top < 200 or len(columns) < 400:
        return None
    # Use the longest unbroken run of fully valid columns.
    splits = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    best = max(splits, key=len)
    return pano[top:bottom, best[0]:best[-1] + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("pans", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pans = json.loads(args.pans.read_text())

    made = []
    for city, found in pans.items():
        grids = np.load(args.features / f"{city}.npz")["grids"]
        count = 0
        for pan in found:
            if count == PANS_PER_CITY:
                break
            start = time.time()
            frames = frames_for_pan(args.raw / city / "clip.mp4", grids, pan)
            stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
            stitcher.setPanoConfidenceThresh(0.5)
            status, pano = stitcher.stitch(frames)
            name = f"{city}_{round(pan['start'])}"
            if status != cv2.Stitcher_OK:
                print(f"{name}: failed with status {status} on {len(frames)} frames", flush=True)
                continue
            trimmed = trim_borders(pano)
            if trimmed is None:
                print(f"{name}: too little valid area, raw {pano.shape}", flush=True)
                continue
            cv2.imwrite(str(args.out / f"{name}.jpg"), trimmed, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"{name}: {len(frames)} frames, {trimmed.shape[1]}x{trimmed.shape[0]}, "
                  f"{pan['direction']}, {time.time() - start:.0f}s", flush=True)
            made.append({"name": name, "city": city, "start": pan["start"], "end": pan["end"],
                         "width": trimmed.shape[1], "height": trimmed.shape[0]})
            count += 1
    (args.out / "panos.json").write_text(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
