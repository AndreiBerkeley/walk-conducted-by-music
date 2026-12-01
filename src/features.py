"""Per-moment features for one walking clip: heading, flow speed, depth and brightness.

Usage: python -I src/features.py data/raw/venice/clip.mp4 outputs/features/venice.npz
"""
import argparse
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
ASPECT = 9 / 16

# Flow runs at 10 fps so each pair spans 0.1 s, which is long enough to swamp pixel noise.
FLOW_FPS = 10
FLOW_W, FLOW_H = 480, 270
GRID_W, GRID_H = 32, 18
# Averaging 0.5 s of flow covers about one step cycle, so head bob mostly cancels out.
HEADING_PAIRS = 5

DEPTH_FPS = 2
DEPTH_W, DEPTH_H = 518, 294  # the ViT needs multiples of 14
STORE_W, STORE_H = 96, 54
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def read_frames(path, fps, w, h, gray):
    pix, channels = ("gray", 1) if gray else ("rgb24", 3)
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h}:flags=area",
           "-f", "rawvideo", "-pix_fmt", pix, "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * channels
    shape = (h, w) if gray else (h, w, 3)
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(shape)
    proc.wait()


def grid_points():
    xs = (np.arange(GRID_W) + 0.5) / GRID_W
    ys = (np.arange(GRID_H) + 0.5) / GRID_H * ASPECT
    return np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)


def fit_heading(flow, pts):
    """Find the point a flow field radiates from, by intersecting its flow lines.

    Coordinates are in frame widths on both axes. Each cell's flow defines a line through that
    cell, and the focus of expansion is the point closest to all the lines. Reweighting drops
    cells that disagree, which is mostly pedestrians.
    """
    f = flow.reshape(-1, 2)
    mag = np.linalg.norm(f, axis=1)
    keep = mag > 1e-4
    if keep.sum() < 20:
        return np.nan, np.nan, 0.0, 0.0
    p, f, mag = pts[keep], f[keep], mag[keep]
    normals = np.stack([f[:, 1], -f[:, 0]], axis=1) / mag[:, None]
    weights = mag.copy()
    c = np.average(p, axis=0, weights=weights)
    for _ in range(10):
        sw = np.sqrt(weights)[:, None]
        A = normals * sw
        b = (normals * p).sum(1, keepdims=True) * sw
        c = np.linalg.lstsq(A, b, rcond=None)[0].ravel()
        resid = np.abs(((p - c) * normals).sum(1))
        weights = mag / (1 + (resid / 0.03) ** 2)

    r = p - c
    r_len = np.linalg.norm(r, axis=1)
    far = r_len > 0.05  # direction is meaningless right next to the focus
    if far.sum() < 20:
        return c[0], c[1] / ASPECT, 0.0, 0.0
    cos = (r[far] * f[far]).sum(1) / (r_len[far] * mag[far])
    radial = float(np.average(cos, weights=mag[far]))
    expansion = float(np.median((r[far] * f[far]).sum(1) / r_len[far] ** 2))
    return c[0], c[1] / ASPECT, radial, expansion


def motion_features(path):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grids = []
    prev = None
    for frame in read_frames(path, FLOW_FPS, FLOW_W, FLOW_H, gray=True):
        if prev is not None:
            flow = dis.calc(prev, frame, None)
            # Widths per second, so numbers do not depend on the analysis resolution.
            grids.append(cv2.resize(flow, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA) / FLOW_W * FLOW_FPS)
        prev = frame
    grids = np.stack(grids).astype(np.float32)

    pts = grid_points()
    n = len(grids) - HEADING_PAIRS + 1
    rows = np.zeros((n, 6), dtype=np.float32)
    for i in range(n):
        mean_flow = grids[i:i + HEADING_PAIRS].mean(0)
        cx, cy, radial, expansion = fit_heading(mean_flow, pts)
        speed = np.median(np.linalg.norm(mean_flow, axis=-1))
        # Median flow is near zero for a walk and large for a pan, because a pan shifts every cell.
        pan = np.linalg.norm(np.median(mean_flow.reshape(-1, 2), axis=0))
        rows[i] = cx, cy, radial, expansion, speed, pan
    t = (np.arange(n) + HEADING_PAIRS / 2) / FLOW_FPS
    return t, rows, grids


@torch.no_grad()
def appearance_features(path):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    depths, lumas, sharpness = [], [], []
    batch = []

    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255
        d = model(pixel_values=(x - mean) / std).predicted_depth.float().cpu().numpy()
        for item in d:
            depths.append(cv2.resize(item, (STORE_W, STORE_H), interpolation=cv2.INTER_AREA))
        batch.clear()

    for frame in read_frames(path, DEPTH_FPS, DEPTH_W, DEPTH_H, gray=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        lumas.append(cv2.resize(gray, (STORE_W, STORE_H), interpolation=cv2.INTER_AREA))
        sharpness.append(cv2.Laplacian(gray, cv2.CV_32F).var())
        batch.append(frame)
        if len(batch) == 16:
            flush()
    flush()
    t = (np.arange(len(depths)) + 0.5) / DEPTH_FPS
    return t, np.stack(depths).astype(np.float32), np.stack(lumas), np.array(sharpness, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--flow-only", action="store_true", help="skip depth, for finding camera sweeps")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    t_motion, motion, grids = motion_features(args.clip)
    print(f"{args.clip.parent.name}: motion {len(t_motion)} windows in {time.time() - start:.0f}s", flush=True)
    if args.flow_only:
        np.savez_compressed(args.out, t_motion=t_motion, motion=motion, grids=grids)
        return
    start = time.time()
    t_look, depth, luma, sharp = appearance_features(args.clip)
    print(f"{args.clip.parent.name}: depth {len(t_look)} frames in {time.time() - start:.0f}s", flush=True)
    np.savez_compressed(args.out, t_motion=t_motion, motion=motion, grids=grids,
                        t_look=t_look, depth=depth, luma=luma, sharp=sharp)


if __name__ == "__main__":
    main()
