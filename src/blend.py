"""Render the edit with overlapping transitions instead of hard cuts.

Each transition plays both shots at once and finishes on the shot's bar line. The matched moment
from the search sits at the middle of the overlap, where the two walks line up best.

  dissolve  plain crossfade of the two heading-aligned videos
  depth     crossfade per pixel, so far parts of the scene change first and near parts last
  morph     depth blend, plus a warp that bends each scene's layout toward the other

Usage: python -I src/blend.py outputs/plan_2bar.json data/raw outputs/track.wav outputs/blend
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation

sys.path.insert(0, str(Path(__file__).parent))
from render import FFMPEG, OUT_FPS, OUT_H, OUT_W, SRC_FPS, apply_grade, color_ramps, crop, smoothstep, source_frames

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
SOFTNESS = 0.5  # how much of the transition one pixel takes to change, relative to the sweep
MAP_W, MAP_H = 160, 90
MAX_WARP = 16  # pixels at map resolution, about 10% of the frame width


class Farness:
    """Per-frame maps of how far away each pixel is, spread evenly from 0 (near) to 1 (far)."""

    def __init__(self):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frames):
        rgb = [cv2.resize(f, (518, 294), interpolation=cv2.INTER_AREA)[..., ::-1] for f in frames]
        x = torch.from_numpy(np.stack(rgb).copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
        depth = self.model(pixel_values=(x - self.mean) / self.std).predicted_depth.float().cpu().numpy()
        maps = []
        for item in depth:
            tiny = cv2.resize(item, (MAP_W, MAP_H), interpolation=cv2.INTER_AREA)
            ranks = tiny.ravel().argsort().argsort().reshape(tiny.shape) / (tiny.size - 1)
            maps.append(cv2.GaussianBlur((1 - ranks).astype(np.float32), (0, 0), 2))
        return maps


def layout_flow(far_a, far_b):
    """Coarse correspondence between two scenes, found from their depth maps.

    Colors differ between cities but street shape can match, so flow on depth is usable where
    flow on the images would not be.
    """
    a = (far_a * 255).astype(np.uint8)
    b = (far_b * 255).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)
    flow = cv2.GaussianBlur(flow, (0, 0), 6)
    flow = np.clip(flow, -MAX_WARP, MAX_WARP)
    return cv2.resize(flow, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR) * (OUT_W / MAP_W)


def warp(image, flow, grid):
    return cv2.remap(image, grid[0] + flow[..., 0], grid[1] + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def shot_frames(raw, seg, first, last, entry_frame, exit_frame, ramp):
    """Yield graded, heading-cropped frames for output frames first..last-1."""
    speed = seg["speed"]
    start = max(seg["start"] + (first - entry_frame) / OUT_FPS * speed, 0)
    frames = source_frames(raw / seg["city"] / "clip.mp4", start, (last - first) / OUT_FPS * speed + 0.1)
    entry, exit_ = np.array(seg["entry_heading"]), np.array(seg["exit_heading"])
    index, frame = -1, None
    for j in range(first, last):
        target = int(round((j - first) / OUT_FPS * speed * SRC_FPS))
        while index < target:
            next_frame = next(frames, None)
            if next_frame is None:
                break
            frame, index = next_frame, index + 1
        x = smoothstep(float(np.clip((j - entry_frame) / (exit_frame - entry_frame), 0, 1)))
        yield apply_grade(crop(frame, *(entry + (exit_ - entry) * x)), ramp, x)
    frames.close()


def blended(a, b, t, count, mode, farness, state, grid):
    p = (t + 0.5) / count
    if mode == "dissolve":
        alpha = np.full((OUT_H, OUT_W), smoothstep(p), np.float32)
    else:
        far_a, far_b = farness([a, b])
        far = (far_a + far_b) / 2
        # Depth estimates flicker frame to frame, which would otherwise shimmer in the mask.
        state["far"] = far if t == 0 else 0.75 * state["far"] + 0.25 * far
        ramp = np.clip((p * (1 + SOFTNESS) - (1 - state["far"])) / SOFTNESS, 0, 1)
        alpha = cv2.resize(ramp * ramp * (3 - 2 * ramp), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
        if mode == "morph":
            if t == 0:
                state["flow"] = layout_flow(far_a, far_b)
            a = warp(a, -p * state["flow"], grid)
            b = warp(b, (1 - p) * state["flow"], grid)
    alpha = np.clip(alpha, 0, 1)[..., None]
    return (a.astype(np.float32) * (1 - alpha) + b.astype(np.float32) * alpha).astype(np.uint8)


def render(name, plan, raw, track, out_dir, seconds, farness):
    bars = np.array(plan["bars"])
    segments = plan["chain"]
    boundaries = np.round((bars - bars[0]) * OUT_FPS).astype(int)
    overlap = int(round(seconds * OUT_FPS))
    ramps = color_ramps(raw, segments, np.diff(boundaries)[:len(segments)])
    grid = np.meshgrid(np.arange(OUT_W, dtype=np.float32), np.arange(OUT_H, dtype=np.float32))

    path = out_dir / f"{name}.mp4"
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
           "-r", str(OUT_FPS), "-i", "-", "-ss", f"{bars[0]:.3f}", "-i", str(track),
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "19", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(path)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    strips = []
    previous = None
    for i, seg in enumerate(segments):
        first = boundaries[i] - overlap if i > 0 else 0
        entry_frame = boundaries[i] - overlap / 2
        exit_frame = boundaries[i + 1] - overlap / 2
        current = shot_frames(raw, seg, first, boundaries[i + 1], entry_frame, exit_frame, ramps[i])

        tiles = []
        if previous is not None:
            state = {}
            for t in range(overlap):
                frame = blended(next(previous), next(current), t, overlap, name, farness, state, grid)
                encoder.stdin.write(frame.tobytes())
                if t in [int(overlap * q) for q in (0.15, 0.35, 0.5, 0.65, 0.85)]:
                    tiles.append(cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA))
            previous.close()
            strips.append(np.hstack(tiles))

        # Hold the next overlap back so this shot is still running when the next one starts.
        solo_end = boundaries[i + 1] - overlap if i + 1 < len(segments) else boundaries[i + 1]
        for _ in range(int(solo_end - boundaries[i])):
            encoder.stdin.write(next(current).tobytes())
        previous = current
        print(f"{name}: shot {i + 1}/{len(segments)} {seg['city']}", flush=True)
    previous.close()
    encoder.stdin.close()
    encoder.wait()
    cv2.imwrite(str(out_dir / f"{name}_transitions.jpg"), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=1.1)
    ap.add_argument("--modes", nargs="+", default=["dissolve", "depth", "morph"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text())
    farness = Farness()
    for mode in args.modes:
        render(mode, plan, args.raw, args.track, args.out, args.seconds, farness)


if __name__ == "__main__":
    main()
