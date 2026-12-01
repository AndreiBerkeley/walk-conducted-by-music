"""Walk from one city into the next through a seam that grows from the point straight ahead.

Every frame is one image: the near part of the scene is the current city and the far part is
already the next. Nothing fades. Each frame finds the lowest-contrast closed path around the
walking direction, working in polar coordinates, and blends the two cities along it. The seam
widens over a whole shot, at about the rate the scene itself expands as you walk.

Usage: python -I src/seam_walk.py outputs/plan_walk.json data/raw outputs/track.wav outputs/walkthrough
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from blend import shot_frames
from join_panos import pyramid_blend
from render import FFMPEG, OUT_FPS, OUT_H, OUT_W, color_ramps

SMALL_W, SMALL_H = 640, 360
ANGLES, RADII = 360, 400
START_RADIUS, END_RADIUS = 0.02, 0.75  # as fractions of frame width, ending past the corners
BAND = 0.3  # how far the first seam may stray from its nominal radius, as a fraction of that radius
PULL = 0.6  # keeps the seam near its nominal radius, so it reaches the corners on time
MAX_STEP = 2.5  # fastest the seam may grow, relative to its nominal rate


class Seam:
    def __init__(self):
        # Past the corners, so the seam can leave the frame entirely.
        self.max_radius = 1.3 * np.hypot(SMALL_W, SMALL_H) / 2
        xs, ys = np.meshgrid(np.arange(OUT_W) - OUT_W / 2, np.arange(OUT_H) - OUT_H / 2)
        self.angle = ((np.arctan2(ys, xs) % (2 * np.pi)) / (2 * np.pi) * ANGLES).astype(int) % ANGLES
        self.radius = np.hypot(xs, ys) * (SMALL_W / OUT_W) / self.max_radius * RADII
        self.previous = None
        # Built by hand because cv2.warpPolar leaves undefined values outside the image.
        theta = (np.arange(ANGLES) / ANGLES * 2 * np.pi)[:, None]
        rho = (np.arange(RADII) / RADII * self.max_radius)[None, :]
        self.polar_x = (SMALL_W / 2 + rho * np.cos(theta)).astype(np.float32)
        self.polar_y = (SMALL_H / 2 + rho * np.sin(theta)).astype(np.float32)

    def energy(self, a, b):
        small_a = cv2.resize(a, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        small_b = cv2.resize(b, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        diff = np.abs(small_a - small_b).sum(2)
        edges = 0
        for image in (small_a, small_b):
            gray = image.mean(2)
            edges = edges + np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        return cv2.GaussianBlur(diff + 0.5 * edges, (0, 0), 2)

    def find(self, a, b, radius_fraction, growth):
        """Closed path around the center as a radius per angle, near the nominal radius."""
        nominal = radius_fraction * SMALL_W / self.max_radius * RADII
        energy = self.energy(a, b)
        polar = cv2.remap(energy, self.polar_x, self.polar_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        radii = np.arange(RADII, dtype=np.float32)
        if self.previous is None:
            allowed = (np.abs(radii - nominal) <= max(BAND * nominal, 4))[None, :]
        else:
            # Only ever grow, and only by a small step, so no region of the image can flip at once.
            before = np.minimum(self.previous, RADII - 2)[:, None]
            step = before * (growth - 1) + 1
            ceiling = np.minimum(before + MAX_STEP * step, np.maximum(nominal * (1 + BAND) + 4, before + 1))
            allowed = (radii[None, :] >= before) & (radii[None, :] <= ceiling)
        cost = polar.astype(np.float64) + np.where(allowed, 0.0, 1e4) + PULL * np.abs(radii - nominal)[None, :]
        # Walk twice around and keep the middle lap, so the path closes on itself.
        doubled = np.vstack([cost, cost])
        total = doubled.copy()
        for row in range(1, len(doubled)):
            above = total[row - 1]
            left = np.r_[above[0], above[:-1]]
            right = np.r_[above[1:], above[-1]]
            total[row] += np.minimum(np.minimum(left, above), right)
        path = np.zeros(len(doubled))
        path[-1] = int(np.argmin(total[-1]))
        for row in range(len(doubled) - 2, -1, -1):
            x = int(path[row + 1])
            lo, hi = max(x - 1, 0), min(x + 2, RADII)
            path[row] = lo + int(np.argmin(total[row, lo:hi]))
        lap = path[ANGLES // 2:ANGLES // 2 + ANGLES]
        lap = np.roll(lap, ANGLES // 2)
        smooth = cv2.GaussianBlur(np.tile(lap, 3)[:, None].astype(np.float32), (0, 0), 4)[ANGLES:2 * ANGLES, 0]
        if self.previous is not None:
            smooth = np.clip(smooth, before[:, 0], ceiling[:, 0])
        self.previous = smooth
        return smooth

    def mask(self, path):
        return (self.radius < path[self.angle]).astype(np.float32)


def render(plan, raw, track, out_dir):
    segments = plan["chain"]
    bars = np.array(plan["bars"][:len(segments)])
    boundaries = np.round((bars - bars[0]) * OUT_FPS).astype(int)
    length = int(np.median(np.diff(boundaries)))
    ramps = color_ramps(raw, segments, np.full(len(segments), length))

    def shot(i):
        # Shot i grows inside shot i-1, then surrounds shot i+1. Joins sit mid-interval.
        entry = (boundaries[i - 1] + boundaries[i]) / 2 if i > 0 else boundaries[0] - length / 2
        first = boundaries[i - 1] if i > 0 else boundaries[0]
        last = boundaries[i + 1] if i + 1 < len(boundaries) else boundaries[i]
        return shot_frames(raw, segments[i], first, last, entry, entry + length, ramps[i])

    path = out_dir / "seam_walk.mp4"
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
           "-r", str(OUT_FPS), "-i", "-", "-ss", f"{bars[0]:.3f}", "-i", str(track),
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "19", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(path)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    seam = Seam()
    strips = []
    outer = shot(0)
    for i in range(len(boundaries) - 1):
        inner = shot(i + 1)
        count = int(boundaries[i + 1] - boundaries[i])
        seam.previous = None
        growth = (END_RADIUS / START_RADIUS) ** (1 / count)
        tiles = []
        for j in range(count):
            a, b = next(outer), next(inner)
            radius = START_RADIUS * growth ** j
            mask = seam.mask(seam.find(a, b, radius, growth))
            frame = pyramid_blend(a, b, mask)
            encoder.stdin.write(frame.tobytes())
            if j in [int(count * q) for q in (0.45, 0.6, 0.72, 0.82, 0.92)]:
                tiles.append(cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA))
        strips.append(np.hstack(tiles))
        outer.close()
        outer = inner
        print(f"walked into shot {i + 2}/{len(segments)} {segments[i + 1]['city']}", flush=True)
    encoder.stdin.close()
    encoder.wait()
    cv2.imwrite(str(out_dir / "seam_walk_frames.jpg"), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(json.loads(args.plan.read_text()), args.raw, args.track, args.out)


if __name__ == "__main__":
    main()
