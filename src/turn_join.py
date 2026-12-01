"""Join two cities during a camera turn, with both videos live and the seam fixed to the scene.

The first city plays at its own speed. The second is time-warped so its turn stays locked to the
first, which keeps both scenes sliding past the seam together. The seam is computed once on the
panoramas, then only moves with the turn, so it never slides across what is in the frame.

Usage: python -I src/turn_join.py outputs/turns.json outputs/strips_turn data/raw outputs/track.wav outputs/turns
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from join_panos import pyramid_blend, seam_mask, to_lab, toward
from render import FFMPEG, OUT_FPS, OUT_H, OUT_W, SRC_FPS, SRC_H, SRC_W, smoothstep, source_frames

HEIGHT = 840
SEAM_PATCH = 480
LEAD_IN, LEAD_OUT = 3.0, 3.0  # seconds of plain walking around each crossing
COLOR_FADE = 2.0
FRAME_STEP = SRC_FPS // OUT_FPS


def load_pano(strips, name):
    return cv2.imread(str(strips / f"{name}.jpg")), dict(np.load(strips / f"{name}.npz"))


def signed_distance(meta, column, direction):
    """Distance of the frame center past the seam, rising through the turn in both directions."""
    positions = meta["positions"]
    valid = np.isfinite(positions)
    filled = np.interp(np.arange(len(positions)), np.flatnonzero(valid), positions[valid])
    distance = filled - column if direction == "right" else column - filled
    return np.maximum.accumulate(distance)


def band(image, top):
    return image[top:top + HEIGHT]


def seam_path(pano_a, pano_b, join):
    """The seam as a column offset for each band row, in panorama coordinates around the join."""
    half = SEAM_PATCH // 2
    a = band(pano_a, join["top_a"])[:, join["column_a"] - half:join["column_a"] + half]
    b = band(pano_b, join["top_b"])[:, join["column_b"] - half:join["column_b"] + half]
    left, right = (a, b) if join["direction"] == "right" else (b, a)
    mask, _ = seam_mask(left, right)
    return mask.argmax(axis=1) - half, a, b


def color_targets(patch_a, patch_b):
    lab_a, lab_b = to_lab(patch_a).reshape(-1, 3), to_lab(patch_b).reshape(-1, 3)
    stats_a = (lab_a.mean(0), lab_a.std(0))
    stats_b = (lab_b.mean(0), lab_b.std(0))
    return toward(stats_a, stats_b), toward(stats_b, stats_a)


def graded(frame, target, strength):
    if strength <= 0:
        return frame
    gain = 1 + (target[0] - 1) * strength
    offset = target[1] * strength
    lab = to_lab(frame) * gain + offset
    out = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


class Reader:
    """Sequential access to source frames by index, skipping forward as needed."""

    def __init__(self, clip, start_seconds, seconds):
        self.frames = source_frames(clip, max(start_seconds, 0), seconds)
        self.index, self.frame = -1, None

    def at(self, index):
        while self.index < index:
            following = next(self.frames, None)
            if following is None:
                break
            self.frame, self.index = following, self.index + 1
        return self.frame


def crop(frame, y0):
    y0 = int(np.clip(round(y0), 0, SRC_H - OUT_H))
    return frame[y0:y0 + OUT_H, (SRC_W - OUT_W) // 2:(SRC_W + OUT_W) // 2]


def render_join(join, strips, raw, write):
    pano_a, meta_a = load_pano(strips, join["a"])
    pano_b, meta_b = load_pano(strips, join["b"])
    direction = join["direction"]
    distance_a = signed_distance(meta_a, join["column_a"], direction)
    distance_b = signed_distance(meta_b, join["column_b"], direction)
    path, patch_a, patch_b = seam_path(pano_a, pano_b, join)
    target_a, target_b = color_targets(patch_a, patch_b)

    edge = OUT_W // 2 + SEAM_PATCH // 2
    enter = int(np.searchsorted(distance_a, -edge))
    leave = int(np.searchsorted(distance_a, edge))
    if leave >= len(distance_a) or distance_b[-1] < edge:
        print("skipping, a turn ends before the seam leaves the frame", join["a"], join["b"])
        return []

    # B is locked to A through the crossing. Frame indices count from each turn's start.
    locked = np.searchsorted(distance_b, distance_a[enter:leave:FRAME_STEP])
    start_a = enter - int(LEAD_IN * SRC_FPS)
    seconds_a = (leave - start_a) / SRC_FPS + 0.2
    clip_a = raw / join["a"].rsplit("_", 1)[0] / "clip.mp4"
    clip_b = raw / join["b"].rsplit("_", 1)[0] / "clip.mp4"
    reader_a = Reader(clip_a, float(meta_a["start"]) + start_a / SRC_FPS, seconds_a)
    first_b = int(locked[0])
    seconds_b = (locked[-1] - first_b) / SRC_FPS + LEAD_OUT + 0.3
    reader_b = Reader(clip_b, float(meta_b["start"]) + first_b / SRC_FPS, seconds_b)

    bob_a, bob_b = meta_a["bob"], meta_b["bob"]
    lift_a = join["top_a"] + int(meta_a["margin"])
    lift_b = join["top_b"] + int(meta_b["margin"])
    offset_b = lift_a - lift_b
    base = (SRC_H - OUT_H) / 2

    sheet = []
    # Lead-in: only the first city, with color and framing easing toward the join.
    lead_frames = (enter - start_a) // FRAME_STEP
    for f in range(lead_frames):
        i = start_a + f * FRAME_STEP
        frame = reader_a.at(i - start_a)
        ease = smoothstep(max(0.0, 1 - (lead_frames - f) / (COLOR_FADE * OUT_FPS)))
        wobble = bob_a[i] if 0 <= i < len(bob_a) else 0.0
        write(graded(crop(frame, base + ease * wobble), target_a, ease))

    # Crossing: both cities at once.
    crossing = range(enter, leave, FRAME_STEP)
    grid_x = np.arange(OUT_W)
    grid_rows = np.arange(OUT_H)
    for f, i in enumerate(crossing):
        k = int(locked[f])
        frame_a = crop(reader_a.at(i - start_a), base + bob_a[min(i, len(bob_a) - 1)])
        frame_b = crop(reader_b.at(k - first_b), base + bob_b[min(k, len(bob_b) - 1)] - offset_b)
        y_a = base + bob_a[min(i, len(bob_a) - 1)]
        d = distance_a[i]
        seam_x = OUT_W / 2 - d if direction == "right" else OUT_W / 2 + d
        rows = np.clip((grid_rows + y_a - lift_a).astype(int), 0, HEIGHT - 1)
        boundary = seam_x + path[rows]
        # The seam offset is the same in both directions because it is measured in the panorama.
        mask = (grid_x[None, :] >= boundary[:, None]).astype(np.float32)
        if direction != "right":
            mask = 1 - mask
        frame = pyramid_blend(graded(frame_a, target_a, 1.0), graded(frame_b, target_b, 1.0), mask)
        write(frame)
        if f % max(len(crossing) // 5, 1) == 0 and len(sheet) < 5:
            sheet.append(cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA))

    # Lead-out: only the second city, color and framing easing back to the original.
    out_frames = int(LEAD_OUT * OUT_FPS)
    for f in range(out_frames):
        k = int(locked[-1]) + (f + 1) * FRAME_STEP
        frame = reader_b.at(k - first_b)
        ease = 1 - smoothstep(min(1.0, f / (COLOR_FADE * OUT_FPS)))
        wobble = bob_b[k] if k < len(bob_b) else 0.0
        write(graded(crop(frame, base + ease * (wobble - offset_b)), target_b, ease))
    reader_a.frames.close()
    reader_b.frames.close()
    print(f"joined {join['a']} to {join['b']}: crossing {len(crossing) / OUT_FPS:.1f}s", flush=True)
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("joins", type=Path)
    ap.add_argument("strips", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    joins = json.loads(args.joins.read_text())

    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
           "-r", str(OUT_FPS), "-i", "-", "-i", str(args.track), "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", str(args.out / "turns.mp4")]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    write = lambda frame: encoder.stdin.write(np.ascontiguousarray(frame).tobytes())

    rows = []
    done = 0
    black = np.zeros((OUT_H, OUT_W, 3), np.uint8)
    for join in joins:
        if done == args.count:
            break
        sheet = render_join(join, args.strips, args.raw, write)
        if sheet:
            rows.append(np.hstack(sheet + [np.zeros((216, 384, 3), np.uint8)] * (5 - len(sheet))))
            done += 1
            for _ in range(OUT_FPS // 2):  # a beat of black so each test is judged on its own
                write(black)
    encoder.stdin.close()
    encoder.wait()
    if rows:
        cv2.imwrite(str(args.out / "turns_frames.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", done, "joins")


if __name__ == "__main__":
    main()
