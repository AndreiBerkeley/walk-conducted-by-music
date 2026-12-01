"""Render the planned edit plus its no-warp and random baselines, each with a contact sheet of cuts.

Usage: python -I src/render.py outputs/plan.json data/raw outputs/track.wav outputs/render
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SRC_W, SRC_H, SRC_FPS = 1920, 1080, 60
OUT_W, OUT_H, OUT_FPS = 1280, 720, 30


def source_frames(clip, start, seconds):
    cmd = [FFMPEG, "-v", "quiet", "-ss", f"{start:.3f}", "-i", str(clip), "-t", f"{seconds:.3f}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = SRC_W * SRC_H * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(SRC_H, SRC_W, 3)
    proc.stdout.close()
    proc.wait()


def smoothstep(x):
    return x * x * (3 - 2 * x)


def crop(frame, cx, cy):
    x0 = int(np.clip(cx * SRC_W - OUT_W / 2, 0, SRC_W - OUT_W))
    y0 = int(np.clip(cy * SRC_H - OUT_H / 2, 0, SRC_H - OUT_H))
    return frame[y0:y0 + OUT_H, x0:x0 + OUT_W]


def lab_stats(frame):
    lab = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0)


def color_ramps(raw, segments, counts):
    """Gain and offset per Lab channel at each end of each segment.

    Both sides of a cut meet at the midpoint of their colors, and the correction fades out
    towards the middle of the shot, so no footage is regraded more than the cut requires.
    """
    entry, exit_ = [], []
    for seg, count in zip(segments, counts):
        clip = raw / seg["city"] / "clip.mp4"
        frames = source_frames(clip, seg["start"], 0.05)
        entry.append(lab_stats(crop(next(frames), *seg["entry_heading"])))
        frames.close()
        frames = source_frames(clip, seg["start"] + (count - 1) / OUT_FPS * seg["speed"], 0.05)
        exit_.append(lab_stats(crop(next(frames), *seg["exit_heading"])))
        frames.close()

    def toward(stats, other):
        mean, std = stats
        target_mean, target_std = (mean + other[0]) / 2, (std + other[1]) / 2
        gain = np.clip(target_std / np.maximum(std, 1e-3), 0.7, 1.4)
        return gain, target_mean - mean * gain

    identity = (np.ones(3), np.zeros(3))
    ramps = []
    for i in range(len(segments)):
        start = toward(entry[i], exit_[i - 1]) if i > 0 else identity
        end = toward(exit_[i], entry[i + 1]) if i + 1 < len(segments) else identity
        ramps.append((start, end))
    return ramps


def apply_grade(frame, ramp, x):
    (gain_a, offset_a), (gain_b, offset_b) = ramp
    gain = gain_a + (gain_b - gain_a) * x
    offset = offset_a + (offset_b - offset_a) * x
    lab = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    out = cv2.cvtColor((lab * gain + offset).astype(np.float32), cv2.COLOR_Lab2BGR)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def segment_frames(raw, seg, count, warp, ramp=None):
    """Yield output frames for one bar, sliding the crop from the entry heading to the exit heading."""
    speed = seg["speed"] if warp else 1.0
    seconds = count / OUT_FPS * speed + 0.1
    wanted = [int(round(j / OUT_FPS * speed * SRC_FPS)) for j in range(count)]
    entry = np.array(seg["entry_heading"] if warp else (0.5, 0.5))
    exit_ = np.array(seg["exit_heading"] if warp else (0.5, 0.5))

    produced = 0
    frame = None
    frames = source_frames(raw / seg["city"] / "clip.mp4", seg["start"], seconds)
    index = -1
    for j, target in enumerate(wanted):
        while index < target:
            next_frame = next(frames, None)
            if next_frame is None:
                break
            frame, index = next_frame, index + 1
        x = smoothstep(j / max(count - 1, 1))
        cx, cy = entry + (exit_ - entry) * x
        out = crop(frame, cx, cy)
        yield apply_grade(out, ramp, x) if ramp is not None else out
        produced += 1
    frames.close()
    assert produced == count


def render(name, segments, bars, raw, track, out_dir, warp, grade=False):
    boundaries = np.round((np.array(bars) - bars[0]) * OUT_FPS).astype(int)
    counts = np.diff(boundaries)[:len(segments)]
    ramps = color_ramps(raw, segments, counts) if grade else [None] * len(segments)
    path = out_dir / f"{name}.mp4"
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
           "-r", str(OUT_FPS), "-i", "-", "-ss", f"{bars[0]:.3f}", "-i", str(track),
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "19", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(path)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    firsts, lasts = [], []
    for i, seg in enumerate(segments):
        count = int(counts[i])
        frame = None
        for j, frame in enumerate(segment_frames(raw, seg, count, warp, ramps[i])):
            if j == 0:
                firsts.append(frame.copy())
            encoder.stdin.write(frame.tobytes())
        lasts.append(frame.copy())
        print(f"{name}: {i + 1}/{len(segments)} {seg['city']} t={seg['start']:.1f}", flush=True)
    encoder.stdin.close()
    encoder.wait()

    tiles = []
    for i in range(len(segments) - 1):
        a = cv2.resize(lasts[i], (320, 180), interpolation=cv2.INTER_AREA)
        b = cv2.resize(firsts[i + 1], (320, 180), interpolation=cv2.INTER_AREA)
        blend = cv2.addWeighted(a, 0.5, b, 0.5, 0)
        row = np.hstack([a, b, blend])
        cv2.putText(row, f"cut {i + 1}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(row)
    half = (len(tiles) + 1) // 2
    left, right = tiles[:half], tiles[half:]
    if len(right) < len(left):
        right.append(np.zeros_like(left[0]))
    cv2.imwrite(str(out_dir / f"{name}_cuts.jpg"), np.hstack([np.vstack(left), np.vstack(right)]))
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text())
    bars = plan["bars"]
    render("ours", plan["chain"], bars, args.raw, args.track, args.out, warp=True, grade=True)
    render("no_grade", plan["chain"], bars, args.raw, args.track, args.out, warp=True)
    render("no_warp", plan["chain"], bars, args.raw, args.track, args.out, warp=False)
    render("walk_random", plan["walk_random"], bars, args.raw, args.track, args.out, warp=False)
    render("random", plan["random"], bars, args.raw, args.track, args.out, warp=False)


if __name__ == "__main__":
    main()
