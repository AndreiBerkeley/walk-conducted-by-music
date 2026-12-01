"""End-to-end checks on a rendered edit: do cuts land on beats, and how large is the jump at each cut?

Finds cuts from the pixels and beats from the audio of the final file, so this tests the output
rather than the plan.

Usage: python -I src/check_edit.py outputs/render/ours.mp4 [more.mp4 ...]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import librosa
import numpy as np


def frame_jumps(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    jumps, prev = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            jumps.append(np.abs(small - prev).mean())
        prev = small
    cap.release()
    return np.array(jumps), fps


def beat_times(path):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", str(wav)], check=True)
        y, sr = librosa.load(wav, sr=22050)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    return beats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    args = ap.parse_args()
    for path in args.videos:
        jumps, fps = frame_jumps(path)
        beats = beat_times(path)
        # Cuts are planned every bar, so look for the largest jump in each bar-length window.
        bar = float(np.median(np.diff(beats))) * 4
        n = int(round(len(jumps) / fps / bar)) - 1
        cuts = []
        for i in range(1, n + 1):
            lo, hi = int((i - 0.3) * bar * fps), int((i + 0.3) * bar * fps)
            cuts.append(lo + int(np.argmax(jumps[lo:hi])))
        cuts = np.array(cuts)
        times = (cuts + 1) / fps
        errors = np.array([np.abs(beats - t).min() for t in times]) * 1000
        print(f"{path.stem:12s} {len(times)} cuts, beat error median {np.median(errors):.0f} ms max {errors.max():.0f} ms, "
              f"median jump {np.median(jumps[cuts]):.1f}, within-shot jump {np.median(np.delete(jumps, cuts)):.1f}")


if __name__ == "__main__":
    main()
