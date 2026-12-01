"""Synthesize a test track whose mood changes, with one gradual build and two sudden shifts.

It is for testing the music analysis, because where its bars start is known exactly. Those times are
written next to the audio, in a file ending in .bars.json. With --accelerate the tempo doubles over
the track, like a piece that speeds up.

Usage: python -I src/make_mood_track.py outputs/mood_track.wav
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).parent))
from make_track import SR, add, bass, hat, hz, kick, pad, snare

BPM = 100
MINOR = [(57, 60, 64), (53, 57, 60), (50, 53, 57), (52, 55, 59)]  # Am F Dm Em
MAJOR = [(60, 64, 67), (65, 69, 72), (67, 71, 74), (60, 64, 67)]  # C F G C
SECTIONS = [("calm", 6), ("build", 4), ("drive", 6), ("calm", 4), ("drive", 6)]


def pluck(note, seconds):
    t = np.arange(int(seconds * SR)) / SR
    return np.sin(2 * np.pi * hz(note) * t) * np.exp(-t * 6)


def bright_pad(notes, seconds):
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(sum(np.sin(2 * np.pi * hz(n) * h * t) / h for h in (1, 2, 3, 4)) for n in notes)
    envelope = np.minimum(1, t / 0.03) * np.minimum(1, (seconds - t) / 0.1)
    return tone * envelope / len(notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--accelerate", action="store_true", help="double the tempo gradually over the track")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    total = sum(count for _, count in SECTIONS)
    beats = [60 / (BPM * (1 + index / (total - 1))) if args.accelerate else 60 / BPM for index in range(total)]
    starts = np.concatenate([[0], np.cumsum([4 * beat for beat in beats])])
    mix = np.zeros(int((starts[-1] + 1) * SR))
    k, s, h = kick(), snare(rng), hat(rng)
    dark = butter(2, 900, "lp", fs=SR, output="sos")

    index = 0
    for kind, count in SECTIONS:
        for b in range(count):
            start, BEAT = starts[index], beats[index]
            bar = 4 * BEAT
            index += 1
            # `level` is 0 in the calm parts, 1 in the driving parts, and rises through the build.
            level = {"calm": 0.0, "drive": 1.0, "build": (b + 0.5) / count}[kind]
            chord = (MAJOR if level > 0.5 else MINOR)[b % 4]
            gain = 0.22 + 0.78 * level
            if level < 1:
                add(mix, gain * (1 - level) * 0.5 * sosfilt(dark, pad(chord, bar)), start)
            if level > 0:
                add(mix, gain * level * 0.3 * bright_pad(chord, bar), start)
            for beat in range(4):
                t = start + beat * BEAT
                add(mix, gain * 0.35 * pluck(chord[beat % 3] + 12, BEAT), t)
                add(mix, gain * 0.3 * bass(chord[0], BEAT), t)
                if level > 0.2:
                    add(mix, gain * level * 0.9 * k, t)
                    add(mix, gain * level * 0.14 * h, t)
                    add(mix, gain * level * 0.1 * h, t + BEAT / 2)
                if level > 0.6 and beat % 2 == 1:
                    add(mix, gain * 0.55 * s, t)
    mix /= np.abs(mix).max() * 1.05
    sf.write(args.out, mix, SR)
    sections = np.cumsum([0] + [count for _, count in SECTIONS])[:-1]
    Path(args.out + ".bars.json").write_text(json.dumps({"bars": [float(t) for t in starts[:-1]],
                                                         "sections": [float(starts[i]) for i in sections]}))
    print(f"wrote {args.out}: {total} bars, {60 / beats[0]:.0f} to {60 / beats[-1]:.0f} BPM, {len(mix) / SR:.1f}s, sections {SECTIONS}")


if __name__ == "__main__":
    main()
