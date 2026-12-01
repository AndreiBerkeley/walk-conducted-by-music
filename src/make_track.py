"""Synthesize a placeholder 110 BPM track so the prototype has music with no licensing issues.

Usage: python -I src/make_track.py outputs/track.wav
"""
import argparse

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 44100
BPM = 110
BARS = 24
BEAT = 60 / BPM
CHORDS = [(57, 60, 64), (53, 57, 60), (48, 55, 64), (55, 59, 62)]  # Am F C G


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def add(mix, sound, t):
    i = int(t * SR)
    n = min(len(sound), len(mix) - i)
    if n > 0:
        mix[i:i + n] += sound[:n]


def kick():
    t = np.arange(int(0.25 * SR)) / SR
    return np.sin(2 * np.pi * (45 * t + 22 * (1 - np.exp(-t * 30)))) * np.exp(-t * 11)


def snare(rng):
    t = np.arange(int(0.2 * SR)) / SR
    noise = sosfilt(butter(2, 1500, "hp", fs=SR, output="sos"), rng.standard_normal(len(t)))
    return 0.6 * noise * np.exp(-t * 22) + 0.25 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28)


def hat(rng):
    t = np.arange(int(0.05 * SR)) / SR
    return sosfilt(butter(2, 7000, "hp", fs=SR, output="sos"), rng.standard_normal(len(t))) * np.exp(-t * 90)


def pad(notes, seconds):
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * hz(n) * t) + 0.5 * np.sin(2 * np.pi * hz(n) * 1.004 * t) for n in notes)
    envelope = np.minimum(1, t / 0.08) * np.minimum(1, (seconds - t) / 0.2)
    return tone * envelope / len(notes)


def bass(note, seconds):
    t = np.arange(int(seconds * SR)) / SR
    wave = np.sin(2 * np.pi * hz(note - 24) * t) + 0.3 * np.sin(4 * np.pi * hz(note - 24) * t)
    return wave * np.exp(-t * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    bar = 4 * BEAT
    mix = np.zeros(int((BARS * bar + 1) * SR))
    k, s, h = kick(), snare(rng), hat(rng)
    for b in range(BARS):
        start = b * bar
        chord = CHORDS[b % len(CHORDS)]
        add(mix, 0.28 * pad(chord, bar), start)
        for beat in range(4):
            t = start + beat * BEAT
            add(mix, 0.9 * k, t)
            add(mix, 0.3 * bass(chord[0], BEAT), t)
            if beat % 2 == 1:
                add(mix, 0.55 * s, t)
            add(mix, 0.13 * h, t)
            add(mix, 0.09 * h, t + BEAT / 2)
    mix /= np.abs(mix).max() * 1.05
    sf.write(args.out, mix, SR)
    print(f"wrote {args.out}: {BARS} bars at {BPM} BPM, {len(mix) / SR:.1f}s")


if __name__ == "__main__":
    main()
