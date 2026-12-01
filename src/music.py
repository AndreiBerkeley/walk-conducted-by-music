"""Read a song's energy, mood and bars, and decide when the video changes and how.

Energy comes from loudness and how busy the rhythm is. Mood is whether the harmony around each
moment sounds major or minor. Two more curves are saved for matching footage: how many notes are
played per second, and how bright the sound is. The video changes at every sudden shift in the music, and in
between it changes where a phrase starts if it can, otherwise where a bar starts, more often the
more energetic the music is. Sudden shifts and the strong starts in loud passages become zooms,
and everything else becomes a blend.

Bars are found without assuming a steady tempo: the likely bar length is tracked as it drifts,
and bar starts are the chain of accents, bass notes and chord changes that best keeps that length.

Usage: python -I src/music.py data/music/mountain-king/track.wav outputs/music.json
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HOP = 512
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
TIMBRE_WEIGHT = 0.5  # a change in brightness of sound counts half as much as a change in energy
SUDDEN = 0.35  # change between the second before and the second after that counts as a shift
SHARP = 0.45  # share of that change that must happen within a fraction of a second; sounds ring out, so not all of it can
SHOT_RANGE = (3.0, 1.2)  # seconds a place stays on screen in the calmest and the most energetic music
ZOOM_ENERGY = 0.6  # bar and phrase starts can become zooms above this energy
BLEND_RANGE = (0.4, 4.0)  # seconds
BLEND_SHARE = 0.9  # a blend lasts this much of the shorter shot beside it; longer blends change the picture more slowly
MOOD_WINDOW = 8.0  # seconds of harmony used to tell major from minor
GRID = 0.1  # seconds between samples of the saved curves
BAR_RANGE = (0.7, 4.5)  # seconds a bar may last
TYPICAL_BAR = 2.0  # seconds, used only to choose between a bar and its half or double
HARMONY_WEIGHT = 1.5  # a chord change says "new bar" more than an accent or a bass note does
TEMPO_INERTIA = 5.0  # how strongly the bar length resists changing from one moment to the next
MAX_DRIFT = 0.12  # most the bar length may change in two seconds, unless it doubles or halves
DOUBLING_COST = 1.0  # price of switching to counting bars in pairs, or pairs as bars
STEADY = 50.0  # how strongly bar starts keep to the bar length instead of chasing a loud note
LOCAL = 4.0  # seconds of surroundings each accent, bass note and chord change is judged against


def unit(values):
    lo, hi = np.percentile(values, [5, 95])
    return np.clip((values - lo) / max(hi - lo, 1e-6), 0, 1)


def step(values, width):
    """Mean over the next `width` frames minus the mean over the previous ones."""
    total = np.concatenate([[0], np.cumsum(values)])
    out = np.zeros(len(values))
    i = np.arange(width, len(values) - width)
    out[i] = (total[i + width] - 2 * total[i] + total[i - width]) / width
    return out


def majorness(chroma):
    """How much better the harmony fits a major key than a minor one, over all twelve keys."""
    major = max(np.corrcoef(np.roll(MAJOR_PROFILE, k), chroma)[0, 1] for k in range(12))
    minor = max(np.corrcoef(np.roll(MINOR_PROFILE, k), chroma)[0, 1] for k in range(12))
    return major - minor


def salience(y, sr, onset, chroma, rate):
    """How much each moment sounds like the start of a bar: an accent, a bass note and a change of harmony."""
    n = len(onset)
    spectrum = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))[:, :n]
    low = np.log1p(spectrum[librosa.fft_frequencies(sr=sr, n_fft=2048) < 200].sum(0))
    bass = gaussian_filter1d(np.maximum(np.diff(low, prepend=low[0]), 0), 1)
    width = int(0.4 * rate)
    total = np.concatenate([np.zeros((12, 1)), np.cumsum(chroma, 1)], 1)
    i = np.arange(width, n - width)
    after, before = total[:, i + width] - total[:, i], total[:, i] - total[:, i - width]
    harmony = np.zeros(n)
    harmony[i] = 1 - (after * before).sum(0) / (np.linalg.norm(after, axis=0) * np.linalg.norm(before, axis=0) + 1e-9)

    def standing_out(values):
        """Each value against its surroundings, so a loud passage where every beat is hit does not drown the rest."""
        mean = gaussian_filter1d(values, LOCAL * rate)
        spread = np.sqrt(gaussian_filter1d((values - mean) ** 2, LOCAL * rate))
        return np.clip((values - mean) / (spread + 1e-9), -1, 3)

    return standing_out(onset) + standing_out(bass) + HARMONY_WEIGHT * standing_out(harmony)


def bar_period(curve, rate):
    """Likely bar length in frames around each moment, from how often the pattern of accents repeats."""
    lags = np.arange(int(BAR_RANGE[0] * rate), int(BAR_RANGE[1] * rate))
    prior = np.exp(-0.5 * (np.log(lags / (TYPICAL_BAR * rate)) / 0.7) ** 2)
    window, hop = int(10 * rate), int(2 * rate)
    centers, fits = [], []
    for a in range(0, max(len(curve) - window, 1), hop):
        x = curve[a:a + window] - curve[a:a + window].mean()
        repeat = librosa.autocorrelate(x, max_size=lags[-1] + 1)
        fits.append(np.maximum(repeat[lags] / (repeat[0] + 1e-9) * len(x) / (len(x) - lags), 0) * prior)
        centers.append(a + len(x) // 2)
    # The best-fitting length in each window, chosen together so the length drifts instead of jumping.
    ratio = np.log(lags[:, None] / lags[None, :])
    octave = np.abs(np.abs(ratio) - np.log(2))
    jump = np.where(np.abs(ratio) <= MAX_DRIFT, TEMPO_INERTIA * ratio ** 2,
                    np.where(octave <= MAX_DRIFT, DOUBLING_COST + TEMPO_INERTIA * octave ** 2, np.inf))
    score, back = fits[0].copy(), []
    for fit in fits[1:]:
        options = score[:, None] - jump
        back.append(options.argmax(0))
        score = options.max(0) + fit
    path = [int(score.argmax())]
    for step_back in reversed(back):
        path.append(int(step_back[path[-1]]))
    lengths = np.log(lags[path[::-1]])
    if len(centers) > 1:  # carry the drift on to both ends of the track, which no window is centered on
        slope_in = (lengths[1] - lengths[0]) / (centers[1] - centers[0])
        slope_out = (lengths[-1] - lengths[-2]) / (centers[-1] - centers[-2])
        lengths = np.concatenate([[lengths[0] - slope_in * centers[0]], lengths,
                                  [lengths[-1] + slope_out * (len(curve) - 1 - centers[-1])]])
        centers = [0] + centers + [len(curve) - 1]
    return np.clip(np.exp(np.interp(np.arange(len(curve)), centers, lengths)), lags[0], lags[-1])


def bar_starts(curve, period, accents):
    """The chain of moments that sound most like bar starts while staying one bar length apart."""
    n = len(curve)
    score, back = curve.copy(), np.full(n, -1)
    for j in range(n):
        first, last = max(j - int(2 * period[j]), 0), j - int(0.5 * period[j])
        if last <= first:
            continue
        i = np.arange(first, last)
        options = score[i] - STEADY * np.log((j - i) / period[i]) ** 2
        best = int(options.argmax())
        if options[best] > 0 or j > 2 * period[0]:  # the chain may only begin near the start of the track
            score[j], back[j] = curve[j] + options[best], i[best]
    j = n - int(1.5 * period[-1]) + int(score[n - int(1.5 * period[-1]):].argmax())
    chain = []
    while j >= 0:
        chain.append(j)
        j = back[j]
    bars = []
    for frame in chain[::-1]:  # move each onto the note that marks it, when one is within 70 ms
        near = accents[np.abs(accents - frame) <= 3]
        bars.append(int(near[np.abs(near - frame).argmin()]) if len(near) else int(frame))
    return np.array(sorted(set(bars)))


def phrase_starts(bars, chroma, energy, timbre):
    """Bar starts where the music differs most between the two bars before and the two bars after."""
    if len(bars) < 5:
        return bars[:1]
    edges = list(bars) + [len(energy)]

    def sound(a, b):
        notes = chroma[:, a:b].mean(1)
        return np.concatenate([notes / (notes.sum() + 1e-9), [energy[a:b].mean(), TIMBRE_WEIGHT * timbre[a:b].mean()]])

    novelty = np.zeros(len(bars))
    for k in range(2, len(bars) - 1):
        novelty[k] = np.abs(sound(bars[k], edges[min(k + 2, len(bars))]) - sound(bars[k - 2], bars[k])).sum()
    peaks, _ = find_peaks(novelty, distance=2, height=np.median(novelty))
    return bars[peaks]


def analyze(track, start, seconds):
    y, sr = librosa.load(track, sr=22050, offset=start, duration=seconds)
    rate = sr / HOP
    loud = librosa.amplitude_to_db(librosa.feature.rms(y=y, hop_length=HOP)[0], ref=np.max)
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    centroid = np.log(librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0] + 1)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    n = int(np.flatnonzero(loud > -50)[-1]) + 1  # leave out silence at the end
    loud, onset, centroid, chroma = loud[:n], onset[:n], centroid[:n], chroma[:, :n]

    energy = 0.6 * unit(gaussian_filter1d(loud, 0.08 * rate)) + 0.4 * unit(gaussian_filter1d(onset, 0.3 * rate))
    timbre = unit(gaussian_filter1d(centroid, 0.08 * rate))
    change = {w: np.abs(step(energy, int(w * rate))) + TIMBRE_WEIGHT * np.abs(step(timbre, int(w * rate)))
              for w in (1.0, 0.3)}
    accents = librosa.onset.onset_detect(onset_envelope=onset, sr=sr, hop_length=HOP, units="frames")
    accents = accents[accents < n]
    strength = salience(y, sr, onset, chroma, rate)
    period = bar_period(strength, rate)
    bars = bar_starts(strength, period, accents)
    phrases = phrase_starts(bars, chroma, energy, timbre)

    # A sudden shift is a large change of which most happens at once, moved onto the nearest bar start or accent.
    reach = int(0.2 * rate)
    peaks, _ = find_peaks(change[1.0], height=SUDDEN, distance=int(1.5 * rate))
    sudden = []
    for p in peaks:
        if change[0.3][max(p - reach, 0):p + reach].max() < SHARP * change[1.0][p]:
            continue
        near_bar = bars[np.abs(bars - p) <= int(0.35 * rate)]
        near = accents[np.abs(accents - p) <= int(0.3 * rate)]
        sudden.append(int(near_bar[np.abs(near_bar - p).argmin()]) if len(near_bar)
                      else int(near[onset[near].argmax()]) if len(near) else int(p))

    # Smooth energy for the video to follow, but keep the step at each sudden shift.
    smooth = np.zeros(n)
    marks = [0] + sudden + [n]
    for a, b in zip(marks, marks[1:]):
        if b > a:
            smooth[a:b] = gaussian_filter1d(energy[a:b], 0.5 * rate, mode="nearest")

    half = int(MOOD_WINDOW / 2 * rate)
    centers = np.arange(0, n, int(rate))
    mood = [np.clip(0.5 + 1.5 * majorness(chroma[:, max(c - half, 0):c + half].mean(1)), 0, 1) for c in centers]
    valence = np.interp(np.arange(n), centers, mood)
    played = np.zeros(n)
    played[accents] = 1
    density = unit(gaussian_filter1d(played, 1.0 * rate))
    sound = unit(gaussian_filter1d(centroid, 0.5 * rate))
    return dict(rate=rate, n=n, energy=smooth, valence=valence, onset=onset, accents=accents, sudden=sudden,
                density=density, sound=sound,
                strength=strength, period=period, bars=bars, phrases=phrases)


def transitions(music):
    """Every change of place: its time, whether it is a zoom or a blend, and how long a blend takes."""
    rate, n, energy, onset, accents = music["rate"], music["n"], music["energy"], music["onset"], music["accents"]
    shot = lambda frame: (SHOT_RANGE[0] + (SHOT_RANGE[1] - SHOT_RANGE[0]) * energy[min(frame, n - 1)]) * rate
    bars = music["bars"]
    middles = np.array([accents[np.abs(accents - m).argmin()] for m in (bars[:-1] + bars[1:]) // 2
                        if len(accents) and np.abs(accents - m).min() <= 0.07 * rate], dtype=int)
    levels = ((music["phrases"], music["strength"], "phrase start"), (bars, music["strength"], "bar start"),
              (middles, music["strength"], "middle of a bar"), (accents, onset, "accent"))
    cuts = [(frame, "sudden shift") for frame in music["sudden"]]
    marks = [0] + sorted(music["sudden"]) + [n]
    for a, b in zip(marks, marks[1:]):
        at = a
        while b - at >= 1.6 * shot(at):
            length = shot(at)
            at, why = int(at + length), "pace"
            # Take the strongest kind of moment that the allowed stretch contains.
            for moments, weight, name in levels:
                inside = moments[(moments >= at - 0.3 * length) & (moments <= at + 0.3 * length) & (moments <= b - 0.8 * length)]
                if len(inside):
                    at, why = int(inside[weight[inside].argmax()]), name
                    break
            cuts.append((at, why))
    cuts.sort()

    frames = [0] + [c[0] for c in cuts] + [n]
    found = []
    for k, (frame, why) in enumerate(cuts):
        # Zooms never come twice in a row except at a sudden shift, so the picture has time to be seen.
        after_zoom = bool(found) and found[-1]["kind"] == "zoom"
        starts_bar = why in ("phrase start", "bar start")
        if why == "sudden shift" or (energy[frame] >= ZOOM_ENERGY and starts_bar and not after_zoom):
            kind, seconds = "zoom", 0.0
        else:
            shorter = min(frame - frames[k], frames[k + 2] - frame) / rate
            kind, seconds = "blend", float(np.clip(BLEND_SHARE * shorter, *BLEND_RANGE))
        found.append({"time": frame / rate, "kind": kind, "seconds": seconds, "why": why})
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the track to begin")
    ap.add_argument("--seconds", type=float, help="length to use, the whole track by default")
    args = ap.parse_args()

    music = analyze(args.track, args.start, args.seconds)
    found = transitions(music)
    duration = music["n"] / music["rate"]
    times = np.arange(0, duration, GRID)
    frames = np.minimum((times * music["rate"]).astype(int), music["n"] - 1)
    lengths = np.diff([0.0] + [f["time"] for f in found] + [duration])
    kinds = [f["kind"] for f in found]
    print(f"{duration:.1f}s, {len(found)} changes: {kinds.count('zoom')} zooms "
          f"({sum(f['why'] == 'sudden shift' for f in found)} at sudden shifts), {kinds.count('blend')} blends")
    print(f"a place stays on screen {lengths.min():.1f}s to {lengths.max():.1f}s, median {np.median(lengths):.1f}s")
    reasons = [f["why"] for f in found]
    print(f"{len(music['bars'])} bars, {len(music['phrases'])} phrase starts; changes on: "
          + ", ".join(f"{name} {reasons.count(name)}" for name in ("sudden shift", "phrase start", "bar start", "middle of a bar", "accent", "pace")))
    for a in range(0, int(duration), 15):
        inside = [f for f in found if a <= f["time"] < a + 15]
        span = (times >= a) & (times < a + 15)
        print(f"{a:4d}s to {a + 15:3d}s: energy {music['energy'][frames[span]].mean():.2f}, "
              f"mood {music['valence'][frames[span]].mean():.2f}, {len(inside)} changes, "
              f"{sum(f['kind'] == 'zoom' for f in inside)} zooms")
    args.out.write_text(json.dumps({
        "track": str(args.track), "start": args.start, "duration": duration, "times": [float(t) for t in times],
        "arousal": [float(v) for v in music["energy"][frames]], "valence": [float(v) for v in music["valence"][frames]],
        "density": [float(v) for v in music["density"][frames]], "timbre": [float(v) for v in music["sound"][frames]],
        "bars": [float(b / music["rate"]) for b in music["bars"]],
        "phrases": [float(b / music["rate"]) for b in music["phrases"]], "transitions": found}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
