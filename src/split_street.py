"""Walk down one street whose left side is one city and whose right side is another.

Both videos stay live. Each is cropped so the point it walks toward sits at the center of the
frame, and the two are joined along the vertical line through that point with a Laplacian pyramid
blend, like the orange-apple blend. Every part of the picture comes from one city only, so there
is no double exposure, and in a forward walk everything moves away from the center, so nothing
crosses the join.

The two walks are chosen so they agree down the middle of the frame: similar brightness and depth
there, similar walking speed, and steady headings.

Usage: python -I src/split_street.py outputs/features data/raw data/music/mountain-king/track.wav outputs/split
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent))
from join_panos import pyramid_blend
from match import STEP, load_city
from render import FFMPEG, OUT_FPS, OUT_H, OUT_W, SRC_FPS, crop, lab_stats, source_frames
from render_conduct import meet
from turn_join import Reader

MIDDLE = slice(9, 15)  # columns of the 24-wide descriptors that the join runs through
SPEED_RANGE = (0.6, 1.6)
MIN_WALKING = 0.85
MAX_WANDER = 0.05  # most the heading may spread over a walk, as a share of the frame
JOIN_WIDTH = 120  # pixels over which the finest details hand over; coarser bands hand over more widely


def walks(cities, moments):
    """Stretches of steady walking long enough to fill the video, with what they show down the middle."""
    found = []
    for name, city in cities.items():
        for start in range(0, len(city["t"]) - moments, 6):
            span = slice(start, start + moments)
            steady = city["near"][span] > 0.6
            if city["near"][span].mean() < MIN_WALKING or steady.sum() < moments // 2:
                continue
            hx, hy = city["hx"][span][steady], city["hy"][span][steady]
            if max(hx.std(), hy.std()) > MAX_WANDER or abs(hx.mean() - 0.5) > 0.12 or abs(hy.mean() - 0.5) > 0.12:
                continue
            found.append({"city": name, "start": start, "flow": float(np.median(city["flow"][span][steady])),
                          "luma": city["luma"][span][steady].mean(0), "depth": city["depth"][span][steady].mean(0)})
    return found


def mismatch(a, b):
    """How badly two walks would meet down the middle of the frame."""
    middle = np.abs(a["luma"][:, MIDDLE] - b["luma"][:, MIDDLE]).mean() + 0.5 * np.abs(a["depth"][:, MIDDLE] - b["depth"][:, MIDDLE]).mean()
    overall = abs(a["luma"].mean() - b["luma"].mean())
    return 2 * middle + overall + 0.2 * abs(np.log(a["flow"] / b["flow"]))


def headings(city, seconds):
    """The smoothed heading at each source time, so the crop follows the walk without jitter."""
    hx, hy = gaussian_filter1d(city["hx"], 2), gaussian_filter1d(city["hy"], 2)
    return np.interp(seconds, city["t"], hx), np.interp(seconds, city["t"], hy)


def side_frames(raw, city, walk, speed, count):
    times = city["t"][walk["start"]] + np.arange(count) / OUT_FPS * speed
    hx, hy = headings(city, times)
    reader = Reader(raw / walk["city"] / "clip.mp4", times[0], times[-1] - times[0] + 0.3)
    for n in range(count):
        yield crop(reader.at(int(round((times[n] - times[0]) * SRC_FPS))), hx[n], hy[n])
    reader.frames.close()


def graded(frame, correction):
    gain, offset = correction
    lab = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2Lab) * gain + offset
    return (np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR), 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--pairs", type=int, default=2, help="how many different pairs of cities to render")
    ap.add_argument("--skip", nargs="*", default=["bangkok"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cities = {p.stem: load_city(p) for p in sorted(args.features.glob("*.npz")) if p.stem not in args.skip}
    count = int(args.seconds * OUT_FPS)
    moments = int(np.ceil(args.seconds * SPEED_RANGE[1] / STEP)) + 2
    found = walks(cities, moments)
    print(f"{len(found)} steady walks of {moments * STEP:.0f}s or more", flush=True)
    pairs = sorted(((mismatch(a, b), i, j) for i, a in enumerate(found) for j, b in enumerate(found)
                    if i < j and a["city"].split("-")[0] != b["city"].split("-")[0]), key=lambda item: item[0])
    used, chosen = set(), []
    for cost, i, j in pairs:  # each pair of cities once
        key = frozenset((found[i]["city"].split("-")[0], found[j]["city"].split("-")[0]))
        if key not in used and len(chosen) < args.pairs:
            used.add(key)
            chosen.append((cost, found[i], found[j]))
    print(f"median mismatch over all pairs {np.median([p[0] for p in pairs]):.3f}", flush=True)

    ramp = np.clip((np.arange(OUT_W) - (OUT_W - JOIN_WIDTH) / 2) / JOIN_WIDTH, 0, 1)
    mask = np.tile((ramp * ramp * (3 - 2 * ramp)).astype(np.float32), (OUT_H, 1))
    for number, (cost, left, right) in enumerate(chosen):
        # Both sides play at a speed that gives them the same motion on screen.
        shared = np.sqrt(left["flow"] * right["flow"])
        speeds = [float(np.clip(shared / walk["flow"], *SPEED_RANGE)) for walk in (left, right)]
        streams = [side_frames(args.raw, cities[walk["city"]], walk, speed, count) for walk, speed in zip((left, right), speeds)]
        name = f"split_{left['city']}_{right['city']}"
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
               "-r", str(OUT_FPS), "-i", "-", "-i", str(args.track), "-map", "0:v", "-map", "1:a",
               "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-shortest", str(args.out / f"{name}.mp4")]
        encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        corrections, stills = None, []
        for n, (a, b) in enumerate(zip(*streams)):
            if corrections is None:  # one fixed color match, so neither side flickers
                stats_a, stats_b = lab_stats(a), lab_stats(b)
                corrections = (meet(stats_a, stats_b), meet(stats_b, stats_a))
            frame = pyramid_blend(graded(a, corrections[0]), graded(b, corrections[1]), mask)
            encoder.stdin.write(frame.tobytes())
            if n % (count // 4) == count // 8:
                stills.append(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA))
        encoder.stdin.close()
        encoder.wait()
        cv2.imwrite(str(args.out / f"{name}.jpg"), np.hstack(stills), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{name}: mismatch {cost:.3f}, left at {cities[left['city']]['t'][left['start']]:.0f}s x{speeds[0]:.2f}, "
              f"right at {cities[right['city']]['t'][right['start']]:.0f}s x{speeds[1]:.2f}", flush=True)


if __name__ == "__main__":
    main()
