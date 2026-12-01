"""Search the footage for moments that line up across cities and chain them onto the song's bars.

Usage: python -I src/match.py outputs/features outputs/track.wav outputs/plan.json
"""
import argparse
import json
from pathlib import Path

import cv2
import librosa
import numpy as np

STEP = 0.5  # seconds between candidate moments, set by the 2 Hz depth features
CROP = 2 / 3  # 1280x720 window inside 1920x1080, so there is room to shift without upscaling
DESC_W, DESC_H = 24, 14
MIN_RADIAL, MIN_SPEED, MAX_SPEED = 0.6, 0.02, 0.16
MAX_HEADING_SPREAD = 0.06
SPEED_RANGE = (0.7, 1.5)  # retiming limits, 60 fps source to 30 fps output
WEIGHTS = {"depth": 1.0, "luma": 2.0, "speed": 0.3, "semantic": 1.5}
MAX_PERSON = 0.3  # tallest allowed person at a join, as a fraction of crop height
BEAM = 300
FANOUT = 25
MIN_REUSE_GAP = 20.0  # seconds before footage from the same stretch can come back


def usable(motion):
    cx, cy, radial, _, speed, _ = motion.T
    return (radial > MIN_RADIAL) & (speed > MIN_SPEED) & (speed < MAX_SPEED) & (cx > 0.2) & (cx < 0.8) & (cy > 0.2) & (cy < 0.8)


def crop_grid(image, cx, cy):
    """Resample what the viewer would see through a crop window centered on (cx, cy)."""
    h, w = image.shape
    win_w, win_h = int(round(w * CROP)), int(round(h * CROP))
    x0 = int(np.clip(cx * w - win_w / 2, 0, w - win_w))
    y0 = int(np.clip(cy * h - win_h / 2, 0, h - win_h))
    return cv2.resize(image[y0:y0 + win_h, x0:x0 + win_w], (DESC_W, DESC_H), interpolation=cv2.INTER_AREA)


def normalized_depth(grid):
    # Depth Anything gives relative values only, so compare shape rather than absolute numbers.
    lo, mid, hi = np.percentile(grid, [10, 50, 90])
    return (grid - mid) / max(hi - lo, 1e-6)


def load_city(path):
    data = np.load(path)
    t, motion = data["t_motion"], data["motion"]
    good = usable(motion)
    moments = data["t_look"]
    hx, hy, spread, near, flow = [np.zeros(len(moments)) for _ in range(5)]
    for i, tm in enumerate(moments):
        window = (t >= tm - 1) & (t <= tm + 1)
        near[i] = good[window].mean() if window.any() else 0
        chosen = window & good
        if chosen.sum() >= 3:
            hx[i], hy[i] = np.median(motion[chosen, 0]), np.median(motion[chosen, 1])
            spread[i] = max(motion[chosen, 0].std(), motion[chosen, 1].std())
            flow[i] = np.median(motion[chosen, 4])
        else:
            hx[i], hy[i], spread[i] = 0.5, 0.5, 1.0
    margin = CROP / 2
    reachable = (hx > margin) & (hx < 1 - margin) & (hy > margin) & (hy < 1 - margin)
    sharp = data["sharp"]
    ok = (near > 0.6) & (spread < MAX_HEADING_SPREAD) & reachable & (sharp > np.percentile(sharp, 10))

    # npz members decompress on every access, so pull them out once.
    raw_depth = data["depth"]
    raw_luma = data["luma"].astype(np.float32) / 255
    n = len(moments)
    depth = np.zeros((n, DESC_H, DESC_W), np.float32)
    luma = np.zeros((n, DESC_H, DESC_W), np.float32)
    center_depth = np.zeros_like(depth)
    center_luma = np.zeros_like(luma)
    for i in range(n):
        depth[i] = normalized_depth(crop_grid(raw_depth[i], hx[i], hy[i]))
        luma[i] = crop_grid(raw_luma[i], hx[i], hy[i])
        center_depth[i] = normalized_depth(crop_grid(raw_depth[i], 0.5, 0.5))
        center_luma[i] = crop_grid(raw_luma[i], 0.5, 0.5)
    return dict(t=moments, hx=hx, hy=hy, flow=flow, ok=ok, near=near, depth=depth, luma=luma,
                center_depth=center_depth, center_luma=center_luma)


def bar_times(track):
    """Beat track the song, then find which of the four beats is the downbeat from chord changes."""
    y, sr = librosa.load(track, sr=22050)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    synced = librosa.util.sync(chroma, beats, aggregate=np.median, pad=False).T
    change = np.r_[0, np.linalg.norm(np.diff(synced, axis=0), axis=1)]
    phase = int(np.argmax([change[p::4].sum() for p in range(4)]))
    times = librosa.frames_to_time(beats, sr=sr)
    return times, times[phase::4]


def add_tokens(city, path):
    """Attach DINOv2 tokens, and drop moments with someone close to the camera."""
    data = np.load(path)
    indices, people = data["indices"], data["people"]
    tokens = np.zeros((len(city["t"]), *data["tokens"].shape[1:]), np.float32)
    tokens[indices] = data["tokens"]
    city["tokens"] = tokens
    allowed = np.zeros(len(city["t"]), bool)
    allowed[indices] = people < MAX_PERSON
    city["ok"] = city["ok"] & allowed


def make_segments(cities, length, target_flow, extend=False):
    """Every usable stretch of footage that can fill one bar at a retimed walking speed.

    With `extend`, half a shot more walking must exist on each side, for transitions that take
    as long as the shots themselves.
    """
    segments = []
    for name, city in cities.items():
        n = len(city["t"])
        for start in np.flatnonzero(city["ok"]):
            speed = float(np.clip(target_flow / max(city["flow"][start], 1e-3), *SPEED_RANGE))
            for _ in range(2):  # the exit depends on speed and speed on the stretch, so iterate once
                end = start + int(round(length * speed / STEP))
                if end >= n:
                    break
                span_flow = np.median(city["flow"][start:end + 1])
                speed = float(np.clip(target_flow / max(span_flow, 1e-3), *SPEED_RANGE))
            end = start + int(round(length * speed / STEP))
            if end >= n or not city["ok"][end]:
                continue
            margin = int(round(length * speed / 2 / STEP)) if extend else 0
            first, last = start - margin, end + margin
            if first < 0 or last >= n or city["near"][first:last + 1].mean() < 0.7:
                continue
            segments.append((name, int(start), int(end), speed))
    return segments


def transition_costs(cities, segments):
    entry_depth = np.stack([cities[c]["depth"][s].ravel() for c, s, _, _ in segments])
    entry_luma = np.stack([cities[c]["luma"][s].ravel() for c, s, _, _ in segments])
    exit_depth = np.stack([cities[c]["depth"][e].ravel() for c, _, e, _ in segments])
    exit_luma = np.stack([cities[c]["luma"][e].ravel() for c, _, e, _ in segments])
    entry_flow = np.array([cities[c]["flow"][s] * k for c, s, _, k in segments])
    exit_flow = np.array([cities[c]["flow"][e] * k for c, _, e, k in segments])

    n = len(segments)
    cost = np.zeros((n, n), np.float32)
    for i in range(n):  # row i exits, column j enters
        cost[i] = (WEIGHTS["depth"] * np.abs(entry_depth - exit_depth[i]).mean(1)
                   + WEIGHTS["luma"] * np.abs(entry_luma - exit_luma[i]).mean(1)
                   + WEIGHTS["speed"] * np.abs(np.log(entry_flow / exit_flow[i])))
    if all("tokens" in c for c in cities.values()):
        entries = np.stack([cities[c]["tokens"][s].ravel() for c, s, _, _ in segments])
        exits = np.stack([cities[c]["tokens"][e].ravel() for c, _, e, _ in segments])
        patches = cities[segments[0][0]]["tokens"].shape[1]
        cost -= WEIGHTS["semantic"] * (exits @ entries.T / patches)
    city_ids = np.array([list(cities).index(c) for c, _, _, _ in segments])
    cost[city_ids[:, None] == city_ids[None, :]] = np.inf  # every cut changes city
    return cost


def beam_search(segments, cost, cuts, starts_time):
    """Pick one segment per bar so the summed cut cost is low and no stretch of footage repeats."""
    names = np.array([c for c, _, _, _ in segments])
    begin = np.array([starts_time[i] for i in range(len(segments))])
    beams = [(0.0, [i]) for i in np.argsort(cost.min(1))[:BEAM]]
    for _ in range(cuts):
        expanded = []
        for total, path in beams:
            row = cost[path[-1]].copy()
            for used in path:
                row[(names == names[used]) & (np.abs(begin - begin[used]) < MIN_REUSE_GAP)] = np.inf
            for j in np.argpartition(row, FANOUT)[:FANOUT]:
                if np.isfinite(row[j]):
                    expanded.append((total + float(row[j]), path + [int(j)]))
        expanded.sort(key=lambda item: item[0])
        beams = expanded[:BEAM]
    return beams[0]


def cut_stats(cities, a, b, warped):
    """Numbers for one cut as a viewer gets it: `warped` uses heading-locked crops and retiming."""
    ca, _, ea, ka = a
    cb, sb, _, kb = b
    A, B = cities[ca], cities[cb]
    depth, luma = ("depth", "luma") if warped else ("center_depth", "center_luma")
    ka, kb = (ka, kb) if warped else (1.0, 1.0)
    return {
        "depth": float(np.abs(A[depth][ea] - B[depth][sb]).mean()),
        "luma": float(np.abs(A[luma][ea] - B[luma][sb]).mean()),
        "heading_gap": 0.0 if warped else float(np.hypot(A["hx"][ea] - B["hx"][sb], A["hy"][ea] - B["hy"][sb])),
        "speed_gap": float(np.abs(np.log(max(A["flow"][ea], 1e-3) * ka / max(B["flow"][sb], 1e-3) / kb))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bars-per-shot", type=int, default=1)
    ap.add_argument("--tokens", type=Path, help="folder from walk_tokens.py, to match on scene content")
    ap.add_argument("--skip", nargs="*", default=[], help="clips to leave out")
    ap.add_argument("--extend", action="store_true", help="require walking beyond each shot, for long transitions")
    args = ap.parse_args()

    cities = {p.stem: load_city(p) for p in sorted(args.features.glob("*.npz")) if p.stem not in args.skip}
    if args.tokens:
        for name, city in cities.items():
            add_tokens(city, args.tokens / f"{name}.npz")
    for name, city in cities.items():
        print(f"{name:10s} {len(city['t'])} moments, {city['ok'].mean():.1%} usable")

    beats, bars = bar_times(args.track)
    bars = bars[::args.bars_per_shot]
    length = float(np.median(np.diff(bars)))
    print(f"{len(beats)} beats, {len(bars)} bars, bar length {length:.3f}s")

    target_flow = float(np.median(np.concatenate([c["flow"][c["ok"]] for c in cities.values()])))
    segments = make_segments(cities, length, target_flow, args.extend)
    print(f"{len(segments)} candidate segments, target flow {target_flow:.3f} widths/s")
    if len(segments) < 20:
        raise SystemExit("too few usable segments to search")

    cost = transition_costs(cities, segments)
    times = [cities[c]["t"][s] for c, s, _, _ in segments]
    cuts = len(bars) - 2
    total, path = beam_search(segments, cost, cuts, times)
    print(f"chain of {len(path)} segments, mean cut cost {total / cuts:.3f}, "
          f"random pair median {np.median(cost[np.isfinite(cost)]):.3f}")

    rng = np.random.default_rng(0)
    plan = {"bars": [float(b) for b in bars[:len(path) + 1]], "bar_length": length, "target_flow": target_flow,
            "weights": WEIGHTS, "chain": [], "random": [], "walk_random": []}
    for index in path:
        c, s, e, k = segments[index]
        city = cities[c]
        plan["chain"].append({"city": c, "start": float(city["t"][s]), "end": float(city["t"][e]), "speed": k,
                              "entry_heading": [float(city["hx"][s]), float(city["hy"][s])],
                              "exit_heading": [float(city["hx"][e]), float(city["hy"][e])]})

    # Two baselines on the same bars: any footage at all, and walking footage with no matching.
    names = list(cities)
    by_city = {c: [seg for seg in segments if seg[0] == c] for c in names}
    walk = []
    for i in range(len(path)):
        c = names[i % len(names)]
        city = cities[c]
        s = int(rng.integers(0, len(city["t"]) - 8))
        plan["random"].append({"city": c, "start": float(city["t"][s]), "speed": 1.0})
        pick = by_city[c][int(rng.integers(len(by_city[c])))]
        end = min(pick[1] + int(round(length / STEP)), len(city["t"]) - 1)
        walk.append((c, pick[1], end, 1.0))
        plan["walk_random"].append({"city": c, "start": float(city["t"][pick[1]]), "speed": 1.0})

    chain = [segments[i] for i in path]
    plan["stats"] = {
        "ours": [cut_stats(cities, a, b, True) for a, b in zip(chain, chain[1:])],
        "no_warp": [cut_stats(cities, a, b, False) for a, b in zip(chain, chain[1:])],
        "walk_random": [cut_stats(cities, a, b, False) for a, b in zip(walk, walk[1:])],
    }
    plan["cut_costs"] = [float(cost[path[i], path[i + 1]]) for i in range(cuts)]

    random_cuts = []
    for _ in range(2000):
        ca, cb = rng.choice(names, 2, replace=False)
        A, B = cities[ca], cities[cb]
        a, b = rng.integers(len(A["t"])), rng.integers(len(B["t"]))
        random_cuts.append((np.abs(A["center_depth"][a] - B["center_depth"][b]).mean(),
                            np.abs(A["center_luma"][a] - B["center_luma"][b]).mean()))
    random_cuts = np.array(random_cuts)
    plan["random_pair_median"] = {"depth": float(np.median(random_cuts[:, 0])), "luma": float(np.median(random_cuts[:, 1]))}

    args.out.write_text(json.dumps(plan, indent=1))
    for name, rows in plan["stats"].items():
        print(f"{name:12s}", {k: round(float(np.median([r[k] for r in rows])), 3) for k in rows[0]})
    print(f"{'any_random':12s}", {k: round(v, 3) for k, v in plan["random_pair_median"].items()})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
