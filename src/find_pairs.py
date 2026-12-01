"""Search all the footage for pairs of moments, in different cities, that would overlap well if blended.

Two frames blend well when the same kinds of things sit in the same places: road on road, facade
on facade, sky on sky, with edges that run the same way. The search has two stages. The first
compares every pair of usable moments on stored features: DINOv2 tokens patch by patch (what is
where), depth layout and brightness. The second decodes the frames of the best few hundred pairs
and measures how well their edges agree in position and direction.

Usage: python -I src/find_pairs.py outputs/features outputs/walk_tokens data/raw outputs/pairs
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from conduct import attach_tokens
from match import WEIGHTS, load_city
from render import crop, source_frames

SHORTLIST = 400
EDGE_WEIGHT = 2.0
APART = 10.0  # seconds between chosen moments in the same clip, so the pairs found are different places
SMALL_W, SMALL_H = 320, 180


def view(raw, city, seconds, heading):
    frames = source_frames(raw / city / "clip.mp4", seconds, 0.05)
    image = crop(next(frames), *heading).copy()
    frames.close()
    return image


def edge_field(image):
    """Where edges are and which way they run, blurred so a few pixels of misalignment still count as agreeing."""
    gray = cv2.cvtColor(cv2.resize(image, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    # Products of gradients ignore whether an edge goes dark-to-light or light-to-dark.
    return np.stack([cv2.GaussianBlur(p, (0, 0), 3) for p in (gx * gx, np.sqrt(2) * gx * gy, gy * gy)])


def edge_agreement(a, b):
    """From 0 to 1: how much two frames' edges coincide in place and direction."""
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("tokens", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--skip", nargs="*", default=["bangkok"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cities = {p.stem: load_city(p) for p in sorted(args.features.glob("*.npz")) if p.stem not in args.skip}
    for name, city in cities.items():
        attach_tokens(city, args.tokens / f"{name}.npz")
    moments = [(name, int(i)) for name, city in cities.items() for i in np.flatnonzero(city["clear"])]
    tokens = np.stack([cities[c]["tokens"][i].ravel() for c, i in moments])
    depth = np.stack([cities[c]["depth"][i].ravel() for c, i in moments])
    luma = np.stack([cities[c]["luma"][i].ravel() for c, i in moments])
    patches = cities[moments[0][0]]["tokens"].shape[1]
    cost = -WEIGHTS["semantic"] * (tokens @ tokens.T) / patches
    for row in range(len(moments)):
        cost[row] += WEIGHTS["depth"] * np.abs(depth - depth[row]).mean(1) + WEIGHTS["luma"] * np.abs(luma - luma[row]).mean(1)
    roots = np.array([c.split("-")[0] for c, _ in moments])
    cost[roots[:, None] == roots[None, :]] = np.inf
    cost[np.tril_indices(len(moments))] = np.inf  # each pair once
    finite = cost[np.isfinite(cost)]
    print(f"{len(moments)} moments with nobody close, {len(finite)} pairs across cities", flush=True)

    order = np.argsort(cost, axis=None)[:SHORTLIST]
    pairs = [np.unravel_index(flat, cost.shape) for flat in order]
    fields = {}
    for k in {int(k) for pair in pairs for k in pair}:
        name, i = moments[k]
        city = cities[name]
        fields[k] = edge_field(view(args.raw, name, city["t"][i], (city["hx"][i], city["hy"][i])))
    scored = sorted((float(cost[a, b]) - EDGE_WEIGHT * edge_agreement(fields[int(a)], fields[int(b)]), int(a), int(b))
                    for a, b in pairs)

    # For comparison: how well do random pairs of the same moments agree?
    rng = np.random.default_rng(0)
    keys = list(fields)
    random_edges = [edge_agreement(fields[keys[i]], fields[keys[j]]) for i, j in rng.integers(len(keys), size=(300, 2))
                    if roots[keys[i]] != roots[keys[j]]]

    chosen = []
    for total, a, b in scored:
        times = [(moments[k][0], cities[moments[k][0]]["t"][moments[k][1]]) for k in (a, b)]
        clash = any(c == name and abs(t - seconds) < APART for pair in chosen for name, seconds in pair["times"] for c, t in times)
        if clash:
            continue
        sides = []
        for k in (a, b):
            name, i = moments[k]
            city = cities[name]
            sides.append({"city": name, "seconds": float(city["t"][i]), "heading": [float(city["hx"][i]), float(city["hy"][i])]})
        chosen.append({"a": sides[0], "b": sides[1], "times": times, "score": total, "stored_cost": float(cost[a, b]),
                       "tokens": float(tokens[a] @ tokens[b] / patches), "edges": edge_agreement(fields[a], fields[b])})
        if len(chosen) == args.count:
            break

    rows = []
    for pair in chosen:
        a = view(args.raw, pair["a"]["city"], pair["a"]["seconds"], pair["a"]["heading"])
        b = view(args.raw, pair["b"]["city"], pair["b"]["seconds"], pair["b"]["heading"])
        average = ((a.astype(np.float32) + b.astype(np.float32)) / 2).astype(np.uint8)
        tiles = [cv2.resize(t, (480, 270), interpolation=cv2.INTER_AREA) for t in (a, b, average)]
        for tile, label in zip(tiles, (pair["a"]["city"], pair["b"]["city"], f"average, edges agree {pair['edges']:.2f}")):
            cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        rows.append(np.hstack(tiles))
        del pair["times"]
        print(f"{pair['a']['city']:12s} {pair['a']['seconds']:7.1f}s  with  {pair['b']['city']:12s} {pair['b']['seconds']:7.1f}s  "
              f"tokens {pair['tokens']:.2f}  edges {pair['edges']:.2f}  stored cost {pair['stored_cost']:.2f}", flush=True)
    cv2.imwrite(str(args.out / "best_pairs.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (args.out / "pairs.json").write_text(json.dumps(chosen, indent=1))
    print(f"edge agreement: chosen pairs {np.mean([p['edges'] for p in chosen]):.2f}, shortlist median "
          f"{np.median([edge_agreement(fields[int(a)], fields[int(b)]) for a, b in pairs]):.2f}, random pairs {np.mean(random_edges):.2f}")
    print(f"stored cost: chosen {np.mean([p['stored_cost'] for p in chosen]):.2f}, all pairs median {np.median(finite):.2f}")
    print("wrote", args.out / "pairs.json")


if __name__ == "__main__":
    main()
