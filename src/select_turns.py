"""Choose pairs of camera turns from different cities that can continue into each other.

Both turns must go the same way at a similar speed, because the seam only stays fixed to the
scene if both videos slide past it together. Beyond that, scoring matches select_chain.py.

Usage: python -I src/select_turns.py outputs/turn_features.npz outputs/strips_turn outputs/turns.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from select_chain import HEIGHT, MAX_PERSON, align_tops, pair_scores, view_quality

FRAME_HALF = 960  # both panoramas must extend this far past the seam for it to cross the frame
TILE_CENTER = HEIGHT // 2
MIN_QUALITY = 0.3
MAX_SPEED_RATIO = 1.7
SPEED_WEIGHT = 0.2
JOINS = 6


def rate_at(meta, column):
    """How fast the panorama moves past the frame center around one column, in pixels per frame."""
    positions = meta["positions"]
    valid = np.flatnonzero(np.isfinite(positions))
    index = valid[np.argmin(np.abs(positions[valid] - column))]
    lo, hi = max(index - 30, 0), min(index + 30, len(positions) - 1)
    return abs(float(np.nanmedian(np.diff(positions[lo:hi + 1]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("strips", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    panos = {p["name"]: p for p in json.loads((args.strips / "panos.json").read_text())}
    data = np.load(args.features)
    quality = view_quality(data["depth"])
    names, cols = data["names"], data["cols"]
    centers = cols + TILE_CENTER
    widths = np.array([panos[n]["width"] for n in names])
    room = (centers >= FRAME_HALF) & (centers <= widths - FRAME_HALF)
    keep = (data["people"] < MAX_PERSON) & (quality >= MIN_QUALITY) & room
    names, cols, centers = names[keep], cols[keep], centers[keep]
    print(f"{keep.sum()} of {len(keep)} tiles usable from {len(set(names))} turns", flush=True)

    score, semantic, depth_gap = pair_scores(data["tokens"][keep], data["depth"][keep], data["luma"][keep])
    cities = np.array([n.rsplit("_", 1)[0].split("-")[0] for n in names])
    directions = np.array([panos[n]["direction"] for n in names])
    score[cities[:, None] == cities[None, :]] = -np.inf
    score[directions[:, None] != directions[None, :]] = -np.inf

    metas = {n: dict(np.load(args.strips / f"{n}.npz")) for n in set(names)}
    rates = np.array([rate_at(metas[n], c) for n, c in zip(names, centers)])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.abs(np.log(rates[:, None] / rates[None, :]))
    score = score - SPEED_WEIGHT * ratio
    score[~np.isfinite(ratio) | (ratio > np.log(MAX_SPEED_RATIO))] = -np.inf

    order = np.argsort(-score, axis=None)
    joins, used = [], set()
    for flat in order:
        a, b = np.unravel_index(flat, score.shape)
        if not np.isfinite(score[a, b]) or len(joins) == JOINS:
            break
        if names[a] in used or names[b] in used:
            continue
        used.update((names[a], names[b]))
        image_a = cv2.imread(str(args.strips / f"{names[a]}.jpg"))
        image_b = cv2.imread(str(args.strips / f"{names[b]}.jpg"))
        top_a, top_b = align_tops(image_a, image_b, int(cols[a]), int(cols[b]), HEIGHT)
        joins.append({"a": str(names[a]), "b": str(names[b]), "column_a": int(centers[a]), "column_b": int(centers[b]),
                      "top_a": int(top_a), "top_b": int(top_b), "direction": str(directions[a]),
                      "score": float(score[a, b]), "semantic": float(semantic[a, b]),
                      "depth_gap": float(depth_gap[a, b]), "rate_ratio": float(np.exp(ratio[a, b]))})
        print(f"{names[a]} @{centers[a]} -> {names[b]} @{centers[b]} {directions[a]}: score {score[a, b]:.3f} "
              f"semantic {semantic[a, b]:.3f} speed ratio {np.exp(ratio[a, b]):.2f}", flush=True)
    args.out.write_text(json.dumps(joins, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
