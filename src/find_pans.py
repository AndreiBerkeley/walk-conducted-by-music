"""Find stretches where the camera sweeps sideways, since those can be stitched into panoramas.

Usage: python -I src/find_pans.py outputs/features outputs/pans.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

PAIR_SECONDS = 0.1
MIN_RATE = 0.08  # frame widths per second
MIN_SWEEP = 0.7  # frame widths
MAX_GAP = 5  # flow pairs a run may dip below the rate without ending


def find_runs(u, v):
    sign = np.sign(u)
    active = (np.abs(u) > MIN_RATE) & (np.abs(v) < 0.5 * np.abs(u))
    runs = []
    i, n = 0, len(u)
    while i < n:
        if not active[i]:
            i += 1
            continue
        direction, start, end, gap = sign[i], i, i, 0
        j = i + 1
        while j < n and gap <= MAX_GAP:
            if active[j] and sign[j] == direction:
                end, gap = j, 0
            else:
                gap += 1
            j += 1
        runs.append((start, end, direction))
        i = end + 1
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    pans = {}
    for path in sorted(args.features.glob("*.npz")):
        grids = np.load(path)["grids"]
        median = np.median(grids.reshape(len(grids), -1, 2), axis=1)
        u = uniform_filter1d(median[:, 0], 5)
        v = uniform_filter1d(median[:, 1], 5)
        found = []
        for start, end, direction in find_runs(u, v):
            sweep = float(np.abs(u[start:end + 1]).sum() * PAIR_SECONDS)
            if sweep >= MIN_SWEEP:
                found.append({"start": start * PAIR_SECONDS, "end": (end + 1) * PAIR_SECONDS,
                              "sweep": sweep, "direction": "right" if direction < 0 else "left"})
        found.sort(key=lambda p: -p["sweep"])
        pans[path.stem] = found
        print(f"{path.stem:10s} {len(found)} pans, widest:",
              [(round(p["start"]), round(p["end"]), round(p["sweep"], 1), p["direction"]) for p in found[:6]])
    args.out.write_text(json.dumps(pans, indent=1))


if __name__ == "__main__":
    main()
