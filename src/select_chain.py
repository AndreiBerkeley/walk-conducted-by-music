"""Choose which panorama regions to join, by matching what is in them.

Every tile of every panorama is compared with every tile from other cities. A good join has the
same kind of thing in the same place (DINOv2 tokens), the same scene layout (depth), compatible
light, and nobody close to the camera. Dynamic programming then picks the best route through one
panorama per city, keeping enough of each panorama to be worth seeing.

Usage: python -I src/select_chain.py outputs/pano_features.npz outputs/strips_all outputs/chain.json
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

MAX_PERSON = 0.3  # tallest allowed person, as a fraction of tile height
MIN_SPAN = 1680  # pixels of a panorama that must survive between its two joins
WEIGHTS = {"semantic": 1.0, "depth": 0.8, "layout": 0.5, "exposure": 0.5}
MIN_QUALITY = 0.35  # open-view score a join needs, and the break-even for showing a tile
PERSON_PENALTY = 0.5
VIEW_WEIGHT = 0.04
MIN_JOIN = 0.0  # below this a join looks like two photos glued together, however good the views
HEIGHT = 840


def pair_scores(tokens, depth, luma):
    n = len(tokens)
    flat = tokens.reshape(n, -1).astype(np.float32)
    semantic = flat @ flat.T / tokens.shape[1]

    d = depth.reshape(n, -1)
    depth_gap = np.abs(d[:, None] - d[None, :]).mean(2)
    mean_luma = luma.mean((1, 2))
    l = luma.reshape(n, -1) - mean_luma[:, None]
    layout_gap = np.abs(l[:, None] - l[None, :]).mean(2)
    exposure_gap = np.abs(mean_luma[:, None] - mean_luma[None, :])
    score = (WEIGHTS["semantic"] * semantic - WEIGHTS["depth"] * depth_gap
             - WEIGHTS["layout"] * layout_gap - WEIGHTS["exposure"] * exposure_gap)
    return score, semantic, depth_gap


def view_quality(depth):
    """High for open views: ground close to the camera at the bottom, distance at the top.

    A close wall is about equally far everywhere, so it scores near zero. Depth is normalized per
    tile, which makes this a measure of scene shape rather than absolute distance.
    """
    rows = depth.mean(2)
    return rows[:, -5:].mean(1) - rows[:, :5].mean(1)


def reward_prefix(names, cols, quality, people):
    """Running total of how worthwhile each panorama is to look at, up to each tile."""
    reward = quality - MIN_QUALITY - PERSON_PENALTY * (people >= MAX_PERSON)
    prefix = np.zeros(len(names))
    for name in np.unique(names):
        tiles = np.flatnonzero(names == name)
        tiles = tiles[np.argsort(cols[tiles])]
        prefix[tiles] = np.cumsum(reward[tiles]) * VIEW_WEIGHT
    return prefix


def best_route(order, cities, names, cols, score, prefix):
    """Best chain visiting `order`, scored on its joins and on what is shown between them."""
    tiles_of = [np.flatnonzero(cities == c) for c in order]
    n = len(names)
    value = np.full(n, -np.inf)
    value[tiles_of[0]] = 0.0
    parents = []

    def best_exits(tiles_in_city):
        exit_value = np.full(n, -np.inf)
        exit_from = np.full(n, -1)
        for name in np.unique(names[tiles_in_city]):
            tiles = tiles_in_city[names[tiles_in_city] == name]
            tiles = tiles[np.argsort(cols[tiles])]
            best, best_tile, entry = -np.inf, -1, 0
            for tile in tiles:
                while entry < len(tiles) and cols[tiles[entry]] + MIN_SPAN <= cols[tile]:
                    candidate = value[tiles[entry]] - prefix[tiles[entry]]
                    if candidate > best:
                        best, best_tile = candidate, tiles[entry]
                    entry += 1
                if best_tile >= 0:
                    exit_value[tile], exit_from[tile] = best + prefix[tile], best_tile
        return exit_value, exit_from

    for stage in range(len(order) - 1):
        exit_value, exit_from = best_exits(tiles_of[stage])
        candidates = exit_value[:, None] + score
        following = tiles_of[stage + 1]
        chosen = np.argmax(candidates[:, following], axis=0)
        next_value = np.full(n, -np.inf)
        next_value[following] = candidates[chosen, following]
        link_from = np.full(n, -1)
        link_from[following] = chosen
        parents.append((exit_from, link_from))
        value = next_value

    exit_value, exit_from = best_exits(tiles_of[-1])
    end = int(np.argmax(exit_value))
    total = float(exit_value[end])
    if not np.isfinite(total):
        return -np.inf, None, None, None
    links, tile = [], int(exit_from[end])
    for from_exit, link_from in reversed(parents):
        exit_tile = int(link_from[tile])
        if exit_tile < 0:
            return -np.inf, None, None, None
        links.append((exit_tile, tile))
        tile = int(from_exit[exit_tile])
        if tile < 0:
            return -np.inf, None, None, None
    return total, links[::-1], tile, end


def align_tops(image_a, image_b, col_a, col_b, overlap):
    slack_a, slack_b = image_a.shape[0] - HEIGHT, image_b.shape[0] - HEIGHT
    rows_a = cv2.cvtColor(image_a[:, col_a:col_a + overlap], cv2.COLOR_BGR2GRAY).mean(1)
    rows_b = cv2.cvtColor(image_b[:, col_b:col_b + overlap], cv2.COLOR_BGR2GRAY).mean(1)
    best, tops = np.inf, (slack_a // 2, slack_b // 2)
    for top_a in range(0, slack_a + 1, 8):
        for top_b in range(0, slack_b + 1, 8):
            pa = rows_a[top_a:top_a + HEIGHT]
            pb = rows_b[top_b:top_b + HEIGHT]
            # Staying near center keeps crops from running out of frame along the panorama.
            cost = np.abs((pa - pa.mean()) - (pb - pb.mean())).mean()
            cost += 0.02 * (abs(top_a - slack_a / 2) + abs(top_b - slack_b / 2))
            if cost < best:
                best, tops = cost, (top_a, top_b)
    return tops


def contact_sheet(joins, names, cols, strips, path, count=12):
    rows = []
    for score, a, b in joins[:count]:
        tiles = []
        for t in (a, b):
            image = cv2.imread(str(strips / f"{names[t]}.jpg"))
            top = (image.shape[0] - HEIGHT) // 2
            tile = cv2.resize(image[top:top + HEIGHT, cols[t]:cols[t] + HEIGHT], (300, 300), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, str(names[t]), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles + [np.zeros((300, 12, 3), np.uint8)]))
    grid = [np.hstack(rows[i:i + 3]) for i in range(0, len(rows) - len(rows) % 3, 3)]
    cv2.imwrite(str(path), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("strips", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    data = np.load(args.features)
    quality = view_quality(data["depth"])
    prefix = reward_prefix(data["names"], data["cols"], quality, data["people"])
    keep = (data["people"] < MAX_PERSON) & (quality >= MIN_QUALITY)
    names, cols, prefix = data["names"][keep], data["cols"][keep], prefix[keep]
    tokens, depth, luma = data["tokens"][keep], data["depth"][keep], data["luma"][keep]
    cities = np.array([n.rsplit("_", 1)[0].split("-")[0] for n in names])
    print(f"{keep.sum()} of {len(keep)} tiles are open views with nobody close to the camera:",
          {c: int((cities == c).sum()) for c in sorted(set(cities))}, flush=True)

    score, semantic, depth_gap = pair_scores(tokens, depth, luma)
    score[cities[:, None] == cities[None, :]] = -np.inf
    score[score < MIN_JOIN] = -np.inf

    upper = np.argwhere(np.isfinite(score))
    order = np.argsort(-score[upper[:, 0], upper[:, 1]])[:400]
    print(f"{np.isfinite(score).sum()} cross-city joins pass, best {np.nanmax(score[np.isfinite(score)]):.3f}", flush=True)
    joins, seen = [], set()
    for k in order:
        a, b = upper[k]
        key = (names[a], names[b])
        if key not in seen:
            seen.add(key)
            joins.append((float(score[a, b]), int(a), int(b)))
    contact_sheet(joins, names, cols, args.strips, args.out.with_name("top_joins.jpg"))

    best_total, best_route_found = -np.inf, None
    available = sorted(set(cities))
    routes = itertools.chain(*(itertools.permutations(available, k) for k in range(3, len(available) + 1)))
    for route in routes:
        total, links, first, last = best_route(route, cities, names, cols, score, prefix)
        if links is not None and total > best_total:
            best_total, best_route_found = total, (links, first, last)
    if best_route_found is None:
        raise SystemExit("no route found")
    best_links, first, last = best_route_found

    chain = [str(names[a]) for a, _ in best_links] + [str(names[best_links[-1][1]])]
    overlap = HEIGHT
    links = []
    for a, b in best_links:
        image_a = cv2.imread(str(args.strips / f"{names[a]}.jpg"))
        image_b = cv2.imread(str(args.strips / f"{names[b]}.jpg"))
        top_a, top_b = align_tops(image_a, image_b, int(cols[a]), int(cols[b]), overlap)
        links.append({"col_a": int(cols[a]), "col_b": int(cols[b]), "top_a": int(top_a), "top_b": int(top_b),
                      "score": float(score[a, b]), "semantic": float(semantic[a, b]), "depth_gap": float(depth_gap[a, b])})
        print(f"{names[a]} @{cols[a]} -> {names[b]} @{cols[b]}: score {score[a, b]:.3f} "
              f"semantic {semantic[a, b]:.3f} depth gap {depth_gap[a, b]:.3f}", flush=True)
    args.out.write_text(json.dumps({"chain": chain, "links": links, "overlap": overlap, "start_col": int(cols[first]),
                                    "end_col": int(cols[last]) + HEIGHT}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
