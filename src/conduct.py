"""Let the song choose the footage: which city plays when, how fast the walk goes, and how each change happens.

Each stretch of music gets footage whose look fits it: light and warm for major harmony, colorful
and open for loud passages, crowded and detailed where many notes are played. Neighboring shots are
also chosen so their street layout lines up where they meet. Walking speed follows the music's
energy, with a burst of speed around each zoom.

The pairings follow studies of how people match sound to sight: louder with brighter and bigger,
faster with busier, major with lighter and warmer (Palmer et al. 2013; Spence 2011).

Usage: python -I src/conduct.py outputs/features outputs/walk_tokens outputs/look outputs/music.json outputs/conduct/plan.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from match import MAX_PERSON, STEP, WEIGHTS, load_city
from render import OUT_FPS

SPEED_RANGE = (0.65, 1.6)  # playback speed at the quietest and loudest moments; below 0.5 frames would repeat
CLIP_RANGE = (0.8, 1.25)  # extra correction so slow and fast walkers move alike on screen
ZOOM_IN, ZOOM_OUT = 5.0, 3.0  # how far the old shot zooms in, and how far out the new one starts
ZOOM_FRAMES = 10  # frames the old shot takes to reach full zoom
RATE = 2 * np.log(ZOOM_IN) / ZOOM_FRAMES  # zoom speed at the cut, the same on both sides of it
ARRIVE_FRAMES = 2 * np.log(ZOOM_OUT) / RATE
GHOST = 2  # frames the old shot lingers under the new one, to soften the cut inside the blur
BURST = 2.5  # extra walking speed at the peak of a zoom
MOOD_WEIGHT = 1.2  # how much fitting the music counts against lining up with the neighboring shots
LOOK = ("light", "chroma", "warm", "crowd", "detail", "open")
LOOK_WEIGHT = np.array([1.0, 1.0, 1.0, 1.5, 0.5, 0.75])  # people in view are what a viewer notices first
JOIN_WEIGHT = {"blend": 1.0, "zoom": 0.4}  # a zoom's blur hides a mismatch that a slow blend shows
BEAM, FANOUT = 150, 20
MIN_WALKING = 0.7
REUSE_GAP = 2.0  # seconds of footage left unused around every stretch already shown
MAX_PERSON_ZOOM = 0.75  # tallest person allowed, as a share of frame height, where a zoom's blur covers the join


def zoom_log(j, cut, side):
    """Log of the zoom factor at output time j (in frames) for a shot leaving or arriving at a zoom cut."""
    if side == "leave":
        u = (j - (cut - ZOOM_FRAMES)) / ZOOM_FRAMES
        if u <= 0:
            return 0.0
        return np.log(ZOOM_IN) * u * u if u <= 1 else np.log(ZOOM_IN) + RATE * (u - 1) * ZOOM_FRAMES
    u = (j - cut) / ARRIVE_FRAMES
    return 0.0 if u >= 1 else -np.log(ZOOM_OUT) * (1 - u) ** 2


def frame_curves(music):
    """Energy, mood and playback speed for every output frame."""
    n = int(music["duration"] * OUT_FPS)
    t = (np.arange(n) + 0.5) / OUT_FPS
    curves = {k: np.interp(t, music["times"], music[k]) for k in ("arousal", "valence", "density", "timbre")}
    speed = SPEED_RANGE[0] + (SPEED_RANGE[1] - SPEED_RANGE[0]) * curves["arousal"]
    for m in music["transitions"]:
        if m["kind"] != "zoom":
            continue
        cut = int(round(m["time"] * OUT_FPS))
        for j in range(max(cut - ZOOM_FRAMES, 0), min(cut + int(np.ceil(ARRIVE_FRAMES)), n)):
            u = (j + 1 - (cut - ZOOM_FRAMES)) / ZOOM_FRAMES if j < cut else 1 - (j - cut) / ARRIVE_FRAMES
            speed[j] *= 1 + BURST * u * u
    return curves, speed


def shot_windows(music, n):
    """Output frames each shot covers. A shot starts early and ends late where it overlaps a neighbor."""
    marks = [{"frame": 0, "kind": None, "frames": 0}]
    for m in music["transitions"]:
        marks.append({"frame": int(round(m["time"] * OUT_FPS)), "kind": m["kind"],
                      "frames": int(round(m["seconds"] * OUT_FPS / 2)) * 2, "why": m["why"]})
    marks.append({"frame": n, "kind": None, "frames": 0})
    shots = []
    for a, b in zip(marks, marks[1:]):
        first = a["frame"] - a["frames"] // 2
        last = b["frame"] + (b["frames"] // 2 if b["kind"] == "blend" else GHOST if b["kind"] == "zoom" else 0)
        shots.append({"enter": a["frame"], "exit": b["frame"], "first": first, "last": min(last, n), "into": a["kind"]})
    return shots, marks[1:-1]


def attach_tokens(city, path):
    """Attach DINOv2 tokens, and mark which moments have nobody close enough to disturb a join.

    A blend shows both shots at once, so nobody may be close. A zoom hides the join in blur, so
    busier moments are allowed there, which is where most of the crowded footage is.
    """
    data = np.load(path)
    tokens = np.zeros((len(city["t"]), *data["tokens"].shape[1:]), np.float32)
    tokens[data["indices"]] = data["tokens"]
    people = np.full(len(city["t"]), np.inf)
    people[data["indices"]] = data["people"]
    city["tokens"] = tokens
    city["clear"] = city["ok"] & (people < MAX_PERSON)
    city["ok"] = city["ok"] & (people < MAX_PERSON_ZOOM)


def pair_costs(cities):
    """How badly each usable moment would continue into each other one, as in match.py."""
    order = [(name, i) for name, city in cities.items() for i in np.flatnonzero(city["ok"])]
    where = {key: k for k, key in enumerate(order)}
    depth = np.stack([cities[c]["depth"][i].ravel() for c, i in order])
    luma = np.stack([cities[c]["luma"][i].ravel() for c, i in order])
    # DINOv2 tokens are compared patch by patch, so two moments match when the same things sit in the same places.
    tokens = np.stack([cities[c]["tokens"][i].ravel() for c, i in order])
    cost = -WEIGHTS["semantic"] * (tokens @ tokens.T) / cities[order[0][0]]["tokens"].shape[1]
    for row in range(len(order)):
        cost[row] += WEIGHTS["depth"] * np.abs(depth - depth[row]).mean(1) + WEIGHTS["luma"] * np.abs(luma - luma[row]).mean(1)
    return cost, where


def add_mood(cities, look_dir):
    """How each moment looks, each measure in standard deviations from the footage's average."""
    for name, city in cities.items():
        look = np.load(look_dir / f"{name}.npz")
        columns = [np.interp(city["t"], look["t_open" if k == "open" else "t"], look[k]) for k in LOOK]
        columns[LOOK.index("crowd")] = np.log1p(columns[LOOK.index("crowd")])  # the tenth person adds less than the first
        city["look"] = np.stack(columns, 1)
    everything = np.concatenate([c["look"] for c in cities.values()])
    mean, std = everything.mean(0), everything.std(0)
    for city in cities.values():
        city["look"] = (city["look"] - mean) / std
        city["look_sum"] = np.concatenate([np.zeros((1, len(LOOK))), np.cumsum(city["look"], 0)])
    # What the usable footage can offer on each measure, so the music never asks for a look that does not exist.
    usable = np.concatenate([c["look"][c["ok"]] for c in cities.values()])
    return np.percentile(usable, [10, 90], axis=0)


def mood_target(shot, reach):
    """The look a stretch of music asks for, in the order of LOOK, between the least and most the footage offers."""
    energy, major, notes, bright = shot["arousal"], shot["valence"], shot["density"], shot["timbre"]
    wanted = [0.5 * major + 0.25 * energy + 0.25 * bright, energy, major, 0.5 * notes + 0.5 * energy, notes, energy]
    return reach[0] + np.array(wanted) * (reach[1] - reach[0])


def mood_miss(looks, target):
    return (np.abs(looks - target) * LOOK_WEIGHT).sum(-1) / LOOK_WEIGHT.sum()


def candidates(cities, shot, speed, target_flow):
    """Every stretch of steady walking that can fill this shot, with its mood."""
    pre = speed[shot["first"]:shot["enter"]].sum() / OUT_FPS
    body = speed[shot["enter"]:shot["exit"]].sum() / OUT_FPS
    post = speed[shot["exit"]:shot["last"]].sum() / OUT_FPS
    found = []
    for name, city in cities.items():
        n = len(city["t"])
        for s in np.flatnonzero(city["clear"] if shot["into"] == "blend" else city["ok"]):
            factor = 1.0
            for _ in range(2):  # the span depends on the correction and the correction on the span
                e = s + int(round(body * factor / STEP))
                if e >= n:
                    break
                factor = float(np.clip(target_flow / max(np.median(city["flow"][s:e + 1]), 1e-3), *CLIP_RANGE))
            e = s + int(round(body * factor / STEP))
            first, last = s - int(np.ceil(pre * factor / STEP)), e + int(np.ceil(post * factor / STEP))
            if first < 0 or last >= n or city["near"][first:last + 1].mean() < MIN_WALKING:
                continue
            if not (city["clear"] if shot["out"] == "blend" else city["ok"])[e]:
                continue
            look = (city["look_sum"][e + 1] - city["look_sum"][s]) / (e + 1 - s)
            found.append((name, int(s), int(e), factor, look, pre * factor))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("tokens", type=Path)
    ap.add_argument("look", type=Path)
    ap.add_argument("music", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--skip", nargs="*", default=["bangkok"], help="clips to leave out")
    ap.add_argument("--mood-weight", type=float, default=MOOD_WEIGHT)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    music = json.loads(args.music.read_text())
    cities = {p.stem: load_city(p) for p in sorted(args.features.glob("*.npz")) if p.stem not in args.skip}
    for name, city in cities.items():
        attach_tokens(city, args.tokens / f"{name}.npz")
    reach = add_mood(cities, args.look)
    target_flow = float(np.median(np.concatenate([c["flow"][c["ok"]] for c in cities.values()])))
    curves, speed = frame_curves(music)
    shots, marks = shot_windows(music, len(speed))
    for shot, following in zip(shots, shots[1:] + [{"into": None}]):
        shot["out"] = following["into"]
    cost, where = pair_costs(cities)
    print(f"{len(where)} usable moments, {len(shots)} shots, {len(speed) / OUT_FPS:.1f}s")
    sizes = []

    pools, moods = [], []
    for shot in shots:
        for k, curve in curves.items():
            shot[k] = float(curve[shot["enter"]:shot["exit"]].mean())
        pool = candidates(cities, shot, speed, target_flow)
        if not pool:
            raise SystemExit(f"no footage can fill the shot at {shot['enter'] / OUT_FPS:.1f}s")
        target = mood_target(shot, reach)
        shot["target"] = [float(v) for v in target]
        pools.append(pool)
        sizes.append(len(pool))
        moods.append(mood_miss(np.array([c[4] for c in pool]), target))

    print(f"candidates per shot: {min(sizes)} to {max(sizes)}, median {int(np.median(sizes))}")

    # Beam search: each shot's mood fit, plus how well it continues from the shot before.
    beams = [(args.mood_weight * moods[0][i], [int(i)]) for i in np.argsort(moods[0])[:BEAM]]
    for k in range(1, len(shots)):
        pool = pools[k]
        names = np.array([c[0] for c in pool])
        roots = np.array([c[0].split("-")[0] for c in pool])
        starts = np.array([cities[c[0]]["t"][c[1]] for c in pool]) - REUSE_GAP
        ends = np.array([cities[c[0]]["t"][c[2]] for c in pool]) + REUSE_GAP
        entries = np.array([where[(c[0], c[1])] for c in pool])
        flows = np.array([cities[c[0]]["flow"][c[1]] * c[3] for c in pool])
        expanded = []
        for total, path in beams:
            name, _, e, factor, _, _ = pools[k - 1][path[-1]]
            join = cost[where[(name, e)], entries] + WEIGHTS["speed"] * np.abs(np.log(flows / (cities[name]["flow"][e] * factor)))
            row = args.mood_weight * moods[k] + JOIN_WEIGHT[shots[k]["into"]] * join
            row[roots == name.split("-")[0]] = np.inf  # every change moves to another city
            for earlier, index in enumerate(path):
                used = pools[earlier][index]
                moments = cities[used[0]]["t"]
                row[(names == used[0]) & (starts < moments[used[2]]) & (ends > moments[used[1]])] = np.inf
            for i in np.argpartition(row, min(FANOUT, len(row) - 1))[:FANOUT]:
                if np.isfinite(row[i]):
                    expanded.append((total + float(row[i]), path + [int(i)]))
        expanded.sort(key=lambda item: item[0])
        beams = expanded[:BEAM]
        if not beams:
            raise SystemExit(f"no footage continues into the shot at {shots[k]['enter'] / OUT_FPS:.1f}s")
    _, path = beams[0]

    finite = cost[np.isfinite(cost)]
    print("shot  time   city         speed  energy mood  mood-miss (median)  join-cost (median of all pairs %.2f)" % np.median(finite))
    used = {}
    for k, (shot, index) in enumerate(zip(shots, path)):
        name, s, e, factor, look, lead = pools[k][index]
        city = cities[name]
        shot.update({"city": name, "factor": factor, "start": float(city["t"][s] - lead),
                     "entry_time": float(city["t"][s]), "exit_time": float(city["t"][e]),
                     "entry_heading": [float(city["hx"][s]), float(city["hy"][s])],
                     "exit_heading": [float(city["hx"][e]), float(city["hy"][e])],
                     "look": [float(v) for v in look], "mood_miss": float(moods[k][index])})
        join = ""
        if k > 0:
            before = pools[k - 1][path[k - 1]]
            shot["join_cost"] = float(cost[where[(before[0], before[2])], where[(name, s)]])
            join = f"{shot['join_cost']:.2f} {shot['into']}"
        used[name.split("-")[0]] = used.get(name.split("-")[0], 0) + 1
        if len(shots) > 20 and k % 6:
            continue
        print(f"{k:3d} {shot['enter'] / OUT_FPS:6.1f}  {name:12s} {speed[shot['enter']:shot['exit']].mean() * factor:.2f}   "
              f"{shot['arousal']:.2f}  {shot['valence']:.2f}   {shot['mood_miss']:.2f} ({np.median(moods[k]):.2f})        {join}")

    args.out.write_text(json.dumps({
        "track": music["track"], "offset": music["start"], "frames": len(speed), "shots": shots, "transitions": marks,
        "speed": [float(v) for v in speed], "arousal": [float(v) for v in curves["arousal"]],
        "valence": [float(v) for v in curves["valence"]]}, indent=1))
    misses, joins = [s["mood_miss"] for s in shots], [s["join_cost"] for s in shots[1:]]
    print(f"shots per city {used}; mood miss median {np.median(misses):.2f} against {np.median(np.concatenate(moods)):.2f} "
          f"for all candidates; join cost median {np.median(joins):.2f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
