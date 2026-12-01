"""Join one panorama per city into a single continuous image, then render a pan across it.

For each pair of panoramas the search looks for columns where their layouts agree, for example sky
above, buildings, then ground at the same heights. A minimum-cost seam runs through that overlap,
and Laplacian pyramid blending hides it. Color shifts gradually along each panorama, so both sides
agree at the seam without any sudden change.

Usage: python -I src/join_panos.py outputs/strips outputs/track.wav outputs/world
"""
import argparse
import itertools
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import librosa
import numpy as np
from scipy.interpolate import PchipInterpolator

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CANDIDATES = ["istanbul_89", "istanbul_440", "venice_415", "venice_564", "bangkok_71", "bangkok_358",
              "stockholm_160", "stockholm_470"]
HEIGHT = 840
LOW = 6  # search resolution divisor
OVERLAP = 480
STRIDE = 6
PYRAMID_LEVELS = 6
OUT_W, OUT_H, OUT_FPS = 1280, 720, 60
WINDOW_W = int(HEIGHT * OUT_W / OUT_H)


def to_lab(image):
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


def to_bgr(lab):
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1) * 255).astype(np.uint8)


def load(folder, name):
    image = cv2.imread(str(folder / f"{name}.jpg"))
    small = cv2.resize(image, (image.shape[1] // LOW, image.shape[0] // LOW), interpolation=cv2.INTER_AREA)
    return {"name": name, "city": name.rsplit("_", 1)[0], "image": image, "lab": to_lab(small)}


def window_means(lab, width):
    summed = np.cumsum(np.concatenate([np.zeros_like(lab[:, :1]), lab], axis=1), axis=1)
    return (summed[:, width:] - summed[:, :-width]) / width


def pair_search(a, b):
    """Best place to overlap the right part of a with the left part of b."""
    w = OVERLAP // LOW
    band = HEIGHT // LOW
    means_a, means_b = window_means(a["lab"], w), window_means(b["lab"], w)
    cols_a = np.arange(int(a["lab"].shape[1] * 0.6), means_a.shape[1], STRIDE)
    cols_b = np.arange(0, int(b["lab"].shape[1] * 0.4), STRIDE)
    slack = min(a["lab"].shape[0], b["lab"].shape[0]) - band
    if slack < 0 or not len(cols_a) or not len(cols_b):
        return None
    top_a, top_b = (a["lab"].shape[0] - band) // 2, (b["lab"].shape[0] - band) // 2

    candidates = []
    for dy in range(-slack // 2, slack // 2 + 1, 2):
        ya = max(top_a - dy // 2, 0)
        yb = max(top_b + dy - dy // 2, 0)
        if ya + band > a["lab"].shape[0] or yb + band > b["lab"].shape[0]:
            continue
        da = means_a[ya:ya + band, cols_a]
        db = means_b[yb:yb + band, cols_b]
        # Color is corrected later, so compare layout: each profile relative to its own mean.
        da = da - da.mean(axis=0, keepdims=True)
        db = db - db.mean(axis=0, keepdims=True)
        cost = np.abs(da[:, :, None] - db[:, None, :]).mean(axis=(0, 3))
        for i, j in zip(*np.unravel_index(np.argsort(cost, axis=None)[:12], cost.shape)):
            candidates.append((float(cost[i, j]), int(cols_a[i]), int(cols_b[j]), ya, yb))

    # Refine on the actual image patches, since profiles ignore where edges sit horizontally.
    best = None
    for _, ca, cb, ya, yb in sorted(candidates)[:60]:
        pa = a["lab"][ya:ya + band, ca:ca + w]
        pb = b["lab"][yb:yb + band, cb:cb + w]
        diff = np.abs((pa - pa.mean((0, 1))) - (pb - pb.mean((0, 1)))).mean()
        edges = np.abs(np.gradient(pa[..., 0], axis=1) - np.gradient(pb[..., 0], axis=1)).mean()
        score = float(diff + 0.5 * edges)
        if best is None or score < best["score"]:
            best = {"score": score, "col_a": ca * LOW, "col_b": cb * LOW, "top_a": ya * LOW, "top_b": yb * LOW}
    return best


def choose_order(panos):
    joins = {}
    for a, b in itertools.permutations(panos, 2):
        if a["city"] != b["city"]:
            found = pair_search(a, b)
            if found:
                joins[a["name"], b["name"]] = found
    print(f"searched {len(joins)} pairs", flush=True)
    cities = sorted({p["city"] for p in panos})
    options = [[p["name"] for p in panos if p["city"] == c] for c in cities]
    best_chain, best_cost = None, np.inf
    for pick in itertools.product(*options):
        for chain in itertools.permutations(pick):
            pairs = list(zip(chain, chain[1:]))
            if all(p in joins for p in pairs):
                cost = sum(joins[p]["score"] for p in pairs)
                if cost < best_cost:
                    best_chain, best_cost = chain, cost
    return best_chain, joins


def level_band(image, top_left, top_right):
    """Crop a band of fixed height whose top edge drifts gently from one end to the other."""
    h, w = image.shape[:2]
    tops = np.round(np.linspace(top_left, top_right, w)).astype(int)
    tops = np.clip(tops, 0, h - HEIGHT)
    rows = tops[None, :] + np.arange(HEIGHT)[:, None]
    return image[rows, np.arange(w)[None, :]]


def graded(lab, left, right):
    """Blend per-column between the color corrections wanted at each end."""
    w = lab.shape[1]
    x = np.linspace(0, 1, w, dtype=np.float32)
    x = (x * x * (3 - 2 * x))[None, :, None]
    gain = left[0] + (right[0] - left[0]) * x
    offset = left[1] + (right[1] - left[1]) * x
    return (lab * gain + offset).astype(np.float32)


def toward(stats, other):
    mean, std = stats
    target_mean, target_std = (mean + other[0]) / 2, (std + other[1]) / 2
    gain = np.clip(target_std / np.maximum(std, 1e-3), 0.75, 1.3)
    return gain[None, None].astype(np.float32), (target_mean - mean * gain)[None, None].astype(np.float32)


def seam_mask(a, b):
    """Lowest-cost top-to-bottom path through the overlap. Returns 1 where b should show."""
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).sum(2)
    gray_a, gray_b = a.mean(2).astype(np.float32), b.mean(2).astype(np.float32)
    edges = np.abs(cv2.Sobel(gray_a, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray_b, cv2.CV_32F, 1, 0))
    energy = cv2.GaussianBlur(diff + 0.5 * edges, (0, 0), 3)
    h, w = energy.shape
    margin = w // 6
    energy[:, :margin] = energy[:, -margin:] = energy.max() * 4  # keep the seam away from the edges
    total = energy.copy()
    for y in range(1, h):
        left = np.r_[np.inf, total[y - 1, :-1]]
        right = np.r_[total[y - 1, 1:], np.inf]
        total[y] += np.minimum(np.minimum(left, total[y - 1]), right)
    path = np.zeros(h, int)
    path[-1] = int(np.argmin(total[-1]))
    for y in range(h - 2, -1, -1):
        x = path[y + 1]
        lo, hi = max(x - 1, 0), min(x + 2, w)
        path[y] = lo + int(np.argmin(total[y, lo:hi]))
    mask = (np.arange(w)[None, :] >= path[:, None]).astype(np.float32)
    return mask, int(np.median(path))


def pyramid_blend(a, b, mask):
    gauss_mask = [mask]
    gauss_a, gauss_b = [a.astype(np.float32)], [b.astype(np.float32)]
    for _ in range(PYRAMID_LEVELS):
        gauss_mask.append(cv2.pyrDown(gauss_mask[-1]))
        gauss_a.append(cv2.pyrDown(gauss_a[-1]))
        gauss_b.append(cv2.pyrDown(gauss_b[-1]))
    gauss_mask = [m[..., None] for m in gauss_mask]
    result = gauss_a[-1] * (1 - gauss_mask[-1]) + gauss_b[-1] * gauss_mask[-1]
    for level in range(PYRAMID_LEVELS - 1, -1, -1):
        size = (gauss_a[level].shape[1], gauss_a[level].shape[0])
        lap_a = gauss_a[level] - cv2.pyrUp(gauss_a[level + 1], dstsize=size)
        lap_b = gauss_b[level] - cv2.pyrUp(gauss_b[level + 1], dstsize=size)
        m = gauss_mask[level]
        result = cv2.pyrUp(result, dstsize=size) + lap_a * (1 - m) + lap_b * m
    return np.clip(result, 0, 255).astype(np.uint8)


def compose(panos, chain, joins, start_col=0, end_col=None):
    by_name = {p["name"]: p for p in panos}
    links = [joins[pair] for pair in zip(chain, chain[1:])]

    # Vertical placement and color targets at both ends of each panorama.
    tops, stats_in, stats_out = [], [], []
    for i, name in enumerate(chain):
        image = by_name[name]["image"]
        centered = (image.shape[0] - HEIGHT) // 2
        left = links[i - 1]["top_b"] if i > 0 else None
        right = links[i]["top_a"] if i < len(links) else None
        left = right if left is None else left
        right = left if right is None else right
        tops.append((left if left is not None else centered, right if right is not None else centered))

    bands = [level_band(by_name[n]["image"], *tops[i]) for i, n in enumerate(chain)]
    labs = [to_lab(band) for band in bands]
    for i in range(len(chain)):
        if i > 0:
            c = links[i - 1]["col_b"]
            patch = labs[i][:, c:c + OVERLAP].reshape(-1, 3)
            stats_in.append((patch.mean(0), patch.std(0)))
        else:
            stats_in.append(None)
        if i < len(links):
            c = links[i]["col_a"]
            patch = labs[i][:, c:c + OVERLAP].reshape(-1, 3)
            stats_out.append((patch.mean(0), patch.std(0)))
        else:
            stats_out.append(None)

    identity = (np.ones((1, 1, 3), np.float32), np.zeros((1, 1, 3), np.float32))
    images = []
    for i in range(len(chain)):
        left = toward(stats_in[i], stats_out[i - 1]) if i > 0 else identity
        right = toward(stats_out[i], stats_in[i + 1]) if i < len(links) else identity
        images.append(to_bgr(graded(labs[i], left, right)))

    # Lay the panoramas out left to right, joined at the overlaps the search found.
    seams = []
    canvas = images[0][:, :links[0]["col_a"] + OVERLAP].copy()
    context = 2 ** PYRAMID_LEVELS * 4
    for i, link in enumerate(links):
        next_image = images[i + 1]
        col_b = link["col_b"]
        end = links[i + 1]["col_a"] + OVERLAP if i + 1 < len(links) else (end_col or next_image.shape[1])
        x = canvas.shape[1] - OVERLAP
        a_patch = canvas[:, x:]
        b_patch = next_image[:, col_b:col_b + OVERLAP]
        mask, seam_x = seam_mask(a_patch, b_patch)

        # Blend with context on both sides so the low frequencies have room to transition.
        left_context = min(context, x)
        right_context = min(context, end - col_b - OVERLAP)
        a_wide = np.hstack([canvas[:, x - left_context:], images[i][:, links[i]["col_a"] + OVERLAP:][:, :right_context]])
        b_wide = next_image[:, col_b - min(left_context, col_b):col_b + OVERLAP + right_context]
        if b_wide.shape[1] < a_wide.shape[1]:
            missing = a_wide.shape[1] - b_wide.shape[1]
            b_wide = np.hstack([a_wide[:, :missing], b_wide])
        if a_wide.shape[1] < b_wide.shape[1]:
            b_wide = b_wide[:, -a_wide.shape[1]:]
        wide_mask = np.hstack([np.zeros((HEIGHT, left_context), np.float32), mask,
                               np.ones((HEIGHT, a_wide.shape[1] - left_context - OVERLAP), np.float32)])
        merged = pyramid_blend(a_wide, b_wide, wide_mask)
        canvas = np.hstack([canvas[:, :x - left_context], merged, next_image[:, col_b + OVERLAP + right_context:end]])
        seams.append(x + seam_x - start_col)
    return canvas[:, start_col:], seams


def beat_bars(track):
    y, sr = librosa.load(track, sr=22050)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    return beats, float(np.median(np.diff(beats)))


def render_pan(canvas, seams, track, path, seconds):
    """Pan across the image, slightly easing speed so each seam crosses center on a bar line."""
    beats, beat = beat_bars(track)
    bar = 4 * beat
    end = canvas.shape[1] - WINDOW_W
    speed = end / seconds
    keys_t, keys_x = [0.0], [0.0]
    for seam in seams:
        wanted = (seam - WINDOW_W / 2) / speed
        keys_t.append(max(round(wanted / bar) * bar, keys_t[-1] + bar))
        keys_x.append(seam - WINDOW_W / 2)
    keys_t.append(seconds)
    keys_x.append(end)
    position = PchipInterpolator(keys_t, keys_x)

    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
           "-r", str(OUT_FPS), "-i", "-", "-i", str(track), "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", str(path)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(int(seconds * OUT_FPS)):
        x = float(position(f / OUT_FPS))
        # Subpixel panning keeps slow movement from stepping one pixel at a time.
        x0 = int(x)
        patch = canvas[:, x0:x0 + WINDOW_W + 2]
        scale = OUT_W / WINDOW_W
        transform = np.array([[scale, 0, -(x - x0) * scale], [0, OUT_H / HEIGHT, 0]], np.float32)
        frame = cv2.warpAffine(patch, transform, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    encoder.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("strips", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=48.0)
    ap.add_argument("--chain", type=Path, help="joins chosen by select_chain.py, instead of searching here")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    span = {}
    if args.chain:
        global OVERLAP
        chosen = json.loads(args.chain.read_text())
        span = {"start_col": chosen["start_col"], "end_col": chosen["end_col"]}
        chain, OVERLAP = tuple(chosen["chain"]), chosen["overlap"]
        panos = [load(args.strips, name) for name in chain]
        joins = dict(zip(zip(chain, chain[1:]), chosen["links"]))
    else:
        panos = [load(args.strips, name) for name in CANDIDATES]
        chain, joins = choose_order(panos)
    print("chain:", chain, [round(joins[p]["score"], 2) for p in zip(chain, chain[1:])], flush=True)
    canvas, seams = compose(panos, chain, joins, **span)
    print(f"canvas {canvas.shape[1]}x{canvas.shape[0]}, seams at {seams}", flush=True)
    cv2.imwrite(str(args.out / "world_panorama.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
    for i, seam in enumerate(seams):
        crop = canvas[:, max(seam - 1200, 0):seam + 1200]
        cv2.imwrite(str(args.out / f"seam_{i + 1}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (args.out / "world.json").write_text(json.dumps({"chain": chain, "seams": seams}, indent=1))
    render_pan(canvas, seams, args.track, args.out / "world_pan.mp4", args.seconds)
    print("wrote", args.out / "world_pan.mp4")


if __name__ == "__main__":
    main()
