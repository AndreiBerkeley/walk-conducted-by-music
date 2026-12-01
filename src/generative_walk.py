"""Blend from one city's walk into another's in motion, with a generative model repainting the overlap.

Both videos keep playing. Through the blend each frame is the pixel average of the two walks, with
the weight sliding from the first to the second, and the model repaints that average so the two
streets become one. These things keep it clean:

- Only every few frames are painted. The frames between are made by carrying the two nearest
  painted frames along the motion of the walk (optical flow) and fading from one to the other, so
  details drift and morph instead of popping in and out as they do when every frame is painted
  separately.
- The two walks only mix in the middle of the blend, where the painting is strong enough to merge
  them. At the ends the painting is gentle and works on one real street alone, so it eases in and
  out without two streets ever showing at once.
- Painting starts at the middle and works outward, and where it is strong each painted frame
  takes part of its fine detail from the last one, carried along the motion (--carry), so the
  model keeps redrawing the same doors and signs. The larger shapes always come from the real mix.
- Each painted frame is given the overall color and contrast of the real footage at that moment,
  because the model paints an average of two streets, which is duller than either.
- Frames between two painted frames come out softer, since two sets of details overlap in them.
  Every frame is sharpened by the amount that evens this out, so the picture does not pulse.
- Every painted frame gets the same noise.

Carrying through every frame in order, without the motion, collapsed the picture into a
black-and-white pattern. Carrying at the gentle ends of a blend left ghosts of the invented street.
Carrying the whole picture, shapes included, made it stick to the first city and then snap to the
second within a fifth of a second.

A plain crossfade of the same two walks is written next to it for comparison.

Usage: python -I src/generative_walk.py outputs/pairs/pairs.json outputs/features data/raw outputs/generated --pair 2
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import AutoPipelineForImage2Image
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from generative_blend import matched
from match import load_city
from render import FFMPEG, OUT_FPS, OUT_H, OUT_W, SRC_FPS, crop, lab_stats, smoothstep
from split_street import headings
from turn_join import Reader

MODEL = "stabilityai/sd-turbo"
GEN_W, GEN_H = 1152, 648  # 1280x720 is sharper still but several times slower on a 16 GB laptop
PROMPT = "a photograph of a city street, natural light, sharp focus, realistic"
LEAD = 1.0  # seconds of each city alone, before and after the blend
FADE = 0.15  # share of the blend, at each end, over which the painted picture fades in or out
MODEL_STEPS = 2  # denoising steps the model runs on each painted frame
WEAKEST = 0.1  # below this strength a frame is left unpainted
FLOW_W, FLOW_H = 640, 360
SHARPEN = 0.6  # strength of the unsharp mask applied to every frame of a blend, before the evening out
MIX_START = 0.05  # the two walks mix only between this share of the blend and its mirror image
CARRY_SIGMA = 16  # pixels at painting size; things smaller than about three times this count as detail to carry
CARRY_FROM = 0.3  # painting strength below which nothing is carried from the neighboring painted frame
DETAIL_SIGMA = 1.5  # pixels; detail is what a blur of this size removes


def walk(raw, city, side, seconds, first):
    """Yield heading-centered frames of one walk, starting `first` seconds from its matched moment."""
    times = side["seconds"] + first + np.arange(int(seconds * OUT_FPS)) / OUT_FPS
    hx, hy = headings(city, times)
    reader = Reader(raw / side["city"] / "clip.mp4", times[0], seconds + 0.3)
    try:
        for n in range(len(times)):
            yield crop(reader.at(int(round((times[n] - times[0]) * SRC_FPS))), hx[n], hy[n])
    finally:
        reader.frames.close()


def encoder(path):
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(OUT_FPS),
           "-i", "-", "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def paint(pipe, frame, strength, carried=None, carry=0.0):
    """The frame repainted by the model at the given strength, or the frame itself if the strength is negligible."""
    if strength < WEAKEST:
        return frame
    given = cv2.cvtColor(cv2.resize(frame, (GEN_W, GEN_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    if carried is not None and carry > 0:
        # Only the detail of the last painted frame is carried. The larger shapes stay those of the real mix, which
        # changes gradually; carrying the whole picture made the street stick to one city and then snap to the other.
        carried = cv2.cvtColor(cv2.resize(carried, (GEN_W, GEN_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
        given = given.astype(np.float32)
        shapes = cv2.GaussianBlur(given, (0, 0), CARRY_SIGMA)
        details = carry * (carried - cv2.GaussianBlur(carried, (0, 0), CARRY_SIGMA)) + (1 - carry) * (given - shapes)
        given = np.clip(shapes + details, 0, 255).astype(np.uint8)
    # The model runs a whole number of steps, so the strength is set through how many steps the schedule has.
    steps = max(int(round(MODEL_STEPS / strength)), MODEL_STEPS)
    result = pipe(prompt=PROMPT, image=Image.fromarray(given), num_inference_steps=steps, strength=(MODEL_STEPS + 0.01) / steps,
                  guidance_scale=0.0, generator=torch.Generator("cpu").manual_seed(1)).images[0]
    return cv2.resize(cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)


def motion(first, second, finder):
    """How far each pixel moves from one frame to another, in full-size pixels."""
    small = [cv2.cvtColor(cv2.resize(f, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in (first, second)]
    flow = cv2.GaussianBlur(finder.calc(small[0], small[1], None), (0, 0), 3)
    return cv2.resize(flow, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR) * (OUT_W / FLOW_W)


def between(painted_a, painted_b, flow, share, grid):
    """A frame part of the way from one painted frame to the next, each carried along the motion to that moment."""
    from_a = cv2.remap(painted_a, grid[0] - share * flow[..., 0], grid[1] - share * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    from_b = cv2.remap(painted_b, grid[0] + (1 - share) * flow[..., 0], grid[1] + (1 - share) * flow[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    # The fade spends longer near each painted frame than halfway between them, where two sets of details overlap and blur.
    fade = smoothstep(share)
    return cv2.addWeighted(from_a, 1 - fade, from_b, fade, 0)


def crisp(picture, amount):
    """Restore fine detail lost by painting at a lower resolution and by fading between painted frames."""
    return cv2.addWeighted(picture, 1 + amount, cv2.GaussianBlur(picture, (0, 0), DETAIL_SIGMA), -amount, 0)


def detail(picture):
    """How much fine detail a frame has."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(((gray - cv2.GaussianBlur(gray, (0, 0), DETAIL_SIGMA)) ** 2).mean())


def mix_share(progress):
    """How much of the second walk shows at each point of a blend: none, then all the change in the middle, then all of it."""
    return smoothstep(np.clip((progress - MIX_START) / (1 - 2 * MIX_START), 0, 1))


def crossfade(first, second):
    """The plain pixel mix of two walks over a blend."""
    share = mix_share((np.arange(len(first)) + 0.5) / len(first))
    return [cv2.addWeighted(a, float(1 - w), b, float(w), 0) for a, b, w in zip(first, second, share)]


def recolored(picture, mean, spread):
    """A frame with its overall color and contrast set to the given Lab mean and spread."""
    own_mean, own_spread = lab_stats(picture)
    gain = np.clip(spread / np.maximum(own_spread, 1e-3), 0.7, 1.6)
    lab = (cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_BGR2Lab) - own_mean) * gain + mean
    return (np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR), 0, 1) * 255).astype(np.uint8)


def load_painter():
    pipe = AutoPipelineForImage2Image.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16").to("mps")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def painted_blend(pipe, first, second, peak=0.5, every=6, carry=0.25):
    """Blend two walks, given as equally long lists of frames, into one painted sequence of the same length.

    One frame in `every` is painted, most strongly in the middle. The rest are made by carrying
    the two nearest painted frames along the motion between them and fading from one to the other.
    """
    count = len(first)
    plain = crossfade(first, second)
    progress = (np.arange(count) + 0.5) / count
    share = mix_share(progress)
    strength = peak * np.sin(np.pi * progress)
    keys = sorted(set(range(0, count, every)) | {count - 1})
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid = np.meshgrid(np.arange(OUT_W, dtype=np.float32), np.arange(OUT_H, dtype=np.float32))

    def painted_at(i, carried=None, carried_share=0.0):
        if strength[i] < WEAKEST:
            return plain[i]
        # The model paints a mix of two streets, which is duller than either, so the real footage sets the color.
        (mean_a, spread_a), (mean_b, spread_b) = lab_stats(first[i]), lab_stats(second[i])
        return recolored(paint(pipe, plain[i], strength[i], carried, carried_share),
                         mean_a + share[i] * (mean_b - mean_a), spread_a + share[i] * (spread_b - spread_a))

    middle = int(np.argmin(np.abs(np.array(keys) - count / 2)))
    painted = {keys[middle]: painted_at(keys[middle])}
    for step in (1, -1):
        for k in range(middle, len(keys) - 1 if step == 1 else 0, step):
            here, there = keys[k], keys[k + step]
            # Nothing is carried where the painting is too gentle to merge it in, or it would show as a ghost.
            carried_share = carry * float(np.clip((strength[there] - CARRY_FROM) / (peak - CARRY_FROM), 0, 1))
            carried = None
            if carried_share > 0:
                flow = motion(plain[there], plain[here], finder)
                carried = cv2.remap(painted[here], grid[0] + flow[..., 0], grid[1] + flow[..., 1], cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
            painted[there] = painted_at(there, carried, carried_share)

    pictures = []
    for a, b in zip(keys, keys[1:]):
        flow = motion(plain[a], plain[b], finder)
        pictures.extend(painted[a] if i == a else between(painted[a], painted[b], flow, (i - a) / (b - a), grid) for i in range(a, b))
    pictures.append(painted[keys[-1]])
    # Frames between two painted frames are softer than the painted ones. Sharpen each by what brings it level with them.
    found = np.array([detail(picture) for picture in pictures])
    wanted = np.interp(np.arange(count), keys, found[keys])
    extra = np.clip(np.sqrt(wanted / np.maximum(found, 1e-6)) - 1, 0, 1.5)
    blended = []
    for i, picture in enumerate(pictures):
        weight = smoothstep(float(np.clip(min(progress[i], 1 - progress[i]) / FADE, 0, 1)))
        blended.append(cv2.addWeighted(plain[i], 1 - weight, crisp(picture, (1 + SHARPEN) * (1 + extra[i]) - 1), weight, 0))
    return blended


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", type=Path)
    ap.add_argument("features", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pair", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=2.0, help="length of the blend")
    ap.add_argument("--peak", type=float, default=0.5, help="painting strength at the middle of the blend")
    ap.add_argument("--every", type=int, default=6, help="paint one frame in this many; 1 paints every frame separately")
    ap.add_argument("--carry", type=float, default=0.25, help="share of the model's next input whose fine detail comes from the last painted frame")
    ap.add_argument("--name", help="name for the output files")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pair = json.loads(args.pairs.read_text())[args.pair]
    name = args.name or f"walk_{pair['a']['city']}_{pair['b']['city']}"
    cities = [load_city(args.features / f"{side['city']}.npz") for side in (pair["a"], pair["b"])]
    lead, blend = int(LEAD * OUT_FPS), int(args.seconds * OUT_FPS)
    # The matched moment sits at the middle of the blend for both walks.
    frames_a = list(walk(args.raw, cities[0], pair["a"], LEAD + args.seconds, -(LEAD + args.seconds / 2)))
    frames_b = list(walk(args.raw, cities[1], pair["b"], LEAD + args.seconds, -args.seconds / 2))
    # One fixed color match, taken where the two walks meet.
    stats = lab_stats(frames_a[lead + blend // 2]), lab_stats(frames_b[blend // 2])
    frames_a = [matched(f, stats[0], stats[1]) for f in frames_a]
    frames_b = [matched(f, stats[1], stats[0]) for f in frames_b]
    first, second = frames_a[lead:], frames_b[:blend]
    plain = crossfade(first, second)

    pipe = load_painter()
    began = time.time()
    blended = painted_blend(pipe, first, second, args.peak, args.every, args.carry)

    for suffix, middle in (("generated", blended), ("plain", plain)):
        video = encoder(args.out / f"{name}_{suffix}.mp4")
        for frame in frames_a[:lead] + middle + frames_b[blend:]:
            video.stdin.write(np.ascontiguousarray(frame).tobytes())
        video.stdin.close()
        video.wait()
    shown = [int(blend * (k + 0.5) / 6) for k in range(6)]
    small = lambda frame: cv2.resize(frame, (426, 240), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(args.out / f"{name}_frames.jpg"), np.vstack([np.hstack([small(plain[i]) for i in shown]),
                                                               np.hstack([small(blended[i]) for i in shown])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{name}: {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
