"""Test blending two streets with a generative model instead of averaging their pixels.

The two frames are averaged, which gives a double exposure, and the model then repaints that
average at partial strength, as in image-to-image editing: enough noise is added to dissolve the
ghosts, and denoising brings back one plausible street that keeps the layout and colors of both.
This is a still-image test of whether the idea works before any video is attempted.

It reuses the inpainting model already downloaded for generate_band.py, with the whole frame
masked, so nothing new is downloaded.

Usage: python -I src/generative_blend.py outputs/pairs/pairs.json data/raw outputs/generated --count 3

The first argument is either the pairs found by find_pairs.py or a plan from conduct.py, in which
case --blends picks which of its blends to try.
"""
import argparse
import json
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import StableDiffusionXLInpaintPipeline
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from generate_band import MODEL
from render import OUT_H, OUT_W, crop, lab_stats, source_frames

GEN_W, GEN_H = 896, 512
PROMPT = "a photograph of a city street, natural light, sharp focus, realistic"
NEGATIVE = "double exposure, ghost, transparent, overlay, blurry, text, watermark, distorted"


def matched(frame, stats, other):
    """Move a frame's colors halfway to the other's, so the average is not two tints fighting."""
    mean, std = stats
    gain = np.clip((std + other[1]) / 2 / np.maximum(std, 1e-3), 0.7, 1.4)
    lab = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2Lab) * gain + ((mean + other[0]) / 2 - mean * gain)
    return (np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR), 0, 1) * 255).astype(np.uint8)


def frame_pairs(args):
    """Yield (name, first frame, second frame) for each pair of moments to blend."""
    source = json.loads(args.plan.read_text())
    if isinstance(source, list):  # pairs from find_pairs.py
        for number, pair in enumerate(source[:args.count]):
            views = []
            for side in (pair["a"], pair["b"]):
                frames = source_frames(args.raw / side["city"] / "clip.mp4", side["seconds"], 0.05)
                views.append(crop(next(frames), *side["heading"]).copy())
                frames.close()
            yield f"pair{number}_{pair['a']['city']}_{pair['b']['city']}", views[0], views[1]
    else:
        from render_conduct import end_views  # imported late, since it loads the depth model's library
        for i in args.blends:
            entry, exit_ = end_views(args.raw, source["shots"][i:i + 2], source["speed"])
            yield f"blend{i}", exit_[0], entry[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--blends", type=int, nargs="+", default=[3], help="which blends in the plan to try, by shot number")
    ap.add_argument("--count", type=int, default=3, help="how many of the found pairs to try")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.6])
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--minutes", type=float, default=20, help="give up after this long")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGALRM, lambda *_: sys.exit("stopped: out of time"))
    signal.alarm(int(args.minutes * 60))

    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16")
    pipe.vae.config.force_upcast = True  # the SDXL VAE produces NaNs in float16
    pipe = pipe.to("mps")
    pipe.enable_attention_slicing()
    everything = Image.fromarray(np.full((GEN_H, GEN_W), 255, np.uint8))

    for name, a, b in frame_pairs(args):
        stats_a, stats_b = lab_stats(a), lab_stats(b)
        a, b = matched(a, stats_a, stats_b), matched(b, stats_b, stats_a)
        average = ((a.astype(np.float32) + b.astype(np.float32)) / 2).astype(np.uint8)
        start = Image.fromarray(cv2.cvtColor(cv2.resize(average, (GEN_W, GEN_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        tiles = [a, average]
        for strength in args.strengths:
            began = time.time()
            result = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=start, mask_image=everything, height=GEN_H,
                          width=GEN_W, num_inference_steps=args.steps, guidance_scale=5.0, strength=strength,
                          generator=torch.Generator("cpu").manual_seed(1)).images[0]
            generated = cv2.resize(cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(args.out / f"{name}_strength{int(strength * 100)}.jpg"), generated, [cv2.IMWRITE_JPEG_QUALITY, 93])
            tiles.append(generated)
            print(f"{name}, strength {strength}: {time.time() - began:.0f}s", flush=True)
        tiles.append(b)
        small = [cv2.resize(t, (640, 360), interpolation=cv2.INTER_AREA) for t in tiles]
        for tile, label in zip(small, ["first city", "pixel average"] + [f"generated, strength {s}" for s in args.strengths] + ["second city"]):
            cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(args.out / f"{name}_sheet.jpg"), np.hstack(small), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
