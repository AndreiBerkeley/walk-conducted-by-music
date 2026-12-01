"""Generate the space between two cities with diffusion inpainting.

The two panoramas are placed side by side with a gap between them, and SDXL inpaints the gap from
both edges. Only the gap is kept, so the real footage on either side stays untouched.

Usage: python -I src/generate_band.py outputs/turns.json outputs/strips_turn outputs/bands --join 3
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import StableDiffusionXLInpaintPipeline
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from join_panos import graded, to_bgr, to_lab, toward

MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
HEIGHT = 840
GEN_W, GEN_H = 1344, 768  # a resolution SDXL is trained for, close to the window's shape
WINDOW = int(HEIGHT * GEN_W / GEN_H)
NEGATIVE = "people, text, watermark, blurry, distorted, seam, split image, collage, border, vertical line"


def load_pipeline():
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16")
    pipe.vae.config.force_upcast = True  # the SDXL VAE produces NaNs in float16
    pipe = pipe.to("mps")
    pipe.enable_attention_slicing()
    return pipe


def color_matched(left, right):
    """Pull both sides toward each other, so the model is not asked to bridge a lighting jump alone."""
    lab_left, lab_right = to_lab(left), to_lab(right)
    stats_left = (lab_left.reshape(-1, 3).mean(0), lab_left.reshape(-1, 3).std(0))
    stats_right = (lab_right.reshape(-1, 3).mean(0), lab_right.reshape(-1, 3).std(0))
    identity = (np.ones((1, 1, 3), np.float32), np.zeros((1, 1, 3), np.float32))
    return (to_bgr(graded(lab_left, identity, toward(stats_left, stats_right))),
            to_bgr(graded(lab_right, toward(stats_right, stats_left), identity)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("joins", type=Path)
    ap.add_argument("strips", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--join", type=int, default=3)
    ap.add_argument("--gap", type=int, default=560)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--prompt", default="a wide photograph of a European city waterfront, historic buildings along "
                                        "the water, overcast natural light, sharp, realistic, one continuous place")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    join = json.loads(args.joins.read_text())[args.join]
    pano_a = cv2.imread(str(args.strips / f"{join['a']}.jpg"))
    pano_b = cv2.imread(str(args.strips / f"{join['b']}.jpg"))
    band_a = pano_a[join["top_a"]:join["top_a"] + HEIGHT]
    band_b = pano_b[join["top_b"]:join["top_b"] + HEIGHT]
    left, right = (band_a, band_b) if join["direction"] == "right" else (band_b, band_a)
    column_left = join["column_a"] if join["direction"] == "right" else join["column_b"]
    column_right = join["column_b"] if join["direction"] == "right" else join["column_a"]

    side = (WINDOW - args.gap) // 2
    keep_left = left[:, column_left - side:column_left]
    keep_right = right[:, column_right:column_right + side]
    keep_left, keep_right = color_matched(keep_left, keep_right)
    canvas = np.zeros((HEIGHT, side * 2 + args.gap, 3), np.uint8)
    canvas[:, :side] = keep_left
    canvas[:, side + args.gap:] = keep_right
    # Seed the gap with a blend of the two edges, which gives the model the right colors to start from.
    ramp = np.linspace(0, 1, args.gap, dtype=np.float32)[None, :, None]
    canvas[:, side:side + args.gap] = (keep_left[:, -1:] * (1 - ramp) + keep_right[:, :1] * ramp).astype(np.uint8)

    mask = np.zeros((HEIGHT, canvas.shape[1]), np.uint8)
    mask[:, side:side + args.gap] = 255
    image = Image.fromarray(cv2.cvtColor(cv2.resize(canvas, (GEN_W, GEN_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    mask_image = Image.fromarray(cv2.resize(mask, (GEN_W, GEN_H), interpolation=cv2.INTER_NEAREST))

    pipe = load_pipeline()
    sheet = [canvas]
    for seed in args.seeds:
        result = pipe(prompt=args.prompt, negative_prompt=NEGATIVE, image=image, mask_image=mask_image, height=GEN_H,
                      width=GEN_W, num_inference_steps=args.steps, guidance_scale=7.0, strength=0.99,
                      generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        generated = cv2.resize(cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR), (canvas.shape[1], HEIGHT),
                               interpolation=cv2.INTER_CUBIC)
        # Keep the real pixels and take only the gap from the model, with a soft edge.
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 20)[..., None]
        merged = (canvas * (1 - soft) + generated * soft).astype(np.uint8)
        cv2.imwrite(str(args.out / f"join{args.join}_seed{seed}.jpg"), merged, [cv2.IMWRITE_JPEG_QUALITY, 93])
        np.savez_compressed(args.out / f"join{args.join}_seed{seed}.npz", band=generated[:, side:side + args.gap])
        sheet.append(merged)
        print("generated seed", seed, flush=True)
    width = 1500
    rows = [cv2.resize(s, (width, int(s.shape[0] * width / s.shape[1])), interpolation=cv2.INTER_AREA) for s in sheet]
    cv2.imwrite(str(args.out / f"join{args.join}_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
