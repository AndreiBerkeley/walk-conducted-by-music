"""Describe walking moments by content: DINOv2 tokens for what is where, plus the closest person.

Usage: python -I src/walk_tokens.py outputs/features data/raw outputs/walk_tokens
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).parent))
from match import CROP, load_city

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
READ_W, READ_H = 960, 540
GRID = 16
PERSON_LABEL = 1
PERSON_SCORE = 0.4


def frames_at_2hz(clip):
    cmd = [FFMPEG, "-v", "quiet", "-i", str(clip), "-vf", f"fps=2,scale={READ_W}:{READ_H}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = READ_W * READ_H * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(READ_H, READ_W, 3)
    proc.wait()


@torch.no_grad()
def describe(batch, dino, detector, device, mean, std):
    x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255
    small = torch.nn.functional.interpolate(x.to(device), size=(224, 224), mode="bilinear", align_corners=False)
    tokens = dino(pixel_values=(small - mean) / std).last_hidden_state[:, -GRID * GRID:].float()
    tokens = torch.nn.functional.normalize(tokens, dim=-1).cpu().numpy().astype(np.float16)
    people = np.zeros(len(batch), np.float32)
    for k, found in enumerate(detector(list(x))):
        boxes = found["boxes"][(found["labels"] == PERSON_LABEL) & (found["scores"] > PERSON_SCORE)]
        if len(boxes):
            people[k] = float((boxes[:, 3] - boxes[:, 1]).max()) / x.shape[2]
    return tokens, people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    detector = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    for path in sorted(args.features.glob("*.npz")):
        out = args.out / path.name
        if out.exists() or "grids" not in np.load(path).files or "depth" not in np.load(path).files:
            continue
        city = load_city(path)
        win_w, win_h = int(READ_W * CROP), int(READ_H * CROP)
        indices, tokens, people, batch = [], [], [], []
        for i, frame in enumerate(frames_at_2hz(args.raw / path.stem / "clip.mp4")):
            if i >= len(city["ok"]) or not city["ok"][i]:
                continue
            x0 = int(np.clip(city["hx"][i] * READ_W - win_w / 2, 0, READ_W - win_w))
            y0 = int(np.clip(city["hy"][i] * READ_H - win_h / 2, 0, READ_H - win_h))
            batch.append(frame[y0:y0 + win_h, x0:x0 + win_w].copy())
            indices.append(i)
            if len(batch) == 32:
                t, p = describe(batch, dino, detector, device, mean, std)
                tokens.append(t)
                people.append(p)
                batch = []
        if batch:
            t, p = describe(batch, dino, detector, device, mean, std)
            tokens.append(t)
            people.append(p)
        np.savez_compressed(out, indices=np.array(indices), tokens=np.concatenate(tokens), people=np.concatenate(people))
        print(path.stem, len(indices), "moments", flush=True)


if __name__ == "__main__":
    main()
