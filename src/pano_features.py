"""Describe every panorama tile by what is in it, so joins can be chosen by content.

Each tile is a square of the panorama's height band. It gets DINOv2 patch tokens for what kind of
thing is where, a depth grid for scene layout, a brightness grid, and the size of the largest
person in it, because a seam through someone close to the camera is always visible.

Usage: python -I src/pano_features.py outputs/strips_all outputs/pano_features.npz
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from transformers import AutoModel, AutoModelForDepthEstimation

HEIGHT = 840
STRIDE = 420
GRID = 16
PERSON_LABEL = 1
PERSON_SCORE = 0.4
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
DINO_MODEL = "facebook/dinov2-small"


class Describer:
    def __init__(self):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(self.device).eval()
        self.dino = AutoModel.from_pretrained(DINO_MODEL).to(self.device).eval()
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.detector = ssdlite320_mobilenet_v3_large(weights=weights).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, tiles):
        batch = np.stack([cv2.resize(t, (518, 518), interpolation=cv2.INTER_AREA)[..., ::-1] for t in tiles])
        x = (torch.from_numpy(batch.copy()).to(self.device).permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        depth = self.depth(pixel_values=x).predicted_depth.float().cpu().numpy()
        small = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        tokens = self.dino(pixel_values=small).last_hidden_state[:, -GRID * GRID:].float()
        tokens = torch.nn.functional.normalize(tokens, dim=-1).cpu().numpy()

        cpu = torch.from_numpy(batch.copy()).permute(0, 3, 1, 2).float() / 255
        people = np.zeros(len(tiles), np.float32)
        for k, found in enumerate(self.detector(list(cpu))):
            boxes = found["boxes"][(found["labels"] == PERSON_LABEL) & (found["scores"] > PERSON_SCORE)]
            if len(boxes):
                people[k] = float((boxes[:, 3] - boxes[:, 1]).max()) / 518

        depth_grids, luma_grids = [], []
        for item, tile in zip(depth, tiles):
            grid = cv2.resize(item, (GRID, GRID), interpolation=cv2.INTER_AREA)
            lo, hi = np.percentile(grid, [5, 95])
            depth_grids.append((grid - lo) / max(hi - lo, 1e-6))
            gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            luma_grids.append(cv2.resize(gray, (GRID, GRID), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)
        return tokens, np.stack(depth_grids), np.stack(luma_grids), people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("strips", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    describer = Describer()

    panos = json.loads((args.strips / "panos.json").read_text())
    names, cols, tokens, depths, lumas, people = [], [], [], [], [], []
    for pano in panos:
        if pano["height"] < HEIGHT:
            continue
        image = cv2.imread(str(args.strips / f"{pano['name']}.jpg"))
        top = (image.shape[0] - HEIGHT) // 2
        band = image[top:top + HEIGHT]
        starts = list(range(0, band.shape[1] - HEIGHT, STRIDE))
        for i in range(0, len(starts), 16):
            chunk = starts[i:i + 16]
            t, d, l, p = describer([band[:, c:c + HEIGHT] for c in chunk])
            names.extend([pano["name"]] * len(chunk))
            cols.extend(chunk)
            tokens.append(t)
            depths.append(d)
            lumas.append(l)
            people.append(p)
        print(pano["name"], len(starts), "tiles", flush=True)
    np.savez_compressed(args.out, names=np.array(names), cols=np.array(cols), tokens=np.concatenate(tokens).astype(np.float16),
                        depth=np.concatenate(depths), luma=np.concatenate(lumas), people=np.concatenate(people))
    print("wrote", args.out, len(names), "tiles")


if __name__ == "__main__":
    main()
