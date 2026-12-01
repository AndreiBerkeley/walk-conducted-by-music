"""Draw the two proposal figures that are not frames from the film: the music with its changes, and the pipeline.

Usage: python -I src/proposal_figures.py outputs/music.json outputs/conduct/plan.json outputs/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SURFACE, INK, SECONDARY, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLEND, ZOOM = "#2a78d6", "#eb6834"  # checked together with the dataviz palette validator
OUT_FPS = 30

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": SECONDARY, "ytick.labelcolor": SECONDARY,
                     "axes.linewidth": 0.6, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=8, color=INK, pad=4)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def music_figure(music, plan, path):
    times = np.array(music["times"])
    changes = plan["transitions"]
    blends = [m["frame"] / OUT_FPS for m in changes if m["kind"] == "blend"]
    zooms = [m["frame"] / OUT_FPS for m in changes if m["kind"] == "zoom"]
    bars = np.array(music["bars"])

    fig, axes = plt.subplots(4, 1, figsize=(7.5, 4.9), sharex=True, gridspec_kw={"height_ratios": [0.7, 1, 1, 1], "hspace": 0.55})
    fig.suptitle("What the system hears in the music, and where it changes city", x=0.2, ha="left", fontsize=10, color=INK, y=0.985)

    ax = axes[0]
    panel(ax, "Changes of city")
    ax.grid(False)
    ax.scatter(blends, np.full(len(blends), 1), s=16, color=BLEND, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    ax.scatter(zooms, np.full(len(zooms), 0), s=16, color=ZOOM, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0], [f"Generated blend ({len(blends)})", f"Zoom ({len(zooms)})"])

    ax = axes[1]
    panel(ax, "Energy, from loudness and notes per second")
    ax.plot(times, music["arousal"], color=SECONDARY, linewidth=1.4, solid_capstyle="round")
    ax.fill_between(times, music["arousal"], color=SECONDARY, alpha=0.1, linewidth=0)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1], ["quiet", "", "loud"])

    ax = axes[2]
    panel(ax, "Mood, from whether the harmony fits a major or a minor key")
    ax.plot(times, music["valence"], color=SECONDARY, linewidth=1.4, solid_capstyle="round")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1], ["minor", "", "major"])

    ax = axes[3]
    panel(ax, "Length of each bar the system found, in seconds")
    lengths = np.diff(bars)
    ax.plot(bars[:-1], lengths, color=SECONDARY, linewidth=1.4, solid_capstyle="round")
    ax.set_ylim(0, 3.2)
    ax.set_yticks([0, 1, 2, 3])
    # Label the two ends only: the piece roughly doubles in speed.
    early, late = float(np.median(lengths[:10])), float(np.median(lengths[-12:-2]))
    ax.annotate(f"{early:.1f} s", (bars[4], early), xytext=(0, 7), textcoords="offset points", ha="center", color=INK, fontsize=8)
    ax.annotate(f"{late:.1f} s", (bars[-8], late), xytext=(0, 7), textcoords="offset points", ha="center", color=INK, fontsize=8)
    ax.set_xlabel("Seconds into the piece")
    ax.set_xlim(0, music["duration"])
    ax.set_xticks(np.arange(0, music["duration"], 30))
    fig.subplots_adjust(left=0.2, right=0.985, top=0.9, bottom=0.09)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def pipeline_figure(path):
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, title, lines):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", facecolor="#ffffff", edgecolor=AXIS, linewidth=0.8))
        ax.text(x + 1.6, y + h - 2.6, title, fontsize=8.2, color=INK, weight="bold", va="top")
        ax.text(x + 1.6, y + h - 6.6, "\n".join(lines), fontsize=7, color=SECONDARY, va="top", linespacing=1.45)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, color=MUTED, linewidth=0.9, shrinkA=0, shrinkB=0))

    box(1, 23, 14, 14, "A song", ["any recording"])
    box(1, 3, 14, 14, "Footage", ["two hours of", "city walks"])
    box(20, 23, 22, 14, "Listen", ["energy and mood", "where each bar starts", "sudden shifts"])
    box(20, 3, 22, 14, "Look", ["heading and speed (flow)", "depth, DINOv2 features", "color, people in view"])
    box(47, 11, 22, 18, "Search", ["footage whose look", "fits each stretch", "of music, and whose", "streets line up"])
    box(74, 6, 25, 28, "Render", ["speed and color", "follow the music", "", "zoom at sudden shifts", "", "generated blend elsewhere:", "crossfade two walks,", "repaint one frame in six", "with a diffusion model,", "carry it along the flow"])
    arrow((15, 30), (20, 30))
    arrow((15, 10), (20, 10))
    arrow((42, 30), (47, 23))
    arrow((42, 10), (47, 17))
    arrow((69, 20), (74, 20))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("music", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    music_figure(json.loads(args.music.read_text()), json.loads(args.plan.read_text()), args.out / "music_and_changes.png")
    pipeline_figure(args.out / "pipeline.png")
    print("wrote", args.out / "music_and_changes.png", "and", args.out / "pipeline.png")


if __name__ == "__main__":
    main()
