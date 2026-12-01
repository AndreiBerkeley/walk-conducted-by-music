"""Render the music-driven edit: speed and color follow the song, zooms and blends join the cities.

A zoom flies into the point the camera is walking toward, cuts inside the motion blur, and lands
in the next city still moving forward. A blend changes the whole picture together, so no part
of the new city is uncovered before the rest. With --align, each street is first warped so its
shape lies on the other's, as images are registered before a mosaic is blended: the warp is a
homography found by lining up the two depth maps. In tests this did not help. The warp hit its
limit on nearly every blend, and the middle of a blend still showed two streets at once. By default it works in three bands, like a hybrid
image: overall light and color drift across the whole blend, shapes change in its middle, and
fine detail swaps quickest, which keeps two sets of edges from showing at once for long.

  generated  a generative model repaints the crossfade into one street (see generative_walk.py)
  banded  described above
  plain   an ordinary crossfade
  depth   far parts of the scene change first and near parts last (reads as a reveal)

Usage: python -I src/render_conduct.py outputs/conduct/plan.json data/raw outputs/features outputs/conduct
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from blend import Farness as DepthModel
from conduct import GHOST, ZOOM_FRAMES, zoom_log
from match import CROP, STEP
from render import FFMPEG, OUT_FPS, OUT_H, OUT_W, SRC_FPS, SRC_H, SRC_W, lab_stats, smoothstep, source_frames
from turn_join import Reader

BLUR_STEP = 6  # most pixels the frame's edge may move between two samples of the motion blur
SOFTNESS = 0.5  # in a depth blend, how much of it one pixel takes to change, relative to the sweep from far to near
BAND_SIGMAS = (4, 16)  # pixels of blur that split a frame into fine detail, shapes and overall light
BAND_SPANS = (0.5, 0.75, 1.0)  # share of a blend each of those takes to change, centered on its middle
LIGHT, COLOR, WARM = 0.10, 0.30, 3.0  # how far the music pushes lightness, colorfulness and warmth
SHEET_W, SHEET_H = 320, 180
ALIGN_LIMIT = 0.15  # most a corner may move, as a share of the frame's width, when one street is laid over another
CORNERS = np.float32([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]])


def crop_center(cx, cy):
    """Where the crop window's center lands in the source frame, kept inside the frame."""
    return (float(np.clip(cx * SRC_W, OUT_W / 2, SRC_W - OUT_W / 2)),
            float(np.clip(cy * SRC_H, OUT_H / 2, SRC_H - OUT_H / 2)))


def zoomed(frame, center, log_from, log_to):
    """The crop around `center`, zoomed and smeared over the zoom it covers during one frame."""
    if abs(log_to - log_from) < 1e-3 and abs(log_from) < 1e-3:
        x0, y0 = int(round(center[0] - OUT_W / 2)), int(round(center[1] - OUT_H / 2))
        return frame[y0:y0 + OUT_H, x0:x0 + OUT_W]
    total = np.zeros((OUT_H, OUT_W, 3), np.float32)
    samples = int(np.clip(np.ceil(OUT_W / 2 * (np.exp(abs(log_to - log_from)) - 1) / BLUR_STEP), 4, 40))
    for z in np.exp(np.linspace(log_from, log_to, samples)):
        matrix = np.float32([[z, 0, OUT_W / 2 - z * center[0]], [0, z, OUT_H / 2 - z * center[1]]])
        # Zoomed out, the frame is too small for the window, so its edges are mirrored under the blur.
        total += cv2.warpAffine(frame, matrix, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return (total / samples).astype(np.uint8)


def shaped(frame, center, shape):
    """The crop around `center` with a homography applied, drawing on the frame beyond the crop where the warp needs it."""
    shift = np.float64([[1, 0, -round(center[0] - OUT_W / 2)], [0, 1, -round(center[1] - OUT_H / 2)], [0, 0, 1]])
    return cv2.warpPerspective(frame, shape @ shift, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def street_alignment(far_a, far_b):
    """Where the next shot's corners land once its street is laid over this shot's, from lining up their depth maps.

    Depth maps are used because two cities share street shape, not texture. An affine fit comes
    first and a homography refines it; if either fails, the last good one is kept.
    """
    warp = np.eye(3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    try:
        _, affine = cv2.findTransformECC(far_a, far_b, warp[:2].copy(), cv2.MOTION_AFFINE, criteria, None, 5)
        warp[:2] = affine
        _, warp = cv2.findTransformECC(far_a, far_b, warp, cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
    except cv2.error:
        pass
    scale = np.diag([OUT_W / far_a.shape[1], OUT_H / far_a.shape[0], 1.0])
    to_next = scale @ warp.astype(np.float64) @ np.linalg.inv(scale)  # this shot's pixels to the next shot's
    landed = cv2.perspectiveTransform(CORNERS[None], np.linalg.inv(to_next))[0]
    if not np.isfinite(landed).all():
        return CORNERS.copy()
    move = landed - CORNERS
    worst = np.abs(move).max()
    return CORNERS + move * min(1.0, ALIGN_LIMIT * OUT_W / max(worst, 1e-6))


def meet(stats, other):
    """Gain and offset that move one shot's colors halfway to its neighbor's."""
    mean, std = stats
    gain = np.clip((std + other[1]) / 2 / np.maximum(std, 1e-3), 0.7, 1.4)
    return gain, (mean + other[0]) / 2 - mean * gain


def end_views(raw, shots, speed):
    """What each shot shows at the moment it meets the shot before and the shot after."""
    entry, exit_ = [], []
    for shot in shots:
        clip = raw / shot["city"] / "clip.mp4"
        to_exit = shot["factor"] * sum(speed[shot["first"]:shot["exit"]]) / OUT_FPS
        for seconds, heading, views in ((shot["entry_time"], shot["entry_heading"], entry),
                                        (shot["start"] + to_exit, shot["exit_heading"], exit_)):
            frames = source_frames(clip, seconds, 0.05)
            views.append(zoomed(next(frames), crop_center(*heading), 0, 0).copy())
            frames.close()
    return entry, exit_


def color_ramps(entry, exit_):
    """Each shot's color correction at its two ends, so neighbors agree where they meet."""
    entry, exit_ = [lab_stats(v) for v in entry], [lab_stats(v) for v in exit_]
    identity = (np.ones(3), np.zeros(3))
    return [(meet(entry[i], exit_[i - 1]) if i > 0 else identity,
             meet(exit_[i], entry[i + 1]) if i + 1 < len(entry) else identity) for i in range(len(entry))]


def alignments(shots, entry, exit_):
    """For each blend, keyed by the earlier shot's number, where the later shot's corners land on the earlier one."""
    depth = DepthModel()
    found, before, after = {}, [], []
    for i in range(len(shots) - 1):
        if shots[i + 1]["into"] != "blend":
            continue
        far_a, far_b = depth([exit_[i], entry[i + 1]])
        found[i] = street_alignment(far_a, far_b)
        small = np.float32(found[i]) * (far_a.shape[1] / OUT_W)
        laid = cv2.warpPerspective(far_b, cv2.getPerspectiveTransform(np.float32(CORNERS) * (far_a.shape[1] / OUT_W), small),
                                   (far_a.shape[1], far_a.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
        before.append(float(np.abs(far_a - far_b).mean()))
        after.append(float(np.abs(far_a - laid).mean()))
    moved = [float(np.abs(c - CORNERS).max()) for c in found.values()]
    print(f"lined up {len(found)} blends: depth layouts differ by {np.median(before):.3f} before and {np.median(after):.3f} after (median), "
          f"better in {np.mean(np.array(after) < np.array(before)):.0%}; corners move {np.median(moved):.0f} px (median), {max(moved):.0f} px at most", flush=True)
    return found


def graded(frame, ramp, x, arousal, valence):
    """Match the neighbor's colors, then push the look toward the music's mood."""
    (gain_a, offset_a), (gain_b, offset_b) = ramp
    lab = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    lab = lab * (gain_a + (gain_b - gain_a) * x) + (offset_a + (offset_b - offset_a) * x)
    lab[..., 0] *= 1 + LIGHT * (2 * (0.6 * valence + 0.4 * arousal) - 1)
    lab[..., 1:] *= 1 + COLOR * (2 * arousal - 1)
    lab[..., 2] += WARM * (2 * valence - 1)
    out = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def bands(frame):
    """A frame as fine detail, shapes and overall light, which add back up to the frame."""
    image = frame.astype(np.float32)
    medium = cv2.GaussianBlur(image, (0, 0), BAND_SIGMAS[0])
    small = cv2.resize(medium, (OUT_W // 4, OUT_H // 4), interpolation=cv2.INTER_AREA)  # the wide blur is cheap at low resolution
    wide = np.sqrt(BAND_SIGMAS[1] ** 2 - BAND_SIGMAS[0] ** 2) / 4
    coarse = cv2.resize(cv2.GaussianBlur(small, (0, 0), wide), (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    return image - medium, medium - coarse, coarse


def banded_mix(a, b, p):
    """Blend two frames at progress p, with finer bands changing over a shorter stretch around the middle."""
    total = np.zeros(a.shape, np.float32)
    for band_a, band_b, span in zip(bands(a), bands(b), BAND_SPANS):
        alpha = smoothstep(float(np.clip((p - 0.5) / span + 0.5, 0, 1)))
        total += band_a * (1 - alpha) + band_b * alpha
    return np.clip(total, 0, 255).astype(np.uint8)


def mix(a, b, alpha):
    return (a.astype(np.float32) * (1 - alpha) + b.astype(np.float32) * alpha).astype(np.uint8)


class Farness:
    """How far away each part of the cropped view is, from 0 (near) to 1 (far), read from stored depth maps."""

    def __init__(self, features):
        self.features, self.depth = features, {}

    def __call__(self, city, seconds, center):
        if city not in self.depth:
            self.depth[city] = np.load(self.features / f"{city}.npz")["depth"]
        maps = self.depth[city]
        position = float(np.clip(seconds / STEP - 0.5, 0, len(maps) - 1))
        low = int(position)
        high = min(low + 1, len(maps) - 1)
        depth = maps[low] * (1 - (position - low)) + maps[high] * (position - low)
        h, w = depth.shape
        win_w, win_h = int(round(w * CROP)), int(round(h * CROP))
        x0 = int(round(center[0] / SRC_W * w - win_w / 2))
        y0 = int(round(center[1] / SRC_H * h - win_h / 2))
        view = depth[y0:y0 + win_h, x0:x0 + win_w]
        ranks = view.ravel().argsort().argsort().reshape(view.shape) / (view.size - 1)
        return cv2.GaussianBlur((1 - ranks).astype(np.float32), (0, 0), 1.2)  # the model gives larger values to nearer things


def shot_frames(raw, shots, index, plan, ramp, aligned):
    """Yield (frame, source seconds, crop center) for each output frame the shot covers."""
    shot = shots[index]
    # Through a blend both shots are warped to a shared shape that slides from the earlier shot's layout to the later one's.
    arriving, leaving = aligned.get(index - 1), aligned.get(index)
    speed = np.array(plan["speed"][shot["first"]:shot["last"]]) * shot["factor"]
    elapsed = np.concatenate([[0], np.cumsum(speed)]) / OUT_FPS  # source seconds since the shot's first frame
    reader = Reader(raw / shot["city"] / "clip.mp4", shot["start"], elapsed[-1] + 0.3)
    entry, exit_ = np.array(shot["entry_heading"]), np.array(shot["exit_heading"])
    leaves_by_zoom = shot["out"] == "zoom"
    for n, j in enumerate(range(shot["first"], shot["last"])):
        frame = reader.at(int(round(elapsed[n] * SRC_FPS)))
        x = smoothstep(float(np.clip((j - shot["enter"]) / (shot["exit"] - shot["enter"]), 0, 1)))
        center = crop_center(*(entry + (exit_ - entry) * x))
        logs = (0.0, 0.0)
        if leaves_by_zoom and j >= shot["exit"] - ZOOM_FRAMES:
            logs = (zoom_log(j, shot["exit"], "leave"), zoom_log(j + 1, shot["exit"], "leave"))
        elif shot["into"] == "zoom" and zoom_log(j, shot["enter"], "arrive") < 0:
            logs = (zoom_log(j, shot["enter"], "arrive"), zoom_log(j + 1, shot["enter"], "arrive"))
        if arriving is not None and j < shots[index - 1]["last"]:
            p = smoothstep((j - shot["first"] + 0.5) / (shots[index - 1]["last"] - shot["first"]))
            view = shaped(frame, center, cv2.getPerspectiveTransform(CORNERS, arriving + p * (CORNERS - arriving)))
        elif leaving is not None and j >= shots[index + 1]["first"]:
            p = smoothstep((j - shots[index + 1]["first"] + 0.5) / (shot["last"] - shots[index + 1]["first"]))
            view = shaped(frame, center, cv2.getPerspectiveTransform(leaving, leaving + p * (CORNERS - leaving)))
        else:
            view = zoomed(frame, center, *logs)
        yield graded(view, ramp, x, plan["arousal"][j], plan["valence"][j]), shot["start"] + elapsed[n], center
    reader.frames.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("features", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="conducted")
    ap.add_argument("--blend", choices=("generated", "banded", "plain", "depth"), default="generated")
    ap.add_argument("--seconds", type=float, help="render only this much from the start, for a quick look")
    ap.add_argument("--align", action="store_true", help="warp the two streets onto each other before blending")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.seconds:
        plan["frames"] = min(plan["frames"], int(args.seconds * OUT_FPS))
        plan["transitions"] = [m for m in plan["transitions"] if m["frame"] + m["frames"] < plan["frames"]]
    shots = plan["shots"]
    for shot, following in zip(shots, shots[1:] + [{"into": None}]):
        shot["out"] = following["into"]
    entry, exit_ = end_views(args.raw, shots, plan["speed"])
    ramps = color_ramps(entry, exit_)
    aligned = alignments(shots, entry, exit_) if args.align and args.blend != "depth" else {}
    farness = Farness(args.features)

    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}",
           "-r", str(OUT_FPS), "-i", "-", "-ss", str(plan["offset"]), "-i", plan["track"], "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", str(args.out / f"{args.name}.mp4")]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Frames to keep for the contact sheet: six across each change, for about a dozen changes spread over the song.
    wanted = {}
    shown = plan["transitions"][::max(len(plan["transitions"]) // 12, 1)]
    for row, mark in enumerate(shown):
        half = mark["frames"] // 2
        picks = (-9, -5, -2, 0, 2, 6) if mark["kind"] == "zoom" else np.linspace(-half * 0.8, half * 0.8, 6).astype(int)
        for column, offset in enumerate(picks):
            wanted[mark["frame"] + int(offset)] = (row, column)
    sheet = np.zeros((len(shown) * SHEET_H, 6 * SHEET_W, 3), np.uint8)

    if args.blend == "generated":
        from generative_walk import crossfade, load_painter, painted_blend  # imported late, since it loads the model's library
        painter = load_painter()

    def emit(frame, j):
        nonlocal previous
        encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
        small = cv2.resize(frame, (SHEET_W, SHEET_H), interpolation=cv2.INTER_AREA)
        if previous is not None:
            changes.append(float(np.abs(small.astype(np.int16) - previous).mean()))
        previous = small.astype(np.int16)
        if j in wanted:
            row, column = wanted[j]
            sheet[row * SHEET_H:(row + 1) * SHEET_H, column * SHEET_W:(column + 1) * SHEET_W] = small

    live, changes, previous, smooth_far, waiting = {}, [], None, None, []
    for j in range(plan["frames"]):
        for i, shot in enumerate(shots):
            if shot["first"] == j:
                live[i] = shot_frames(args.raw, shots, i, plan, ramps[i], aligned)
                if i % 10 == 0:
                    print(f"shot {i + 1}/{len(shots)} {shot['city']} at {j / OUT_FPS:.1f}s", flush=True)
        produced = {i: next(frames) for i, frames in live.items()}
        if len(produced) == 1:
            frame = next(iter(produced.values()))[0]
            smooth_far = None
        else:
            (a, (frame_a, seconds_a, center_a)), (b, (frame_b, seconds_b, center_b)) = sorted(produced.items())
            p = (j - shots[b]["first"] + 0.5) / (shots[a]["last"] - shots[b]["first"])
            if shots[b]["into"] == "zoom":
                frame = mix(frame_a, frame_b, np.float32((j - shots[b]["enter"] + 1) / (GHOST + 1)))
            elif args.blend == "generated":
                # A painted blend is made from the whole crossfade at once, so its frames wait until the blend ends.
                waiting.append((frame_a, frame_b))
                frame = None
            elif args.blend == "banded":
                frame = banded_mix(frame_a, frame_b, p)
            elif args.blend == "plain":
                frame = mix(frame_a, frame_b, np.float32(smoothstep(p)))
            else:
                far = (farness(shots[a]["city"], seconds_a, center_a) + farness(shots[b]["city"], seconds_b, center_b)) / 2
                # The stored maps change twice a second, so ease between them to avoid shimmer in the mask.
                smooth_far = far if smooth_far is None else 0.9 * smooth_far + 0.1 * far
                ramp = np.clip((p * (1 + SOFTNESS) - (1 - smooth_far)) / SOFTNESS, 0, 1)
                alpha = cv2.resize(smoothstep(ramp), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
                frame = mix(frame_a, frame_b, np.clip(alpha, 0, 1)[..., None])
        for i in [i for i in live if shots[i]["last"] == j + 1]:
            live.pop(i).close()

        if frame is not None:
            emit(frame, j)
        elif len(produced) == 2 and (len(live) < 2 or j + 1 == plan["frames"]):  # the blend's last frame has been collected
            first, second = [pair[0] for pair in waiting], [pair[1] for pair in waiting]
            painted = painted_blend(painter, first, second) if len(waiting) > 2 else crossfade(first, second)
            for offset, done in enumerate(painted):
                emit(done, j - len(waiting) + 1 + offset)
            waiting = []
    for frames in live.values():
        frames.close()
    encoder.stdin.close()
    encoder.wait()

    for row, mark in enumerate(shown):
        cv2.putText(sheet, f"{mark['kind']} at {mark['frame'] / OUT_FPS:.1f}s", (6, row * SHEET_H + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(str(args.out / f"{args.name}_changes.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    np.save(args.out / f"{args.name}_frame_change.npy", np.array(changes))
    print("wrote", args.out / f"{args.name}.mp4")


if __name__ == "__main__":
    main()
