# A Walk Conducted by Music

CS180 final project, Fall 2026. One continuous walk through European cities in which the music decides which street we are on, how fast we walk, and when one city turns into the next. `PROPOSAL.md` describes the idea and the results so far.

## What is in this repository

- `src/`: all the code. The current pipeline is `music.py`, `footage_look.py`, `conduct.py`, `render_conduct.py`, `generative_walk.py` and `find_pairs.py`. The other scripts belong to earlier attempts and are kept for reference.
- `data/music/mountain-king/`: the public-domain recording the film is set to, with its source.
- `outputs/figures/`: the pipeline diagram and the plot of the music.
- `PROPOSAL.md`: the course proposal.

Not included: the walking footage (several GB, downloaded by `src/download_clips.sh` and `src/download_more.sh`), the rendered films, and any frames from the footage, because the faces in them are not blurred. The models (SD-Turbo, Depth Anything V2, DINOv2) download on first use.

## History

The project began as a test of one idea: find moments of walking footage from different cities that line up, then shift, retime and color match them so the cut lands on a beat and the walk seems to continue. That first test used 40 minutes of footage and a synthesized placeholder track.

Hard cuts, timed blends, a seam growing from the center and a seam crossing the frame during a camera turn (`src/turn_join.py`) all left a visible transition when the team watched them. `src/generate_band.py` then generated the space between two cities with diffusion inpainting, which worked as one still image but took an hour and was never tested in motion.

On 2026-11-10 the team changed the goal: the music drives the video. `music.py` reads the song's energy, mood and bars, and changes place every one to four seconds, faster as the music gets more energetic. Changes land where a phrase or a bar starts, found without assuming a steady tempo. `footage_look.py` measures each clip's color (lightness, colorfulness, warmth) and content (people in view, fine detail, how open the view is). `conduct.py` picks footage whose look fits each stretch of music, following studies of how people pair sound with sight, sets the walking speed from the energy, and chooses neighboring shots whose streets have the same layout, compared patch by patch on DINOv2 tokens. `render_conduct.py` joins cities with a zoom at sudden shifts and at every other bar start in loud passages, and everywhere else with a generated blend: the two walks are crossfaded and a diffusion model (SD-Turbo) repaints the crossfade into one street, as described under `generative_walk.py` below. The team rejected the earlier blends (far-to-near, plain and banded crossfades, still available through `--blend`) because they showed two streets at once or uncovered the new one from the middle. The current result is `outputs/conduct/mountain_king.mp4`, set to a public-domain recording of Grieg's "In the Hall of the Mountain King" (source and license in `data/music/mountain-king/source.txt`). Its 152 seconds, with 60 generated blends and 21 zooms, took 50 minutes to render on a 16 GB M5 laptop. `mountain_king_1.mp4` (2026-11-12) and `mountain_king_2.mp4` (first render of 2026-11-17) are earlier versions, kept for comparison. Nobody has watched it with viewers yet. `PROPOSAL.md` is a draft of the course proposal, `src/proposal_figures.py` draws its pipeline diagram and its plot of the music into `outputs/figures/`, and `src/proposal_pdf.py` lays the draft out as the three-page `proposal.pdf` (it needs `reportlab`).

## Run it

Requires a `.venv` with the packages in `requirements.txt` (Python 3.12).

```bash
zsh src/download_clips.sh
```

```bash
for c in venice bangkok istanbul stockholm; do .venv/bin/python -I src/features.py data/raw/$c/clip.mp4 outputs/features/$c.npz; done
```

```bash
.venv/bin/python -I src/make_track.py outputs/track.wav
```

```bash
.venv/bin/python -I src/match.py outputs/features outputs/track.wav outputs/plan.json
```

```bash
.venv/bin/python -I src/render.py outputs/plan.json data/raw outputs/track.wav outputs/render
```

```bash
.venv/bin/python -I src/check_edit.py outputs/render/ours.mp4 outputs/render/walk_random.mp4
```

```bash
.venv/bin/python -I src/figures.py outputs/plan.json data/raw outputs/render/ours.mp4 outputs/figures 1 9
```

To render the overlapping versions, with four-second shots:

```bash
.venv/bin/python -I src/match.py outputs/features outputs/track.wav outputs/plan_2bar.json --bars-per-shot 2
```

```bash
.venv/bin/python -I src/blend.py outputs/plan_2bar.json data/raw outputs/track.wav outputs/blend
```

To render the current direction, joins during camera turns:

```bash
.venv/bin/python -I src/find_pans.py outputs/features outputs/pans.json
```

```bash
.venv/bin/python -I src/strip_panos.py outputs/pans.json data/raw outputs/strips_turn --per-city 30 --min-sweep 1.2 --skip bangkok
```

```bash
.venv/bin/python -I src/pano_features.py outputs/strips_turn outputs/turn_features.npz
```

```bash
.venv/bin/python -I src/select_turns.py outputs/turn_features.npz outputs/strips_turn outputs/turns.json
```

```bash
.venv/bin/python -I src/turn_join.py outputs/turns.json outputs/strips_turn data/raw outputs/track.wav outputs/turns
```

For the music-driven edit, which needs `features.py` and `walk_tokens.py` to have run first:

```bash
.venv/bin/python -I src/footage_look.py data/raw outputs/features outputs/look
```

```bash
.venv/bin/python -I src/music.py data/music/mountain-king/track.wav outputs/music.json
```

```bash
.venv/bin/python -I src/conduct.py outputs/features outputs/walk_tokens outputs/look outputs/music.json outputs/conduct/plan.json
```

```bash
.venv/bin/python -I src/render_conduct.py outputs/conduct/plan.json data/raw outputs/features outputs/conduct --name mountain_king
```

Any WAV file works in place of the track, and `--start` and `--seconds` on `music.py` pick an excerpt. `make_mood_track.py` synthesizes a test track whose bar lines are known and saved next to it (add `--accelerate` for one that doubles in tempo); on those two tracks `music.py` places 96% and 100% of its bar starts correctly. The video is `outputs/conduct/mountain_king.mp4`, and `mountain_king_changes.jpg` shows six frames across a dozen of its changes. `matching_sheet.py` makes a sheet of the footage picked for the eight quietest and eight loudest shots, and `conduct.py --mood-weight` trades fit to the music against clean joins.

To search for pairs of moments that overlap well, and then blend the best three with the generative model (still frames only):

```bash
.venv/bin/python -I src/find_pairs.py outputs/features outputs/walk_tokens data/raw outputs/pairs
```

```bash
.venv/bin/python -I src/generative_blend.py outputs/pairs/pairs.json data/raw outputs/generated --count 3
```

To blend one found pair in motion with SD-Turbo (about 2.4 GB, downloaded on first use; non-commercial research license), next to a plain crossfade of the same walks:

```bash
.venv/bin/python -I src/generative_walk.py outputs/pairs/pairs.json outputs/features data/raw outputs/generated --pair 5
```

For the split street test, which renders `outputs/split/split_<left>_<right>.mp4`:

```bash
.venv/bin/python -I src/split_street.py outputs/features data/raw data/music/mountain-king/track.wav outputs/split
```

To generate the space between two cities, install `diffusers`, `accelerate` and `safetensors`. The model is 6.5 GB, and one image took about an hour on a laptop GPU through MPS:

```bash
.venv/bin/python -I src/generate_band.py outputs/turns.json outputs/strips_turn outputs/bands --join 3
```

To render the rejected growing seam:

```bash
.venv/bin/python -I src/walk_tokens.py outputs/features data/raw outputs/walk_tokens
```

```bash
.venv/bin/python -I src/match.py outputs/features outputs/track.wav outputs/plan_walk.json --bars-per-shot 4 --tokens outputs/walk_tokens --skip bangkok --extend
```

```bash
.venv/bin/python -I src/seam_walk.py outputs/plan_walk.json data/raw outputs/track.wav outputs/walkthrough
```

For the panorama version, run `find_pans.py`, `strip_panos.py`, `pano_features.py`, `select_chain.py` and `join_panos.py` in that order.

## How it works

1. `features.py` computes optical flow, then finds the focus of expansion: the point the flow radiates from, which is where the camera is heading. It also stores monocular depth and brightness.
2. `match.py` keeps moments of steady forward walking, compares what a crop centered on the heading would show, and uses beam search to pick one shot per bar with low-cost cuts.
3. `render.py` slides the crop so the heading stays at the center of the frame across each cut, retimes each shot to a shared walking speed, and fades in a color match at each cut.

4. `blend.py` plays both shots for about a second and finishes on the bar line. It has three modes: `dissolve` is a plain crossfade, `depth` changes far pixels first and near pixels last, and `morph` adds a warp computed from flow between the two depth maps.

## Results

Medians over 21 cuts. Lower is better. The search optimizes the first two columns directly, so these show the search working, not that viewers will prefer the result.

| Version | Depth layout gap | Brightness gap | Heading gap (frame fraction) | Speed gap (log ratio) | Pixel jump at cut |
|---|---:|---:|---:|---:|---:|
| Full system | 0.19 | 0.17* | 0 | 0.08 | 53.9 |
| No color match | 0.19 | 0.17 | 0 | 0.08 | 57.0 |
| Matched, no warp or retime | 0.27 | 0.21 | 0.12 | 0.17 | 66.3 |
| Random walking moments | 0.36 | 0.26 | 0.12 | 0.61 | 80.2 |
| Random moments | 0.39 | 0.25 | not measured | not measured | 75.5 |

*Measured before color matching. Pixel jump is measured on the final videos, and a normal frame-to-frame change inside a shot is about 6.7.

Cuts land within 16 ms of a detected beat in the final file, and within 35 ms of the track's true downbeats.

## Known problems

- Close pedestrians appear or vanish at many cuts, because the depth comparison does not treat people separately.
- Stockholm at dusk against daytime footage is still an obvious change, even after color matching.
- Only 9% to 33% of moments pass the walking filter, and Istanbul supplies 8 of the 22 shots.
- Eight of the 22 shots hit the retiming limit, and one shot slides its crop by 455 pixels, which may read as a fake camera pan.
- In the blends, people and cars can turn semi-transparent mid-transition, and `morph` visibly bends poles and roads.
- `generate_band.py` has produced one image so far. Its right edge is invisible, but its left edge still shows faintly in the water and the generated building is softer than the real footage. The band is a frozen picture, so it has not been tested beside moving water or in a live turn.
- In the music-driven edit, mood is judged from major or minor harmony alone, over eight-second windows, and energy is scaled to each song's own range, so a song that is loud throughout will still be split into "calm" and "energetic" parts.
- Footage follows the music only moderately. Over the 82 shots of the Mountain King edit, each of the six look measures correlates +0.27 to +0.53 with what the music asks for. The mismatch is 0.50 against 0.88 for random footage and 0.28 for the best picks possible if joins were ignored. These numbers show the search doing what it was told, not that viewers feel the match.
- The rules pairing music with look are set by hand from the literature, not learned, and the system still does not understand what a scene is. People are counted on one frame every five seconds, so a quiet shot can still contain a group of pedestrians.
- Busy footage is only allowed where a shot enters and leaves by zoom, because close pedestrians show through a blend. Quiet passages use blends, so they draw on the emptier footage.
- Blending two different streets over time always shows both at once around the middle of the blend, however slow it is, and warping the streets onto each other first (`render_conduct.py --align`) did not help. The team found every version of this too obvious.
- `split_street.py` is a test of the alternative: one city on each side of the frame, joined down the middle with a pyramid blend, both videos live. It has been rendered for one pair of cities for 20 seconds, with no changes of city yet. The join shows in some frames where the skies or pavements differ, and it does not filter out close pedestrians.
- `find_pairs.py` searches every pair of usable moments across cities (646,504 pairs) for frames that would overlap well, first on stored features and then on how well the edges of the best 400 agree. The six pairs it returns are the same kind of place, such as two tree-lined sidewalks, but their edges agree only somewhat better than random pairs (0.54 against 0.40), and their pixel averages are still double exposures.
- `generative_blend.py` tests blending with a generative model on still frames: it averages two matched frames and repaints the average at partial strength. With the SDXL inpainting model every result is one street with no double exposure, but it took 86 to 464 seconds per frame on the laptop and often invented a third street.
- `generative_walk.py` does the same in motion with SD-Turbo. It paints one frame in six, carries the painted frames along the walk's optical flow in between, and paints gently at the ends of the blend and most strongly in the middle. A two-second blend renders in 23 seconds. On two test pairs, flicker in the middle of the blend is 9.1 and 5.5, below a plain crossfade of the same walks (10.5 and 6.4) and near ordinary walking (7.6 and 4.8). Painting every frame separately (`--every 1`) measured 16.4, and carrying the last painted frame into the next input (`--carry`) collapsed the picture into a black-and-white pattern.
- On 2026-11-17 the blends were changed to be sharper and steadier: painted at 1152x648 instead of 1024x576, sharpened more, each painted frame started partly from the last one carried along the motion outward from the middle of the blend, blends lengthened from 70% to 90% of the shorter neighboring shot, and the fade paced more evenly. In the film, sharpness at the middle of a blend rose from 0.15 to 0.34 of the walking footage. Smoothness improved much less: on two test pairs the change not explained by the walk's own motion fell about 7% on average and 10 to 25% at its worst moment, and in the film the frame-to-frame change inside blends is nearly the same as before (median 7.3 against 7.6). Blends now cover 66% of the film. Painting at 1280x720 was sharper still but took between one and eight minutes per blend.
- A frame-by-frame trace of that render found three faults, fixed in the current film. The picture pulsed five times a second, because frames between two painted frames had half their sharpness; every frame is now sharpened to the level of its painted neighbors (0.82 of it, up from 0.49). The painted middle of a blend was a quarter less colorful than the footage around it; painted frames now take the color and contrast of the real footage (20.2 against 21.1). Carrying the whole painted picture outward left ghosts near the ends and made the street stick to the first city; now only fine detail is carried. Sharpness in the middle of a blend is now level with the real footage (1.08).
- What remains is a switch inside each blend. The model turns a mix of two streets into one street or the other, so for about the first 60% of a blend the picture stays close to the first city and then changes to the second within a few frames. Carrying and mixing settings moved the worst moment by under 20%, so this belongs to image-by-image painting and not to its settings. The frames of the current film's blends have been measured but not looked at.
- The generated blends are softer than real footage, at roughly a quarter of its edge sharpness, and the painted streets are generic: they keep the layout and colors of the two cities but little that is specific to either. In the full video, 52% of frames fall inside a generated blend, and the picture changes less from frame to frame there (median 7.6) than in plain walking (11.2), with no outlier jump in any of the 60 blends.
- On the real recording nobody has checked the detected bar starts by ear. Bar length falls smoothly from 2.2 to 0.95 seconds as the piece speeds up, which fits the music, but whether each start is truly beat one is unverified, and 7 of 93 bars differ sharply in length from their neighbor.
- Its footage choice can trade mood for a good join, and one city can supply a third of the shots. Blends also join daytime streets to dusk ones.
- Its blends still make pedestrians semi-transparent around the middle of each blend, in every mode, and at full zoom one frame shows streaks from enlarging the picture five times.
- Nobody has tested this with viewers yet.

## Before publishing anything

- The raw videos are not face-blurred. The dataset README says to run Deface on them.
- YouTube shows no Creative Commons license on the Bangkok tour, though the dataset card says CC-BY. The other nine videos do show CC-BY. Replace Bangkok or confirm its license.
- CC-BY requires crediting the creators. Nine of the ten videos come from POPtravel, and the safari video comes from Sergei negruta.
