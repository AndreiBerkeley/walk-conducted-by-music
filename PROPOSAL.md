# A Walk Conducted by Music

## The idea

Disney's Fantasia made pictures move to music. We want to do the same with real footage: one continuous walk through European cities in which the music decides which street we are on, how fast we walk, and when one city turns into the next. When the music is quiet and in a minor key, we walk slowly down a dim, empty street. As it builds, the streets get brighter and busier and the walk speeds up. The city changes on every bar, and each change should feel as if the street itself is transforming.

## What we have built so far

We have a working two-and-a-half-minute film set to a public-domain recording of Grieg's "In the Hall of the Mountain King". The footage is about two hours of 4K city walks from five cities in the Walking Tours dataset. Figure 1 shows the pipeline.

The system starts by listening. It measures the music's energy from loudness and note density, and its mood from whether the harmony fits a major or a minor key. This piece doubles in tempo, so to find where each bar starts we cannot assume a steady beat. We track the bar length as it drifts and pick the chain of accents, bass notes and chord changes that best keeps to it. On two synthesized test tracks with known bar lines, one of which also doubles in tempo, 96% and 100% of the detected bar starts are correct (Figure 2).

Next it looks at the footage. For every moment we measure color (lightness, colorfulness, warmth) and content (people in view, fine detail, how open the view is), with help from monocular depth and a person detector. A search then picks, for each stretch of music, the footage whose look fits it. The pairings follow studies of how people match sound with sight: louder with brighter and bigger, busier with busier, major with lighter and warmer (Palmer et al. 2013; Spence 2011). The chosen footage fits the music better than random footage in every one of 82 shots (Figure 3).

Changing city was the hardest part. Hard cuts, crossfades and moving seams all looked like one scene replacing another, and averaging the pixels of two streets shows both streets at once. What worked borrows from Project 3. We first search all 646,504 pairs of moments across cities for two streets with the same layout, comparing DINOv2 features patch by patch along with depth and edges (Figure 4). Through the change we crossfade the two walks and let a diffusion model (SD-Turbo) repaint the crossfade at partial strength, as in image-to-image editing, so each frame is one plausible street (Figure 5). To keep it steady we paint one frame in six and carry the painted frames along the optical flow in between. On a test pair, flicker falls from 16.4 with every frame painted separately to 9.1, below a plain crossfade of the same walks (10.5). At sudden shifts in the music we use a fast zoom into the point the camera is walking toward instead. The finished film has 60 painted blends and 21 zooms (Figure 6).

## What is left

- Make the painted streets keep more of each real city. They are softer than the footage and somewhat generic.
- Try a second, contrasting piece of music, to show that the same footage becomes a different film.
- Test with viewers: do they notice where the city changes, and do they prefer our version to crossfades and to footage chosen at random?

## How we will know it worked

We will show viewers our film next to three baselines: the same edit with plain crossfades, with random footage, and with changes placed off the beat. For each one we will ask which they prefer and whether they can point to where a city changes, and we will report the measurements above for every version.

## Figures

1. The pipeline. The system listens to a song, measures the walking footage, searches for footage that fits the music, and renders the film. (`outputs/figures/pipeline.png`)
2. What the system hears in "In the Hall of the Mountain King", and where it changes city. Zooms cluster in the loud final third, and the detected bar length halves as the piece speeds up. (`outputs/figures/music_and_changes.png`)
3. Footage chosen for the eight quietest shots (top row) and the eight loudest (bottom row), before color grading. (`outputs/conduct/matching_sheet.jpg`)
4. Two of the best-matching pairs found by searching all 646,504 pairs of moments across cities. The third image in each row is their pixel average, which still shows both streets at once. (`outputs/pairs/best_pairs.jpg`)
5. The same two pairs as changes of city, six frames across each. In each pair the upper row is a plain crossfade and the lower row is our painted blend, in which every frame is one street. (`outputs/generated/walk_frames.jpg`)
6. Four changes in the finished film, six frames across each: two painted blends, then two zooms. (`outputs/conduct/mountain_king_changes.jpg`)

## References

- Davis and Agrawala. Visual Rhythm and Beat. SIGGRAPH 2018.
- Palmer, Schloss, Xu and Prado-León. Music-color associations are mediated by emotion. PNAS 2013.
- Spence. Crossmodal correspondences: a tutorial review. Attention, Perception, & Psychophysics 2011.
- Meng et al. SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations. ICLR 2022.
- Sauer et al. Adversarial Diffusion Distillation. 2023.
- Venkataramanan et al. Is ImageNet worth 1 video? Learning strong image encoders from 1 long unlabelled video. ICLR 2024.
