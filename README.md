# Wormhole time machine: spacetime + what you'd see

## The film: "Wormholes: The Truth Is Out There"
`film.py` makes a Melodysheep-style documentary in 1080p, about 8.5 minutes long:
- a 40-second ambient cold open: synthesized space sound, a flight to Proxima Centauri (our nearest star, rendered as a red dwarf), then a real point-mass gravitational lens slowly bending the stars
- then the song starts with the science, cut to its structure (123 BPM; drops at 2:02.5 and 5:07.3 into the song)
- a 42-second technical credits roll at the end, with every equation typeset in LaTeX

It covers:
- the history: curved spacetime around Earth (true embedding shape, exaggeration labeled), Schwarzschild's black hole (ray-traced), Gabriel's horn vs Flamm's exact funnel, Einstein–Rosen 1935, Wheeler 1957, Fuller–Wheeler 1962, Sagan and Thorne 1985–88
- how a wormhole could work: negative energy, Casimir, quantum inequalities, foam and inflation, modern solutions
- what one would look like (ray-traced)
- the time-machine problem, and the drift-versus-turnaround confusion (Case A vs Case B)
- Hawking's chronology protection and Visser's quotes
- Nicolas's hypothesis, labeled as speculation: the mass runaway, the E = mc² hunch (the forbidden loop's energy has mass, so the mouth grows), and the black-hole collapse. Mass changes are drawn exaggerated in the wireframes, with an on-screen note
- a close-up of the gold being spaghettified, built from the real tidal numbers: rigid until gold's 120 MPa strength, ductile necking, a stretching stream, then redshift and freeze at the horizon. It is labeled as the strongest case, and the other outcomes are noted on screen
- why wormholes are so hard to find, and what physicists say about finding them (black-hole mimics, gravitational-wave echoes, star S2 at the galactic centre)
- the mitosis look
- the closing title card, then the giants: portraits of the people the film stands on (see `giants/PROMPTS.md`)

All math is typeset as LaTeX (matplotlib mathtext, Computer Modern) right in the frame. Text uses Inter, with soft halos and caption scrims so it stays readable over the renders.

```
powershell -ExecutionPolicy Bypass -File .\run_film.ps1
```
This finds `*Sonderling*.mp3` in the project folder, Downloads, Desktop or Music; otherwise pass `-Song "C:\path\song.mp3"`. It first renders one frame of every scene (about a minute) so a crash shows up before the long render. Then it renders in parallel parts, 6 on a 24-thread CPU, and each part prints its progress and time left. The wormhole and black-hole shots are ray-traced once as high-res stills, with slow camera moves. `-Live` re-ray-traces every frame with an orbiting camera instead. It looks only slightly different, but takes about 10 s per frame, so many hours.
If you have MiKTeX or TeX Live installed, add `--usetex` to typeset the math with real LaTeX.
`python film.py --song song.mp3 --preview 66,130,240` saves stills at those film times, in seconds (the song starts at 40 s).

Music: the song is yours to supply, and isn't included. Check that its license allows use in a portfolio video.


The scenario:
- A railgun launches wormhole mouth B to 0.6c, a far station turns it around, and it comes home.
- Gold ball 1 goes through before the time loop forms.
- Gold ball 2 arrives exactly as the loop would form, and the vacuum-energy pile-up collapses mouth B into a black hole first.

## The video, in order
1. Explainer cards: the original problem (Morris–Thorne–Yurtsever 1988, Frolov–Novikov 1990, Hawking 1992, Kim–Thorne 1991), Nicolas's hypothesis, and how to read the diagram.
2. The diagram: launch, the clocks drifting apart, and ball 1. Captions say what's happening at each step.
3. A card explaining the "what you'd see" view, then that view as ball 1 goes through.
4. A card on why two copies of ball 1 exist, plus the mass bookkeeping.
5. The diagram again: coming home, then the last 10^-10 s.
6. A card on the last instant, then the "what you'd see" view of the collapse.
7. Results, with references.

## Two kinds of picture
1. **Spacetime diagram** (`diagram.py`, PyVista wireframe)
   - **Top, real 3D space:** the mouths, the balls, and shells of equal clock rate, computed on the GPU.
   - **Bottom, curved space:** ONE welded surface made of the plane, both funnels and the throat tube.
     - Meshed in bipolar coordinates, so the throat circles are exact grid lines, and the tube's end rings *are* those vertices. There's no seam anywhere; the only open edge is the far rim.
     - The funnels use the exact Ellis wormhole embedding, and the masses use exact Schwarzschild/Flamm profiles (the mass bending is exaggerated by K, shown on screen).
   - **Ball 1's route:** drawn in gold down B's funnel, through the tube, and out of A. In A's frame it comes out of A 27.6 s *before* it goes into B (the faint route is the one it *will* take).
2. **What you'd actually see** (`raytrace.py`): a camera riding 4 m from mouth B, ray-traced.
   - Magenta and cyan lines are coordinate grids painted on the sky around B and on A's sky. Their shapes are exact, so the warping you see IS the lensing. Their brightness isn't Doppler-dimmed (they're a visual aid).
   - Light follows exact null geodesics of the Ellis metric. The mouth shows mouth A's surroundings (its railgun coils), with nested lensed rings.
   - Through the throat you see A at **A-clock = your clock**. The ball goes in at B and comes out of A at the same reading.
   - The sky outside the mouth is aberrated and Doppler-shifted, because you're moving at 0.6c relative to the stars. Through the throat it's A's rest frame, unshifted.
   - The balls are sunlit 5 cm gold spheres, shown at their light-delayed (retarded) positions with Doppler colour and brightness (about D³). A ball moving away at 0.974c is about 1000× dimmer, which is real, so circles mark every lensed image.
   - After the collapse: exact Schwarzschild geodesics (r_s = 1 m) give the shadow and photon ring. The ball's last light freezes at the horizon and redshifts away.

## Exact vs model
**Exact:**
- motion, proper times and the loop condition
- velocity addition
- mass bookkeeping (exit mouth −m, entrance mouth +m; backward-in-time traffic pushes *toward* the loop)
- the Ellis and Schwarzschild light paths and embeddings

**Model:**
- the vacuum pile-up near the chronology horizon (Kim–Thorne-type power law)
- tidal stress
- the ball's light delay uses straight-line distance
- Sun-only lighting

**Not to scale (diagram only):** the mouth separation is log-compressed and the tube is drawn long.

## Run (Windows)
```
powershell -ExecutionPolicy Bypass -File .\run.ps1
```
The first run installs everything, including PyTorch for CUDA 12.8 (needed by RTX 50-series cards). It renders `wormhole_full.mp4` on your GPU, opens it, then opens the interactive diagram.
- `.\run.ps1 --render out.mp4 --cam 1920x1440 --ss 3` gives a sharper ray trace (`--ss` is the anti-aliasing factor; the default is 2 on a GPU).
- Interactive keys: mouse orbit and zoom, `space` pause, `Left`/`Right` step, `r` restart, `c` auto camera, `q` quit.
