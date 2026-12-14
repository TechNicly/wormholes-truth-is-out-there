# How this film was made

*Wormholes: The Truth Is Out There* came out of one long conversation between Nicolas (a mechanical engineering student at UCLA) and Claude. It started as casual physics questions and grew into a full film pipeline in Python. Everything is code: no video editor, no stock footage.

## 1. Questions first
It began with questions: why 3 dimensions feel special, intrinsic vs extrinsic curvature, whether wormholes are "interdimensional", and whether negative energy could be made. Then came the time-travel problem: a wormhole whose mouths move apart becomes a time machine (Morris, Thorne & Yurtsever 1988).

Nicolas's first confusion became the heart of the film:
- **Case A, steady drift:** the clock lag grows, but the distance always grows faster, so no loop ever forms.
- **Case B, out and back:** turning around resets the distance but keeps the lag, so the lag ratchets up until the "jump back" beats the long way round.

In short: *speed steals time, turning back keeps it, staying close makes it a loop.*

His hypothesis, labeled as speculation throughout: the wormhole's own mass bookkeeping fights the loop. Sending mass back in time makes the entrance mouth heavier, its clock slower, and pushes it toward the edge. At the edge, vacuum energy piles up (Kim–Thorne, Hawking), so the mouth either steadies or collapses into a black hole before a time loop can form.

## 2. The physics engine (`physics.py`, `diagram.py`, `raytrace.py`)
- A scenario with real numbers: 1 m throats, 1000 kg mouths, a railgun firing 10 kg of gold at 0.974c, hyperbolic motion, and the exact clock offset Δ = t − τ_B against the chronology horizon Δ ≥ D/c.
- ADM mass bookkeeping: the exit mouth loses m and the entrance mouth gains it.
- A Kim–Thorne-type vacuum pile-up model, with tidal stress compared against gold's 120 MPa strength.
- A seamless welded spacetime mesh in bipolar coordinates, so the sheet and the tunnel are one surface.
- An exact null-geodesic ray tracer (RK4 tables per angle, interpolated between neighbouring rays) for the Ellis wormhole and the Schwarzschild black hole, on the GPU with PyTorch/CUDA when available.

## 3. The film (`film.py`)
- A Melodysheep-style documentary cut to Zonderling's "Sonderling" (123 BPM), with scenes locked to the song's breaks, builds and drops.
- A 40-second ambient cold open with a synthesized soundscape, Proxima Centauri, and a gravitational lens bending the stars.
- Custom wireframe projector with depth fog and bloom, a procedural starfield with a realistic brightness law, and Ken Burns moves on ray-traced stills.
- All math typeset in LaTeX (matplotlib mathtext) right in the frame; Inter for text.
- New sequences added from feedback: Earth's curvature (true embedding shape), Gabriel's horn vs Flamm's funnel, visibly changing mouth masses (exaggerated and labeled), an accurate spaghettification close-up, what physicists say about finding wormholes, and a "shoulders of giants" tribute.
- A technical credits roll listing every equation and reference.

## 4. Iteration
Most of the work was feedback loops. Nicolas watched renders and sent notes ("the stars look grainy", "the text is cut off", "this transition feels uncanny", "label the mouths"). Claude changed the code, checked full-size frames, and re-ran a scene-by-scene test using Nicolas's exact library versions.

The final film is rendered on Nicolas's PC (RTX 5070 + Ryzen 9) with one PowerShell command. It renders in parallel parts, about 15,300 frames in under ten minutes, with a live progress bar.

## Run it
```
powershell -ExecutionPolicy Bypass -File .\run_film.ps1
```
Put the song (`*Sonderling*.mp3`) in the project folder. See `README.md` for details. The song is not included.

## Honesty note
Everything labeled as speculation is Nicolas's idea and probably wrong. Everything else comes from published physics, cited in the credits. If something's off, open an issue.
