"""
Wormhole time machine: railgun, gold-ball mass transfer, chronology protection.

  python main.py                     interactive wireframe spacetime diagram (orbit with the mouse)
  python main.py --render out.mp4    full video: diagram + ray-traced "what you'd see" segments
       --res N        3D clock-field grid (default 160 with CUDA, 72 on CPU)
       --cam WxH      ray-traced camera resolution (default 1280x960 with CUDA, 512x384 on CPU)
       --stride N     render every Nth frame (preview)

Interactive keys: space pause, Left/Right step, r restart, c auto-camera on/off, q quit.
"""
import argparse, os, subprocess, sys
import numpy as np

def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"

class Writer:
    def __init__(self, path, size, fps):
        self.path, self.tmp = path, path[:-4] + ".tmp.mp4"
        self.p = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                   "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", self.tmp],
                                  stdin=subprocess.PIPE)
    def write(self, rgb):
        self.p.stdin.write(np.ascontiguousarray(rgb[..., :3]).tobytes())
    def close(self):
        self.p.stdin.close()
        if self.p.wait() == 0:
            os.replace(self.tmp, self.path)

SIZE = (1280, 960)

def diagram_segments(stride):
    import physics as P
    trip = [v for k, v in P.FRAMES if k == "trip"]
    zoom = [v for k, v in P.FRAMES if k == "zoom"]
    cut = next(i for i, t in enumerate(trip) if t >= P.te1)
    nT = len(trip)
    D1 = [("trip", t, i / nT) for i, t in enumerate(trip[:cut])]
    D2 = [("trip", t, (cut + i) / nT) for i, t in enumerate(trip[cut:])] + \
         [("zoom", v, i / 60) for i, v in enumerate(zoom)]
    D3 = [("hold", zoom[-1], 1.0)] * 150
    return [s[::stride] for s in (D1, D2, D3)]

def camera_segments(stride):
    C1 = list(np.concatenate([np.linspace(4e-9, 9e-9, 60, endpoint=False), np.linspace(9e-9, 16e-9, 200, endpoint=False),
                              np.linspace(16e-9, 60e-9, 100)]))
    C2 = list(np.concatenate([np.linspace(-6e-9, 3e-9, 180, endpoint=False), np.linspace(3e-9, 30e-9, 120)]))
    return C1[::stride], C2[::stride]

CARD_ORDER = ["title", "problem", "hypothesis", "read", "see", "copies", "last", "end"]

def worker_diagram(stride, res, fps, files):
    import diagram as D
    pl = D.make_plotter(True, SIZE)
    for seg, fn in zip(diagram_segments(stride), files):
        w = Writer(fn, SIZE, fps)
        for kind, v, frac in seg:
            D.draw(pl, "zoom" if kind == "hold" else kind, v, res, frac)
            if kind == "hold":
                pl.add_text("Result: the time machine eats the gold.\nGold 2 is torn apart, then mouth B collapses"
                            " before the loop opens.\nBall 1's 10 kg made the loop arrive 3.9e-25 s sooner (runaway direction).",
                            position="upper_edge", font_size=11, color="#F2C230", name="result")
            w.write(pl.screenshot(return_img=True))
        w.close()
        pl.remove_actor("result")

def worker_camera(stride, cam, fps, files, ss):
    import raytrace as R, cards
    Wc, Hc = cam
    cfiles, kfiles = files[:2], files[2:]
    for key, fn in zip(CARD_ORDER, kfiles):          # explainer cards (static frames)
        img = cards.card_image(key, SIZE)
        w = Writer(fn, SIZE, fps)
        for _ in range(int(cards.card_seconds(key) * fps)):
            w.write(img)
        w.close()
    for seg, fn, fnc in zip(camera_segments(stride), cfiles, (R.ball1_frame, R.collapse_frame)):
        w = Writer(fn, SIZE, fps)
        for i, tval in enumerate(seg):
            w.write(fnc(tval, Wc, Hc, ss=ss, pan=i / max(1, len(seg) - 1)))
        w.close()

def main():
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False
    ap = argparse.ArgumentParser()
    ap.add_argument("--render")
    ap.add_argument("--res", type=int, default=160 if cuda else 72)
    ap.add_argument("--cam", default="1280x960" if cuda else "512x384")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--ss", type=int, default=2 if cuda else 1, help="ray-trace supersampling (anti-aliasing)")
    ap.add_argument("--worker", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()
    cam = tuple(int(x) for x in a.cam.lower().split("x"))
    fps = max(1, 30 // a.stride)
    if a.worker:
        if a.worker[0] == "diagram": worker_diagram(a.stride, a.res, fps, a.worker[1:])
        else: worker_camera(a.stride, cam, fps, a.worker[1:], a.ss)
        return
    import physics as P
    print(f"GPU: {'CUDA ' + __import__('torch').cuda.get_device_name(0) if cuda else 'none (CPU)'}")
    print(f"t* = {P.t_star:.4f} s; ball 1 out of A {P.tx1:.3f} s, into B {P.te1:.3f} s; "
          f"gold shreds {P.tau_shred:.2e} s and B collapses {P.tau_hole:.2e} s before the loop")
    if a.render:
        dfiles = ["_seg_D1.mp4", "_seg_D2.mp4", "_seg_D3.mp4"]
        kfiles = [f"_seg_K_{k}.mp4" for k in CARD_ORDER]
        cfiles = ["_seg_C1.mp4", "_seg_C2.mp4"] + kfiles
        base = [sys.executable, os.path.abspath(__file__), "--stride", str(a.stride), "--res", str(a.res),
                "--cam", a.cam, "--ss", str(a.ss)]
        procs = [subprocess.Popen(base + ["--worker", "diagram"] + dfiles),
                 subprocess.Popen(base + ["--worker", "camera"] + cfiles)]
        for p in procs:
            p.wait()
        K = {k: f"_seg_K_{k}.mp4" for k in CARD_ORDER}
        order = [K["title"], K["problem"], K["hypothesis"], K["read"], "_seg_D1.mp4", K["see"], "_seg_C1.mp4",
                 K["copies"], "_seg_D2.mp4", K["last"], "_seg_C2.mp4", "_seg_D3.mp4", K["end"]]
        with open("_segs.txt", "w") as f:
            for o in order: f.write(f"file '{o}'\n")
        tmp = a.render[:-4] + ".tmp.mp4"
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "_segs.txt",
                        "-c", "copy", tmp], check=True)
        os.replace(tmp, a.render)
        for o in order: os.remove(o)
        os.remove("_segs.txt")
        print("wrote", a.render)
        return
    import diagram as D
    frames = [(k, v) for k, v in P.FRAMES]
    pl = D.make_plotter(False, (1400, 1000))
    S = {"i": 0, "pause": False, "auto": True}
    ntrip = sum(1 for k, _ in frames if k == "trip")
    def show():
        k, v = frames[S["i"]]
        frac = S["i"] / ntrip if k == "trip" else (S["i"] - ntrip) / 60
        D.draw(pl, "zoom" if k == "hold" else k, v, a.res, frac, S["auto"]); pl.render()
    def tick(_):
        if not S["pause"]:
            S["i"] = (S["i"] + 1) % len(frames)
        show()
    def step(d):
        S["i"] = (S["i"] + d) % len(frames); S["pause"] = True; show()
    pl.add_key_event("space", lambda: S.update(pause=not S["pause"]))
    pl.add_key_event("Right", lambda: step(1)); pl.add_key_event("Left", lambda: step(-1))
    pl.add_key_event("r", lambda: S.update(i=0, pause=False))
    pl.add_key_event("c", lambda: S.update(auto=not S["auto"]))
    show()
    pl.add_timer_event(max_steps=10**9, duration=33, callback=tick)
    pl.show()

if __name__ == "__main__":
    main()
