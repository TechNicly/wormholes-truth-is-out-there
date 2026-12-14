"""
WORMHOLES: THE TRUTH IS OUT THERE
A cinematic, music-synced film (history, the time-machine problem, the chronology barrier,
and Nicolas's hypothesis), built from this project's physics: exact Ellis/Schwarzschild ray
tracing, the welded wormhole spacetime, special-relativistic clocks and mass bookkeeping.

  python film.py --song "Zonderling-Sonderling.mp3" --out wormholes_film.mp4
      --preview T1,T2,...   save stills at those times (seconds) instead of rendering
      --live                re-ray-trace every frame with an orbiting camera (needs a CUDA GPU)
      --workers N           parallel render processes (default 2)

Section times are synced to the song's structure (123 BPM; drops at 2:02.5 and 5:07.3).
"""
import os, sys, math, subprocess, functools, argparse, re, time, traceback
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import physics as P

W, H, FPS = 1920, 1080, 30
BPM = 123.047; BEAT = 60 / BPM; BAR = 4 * BEAT
T_BREAK1, T_BUILD1, T_DROP1, T_BREAK2, T_BUILD2, T_DROP2 = 61.6, 92.4, 122.5, 245.5, 276.4, 307.3
SONG_LEN = 427.75
CREDITS_LEN = 42.0
INTRO_LEN = 40.0      # ambient cold open before the song starts (the song begins with the science)
LIVE = False

# ---------------------------------------------------------------- helpers
def sstep(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)

def fade(t, t0, t1, fi=0.8, fo=0.8):
    return float(sstep((t - t0) / fi) * sstep((t1 - t) / fo))

def lerp(a, b, x):
    return a + (b - a) * x

FONTS = {"thin": "InterDisplay-Thin.otf", "xlight": "InterDisplay-ExtraLight.otf", "light": "Inter-Light.otf",
         "reg": "Inter-Regular.otf"}

@functools.lru_cache(maxsize=64)
def font(weight, size):
    try:
        return ImageFont.truetype(os.path.join(HERE, "fonts", FONTS[weight]), size)
    except Exception:
        for name in ("DejaVuSans.ttf", "arial.ttf"):
            try: return ImageFont.truetype(name, size)
            except Exception: pass
        return ImageFont.load_default(size=size)

def _halo(rgba, size):
    """Soft dark halo under the glyphs so text stays readable over bright renders."""
    pad = int(max(3, size * 0.35))
    a = np.pad(rgba[..., 3].astype(np.float32) / 255, pad)
    rgb = np.pad(rgba[..., :3].astype(np.float32), ((pad, pad), (pad, pad), (0, 0)))
    halo = cv2.GaussianBlur(a, (0, 0), max(1.5, size * 0.11)) * 0.70
    A = a + halo * (1 - a)
    C = rgb * a[..., None]
    out = np.zeros(A.shape + (4,), np.uint8)
    out[..., :3] = np.clip(C / np.maximum(A, 1e-6)[..., None], 0, 255)
    out[..., 3] = np.clip(A * 255, 0, 255)
    return out

_MPL = None
def _mpl():
    global _MPL
    if _MPL is None:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import font_manager, rcParams
        for f in os.listdir(os.path.join(HERE, "fonts")):
            if f.lower().endswith((".otf", ".ttf")):
                font_manager.fontManager.addfont(os.path.join(HERE, "fonts", f))
        rcParams["mathtext.fontset"] = "cm"          # LaTeX's Computer Modern for all math
        if os.environ.get("WORMHOLE_USETEX") == "1":  # optional: typeset with a real LaTeX install (MiKTeX/TeX Live)
            rcParams["text.usetex"] = True
            rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        _MPL = (Figure, FigureCanvasAgg)
    return _MPL

MPL_FACE = {"thin": ("Inter Display", 100), "xlight": ("Inter Display", 200), "light": ("Inter", 300), "reg": ("Inter", 400)}

def tex_img(text, size, weight, color):
    """Render text containing $...$ LaTeX math (matplotlib mathtext) to RGBA (BGR order)."""
    Figure, Canvas = _mpl()
    fam, wt = MPL_FACE.get(weight, ("Inter", 300))
    fig = Figure(dpi=72); cv = Canvas(fig); fig.patch.set_alpha(0)
    t = fig.text(0, 0, text, fontsize=size, color=tuple(c / 255 for c in color), family=fam, weight=wt,
                 ha="left", va="bottom", multialignment="center", linespacing=1.32)
    bb = t.get_window_extent(cv.get_renderer()); pad = int(size * 0.5) + 6
    w, h = int(bb.width) + 2 * pad, int(bb.height) + 2 * pad
    fig.set_size_inches(w / 72, h / 72); t.set_position((pad / w, pad / h)); cv.draw()
    a = np.asarray(cv.buffer_rgba()).copy()
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]])

@functools.lru_cache(maxsize=3000)
def text_img(text, size=44, weight="light", color=(255, 255, 255), track=0, maxw=1500, lh=1.3, align="center", halo=True):
    """Render text to an RGBA array (BGR order). Strings with $...$ are typeset as LaTeX math."""
    if "$" in text:
        img = tex_img(text, int(round(size * 1.08)), weight, color)   # Computer Modern runs small next to Inter
        return _halo(img, size) if halo else img
    f = font(weight, size)
    def width(s):
        return sum(f.getlength(ch) for ch in s) + track * max(0, len(s) - 1) if track else f.getlength(s)
    lines = []
    for para in text.split("\n"):
        words, cur = para.split(" "), ""
        for wd in words:
            test = (cur + " " + wd).strip()
            if width(test) > maxw and cur:
                lines.append(cur); cur = wd
            else:
                cur = test
        lines.append(cur)
    asc, desc = f.getmetrics()
    lhp = int((asc + desc) * lh)
    tw = int(max(width(l) for l in lines)) + 8
    th = lhp * len(lines) + 8
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = (tw - width(l)) / 2 if align == "center" else 4
        if track:
            for ch in l:
                dr.text((x, 4 + i * lhp), ch, font=f, fill=color + (255,)); x += f.getlength(ch) + track
        else:
            dr.text((x, 4 + i * lhp), l, font=f, fill=color + (255,))
    a = np.ascontiguousarray(np.array(im)[..., [2, 1, 0, 3]])
    return _halo(a, size) if halo else a

def blit(fr, rgba, cx, cy, alpha=1.0, anchor="center"):
    if alpha <= 0.003: return
    h, w = rgba.shape[:2]
    x0 = int(cx - w / 2) if anchor == "center" else (int(cx - w) if anchor == "right" else int(cx)); y0 = int(cy - h / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    src = rgba[ya - y0:yb - y0, xa - x0:xb - x0]
    a = src[..., 3:4].astype(np.float32) * (alpha / 255.0)
    dst = fr[ya:yb, xa:xb].astype(np.float32)
    fr[ya:yb, xa:xb] = (dst * (1 - a) + src[..., :3].astype(np.float32) * a).astype(np.uint8)

@functools.lru_cache(maxsize=64)
def _scrim(w, h):
    """Soft dark band behind a caption (elliptical falloff)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    a = np.clip(1 - r, 0, 1) ** 1.6
    out = np.zeros((h, w, 4), np.uint8); out[..., 3] = (a * 255).astype(np.uint8)
    return out

def say(fr, t, t0, t1, text, y=905, size=56, weight="light", color=(246, 246, 246), drift=12, maxw=1650, track=0,
        src=None):
    """One short line of narration (fades and drifts in); optional small footnote underneath."""
    a = fade(t, t0, t1)
    if a <= 0:
        return
    img = text_img(text, size, weight, color, track, maxw)
    s_img = text_img(src, 30, "reg", (208, 208, 208), 1, 1700) if src else None
    yy = y + drift * (1 - sstep((t - t0) / 1.2))
    hh = img.shape[0] + (s_img.shape[0] + 10 if s_img is not None else 0)
    last = s_img if s_img is not None else img                 # keep the lowest visible ink inside the frame
    ink = np.flatnonzero(last[..., 3].max(1) > 40)
    ink_bottom = (yy + img.shape[0] / 2 + (s_img.shape[0] + 4 if s_img is not None else 0)
                  - last.shape[0] + (ink[-1] if len(ink) else last.shape[0]))
    yy -= max(0.0, ink_bottom - (H - 44))
    ww = max(img.shape[1], s_img.shape[1] if s_img is not None else 0)
    blit(fr, _scrim(int(ww + 420) // 8 * 8, int(hh + 170) // 8 * 8), W / 2, yy + (hh - img.shape[0]) / 2, a * 0.62)
    blit(fr, img, W / 2, yy, a)
    if s_img is not None:
        blit(fr, s_img, W / 2, yy + img.shape[0] / 2 + s_img.shape[0] / 2 + 4, a)

def dim(fr, k):
    return cv2.convertScaleAbs(fr, alpha=k)

# ---------------------------------------------------------------- song energy (beat-reactive glow)
KICK = None
def load_song(path):
    global KICK
    try:
        raw = subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "11025", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        hop = 368  # 11025 / 30 fps
        n = len(x) // hop
        fr = x[:n * hop].reshape(n, hop)
        lo = np.abs(np.fft.rfft(fr, axis=1))[:, 1:6].sum(1)
        lo = np.convolve(lo, [0.25, 0.5, 0.25], "same")
        KICK = np.clip((lo - np.percentile(lo, 30)) / (np.percentile(lo, 99) - np.percentile(lo, 30) + 1e-9), 0, 1)
    except Exception:
        KICK = None

def kick(t):
    if KICK is None: return 0.0
    i = int(t * FPS)
    return float(KICK[i]) if 0 <= i < len(KICK) else 0.0

def ffmpeg_exe():
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"

# ---------------------------------------------------------------- space backgrounds
@functools.lru_cache(maxsize=4)
def space_img(seed=3, hue="blue"):
    rng = np.random.default_rng(seed)
    w, h = int(W * 1.6), int(H * 1.6)
    neb = np.zeros((h, w, 3), np.float32)
    tints = {"blue": [(0.55, 0.25, 0.12), (0.45, 0.12, 0.35), (0.25, 0.30, 0.10)],
             "red": [(0.10, 0.12, 0.45), (0.30, 0.10, 0.40), (0.10, 0.25, 0.35)],
             "teal": [(0.40, 0.35, 0.08), (0.35, 0.18, 0.25), (0.15, 0.30, 0.20)]}[hue]
    for k, tint in enumerate(tints):
        layer = np.zeros((h, w), np.float32)
        for octave, amp in ((420, 1.0), (180, 0.45), (70, 0.22), (28, 0.10)):     # soft multi-scale clouds, faint wisps
            small = rng.random((h // octave + 3, w // octave + 3)).astype(np.float32)
            layer += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        layer = cv2.GaussianBlur(layer / 1.77, (0, 0), 18)
        layer = np.clip((layer - 0.52) * 3.0, 0, 1) ** 2.2
        neb += layer[..., None] * np.array(tint, np.float32) * 0.30
    img = neb
    # Stars follow the Euclidean brightness law N(>L) ~ L^-1.5: most are faint pin-points, a few are bright.
    n = 38000
    L = np.minimum(rng.random(n) ** (-1 / 1.5), 260.0)
    flux = 0.017 * L
    xs, ys = rng.random(n) * (w - 2), rng.random(n) * (h - 2)
    col = np.array([[1, 1, 1], [0.86, 0.93, 1.0], [1.0, 0.94, 0.86], [0.72, 0.84, 1.0]], np.float32)[
        rng.choice(4, n, p=[0.42, 0.27, 0.21, 0.10])]                       # BGR: white, warm, cool, orange
    pts = np.zeros((h, w, 3), np.float32)
    x0, y0 = xs.astype(int), ys.astype(int); fx, fy = xs - x0, ys - y0     # sub-pixel (bilinear) splat
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(pts, (y0 + dy, x0 + dx), (flux * wt)[:, None] * col)
    core = cv2.GaussianBlur(pts, (0, 0), 0.75) * (2 * np.pi * 0.75 ** 2)  # crisp core, peak ~ flux
    halo = cv2.GaussianBlur(pts, (0, 0), 3.0) * 1.8 + cv2.GaussianBlur(pts, (0, 0), 12.0) * 1.5
    img = img + core + halo
    img = 1 - np.exp(-1.6 * img)
    return (np.clip(img, 0, 1) ** (1 / 1.4) * 255).astype(np.uint8)

def space_view(t, z0=1.0, z1=1.12, p0=(0, 0), p1=(0.15, 0.05), seed=3, hue="blue", rot=0.0, d=15.0):
    img = space_img(seed, hue)
    ih, iw = img.shape[:2]
    x = sstep(t / d) if d > 0 else 0
    z = lerp(z0, z1, x)
    cw = iw / 1.6 / z
    cx = iw / 2 + lerp(p0[0], p1[0], x) * (iw - cw) / 2
    cy = ih / 2 + lerp(p0[1], p1[1], x) * (ih - cw * H / W) / 2
    s = cw / W
    ang = math.radians(rot * x)
    ca, sa = math.cos(ang) * s, math.sin(ang) * s
    M = np.array([[ca, -sa, cx - ca * W / 2 + sa * H / 2], [sa, ca, cy - sa * W / 2 - ca * H / 2]], np.float32)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)

def kenburns(img, t, d, z0=1.0, z1=1.15, p0=(0, 0), p1=(0.1, 0.0)):
    ih, iw = img.shape[:2]
    x = sstep(t / d)
    z = lerp(z0, z1, x)
    cw = iw / z; chh = cw * H / W
    cx = iw / 2 + lerp(p0[0], p1[0], x) * (iw - cw) / 2
    cy = ih / 2 + lerp(p0[1], p1[1], x) * max(0, ih - chh) / 2
    s = cw / W
    M = np.array([[s, 0, cx - s * W / 2], [0, s, cy - s * H / 2]], np.float32)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)

# ---------------------------------------------------------------- wireframe renderer
class Cam:
    def __init__(self, pos, target, fov=45.0, up=(0, 0, 1)):
        self.pos = np.asarray(pos, float); f = np.asarray(target, float) - self.pos
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, up)
        if np.linalg.norm(r) < 1e-6: r = np.cross(self.f, (0, 1, 0))
        self.r = r / np.linalg.norm(r); self.u = np.cross(self.r, self.f)
        self.k = (W / 2) / math.tan(math.radians(fov) / 2)
    def project(self, p):
        d = p - self.pos
        z = d @ self.f
        x = d @ self.r; y = d @ self.u
        zz = np.maximum(z, 1e-3)
        return np.stack([W / 2 + self.k * x / zz, H / 2 - self.k * y / zz], -1), z

def draw_lines(layer, lines, cam, color, thick=1, alpha=1.0, fog=0.55):
    """Antialiased 3D polylines. fog dims far segments (atmospheric depth) so the wireframe sits in the scene."""
    segs, zs = [], []
    for pl in lines:
        if len(pl) < 2: continue
        uv, z = cam.project(pl)
        ok = (z > 0.2) & (np.abs(uv[:, 0]) < 8 * W) & (np.abs(uv[:, 1]) < 8 * H)
        idx = np.flatnonzero(ok)
        if len(idx) < 2: continue
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) < 2: continue
            step = 8 if fog > 0 else len(run)
            for a0 in range(0, len(run) - 1, step):      # short chunks, each with its own depth
                ch = run[a0:a0 + step + 1]
                segs.append((uv[ch] * 16).astype(np.int32)); zs.append(float(z[ch].mean()))
    if not segs:
        return
    if fog <= 0:
        cv2.polylines(layer, segs, False, tuple(int(v * alpha) for v in color), thick, cv2.LINE_AA, shift=4)
        return
    zs = np.array(zs); z0, z1 = np.percentile(zs, 5), np.percentile(zs, 95)
    lvl = np.clip(((zs - z0) / max(z1 - z0, 1e-6) * 5).astype(int), 0, 5)
    for k in range(6):
        sel = [segs[i] for i in np.flatnonzero(lvl == k)]
        if sel:
            f = alpha * (1.0 - fog * k / 5)
            cv2.polylines(layer, sel, False, tuple(int(v * f) for v in color), thick, cv2.LINE_AA, shift=4)

def glow_add(fr, layer, gain=1.0, sigma=6):
    """Lines + a tight glow + a wide soft bloom that lights the space around them (helps them sit in the scene)."""
    small = cv2.resize(layer, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small, (0, 0), sigma / 2)
    wide = cv2.GaussianBlur(small, (0, 0), sigma * 3)
    g = cv2.resize(cv2.addWeighted(g, 1.6 * gain, wide, 2.2 * gain, 0), (W, H), interpolation=cv2.INTER_LINEAR)
    fr[:] = cv2.add(fr, layer)
    fr[:] = cv2.add(fr, g)

def dot(layer, cam, p, radius_world, color, minr=3):
    uv, z = cam.project(np.asarray(p, float)[None])
    if z[0] <= 0.2: return
    r = max(minr, int(cam.k * radius_world / z[0]))
    cv2.circle(layer, (int(uv[0, 0]), int(uv[0, 1])), r, color, -1, cv2.LINE_AA)

# ---------------------------------------------------------------- surfaces as polylines
def rings_radials(rr, th, zfun, cx=0.0, cy=0.0, zoff=0.0, sign=1):
    lines = []
    for r in rr:
        z = zfun(np.full_like(th, r))
        lines.append(np.c_[cx + r * np.cos(th), cy + r * np.sin(th), zoff + sign * z])
    for a in th[:-1][::2]:
        z = zfun(rr)
        lines.append(np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a), zoff + sign * z])
    return lines

def flamm_z(rs):
    return lambda r: 2 * np.sqrt(rs * np.maximum(r - rs, 0))

def bridge_lines(rs=1.0, rmax=7.0, nr=22, nth=72, lower=1.0):
    rr = rs + (rmax - rs) * np.linspace(0, 1, nr) ** 1.8
    th = np.linspace(0, 2 * np.pi, nth + 1)
    up = rings_radials(rr, th, flamm_z(rs), sign=+1)
    lo = rings_radials(rr, th, lambda r: lower * flamm_z(rs)(r), sign=-1) if lower > 0.01 else []
    return up, lo

def ellis_lines(b0=1.0, rmax=7.0, nr=22, nth=72):
    rr = b0 + (rmax - b0) * np.linspace(0, 1, nr) ** 1.8
    th = np.linspace(0, 2 * np.pi, nth + 1)
    zf = lambda r: b0 * np.arccosh(np.maximum(r / b0, 1.0))
    return rings_radials(rr, th, zf, sign=+1), rings_radials(rr, th, zf, sign=-1)

def two_mouth_lines(st, K):
    """Polylines of the welded wormhole space from diagram.py (sheet + tube)."""
    import diagram as D
    xA, xB = st["xA"], st["xB"]
    X, Y, keep, angA, angB = D.bipolar_points(xA, xB)
    Z = D.height(X, Y, st, K)
    sheet = []
    for i in range(0, D.NT, 2):
        row = np.c_[X[i], Y[i], Z[i]]; row = np.vstack([row, row[:1]])
        k = np.r_[keep[i], keep[i][:1]]
        for seg in np.split(np.arange(len(row)), np.flatnonzero(np.diff(k.astype(int)) != 0) + 1):
            if k[seg[0]] and len(seg) > 1: sheet.append(row[seg])
    for j in range(0, D.NS, 2):
        col = np.c_[X[:, j], Y[:, j], Z[:, j]]
        k = keep[:, j]
        for seg in np.split(np.arange(len(col)), np.flatnonzero(np.diff(k.astype(int)) != 0) + 1):
            if k[seg[0]] and len(seg) > 1: sheet.append(col[seg])
    zA, zB = Z[0].mean(), Z[-1].mean()
    depth = min(Z.min(), zA, zB) - 1.0 - 0.10 * (xB - xA)
    s = np.linspace(0, 1, 44)
    cl = D.bezier(np.array([xA, 0, zA]), np.array([xA, 0, depth]), np.array([xB, 0, depth]), np.array([xB, 0, zB]), s)
    tan = np.gradient(cl, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    yv = np.array([0, 1.0, 0]); xin = np.cross(yv, tan); xin /= np.linalg.norm(xin, axis=1, keepdims=True)
    rad = np.full(len(s), D.B0)
    if st["hole"]:
        rad = D.B0 * np.clip((0.82 - s) / 0.3, 0, 1) ** 0.5
    th = np.linspace(0, 2 * np.pi, 33)
    ring = cl[:, None, :] + rad[:, None, None] * (np.cos(th)[None, :, None] * xin[:, None, :] + np.sin(th)[None, :, None] * yv)
    tube = [ring[k] for k in range(0, len(s), 2) if rad[k] > 1e-3] + \
           [ring[:, j][rad > 1e-3] for j in range(0, 32, 2)]
    return sheet, tube, Z, cl

# ---------------------------------------------------------------- ray-traced stills (cached)
RT_SPECS = {   # name: (size, supersampling, fov, camera distance in metres)
    "ellis_plain": ((2240, 1260), 4, 64.0, None),     # 4x4 supersampling: the thin lensed coil rings stay smooth
    "bh_plain": ((2240, 1260), 2, 64.0, 16.0),        # Schwarzschild black hole against a real star sky (intro)
    "ellis_grid": ((1920, 1080), 2, 64.0, None),
    "bh_grid": ((1920, 1080), 2, 84.0, 9.0),
}

RT_VER = {"ellis_plain": "v5", "bh_plain": "v3", "ellis_grid": "v4", "bh_grid": "v4"}   # bumped: smooth ray interpolation

def rt_still_path(name):
    size = RT_SPECS[name][0]
    return os.path.join(HERE, "_film_cache", f"{name}_{RT_VER.get(name, 'v3')}_{size[0]}x{size[1]}.png")

def make_sky_hires(seed=21, Wt=8192, Ht=4096):
    """Equirectangular star sky at ~23 px per degree (1:1 with the 1080p view), RGB, linear light."""
    rng = np.random.default_rng(seed)
    lw, lh = 1024, 512
    lon = (np.arange(lw) + 0.5) / lw * 2 * np.pi - np.pi; lat = np.pi / 2 - (np.arange(lh) + 0.5) / lh * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    dv = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1)
    ng = np.array([0.25, -0.45, 0.86]); ng /= np.linalg.norm(ng)
    b = np.arcsin(np.clip(dv @ ng, -1, 1)); k1, k2 = rng.normal(size=(2, 3))
    mott = 0.6 + 0.4 * np.sin(dv @ (4 * k1)) * np.cos(dv @ (7 * k2))
    glow = (0.03 * np.exp(-(b / 0.16) ** 2) * mott).astype(np.float32)
    tex = cv2.resize(glow, (Wt, Ht), interpolation=cv2.INTER_CUBIC)[..., None] * np.array([1.0, 0.9, 0.78], np.float32)
    n = 110000
    v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    L = np.minimum(rng.random(n) ** (-1 / 1.5), 320.0)
    temp = np.array([(0.75, 0.85, 1.0), (1, 1, 1), (1, 0.93, 0.8), (1, 0.8, 0.6)], np.float32)[rng.choice(4, n, p=[.25, .4, .25, .1])]
    ii = ((np.pi / 2 - np.arcsin(v[:, 2])) / np.pi * Ht).astype(int).clip(0, Ht - 1)
    jj = ((np.arctan2(v[:, 1], v[:, 0]) + np.pi) / (2 * np.pi) * Wt).astype(int).clip(0, Wt - 1)
    stars = np.zeros((Ht, Wt, 3), np.float32)
    np.add.at(stars, (ii, jj), (0.05 * L)[:, None] * temp)
    tex += cv2.GaussianBlur(stars, (0, 0), 0.7) * (2 * np.pi * 0.49)
    return tex

def rt_still(name):
    size, ss, fov, dist = RT_SPECS[name]
    os.makedirs(os.path.join(HERE, "_film_cache"), exist_ok=True)
    fn = rt_still_path(name)
    if os.path.exists(fn):
        return cv2.imread(fn)
    img = rt_render(name, size, ss=ss)
    cv2.imwrite(fn, img)
    return img

_BH_TAB = {}
def rt_render(name, size, orbit=0.0, ss=None):
    import raytrace as R, pickle
    _, ss0, fov, dist = RT_SPECS[name]
    ss = ss if ss is not None else (2 if R.GPU else ss0)
    th = math.radians(orbit)
    rot = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    cam = rot @ R.CAM
    tgt = rot @ np.array([-0.15, 0.0, -0.05])
    if name.startswith("bh"):
        cam = cam / np.linalg.norm(cam) * dist
        if dist not in _BH_TAB:
            fn = os.path.join(HERE, f".geodesics_schw_{dist:.3f}.pkl")
            if os.path.exists(fn):
                _BH_TAB[dist] = pickle.load(open(fn, "rb"))
            else:
                _BH_TAB[dist] = R.geodesic_table(float(np.linalg.norm(cam)), "schw", rs=1.0)
                pickle.dump(_BH_TAB[dist], open(fn, "wb"))
        tab, objs, tgt = _BH_TAB[dist], [], np.zeros(3)
    else:
        tab, objs = R.table("ellis"), R.coils()
    if name == "bh_plain":
        old = R.SKY
        R.SKY = R.arr(make_sky_hires())
        try:
            img, _ = R.render(tab, cam, tgt, objs, size[0], size[1], fov=fov, grid=False, ss=ss, beta_B=0.0)
        finally:
            R.SKY = old
    else:
        img, _ = R.render(tab, cam, tgt, objs, size[0], size[1], fov=fov, grid=name.endswith("grid"), ss=ss)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return cv2.convertScaleAbs(img, alpha=1.25)

def rt_shot(name, t, d, z0=1.0, z1=1.18, p0=(0, 0), p1=(0.12, 0.0)):
    if LIVE and name != "bh_plain":
        return rt_render(name, (W, H), orbit=lerp(-6, 6, t / d))
    return kenburns(rt_still(name), t, d, z0, z1, p0, p1)

# ---------------------------------------------------------------- 2D graphics helpers
def clock(fr, cx, cy, r, seconds, color, label, sub=""):
    cv2.circle(fr, (cx, cy), r, color, 2, cv2.LINE_AA)
    for k in range(12):
        a = k / 12 * 2 * np.pi
        p0 = (int(cx + 0.86 * r * math.sin(a)), int(cy - 0.86 * r * math.cos(a)))
        p1 = (int(cx + 0.96 * r * math.sin(a)), int(cy - 0.96 * r * math.cos(a)))
        cv2.line(fr, p0, p1, color, 2, cv2.LINE_AA)
    a = seconds / 60 * 2 * np.pi
    cv2.line(fr, (cx, cy), (int(cx + 0.8 * r * math.sin(a)), int(cy - 0.8 * r * math.cos(a))), (255, 255, 255), 3, cv2.LINE_AA)
    blit(fr, text_img(label, 34, "light", (230, 230, 230)), cx, cy + r + 40)
    if sub:
        blit(fr, text_img(sub, 28, "light", (180, 180, 180)), cx, cy + r + 82)

PURPLE, TEAL, GOLD, CORAL, RED, MAGENTA, CYAN = (234, 135, 143), (117, 158, 29), (48, 194, 242), (48, 90, 216), (74, 75, 226), (220, 80, 210), (230, 210, 60)

# ================================================================= scenes
# Each scene: (t0, t1, function(t_local, dur) -> BGR frame, hard_cut_in)

def planet_well(rs, R, rmax=9.0, nr=26, nth=72):
    """Embedding of a uniform-density planet's equatorial plane: exact interior bowl + exterior Flamm funnel."""
    rr = np.r_[np.linspace(0.0, R, 7)[1:], R + (rmax - R) * np.linspace(0, 1, nr)[1:] ** 1.6]
    th = np.linspace(0, 2 * np.pi, nth + 1)
    zR = 2 * np.sqrt(rs * (R - rs)); k = rs / R ** 3
    def zf(r):
        r = np.asarray(r, float)
        zin = zR + (np.sqrt(1 - k * R * R) - np.sqrt(np.clip(1 - k * r * r, 0, 1))) / np.sqrt(k)
        return np.where(r < R, zin, 2 * np.sqrt(rs * np.maximum(r - rs, 0)))
    return rings_radials(rr, th, zf, sign=+1), zf

def globe_lines(c, R, n_lat=7, n_lon=12, spin=0.0):
    out = []
    for la in np.linspace(-np.pi / 2, np.pi / 2, n_lat + 2)[1:-1]:
        ph = np.linspace(0, 2 * np.pi, 90)
        out.append(np.c_[c[0] + R * np.cos(la) * np.cos(ph), c[1] + R * np.cos(la) * np.sin(ph), c[2] + R * np.sin(la) + 0 * ph])
    for lo in np.linspace(0, np.pi, n_lon, endpoint=False) + spin:
        la = np.linspace(0, 2 * np.pi, 90)
        out.append(np.c_[c[0] + R * np.cos(la) * np.cos(lo), c[1] + R * np.cos(la) * np.sin(lo), c[2] + R * np.sin(la)])
    return out

EARTH_RS_OVER_R = 8.87e-3 / 6.371e6        # Schwarzschild radius / radius for Earth

def sc_intro(t, d):
    fr = dim(space_view(t, 1.0, 1.10, (0, 0), (0.1, 0.05), seed=3, d=d), 0.5)
    layer = np.zeros_like(fr)
    rs, R = 0.35, 1.6
    sheet, zf = planet_well(rs, R)
    ang = -0.9 + 0.035 * t
    cam = Cam((15.5 * math.cos(ang), 15.5 * math.sin(ang), 5.6), (0, 0, 1.55), 50)
    a_in = sstep((t - 0.8) / 2.5)
    draw_lines(layer, sheet, cam, CYAN, 1, 0.8 * a_in)
    z0 = float(zf(np.array(0.0)))
    draw_lines(layer, globe_lines((0, 0, z0 + R), R, spin=0.15 * t), cam, (255, 200, 120), 1, 0.75 * a_in, fog=0.3)
    rm = 6.0; am = 0.25 * t                                   # the Moon rides the curve
    th = np.linspace(0, 2 * np.pi, 160)
    draw_lines(layer, [np.c_[rm * np.cos(th), rm * np.sin(th), np.full_like(th, float(zf(np.array(rm))) + 0.02)]], cam, GOLD, 1, 0.35 * a_in)
    dot(layer, cam, (rm * math.cos(am), rm * math.sin(am), float(zf(np.array(rm))) + 0.16), 0.13, (200, 200, 200), 3)
    glow_add(fr, layer, 0.7)
    ex = math.sqrt((rs / R) / EARTH_RS_OVER_R)
    ex = float(f"{ex:.2g}")
    blit(fr, text_img(f"EARTH AND MOON  \u00b7  true shape of the curve, depth exaggerated about {ex:,.0f}\u00d7", 26, "light",
                      (190, 190, 190), track=3), W / 2, 64, fade(t, 1.5, 10.0, 0.8, 0.6))
    say(fr, t, 3.5, 10.0, "1915. Gravity is curved spacetime.", y=880, src="Einstein, general relativity")
    w = sstep((t - 9.8) / 1.4)                                # cross-dissolve into Schwarzschild's black hole
    if w > 0:
        bh = rt_shot("bh_plain", max(0.0, t - 9.8), d - 9.8 + 2.0, 1.0, 1.10, (0, 0), (0.0, 0.02))
        fr = cv2.addWeighted(fr, 1 - w, bh, w, 0)
        say(fr, t, 10.6, 15.6, "1916. A strange solution appears.", y=880,
            src="Karl Schwarzschild: squeeze a mass small enough and not even light escapes  \u00b7  ray-traced")
    return fr

def sc_flamm(t, d):
    fr = dim(space_view(t + 16, 1.10, 1.16, (0.1, 0.05), (0.15, 0.1), seed=3, d=d + 16), 0.55)
    layer = np.zeros_like(fr)
    g = 1 - sstep((t - 4.4) / 2.4)            # 1: the textbook 1/r pit (Gabriel's horn) -> 0: Flamm's exact funnel
    morph = sstep((t - 9.2) / 4.6)            # then the funnel opens into a second sheet
    sgrid = np.linspace(0, 1, 22)
    rr = g * (0.06 + 6.94 * sgrid ** 2.6) + (1 - g) * (1.0 + 6.0 * sgrid ** 1.8)
    th = np.linspace(0, 2 * np.pi, 73)
    z_f = lambda r: 2 * np.sqrt(np.maximum(r - 1.0, 0))
    z_h = lambda r: 2 * np.sqrt(6.0) - 1.1 * (1 / np.maximum(r, 1e-3) - 1 / 7.0)
    up = rings_radials(rr, th, lambda r: g * z_h(r) + (1 - g) * z_f(r), sign=+1)
    lo = rings_radials(1.0 + 6.0 * sgrid ** 1.8, th, lambda r: morph * z_f(r), sign=-1) if morph > 0.01 else []
    ang = 0.25 + 0.03 * t
    rad = 14 + 6 * g
    cam = Cam((rad * math.cos(ang), rad * math.sin(ang), (6.5 - 3.0 * morph) * (1 - g) + 10.0 * g),
              (0, 0, (1.5 - 1.5 * morph) * (1 - g) - 2.6 * g), 46 + 16 * g)
    col = tuple(int(g * 225 + (1 - g) * c) for c in CYAN)
    draw_lines(layer, up, cam, col, 1, (0.9 - 0.35 * g) * sstep(t / 2.0))
    draw_lines(layer, lo, cam, MAGENTA, 1, 0.9)
    glow_add(fr, layer, 0.8)
    say(fr, t, 0.6, 4.4, "Draw gravity as a pit and you get Gabriel's horn.", y=900,
        src=r"depth $\propto 1/r$: infinitely deep, yet it holds a finite volume")
    say(fr, t, 4.8, 8.9, "Flamm's exact funnel doesn't end either...", y=900,
        src="Ludwig Flamm, 1916: the true shape of space around Schwarzschild's black hole")
    say(fr, t, 9.2, 15.4, "...it opens into another sheet of space.", y=900)
    return fr

def sc_er(t, d):
    fr = dim(space_view(t, 1.0, 1.12, (-0.1, 0), (0.05, 0.08), seed=5, hue="teal", d=d), 0.5)
    layer = np.zeros_like(fr)
    up, lo = bridge_lines(1.0, 14.0, nr=30)
    ang = 1.0 + 0.04 * t
    cam = Cam((12.0 * math.cos(ang), 12.0 * math.sin(ang), 1.2), (0, 0, 0.1), 62)
    draw_lines(layer, up, cam, CYAN, 1, 0.85); draw_lines(layer, lo, cam, MAGENTA, 1, 0.85)
    glow_add(fr, layer, 0.8)
    say(fr, t, 0.6, 7.3, "A bridge between two sheets of space.", y=900, src="Einstein & Rosen, 1935")
    say(fr, t, 7.8, 15.2, "A shortcut built into space itself.", y=900, src="no extra dimension needed")
    return fr

def sc_wheeler(t, d):
    fr = dim(space_view(t, 1.05, 1.0, (0.1, -0.05), (0, 0), seed=7, d=d), 0.65)
    layer = np.zeros_like(fr)
    up, lo = ellis_lines(1.0, 6.0)
    ang = 2.2 + 0.05 * t
    cam = Cam((16 * math.cos(ang), 16 * math.sin(ang), 4), (0, 0, 0), 44)
    draw_lines(layer, up, cam, CYAN, 1, 0.35); draw_lines(layer, lo, cam, MAGENTA, 1, 0.35)
    glow_add(fr, layer, 0.5)
    a = fade(t, 0.5, 8.0, 1.5, 1.0)
    blit(fr, text_img("WORMHOLE", 150, "thin", (255, 255, 255), track=38), W / 2, H / 2 - 30, a)
    say(fr, t, 1.5, 8.0, "named by John Wheeler, 1957", y=H / 2 + 90, size=34, weight="light")
    say(fr, t, 8.3, 14.6, "Every version hides a catch.", y=H / 2, size=58, weight="xlight")
    return fr

def sc_title(t, d):
    base = rt_shot("ellis_plain", t, d, 1.0, 1.10, (0.0, 0.0), (0.05, 0.02))
    fr = dim(base, 0.55 + 0.25 * sstep(t / 3))
    a = fade(t, 0.0, d, 2.0, 1.5)
    blit(fr, text_img("WORMHOLES", 170, "thin", (255, 255, 255), track=46), W / 2, H / 2 - 60, a)
    blit(fr, text_img("THE TRUTH IS OUT THERE", 40, "xlight", (220, 220, 220), track=22), W / 2, H / 2 + 80,
         fade(t, 1.6, d, 2.0, 1.5))
    return fr

def label3d(fr, cam, p, text, dx=36, dy=-6, a=1.0, size=30, color=(235, 235, 235)):
    uv, z = cam.project(np.asarray(p, float)[None])
    if z[0] <= 0.2 or a <= 0:
        return
    x, y = float(uv[0, 0]), float(uv[0, 1])
    sg = 1 if dx >= 0 else -1
    cv2.line(fr, (int(x + 8 * sg), int(y)), (int(x + dx - 6 * sg), int(y + dy)), tuple(int(160 * a) for _ in range(3)), 1, cv2.LINE_AA)
    blit(fr, text_img(text, size, "light", color, track=3), x + dx, y + dy, a, anchor="left" if sg > 0 else "right")

def sc_pinch(t, d):
    fr = dim(space_view(t, 1.0, 1.08, (0, 0), (-0.1, 0.05), seed=11, hue="red", d=d), 0.5)
    layer = np.zeros_like(fr)
    x = sstep((t - 3.0) / 8.0)
    b = max(1.0 * (1 - x), 0.02)
    rr = b + (11.0 - b) * np.linspace(0, 1, 26) ** 1.8
    th = np.linspace(0, 2 * np.pi, 73)
    zf = lambda r: 2 * np.sqrt(b * np.maximum(r - b, 0)) + 1.4 * x * np.sqrt(np.maximum(r, 0) / 7)
    up = rings_radials(rr, th, zf, sign=+1); lo = rings_radials(rr, th, zf, sign=-1)
    ang = 0.6 + 0.03 * t
    cam = Cam((11.5 * math.cos(ang), 11.5 * math.sin(ang), 1.7), (0, 0, 0.15), 58)
    draw_lines(layer, up, cam, CYAN, 1, 0.85); draw_lines(layer, lo, cam, MAGENTA, 1, 0.85)
    thr = np.linspace(0, 2 * np.pi, 120)
    draw_lines(layer, [np.c_[b * np.cos(thr), b * np.sin(thr), 0 * thr]], cam, GOLD, 3, 0.9, fog=0)
    ph = (t - 2.0) / 9.0                                  # a photon dives in from the top sheet
    pz, trapped = None, False
    if 0 < ph < 1.25:
        pz = lerp(4.5, -4.5, min(ph, 1.0))
        if x > 0.6 and pz < 0.2:
            pz, trapped = 0.15, True
        dot(layer, cam, (0, 0, pz), 0.08, (255, 255, 255) if not trapped else (120, 120, 255))
    glow_add(fr, layer, 0.85)
    side = ang + math.pi / 2
    label3d(fr, cam, (b * math.cos(side), b * math.sin(side), 0), "throat", 40, 10, fade(t, 1.0, 11.0, 0.6, 0.6))
    if pz is not None:
        label3d(fr, cam, (0, 0, pz), "trapped" if trapped else "photon", 40, -10, fade(t, 2.2, 14.0, 0.5, 0.6),
                color=(140, 140, 255) if trapped else (235, 235, 235))
    say(fr, t, 0.5, 5.6, "1962: the bridge isn't static. It pinches shut.", y=900, src="Fuller & Wheeler")
    say(fr, t, 5.9, 10.9, "It closes faster than light can cross.", y=900,
        src="a photon sent through is caught before it reaches the other side")
    say(fr, t, 11.2, d - 0.2, "So nothing can travel through this kind.", y=900, size=58, weight="xlight")
    return fr

def sc_sagan(t, d):
    fr = space_view(t, 1.0, 1.15, (0.2, 0.1), (-0.2, -0.05), seed=13, d=d)
    fr = dim(fr, 0.8)
    say(fr, t, 0.8, 7.2, "1985: Carl Sagan needs a shortcut across the galaxy.", y=H / 2, src="for his novel Contact")
    say(fr, t, 7.6, 14.2, "He asks Kip Thorne.", y=H / 2, size=60, weight="xlight")
    return fr

def sc_exotic(t, d):
    fr = dim(space_view(t, 1.0, 1.1, (0, 0), (0.1, 0.0), seed=17, d=d), 0.5)
    layer = np.zeros_like(fr)
    up, lo = ellis_lines(1.0, 6.5)
    ang = 0.2 + 0.05 * t
    cam = Cam((14 * math.cos(ang), 14 * math.sin(ang), 1.0), (0, 0, 0), 46)
    pulse = 0.6 + 0.4 * sstep((t - 9) / 5)
    draw_lines(layer, up, cam, CYAN, 1, 0.8); draw_lines(layer, lo, cam, MAGENTA, 1, 0.8)
    th = np.linspace(0, 2 * np.pi, 120)
    draw_lines(layer, [np.c_[np.cos(th), np.sin(th), 0 * th]], cam, GOLD, 3, pulse)
    glow_add(fr, layer, 1.0)
    say(fr, t, 0.5, 6.2, "1988: a wormhole you could cross.", y=900, src="Morris & Thorne")
    say(fr, t, 6.5, 11.4, "The throat stays open only with enough negative energy.", y=900)
    a = fade(t, 11.6, d + 0.4, 0.6, 0.4)
    blit(fr, text_img(r"$-5\times10^{25}\ \mathrm{kg/m^{3}}$", 104, "thin", (255, 255, 255)), W / 2, 760, a)
    blit(fr, text_img("for a 1-metre throat: 100 million times a neutron star's density. Negative.", 34, "light",
                      (210, 210, 210)), W / 2, 860, a)
    return fr

def sc_rt_beauty(t, d):
    fr = rt_shot("ellis_plain", t, d, 1.0, 1.22, (0.0, 0.0), (0.18, 0.02))
    blit(fr, text_img("WHAT YOU WOULD SEE", 64, "thin", (255, 255, 255), track=18), W / 2, 150, fade(t, 0.0, 6.5, 0.3, 1.0))
    say(fr, t, 6.8, 11.0, "A crystal ball holding another sky.", y=920, src="ray-traced through the exact Ellis wormhole geometry")
    say(fr, t, 11.2, 15.3, "No shadow. Unlike a black hole.", y=920, size=58, weight="xlight")
    return fr

def sc_rt_grid(t, d):
    fr = rt_shot("ellis_grid", t, d, 1.12, 1.0, (0.1, 0.0), (-0.05, 0.0))
    say(fr, t, 0.4, 5.6, "Paint a grid on each sky.", y=930)
    say(fr, t, 5.9, 11.4, "The bending IS the warped space.", y=920, src="magenta: our side  \u00b7  cyan: the far side, seen through the throat")
    return fr

def sc_casimir(t, d):
    fr = dim(space_view(t, 1.0, 1.05, seed=19, d=d), 0.35)
    layer = np.zeros_like(fr)
    if t < 7.6:
        gap = 120; cx = W // 2
        for x0 in (cx - gap // 2, cx + gap // 2):
            cv2.rectangle(layer, (x0 - 6, 230), (x0 + 6, 750), (200, 200, 200), -1)
        xs = np.arange(0, W, 3)
        for k in range(1, 9):
            ys = 490 + (24 + 8 * k) * np.sin(xs / (18 + 9 * k) + t * (1.5 + 0.3 * k))
            out = (np.abs(xs - cx) > gap // 2 + 8)
            pts = np.c_[xs, ys][out].astype(np.int32)
            for seg in np.split(pts, np.flatnonzero(np.diff(pts[:, 0]) > 3) + 1):
                cv2.polylines(layer, [seg], False, tuple(int(c * 0.35) for c in CYAN), 1, cv2.LINE_AA)
        xi = np.arange(cx - gap // 2 + 8, cx + gap // 2 - 8)
        ys = 490 + 40 * np.sin((xi - (cx - gap // 2)) / gap * np.pi) * np.sin(t * 2)
        cv2.polylines(layer, [np.c_[xi, ys].astype(np.int32)], False, MAGENTA, 2, cv2.LINE_AA)
        for sgn in (-1, 1):
            x0 = cx + sgn * (gap // 2 + 110)
            cv2.arrowedLine(layer, (x0, 490), (x0 - sgn * 70, 490), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.35)
    else:
        tt = np.linspace(0, 1, 600); xs = 260 + tt * (W - 520)
        prog = sstep((t - 7.8) / 4.0)
        e = -0.6 * np.exp(-((tt - 0.35) / 0.06) ** 2) + 1.0 * np.exp(-((tt - 0.6) / 0.05) ** 2)
        ys = 500 - 260 * e
        n = max(2, int(prog * len(tt)))
        cv2.line(layer, (260, 500), (W - 260, 500), (110, 110, 110), 1, cv2.LINE_AA)
        cv2.polylines(layer, [np.c_[xs[:n], ys[:n]].astype(np.int32)], False, CYAN, 3, cv2.LINE_AA)
        blit(fr, text_img("loan", 36, "light", (200, 220, 120)), xs[210], 690, prog)
        blit(fr, text_img("payback + interest", 36, "light", (220, 120, 210)), xs[360], 210, sstep((t - 10) / 1.5))
    glow_add(fr, layer, 0.8)
    say(fr, t, 0.4, 7.4, "Negative energy is real.", y=900, src="the Casimir effect  \u00b7  predicted 1948, measured 1997")
    say(fr, t, 7.8, 15.4, "But every dip must be repaid, with interest.", y=900, src="quantum inequalities  \u00b7  Ford & Roman")
    return fr

def sc_foam(t, d):
    fr = dim(space_view(t, 1.0, 1.25, seed=23, hue="teal", d=d), 0.4)
    layer = np.zeros_like(fr)
    if t < 5.8:
        w4, h4 = W // 6, H // 6
        yy, xx = np.mgrid[0:h4, 0:w4].astype(np.float32)
        f = np.zeros_like(xx)
        rng = np.random.default_rng(5)
        for k in range(7):
            kx, ky, ph, sp = rng.normal(size=4)
            f += np.sin(xx * kx * 0.18 + yy * ky * 0.18 + ph + t * sp * 1.4)
        mask = (np.abs(f) < 0.35).astype(np.uint8) * 255
        cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cs = [(c * 6 * 16).astype(np.int32) for c in cs if len(c) > 6]
        cv2.polylines(layer, cs, True, tuple(int(v * 0.8) for v in CYAN), 1, cv2.LINE_AA, shift=4)
    else:
        s = 0.02 * math.exp(5.2 * sstep((t - 5.9) / 5.0))
        up, lo = ellis_lines(1.0, 6.0)
        cam = Cam((14, 3, 3), (0, 0, 0), 44)
        sc = lambda ls: [l * s for l in ls]
        draw_lines(layer, sc(up), cam, CYAN, 1, 0.9); draw_lines(layer, sc(lo), cam, MAGENTA, 1, 0.9)
    glow_add(fr, layer, 0.9)
    say(fr, t, 0.4, 5.6, r"At $10^{-35}$ m, space may foam with tiny wormholes.", y=900, src="John Wheeler's quantum foam")
    say(fr, t, 5.9, 11.4, "Inflation could have stretched one.", y=900, src=r"speculative  ·  space grew $10^{26}$ times in an instant")
    return fr

def sc_mty(t, d):
    fr = dim(space_view(t, 1.0, 1.08, seed=29, d=d), 0.45)
    tA = t * 4.0
    rate = 0.8 if 2.0 < t < 12.0 else 1.0
    tB = 4.0 * (min(t, 2.0) + 0.8 * max(0, min(t, 12.0) - 2.0) + max(0, t - 12.0))
    off = 640 * sstep((t - 2.0) / 4.0) - 640 * sstep((t - 8.0) / 4.0)
    clock(fr, 560, 470, 150, tA, TEAL, "mouth A (stays home)", f"{tA:5.1f} s")
    clock(fr, int(1360 + off * 0.4), 470, 150, tB, CORAL, "mouth B (flown out and back)", f"{tB:5.1f} s")
    delta = tA - tB
    blit(fr, text_img(rf"$\Delta = {delta:4.1f}\ \mathrm{{s}}$", 66, "xlight", (255, 255, 255)), W / 2, 780, sstep((t - 3) / 1.0))
    say(fr, t, 0.4, 7.5, "Fly one mouth away and back.", y=900, src="Morris, Thorne & Yurtsever, 1988")
    say(fr, t, 7.9, 15.4, "Its clock falls behind. A time machine.", y=900)
    return fr

def sc_anyspeed(t, d):
    fr = dim(space_view(t, 1.0, 1.06, seed=31, hue="teal", d=d), 0.45)
    if t < 6.6:
        cv2.line(fr, (300, 820), (W - 300, 820), (120, 120, 120), 2, cv2.LINE_AA)
        clock(fr, 700, 600, 110, t * 6, TEAL, "on the ground", "")
        clock(fr, 1220, 300, 110, t * 6 * 1.0000000004, CORAL, "20,000 km up", "")
        blit(fr, text_img(r"$+38\ \mu\mathrm{s}$ per day", 40, "light", (230, 230, 230)), 1220, 520, sstep((t - 2) / 1.0))
    else:
        blit(fr, text_img("1 m/s", 120, "thin", (255, 255, 255), track=10), W / 2, 380, fade(t, 6.7, d + 0.5, 0.8, 0.3))
        blit(fr, text_img(r"$\dot{\Delta} = 1-\sqrt{1-v^2/c^2} \approx \frac{v^2}{2c^2} = 5.6\times10^{-18}$", 48, "light",
                          (220, 220, 220)), W / 2, 520, fade(t, 7.6, d + 0.5, 0.8, 0.3))
        blit(fr, text_img("tiny, but it never stops adding up", 36, "light", (190, 190, 190)), W / 2, 590,
             fade(t, 8.6, d + 0.5, 0.8, 0.3))
    say(fr, t, 0.4, 6.3, "Gravity alone does it too.", y=900, src="Frolov & Novikov, 1990")
    say(fr, t, 6.7, 13.4, "Every speed counts. Even 1 m/s.", y=900)
    return fr

def chart_frame(fr, t, d, prog, case="B"):
    x0, x1, y0, y1 = 300, W - 520, 780, 230      # room on the right for the time-machine callout
    cv2.line(fr, (x0, y0), (x1, y0), (140, 140, 140), 2, cv2.LINE_AA)
    cv2.line(fr, (x0, y0), (x0, y1), (140, 140, 140), 2, cv2.LINE_AA)
    tt = np.linspace(0, P.t_star * 1.04, 700)
    if case == "A":     # steady drift away at 0.6c: lag grows at (1 - 1/gamma), distance at beta
        dl = (1 - np.sqrt(1 - P.beta**2)) * tt; dd = P.beta * tt
    else:
        dl = P.Delta(tt); dd = P.xB(tt) / P.c
    ymax = max(dd.max(), dl.max()) * 1.1
    X = x0 + (x1 - x0) * tt / tt[-1]
    n = max(2, int(prog * len(tt)))
    Yd = y0 - (y0 - y1) * dl / ymax; Yb = y0 - (y0 - y1) * dd / ymax
    poly = np.r_[np.c_[X[:n], Yb[:n]], np.c_[X[:n][::-1], np.maximum(Yd, Yb)[:n][::-1]]].astype(np.int32)
    ov = fr.copy(); cv2.fillPoly(ov, [poly], (60, 70, 20)); fr[:] = cv2.addWeighted(fr, 0.6, ov, 0.4, 0)
    cv2.polylines(fr, [np.c_[X[:n], Yb[:n]].astype(np.int32)], False, TEAL, 4, cv2.LINE_AA)
    cv2.polylines(fr, [np.c_[X[:n], Yd[:n]].astype(np.int32)], False, PURPLE, 4, cv2.LINE_AA)
    ts = P.t_star / tt[-1]
    e = sstep((prog - ts) / 0.025) if case == "B" else 0.0    # 0 before the loop opens, 1 just after
    keep = 1 - 0.85 * e                                        # side labels step back when the loop opens
    km = int(np.argmin(np.abs(tt - (P.T_mid if case == "B" else 0.62 * tt[-1])))); kp = int(np.argmin(np.abs(tt - 0.55 * P.t_star)))
    blit(fr, text_img(r"trip back the long way   $D/c$", 40, "light", (120, 200, 90)), X[km], Yb[km] - 45,
         sstep((prog - tt[km] / tt[-1]) * 8) * keep)
    blit(fr, text_img(r"jump back through the wormhole   $\Delta$", 40, "light", (230, 150, 160)), X[kp] + 60, Yd[kp] + 85,
         sstep((prog - tt[kp] / tt[-1]) * 8) * keep)
    kb = int(np.argmin(np.abs(tt - 0.55 * P.T_mid)))
    blit(fr, text_img("the buffer", 44, "xlight", (200, 220, 140)), X[kb] + 40, (Yb[kb] + Yd[kb]) / 2 - 10,
         sstep((prog - tt[kb] / tt[-1]) * 6) * keep)
    if case == "B" and 0.66 < prog < ts:                     # a live gauge: the buffer shrinking toward zero
        kh = n - 1; gx = int(X[kh]); ya_, yb_ = int(Yb[kh]), int(Yd[kh])
        if yb_ - ya_ > 14:
            cv2.line(fr, (gx, ya_ + 4), (gx, yb_ - 4), (200, 220, 140), 2, cv2.LINE_AA)
            arrow_head(fr, (gx, yb_), (gx, ya_ + 4), 9, (200, 220, 140), 2); arrow_head(fr, (gx, ya_), (gx, yb_ - 4), 9, (200, 220, 140), 2)
        blit(fr, text_img("buffer shrinking", 30, "light", (200, 220, 140)), gx - 120, (ya_ + yb_) / 2, sstep((prog - 0.66) * 12))
    if case == "B" and prog >= ts:
        xs = int(x0 + (x1 - x0) * ts); ys = int(y0 - (y0 - y1) * float(P.Delta(P.t_star)) / ymax)
        ov = fr.copy(); cv2.rectangle(ov, (xs, y1 - 10), (x1 + 14, y0), (40, 40, 150), -1)      # beyond: time machine
        fr[:] = cv2.addWeighted(fr, 1 - 0.32 * e, ov, 0.32 * e, 0)
        for yy_ in range(y1 - 10, y0, 18):
            cv2.line(fr, (xs, yy_), (xs, min(yy_ + 9, y0)), (130, 130, 255), 2, cv2.LINE_AA)
        blit(fr, text_img("chronology horizon", 28, "light", (170, 170, 255), track=2), xs, y0 + 34, e)
        tl = (prog - ts) * 9.5                                  # ripple rings on the moment the loop opens
        for k in range(3):
            rk = 14 + 90 * ((tl * 1.6 + k / 3) % 1)
            ak = (1 - ((tl * 1.6 + k / 3) % 1)) * e
            cv2.circle(fr, (xs, ys), int(rk), tuple(int(c * ak) for c in RED), 2, cv2.LINE_AA)
        cv2.circle(fr, (xs, ys), 16, RED, 3, cv2.LINE_AA); cv2.circle(fr, (xs, ys), 9, RED, -1, cv2.LINE_AA)
        lx, ly = xs + 60, ys - 40
        cv2.line(fr, (xs + 20, ys), (lx - 8, ys), tuple(int(c * e) for c in (150, 150, 255)), 2, cv2.LINE_AA)
        blit(fr, text_img("TIME MACHINE", 50, "light", (120, 120, 255), track=6), lx, ly, e, anchor="left")
        blit(fr, text_img(r"$\Delta \geq D/c$", 52, "light", (220, 220, 255)), lx, ly + 66, e, anchor="left")
        blit(fr, text_img("the jump back now beats\nthe long way round", 28, "light", (210, 210, 230), align="left"), lx, ly + 138, e, anchor="left")

def sc_buffer(t, d):
    fr = dim(space_view(t, 1.0, 1.05, seed=37, d=d), 0.3)
    if 5.4 < t < 12.4:
        chart_frame(fr, t, d, sstep((t - 5.6) / 4.5), case="A")
        blit(fr, text_img("CASE A  \u00b7  STEADY DRIFT AWAY", 38, "light", (220, 220, 220), track=6), W / 2, 150, fade(t, 5.6, 12.4))
    elif t >= 12.4:
        prog = sstep((t - 12.6) / 8.0)
        chart_frame(fr, t, d, prog, case="B")
        tf = t - (12.6 + 7.1)                                     # brief flash as the loop opens
        if 0 < tf < 0.35:
            fr[:] = cv2.addWeighted(fr, 1.0, np.full_like(fr, 255), 0.22 * (1 - tf / 0.35), 0)
        blit(fr, text_img("CASE B  \u00b7  OUT AND BACK", 38, "light", (220, 220, 220), track=6), W / 2, 150, fade(t, 12.6, d + 1))
    say(fr, t, 0.4, 5.3, "So is any motion a time machine?", y=H / 2 - 20, size=62, weight="xlight")
    say(fr, t, 5.7, 12.2, "Drift away: the distance always wins.", y=920, src=r"$\Delta\,/\,(D/c) \approx v/2c = 1.7\times10^{-9}$ at 1 m/s. No loop, ever.")
    say(fr, t, 12.6, 19.0, "Turn back: the distance resets, the lag stays.", y=920, src="every cycle ratchets the lag up")
    say(fr, t, 19.3, 27.2, "Speed steals time. Turning back keeps it.\nStaying close makes it a loop.", y=910)
    blit(fr, text_img(r"$t_{\rm loop} \approx \dfrac{2Lc}{v^2} \approx 19$ years" + "\n" + "for a 1 m/s wobble, 1 m apart", 42, "light", (255, 230, 160)), 640, 330,
         fade(t, 19.3, d + 1))
    return fr

def sc_pileup(t, d):
    fr = dim(space_view(t, 1.06, 1.0, seed=41, hue="red", d=d), 0.4)
    layer = np.zeros_like(fr)
    cx, cy = W // 2, 470
    A, B = (cx - 420, cy), (cx + 420, cy)
    for p, col in ((A, TEAL), (B, CORAL)):
        cv2.circle(layer, p, 70, col, 2, cv2.LINE_AA)
    th = np.linspace(0, 2 * np.pi, 400)
    loop = np.c_[cx + 420 * np.cos(th), cy + 190 * np.sin(th)].astype(np.int32)
    cv2.polylines(layer, [loop], True, (80, 80, 80), 1, cv2.LINE_AA)
    laps = t * 0.9
    n = int(laps) + 1
    for k in range(min(n, 14)):
        ph = (laps - k * 0.07) % 1.0
        a = ph * 2 * np.pi
        e = 1.0 + k
        col = (int(min(255, 60 + 25 * e)), int(min(255, 40 + 18 * e)), int(max(40, 255 - 18 * e)))
        p = (int(cx + 420 * math.cos(a)), int(cy + 190 * math.sin(a)))
        cv2.circle(layer, p, int(5 + 1.2 * e), col, -1, cv2.LINE_AA)
    glow_add(fr, layer, 1.0 + 0.1 * min(n, 14))
    E = 10 ** min(40, 2.6 * laps)
    blit(fr, text_img(rf"energy $\times\,10^{{{int(math.log10(E))}}}$   (illustration)", 46, "xlight", (255, 255, 255)), W / 2, 760,
         sstep((t - 2) / 1.0))
    say(fr, t, 0.5, 7.4, "At the edge, something happens.", y=900, size=58, weight="xlight")
    say(fr, t, 7.8, 15.4, "Light meets itself, again and again.", y=900, src="energy piles up every lap  \u00b7  Hawking's mechanism, illustrated")
    return fr

def quote_card(fr, t, t0, t1, q, who, y=H / 2):
    a = fade(t, t0, t1, 1.0, 0.8)
    if a <= 0: return
    blit(fr, text_img("“" + q + "”", 54, "xlight", (255, 255, 255), maxw=1500, lh=1.35), W / 2, y - 30, a)
    blit(fr, text_img(who, 32, "light", (200, 200, 200), track=4), W / 2, y + 110, a)

def sc_quotes(t, d):
    fr = dim(space_view(t, 1.0, 1.1, (0, 0), (-0.1, 0.05), seed=43, d=d), 0.55)
    blit(fr, text_img("Stephen Hawking imagined a 'Chronology Protection Agency' that...", 36, "light", (190, 190, 190)),
         W / 2, H / 2 - 150, fade(t, 0.4, 7.2))
    quote_card(fr, t, 0.8, 7.2, "...makes the universe safe for historians.", "STEPHEN HAWKING, 1992")
    quote_card(fr, t, 7.6, 15.3, "...we have not been invaded by hordes of tourists from the future.",
               "STEPHEN HAWKING, 1991 LECTURE")
    return fr

def sc_quotes2(t, d):
    fr = dim(space_view(t, 1.0, 1.12, seed=47, hue="teal", d=d), 0.55)
    quote_card(fr, t, 0.5, 7.4, "Why does nature abhor a time machine?", "MATT VISSER, 2002")
    say(fr, t, 7.8, 15.4, "Every road to the past hits a wall.", y=H / 2, size=58, weight="xlight", src="\u201cdefense in depth\u201d  \u00b7  Matt Visser, 1992")
    return fr

def sc_question(t, d):
    fr = dim(space_view(t, 1.0, 1.3, seed=53, d=d), 0.35 + 0.3 * sstep((t - 10) / 5))
    say(fr, t, 0.4, 6.8, "So what is the wall?", y=H / 2, size=66, weight="xlight")
    say(fr, t, 7.1, 11.6, "A hypothesis.", y=H / 2, size=58, weight="xlight")
    a = fade(t, 11.8, d + 1.0, 0.6, 0.3)
    blit(fr, text_img("NICOLAS'S HYPOTHESIS", 96, "thin", (255, 255, 255), track=20), W / 2, H / 2, a)
    blit(fr, text_img("wormholes resist time travel", 40, "xlight", (220, 220, 220), track=8), W / 2, H / 2 + 100, a)
    return fr

def welded(t, kind, v, cam, alpha=1.0, gold=None, top_view=False, boost_B=None):
    import diagram as D
    st = D.state(kind, v)
    if boost_B is not None and kind == "trip":
        st, K = vis_masses(st, boost_B=boost_B)
    else:
        K = D.exaggeration(st)
    sheet, tube, Z, cl = two_mouth_lines(st, K)
    return st, K, sheet, tube, Z, cl

def sc_hyp(t, d):
    fr = dim(space_view(t, 1.0, 1.1, seed=59, d=d), 0.4)
    import diagram as D
    grow = 0.5 * sstep((t - 3.0) / 3.0) + 1.6 * sstep((t - 10.4) / 3.6)   # item 2, then the E = mc^2 hunch
    st, K, sheet, tube, Z, cl = welded(t, "trip", 130.0, None, boost_B=grow)
    layer = np.zeros_like(fr)
    ang = -1.25 + 0.02 * t
    mid = 0.5 * (st["xA"] + st["xB"])
    cam = Cam((mid + 25 * math.cos(ang), 25 * math.sin(ang), 14), (mid + 1.0, 0, -3.2), 46)
    al = 0.38 + 0.2 * sstep((t - 9.0) / 1.5)
    draw_lines(layer, sheet, cam, MAGENTA, 1, al); draw_lines(layer, tube, cam, CYAN, 1, al)
    glow_add(fr, layer, 0.6 + 0.4 * kick(T_DROP2 + t))
    a_b = fade(t, 3.2, d + 1, 0.8, 0.4)
    zr = float(D.height(np.array(st["xB"]), np.array(D.B0 * 1.6), st, K))
    label3d(fr, cam, (st["xB"], -D.B0 * 1.6, zr), f"ENTRANCE MOUTH   mass \u00d7{1 + grow:.1f}", -40, 70, a_b, 26, (255, 236, 170))
    exag_note(fr, a_b, "mass growth exaggerated so you can see it")
    items = ["1  \u00b7  A wobble at ANY speed builds a time machine,\n     so the defense must work at every speed.",
             "2  \u00b7  The wormhole's mass responds: what goes through\n     moves its mass, and mass sets each mouth's clock.",
             "3  \u00b7  It scales its mass or dies before a loop forms:\n     the entrance mouth becomes a black hole."]
    blit(fr, text_img("SPECULATION  \u00b7  related to Hawking's chronology protection, but a different mechanism", 30,
                      "light", (190, 190, 190), track=3), W / 2, 200, fade(t, 0.3, d + 1))
    for k, it in enumerate(items):
        a = fade(t, 0.3 + k * 2.7, 9.0, 0.8, 0.5)
        blit(fr, text_img(it, 44, "light", (240, 240, 240), maxw=1800, align="left"), 180, 340 + k * 170, a, anchor="left")
    a = fade(t, 9.2, d + 1.0, 0.9, 0.4)                       # the hunt behind item 3
    if a > 0:
        blit(fr, text_img(r"$E = mc^2$", 150, "light", (255, 236, 170)), W / 2, 420, a)
        blit(fr, text_img("A hunch: if the loop is forbidden, its energy has to go somewhere.", 42, "light", (240, 240, 240)),
             W / 2, 610, a)
        blit(fr, text_img(r"Energy has mass, $m = E/c^2$, so the mouth grows instead.", 42, "light", (240, 240, 240)),
             W / 2, 680, fade(t, 10.6, d + 1.0, 0.9, 0.4))
        blit(fr, text_img("a simplification to build intuition, not a derivation", 28, "light", (175, 175, 175), track=2),
             W / 2, 760, fade(t, 11.4, d + 1.0, 0.9, 0.4))
    return fr

def welded_scene(t, d, tsim, focus=(7, 0, -2.5), dist=24, ang0=-1.25, angv=0.02, elev=13, fov=42, show_gold=True,
                 kind="trip", labels=False):
    import diagram as D
    st0 = D.state(kind, tsim)
    st, K = vis_masses(st0) if kind == "trip" else (st0, D.exaggeration(st0))   # visible mass shift (noted)
    sheet, tube, Z, cl = two_mouth_lines(st, K)
    fr = dim(space_view(t, 1.0, 1.08, seed=61, d=d), 0.35)
    layer = np.zeros_like(fr)
    ang = ang0 + angv * t
    cam = Cam((focus[0] + dist * math.cos(ang), focus[1] + dist * math.sin(ang), elev), focus, fov)
    draw_lines(layer, sheet, cam, MAGENTA, 1, 0.75); draw_lines(layer, tube, cam, CYAN, 1, 0.75)
    if st["hole"]:
        th = np.linspace(0, 2 * np.pi, 90)
        draw_lines(layer, [np.c_[st["xB"] + D.B0 * np.cos(th), D.B0 * np.sin(th), np.full_like(th, Z[-1].mean())]], cam, RED, 3, 1.0)
    if show_gold:
        for xb, name in st["balls"]:
            zb = float(D.height(np.array(xb), np.array(0.0), st, K)) + 0.13
            dot(layer, cam, (xb, 0, zb), 0.13, GOLD, 4)
        if st["trail"]:
            rho = np.linspace(D.RF, D.B0, 16)
            downB = np.c_[st["xB"] - rho, 0 * rho, D.height(st["xB"] - rho, 0 * rho, st, K)]
            upA = np.c_[st["xA"] - rho[::-1], 0 * rho, D.height(st["xA"] - rho[::-1], 0 * rho, st, K)]
            route = np.vstack([downB, cl[::-1], upA])
            draw_lines(layer, [route], cam, GOLD, 2, 1.0 if st["trail"] == "done" else 0.45)
    glow_add(fr, layer, 0.7 + 0.5 * kick(t + T_DROP2))
    if labels:
        al = fade(t, 0.8, d + 1, 0.8, 0.4)
        for xm, nm in ((st["xA"], "MOUTH A"), (st["xB"], "MOUTH B")):
            zr = float(D.height(np.array(xm), np.array(D.B0 * 1.6), st, K))
            label3d(fr, cam, (xm, D.B0 * 1.6, zr), nm, 30, -70, al, 28, (240, 240, 240))
        if len(cl) > 4:
            pm = cl[len(cl) // 2]
            label3d(fr, cam, pm, "the tunnel through the wormhole", 40, 96, al, 28, (235, 250, 255))
    return fr, st, cam

def mass_bars(fr, MA, MB, a):
    if a <= 0: return
    for k, (lab, m, col) in enumerate((("mouth A", MA, TEAL), ("mouth B", MB, CORAL))):
        y = 340 + 62 * k
        w = int(380 * (m - 980) / 40)
        ov = fr.copy(); cv2.rectangle(ov, (1430, y - 16), (1430 + w, y + 16), col, -1)
        fr[:] = cv2.addWeighted(fr, 1 - 0.8 * a, ov, 0.8 * a, 0)
        blit(fr, text_img(f"{lab}  {m:7.2f} kg", 38, "light", (240, 240, 240)), 1200, y, a)

def sc_gold(t, d):
    tsim = lerp(112.0, 146.0, sstep(t / d))
    fr, st, cam = welded_scene(t, d, tsim, labels=True)
    import diagram as D
    st_real = D.state("trip", tsim)
    mass_bars(fr, st_real["MA"], st_real["MB"], fade(t, 7.6, d + 1))
    exag_note(fr, fade(t, 7.6, d + 1), f"well depths: mass shift drawn about {MASS_X}\u00d7 larger so you can see it", y=446)
    say(fr, t, 0.4, 7.4, "Send 10 kg of gold through.", y=120, size=54)
    if P.tx1 <= tsim < P.te1:
        say(fr, t, 7.7, d - 0.2, "In A's frame, it comes out before it goes in.", y=120, size=52,
            src="27.6 s early  \u00b7  for a while, two copies exist")
    elif tsim >= P.te1:
        say(fr, t, 7.7, d - 0.2, r"mouth A $-10.11$ kg     mouth B $+10.11$ kg", y=120, size=52, src="the mass moves with the gold; the total never changes")
    return fr

def arrow_head(img, p_from, p_to, length, color, thick):
    """Two 45-degree strokes at p_to, like cv2.arrowedLine's tip but any length (OpenCV 5.1 caps tipLength at 1)."""
    p_to = np.asarray(p_to, float); v = p_to - np.asarray(p_from, float); v /= max(np.hypot(*v), 1e-9)
    for s_ in (1, -1):
        c, sn = math.cos(s_ * math.pi / 4), math.sin(s_ * math.pi / 4)
        w = np.array([c * v[0] - sn * v[1], sn * v[0] + c * v[1]])
        q = p_to - length * w
        cv2.line(img, (int(round(p_to[0])), int(round(p_to[1]))), (int(round(q[0])), int(round(q[1]))), color, thick, cv2.LINE_AA)

MASS_X = 60          # mass changes in the wireframes are drawn 60x larger than they are, so the eye can see them

def vis_masses(st, x=MASS_X, boost_B=0.0):
    """A copy of a diagram state with mass changes exaggerated for the eye. The depth scale K is calibrated on
    the undisturbed pair, so a heavier mouth really draws deeper and a lighter one shallower."""
    import diagram as D
    sv = dict(st)
    sv["MA"] = max(P.M0 * 0.15, P.M0 + x * (st["MA"] - P.M0))
    sv["MB"] = P.M0 + x * (st["MB"] - P.M0) + boost_B * P.M0
    K = D.exaggeration(dict(st, MA=P.M0, MB=P.M0))
    return sv, K

def exag_note(fr, a, text=None, y=H - 40):
    if a > 0:
        blit(fr, text_img(text or f"mass changes drawn about {MASS_X}× larger so you can see them", 24, "light",
                          (165, 165, 165), track=2), W - 40, y, a, anchor="right")


def sc_runaway(t, d):
    fr = dim(space_view(t, 1.0, 1.1, seed=67, hue="red", d=d), 0.4)
    layer = np.zeros_like(fr)
    cx, cy, R = 600, 440, 250
    steps = ["entrance mouth\ngets heavier", "its clock\nruns slower", "bigger jump\nback in time", "more traffic\nto the past"]
    u = t * 0.62
    cyc = u % 4
    for k, s in enumerate(steps):
        a = -np.pi / 2 + k * np.pi / 2
        p = (cx + R * math.cos(a), cy + R * math.sin(a))
        on = 1.0 if int(cyc) == k else 0.45
        blit(fr, text_img(s, 40, "light", tuple(int(255 * on) for _ in range(3))), p[0], p[1], fade(t, 0.3 + 0.4 * k, d + 1))
        a2 = a + np.pi / 2
        gap = lambda j: 0.66 if j % 2 == 0 else 0.30           # wide top/bottom labels need more room
        arc = np.linspace(a + gap(k), a2 - gap(k + 1), 30)
        pts = np.c_[cx + R * np.cos(arc), cy + R * np.sin(arc)].astype(np.int32)
        cv2.polylines(layer, [pts], False, GOLD, 2, cv2.LINE_AA)
        arrow_head(layer, pts[-3], pts[-1], 2.5 * float(np.hypot(*(pts[-1] - pts[-3]))), GOLD, 2)
    # the entrance mouth itself: it grows while "gets heavier" is lit, then settles once mass is sent forward
    def grown(tt):
        uu = tt * 0.62
        return int(uu // 4) + min(uu % 4, 1.0)
    t_fwd = 3.9
    m = 1 + 0.55 * grown(min(t, t_fwd))
    if t > t_fwd:
        m *= 1 - 0.22 * sstep((t - t_fwd) / 2.4)
        m *= 1 + 0.03 * math.exp(-(t - t_fwd) / 1.2) * math.sin(9 * (t - t_fwd))
    b0, rmax = 0.9, 6.5
    rr = b0 + (rmax - b0) * np.linspace(0, 1, 20) ** 1.7
    th = np.linspace(0, 2 * np.pi, 61)
    k_m = 0.55 * m                                             # Flamm-like funnel; depth ~ sqrt(mass)
    zf = lambda r: 2 * np.sqrt(k_m * np.maximum(r - b0, 0)) - 2 * np.sqrt(k_m * (rmax - b0))
    sheet = rings_radials(rr, th, zf)
    cam = Cam((18.0, -19.5, 10.0), (0, 0, -2.9), 44)
    lay2 = np.zeros_like(fr)
    draw_lines(lay2, sheet, cam, MAGENTA, 1, 0.85)
    thr = np.linspace(0, 2 * np.pi, 90)
    draw_lines(lay2, [np.c_[b0 * np.cos(thr), b0 * np.sin(thr), zf(np.full_like(thr, b0))]], cam, GOLD, 2, 0.9, fog=0)
    M = cv2.getAffineTransform(np.float32([[0, 0], [W, 0], [0, H]]), np.float32([[640, 40], [W + 640, 40], [640, H + 40]]))
    lay2 = cv2.warpAffine(lay2, M, (W, H))                     # place the mouth on the right half
    layer = cv2.add(layer, lay2)
    glow_add(fr, layer, 0.7 + 0.5 * kick(t + T_DROP2 + 31.2))
    blit(fr, text_img("ENTRANCE MOUTH", 28, "light", (235, 235, 235), track=8), 1600, 205, fade(t, 0.4, d + 1))
    blit(fr, text_img(f"mass ×{m:.2f}", 34, "light", (255, 236, 170)), 1600, 252, fade(t, 0.4, d + 1))
    exag_note(fr, fade(t, 0.6, d + 1), "growth exaggerated: the real change is far too small to see", y=760)
    say(fr, t, 0.3, 3.7, "Each trip back makes the entrance heavier.", y=890, src="heavier mouth, slower clock: a runaway toward the edge")
    say(fr, t, 3.9, d - 0.2, "Send mass forward, and it steadies.", y=890, src="the wormhole's mass is its clock")
    return fr


# ---------------- spaghettification, close up (the strongest case)
GOLD_BGR = np.array([60, 180, 245], np.float32)

def draw_blob(acc, cx, cy, a, b, ang, color, bright=1.0):
    """Shaded ellipsoid seen side-on: semi-axis a along angle ang, b across. Composited onto float image acc."""
    ext = int(max(a, b)) + 3
    x0, y0 = int(cx) - ext, int(cy) - ext
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + 2 * ext + 1), min(H, y0 + 2 * ext + 1)
    if xa >= xb or ya >= yb or a < 0.3 or b < 0.3:
        return
    yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    ca, sa = math.cos(ang), math.sin(ang)
    u, v = (dx * ca + dy * sa) / a, (-dx * sa + dy * ca) / b
    q = u * u + v * v
    inside = q < 1
    nz = np.sqrt(np.clip(1 - q, 0, 1))
    nx, ny = u * ca - v * sa, u * sa + v * ca                  # screen-space normal (approx.)
    L = np.array([-0.45, -0.55, 0.70]); L /= np.linalg.norm(L)
    lam = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    spec = lam ** 24
    col = color[None, None, :] * (0.12 + 0.88 * lam)[..., None] + 255 * 0.55 * spec[..., None]
    edge = np.clip((1 - np.sqrt(q)) * min(a, b) * 1.2, 0, 1) * inside
    al = (edge * bright)[..., None]
    acc[ya:yb, xa:xb] = acc[ya:yb, xa:xb] * (1 - al) + col * al

def draw_union(acc, blobs, color, C=None, Rh=None, bright=1.0, k=0.25):
    """One smooth body made of overlapping ellipsoids (soft union of their heights), shaded once, so lobes and necks
    blend into a single surface. Colour is redshifted per pixel near the horizon if C, Rh are given."""
    if not blobs:
        return
    xs = [c[0] for c in blobs]; ys = [c[1] for c in blobs]; ext = max(max(c[2], c[3]) for c in blobs) + 3
    xa, ya = max(0, int(min(xs) - ext)), max(0, int(min(ys) - ext))
    xb, yb = min(W, int(max(xs) + ext) + 1), min(H, int(max(ys) + ext) + 1)
    if xa >= xb or ya >= yb:
        return
    S = np.zeros((yb - ya, xb - xa), np.float32)
    for cx, cy, a, b, ang in blobs:
        e = int(max(a, b)) + 2
        x0, y0, x1, y1 = max(xa, int(cx) - e), max(ya, int(cy) - e), min(xb, int(cx) + e + 1), min(yb, int(cy) + e + 1)
        if x0 >= x1 or y0 >= y1 or a < 0.3 or b < 0.3:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        ca, sa = math.cos(ang), math.sin(ang)
        u, v = (dx * ca + dy * sa) / a, (-dx * sa + dy * ca) / b
        q = u * u + v * v
        h = b * np.sqrt(np.clip(1 - q, 0, 1))
        S[y0 - ya:y1 - ya, x0 - xa:x1 - xa] += np.where(q < 1, np.exp(k * h), 0)
    inside = S > 0
    h = np.where(inside, np.log(np.maximum(S, 1e-12)) / k, 0)
    h = np.maximum(h, 0)
    gy, gx = np.gradient(h)
    n = np.dstack([-gx, -gy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.45, -0.55, 0.70], np.float32); L /= np.linalg.norm(L)
    lam = np.clip(n @ L, 0, 1)
    col = np.broadcast_to(color, h.shape + (3,)).astype(np.float32)
    if C is not None:
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        g = np.clip((np.hypot(xx - C[0], yy - C[1]) - Rh) / (Rh * 0.55), 0, 1) ** 0.7
        red = np.array([20, 30, 150], np.float32)
        col = (col * g[..., None] + red * (1 - g[..., None])) * (0.25 + 0.75 * g[..., None])
        bright_px = (0.25 + 0.75 * g) * bright
    else:
        bright_px = np.full(h.shape, bright, np.float32)
    shade = col * (0.12 + 0.88 * lam)[..., None] + 255 * 0.55 * (lam ** 24)[..., None]
    al = (np.clip(h / 1.4, 0, 1) * inside * bright_px)[..., None]
    acc[ya:yb, xa:xb] = acc[ya:yb, xa:xb] * (1 - al) + shade * al

def _redshift(color, g):
    """g = 1 far from the horizon, 0 at it: gold -> orange -> deep red, and dimmer."""
    red = np.array([20, 30, 150], np.float32)
    c = color * g + red * (1 - g)
    return c * (0.25 + 0.75 * g)

def sc_tidal(t, d):
    """Spaghettification of the 10 kg gold ball as the entrance mouth becomes a black hole (strongest case)."""
    z = lerp(1.0, 1.06, sstep(t / d))
    fr = rt_shot("bh_plain", t, d, 1.0, 1.06, (0, 0), (0, 0))
    fr = dim(fr, 0.85)
    acc = fr.astype(np.float32)
    base = acc.copy()
    late = []                                                    # text drawn after the float pass
    C = np.array([W / 2, H / 2]); Rh = 245.0 * z                # shadow edge on screen
    dirv = np.array([0.92, 0.39]); dirv /= np.linalg.norm(dirv)  # the ball falls in from the left
    ang = math.atan2(dirv[1], dirv[0])
    t_y, t_s = 4.4, 6.2                                          # yields at 120 MPa; becomes a stream
    # distance of the leading point from the centre (screen px); slows and freezes at the horizon (seen from outside)
    def head_d(tt):
        if tt < t_y:
            return lerp(760.0, 560.0, sstep(tt / t_y) ** 0.8)
        return Rh + 2 + (560.0 - Rh) * math.exp(-((tt - t_y) / 2.6) ** 1.35)
    dh = head_d(t)
    R0 = 26.0                                                    # drawn ball radius (not to scale)
    if t < t_y:                                                  # rigid: real elastic strain is ~0.1 %
        p = C - dirv * dh
        draw_union(acc, [(p[0], p[1], R0, R0, ang)], GOLD_BGR)
        stretch_len = 30 + 70 * sstep(t / t_y)
        for sgn in (1, -1):                                      # tidal field: stretch along the fall, squeeze across
            q0 = p + sgn * dirv * (R0 + 8); q1 = p + sgn * dirv * (R0 + 8 + stretch_len)
            cv2.line(acc, tuple(q0.astype(int)), tuple(q1.astype(int)), (200, 200, 200), 2, cv2.LINE_AA)
            arrow_head(acc, q0, q1, 12, (200, 200, 200), 2)
            nrm = np.array([-dirv[1], dirv[0]])
            s0 = p + sgn * nrm * (R0 + 8 + stretch_len / 2); s1 = p + sgn * nrm * (R0 + 8)
            cv2.line(acc, tuple(s0.astype(int)), tuple(s1.astype(int)), (150, 150, 150), 2, cv2.LINE_AA)
            arrow_head(acc, s0, s1, 10, (150, 150, 150), 2)
        a_l = fade(t, 0.8, t_y, 0.5, 0.3)
        lp = p - dirv * (R0 + 40 + stretch_len)
        sp = p + np.array([-dirv[1], dirv[0]]) * (R0 + 60 + stretch_len / 2)
        late.append((text_img("stretch", 26, "light", (220, 220, 220)), lp[0] - 30, lp[1] - 10, a_l))
        late.append((text_img("squeeze", 26, "light", (180, 180, 180)), sp[0] + 20, sp[1], a_l))
    else:
        ps = sstep((t - t_y) / (t_s - t_y))                      # 0 -> 1: ductile necking (gold draws out like wire)
        if t < t_s:
            Lt = 2 * R0 * (1 + 2.2 * ps)
            mid_d = dh + Lt / 2
            pc = C - dirv * mid_d
            body = [(q[0], q[1], Lt / 4 + R0 * 0.35, R0 * (1 - 0.3 * ps), ang)
                    for q in (pc - dirv * (Lt / 4), pc + dirv * (Lt / 4))]          # two lobes pulling apart...
            body.append((pc[0], pc[1], Lt / 3, R0 * (1 - 0.72 * ps), ang))         # ...joined by a thinning neck
            draw_union(acc, body, GOLD_BGR)
        else:
            tail_d = dh + 2 * R0 * 3.2 + 300 * sstep((t - t_s) / 3.6)
            length = tail_d - dh
            vol_w = R0 * 0.62 * math.sqrt(2 * R0 * 3.2 / max(length, 1.0))   # constant volume: longer means thinner
            tear = sstep((t - t_s - 0.6) / 2.4)                  # the noodle tears into separate, still-stretching pieces
            for nb, bright in ((70, 1 - tear), (26, tear)):
                if bright <= 0.01:
                    continue
                seg = length / nb
                pieces = []
                for i in range(nb):
                    f = (i + 0.5) / nb
                    di = dh + length * f
                    wdt = max(1.0, vol_w * (0.5 + 0.6 * f))      # the end nearest the hole is pulled thinnest
                    if nb == 70:
                        a_len, w_ = max(wdt, seg * 0.68), wdt
                    else:                                         # torn pieces: still stretched, most near the hole
                        w_ = max(1.0, wdt * (0.62 + 0.25 * f))
                        a_len = max(w_ * 1.6, seg * (0.30 + 0.14 * (1 - f)))
                    pi_ = C - dirv * di
                    pieces.append((pi_[0], pi_[1], a_len, w_, ang))
                if nb == 70:
                    draw_union(acc, pieces, GOLD_BGR, C, Rh, bright, k=0.6)      # one continuous wire
                else:
                    for pc_ in pieces:                                            # separate torn pieces
                        draw_union(acc, [pc_], GOLD_BGR, C, Rh, bright)
    glow = np.clip(acc - base, 0, 255)                       # soft bloom: hot metal in the dark
    small = cv2.resize(glow, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    acc += cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.0), (W, H), interpolation=cv2.INTER_LINEAR) * 0.9
    # tidal stress gauge (log scale), top right
    lg = lambda dd: 5.2 + (8.08 - 5.2) * (760.0 - dd) / (760.0 - 560.0)   # 30 km -> 3.3 km maps onto the screen fall
    val = lg(dh) if t < t_y else 8.08 + 6.0 * sstep((t - t_y) / 4.0)
    gx0, gx1, gy = 1300, 1820, 215
    a_g = fade(t, 0.5, 9.4, 0.6, 0.6)
    if a_g > 0:
        to_x = lambda v: int(gx0 + (gx1 - gx0) * (v - 3) / (14 - 3))
        ov = acc.copy()
        cv2.line(ov, (gx0, gy), (gx1, gy), (110, 110, 110), 6, cv2.LINE_AA)
        cv2.line(ov, (gx0, gy), (min(gx1, to_x(val)), gy), tuple(int(c) for c in GOLD_BGR), 6, cv2.LINE_AA)
        xy = to_x(8.08)
        cv2.line(ov, (xy, gy - 16), (xy, gy + 16), (90, 90, 255), 2, cv2.LINE_AA)
        acc = acc * (1 - a_g) + ov * a_g
        late.append((text_img("TIDAL STRESS ON THE GOLD", 24, "light", (225, 225, 225), track=6), (gx0 + gx1) / 2, gy - 44, a_g))
        late.append((text_img("gold yields  120 MPa", 22, "light", (150, 150, 255)), xy, gy + 36, a_g))
        late.append((text_img(rf"$\sigma \approx 10^{{{min(val, 14):.0f}}}$ Pa" if val < 13.9 else "off the scale", 30,
                              "light", (255, 236, 170)), gx1 - 40, gy + 40, a_g))
    fr = np.clip(acc, 0, 255).astype(np.uint8)
    for img_, x_, y_, a_ in late:
        blit(fr, img_, x_, y_, a_)
    blit(fr, text_img("STRONGEST CASE  ·  the entrance mouth has become a black hole", 26, "light", (220, 220, 220), track=4),
         W / 2, 64, fade(t, 0.3, d, 0.6, 0.5))
    blit(fr, text_img("other outcomes: a giant black hole would swallow it whole and shred it inside  ·  "
                      "or the throat pinches off first and cuts it mid-tunnel", 22, "light", (165, 165, 165), track=1),
         W / 2, 100, fade(t, 0.6, d, 0.6, 0.5))
    exag_note(fr, fade(t, 0.6, d, 0.6, 0.5), "not to scale: a mouth that collapses at 1 m shreds 5 cm of gold about 3 km out", y=292)
    say(fr, t, 0.3, 4.3, "Tides stretch the gold along its fall and squeeze it from the sides.", y=890, size=52,
        src=r"stretch $\approx 2GM\ell/r^3$  ·  squeeze $\approx GM\ell/r^3$  ·  rigid until 120 MPa")
    say(fr, t, 4.6, 9.2, "Gold is ductile: it draws out like wire, then tears into a stream.", y=890, size=52,
        src="spaghettification: every piece keeps stretching, longer and thinner")
    say(fr, t, 9.4, d - 0.2, "Seen from outside, it slows, reddens and fades at the horizon.", y=890, size=52,
        src="its light is stretched away within nanoseconds  ·  the loop never opens")
    return fr

def sc_collapse(t, d):
    import diagram as D
    x = sstep(t / (d - 2.0))
    lt = lerp(-10, -45, x)
    st = D.state("zoom", 10 ** lt)
    K = D.exaggeration(st)
    sheet, tube, Z, cl = two_mouth_lines(st, K)
    fr = dim(space_view(t, 1.0, 1.1, seed=71, hue="red", d=d), 0.3)
    layer = np.zeros_like(fr)
    j = sstep(t / 6)
    zm = float(np.mean(Z[-1])) if len(Z) else -3.0               # keep mouth B (and the gold) mid-frame
    focus = np.array([6.0, 0, -0.5]) * (1 - j) + np.array([st["xB"] - 0.6, 0, zm + 0.6]) * j
    pos = np.array([6 - 25 * math.sin(0.85), -25 * math.cos(0.85), 13]) * (1 - j) + np.array([st["xB"] - 9.5, -12.5, zm + 8.5]) * j
    cam = Cam(pos, focus, 44)
    draw_lines(layer, sheet, cam, MAGENTA, 1, 0.8); draw_lines(layer, tube, cam, CYAN, 1, 0.8)
    if st["hole"]:
        th = np.linspace(0, 2 * np.pi, 90)
        draw_lines(layer, [np.c_[st["xB"] + D.B0 * np.cos(th), D.B0 * np.sin(th), np.full_like(th, Z[-1].mean())]], cam, RED, 3, 1.0)
    elif st["balls"]:
        xb = st["balls"][0][0]
        zb = float(D.height(np.array(xb), np.array(0.0), st, K)) + 0.13
        pre = sstep((-lt - 27.0) / 4.2)                         # tidal stretch builds as the edge nears
        p = 0.12 * pre + 0.88 * sstep((-lt - 31.18) / 3.0)      # 6.6e-32 s: the gold yields and is drawn out
        xe = st["xB"] - 0.25 * D.B0                              # drawn down the funnel toward the throat
        head, tail = xb + (xe - xb) * p, xb - 0.6 * p
        r0 = 0.13 * (1 - 0.55 * p)
        npt = 2 + int(40 * p)
        for i in range(npt):                                    # tapered strand of overlapping beads, on the surface
            f = i / max(npt - 1, 1)
            xi = tail + (head - tail) * f
            zi = float(D.height(np.array(xi), np.array(0.0), st, K)) + 0.13 * (1 - 0.5 * p)
            dot(layer, cam, (xi, 0, zi), r0 * (0.35 + 0.65 * f) if npt > 2 else r0, GOLD, 2 if f < 1 else 3)
    glow_add(fr, layer, 0.8 + 0.5 * kick(t + T_DROP2 + 46.8))
    blit(fr, text_img(rf"time left  $10^{{{lt:.0f}}}$ s", 44, "xlight", (255, 255, 255)), W - 330, 110, fade(t, 0.5, d, 0.5, 0.5))
    blit(fr, text_img("simulation  ·  vacuum pile-up strength is a model", 26, "light", (170, 170, 170)), W - 400, 160,
         fade(t, 0.5, d, 0.5, 0.5))
    mb = max(float(st["MB"]), P.M0)
    blit(fr, text_img(rf"mouth B  $\approx 10^{{{math.log10(mb):.1f}}}$ kg", 40, "xlight", (255, 236, 170)), W - 330, 210,
         fade(t, 0.5, d, 0.5, 0.5))
    blit(fr, text_img("well drawn on a log scale", 22, "light", (165, 165, 165)), W - 400, 252, fade(t, 0.5, d, 0.5, 0.5))
    say(fr, t, 0.4, 5.6, "At the edge, vacuum energy floods in. The mouth gets heavier.", y=900, src="Hawking's pile-up  \u00b7  strength modeled")
    say(fr, t, 5.9, d - 0.2, "The gold shreds. The mouth collapses into a black hole.", y=900, src=r"$6.6\times10^{-32}$ s and $2.1\times10^{-35}$ s before the loop")
    return fr

def sc_bh(t, d):
    fr = rt_shot("bh_grid", t, d, 1.0, 1.08, (0, 0), (0.05, 0.02))
    say(fr, t, 0.3, 3.7, "The time machine eats its traveler.", y=900, size=58, weight="xlight")
    say(fr, t, 3.9, d - 0.2, "The loop never opens.", y=900, size=58, weight="xlight", src="spaghettified, frozen at the horizon, redshifted away")
    return fr

def sc_mitosis(t, d):
    import diagram as D
    x = sstep(t / d)
    from types import SimpleNamespace
    st = D.state("trip", lerp(1.0, 60.0, x))
    st["balls"] = []; st["trail"] = None
    K = D.exaggeration(st)
    sheet, tube, Z, cl = two_mouth_lines(st, K)
    fr = dim(space_view(t, 1.0, 1.1, seed=73, hue="teal", d=d), 0.3)
    layer = np.zeros_like(fr)
    mid = 0.5 * (st["xA"] + st["xB"])
    cam = Cam((mid, -0.01, 26 + 4 * x), (mid, 0, -3), 50, up=(0, 1, 0))
    draw_lines(layer, sheet, cam, MAGENTA, 1, 0.85)
    glow_add(fr, layer, 0.8 + 0.5 * kick(t + T_DROP2 + 78))
    say(fr, t, 0.3, d - 0.2, "From above, it looks like a cell dividing.", y=900,
        src="mitosis: two poles, lines strung between, and the two halves stay connected")
    return fr

def sc_modern(t, d):
    fr = dim(space_view(t, 1.0, 1.08, seed=83, d=d), 0.4)
    layer = np.zeros_like(fr)
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * 2.0
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(c[i] - c[j]) > 0) == 1]
    ang = 0.5 + 0.35 * t
    cam = Cam((16 * math.cos(ang), 16 * math.sin(ang), 6.0), (0, 0, -1.3), 44)
    for ax in range(3):                       # flat, walkable faces: a faint grid on each
        o = [k for k in range(3) if k != ax]
        for sgn in (-2, 2):
            for v in np.linspace(-2, 2, 9):
                p0 = np.zeros(3); p1 = np.zeros(3)
                p0[ax] = p1[ax] = sgn; p0[o[0]] = p1[o[0]] = v; p0[o[1]] = -2; p1[o[1]] = 2
                draw_lines(layer, [np.vstack([p0, p1])], cam, CYAN, 1, 0.25)
    draw_lines(layer, [np.vstack([c[i], c[j]]) for i, j in edges], cam, GOLD, 3, 1.0)
    glow_add(fr, layer, 0.9 + 0.4 * kick(T_DROP1 + 47 + t))
    blit(fr, text_img("Visser's cube wormhole: the exotic matter sits only on the edges", 30, "light", (200, 200, 200)),
         W / 2, 815, fade(t, 0.3, d, 0.6, 0.6))
    say(fr, t, 0.4, 5.6, "Physicists keep finding loopholes.", y=900, src="Visser, Kar & Dadhich 2003  \u00b7  Butcher 2014")
    say(fr, t, 5.9, 11.4, "Quantum fields can prop a throat open.", y=900, src="Gao, Jafferis & Wall 2016  \u00b7  Maldacena & Milekhin 2021")
    return fr

def sc_hunt(t, d):
    fr = dim(space_view(t, 1.0, 1.15, (0, 0), (0.1, -0.05), seed=89, d=d), 0.45)
    layer = np.zeros_like(fr)
    if t < 3.9:
        x0, x1, y = 260, W - 260, 470
        cv2.line(layer, (x0, y), (x1, y), (130, 130, 130), 1, cv2.LINE_AA)
        evs = [(1916, "predicted", 0), (1971, "first found", 0), (2015, "first heard", -1), (2019, "first seen", 1)]
        for k, (yr, what, side) in enumerate(evs):
            a = sstep((t - 0.3 - 0.45 * k) / 0.45)
            x = int(x0 + (x1 - x0) * (yr - 1910) / 115)
            cv2.circle(layer, (x, y), 9, tuple(int(c * a) for c in GOLD), -1, cv2.LINE_AA)
            yi, wi = text_img(str(yr), 64, "thin", (255, 255, 255)), text_img(what, 30, "light", (210, 210, 210))
            off = 0 if side == 0 else side * (max(yi.shape[1], wi.shape[1]) / 2 + 14)   # close dates splay apart
            blit(fr, yi, x + off, y - 70, a)
            blit(fr, wi, x + off, y + 50, a)
        blit(fr, text_img("BLACK HOLES", 40, "xlight", (220, 220, 220), track=20), W / 2, 230, fade(t, 0.2, 3.9, 0.5, 0.4))
    elif t < 7.8:
        rng = np.random.default_rng(9)
        pts = rng.random((420, 2)) * [W - 400, 470] + [200, 260]
        scan = (t - 3.9) / 3.8 * (W - 400) + 200
        for (px, py) in pts:
            cv2.circle(layer, (int(px), int(py)), 3, (200, 200, 255) if px < scan else (90, 90, 120), -1, cv2.LINE_AA)
        cv2.line(layer, (int(scan), 240), (int(scan), 750), CYAN, 2, cv2.LINE_AA)
        blit(fr, text_img("WORMHOLES FOUND:  0", 72, "thin", (255, 255, 255), track=14), W / 2, 150, fade(t, 4.0, 7.8, 0.5, 0.4))
    else:
        cx, cy = W // 2, 440
        cv2.circle(layer, (cx, cy), 30, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(layer, (cx, cy), 30, (150, 150, 150), 1, cv2.LINE_AA)
        th = np.linspace(0, 2 * np.pi, 300)
        cv2.polylines(layer, [np.c_[cx + 330 * np.cos(th), cy + 120 * np.sin(th)].astype(np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)
        a = (t - 7.8) * 1.3
        wob = 14 * math.sin(a * 5.0)
        cv2.circle(layer, (int(cx + 330 * math.cos(a)), int(cy + 120 * math.sin(a) + wob)), 14, GOLD, -1, cv2.LINE_AA)
        blit(fr, text_img("a hidden mass on the far side of the throat tugs the star", 30, "light", (220, 220, 220)),
             cx, cy + 190, fade(t, 8.1, d + 1))
    glow_add(fr, layer, 0.8 + 0.4 * kick(T_DROP2 + 70 + t))
    say(fr, t, 0.3, 3.7, "Black holes took a century to find.", y=900, src="and they glow, flash and ring")
    say(fr, t, 4.0, 7.6, "A wormhole barely glows. We've searched: nothing yet.", y=900,
        src="50,000 quasars (Takahashi & Asada)  ·  gamma-ray bursts (Anchordoqui et al., 1999)")
    say(fr, t, 7.9, d - 0.2, "Next: watch stars circle dark companions.", y=900,
        src="pulsars at Sgr A* (Simonetti et al., 2021)  ·  Gaia BH1–BH3 to 1.5 km/s (Moiseev & Sazhina, 2026)")
    return fr

@functools.lru_cache(maxsize=1)
def _pix_grid():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return xx, yy

def wormhole_lenses(img, lenses):
    """Weak lensing by Ellis-type throats: the deflection falls as 1/b^2 (a point mass gives 1/b)."""
    xx, yy = _pix_grid()
    mx, my = xx.copy(), yy.copy()
    for cx, cy, te in lenses:
        dx, dy = xx - cx, yy - cy
        r = np.sqrt(np.maximum(dx * dx + dy * dy, 9.0))
        k = (te / r) ** 3                                      # beta = theta - theta_E^3 / theta^2 (radially)
        mx -= dx * k
        my -= dy * k
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

OUT_LENSES = [(0.66, 0.40, 30), (0.22, 0.30, 16), (0.38, 0.62, 12), (0.84, 0.66, 14), (0.52, 0.22, 10), (0.12, 0.70, 11)]

def sc_outthere(t, d):
    """Hiding in plain sight: faint lenses in a star field; the survey circles them, then we dive into one."""
    fr = space_view(t, 1.0, 1.12, (0, 0), (0.12, -0.04), seed=131, d=d)
    lz = [(x * W, y * H, te) for x, y, te in OUT_LENSES]
    fr = wormhole_lenses(fr, lz)
    for k, (cx, cy, te) in enumerate(lz):
        a = sstep((t - 0.5 - 0.55 * k) / 0.5) * (1 - sstep((t - 5.6) / 0.8))
        if a > 0:
            cv2.circle(fr, (int(cx), int(cy)), int(te * 2.4 + 18), tuple(int(c * a * 0.8) for c in CYAN), 1, cv2.LINE_AA)
            if k == 0:
                blit(fr, text_img("candidate?", 26, "light", (200, 235, 240), track=2), cx + te * 2.4 + 34, cy - 6, a, anchor="left")
    g = sstep((t - 5.4) / 2.6)                                 # dive: the crystal ball opens out of the first lens
    if g > 0:
        cx, cy, te = lz[0]
        ball = rt_shot("ellis_plain", max(0.0, t - 5.4), d - 5.4 + 1.5, 1.0, 1.06, (0, 0), (0.0, 0.0))
        R = lerp(te * 2.4, math.hypot(W, H) * 0.62, g ** 1.6)
        ccx, ccy = lerp(cx, W / 2, g), lerp(cy, H / 2, g)
        xx, yy = _pix_grid()
        m = np.clip((R - np.sqrt((xx - ccx) ** 2 + (yy - ccy) ** 2)) / max(6.0, R * 0.08), 0, 1)[..., None]
        fr = (fr.astype(np.float32) * (1 - m) + ball.astype(np.float32) * m).astype(np.uint8)
    say(fr, t, 0.3, 4.7, "Some black holes could be wormholes in disguise.", y=900,
        src="Damour & Solodukhin 2007: a wormhole can mimic a black hole  ·  Cardoso, Franzin & Pani 2016: late echoes could give it away")
    say(fr, t, 4.9, d - 0.2, "There may truly be some out there.", y=900,
        src="Dai & Stojkovic 2019: watch star S2 at our galaxy's centre for a tug from the other side")
    return fr

GIANTS = [   # (image file in giants/, name, what they gave us)
    ("newton", "Isaac Newton", "universal gravitation \u00b7 1687"),
    ("einstein", "Albert Einstein", "general relativity \u00b7 1915"),
    ("schwarzschild", "Karl Schwarzschild", "the first exact solution \u00b7 1916"),
    ("flamm", "Ludwig Flamm", "the first wormhole geometry \u00b7 1916"),
    ("rosen", "Nathan Rosen", "the Einstein\u2013Rosen bridge \u00b7 1935"),
    ("casimir", "Hendrik Casimir", "negative vacuum energy \u00b7 1948"),
    ("wheeler", "John A. Wheeler", "named the wormhole \u00b7 1957"),
    ("sagan", "Carl Sagan", "asked the question \u00b7 1985"),
    ("thorne", "Kip Thorne", "traversable wormholes \u00b7 1988"),
    ("hawking", "Stephen Hawking", "chronology protection \u00b7 1992"),
]

@functools.lru_cache(maxsize=32)
def giant_img(key, target_h=840):
    """Load giants/<key>.png/.jpg/.webp. Uses alpha if present; a portrait on black (e.g. a JPEG) is keyed by brightness."""
    fn = next((os.path.join(HERE, "giants", key + e) for e in (".png", ".jpg", ".jpeg", ".webp", ".PNG", ".JPG", ".JPEG")
               if os.path.exists(os.path.join(HERE, "giants", key + e))), None)
    if fn is None:
        return None
    im = cv2.imdecode(np.fromfile(fn, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 3:
        lum = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        alpha = np.clip((lum - 8) / 40.0, 0, 1) * 255
        im = np.dstack([im, alpha.astype(np.uint8)])
    s_ = target_h / im.shape[0]
    im = cv2.resize(im, (int(im.shape[1] * s_), target_h), interpolation=cv2.INTER_AREA)
    a = im[..., 3].astype(np.float32) / 255                       # cyan rim glow from the silhouette
    glow = cv2.GaussianBlur(a, (0, 0), 18)
    out = np.zeros((target_h, im.shape[1], 4), np.float32)
    out[..., :3] = im[..., :3].astype(np.float32) * a[..., None] + np.array(CYAN, np.float32) * (glow * (1 - a))[..., None] * 0.55
    out[..., 3] = np.maximum(a, glow * 0.55) * 255
    rgb = out[..., :3] / np.maximum(out[..., 3:4] / 255, 1e-3)
    return np.dstack([np.clip(rgb, 0, 255), out[..., 3]]).astype(np.uint8)

def sc_giants(fr, t, d):
    """'We stand on the shoulders of giants': portraits flash on the beat until the track ends."""
    intro = 6 * BEAT
    say(fr, t, 0.0, intro + 0.1, "Remember: we stand on the shoulders of giants.", y=H / 2, size=60, weight="xlight",
        src="after Isaac Newton, 1675")
    k = int((t - intro) // (2 * BEAT))
    if t >= intro and k < len(GIANTS):
        key, name, what = GIANTS[k]
        tl = (t - intro) - k * 2 * BEAT
        img = giant_img(key)
        if img is not None:
            z = 1.0 + 0.05 * tl / (2 * BEAT)
            im2 = cv2.resize(img, (int(img.shape[1] * z), int(img.shape[0] * z)), interpolation=cv2.INTER_LINEAR)
            blit(fr, im2, W * 0.34, H / 2 + 20, 1.0)
            tx = W * 0.70
        else:
            tx = W / 2
        nm = text_img(name.upper(), 64 if img is not None else 76, "thin", (255, 255, 255), track=12, maxw=1800)
        blit(fr, nm, tx, H / 2 - 30, 1.0)
        blit(fr, text_img(what, 36, "light", (215, 215, 215)), tx, H / 2 - 30 + nm.shape[0] / 2 + 34, 1.0)
        flash = math.exp(-tl / 0.06)                                 # white flash on every cut
        if flash > 0.02:
            fr[:] = cv2.addWeighted(fr, 1.0, np.full_like(fr, 255), 0.55 * flash, 0)
    elif t >= intro:
        a = sstep((t - (intro + len(GIANTS) * 2 * BEAT)) / 0.4)
        n = len(GIANTS)
        for i, (key, name, what) in enumerate(GIANTS):                # final constellation of everyone
            img = giant_img(key, 260)
            x = W * (i + 0.5) / n; y = H / 2 - 40 + (60 if i % 2 else -60)
            if img is not None:
                blit(fr, img, x, y, a * 0.9)
            blit(fr, text_img(name.split()[-1].upper(), 22, "light", (200, 200, 200), track=4), x, y + 170, a)
        blit(fr, text_img("Thank you.", 64, "xlight", (255, 255, 255)), W / 2, H - 170, a)

def sc_finale(t, d):
    fr = space_view(t, 1.0, 1.2, (0, 0), (0, -0.1), seed=79, d=d)
    fr = dim(fr, 0.7)
    say(fr, t, 0.2, 3.4, "Wormholes exist on paper.", y=H / 2, size=62, weight="xlight")
    say(fr, t, 3.6, 6.8, "I want to believe they exist.", y=H / 2, size=62, weight="xlight")
    tg = 7 * BAR                                                       # the giants start on a downbeat
    a_t = fade(t, 7.0, tg - 0.15, 1.0, 0.5)
    blit(fr, text_img("THE TRUTH IS OUT THERE", 92, "thin", (255, 255, 255), track=22, maxw=1880), W / 2, H / 2 - 40, a_t)
    blit(fr, text_img("WORMHOLES", 40, "xlight", (220, 220, 220), track=30), W / 2, H / 2 + 70, fade(t, 7.8, tg - 0.15, 1.0, 0.5))
    if t >= tg - 0.1:
        fr[:] = dim(fr, 0.6)
        sc_giants(fr, t - tg, d - tg)
    return fr

TECH_CREDITS = [
    ("h", "TECHNICAL CREDITS"),
    ("s", "Concept, hypothesis and direction: Nicolas"),
    ("g", ""),
    ("h2", "GEOMETRY"),
    ("eq", "Ellis wormhole  (throat radius b₀ = 1 m)", r"$ds^2 = -c^2dt^2 + dl^2 + (b_0^2 + l^2)\,d\Omega^2$"),
    ("eq", "Schwarzschild black hole", r"$ds^2 = -\left(1-\dfrac{r_s}{r}\right)c^2dt^2 + \dfrac{dr^2}{1-r_s/r} + r^2d\Omega^2,\qquad r_s = \dfrac{2GM}{c^2}$"),
    ("eq", "Embedding diagrams", r"$z_{\rm Flamm} = 2\sqrt{r_s(r-r_s)}\qquad\qquad z_{\rm Ellis} = b_0\,\mathrm{arccosh}(r/b_0)$"),
    ("eq", "Two-mouth space: one welded mesh in bipolar coordinates", r"$x = a\,\dfrac{\sinh\tau}{\cosh\tau-\cos\sigma},\qquad y = a\,\dfrac{\sin\sigma}{\cosh\tau-\cos\sigma}$"),
    ("h2", "LIGHT"),
    ("eq", "Null geodesics through the throat (RK4)", r"$\dfrac{d^2l}{d\lambda^2} = \dfrac{h^2\,l}{(b_0^2+l^2)^2},\qquad \dfrac{d\phi}{d\lambda} = \dfrac{h}{b_0^2+l^2}$"),
    ("eq", "Null geodesics around the black hole", r"$\dfrac{d^2r}{d\lambda^2} = \dfrac{h^2}{r^3}\left(1-\dfrac{3r_s}{2r}\right)$"),
    ("eq", "Aberration and Doppler shift", r"$\cos\theta' = \dfrac{\cos\theta-\beta}{1-\beta\cos\theta},\qquad D = \dfrac{1}{\gamma\,(1-\beta\cos\theta)},\qquad I \propto D^3$"),
    ("h2", "TIME"),
    ("eq", "Moving and gravitating clocks", r"$d\tau = dt\,\sqrt{1-v^2/c^2}\qquad\qquad d\tau = dt\,\sqrt{1-r_s/r}$"),
    ("eq", "Railgun: hyperbolic motion at a = 10⁷ g", r"$t = \dfrac{c}{a}\sinh\dfrac{a\tau}{c},\qquad x = \dfrac{c^2}{a}\left(\cosh\dfrac{a\tau}{c}-1\right)$"),
    ("eq", "Clock offset and the chronology horizon", r"$\Delta(t) = t-\tau_B(t),\qquad \mathrm{time\ loop\ when}\ \ \Delta \geq D/c$"),
    ("eq", "Steady drift (no loop) vs. wobble (loop)", r"$\dfrac{\Delta}{D/c} \approx \dfrac{v}{2c}\qquad\qquad t_{\rm loop} \approx \dfrac{2Lc}{v^2}$"),
    ("eq", "Relativistic velocity addition", r"$w = \dfrac{u+v}{1+uv/c^2} = 0.974\,c$"),
    ("h2", "MASS"),
    ("eq", "Bookkeeping: each side's ADM mass is conserved", r"$M_A \rightarrow M_A - m,\qquad M_B \rightarrow M_B + m,\qquad m = 10.11\ \mathrm{kg}$"),
    ("eq", "Clock feedback from a mouth's mass", r"$\delta\dot{\tau} \approx \dfrac{G\,\delta M}{r\,c^2}$"),
    ("eq", "Vacuum pile-up near the horizon (model, Kim–Thorne-type)", r"$\rho \approx \dfrac{\hbar c}{D\,(c\tau)^3},\qquad \mathrm{collapse\ when}\ \ \dfrac{2GM}{r c^2} = 1$"),
    ("eq", "Tidal stress on the gold", r"$\sigma \approx \rho_{\rm Au}\,\dfrac{2GM}{d^3}\,R^2\ >\ 120\ \mathrm{MPa}$"),
    ("h2", "TECHNOLOGY"),
    ("t", "Python  ·  NumPy  ·  SciPy  ·  PyTorch (CUDA)  ·  OpenCV  ·  PyVista / VTK  ·  Matplotlib mathtext  ·  Pillow  ·  FFmpeg / x264"),
    ("t", "Custom geodesic ray tracer  ·  wireframe projector  ·  beat sync from the song (FFT kick envelope, 123 BPM)"),
    ("t", "Typefaces: Inter (SIL Open Font License)  ·  Computer Modern (math)"),
    ("h2", "REFERENCES"),
    ("t", "Flamm 1916  ·  Einstein & Rosen 1935  ·  Fuller & Wheeler 1962  ·  Ellis 1973  ·  Morris & Thorne 1988"),
    ("t", "Morris, Thorne & Yurtsever 1988  ·  Frolov & Novikov 1990  ·  Kim & Thorne 1991  ·  Hawking 1992  ·  Visser 1992, 1995, 2002"),
    ("t", "Visser, Kar & Dadhich 2003  ·  Butcher 2014  ·  James, von Tunzelmann, Franklin & Thorne 2015"),
    ("t", "Gao, Jafferis & Wall 2016  ·  Maldacena & Milekhin 2021  ·  Takahashi & Asada 2013  ·  Anchordoqui et al. 1999"),
    ("t", "Simonetti et al. 2021  ·  Moiseev & Sazhina 2026  ·  Damour & Solodukhin 2007  ·  Cardoso, Franzin & Pani 2016"),
    ("t", "Dai & Stojkovic 2019  ·  Gabriel's horn: Torricelli, 17th century"),
    ("g", ""),
    ("h2", "MUSIC"),
    ("t", "Zonderling, “Sonderling” (Original Mix)"),
    ("g", ""),
    ("s", "Wormholes exist on paper. The truth is out there."),
]

@functools.lru_cache(maxsize=1)
def credits_strip():
    parts = []
    for item in TECH_CREDITS:
        kind = item[0]
        if kind == "h": parts.append(text_img(item[1], 66, "thin", (255, 255, 255), track=18))
        elif kind == "h2":
            parts.append(np.zeros((56, 10, 4), np.uint8))
            parts.append(text_img(item[1], 30, "reg", (242, 194, 48), track=12))
            parts.append(np.zeros((12, 10, 4), np.uint8))
        elif kind == "s": parts.append(text_img(item[1], 36, "light", (225, 225, 225)))
        elif kind == "g": parts.append(np.zeros((50, 10, 4), np.uint8))
        elif kind == "eq":
            parts.append(text_img(item[1], 24, "reg", (165, 165, 165), track=1))
            parts.append(text_img(item[2], 44, "light", (250, 250, 250)))
            parts.append(np.zeros((22, 10, 4), np.uint8))
        else:
            parts.append(text_img(item[1], 28, "light", (210, 210, 210), maxw=1750))
    wmax = max(p.shape[1] for p in parts)
    hsum = sum(p.shape[0] + 6 for p in parts)
    strip = np.zeros((hsum, wmax, 4), np.uint8); y = 0
    for p in parts:
        x = (wmax - p.shape[1]) // 2
        strip[y:y + p.shape[0], x:x + p.shape[1]] = p; y += p.shape[0] + 6
    return strip

def sc_credits(t, d):
    fr = dim(space_view(t, 1.0, 1.05, seed=97, d=d), 0.35 * sstep(t / 1.5))
    strip = credits_strip()
    travel = strip.shape[0] + H * 0.35
    y = H + strip.shape[0] / 2 - travel * (t / d) - H * 0.15
    blit(fr, strip, W / 2, y, sstep(t / 1.5) * sstep((d - t) / 1.0))
    return fr

def bars(n):
    return n * BAR

_d1 = [(sc_rt_beauty, 8), (sc_rt_grid, 6), (sc_casimir, 8), (sc_modern, 6), (sc_foam, 6), (sc_mty, 8), (sc_anyspeed, 7),
       (sc_buffer, 14)]
_d2 = [(sc_hyp, 8), (sc_gold, 8), (sc_runaway, 4), (sc_collapse, 6), (sc_tidal, 7), (sc_hunt, 6), (sc_mitosis, 3),
       (sc_outthere, 5)]   # 47 bars: the finale stays locked to the song

def _seq(t0, items, t_end):
    out, t = [], t0
    for k, (fn, nb) in enumerate(items):
        t1 = t_end if k == len(items) - 1 else t + bars(nb)
        out.append((t, t1, fn, True)); t = t1
    return out

SCENES = [
    (0.0, 15.6, sc_intro, False), (15.6, 31.2, sc_flamm, False), (31.2, 46.8, sc_er, False), (46.8, T_BREAK1, sc_wheeler, False),
    (T_BREAK1, 76.0, sc_title, True), (76.0, T_BUILD1, sc_pinch, False),
    (T_BUILD1, 107.0, sc_sagan, False), (107.0, T_DROP1, sc_exotic, False),
] + _seq(T_DROP1, _d1, T_BREAK2) + [
    (T_BREAK2, 261.0, sc_pileup, False), (261.0, T_BUILD2, sc_quotes, False),
    (T_BUILD2, 292.0, sc_quotes2, False), (292.0, T_DROP2, sc_question, False),
] + _seq(T_DROP2, _d2, T_DROP2 + bars(47)) + [
    (T_DROP2 + bars(47), SONG_LEN, sc_finale, False),
    (SONG_LEN, SONG_LEN + CREDITS_LEN, sc_credits, True),
]


# ================================================================= cold open (before the song)
def lens_warp(img, theta_e, cx=W * 0.62, cy=H * 0.46):
    """Point-mass gravitational lens applied to the starfield: beta = theta (1 - theta_E^2 / |theta|^2)."""
    if theta_e < 1:
        return img
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    r2 = np.maximum(dx * dx + dy * dy, 4.0)
    k = 1 - theta_e ** 2 / r2
    mx = (cx + dx * k).astype(np.float32); my = (cy + dy * k).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

@functools.lru_cache(maxsize=1)
def _granulation(n=512):
    rng = np.random.default_rng(42)
    tex = np.zeros((n, n), np.float32)
    for oc, amp in ((6, 1.0), (18, 0.55), (48, 0.35), (120, 0.2)):
        tex += amp * cv2.resize(rng.random((oc, oc)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    return (tex - tex.min()) / (tex.max() - tex.min())

def draw_red_dwarf(fr, cx, cy, R, t, a):
    """Proxima Centauri as a disk: limb darkening, slowly turning granulation, dark spots, soft corona. Additive."""
    if a <= 0.01:
        return
    col = np.array([60, 120, 255], np.float32) / 255           # BGR, a ~3000 K red dwarf
    if R < 2.5:                                                # still a point of light
        ext = 14
        x0, y0 = int(cx) - ext, int(cy) - ext
        yy, xx = np.mgrid[0:2 * ext + 1, 0:2 * ext + 1].astype(np.float32)
        r2 = (xx + x0 - cx) ** 2 + (yy + y0 - cy) ** 2
        I = np.exp(-r2 / (2 * 1.1 ** 2)) + 0.25 * np.exp(-r2 / (2 * 4.0 ** 2))
    else:
        ext = int(R * 3.2) + 4
        x0, y0 = int(cx) - ext, int(cy) - ext
        yy, xx = np.mgrid[0:2 * ext + 1, 0:2 * ext + 1].astype(np.float32)
        dx, dy = (xx + x0 - cx) / R, (yy + y0 - cy) / R
        r = np.sqrt(dx * dx + dy * dy)
        inside = r < 1
        mu = np.sqrt(np.clip(1 - r * r, 0, 1))
        g = _granulation(); n = g.shape[0]
        u = ((dx * (0.6 + 0.4 * mu) * 0.45 + 0.5 + 0.004 * t) % 1) * (n - 1)
        v = ((dy * (0.6 + 0.4 * mu) * 0.45 + 0.5) % 1) * (n - 1)
        gran = cv2.remap(g, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        spots = np.clip(1 - 2.2 * np.clip(gran - 0.78, 0, 1), 0.3, 1)
        disk = (1 - 0.7 * (1 - mu)) * (0.78 + 0.4 * gran) * spots * inside
        edge = np.clip(r - 1, 0, None)
        corona = (0.55 * np.exp(-edge / 0.06) + 0.22 * np.exp(-edge / 0.5) + 0.08 * np.exp(-edge / 1.6)) * (~inside)
        I = disk * 1.25 + corona
    h_, w_ = I.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w_), min(H, y0 + h_)
    if xa >= xb or ya >= yb:
        return
    patch = I[ya - y0:yb - y0, xa - x0:xb - x0, None] * col * 255 * a
    fr[ya:yb, xa:xb] = np.clip(fr[ya:yb, xa:xb].astype(np.float32) + patch, 0, 255).astype(np.uint8)

def sc_coldopen(t, d):
    fr = space_view(t, 1.0, 1.35, (0.15, 0.05), (0.28, 0.0), seed=101, d=d)
    # Proxima Centauri: a dim red point, then we fly in close enough to see it as a disk
    sx, sy = W * 0.36, H * 0.40
    a_star = sstep((t - 2.5) / 2.0) * (1 - sstep((t - 16.4) / 1.6))
    R = lerp(1.0, 150.0, sstep((t - 5.2) / 5.5) ** 1.6)
    draw_red_dwarf(fr, sx, sy, R, t, a_star)
    fr = lens_warp(fr, 160 * sstep((t - 14) / 22))
    fr = dim(fr, sstep(t / 6.0) * (1 - sstep((t - (d - 1.6)) / 1.6)))
    a_lab = fade(t, 4.6, 16.6, 0.8, 1.0)
    if a_lab > 0:
        lx = sx + max(R, 10) + 70
        cv2.line(fr, (int(sx + max(R, 6) + 14), int(sy)), (int(lx - 14), int(sy)), tuple(int(150 * a_lab) for _ in range(3)), 1, cv2.LINE_AA)
        nm = text_img("PROXIMA CENTAURI", 40, "light", (255, 255, 255), track=10)
        blit(fr, nm, lx, sy - 22, a_lab, anchor="left")
        blit(fr, text_img("red dwarf  \u00b7  4.25 light-years  \u00b7  our nearest star", 26, "light", (200, 200, 200), track=2),
             lx, sy + 26, a_lab, anchor="left")
    if 11.0 < t < 17.2:                                           # a light pulse, crawling: four years at the speed of light
        p0, p1 = np.array([-40.0, H * 0.78]), np.array([sx - max(R, 6) - 10, sy + 12])
        a_p = fade(t, 11.0, 17.2, 0.6, 0.6)
        for k in range(0, 60):
            q = p0 + (p1 - p0) * k / 60
            if k % 2 == 0:
                cv2.circle(fr, (int(q[0]), int(q[1])), 1, tuple(int(110 * a_p) for _ in range(3)), -1, cv2.LINE_AA)
        q = p0 + (p1 - p0) * sstep((t - 11.0) / 30.0)
        cv2.circle(fr, (int(q[0]), int(q[1])), 5, tuple(int(255 * a_p) for _ in range(3)), -1, cv2.LINE_AA)
    say(fr, t, 4.5, 10.5, "The nearest star, Proxima Centauri, is 4.2 light-years away.", y=H / 2 + 260, size=58, weight="xlight")
    say(fr, t, 11.0, 17.0, "Even light takes more than four years to get there.", y=H / 2 + 260, size=58, weight="xlight")
    say(fr, t, 17.6, 24.0, "Unless space itself has a shortcut.", y=H / 2 + 260, size=58, weight="xlight")
    say(fr, t, 24.6, 31.4, "Einstein's equations point towards a possibility.", y=H / 2 + 260, size=58, weight="xlight",
        src="watch the stars bend around something unseen")
    say(fr, t, 32.0, 38.2, "This is the story of the wormhole.", y=H / 2 + 260, size=58, weight="xlight")
    return fr

def make_ambient(path, dur, sr=48000, seed=7):
    """Synthesize the ethereal cold-open bed: drones, a shimmering pad, solar-wind noise, sparkles, long reverb."""
    from scipy.signal import fftconvolve, butter, sosfilt
    rng = np.random.default_rng(seed)
    n = int(dur * sr); t = np.arange(n) / sr
    out = np.zeros((n, 2), np.float32)
    env_in = np.clip(t / 8.0, 0, 1) ** 2
    env_out = np.clip((dur - t) / 7.0, 0, 1)
    for f, a in ((55.0, 0.20), (82.41, 0.12), (110.0, 0.10)):          # low drones
        for det, ch in ((-0.15, 0), (0.15, 1)):
            lfo = 0.7 + 0.3 * np.sin(2 * np.pi * (0.03 + rng.random() * 0.04) * t + rng.random() * 6)
            out[:, ch] += a * lfo * np.sin(2 * np.pi * (f + det) * t + rng.random() * 6)
    for f in (220.0, 329.63, 440.0, 554.37, 659.25, 880.0):           # shimmering pad (A major add9 colour)
        for ch in (0, 1):
            amp = np.clip(np.sin(2 * np.pi * (0.02 + rng.random() * 0.05) * t + rng.random() * 6), 0, 1) ** 2
            vib = 0.6 * np.sin(2 * np.pi * (4 + rng.random()) * t)
            out[:, ch] += 0.035 * amp * np.sin(2 * np.pi * (f + vib + (ch - 0.5) * 0.8) * t)
    noise = rng.standard_normal((n, 2)).astype(np.float32)               # solar wind: swept band-passed noise
    wind = np.zeros_like(noise)
    blk = sr // 4
    for k in range(0, n, blk):
        fc = 300 + 900 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.045 * k / sr))
        sos = butter(2, [fc * 0.6, fc * 1.6], "band", fs=sr, output="sos")
        wind[k:k + blk] = sosfilt(sos, noise[k:k + blk], axis=0)
    out += 0.05 * wind * (0.6 + 0.4 * np.sin(2 * np.pi * 0.07 * t))[:, None]
    for _ in range(int(dur * 0.9)):                                      # sparkles
        t0 = rng.random() * (dur - 4); f = rng.choice([1760, 2217.5, 2637, 3520, 4434.9])
        i0 = int(t0 * sr); m = min(n - i0, int(3.5 * sr)); tt = np.arange(m) / sr
        ping = 0.05 * np.exp(-tt / 0.9) * np.sin(2 * np.pi * f * tt) * (1 - np.exp(-tt / 0.01))
        pan = rng.random()
        out[i0:i0 + m, 0] += ping * (1 - pan); out[i0:i0 + m, 1] += ping * pan
    rs = int(dur * sr) - int(7 * sr)                                     # rising swell into the drop of the song
    tt = np.clip((t - (dur - 16)) / 9.0, 0, 1)
    out += (0.06 * tt ** 3 * np.sin(2 * np.pi * (110 + 220 * tt ** 2) * t))[:, None]
    ir_len = int(6.0 * sr)                                               # long synthetic reverb
    ir = rng.standard_normal((ir_len, 2)).astype(np.float32) * np.exp(-np.arange(ir_len) / (1.8 * sr))[:, None]
    ir[:, 0] /= np.sqrt((ir[:, 0] ** 2).sum()); ir[:, 1] /= np.sqrt((ir[:, 1] ** 2).sum())
    wet = np.stack([fftconvolve(out[:, c], ir[:, c])[:n] for c in (0, 1)], 1)
    mix = (0.45 * out + 0.9 * wet) * (env_in * env_out)[:, None]
    mix /= max(1e-6, np.abs(mix).max()) / 0.5                            # peak at -6 dBFS
    pcm = (mix * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())

XF = 0.6
@functools.lru_cache(maxsize=1)
def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    v = np.clip(1.15 - 0.42 * r ** 2, 0.45, 1.0)
    return cv2.merge([v, v, v])

@functools.lru_cache(maxsize=1)
def grain_tiles():
    rng = np.random.default_rng(1)
    return [rng.normal(0, 1.6, (H, W)).astype(np.int16) for _ in range(6)]

def frame_at(t_film):
    if t_film < INTRO_LEN:
        fr = sc_coldopen(t_film, INTRO_LEN)
        fr = (fr.astype(np.float32) * vignette()).astype(np.int16) + grain_tiles()[int(t_film * FPS) % 6][..., None]
        return np.clip(fr, 0, 255).astype(np.uint8)
    t = t_film - INTRO_LEN
    fr = None
    for i, (t0, t1, fn, cut) in enumerate(SCENES):
        nxt_cut = SCENES[i + 1][3] if i + 1 < len(SCENES) else True
        a0 = t0 if cut else t0 - XF
        a1 = t1 if nxt_cut else t1 + XF
        if not (a0 <= t < a1):
            continue
        img = fn(max(0.0, t - t0), t1 - t0)
        w = 1.0
        if not cut and t < t0 + XF: w = min(w, sstep((t - (t0 - XF)) / (2 * XF)))
        if not nxt_cut and t > t1 - XF: w = min(w, 1 - sstep((t - (t1 - XF)) / (2 * XF)))
        if fr is None:
            fr = img
        else:   # crossfade: the later scene's weight w, the earlier scene's 1 - w
            fr = cv2.addWeighted(fr, 1.0 - w, img, w, 0)
    if fr is None:
        fr = np.zeros((H, W, 3), np.uint8)
    fr = (fr.astype(np.float32) * vignette()).astype(np.int16)
    fr += grain_tiles()[int(t_film * FPS) % 6][..., None]
    if SONG_LEN - 0.6 < t < SONG_LEN:
        fr = (fr * max(0.0, (SONG_LEN - t) / 0.6)).astype(np.int16)
    return np.clip(fr, 0, 255).astype(np.uint8)

# ---------------------------------------------------------------- rendering
def render_range(f0, f1, out):
    """One worker: render frames [f0, f1) into out. Writes its frame count to out.progress for the progress bar."""
    tmp = out[:-4] + ".tmp.mp4"
    prog = out[:-4] + ".progress"
    p = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "19", "-preset", "veryfast",
                          "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    t_last = 0.0
    for f in range(f0, f1):
        p.stdin.write(frame_at(f / FPS).tobytes())
        if time.time() - t_last > 0.5 or f == f1 - 1:
            t_last = time.time()
            try:
                with open(prog, "w") as fh:
                    fh.write(str(f - f0 + 1))
            except OSError:
                pass
    p.stdin.close()
    if p.wait() != 0:
        sys.exit(1)
    os.replace(tmp, out)

BAR_W = 30
def _bar(frac):
    k = int(round(BAR_W * min(max(frac, 0.0), 1.0)))
    return "[" + "#" * k + "." * (BAR_W - k) + "]"

def _status(line):
    import shutil
    w = max(40, min(110, shutil.get_terminal_size((120, 30)).columns - 3))   # never wrap, or \r can't redraw
    sys.stdout.write("\r  " + line.ljust(w)[:w]); sys.stdout.flush()

def _mmss(sec):
    sec = int(max(sec, 0)); return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"

def preflight():
    """Render a few frames of every scene before the long render, so a crash shows up in seconds, not an hour in."""
    print("Checking every scene before the long render...", flush=True)
    checks = [(2.0, "cold open"), (20.0, "cold open"), (38.0, "cold open")]
    for t0, t1, fn, _ in SCENES:
        checks += [(INTRO_LEN + t0 + fr_ * (t1 - t0), fn.__name__) for fr_ in (0.03, 0.5, 0.97)]
    for i, (t, nm) in enumerate(checks):
        _status(f"{_bar((i + 1) / len(checks))}  scene check {i + 1}/{len(checks)}  ({nm})")
        try:
            frame_at(t)
        except Exception:
            print(flush=True); traceback.print_exc()
            print(f"\nScene '{nm}' crashed at {t:.1f} s into the film. Not starting the render.", flush=True)
            sys.exit(1)
    _status(f"{_bar(1)}  all {len(SCENES) + 1} scenes OK"); print(flush=True)

def watch_render(procs, progs, sizes):
    """Single live progress bar for all workers. Returns True when every worker finished cleanly."""
    total = sum(sizes); t0 = time.time(); seen = [0] * len(procs); hist = []
    try:
        while True:
            for k, fn in enumerate(progs):
                try:
                    with open(fn) as fh:
                        seen[k] = max(seen[k], min(int(fh.read().strip() or 0), sizes[k]))
                except (OSError, ValueError):
                    pass
            now = time.time(); done = sum(seen)
            hist.append((now, list(seen)))
            while len(hist) > 2 and now - hist[0][0] > 60:
                hist.pop(0)
            codes = [pr.poll() for pr in procs]
            if any(c not in (None, 0) for c in codes):
                print(flush=True)
                for pr in procs:
                    if pr.poll() is None:
                        pr.kill()
                bad = [str(k + 1) for k, c in enumerate(codes) if c not in (None, 0)]
                print(f"Part {', '.join(bad)} crashed (error above). Stopped the render; nothing was joined.", flush=True)
                return False
            span = now - hist[0][0]
            fps = (done - sum(hist[0][1])) / span if span > 3 else 0.0
            left = None                                   # finish time = the slowest part's remaining time
            if span > 20:
                left = 0.0
                for k in range(len(procs)):
                    r = (seen[k] - hist[0][1][k]) / span
                    rem = sizes[k] - seen[k]
                    if rem > 0:
                        left = max(left, rem / r) if r > 0 else float("inf")
            eta = "estimating..." if left is None or left == float("inf") else f"~{_mmss(left)} left"
            _status(f"{_bar(done / total)} {100 * done / total:5.1f}%  {done:,}/{total:,} frames  "
                    f"{fps:4.1f} fps  {eta}  (elapsed {_mmss(now - t0)})")
            if all(c == 0 for c in codes):
                _status(f"{_bar(1)} 100.0%  {total:,}/{total:,} frames  rendered in {_mmss(now - t0)}"); print(flush=True)
                return True
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
        for pr in procs:
            if pr.poll() is None:
                pr.kill()
        sys.exit(1)

def main():
    global LIVE
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", required=True)
    ap.add_argument("--out", default="wormholes_film.mp4")
    ap.add_argument("--preview")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--workers", type=int, default=min(6, max(2, (os.cpu_count() or 8) // 4)))   # 6 on a 24-thread Ryzen 9
    ap.add_argument("--usetex", action="store_true", help="typeset math with a real LaTeX install instead of mathtext")
    ap.add_argument("--range", nargs=3, help=argparse.SUPPRESS)
    ap.add_argument("--frames", type=int, help=argparse.SUPPRESS)   # render only the first N frames (testing)
    a = ap.parse_args()
    LIVE = a.live
    if a.usetex:
        os.environ["WORMHOLE_USETEX"] = "1"
    load_song(a.song)
    if a.range:
        render_range(int(a.range[0]), int(a.range[1]), a.range[2]); return
    for nm in ("ellis_plain", "ellis_grid", "bh_grid", "bh_plain"):
        if not LIVE:
            if not os.path.exists(rt_still_path(nm)):
                print(f"Ray-tracing the {nm.replace('_', ' ')} still (one time only)...", flush=True)
            rt_still(nm)
    if a.preview:
        for ts in a.preview.split(","):
            cv2.imwrite(f"film_{float(ts):06.1f}.png", frame_at(float(ts)))
        return
    preflight()
    nf = int((INTRO_LEN + SONG_LEN + CREDITS_LEN) * FPS)
    if a.frames:
        nf = min(nf, a.frames)
    cuts = np.linspace(0, nf, a.workers + 1).astype(int)
    parts = [f"_film_part{k}.mp4" for k in range(a.workers)]
    progs = [pt[:-4] + ".progress" for pt in parts]
    for fn in progs:
        if os.path.exists(fn):
            os.remove(fn)
    print(f"Rendering {nf:,} frames in {a.workers} parallel parts (Ctrl+C to stop):", flush=True)
    base = [sys.executable, os.path.abspath(__file__), "--song", a.song] + (["--live"] if LIVE else [])
    procs = [subprocess.Popen(base + ["--range", str(cuts[k]), str(cuts[k + 1]), parts[k]]) for k in range(a.workers)]
    t_go = time.time()
    if not watch_render(procs, progs, [int(cuts[k + 1] - cuts[k]) for k in range(a.workers)]):
        sys.exit(1)
    print("Joining the parts and adding the music...", flush=True)
    with open("_film_parts.txt", "w") as f:
        for pt in parts: f.write(f"file '{pt}'\n")
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "_film_parts.txt",
                    "-c", "copy", "_film_video.mp4"], check=True)
    tmp = a.out[:-4] + ".tmp.mp4"
    amb = os.path.join(HERE, "_film_cache", "ambient_intro.wav")
    os.makedirs(os.path.dirname(amb), exist_ok=True)
    if not os.path.exists(amb):
        make_ambient(amb, INTRO_LEN + 4.0)     # tail fades out under the song's first bars
    ms = int(INTRO_LEN * 1000)
    fc = (f"[1:a]aresample=48000,adelay={ms}|{ms}[song];[2:a]aresample=48000,volume=0.9[amb];"
          f"[amb][song]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.95,apad[aout]")
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", "_film_video.mp4", "-i", a.song, "-i", amb,
                    "-filter_complex", fc, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                    "-shortest", tmp], check=True)
    final = a.out
    try:
        os.replace(tmp, final)
    except PermissionError:                     # the old film is open in a player: keep both instead of failing
        final = a.out[:-4] + time.strftime("_%H%M%S") + ".mp4"
        os.replace(tmp, final)
        print(f"{a.out} is open in another program, so the new film was saved as {final}", flush=True)
    for pt in parts + progs + ["_film_parts.txt", "_film_video.mp4"]:
        if os.path.exists(pt):
            os.remove(pt)
    print(f"Done in {_mmss(time.time() - t_go)}: {os.path.abspath(final)}", flush=True)

if __name__ == "__main__":
    main()
