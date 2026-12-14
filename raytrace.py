"""
"What you would actually see": a camera riding with mouth B, ray-traced through curved space.

Light paths are null geodesics, integrated numerically:
  * Wormhole: Ellis metric  ds^2 = -dt^2 + dl^2 + (b0^2 + l^2) dOmega^2   (b0 = 1 m throat).
    Ellis wormholes have zero mass, which matches 1,000 kg mouths (r_s ~ 1e-24 m) to 24 digits.
    Rays with impact parameter below b0 pass through the throat and see mouth A's surroundings.
    Rays that skim the throat wind around it, so you get nested rings of images.
  * After collapse: Schwarzschild metric with r_s = 1 m (black-hole shadow, photon ring).
Each light path depends only on its angle from the radial direction, so it's integrated once
per angle into a table. Every pixel then reuses its path for object hits and the final sky lookup.

Physics in the picture:
  * The throat joins equal proper times: through B you see A's surroundings at A-clock = your clock.
  * The sky outside B is aberrated and Doppler-shifted (B moves at 0.6c relative to the stars).
    Through the throat you see A's rest frame, unshifted.
  * Gold balls: sunlit (Lambert), drawn at their retarded (light-delayed) positions, Doppler
    colour/brightness ~ D^3. A ball moving away at 0.974c is ~1000x dimmer. That's real, so
    markers show where it is.
  * Infall after collapse: frozen at the horizon, redshift ~ exp(-c t / 2 r_s).
Approximations: a ball's light delay uses straight-line distance, and objects are lit by the Sun
only (no light bounced off other objects).
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import physics as P

try:
    import torch
    GPU = torch.cuda.is_available()
except Exception:
    torch, GPU = None, False

C_LIGHT = P.c
B0 = P.r
SUN = np.array([0.35, 0.75, 0.56]); SUN /= np.linalg.norm(SUN)
W_BALL = P.w_exit
G_W = 1 / np.sqrt(1 - W_BALL**2)

# ---------------- backend shim (torch CUDA or numpy) ----------------
if GPU:
    xp = torch
    def arr(a): return torch.as_tensor(np.asarray(a, np.float32), device="cuda")
    def ints(a): return a.long()
    def tonp(a): return a.detach().cpu().numpy()
else:
    xp = np
    def arr(a): return np.asarray(a, np.float32)
    def ints(a): return a.astype(np.int64)
    def tonp(a): return a

# ---------------- sky (equirectangular) ----------------
def make_sky(seed=11, W=2048, H=1024):
    rng = np.random.default_rng(seed)
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    d = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1)
    ng = np.array([0.25, -0.45, 0.86]); ng /= np.linalg.norm(ng)
    b = np.arcsin(np.clip(d @ ng, -1, 1))
    k1, k2 = rng.normal(size=(2, 3))
    mott = 0.6 + 0.4 * np.sin(d @ (4 * k1)) * np.cos(d @ (7 * k2))
    glow = 0.035 * np.exp(-(b / 0.13)**2) * mott
    tex = np.zeros((H, W, 3), np.float32)
    tex += glow[..., None] * np.array([1.0, 0.9, 0.75])
    n = 14000
    v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    mag = rng.power(2.6, n) * 6.5
    bright = 0.9 * 10**(-0.4 * (mag - 0.5))
    temp = rng.choice([(0.7, 0.8, 1.0), (1.0, 1.0, 1.0), (1.0, 0.9, 0.7), (1.0, 0.75, 0.5)], n)
    ii = ((np.pi / 2 - np.arcsin(v[:, 2])) / np.pi * H).astype(int).clip(0, H - 1)
    jj = ((np.arctan2(v[:, 1], v[:, 0]) + np.pi) / (2 * np.pi) * W).astype(int).clip(0, W - 1)
    np.add.at(tex, (ii, jj), bright[:, None] * temp)
    sd = d @ SUN
    tex += (np.where(sd > np.cos(0.0047), 60.0, 0.0) + 0.6 * np.exp(-(np.arccos(np.clip(sd, -1, 1)) / 0.02)**2))[..., None] \
        * np.array([1.0, 0.96, 0.88])
    return tex

SKY = None
def sky():
    global SKY
    if SKY is None:
        SKY = arr(make_sky())
    return SKY

def sky_lookup(n):
    """Bilinear lookup in the equirectangular sky."""
    tex = sky(); H, W = tex.shape[0], tex.shape[1]
    lat = xp.arcsin(xp.clip(n[..., 2], -1.0, 1.0)); lon = xp.arctan2(n[..., 1], n[..., 0])
    fy = xp.clip((np.pi / 2 - lat) / np.pi * H - 0.5, 0, H - 1.001)
    fx = (lon + np.pi) / (2 * np.pi) * W - 0.5
    y0 = ints(xp.floor(fy)); x0f = xp.floor(fx); x0 = ints(x0f) % W; x1 = (x0 + 1) % W
    wy = (fy - xp.floor(fy))[..., None]; wx = (fx - x0f)[..., None]
    y1 = xp.clip(y0 + 1, 0, H - 1) if not GPU else torch.clamp(y0 + 1, 0, H - 1)
    return (tex[y0, x0] * (1 - wx) + tex[y0, x1] * wx) * (1 - wy) + (tex[y1, x0] * (1 - wx) + tex[y1, x1] * wx) * wy

GRID_STEP = 10.0     # degrees between painted grid lines
def sky_grid(n, width_deg, GRID_STEP=GRID_STEP):
    """Coordinate grid painted on a celestial sphere: 1 on a line, 0 between (antialiased)."""
    lat = xp.arcsin(xp.clip(n[..., 2], -1.0, 1.0)) * (180 / np.pi)
    lon = xp.arctan2(n[..., 1], n[..., 0]) * (180 / np.pi)
    dlat = xp.abs(lat / GRID_STEP - xp.round(lat / GRID_STEP)) * GRID_STEP
    dlon = xp.abs(lon / GRID_STEP - xp.round(lon / GRID_STEP)) * GRID_STEP * xp.cos(lat * (np.pi / 180))
    d = xp.minimum(dlat, dlon)
    return xp.exp(-(d / width_deg)**2)

# ---------------- geodesic tables ----------------
def geodesic_table(rc, metric="ellis", rs=1.0, NA=2600, K=320, L_obj=30.0, R_far=400.0, steps=9000):
    """Integrate one ray per angle alpha (from the inward radial direction) starting at radius rc."""
    if metric == "ellis":
        hcrit = B0
        h_of = lambda a: rc * np.sin(a)
        start = np.sqrt(rc**2 - B0**2)
    else:
        hcrit = 1.5 * np.sqrt(3) * rs
        h_of = lambda a: rc * np.sin(a) / np.sqrt(1 - rs / rc)
        start = rc
    ac = np.arcsin(np.clip(hcrit / (h_of(np.pi / 2) / 1.0), 0, 1))
    s = np.linspace(-1, 1, NA // 2)
    a1 = np.clip(ac + np.sign(s) * np.abs(s)**5 * min(ac, np.pi - ac), 0, np.pi)
    alpha = np.unique(np.concatenate([a1, np.linspace(0, np.pi, NA // 2)]))
    h = h_of(alpha)
    q = np.full_like(alpha, start)          # l (ellis) or r (schw)
    pq = -np.cos(alpha)
    phi = np.zeros_like(alpha); lam = np.zeros_like(alpha)
    done = np.zeros(alpha.size, bool); captured = np.zeros(alpha.size, bool)
    rec_q, rec_phi, rec_lam = [q.copy()], [phi.copy()], [lam.copy()]

    def deriv(q, pq):
        if metric == "ellis":
            r2 = B0**2 + q**2
            return pq, h**2 * q / r2**2, h / r2
        r = q
        return pq, h**2 / r**3 * (1 - 1.5 * rs / r), h / r**2

    for _ in range(steps):
        r = np.sqrt(B0**2 + q**2) if metric == "ellis" else q
        ds = np.clip(0.004 * r + 0.02 * np.maximum(r - 3, 0), 0.004, 3.0)
        ds = np.where(done, 0.0, ds)
        k1 = deriv(q, pq)
        k2 = deriv(q + 0.5 * ds * k1[0], pq + 0.5 * ds * k1[1])
        k3 = deriv(q + 0.5 * ds * k2[0], pq + 0.5 * ds * k2[1])
        k4 = deriv(q + ds * k3[0], pq + ds * k3[1])
        q = q + ds / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        pq = pq + ds / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        phi = phi + ds / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        lam = lam + ds
        if metric != "ellis":
            cap = (~done) & (q < rs * 1.001)
            captured |= cap; done |= cap
        far = np.abs(q) > R_far if metric == "ellis" else q > R_far
        done |= far
        rec_q.append(q.copy()); rec_phi.append(phi.copy()); rec_lam.append(lam.copy())
        if done.all():
            break
    trapped = ~done
    RQ, RP, RL = np.array(rec_q), np.array(rec_phi), np.array(rec_lam)   # (steps, NA)
    PQ = np.zeros((alpha.size, K), np.float32); PPHI = np.zeros((alpha.size, K), np.float32)
    for i in range(alpha.size):
        qi, pi_, li = RQ[:, i], RP[:, i], RL[:, i]
        rr = np.sqrt(B0**2 + qi**2) if metric == "ellis" else qi
        inside = rr < L_obj
        last = np.argmax(~inside[1:]) + 1 if (~inside[1:]).any() else len(qi) - 1
        lt = np.linspace(0, li[last], K)
        PQ[i] = np.interp(lt, li[:last + 1], qi[:last + 1])
        PPHI[i] = np.interp(lt, li[:last + 1], pi_[:last + 1])
    rf = np.sqrt(B0**2 + q**2) if metric == "ellis" else np.maximum(q, 1e-9)
    phif = phi + h / rf                                    # remaining asymptotic bend
    side = np.sign(q) if metric == "ellis" else np.ones_like(q)
    return dict(metric=metric, rs=rs, rc=rc, alpha=alpha, PQ=PQ, PPHI=PPHI, phif=phif, side=side,
                black=(trapped | captured))

# ---------------- rendering ----------------
def doppler_tint(rgb, D):
    D = xp.clip(D, 1e-3, 1e3)
    f = xp.stack([D**-0.7, D * 0 + 1.0, D**0.7], -1)
    return rgb * f * (D**3)[..., None]

def render(table, cam_pos, target, objects, W=640, H=480, fov=95.0, beta_B=-0.6, chunk=6144, ss=1, grid=True):
    """objects: list of dict(kind='sphere'|'coil', side=+1/-1, center, radius, color, D, stretch, axis, tag)"""
    cam_pos = np.asarray(cam_pos, float); fwd = np.asarray(target, float) - cam_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    W0, H0 = W, H
    W, H = W * ss, H * ss
    tx = np.tan(np.radians(fov) / 2)
    gw = 0.9 * fov / W            # grid line width ~1 pixel
    xs = (np.arange(W) + 0.5) / W * 2 - 1; ys = 1 - (np.arange(H) + 0.5) / H * 2
    X, Y = np.meshgrid(xs * tx, ys * tx * H / W)
    dirs = fwd + X[..., None] * right + Y[..., None] * up
    dirs = (dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)).reshape(-1, 3)
    er_np = cam_pos / np.linalg.norm(cam_pos)
    AL = arr(table["alpha"]); PQ = arr(table["PQ"]); PPHI = arr(table["PPHI"])
    PHIF = arr(table["phif"]); SIDE = arr(table["side"]); BLACK = arr(table["black"].astype(np.float32))
    er = arr(er_np)
    vhat = arr([np.sign(beta_B) if beta_B != 0 else 1.0, 0, 0]); bb = abs(beta_B); gb = 1 / np.sqrt(1 - bb**2)
    sun = arr(SUN)
    out = np.zeros((dirs.shape[0], 3), np.float32); oid = np.full(dirs.shape[0], -1, np.int32)
    K = table["PQ"].shape[1]
    wdesc = arr(np.arange(K - 1, 0, -1, dtype=np.float32))
    for s0 in range(0, dirs.shape[0], chunk):
        d = arr(dirs[s0:s0 + chunk])
        ca = xp.clip(-(d * er).sum(-1), -1.0, 1.0)
        a = xp.arccos(ca); sa = xp.sqrt(xp.clip(1 - ca**2, 1e-12, 1.0))
        et = (d + ca[:, None] * er) / sa[:, None]
        k1 = xp.clip(xp.searchsorted(AL, a), 1, AL.shape[0] - 1); k0 = k1 - 1
        wgt = xp.clip((a - AL[k0]) / xp.clip(AL[k1] - AL[k0], 1e-12, None), 0.0, 1.0)
        k = xp.where(wgt < 0.5, k0, k1)                      # nearest row (for side / capture flags)
        # blend neighbouring rays (smooth edges, no angular stair-steps) unless they end on different sides
        same = (SIDE[k0] == SIDE[k1]) & (BLACK[k0] == BLACK[k1])
        wb = xp.where(same, wgt, (k == k1) * 1.0)
        q = PQ[k0] * (1 - wb)[:, None] + PQ[k1] * wb[:, None]
        ph = PPHI[k0] * (1 - wb)[:, None] + PPHI[k1] * wb[:, None]
        r = xp.sqrt(B0**2 + q**2) if table["metric"] == "ellis" else q
        pos = r[..., None] * (xp.cos(ph)[..., None] * er + xp.sin(ph)[..., None] * et[:, None, :])
        sd = (q >= 0) if table["metric"] == "ellis" else (q > -1)
        best = xp.full_like(ca, 1e9) if GPU else np.full(ca.shape, 1e9, np.float32)
        hit_obj = xp.zeros_like(ca) - 1
        hit_pt = xp.zeros_like(d)
        p0, p1 = pos[:, :-1], pos[:, 1:]
        seg_ok = (sd[:, :-1] == sd[:, 1:])
        for oi, ob in enumerate(objects):
            c = arr(ob["center"])
            sidem = (sd[:, :-1] if ob["side"] > 0 else ~sd[:, :-1]) & seg_ok
            if ob["kind"] == "sphere":
                dv = p1 - p0
                if ob.get("stretch", 1.0) != 1.0:
                    ax = arr(ob["axis"]); st = ob["stretch"]
                    def sq(v):  # map ellipsoid to sphere: shrink along axis, grow across
                        para = (v * ax).sum(-1, keepdims=True) * ax
                        return para / st + (v - para) * np.sqrt(st)
                    rel0 = sq(p0 - c); dv = sq(dv)
                else:
                    rel0 = p0 - c
                t = xp.clip(-(rel0 * dv).sum(-1) / xp.clip((dv * dv).sum(-1), 1e-12, None), 0.0, 1.0)
                cl = rel0 + t[..., None] * dv
                m = ((cl * cl).sum(-1) < ob["radius"]**2) & sidem
            else:  # railgun: evenly spaced coils (tori) around the x-axis, nearest-coil test
                n_c, x0c, dxc = ob["count"], ob["x0"], ob["dx"]
                m = None
                for tt in (0.0, 0.5, 1.0):
                    pp = p0 + tt * (p1 - p0)
                    cx = x0c + dxc * xp.clip(xp.round((pp[..., 0] - x0c) / dxc), 0, n_c - 1)
                    rho = xp.sqrt(pp[..., 1]**2 + pp[..., 2]**2)
                    mm = ((pp[..., 0] - cx)**2 + (rho - ob["radius"])**2) < ob["tube"]**2
                    m = mm if m is None else (m | mm)
                m = m & sidem
            anyh = m.any(-1)
            first = (m.float() * wdesc).argmax(-1) if GPU else (m * wdesc).argmax(-1)
            idx = first
            better = anyh & (idx.float() < best if GPU else idx < best)
            best = xp.where(better, idx.float() if GPU else idx.astype(np.float32), best)
            hit_obj = xp.where(better, hit_obj * 0 + oi, hit_obj)
            rows = xp.arange(d.shape[0], device="cuda") if GPU else np.arange(d.shape[0])
            hp = p0[rows, idx]
            hit_pt = xp.where(better[:, None], hp, hit_pt)
        # sky
        phf = PHIF[k0] * (1 - wb) + PHIF[k1] * wb; side = SIDE[k]
        n = xp.cos(phf)[:, None] * er + xp.sin(phf)[:, None] * et
        nB = n
        cth = (nB * vhat).sum(-1)
        perp = nB - cth[:, None] * vhat
        sp = xp.sqrt(xp.clip((perp * perp).sum(-1), 1e-12, None))
        cr = (cth - bb) / (1 - bb * cth); sr = sp / (gb * (1 - bb * cth))
        nrest = cr[:, None] * vhat + sr[:, None] * perp / sp[:, None]
        Dsky = 1 / (gb * (1 - bb * cth))
        col_plus = doppler_tint(sky_lookup(nrest), Dsky)
        col_minus = sky_lookup(n)
        if grid:   # painted coordinate grids (a visual aid: geometry exact, brightness not Doppler-dimmed)
            col_plus = col_plus + sky_grid(nrest, gw)[:, None] * arr([0.55, 0.10, 0.45])
            col_minus = col_minus + sky_grid(n, gw, 30.0)[:, None] * arr([0.05, 0.45, 0.55])
        col = xp.where((side > 0)[:, None], col_plus, col_minus)
        col = xp.where((BLACK[k] > 0.5)[:, None], col * 0, col)
        # objects shading
        for oi, ob in enumerate(objects):
            sel = hit_obj == oi
            if not bool(sel.any()):
                continue
            if ob["kind"] == "coil":
                cxh = ob["x0"] + ob["dx"] * xp.clip(xp.round((hit_pt[:, 0] - ob["x0"]) / ob["dx"]), 0, ob["count"] - 1)
                rr_ = xp.sqrt(hit_pt[:, 1]**2 + hit_pt[:, 2]**2) + 1e-9
                ctr = xp.stack([cxh, hit_pt[:, 1] / rr_ * ob["radius"], hit_pt[:, 2] / rr_ * ob["radius"]], -1)
                nrm = hit_pt - ctr
            else:
                nrm = hit_pt - arr(ob["center"])
            nrm = nrm / xp.sqrt(xp.clip((nrm * nrm).sum(-1, keepdims=True), 1e-12, None))
            lam = xp.clip((nrm * sun).sum(-1), 0.0, 1.0)
            base = arr(ob["color"]) * (0.03 + 0.97 * lam)[:, None]
            Dv = arr(np.float32(ob.get("D", 1.0))) * (lam * 0 + 1)
            shaded = doppler_tint(base, Dv) * ob.get("bright", 1.0)
            col = xp.where(sel[:, None], shaded, col)
        out[s0:s0 + chunk] = tonp(col); oid[s0:s0 + chunk] = tonp(hit_obj).astype(np.int32)
    lin = out.reshape(H, W, 3)
    if ss > 1:
        lin = lin.reshape(H0, ss, W0, ss, 3).mean(axis=(1, 3))
    img = 1 - np.exp(-2.2 * lin)
    img = np.clip(img, 0, 1) ** (1 / 2.2)
    return (img * 255).astype(np.uint8), oid.reshape(H, W)

# ---------------- scenario: camera beside mouth B ----------------
CAM = np.array([0.0, -4.0, 0.9])
TARGET = np.array([-1.6, 0.0, -0.1])
RC = float(np.linalg.norm(CAM))

def coils():
    return [dict(kind="coil", side=-1, center=(0, 0, 0), x0=2.4, dx=1.5, count=19, radius=1.3, tube=0.11,
                 color=(0.8, 0.45, 0.22), D=1.0, tag="rail")]

def retarded_plus(tau_cam, start_dir=np.array([-1.0, 0, 0])):
    """Ball approaching B along -x axis, reaching the throat rim (r = b0) at tau = 0 (B frame).
    Returns (position, emission time) seen at camera time tau_cam, or None if already inside."""
    def pos(tr): return start_dir * (B0 + W_BALL * C_LIGHT * (-tr))
    f = lambda tr: np.linalg.norm(pos(tr) - CAM) - C_LIGHT * (tau_cam - tr)
    hi = min(tau_cam, 0.0)
    if f(hi) < 0:
        return None, None
    lo = hi - 1e-5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return pos(0.5 * (lo + hi)), 0.5 * (lo + hi)

def doppler_plus(p):
    to_cam = CAM - p; to_cam /= np.linalg.norm(to_cam)
    return 1 / (G_W * (1 - W_BALL * to_cam[0]))

L_CAM = RC - B0 + 0.5      # light path from the throat to the camera (approx.)

def font(sz):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try: return ImageFont.truetype(name, sz)
        except Exception: pass
    return ImageFont.load_default(size=sz)

def compose(img, oid, objects, lines, title, size=(1280, 960), legend=True):
    im = Image.fromarray(img).resize(size, Image.LANCZOS)
    dr = ImageDraw.Draw(im, "RGBA"); sx, sy = size[0] / oid.shape[1], size[1] / oid.shape[0]
    from scipy import ndimage
    nmark = 0
    for oi, ob in enumerate(objects):
        if not ob.get("mark"):
            continue
        lab, n = ndimage.label(oid == oi)
        if n == 0:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        order = np.argsort(sizes)[::-1][:5]
        for rank, k in enumerate(order):
            ys, xs = np.nonzero(lab == k + 1)
            cx, cy = xs.mean() * sx, ys.mean() * sy
            rr = max(12, max(np.ptp(xs), np.ptp(ys)) * sx * 0.7 + 8)
            dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(242, 194, 48), width=2)
            if rank == 0:
                extra = f"  (+{len(order) - 1} lensed image{'s' if len(order) > 2 else ''})" if len(order) > 1 else ""
                ty = cy - 10 + 26 * nmark
                txt = ob["mark"] + extra
                tw = dr.textlength(txt, font=font(18))
                tx0 = cx + rr + 22 if cx + rr + 22 + tw < size[0] - 8 else cx - rr - 22 - tw
                dr.line([(cx + rr if tx0 > cx else cx - rr, cy), (tx0 - 4 if tx0 > cx else tx0 + tw + 4, ty + 10)],
                        fill=(242, 194, 48), width=1)
                dr.text((tx0, ty), txt, fill=(242, 194, 48), font=font(18))
                nmark += 1
    f_t, f_b = font(30), font(21)
    dr.rectangle([0, 0, size[0], 58], fill=(0, 0, 0, 150))
    dr.text((18, 12), title, fill=(255, 255, 255), font=f_t)
    if legend:
        lg = ["magenta grid: lines painted on the sky around B (you)",
              "cyan grid: lines painted on A's sky, seen THROUGH the mouth"]
        dr.rectangle([size[0] - 622, 62, size[0], 118], fill=(0, 0, 0, 150))
        for k, ln in enumerate(lg):
            dr.text((size[0] - 610, 68 + 26 * k), ln, fill=(205, 120, 205) if k == 0 else (90, 200, 220), font=font(18))
    hb = 32 * len(lines) + 20
    dr.rectangle([0, size[1] - hb, size[0], size[1]], fill=(0, 0, 0, 165))
    y = size[1] - hb + 10
    for ln in lines:
        dr.text((18, y), ln, fill=(235, 235, 235), font=f_b); y += 32
    return np.array(im.convert("RGB"))

_TAB = {}
def table(kind):
    import os, pickle
    if kind not in _TAB:
        fn = f".geodesics_{kind}_{RC:.3f}.pkl"
        if os.path.exists(fn):
            _TAB[kind] = pickle.load(open(fn, "rb"))
        else:
            _TAB[kind] = geodesic_table(RC, "ellis") if kind == "ellis" else geodesic_table(RC, "schw", rs=1.0)
            pickle.dump(_TAB[kind], open(fn, "wb"))
    return _TAB[kind]

def ball1_frame(tau_cam, W=640, H=480, doppler=True, ss=1, pan=0.0):
    """Ball 1 going through, seen by a person floating 4 m from mouth B. tau_cam: ns-scale time after entry."""
    objs = coils()
    p, tr = retarded_plus(tau_cam)
    if p is not None:
        D = doppler_plus(p) if doppler else 1.0
        objs.append(dict(kind="sphere", side=+1, center=p, radius=P.R_ball, color=(1.0, 0.78, 0.34), D=D,
                         mark=f"gold 1, going in (light x{D**3:.2f})"))
    tr2 = (tau_cam - L_CAM / C_LIGHT) / (1 + W_BALL)
    if tr2 >= 0:
        pa = np.array([-(B0 + W_BALL * C_LIGHT * tr2), 0, 0])
        D2 = np.sqrt((1 - W_BALL) / (1 + W_BALL)) if doppler else 1.0
        objs.append(dict(kind="sphere", side=-1, center=pa, radius=P.R_ball, color=(1.0, 0.78, 0.34), D=D2,
                         mark=f"gold 1 coming out of A (light x{D2**3:.4f})"))
    target = TARGET + pan * np.array([0.5, 0, 0.15])
    img, oid = render(table("ellis"), CAM, target, objs, W, H, ss=ss)
    ns = tau_cam * 1e9
    if p is not None and tr2 < 0:
        step = ["Gold ball 1 dives toward mouth B at 0.974c (relative to you). Its light arrives delayed,",
                "so it seems to rush in. " + ("Still coming toward you: bluer and brighter." if D > 1
                                             else "Now moving away from you: redder and dimmer.")]
    elif p is not None:
        step = ["Two images at once: light from ball 1's last moments outside B is still arriving,",
                "while through the mouth you already see it come out of mouth A."]
    elif tr2 >= 0:
        step = ["Through the mouth: ball 1 flies away from mouth A at 0.974c. Doppler makes it",
                f"~{1 / max(1e-9, (np.sqrt((1 - W_BALL) / (1 + W_BALL)))**3):.0f}x dimmer and deep red, so circles mark it."]
    else:
        step = ["The bubble is mouth B. Inside it you see mouth A's neighborhood, 30 light-seconds away:",
                "its railgun coils, bent into rings by the throat. Ball 1 is incoming from the left."]
    lines = step + [f"your clock (moving with B) {P.tauB(P.te1) + tau_cam:.9f} s  |  t = {ns:+.1f} ns after ball 1 enters",
                    "through the mouth you see A at A-clock = your clock: in at B and out of A at the same reading"]
    return compose(img, oid, objs, lines, "What a person next to mouth B would see: ball 1 goes through")

def collapse_frame(s_cam, W=640, H=480, doppler=True, ss=1, pan=0.0):
    """s_cam: time relative to when light from the collapse reaches the camera [s]."""
    seen_collapse = s_cam >= 0
    tau_cam = s_cam + L_CAM / C_LIGHT
    objs = [] if seen_collapse else coils()
    p, tr = retarded_plus(tau_cam)
    if p is not None:
        D = doppler_plus(p) if doppler else 1.0
        objs.append(dict(kind="sphere", side=+1, center=p, radius=P.R_ball, color=(1.0, 0.78, 0.34), D=D,
                         mark=f"gold 2 (light x{D**3:.2f})"))
    else:
        t_in = tau_cam - np.linalg.norm(np.array([-B0, 0, 0]) - CAM) / C_LIGHT
        g = np.exp(-C_LIGHT * max(t_in, 0) / (2 * 1.0)) if seen_collapse else 1.0
        objs.append(dict(kind="sphere", side=+1, center=np.array([-1.05, 0, 0]), radius=P.R_ball * 1.4,
                         color=(1.0, 0.78, 0.34), D=g, stretch=6.0, axis=np.array([1.0, 0, 0]),
                         mark=f"gold 2: shredded, frozen at the horizon (redshift z={1 / g - 1:.1f})" if g > 1e-3 else None))
    tab = table("schw") if seen_collapse else table("ellis")
    target = TARGET + pan * np.array([0.5, 0, 0.15])
    img, oid = render(tab, CAM, target, objs, W, H, ss=ss)
    if not seen_collapse:
        step = ["Gold ball 2 arrives just as a time loop would form. In the light reaching you,",
                "mouth B is still a wormhole showing A's railgun."]
    elif p is not None or s_cam < 3e-9:
        step = ["The light from the collapse reaches you: mouth B is now a black hole (r_s = 1 m).",
                "Black shadow, thin photon ring, and no more view of mouth A. The loop never opens."]
    else:
        step = ["Ball 2's last light piles up at the horizon and redshifts away (e-fold every 3.3 ns).",
                "From outside, it never quite goes in: it freezes, reddens and fades."]
    lines = step + [f"t = {s_cam * 1e9:+.2f} ns after the collapse light reached you",
                    "magenta grid: the sky around you, bent by the black hole's gravity"]
    return compose(img, oid, objs, lines, "What a person next to mouth B would see: the time machine eats ball 2",
                   legend=not seen_collapse)

if __name__ == "__main__":
    import sys, time
    t = time.time(); table("ellis"); print("ellis table", round(time.time() - t, 1), "s")
    t = time.time(); table("schw"); print("schw table", round(time.time() - t, 1), "s")
    for tc in [-6e-9, 6e-9, 30e-9]:
        t = time.time(); f = ball1_frame(tc); Image.fromarray(f).save(f"cam_{tc * 1e9:+.0f}ns.png"); print(tc, round(time.time() - t, 1))
