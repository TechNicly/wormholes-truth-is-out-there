"""
Spacetime diagram (PyVista wireframe). Two linked views of the same moment in mouth A's frame:

  TOP (real 3D space): throat spheres, gold balls, and wireframe clock-rate shells (surfaces where
      clocks run slow by the same amount) from 1 - prod sqrt(1 - r_s,i / rho_i), evaluated on a 3D
      grid (GPU via PyTorch if available).

  BOTTOM (embedding diagram of the equatorial slice): ONE seamless, welded surface.
      * The plane is meshed in bipolar coordinates, so the two throat circles are exact grid lines.
      * Near each mouth: exact Ellis-wormhole embedding z = b0 arccosh(rho/b0) (wall vertical at the throat).
      * A tube of throat radius b0 leaves each throat straight down (tangent-continuous) and joins the
        two mouths. Its end rings ARE the sheet's throat vertices (welded), so space has no seam.
      * Masses bend the sheet with the exact Schwarzschild (Flamm) profile, superposed, times the
        exaggeration K shown on screen (K -> 1 as mouth B collapses, so the end is true scale).
Not to scale: the mouth separation (30-60 light-seconds) is log-compressed, and the tube is drawn
long so you can see it (the real throat is short).
"""
import numpy as np
import pyvista as pv
import physics as P

try:
    import torch
    DEV = "cuda" if torch.cuda.is_available() else None
except Exception:
    torch, DEV = None, None

S = 0.6
B0 = P.r * S
RF = 2.0
Z_TOP, Z_BOT = 3.4, -3.0
R_REF = 12.0
BALL_V = 0.13
BG = "#0b0c10"
TEAL, CORAL, GOLD, PURPLE, RED = "#1D9E75", "#D85A30", "#F2C230", "#8f87ea", "#E24B4A"

def XB_vis(x_m):
    return 4.2 + float(P.xv(x_m))

def rs(m):
    return 2 * P.G * m / P.c**2

# ---------------- world state at a frame ----------------
def state(kind, v):
    st = {"kind": kind, "balls": [], "hole": False, "shred": False, "trail": None}
    if kind == "trip":
        t = v
        xb = XB_vis(P.xB(t))
        st.update(t=t, tau=None, xA=0.0, xB=xb, MA=P.M_A(t), MB=P.M_B_base(t),
                  Delta=float(P.Delta(t)), D=float(P.xB(t)) / P.c, beta=float(P.betaB(t)))
        for t0, te, name in [(P.t01, P.te1, "1"), (P.t02, P.t_star, "2")]:
            if t0 <= t < te:
                q = np.clip(P.u * P.c * (t - t0) / max(P.xB(t), 1.0), 0, 1)
                st["balls"].append((RF + q * (xb - B0 - RF), name))
        if t >= P.tx1:
            st["balls"].append((-RF - 0.2 - 2.8 * float(P.xv(P.w_exit * P.c * (t - P.tx1))) / 10, "1 (out of A)"))
            st["trail"] = "done" if t >= P.te1 else "pending"
    else:
        tau = max(v, P.tau_hole)
        xb = XB_vis(P.D_star)
        st.update(t=P.t_star, tau=v, xA=0.0, xB=xb, MA=P.M0 - P.m_ball, MB=P.M_B_total(tau),
                  Delta=float(P.Delta(P.t_star)), D=P.D_star / P.c, beta=-P.beta,
                  hole=v <= P.tau_hole, shred=v <= P.tau_shred)
        if not st["hole"]:
            st["balls"].append((xb - B0 - 0.25, "2"))
    return st

def masses(st):
    out = [(st["xA"], st["MA"], P.r), (st["xB"], st["MB"], P.r)]
    for xb, _ in st["balls"]:
        out.append((xb, P.m_ball, 0.2))
    return out

# ---------------- embedding height ----------------
def flamm(rho_m, r_s):
    rho_m = np.maximum(rho_m, r_s)
    ref = 2 * np.sqrt(r_s * max(R_REF - r_s, 0))
    return np.where(rho_m < R_REF, 2 * np.sqrt(r_s * (rho_m - r_s)) - ref, 0.0)

def ellis(rho_v):
    rho_v = np.clip(rho_v, B0, RF)
    return -B0 * (np.arccosh(RF / B0) - np.arccosh(rho_v / B0))

def exaggeration(st):
    true_depth = abs(flamm(np.array(P.r), rs(max(st["MA"], st["MB"])))) * S
    target = 1.0 if st["kind"] == "trip" else 1.0 * (1 + 0.12 * np.log10(st["MB"] / P.M0))
    return max(1.0, target / max(true_depth, 1e-300))

def height(x, y, st, K):
    h = np.full(np.shape(x), Z_BOT, float)
    for xm in (st["xA"], st["xB"]):
        rho = np.hypot(x - xm, y)
        h += np.where(rho < RF, ellis(rho), 0.0)
    for xm, m, floor in masses(st):
        rho_m = np.maximum(np.hypot(x - xm, y) / S, floor)
        h += K * flamm(rho_m, rs(m)) * S
    return h

# ---------------- seamless sheet + tube (one welded mesh) ----------------
NT, NS = 64, 128

def bipolar_points(xA, xB):
    m, d = 0.5 * (xA + xB), 0.5 * (xB - xA)
    t0 = np.arccosh(d / B0); a = B0 * np.sinh(t0)
    tau = np.linspace(-t0, t0, NT)
    sig = np.linspace(-np.pi, np.pi, NS + 1)[:-1] + np.pi / NS
    T, Sg = np.meshgrid(tau, sig, indexing="ij")
    den = np.cosh(T) - np.cos(Sg)
    X = a * np.sinh(T) / den; Y = a * np.sin(Sg) / den
    rho = np.hypot(X, Y); R_in, R_out = d + RF + 1.0, d + 9.0
    sc = np.where(rho > R_in, (R_in + (R_out - R_in) * np.tanh((rho - R_in) / (R_out - R_in))) / np.maximum(rho, 1e-9), 1.0)
    X, Y = X * sc, Y * sc
    X[0, :] = xA + B0 * (X[0, :] - (xA - m)) / np.hypot(X[0, :] - (xA - m), Y[0, :]) * 0 + 0  # placeholder (exact below)
    # exact throat rings (no round-off): same angles as the raw bipolar boundary
    angA = np.arctan2(a * np.sin(sig) / (np.cosh(-t0) - np.cos(sig)),
                      a * np.sinh(-t0) / (np.cosh(-t0) - np.cos(sig)) - (xA - m))
    angB = np.pi - angA
    X[0, :] = (xA - m) + B0 * np.cos(angA); Y[0, :] = B0 * np.sin(angA)
    X[-1, :] = (xB - m) + B0 * np.cos(angB); Y[-1, :] = B0 * np.sin(angB)
    keep = np.hypot(X, Y) < R_out * 0.985
    return X + m, Y, keep, angA, angB

def bezier(p0, p1, p2, p3, s):
    s = s[:, None]
    return (1 - s)**3 * p0 + 3 * (1 - s)**2 * s * p1 + 3 * (1 - s) * s**2 * p2 + s**3 * p3

def build_space(st, K):
    xA, xB = st["xA"], st["xB"]
    X, Y, keep, angA, angB = bipolar_points(xA, xB)
    Z = height(X, Y, st, K)
    # sheet cells (quads), periodic in sigma, drop cells near the far-field point
    idx = np.arange(NT * NS).reshape(NT, NS)
    quads = []
    for i in range(NT - 1):
        for j in range(NS):
            jn = (j + 1) % NS
            if keep[i, j] and keep[i + 1, j] and keep[i, jn] and keep[i + 1, jn]:
                quads.append((idx[i, j], idx[i + 1, j], idx[i + 1, jn], idx[i, jn]))
    pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    # tube: rings share the throat vertices exactly
    zA = Z[0].mean(); zB = Z[-1].mean()
    depth = min(Z.min(), zA, zB) - 1.0 - 0.10 * (xB - xA)
    p0 = np.array([xA, 0, zA]); p3 = np.array([xB, 0, zB])
    p1 = np.array([xA, 0, depth]); p2 = np.array([xB, 0, depth])
    NR = 60
    s = np.linspace(0, 1, NR)
    cl = bezier(p0, p1, p2, p3, s)
    tan = np.gradient(cl, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    yv = np.array([0, 1.0, 0])
    xin = np.cross(yv, tan); xin /= np.linalg.norm(xin, axis=1, keepdims=True)
    thA = np.pi - angA                               # ring angle so ring(0) == throat A vertices
    radius = np.full(NR, B0)
    if st["hole"]:
        radius = B0 * np.clip((0.82 - s) / 0.3, 0, 1)**0.5  # pinched off before B: loop never opens
    ring = cl[:, None, :] + radius[:, None, None] * (np.cos(thA)[None, :, None] * xin[:, None, :] +
                                                    np.sin(thA)[None, :, None] * yv[None, None, :])
    w0 = np.clip(1 - s / 0.12, 0, 1)[:, None, None]
    ring = ring + w0 * (pts[idx[0]][None] - ring[0][None])
    if not st["hole"]:
        w1 = np.clip(1 - (1 - s) / 0.12, 0, 1)[:, None, None]
        ring = ring + w1 * (pts[idx[-1]][None] - ring[-1][None])
    off = len(pts)
    tube_pts = ring[1:-1].reshape(-1, 3) if not st["hole"] else ring[1:].reshape(-1, 3)
    pts_all = np.vstack([pts, tube_pts])
    def rid(k):                                       # ring k vertex ids
        if k == 0: return idx[0]
        if not st["hole"] and k == NR - 1: return idx[-1]
        return off + (k - 1) * NS + np.arange(NS)
    tq = []
    for k in range(NR - 1):
        a_, b_ = rid(k), rid(k + 1)
        for j in range(NS):
            jn = (j + 1) % NS
            tq.append((a_[j], b_[j], b_[jn], a_[jn]))
    faces = np.hstack([np.full((len(quads) + len(tq), 1), 4), np.array(quads + tq)]).ravel()
    mesh = pv.PolyData(pts_all, faces)
    mesh["h"] = pts_all[:, 2]
    return mesh, cl, X, Y, Z

# ---------------- clock field (3D) ----------------
def clock_field(st, res):
    nx = res; ny = max(16, res // 2); nz = max(16, int(res * 0.4))
    grid = pv.ImageData(dimensions=(nx, ny, nz), spacing=(22 / (nx - 1), 10 / (ny - 1), 5 / (nz - 1)),
                        origin=(-5, -5, Z_TOP - 2.5))
    pts = grid.points
    if DEV:
        p = torch.as_tensor(pts, device=DEV, dtype=torch.float64)
        acc = torch.zeros(len(pts), device=DEV, dtype=torch.float64)
        for xm, m, floor in masses(st):
            c = torch.tensor([xm, 0.0, Z_TOP], device=DEV, dtype=torch.float64)
            rho = torch.clamp(torch.linalg.norm(p - c, dim=1) / S, min=floor)
            acc += torch.log1p(-torch.clamp(rs(m) / rho, max=0.999999))
        slow = (-torch.expm1(0.5 * acc)).cpu().numpy()
    else:
        acc = np.zeros(len(pts))
        for xm, m, floor in masses(st):
            rho = np.maximum(np.linalg.norm(pts - np.array([xm, 0, Z_TOP]), axis=1) / S, floor)
            acc += np.log1p(-np.minimum(rs(m) / rho, 0.999999))
        slow = -np.expm1(0.5 * acc)
    grid["log10_slowdown"] = np.log10(np.maximum(slow, 1e-60))
    return grid

BASE = np.log10(P.G * P.M0 / (P.c**2 * P.r))
LEVELS_WEAK = [BASE - 0.15, BASE - 0.35, BASE - 0.55]
LEVELS_STRONG = list(range(-23, -1)) + [-0.7, -0.45, -0.25]

# ---------------- drawing ----------------
def surf_point(x, y, st, K, lift=BALL_V):
    return (x, y, float(height(np.array(x), np.array(y), st, K)) + lift)

def draw(pl, kind, v, res, frac=0.0, autocam=True):
    st = state(kind, v)
    K = exaggeration(st)
    mesh, cl, X, Y, Z = build_space(st, K)
    pl.add_mesh(mesh, style="wireframe", scalars="h", cmap="cool", show_scalar_bar=False,
                line_width=1, opacity=0.9, name="space", lighting=False)
    if st["hole"]:
        ring = pv.Circle(radius=B0, resolution=96).translate((st["xB"], 0, float(Z[-1].mean())))
        pl.add_mesh(ring, color=RED, style="wireframe", line_width=3, name="horizon")
    else:
        pl.remove_actor("horizon")
    # balls on the sheet (bottom) and in space (top)
    for k in range(4):
        for pre in ("bb", "bt", "bl"):
            pl.remove_actor(f"{pre}{k}")
    for k, (xb, name) in enumerate(st["balls"]):
        pb = surf_point(xb, 0.0, st, K)
        pl.add_mesh(pv.Sphere(radius=BALL_V, center=pb), color=GOLD, name=f"bb{k}", smooth_shading=True)
        if name == "2" and st["shred"]:
            xs = np.linspace(xb - 0.6, st["xB"] - B0, 9)
            pl.add_mesh(pv.MultipleLines(np.c_[xs, 0 * xs, Z_TOP + 0 * xs]).tube(radius=0.05), color=GOLD, name=f"bt{k}")
        else:
            pl.add_mesh(pv.Sphere(radius=BALL_V, center=(xb, 0, Z_TOP)), color=GOLD, name=f"bt{k}", smooth_shading=True)
        pl.add_point_labels([(xb, 0, Z_TOP + 0.38)], [f"gold {name}"], text_color=GOLD, font_size=11,
                            shape=None, show_points=False, name=f"bl{k}", always_visible=True)
    # ball 1's route through the wormhole: down B's funnel, through the tube, up A's funnel, out
    if st["trail"]:
        rho = np.linspace(RF, B0, 20)
        downB = np.c_[st["xB"] - rho, 0 * rho, height(st["xB"] - rho, 0 * rho, st, K) + 0.02]
        upA = np.c_[st["xA"] - rho[::-1], 0 * rho, height(st["xA"] - rho[::-1], 0 * rho, st, K) + 0.02]
        through = cl[::-1] + np.array([0, 0, 0.0])
        xb1 = [b for b in st["balls"] if b[1].startswith("1 (")][0][0]
        xs = np.linspace(st["xA"] - RF, xb1, 12)
        out = np.c_[xs, 0 * xs, height(xs, 0 * xs, st, K) + 0.05]
        route = np.vstack([downB, through, upA, out])
        pl.add_mesh(pv.Spline(route, 400).tube(radius=0.035), color=GOLD, opacity=1.0 if st["trail"] == "done" else 0.45,
                    name="route")
        lbl = ("ball 1's route: in at B, through the throat, out of A" if st["trail"] == "done"
               else "faint: route ball 1 WILL take (it comes out of A first, in A's frame)")
        pl.add_point_labels([tuple(cl[len(cl) // 2] + np.array([0, 0, -0.5]))], [lbl], text_color=GOLD, font_size=11,
                            shape=None, show_points=False, name="routelbl", always_visible=True)
        arc_s = np.linspace(0, 1, 40)
        arc = np.c_[st["xB"] + (st["xA"] - st["xB"]) * arc_s, 0 * arc_s, Z_TOP + 1.2 * np.sin(np.pi * arc_s) + B0]
        pl.add_mesh(pv.Spline(arc, 120), color=GOLD, line_width=2, opacity=0.8, name="arc")
    else:
        for nm in ("route", "routelbl", "arc"):
            pl.remove_actor(nm)
    # mouths (top)
    pl.add_mesh(pv.Sphere(radius=B0, center=(st["xA"], 0, Z_TOP), theta_resolution=18, phi_resolution=12),
                style="wireframe", color=TEAL, name="mA", lighting=False)
    if st["hole"]:
        pl.add_mesh(pv.Sphere(radius=B0, center=(st["xB"], 0, Z_TOP)), color="black", name="mB")
    else:
        pl.add_mesh(pv.Sphere(radius=B0, center=(st["xB"], 0, Z_TOP), theta_resolution=18, phi_resolution=12),
                    style="wireframe", color=CORAL, name="mB", lighting=False)
    for nm, xm, zz in (("lA", st["xA"], Z[0].mean()), ("lB", st["xB"], Z[-1].mean())):
        pl.add_mesh(pv.Line((xm, 0, Z_TOP - B0), (xm, 0, zz)), color="#555a63", name=nm, line_width=1)
    grid = clock_field(st, res)
    levels = LEVELS_WEAK + ([lv for lv in LEVELS_STRONG if grid["log10_slowdown"].max() > lv] if st["kind"] != "trip" else [])
    shells = grid.contour(levels, scalars="log10_slowdown")
    if shells.n_points:
        pl.add_mesh(shells, style="wireframe", scalars="log10_slowdown", cmap="plasma",
                    clim=(-26, 0) if st["kind"] != "trip" else (BASE - 0.6, BASE - 0.1),
                    opacity=0.3, show_scalar_bar=False, name="shells", lighting=False)
    else:
        pl.remove_actor("shells")
    # HUD
    if st["kind"] == "trip":
        title = "Railgun launch, out and back" if st["t"] < P.T_mid else "Coming home: the loop is closing"
        info = (f"t (A clock)   {st['t']:.4f} s\nB clock       {float(P.tauB(st['t'])):.4f} s\n"
                f"beta_B        {st['beta']:+.4f}\noffset Delta  {st['Delta']:.4f} s\n"
                f"trip back D/c {st['D']:.4f} s\nf = Delta-D/c {st['Delta'] - st['D']:+.4f} s\n"
                f"loop forms in {P.t_star - st['t']:.3e} s")
    else:
        title = "Last instant: vacuum energy loads mouth B" if not st["hole"] else "Mouth B collapsed: throat pinched off"
        info = (f"time left     {st['tau']:.2e} s\nM_B           {st['MB']:.3e} kg\n"
                f"compactness   {2 * P.G * st['MB'] / (P.r * P.c**2):.3e}\n"
                f"stress/gold   {P.stress(max(st['tau'], P.tau_hole)) / P.UTS_Au:.3e}\n"
                + ("gold 2 torn apart\n" if st["shred"] and not st["hole"] else "")
                + ("BLACK HOLE: loop never opens\n" if st["hole"] else ""))
    ev = ("ball 1, A's clock: fired 104.5 s, out of A 114.7 s, into B 142.3 s\n"
          "ball 1's own clock: in at B, out at A, zero time inside\n"
          "the throat joins B-clock 114.7 s to A-clock 114.7 s") if st["trail"] else \
         ("railgun firing mouth B" if st["kind"] == "trip" and st["t"] <= P.t1[-1] else "")
    mass = f"M_A {st['MA']:10.2f} kg\nM_B {st['MB']:10.3e} kg" if st["MB"] > 1e5 else \
           f"M_A {st['MA']:10.2f} kg\nM_B {st['MB']:10.2f} kg"
    pl.add_text(title, position="upper_left", font_size=13, color="white", name="title")
    pl.add_text(caption(st), position=(12, pl.window_size[1] - 92), font_size=10, color="#F2C230", name="caption")
    pl.add_text(info, position="lower_left", font_size=9, color="white", font="courier", name="info")
    pl.add_text(mass + "\n\n" + ev, position="lower_right", font_size=9, color=GOLD, font="courier", name="mass")
    pl.add_text("TOP: real 3D space, shells = equal clock rate\n"
                f"BOTTOM: one welded curved-space surface, mass bending x{K:.1e}\n"
                "throat shape true scale; separation log-compressed; tube drawn long",
                position="upper_right", font_size=8, color="#8a8f98", name="legend")
    if autocam:
        if kind == "trip":
            pl.camera.focal_point = (6.0, 0, 0.0)
            pl.camera.position = (6.0 - 30 * np.sin(0.35 + 0.5 * frac), -30 * np.cos(0.35 + 0.5 * frac), 15)
        else:
            j = min(1.0, frac)
            fp = np.array([6.0, 0, 0.0]) * (1 - j) + np.array([st["xB"], 0, -1.5]) * j
            pos = np.array([6.0 - 30 * np.sin(0.85), -30 * np.cos(0.85), 15]) * (1 - j) + \
                  np.array([st["xB"] - 13, -19, 9.5]) * j
            pl.camera.focal_point = tuple(fp); pl.camera.position = tuple(pos)
        pl.camera.up = (0, 0, 1)

def caption(st):
    """Plain-language description of what is happening right now."""
    if st["kind"] != "trip":
        if st["hole"]:
            return ("Mouth B is now a black hole. The throat pinches off,\n"
                    "so the time loop never opens. Gold 2 is swallowed.")
        if st["shred"]:
            return ("Tides from mouth B's growing mass exceed gold's 120 MPa strength:\n"
                    "gold 2 is torn apart (spaghettified).")
        return ("Last instant before the loop: vacuum energy circulating through the throat\n"
                "piles up (Hawking's mechanism) and loads mouth B with mass.")
    t = st["t"]
    if t <= P.t1[-1]:
        msg = "Railgun: 10 million g pushes mouth B to 0.6c.\nB's clock starts running slow (time dilation)."
    elif t < P.t2:
        msg = "Coasting at 0.6c. B's clock keeps falling behind A's:\nthe offset (the jump back in time) keeps growing."
    elif t <= P.t3[-1]:
        msg = "The far station turns B around. The offset stays,\nand now the trip back through normal space starts shrinking."
    else:
        msg = "Coming home. A time loop needs: jump back >= trip back the long way.\nWatch f = Delta - D/c climb toward zero."
    if P.t01 <= t < P.tx1:
        msg = "Gold ball 1 fired from A at 0.9c toward mouth B.\n" + msg.split("\n")[0]
    elif P.tx1 <= t < P.te1:
        msg = (f"In A's frame, ball 1 has ALREADY come out of A, {P.te1 - P.tx1:.1f} s before it goes into B.\n"
               "Two copies exist: one flying away from A, one still heading for B.")
    elif P.te1 <= t < P.te1 + 2.5:
        msg = (f"Ball 1 goes into B. Bookkeeping: B +{P.m_ball:.2f} kg, A -{P.m_ball:.2f} kg.\n"
               "Heavier B = slower B clock = the offset grows a tiny bit faster.")
    if P.t02 <= t and t >= P.te1 + 2.5:
        msg = ("Gold ball 2 fired: timed to reach B exactly when the loop would form.\n" + msg.split("\n")[0]) \
            if t < P.t_star - 1 else "Gold ball 2 is about to reach B just as the loop would form."
    return msg

def make_plotter(off_screen, size):
    pl = pv.Plotter(off_screen=off_screen, window_size=size)
    pl.set_background(BG)
    lat = pv.ImageData(dimensions=(12, 6, 3), spacing=(2, 2, 2.5), origin=(-5, -5, Z_TOP - 2.5))
    pl.add_mesh(lat.extract_all_edges(), color="#2a2e36", opacity=0.5, line_width=1, name="lattice")
    return pl
