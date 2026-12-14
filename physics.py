"""
Physics of the scenario (SI units, mouth A's rest frame). No graphics here.

EXACT: railgun hyperbolic motion, coasting, turnaround; B's proper time; loop condition
f = Delta - D/c; relativistic velocity addition; ADM mass bookkeeping when the gold ball
passes through (exit mouth loses m, entrance mouth gains m); time-dilation field
1 - prod sqrt(1 - r_s,i / rho_i) (exact for one mass, superposed for several).
MODEL: Kim-Thorne-type vacuum pile-up near the chronology horizon, lumped into mouth B.
"""
import numpy as np
# ---------------- constants ----------------
c, G, hbar = 2.99792458e8, 6.67430e-11, 1.054571817e-34
g0 = 9.80665
t_planck = 5.391e-44

# ---------------- scenario ----------------
beta = 0.6
gam = 1 / np.sqrt(1 - beta**2)
phimax = np.arctanh(beta)
a_rail = 1e7 * g0            # railgun proper acceleration
T_mid = 100.0                # middle of the turnaround [s]
r = 1.0                      # throat radius [m]
M0 = 1000.0                  # each mouth's starting mass [kg] (assumed)
u = 0.9                      # gold ball speed / c
rho_Au, UTS_Au, R_ball = 19300.0, 120e6, 0.05
m_ball = rho_Au * 4 / 3 * np.pi * R_ball**3
w_exit = (u + beta) / (1 + u * beta)

# ---------------- exact trajectory of mouth B ----------------
def accel_seg(t0, x0, tau0, phi0, phi1, n=4000):
    sgn = np.sign(phi1 - phi0)
    phi = np.linspace(phi0, phi1, n)
    s = (phi - phi0) * c / (sgn * a_rail)
    t = t0 + sgn * c / a_rail * (np.sinh(phi) - np.sinh(phi0))
    x = x0 + sgn * c**2 / a_rail * (np.cosh(phi) - np.cosh(phi0))
    return t, x, tau0 + s, phi

t1, x1, tau1, _ = accel_seg(0, 0, 0, 0, phimax)
rail_len = x1[-1]
t2 = T_mid - c / a_rail * np.sinh(phimax)
x2 = x1[-1] + beta * c * (t2 - t1[-1]); tau2 = tau1[-1] + (t2 - t1[-1]) / gam
t3, x3, tau3, _ = accel_seg(t2, x2, tau2, phimax, -phimax)
x_far = x3.max()
tA, xA_, tauA = t3[-1], x3[-1], tau3[-1]
t_star = tA + (tauA + xA_ / c - tA) / (1 - 1 / gam + beta)      # chronology horizon (exact)
t_end = t_star + 5
T_tab = np.concatenate([t1, [t2], t3, [t_end]])
X_tab = np.concatenate([x1, [x2], x3, [xA_ - beta * c * (t_end - tA)]])
TAU_tab = np.concatenate([tau1, [tau2], tau3, [tauA + (t_end - tA) / gam]])

def xB(t): return np.interp(t, T_tab, X_tab)
def tauB(t): return np.interp(t, T_tab, TAU_tab)
def Delta(t): return t - tauB(t)
def betaB(t):
    dt = 1e-4
    return (xB(t + dt) - xB(t - dt)) / (2 * dt) / c

D_star = xB(t_star)

# ---------------- gold balls ----------------
te1 = t_star - 8.0                       # ball 1 enters B before the loop exists
t01 = te1 - xB(te1) / (u * c)            # launch time
tx1 = tauB(te1)                          # exits A at A-time = B's clock reading
t02 = t_star - D_star / (u * c)          # ball 2 timed to hit B exactly at the horizon
assert tx1 > t01, "ball 1 would meet itself"

def M_A(t): return M0 - (m_ball if t >= tx1 else 0.0)
def M_B_base(t): return M0 + (m_ball if t >= te1 else 0.0)

eps = G * m_ball / (r * c**2)
dDelta_star = eps * (t_star - tx1) + eps / gam * (t_star - te1)
dt_star = dDelta_star / (1 - 1 / gam + beta)   # how much sooner the loop forms because of ball 1

# ---------------- protection model ----------------
V_throat = 4 / 3 * np.pi * r**3
d_ball = r + R_ball
def M_vac(tau): return hbar * c / (D_star * (c * tau)**3) * V_throat / c**2
def M_B_total(tau): return M0 + m_ball + M_vac(tau)
def compact(tau): return 2 * G * M_B_total(tau) / (r * c**2)
def stress(tau): return rho_Au * (2 * G * M_B_total(tau) / d_ball**3) * R_ball**2
def solve_tau(fn, target):
    lo, hi = -60.0, 2.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if fn(10**mid) > target: lo = mid
        else: hi = mid
    return 10**mid
tau_shred = solve_tau(stress, UTS_Au)
tau_hole = solve_tau(compact, 1.0)

# ---------------- timeline (frames) ----------------
FPS = 30
yj = np.log10(t_star / 2)
S1 = list(10**np.linspace(-2, np.log10(t_star / 2), 420))
S2 = list(t_star - 10**np.concatenate([np.linspace(yj, 1.75, 90, endpoint=False), np.linspace(1.75, 0.5, 330, endpoint=False), np.linspace(0.5, -10, 240)]))
S3 = list(10**np.linspace(-10, -45, 420))
FRAMES = [("trip", t) for t in S1 + S2] + [("zoom", tau) for tau in S3] + [("hold", S3[-1])] * 150
NF = len(FRAMES)


# log-compressed distance axis used by the visualizer (0 at A, 10 at the far turnaround point)
X0 = 1e7
LNORM = np.log10(1 + x_far / X0)
def xv(x):
    x = np.asarray(x, float)
    return np.sign(x) * 10 * np.log10(1 + np.abs(x) / X0) / LNORM
