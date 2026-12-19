"""Morph a scatter dataset: random cloud -> Spider-Man mask -> Iron Man arc reactor.
Mean, SD and correlation are identical in every frame.

Terminal:  python spider_to_arc_reactor.py [data.csv]
Notebook:  set DATA_PATH below (or leave None for generated data).
"""
import sys, subprocess, shutil, tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(7)

# ---- 1. Data -------------------------------------------------------------
DATA_PATH = None   # e.g. "charcters_stats.csv"; None = generated data
if DATA_PATH is None and len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
    DATA_PATH = sys.argv[1]

if DATA_PATH:
    d = pd.read_csv(DATA_PATH).select_dtypes("number").dropna().iloc[:, :2]
    P0 = d.to_numpy(float)
    N = len(P0)
    MU = P0.mean(0); SD = P0.std(0, ddof=1); R = np.corrcoef(P0.T)[0, 1]
else:
    N = 2500                      # the face and the engraved text need ~2000+ points
    P0 = rng.normal(size=(N, 2))
    MU = np.array([54.26, 47.83]); SD = np.array([20.0, 20.0]); R = 0.0
TCOV = np.array([[SD[0]**2, R*SD[0]*SD[1]], [R*SD[0]*SD[1], SD[1]**2]])

def _sqrtm(C, inv=False):
    w, V = np.linalg.eigh(C)
    return (V * (w ** (-0.5 if inv else 0.5))) @ V.T

def fix(P):
    """Affine-map P so mean / sd / corr match the targets exactly (symmetric whitening)."""
    Z = P - P.mean(0)
    return Z @ _sqrtm(np.cov(Z.T), inv=True) @ _sqrtm(TCOV) + MU

# ---- 2. Shapes -----------------------------------------------------------
def sample_paths(paths, n, groups=None):
    """Spread n points along polylines in proportion to length; also return a group id per point."""
    groups = np.zeros(len(paths), int) if groups is None else np.asarray(groups)
    lens = np.array([np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) for p in paths])
    counts = np.maximum(1, np.round(n * lens / lens.sum()).astype(int))
    while counts.sum() > n: counts[counts.argmax()] -= 1
    while counts.sum() < n: counts[counts.argmax()] += 1
    pts, grp = [], []
    for p, c, g in zip(paths, counts, groups):
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        t = np.linspace(0, s[-1], c, endpoint=False)
        pts.append(np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
        grp.append(np.full(c, g))
    return np.vstack(pts), np.concatenate(grp)

def circle(r, cx=0, cy=0, m=300):
    a = np.linspace(0, 2*np.pi, m)
    return np.c_[cx + r*np.cos(a), cy + r*np.sin(a)]

# ---- 2a. Spider-Man mask ----
RED, WHITE, RIM = 0, 1, 2
MASK_COL = np.array([to_rgb(c) for c in ["#ff2b2b", "#ffffff", "#e62429"]])

def conv(P):
    """Pixel coords of the reference image (461x664, y down) -> unit coords (y up)."""
    P = np.asarray(P, float)
    return np.c_[(P[:, 0] - 230.5) / 230, -(P[:, 1] - 332) / 230]

def dense(p, step=0.004):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s_ = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s_[-1], step)
    return np.c_[np.interp(t, s_, p[:, 0]), np.interp(t, s_, p[:, 1])]

def mirror(px):                       # mirror pixel coords across the face's centre line
    px = np.asarray(px, float).copy(); px[:, 0] = 461 - px[:, 0]; return px

def spiderman_face():
    # head outline (egg shape)
    s_ = np.linspace(0, 1, 500)
    y = 5 + 653*s_; hw = 222 * np.sin(np.pi * s_**0.8) ** 0.5
    right = np.c_[230.5 + hw, y]; left = np.c_[230.5 - hw, y][::-1]
    face = conv(np.vstack([right, left, right[:1]]))
    face_path = Path(face)

    # eyes: black rim outline (drawn as a red line) and the white lens
    rim_px = np.array([(35,215),(75,268),(120,320),(170,372),(215,425),(190,450),(150,462),(105,457),
                       (65,436),(35,400),(22,350),(22,290),(30,245),(35,215)], float)
    lens_px = np.array([(40,278),(65,318),(100,358),(140,396),(185,428),(150,437),(110,433),(75,415),
                        (50,385),(40,340),(40,278)], float)
    rims = [conv(rim_px), conv(mirror(rim_px))]
    lenses = [conv(lens_px), conv(mirror(lens_px))]
    eye_paths = [Path(r) for r in rims]

    parts = []                                    # (points, group)
    parts.append((dense(face), RED))
    for r in rims: parts.append((dense(r), RIM))
    for L in lenses:                              # nested outlines so the lens looks solid
        c = L[:-1].mean(0)
        for k in (1.0, 0.75, 0.5, 0.28, 0.1):
            parts.append((dense(c + k*(L - c)), WHITE))

    # web: radial strands + sagging rings, clipped to the head and hidden behind the eyes
    hub = conv([[230, 418]])[0]
    up = [141, 119.4, 100.5, 79.5, 60.6, 39]
    dn = [200, 221.4, 250, 290, 318.6, 340]
    d = lambda a: np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    web = []
    for a in up + dn:
        r = np.linspace(0.08, 2.4, 1200)[:, None]
        web.append(hub + r * d(a))
    for angs, radii in ((up, [0.26, 0.5, 0.88, 1.32, 1.78]), (dn, [0.3, 0.55, 0.8, 1.05])):
        angs = sorted(angs)
        for a1, a2 in zip(angs[:-1], angs[1:]):
            for r in radii:
                p1, p2 = hub + r*d(a1), hub + r*d(a2)
                ctrl = hub + 0.84*((p1 + p2)/2 - hub)
                t = np.linspace(0, 1, 300)[:, None]
                web.append((1-t)**2*p1 + 2*t*(1-t)*ctrl + t**2*p2)
    web.append(circle(0.06, hub[0], hub[1]))
    for w in web:
        w = dense(w, 0.004)
        keep = face_path.contains_points(w, radius=-0.01)
        for ep in eye_paths: keep &= ~ep.contains_points(w)
        if keep.any(): parts.append((w[keep], RED))

    D = np.vstack([p for p, _ in parts]); G = np.concatenate([np.full(len(p), g) for p, g in parts])
    sel = np.linspace(0, len(D) - 1, N).round().astype(int)
    return D[sel], G[sel]

# ---- 2b. Arc reactor ----
FP = FontProperties(family="DejaVu Sans", weight="bold")

def arc_text(txt, size, r_base, theta_c, span, top=True):
    """Glyph outlines bent along an arc. top: reads clockwise, tops point out.
    bottom: reads counter-clockwise (left to right), tops point to the centre."""
    polys = TextPath((0, 0), txt, size=size, prop=FP).to_polygons()
    allv = np.vstack(polys); x0, w = allv[:, 0].min(), np.ptp(allv[:, 0])
    out = []
    for P in polys:
        u = (P[:, 0] - x0) / w - 0.5
        th, r = (theta_c - u*span, r_base + P[:, 1]) if top else (theta_c + u*span, r_base - P[:, 1])
        out.append(np.c_[r*np.cos(th), r*np.sin(th)])
    return out

def rot(P, a):
    c, s = np.cos(a), np.sin(a)
    return P @ np.array([[c, s], [-s, c]])

R_RIM, R_BLUE, R_COPPER, R_CORE = 0, 1, 2, 3
REACTOR_COL = np.array([to_rgb(c) for c in ["#cfd4dc", "#3fc7ff", "#e8955a", "#eaffff"]])

def arc_reactor():
    items = []
    add = lambda p, g: items.append((p, g))
    # engraved rim
    add(circle(1.00), R_RIM); add(circle(0.77), R_RIM)
    for p in arc_text("PROOF THAT TONY STARK", 0.20, 0.80, np.radians(105), np.radians(190), True): add(p, R_RIM)
    for p in arc_text("HAS A HEART", 0.20, 0.94, np.radians(270), np.radians(105), False): add(p, R_RIM)
    # blue rings
    for r in (0.74, 0.50, 0.45, 0.30): add(circle(r), R_BLUE)
    # 10 copper coil blocks (outline + inner outline so they look solid)
    for k in range(10):
        a = np.radians(18 + 36*k)
        for hr, hw in ((0.09, 0.09), (0.05, 0.05)):
            rect = np.array([[0.62-hr, -hw], [0.62+hr, -hw], [0.62+hr, hw], [0.62-hr, hw], [0.62-hr, -hw]])
            add(rot(rect, -a), R_COPPER)
    # 3-spoke core
    for a in np.radians([30, 150, 270]):
        spoke = np.array([[0.12, -0.04], [0.45, -0.04], [0.45, 0.04], [0.12, 0.04], [0.12, -0.04]])
        add(rot(spoke, -a), R_BLUE)
    for r in (0.12, 0.07, 0.03): add(circle(r), R_CORE)
    paths, groups = zip(*items)
    return sample_paths(list(paths), N, groups)

# ---- 3. Pair points to targets and build frames --------------------------
def match(cur, tgt):
    cost = ((cur[:, None, :] - tgt[None, :, :])**2).sum(-1)
    r, c = linear_sum_assignment(cost)
    out = np.empty_like(tgt); out[r] = tgt[c]
    return out, c

def ease(t): return (1 - np.cos(np.pi*t)) / 2

def aspect(S):
    return S[:, 1].std(ddof=1) / S[:, 0].std(ddof=1)

def to_data_space(S, rho):
    """Stretch S to aspect rho (= sd y / sd x of the target), then fix the stats."""
    S = S - S.mean(0)
    S[:, 1] *= rho / aspect(S)
    return fix(S)

GRAY = np.array(to_rgb("#8a8a8a"))
M_pts, M_grp = spiderman_face()
R_pts, R_grp = arc_reactor()

if not DATA_PATH:
    # The face is taller than wide, the reactor is round. Use the geometric mean of their
    # aspects as the target so neither shape is badly distorted (set RHO = 1.0 to keep the
    # reactor a perfect circle, or RHO = aspect(M_pts) to keep the face undistorted).
    RHO = np.sqrt(aspect(M_pts) * aspect(R_pts))
    SD = np.array([20.0 / np.sqrt(RHO), 20.0 * np.sqrt(RHO)])
    TCOV = np.diag(SD**2)
else:
    RHO = np.sqrt(TCOV[1, 1] / TCOV[0, 0])

stages = [("spider-man", to_data_space(M_pts, RHO), M_grp, MASK_COL),
          ("arc reactor", to_data_space(R_pts, RHO), R_grp, REACTOR_COL)]

HOLD, STEPS = 10, 36
cur = fix(P0); curcol = np.tile(GRAY, (N, 1))
frames = [(cur, curcol, "random data")] * HOLD
for name, tgt, grp, pal in stages:
    tgt_m, c = match(cur, tgt)
    tcol = pal[grp[c]]
    for t in np.linspace(0, 1, STEPS + 2)[1:-1]:
        w = ease(t)
        frames.append((fix((1 - w)*cur + w*tgt_m), (1 - w)*curcol + w*tcol, "..."))
    frames += [(tgt_m, tcol, name)] * (HOLD + (10 if name == "arc reactor" else 0))
    cur, curcol = tgt_m, tcol

# ---- 4. Render -----------------------------------------------------------
allp = np.vstack([f[0] for f in frames])
pad = 0.06 * np.ptp(allp, 0).max()
xlim = (allp[:, 0].min() - pad, allp[:, 0].max() + pad)
ylim = (allp[:, 1].min() - pad, allp[:, 1].max() + pad)

fdir = tempfile.mkdtemp()
for k, (F, col, lab) in enumerate(frames, 1):
    s = (F[:, 0].mean(), F[:, 1].mean(), F[:, 0].std(ddof=1), F[:, 1].std(ddof=1), np.corrcoef(F.T)[0, 1])
    fig, ax = plt.subplots(figsize=(6, 6.6), facecolor="#0b0f1a")
    ax.set_facecolor("#0b0f1a")
    if lab in ("spider-man", "arc reactor"):
        ax.scatter(F[:, 0], F[:, 1], s=30, color=col, alpha=0.08, linewidths=0)   # glow
    ax.scatter(F[:, 0], F[:, 1], s=5, color=col, alpha=0.95, linewidths=0)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.5, 0.955, lab, ha="center", color="white", fontsize=16, weight="bold")
    fig.text(0.5, 0.885,
             f"mean x = {s[0]:.2f}   mean y = {s[1]:.2f}\n"
             f"sd x   = {s[2]:.2f}   sd y   = {s[3]:.2f}\n"
             f"corr   = {s[4]:.2f}",
             ha="center", va="center", color="#cfd8e3", family="monospace", fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.80)
    fig.savefig(f"{fdir}/f{k:04d}.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)

out = "spiderman_to_arc_reactor.gif"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", f"{fdir}/f%04d.png",
                "-vf", "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse", out], check=True)
shutil.rmtree(fdir)
print("Saved", out, f"({len(frames)} frames)")

# ---- 5. Show the GIF in Colab / Jupyter ----------------------------------
try:
    from IPython.display import Image, display
    display(Image(filename=out))
except ImportError:
    pass
