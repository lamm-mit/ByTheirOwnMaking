"""General conceptual architecture of the Discovery Regime (refined from discovery_regime_overview.py
to replace vendor-specific data kinks with the theoretical passive-plateau -> world-coupled RSI
compression trajectory L(Z_t))."""
import os, re
import numpy as np
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_discovery_regime")
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "cm", "pdf.fonttype": 42})
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Polygon, Rectangle, Ellipse, Wedge
import matplotlib.patheffects as pe

def brentq(fn, a, b, tol=1e-9, max_iter=80):
    fa, fb = fn(a), fn(b)
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        fm = fn(m)
        if abs(fm) < tol or 0.5 * (b - a) < tol:
            return m
        if fa * fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT_DIR, "figures")

INK, INK2, SLATE, TEAL, PANEL, TINT = "#17211E", "#596662", "#526B75", "#13795B", "#F2F4F3", "#DCE9E4"
OA, OB, OC, OCe = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882"
GRID = "#D7DDDA"; BG = "#FFFFFF"; WARM = "#FBF0E7"

W, H = 250.0, 150.0
PXW = 3000; FS = 1.74
fig = plt.figure(figsize=(12.5, 12.5 * H / W), dpi=PXW / 12.5)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
fig.patch.set_facecolor(BG)

def T(x, y, s, fs=7.5, c=INK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=8, **kw)
def rbox(x, y, w, h, fc, ec="none", lw=0.7, r=1.2, z=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls); ax.add_patch(p); return p
def arrow(p0, p1, color=INK2, lw=0.8, ms=6, style="-|>", ls="-", z=4, rad=0.0, shrinkA=0, shrinkB=0):
    p = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls, zorder=z,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=shrinkA, shrinkB=shrinkB); ax.add_patch(p); return p

def ic_text(cx, cy):
    rbox(cx - 3.2, cy - 4.0, 6.4, 8.0, "white", SLATE, 0.8, r=0.7, z=4)
    ax.add_patch(Rectangle((cx - 2.3, cy + 1.4), 2.2, 1.8, fc=OA, ec="none", zorder=5))
    for k, yv in enumerate(np.linspace(cy + 2.6, cy - 3.0, 5)):
        ax.plot([cx - 3.2 + (3.2 if k < 2 else 0.9), cx + 2.3], [yv, yv], color=SLATE, lw=0.6, zorder=5)
def ic_eq(cx, cy): T(cx, cy + 0.2, r"$W=\int F\,\mathrm{d}x$", fs=6.6, c=INK)
def ic_image(cx, cy):
    rbox(cx - 5.0, cy - 3.6, 10.0, 7.2, "white", SLATE, 0.8, r=0.6, z=4)
    rng = np.random.default_rng(3)
    for _ in range(14):
        x_, y_ = cx - 4.2 + rng.uniform(0, 8.4), cy - 2.9 + rng.uniform(0, 5.8)
        ax.add_patch(Circle((x_, y_), rng.uniform(0.25, 0.6), fc=OCe, ec="none", zorder=5))
    ax.plot([cx - 4.6, cx - 2.4, cx - 1.0, cx + 1.2, cx + 2.4], [cy - 1.0, cy - 0.2, cy - 1.6, cy - 0.6, cy - 1.8], color=OB, lw=0.9, zorder=6)
    ax.plot([cx + 1.6, cx + 4.2], [cy - 3.0, cy - 3.0], color=INK, lw=1.0, zorder=6)
def ic_spectrum(cx, cy):
    ax.plot([cx - 4.5, cx - 4.5, cx + 4.8], [cy + 3.4, cy - 3.2, cy - 3.2], color=SLATE, lw=0.7, zorder=4)
    x = np.linspace(cx - 4.2, cx + 4.5, 160); y = cy - 3.0
    for mu, a, s in [(cx - 2.6, 4.6, 0.35), (cx - 0.6, 2.4, 0.3), (cx + 1.6, 5.6, 0.4), (cx + 3.3, 1.8, 0.3)]:
        y = y + a * np.exp(-((x - mu) / s) ** 2)
    ax.plot(x, y, color=OA, lw=1.0, zorder=5)
def ic_structure(cx, cy):
    t = np.linspace(0, 2 * np.pi * 1.5, 60); r = 2.2
    xs = cx - 4.5 + 9.0 * t / t.max(); ys = cy + r * np.sin(t); zs = np.cos(t)
    order = np.argsort(zs)
    ax.plot(xs, ys, color=SLATE, lw=0.8, zorder=4, alpha=0.6)
    for i in order[::6]:
        ax.add_patch(Circle((xs[i], ys[i]), 0.9, fc=[OA, SLATE, OB][i % 3], ec="white", lw=0.3, zorder=5 + 0.01 * zs[i]))
def ic_code(cx, cy):
    rbox(cx - 5.0, cy - 3.6, 10.0, 7.2, "white", SLATE, 0.8, r=0.6, z=4)
    ax.plot([cx - 5.0, cx + 5.0], [cy + 1.8, cy + 1.8], color=SLATE, lw=0.5, zorder=5)
    for k, (dx, L_, c) in enumerate([(1.0, 4.0, TEAL), (2.2, 5.6, SLATE), (2.2, 3.2, OA), (1.0, 6.2, SLATE)]):
        ax.plot([cx - 5.0 + dx, cx - 5.0 + dx + L_], [cy + 0.6 - 1.25 * k] * 2, color=c, lw=1.0, solid_capstyle="round", zorder=5)
def ic_sound(cx, cy):
    x = np.linspace(cx - 4.8, cx + 1.0, 120)
    ax.plot(x, cy + 2.2 * np.sin(1.8 * (x - cx)) * np.exp(-0.08 * (x - cx + 2) ** 2), color=SLATE, lw=0.9, zorder=5)
    ax.add_patch(Ellipse((cx + 2.6, cy - 1.8), 2.4, 1.6, angle=-20, fc=INK, ec="none", zorder=5))
    ax.plot([cx + 3.6, cx + 3.6], [cy - 1.6, cy + 3.2], color=INK, lw=1.0, zorder=5)
    ax.plot([cx + 3.6, cx + 5.4, cx + 5.4], [cy + 3.2, cy + 2.4, cy + 1.0], color=INK, lw=1.0, zorder=5)
def ic_graph(cx, cy):
    P = np.array([[0, 0], [-3.6, 2.4], [3.4, 2.6], [-2.6, -2.8], [3.0, -2.2], [0.4, 3.6]]) + [cx, cy]
    for a, b in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 5), (3, 4)]:
        ax.plot(*zip(P[a], P[b]), color=SLATE, lw=0.7, zorder=4)
    for i, p in enumerate(P): ax.add_patch(Circle(p, 0.9 if i else 1.2, fc=[TEAL, OA, SLATE][i % 3], ec="white", lw=0.3, zorder=5))

MODS = [("Text", ic_text), ("Equations", ic_eq), ("Images", ic_image), ("Spectra", ic_spectrum),
        ("Structures", ic_structure), ("Code", ic_code), ("Sound", ic_sound), ("Graphs", ic_graph)]

def node(p, r, fc, ec="white", lw=0.3, z=6): ax.add_patch(Circle(p, r, fc=fc, ec=ec, lw=lw, zorder=z))
def em_hypothesis(cx, cy):
    P = np.array([[-4.2, -1.6], [-1.4, 2.0], [1.6, -1.8], [4.4, 1.6]]) + [cx, cy]
    for a, b in [(0, 1), (1, 2), (0, 2)]: ax.plot(*zip(P[a], P[b]), color=SLATE, lw=0.7, zorder=5)
    ax.plot(*zip(P[1], P[3]), color=OA, lw=0.9, ls=(0, (1.6, 1.2)), zorder=5); ax.plot(*zip(P[2], P[3]), color=OA, lw=0.9, ls=(0, (1.6, 1.2)), zorder=5)
    for i, p in enumerate(P): node(p, 1.0, OA if i == 3 else SLATE)
def em_law(cx, cy):
    ax.plot([cx - 4.6, cx - 4.6, cx + 4.8], [cy + 3.0, cy - 2.8, cy - 2.8], color=SLATE, lw=0.6, zorder=5)
    x = np.linspace(cx - 4.0, cx + 4.4, 60); f = lambda v: cy - 2.3 + 4.6 * (1 - np.exp(-0.42 * (v - cx + 4.0)))
    rng = np.random.default_rng(5)
    for xv in np.linspace(cx - 3.6, cx + 4.0, 9): node((xv, f(xv) + rng.normal(0, 0.45)), 0.42, SLATE, ec="none")
    ax.plot(x, f(x), color=OA, lw=1.0, zorder=7)
def em_domain(cx, cy):
    ax.add_patch(Circle((cx - 2.2, cy), 3.0, fc="none", ec=SLATE, lw=0.7, ls=(0, (1.6, 1.2)), zorder=5))
    for dx, dy in [(-3.2, 0.8), (-1.6, 1.3), (-2.4, -1.2), (-0.9, -0.5)]: node((cx + dx, cy + dy), 0.55, TEAL, ec="none")
    arrow((cx + 0.2, cy + 0.2), (cx + 3.4, cy + 0.9), color=OA, lw=0.8, ms=4.5, z=6)
    for dx, dy in [(4.4, 1.2), (3.6, -1.6), (5.2, -0.6)]: node((cx + dx, cy + dy), 0.6, OA, ec="none")
def em_inverse(cx, cy):
    for r_, c in [(2.5, OA), (1.6, "white"), (0.8, OA)]: ax.add_patch(Circle((cx - 3.9, cy), r_, fc=c, ec=OA, lw=0.6, zorder=5))
    arrow((cx - 0.9, cy), (cx + 1.3, cy), color=INK2, lw=0.8, ms=4.5, z=6)
    P = np.array([[2.6, -1.2], [4.5, -1.2], [6.4, -1.2], [3.55, 1.2], [5.45, 1.2]]) + [cx, cy]
    for a, b in [(0, 1), (1, 2), (3, 4), (0, 3), (1, 3), (1, 4), (2, 4)]: ax.plot(*zip(P[a], P[b]), color=SLATE, lw=0.55, zorder=5)
    for i, p in enumerate(P): node(p, 0.7, TEAL if i in (1, 3) else SLATE)
def em_tool(cx, cy):
    rbox(cx - 4.6, cy - 3.0, 9.2, 6.0, "white", SLATE, 0.7, r=0.5, z=5)
    ax.plot([cx - 4.6, cx + 4.6], [cy + 1.7, cy + 1.7], color=SLATE, lw=0.45, zorder=6)
    for k, (L_, c) in enumerate([(2.6, TEAL), (3.4, SLATE), (2.0, SLATE)]):
        ax.plot([cx - 3.7, cx - 3.7 + L_], [cy + 0.6 - 1.15 * k] * 2, color=c, lw=0.9, solid_capstyle="round", zorder=6)
    ax.add_patch(Polygon([[cx + 1.3, cy + 0.9], [cx + 1.3, cy - 2.1], [cx + 3.7, cy - 0.6]], closed=True, fc=OA, ec="none", zorder=6))
def em_language(cx, cy): T(cx, cy + 0.1, r"$\langle\,\bowtie\,|\,\star\,\rangle$", fs=8.2, c=OB)
def em_translate(cx, cy):
    ax.add_patch(Ellipse((cx - 5.6, cy - 1.7), 2.0, 1.4, angle=-20, fc=INK, ec="none", zorder=6))
    ax.plot([cx - 4.75, cx - 4.75], [cy - 1.5, cy + 2.6], color=INK, lw=0.9, zorder=6)
    ax.plot([cx - 4.75, cx - 3.3, cx - 3.3], [cy + 2.6, cy + 2.0, cy + 0.9], color=INK, lw=0.9, zorder=6)
    arrow((cx - 2.5, cy), (cx + 0.5, cy), color=OA, lw=0.8, ms=4.5, z=6, style="<|-|>")
    t = np.linspace(0, 2 * np.pi * 1.0, 40); xs = cx + 1.6 + 4.6 * t / t.max(); ys = cy + 1.6 * np.sin(t)
    ax.plot(xs, ys, color=SLATE, lw=0.7, zorder=5, alpha=0.7)
    for j, i in enumerate([0, 10, 20, 29, 39]): node((xs[i], ys[i]), 0.72, [OA, SLATE, OB][j % 3])

def scaled(fn, cx, cy, sc, fsc=1.6):
    n_p, n_l, n_t = len(ax.patches), len(ax.lines), len(ax.texts)
    fn(cx, cy)
    tr = Affine2D().translate(-cx, -cy).scale(sc).translate(cx, cy) + ax.transData
    for art in list(ax.patches[n_p:]) + list(ax.lines[n_l:]): art.set_transform(tr)
    for t_ in ax.texts[n_t:]: t_.set_fontsize(t_.get_fontsize() * sc * fsc)
def pol(c, r, deg): a = np.deg2rad(deg); return np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])
def qcurve(p0, p1, bend, color, lw, ms=0, z=2, alpha=1.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0
    c = (p0 + p1) / 2 + np.array([-d[1], d[0]]) * bend * 2
    ax.add_patch(FancyArrowPatch(path=Path([p0, c, p1], [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                                 arrowstyle="-|>" if ms else "-", mutation_scale=ms, lw=lw, color=color, zorder=z, capstyle="round", alpha=alpha))
def mix(c0, c1, f): a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1)); return tuple(a + (b - a) * f)

k = 1.0
rc, R1, R2 = 7.6, 19.5, 33.5
R3, R5 = 53.5, 65.0
core = np.array([W - R5 - 8.5, H * 0.5])
SLOT = 146.0
def L(x, y, s_, fs=5.4, c=INK, ha="center", va="center", **kw):
    return ax.text(x, y, s_, fontsize=fs * FS, color=c, ha=ha, va=va, zorder=9, **kw)

# Smooth theoretical compression & discovery bifurcation curve L(Z_t)
E = pol(core, rc + 2.0 * k, SLOT)
xs, ytop = 0.05 * W, 0.875 * H
u_grid = np.linspace(0.0, 1.0, 700)
# Theoretical curve: initial unimodal drop -> passive corpus saturation plateau -> world-coupled RSI plunge!
def theory_v(u):
    v_raw = 1.0 - 0.28 * (1.0 - np.exp(-u / 0.16)) - 0.06 * u - 0.66 * (np.log1p(np.exp((u - 0.72) / 0.065)) / np.log1p(np.exp(0.28 / 0.065)))
    return (v_raw - v_raw[-1]) / (v_raw[0] - v_raw[-1]) if isinstance(u, np.ndarray) else v_raw

v_vals = theory_v(u_grid)
cx_ = xs + u_grid * (E[0] - xs)
cy_ = E[1] + v_vals * (ytop - E[1])

def eval_xy(u_pt):
    idx = int(np.clip(round(u_pt * (len(u_grid) - 1)), 0, len(u_grid) - 1))
    return cx_[idx], cy_[idx]

# Warm background field for the Discovery Regime
y_disc = E[1] + 0.30 * (ytop - E[1])
cm = LinearSegmentedColormap.from_list("warm", [BG, mix(BG, OC, 0.55), mix(BG, OC, 1.0)])
ax.imshow(np.linspace(0, 1, 256)[:, None] ** 1.15, extent=(0, W, 0, y_disc), origin="upper", aspect="auto", cmap=cm, zorder=0, interpolation="bicubic")

LANGNAME = {ic_text: "Text", ic_eq: "Equations", ic_code: "Code", ic_image: "Images",
            ic_spectrum: "Spectra", ic_structure: "Structures", ic_sound: "Sound", ic_graph: "Graphs"}
TRIB = [(ic_text, 0.065, 0.50, 0.12), (ic_eq, 0.130, 0.27, 0.22), (ic_code, 0.195, 0.52, 0.33),
        (ic_image, 0.255, 0.25, 0.43), (ic_spectrum, 0.315, 0.50, 0.53), (ic_structure, 0.375, 0.25, 0.62),
        (ic_sound, 0.430, 0.47, 0.71), (ic_graph, 0.480, 0.27, 0.80)]
fx_max = min(0.48, (core[0] - R5 - 9.0 * k) / W)
for fn, fx, fy, uj in TRIB:
    fx = 0.065 + (fx - 0.065) * (fx_max - 0.065) / (0.48 - 0.065)
    p0 = np.array([fx * W, fy * H]); p1 = np.array(eval_xy(uj)); s_ic = 0.95 * k
    a0 = p0 + [0, 5.2 * s_ic]
    c1 = a0 + [0, 0.62 * (p1[1] - a0[1])]; c2 = p1 - [0.55 * (p1[0] - a0[0]), 0.0]
    c2[1] = p1[1] - 0.10 * (p1[1] - a0[1])
    ax.add_patch(FancyArrowPatch(path=Path([a0, c1, c2, p1], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                                 arrowstyle="-", lw=1.5, color=SLATE, alpha=0.55, zorder=2, capstyle="round"))
    ax.add_patch(Circle(a0, 0.55, fc=SLATE, ec="none", zorder=3))
    scaled(fn, p0[0], p0[1], s_ic)
    L(p0[0], p0[1] - 6.6, LANGNAME[fn], fs=5.2, c=INK2)

for i in range(len(u_grid) - 1):
    u = i / (len(u_grid) - 2)
    ax.plot(cx_[i:i + 2], cy_[i:i + 2], color=mix(SLATE, TEAL, np.clip((u - 0.55) / 0.45, 0, 1)),
            lw=2.6 + 4.6 * u ** 1.4, solid_capstyle="round", zorder=4)
for u_node in np.linspace(0.0, 0.92, 10):
    px, py = eval_xy(u_node)
    ax.add_patch(Circle((px, py), 1.05 + 0.75 * u_node, fc=mix(SLATE, TEAL, np.clip((u_node - 0.55) / 0.45, 0, 1)),
                        ec=BG, lw=1.6, zorder=5))

# Rings
ax.add_patch(Circle(core, R1, fc="none", ec=GRID, lw=1.3, zorder=0.6))
ax.add_patch(Circle(core, R2, fc="none", ec=OC, lw=1.5, zorder=0.6))
ax.add_patch(Wedge(core, R3 + 6.6, 0, 360, width=13.2, fc=WARM, ec="none", zorder=0.3))
ax.add_patch(Circle(core, R3, fc="none", ec=OC, lw=1.5, zorder=0.6))
ax.add_patch(Circle(core, R5, fc="none", ec=OCe, lw=2.0, ls=(0, (0.1, 2.7)), capstyle="round", zorder=0.6))
ax.add_patch(Circle(core, rc + 2.0 * k, fc=TINT, ec="none", zorder=3))
ax.add_patch(Circle(core, rc, fc=TEAL, ec="white", lw=2.4, zorder=6))

rng = np.random.default_rng(7)
ga = np.deg2rad([147, 100, 55, 12, -33, -78, -122, -165])
nodes = np.vstack([[0, 0], np.c_[np.cos(ga), np.sin(ga)] * 4.9 * k]) + core
edges = [(i, i % 8 + 1) for i in range(1, 9)] + [(0, 1), (0, 3), (0, 4), (0, 6), (0, 7), (2, 5), (1, 6), (3, 8)]
for a_, b_ in edges:
    w_ = rng.uniform(0.3, 1.0)
    ax.plot(*zip(nodes[a_], nodes[b_]), color="white", lw=0.8 + 1.6 * w_, alpha=0.45 + 0.45 * w_, zorder=7, solid_capstyle="round")
for i, p in enumerate(nodes):
    ax.add_patch(Circle(p, (1.25 if i else 1.0) * k, fc="white" if i == 0 else TEAL, ec="white", lw=1.2, zorder=8))
for p, g in zip(nodes[1:], [r"$\Sigma$", r"$\lambda$", r"$\partial$", r"$\cong$", r"$\psi$", r"$\otimes$", r"$\langle\rangle$", r"$\{\,\}$"]):
    ax.text(p[0], p[1] + 0.05, g, fontsize=5.6 * k, color="white", ha="center", va="center", zorder=9)

lang_ang = [SLOT - 40.0 - 40.0 * j for j in range(8)]
TWc, THc = 10.6 * k, 8.2 * k
for (name, fn), a in zip(MODS, lang_ang):
    p = pol(core, R1, a)
    ax.plot(*zip(pol(core, rc + 2.4 * k, a), pol(core, R1 - 4.6 * k, a)), color=TEAL, lw=2.0, zorder=3, solid_capstyle="round")
    rbox(p[0] - TWc / 2, p[1] - THc / 2, TWc, THc, "#FAFBFA", ec=GRID, lw=0.9, r=2.0 * k, z=3.5)
    scaled(fn, p[0], p[1], 0.60 * k)

cap_ang = [SLOT - 60.0 - 40.0 * j for j in range(7)]
EMS = [em_hypothesis, em_law, em_domain, em_inverse, em_tool, em_language, em_translate]
CWc, CHc = 13.2 * k, 9.4 * k
for fn, a in zip(EMS, cap_ang):
    p = pol(core, R2, a)
    qcurve(pol(core, rc + 2.0 * k, a + 7), pol(core, R2 - 5.6 * k, a - 1.5), 0.055, OA, 2.6, ms=12, z=3.2)
    ax.add_patch(Circle(pol(core, rc + 2.0 * k, a + 7), 1.25 * k, fc=OA, ec="white", lw=1.2, zorder=6.5))
    rbox(p[0] - CWc / 2, p[1] - CHc / 2, CWc, CHc, "#FFFBF7", ec=OA, lw=1.3, r=2.6 * k, z=3.5)
    scaled(fn, p[0], p[1], 0.80 * k)

for a in [SLOT - 80.0 - 40.0 * j for j in range(6)]:
    for da in (-6.0, 0.0, 6.0):
        ax.add_patch(Circle(pol(core, R2, a + da), 0.95, fc=OA, ec="white", lw=0.9, zorder=3.4))

IMAG = ["Self-driving\nlaboratories", "New\nmathematics", "Materials\non demand",
        "Theories that\nunify fields", "Whole-cell\ndesign", "Instruments\nit invents", "Science that\nwrites itself"]
IW, IH = 19.0, 8.6
for j, name in enumerate(IMAG):
    a = SLOT - 45.0 * (j + 1); p = pol(core, R3, a)
    a2 = min(cap_ang, key=lambda c_: abs(((c_ - a + 180) % 360) - 180))
    qcurve(pol(core, R2 + 6.0, a2), pol(core, R3 - 5.6, a), 0.05, OA, 2.2, ms=11, z=3.2)
    ax.add_patch(FancyBboxPatch((p[0] - IW / 2, p[1] - IH / 2), IW, IH, boxstyle="round,pad=0,rounding_size=2.4",
                                fc="white", ec=OB, lw=1.5, ls=(0, (2.2, 1.6)), zorder=3.5))
    L(p[0], p[1], name, fs=5.3, c=OB, fontweight="normal", linespacing=1.12)
    for da, rr, bend in [(-6.0, R5 + 0.6, 0.10), (6.0, R5 + 1.8, -0.10)]:
        q = pol(core, rr, a + da); qcurve(pol(core, R3 + 5.2, a), q, bend, OA, 1.2, z=1.5)
        ax.add_patch(Circle(q, 0.95, fc=BG, ec=OA, lw=1.4, zorder=3))

Rout = R5 + 5.5; ENT = 158.0; LB_, LC_, LD_ = 95.0, 8.0, 10.0; R_END = rc + 6.0
sm5 = lambda u: np.clip(u, 0, 1) ** 3 * (10 - 15 * np.clip(u, 0, 1) + 6 * np.clip(u, 0, 1) ** 2)
def spiral(rho, ds=0.05):
    sl = np.arange(0.0, LB_ + LC_ + LD_ + ds, ds)
    kap = (1.0 / Rout + (1.0 / rho - 1.0 / Rout) * sm5(sl / LB_)) * (1.0 - sm5((sl - LB_ - LC_) / LD_))
    hd = np.pi / 2.0 + np.cumsum(kap) * ds
    P_ = np.column_stack([Rout + np.cumsum(np.cos(hd)) * ds, np.cumsum(np.sin(hd)) * ds])
    return P_, float(hd[-1])
def miss(rho):
    P_, h_ = spiral(rho)
    return float(np.cos(h_) * (-P_[-1, 1]) - np.sin(h_) * (-P_[-1, 0]))
rs_ = np.arange(45.0, 9.0, -0.5); ms_ = [miss(float(r_)) for r_ in rs_]
j_ = next(i for i in range(len(rs_) - 1) if ms_[i] * ms_[i + 1] <= 0)
RHO = brentq(miss, float(rs_[j_ + 1]), float(rs_[j_]))
SP, _ = spiral(RHO)
RT = float(np.hypot(SP[-1, 0], SP[-1, 1]))
rot = float(np.deg2rad(ENT) - np.arctan2(SP[-1, 1], SP[-1, 0]))
cr_, sr_ = float(np.cos(rot)), float(np.sin(rot))
th0 = float(np.degrees(rot) % 360.0)
ue = np.array([np.cos(np.deg2rad(ENT)), np.sin(np.deg2rad(ENT))])
th_a = np.linspace(213.0, 240.0, 120); u_a = (th_a - 213.0) / 27.0
seg = [pol(core, R5 + 5.5 * sm5(u), th) for th, u in zip(th_a, u_a)]
seg += [pol(core, Rout, th) for th in np.linspace(240.0, th0 + 360.0, 2000)[1:]]
rot_mat = np.array([[cr_, sr_], [-sr_, cr_]], dtype=float)
seg += [core + np.array([ cr_ * sx - sr_ * sy, sr_ * sx + cr_ * sy ]) if False else core + np.dot(pt, rot_mat) for pt in SP]
seg += [core + ue * r_ for r_ in np.arange(RT, R_END, -0.05)[1:]]
rsi = np.asarray(seg, dtype=float)

ax.plot(rsi[:-56, 0], rsi[:-56, 1], color=OA, lw=2.0, ls=(0, (2.6, 1.9)), zorder=2.2, dash_capstyle="round")
ax.add_patch(FancyArrowPatch(tuple(rsi[-60]), tuple(rsi[-1]), arrowstyle="-|>", mutation_scale=15, lw=2.0, color=OA, zorder=6.4, shrinkA=0, shrinkB=0))
ax.add_patch(Circle(rsi[0], 1.25, fc=OA, ec="white", lw=1.2, zorder=3.2))

for dy_c, al in [(6.4, 0.55), (3.2, 1.0)]:
    ax.add_patch(Circle(core - np.array([0.0, dy_c]), rc, fc="none", ec=mix("white", TEAL, al), lw=1.9, ls=(0, (2.2, 1.5)), zorder=5.5,
                        path_effects=[pe.withStroke(linewidth=4.4, foreground="white")]))
L(126.5, 25.0, "RSI", fs=8.8, c=OB, ha="right", fontweight="normal")
L(129.5, 19.4, "world-verified recursive expansion", fs=5.2, c=OB, ha="right")

PROG = ["Acquisition of scientific languages", "Equivariant shared representation", "Emergent compositional capabilities",
        "Autonomous instrument construction", "Collective & stigmergic discovery", r"Recursive basis expansion ($\mathcal{Z}_t \hookrightarrow \mathcal{Z}_t \oplus \Delta\mathcal{Z}$)"]
mx, my, dyp = 53.0, H - 6.0, 4.4
ys_ = [my - dyp * i for i in range(len(PROG))]
ax.plot([mx, mx], [ys_[0], ys_[-1]], color=mix("white", SLATE, 0.45), lw=1.5, zorder=2, solid_capstyle="round")
for i, (lab, y_) in enumerate(zip(PROG, ys_)):
    last = i == len(PROG) - 1
    ax.add_patch(Circle((mx, y_), 1.05, fc=OA if last else mix(SLATE, TEAL, i / (len(PROG) - 2)), ec="white", lw=1.3, zorder=3))
    L(mx + 3.0, y_, lab, fs=5.5, c=OB if last else INK, ha="left")

L(xs + 6.5, ytop + 3.6, r"Description length $\mathcal{L}(\mathcal{Z}_t)$", fs=5.8, c=INK2)
L(0.22 * W, 11.5, "Discovery regime", fs=8.0, c=OB, fontweight="normal")

ky = 5.6
ax.add_patch(Circle((12.0, ky), 1.7, fc=TEAL, ec="none", zorder=3)); L(15.2, ky, r"shared representation $\mathcal{Z}_t$", fs=4.9, c=INK2, ha="left")
rbox(56.2, ky - 1.7, 5.0, 3.4, "#FFFBF7", ec=OA, lw=1.2, r=1.0, z=3); L(62.8, ky, "emergent capability", fs=4.9, c=INK2, ha="left")
ax.add_patch(FancyBboxPatch((95.0, ky - 1.7), 5.0, 3.4, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=OB, lw=1.2, ls=(0, (2.2, 1.6)), zorder=3))
L(101.8, ky, "next-ring capability", fs=4.9, c=INK2, ha="left")
ax.add_patch(Circle((138.0, ky), 0.95, fc=OA, ec="none", zorder=3)); L(140.5, ky, "swarm agent", fs=4.9, c=INK2, ha="left")
ax.add_patch(Circle(E, 2.0 * k, fc=OA, ec="white", lw=2.2, zorder=6.6))

stem = os.path.join(FIG_DIR, "Fig_discovery_regime_architecture")
fig.savefig(stem + ".png", dpi=PXW / 12.5, facecolor=BG)
fig.savefig(stem + ".pdf", facecolor=BG)
print("Saved", stem)
