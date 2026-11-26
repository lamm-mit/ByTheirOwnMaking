"""Schematic: stagewise expansion of concentric representational rings across general
regimes of multimodal compression and world-coupled discovery (replacing vendor-specific
perplexity labels with structural epistemic stages)."""
import os, re
import numpy as np
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_discovery_regime")
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "pdf.fonttype": 42, "svg.fonttype": "none"})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.path import Path

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT_DIR, "figures")

INK, INK2, SLATE, TEAL, PANEL, TINT = "#17211E", "#596662", "#526B75", "#13795B", "#F2F4F3", "#DCE9E4"
OA, OB, OC, OCe, GRID, WARM = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882", "#D7DDDA", "#FBF0E7"
LANG = "#DCE2DF"

STAGES = [
    ("Stage I", "Single-dialect\nsurface syntax", "Unimodal", 1, 0, 0),
    ("Stage II", "Partial bimodal\nbridging", "Paired maps", 2, 0, 0),
    ("Stage III", "Unified dialect\ncompression", r"Shared $\mathcal{Z}_0$", 8, 0, 0),
    ("Stage IV", "Compositional\nonset", "First syntheses", 8, 3, 0),
    ("Stage V", "Second ring\n& agent loops", "Verified synthesis", 8, 8, 1),
    ("Stage VI", "Basis expansion\n& instruments", r"$\mathcal{Z}_t \oplus \Delta\mathcal{Z}$", 8, 8, 2),
]

R1, R2, R3 = 10.5, 18.5, 25.5
R3N, R4 = 28.5, 37.5
def extent(nl, nc, fr): return (R4 + 3.6) if fr == 2 else (R3 + 1.5) if fr == 1 else (R2 + 3.2) if nc else (R1 + 3.0)
gap = 7.0
widths = [2 * extent(*s[3:]) for s in STAGES]
W = sum(widths) + gap * (len(STAGES) + 1)
cy = 27.5 + max(widths) / 2 + 2.0
H = cy + max(widths) / 2 + 2.5

fig = plt.figure(figsize=(7.2, 7.2 * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

def T(x, y, s, fs=7.0, c=INK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=8, **kw)
def rbox(cx, cy_, w, h, fc, ec="none", lw=0.6, r=1.0, z=3):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy_ - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))
def qcurve(p0, p1, bend, color, lw, ms=0, z=2):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0
    c = (p0 + p1) / 2 + np.array([-d[1], d[0]]) * bend * 2
    ax.add_patch(FancyArrowPatch(path=Path([p0, c, p1], [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                                 arrowstyle="-|>" if ms else "-", mutation_scale=ms, lw=lw, color=color, zorder=z, capstyle="round"))
def pol(c, r, deg):
    a = np.deg2rad(deg); return np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])

def mini(cx, nl, nc, fr):
    c = np.array([cx, cy]); rc = 4.6
    if nl > 2: ax.add_patch(Circle(c, R1, fc="none", ec=GRID, lw=0.6, zorder=0.5))
    if nc: ax.add_patch(Circle(c, R2, fc="none", ec=OC, lw=0.7, zorder=0.5))
    if fr == 1: ax.add_patch(Circle(c, R3, fc="none", ec=OCe, lw=0.9, ls=(0, (0.1, 2.4)), capstyle="round", zorder=0.5))
    if fr == 2:
        ax.add_patch(Circle(c, R3N + 4.2, fc=WARM, ec="none", zorder=0.2))
        ax.add_patch(Circle(c, R3N - 4.2, fc="white", ec="none", zorder=0.3))
        ax.add_patch(Circle(c, R3N, fc="none", ec=OC, lw=0.7, zorder=0.5))
        ax.add_patch(Circle(c, R4, fc="none", ec=OCe, lw=0.9, ls=(0, (0.1, 2.4)), capstyle="round", zorder=0.5))
    ax.add_patch(Circle(c, rc + 1.3, fc=TINT, ec="none", zorder=1))
    ax.add_patch(Circle(c, rc, fc=TEAL, ec="white", lw=0.9, zorder=3))
    g = np.array([[-1.9, 1.3], [1.7, 1.7], [0.2, -2.1], [2.4, -0.6], [-2.3, -1.0]]) + c
    for a_, b_ in [(0, 1), (0, 2), (1, 3), (2, 3), (0, 4), (2, 4), (1, 2)]:
        ax.plot(*zip(g[a_], g[b_]), color="white", lw=0.5, alpha=0.75, zorder=4)
    for p in g: ax.add_patch(Circle(p, 0.62, fc="white", ec="none", zorder=5))
    lang_angles = [112.5 - 45.0 * k for k in range(8)][:nl] if nl > 2 else ([90.0] if nl == 1 else [112.5, 67.5])
    for a in lang_angles:
        p = pol(c, R1, a)
        ax.plot(*zip(pol(c, rc + 1.6, a), pol(c, R1 - 1.9, a)), color=TEAL, lw=0.8, zorder=2, solid_capstyle="round")
        rbox(p[0], p[1], 4.6, 3.8, LANG, r=1.1)
    cap_angles = [90.0 - 45.0 * k for k in range(8)][:nc]
    for a in cap_angles:
        p = pol(c, R2, a)
        qcurve(pol(c, rc + 1.4, a - 9), pol(c, R2 - 2.4, a + 1.5), -0.06, OA, 0.9, ms=4.2, z=2.5)
        rbox(p[0], p[1], 5.6, 4.2, OC, ec=OA, lw=0.6, r=1.3)
        if fr == 1:
            for da, rr, bend in [(-9, R3 + 0.3, -0.10), (8, R3 + 1.2, 0.10)]:
                q = pol(c, rr, a + da); qcurve(pol(c, R2 + 2.3, a), q, bend, OA, 0.55, z=1.5)
                ax.add_patch(Circle(q, 0.85, fc="white", ec=OA, lw=0.65, zorder=3))
    if fr == 2:
        for j in range(16):
            a = 90.0 - 22.5 * j; p = pol(c, R3N, a)
            if j % 2 == 0: qcurve(pol(c, R2 + 2.3, a - 1.5), pol(c, R3N - 2.3, a + 1.0), -0.05, OA, 0.9, ms=4.0, z=2.5)
            else: qcurve(pol(c, R2, a - 4), pol(c, R3N - 2.3, a + 1.0), -0.06, OA, 0.9, ms=4.0, z=2.5)
            ax.add_patch(FancyBboxPatch((p[0] - 2.5, p[1] - 1.9), 5.0, 3.8, boxstyle="round,pad=0,rounding_size=1.2",
                                        fc="white", ec=OB, lw=0.75, ls=(0, (1.5, 1.1)), zorder=3))
            ax.text(p[0], p[1] - 0.1, "+", fontsize=5.6, color=OB, fontweight="bold", ha="center", va="center", zorder=4)
            for da, rr, bend in [(-5.5, R4 + 0.4, -0.10), (5.5, R4 + 1.4, 0.10)]:
                q = pol(c, rr, a + da); qcurve(pol(c, R3N + 2.1, a), q, bend, OA, 0.5, z=1.5)
                ax.add_patch(Circle(q, 0.75, fc="white", ec=OA, lw=0.6, zorder=3))

x = gap; xs = []
for (stg, mile, sub, nl, nc, fr), w in zip(STAGES, widths):
    cx = x + w / 2; xs.append(cx); mini(cx, nl, nc, fr); x += w + gap

ya = 27.5
ax.add_patch(FancyArrowPatch((xs[0] - 12, ya), (xs[-1] + 28, ya), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK2, zorder=3))
for cx, (stg, mile, sub, nl, nc, fr) in zip(xs, STAGES):
    hot = fr > 0
    ax.add_patch(Circle((cx, ya), 1.25, fc=OA if hot else SLATE, ec="white", lw=0.8, zorder=5))
    ax.plot([cx, cx], [ya + 1.6, cy - extent(nl, nc, fr) - 1.2], color=GRID, lw=0.6, ls=(0, (1.2, 1.8)), zorder=1)
    T(cx, ya - 4.8, stg, fs=7.0, c=OB if hot else INK, fontweight="normal")
    T(cx, ya - 11.6, mile, fs=6.2, c=INK, linespacing=1.1)
    T(cx, ya - 18.4, sub, fs=5.8, c=INK2)

T((xs[0] + xs[-1]) / 2, 2.5, r"Increasing multimodal compression, cross-dialect alignment, and world-verified epistemic coupling $\longrightarrow$",
  fs=6.2, c=INK2)

lx = 6.0; ly = H - 5.0
rbox(lx, ly, 4.6, 3.8, LANG, r=1.1); T(lx + 4.2, ly, "scientific dialect in corpus", fs=5.8, c=INK2, ha="left")
rbox(lx, ly - 5.6, 5.6, 4.2, OC, ec=OA, lw=0.6, r=1.3); T(lx + 4.2, ly - 5.6, "emergent second-ring capability", fs=5.8, c=INK2, ha="left")
ax.add_patch(Circle((lx, ly - 11.2), 0.85, fc="white", ec=OA, lw=0.65, zorder=3)); T(lx + 4.2, ly - 11.2, "open epistemic frontier", fs=5.8, c=INK2, ha="left")
ax.add_patch(FancyBboxPatch((lx - 2.5, ly - 16.8 - 1.9), 5.0, 3.8, boxstyle="round,pad=0,rounding_size=1.2",
                            fc="white", ec=OB, lw=0.75, ls=(0, (1.5, 1.1)), zorder=3))
ax.text(lx, ly - 16.9, "+", fontsize=5.6, color=OB, fontweight="bold", ha="center", va="center", zorder=4)
T(lx + 4.2, ly - 16.8, "next-ring capability (instrument & basis expansion)", fs=5.8, c=INK2, ha="left")

stem = os.path.join(FIG_DIR, "Fig_epistemic_ring_progression")
for ext in ("png", "pdf"):
    fig.savefig(f"{stem}.{ext}", dpi=300, facecolor="white")
print("Saved", stem)
