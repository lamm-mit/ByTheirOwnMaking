"""Figure: many scientific languages, one shared learned representation.
(a) separate languages with hand-built converters between a few pairs; (b) every modality encodes into and decodes from
one learned space in which reasoning happens. Same style as the blog figures (Arial-metric sans, LaTeX only for symbols)."""
import numpy as np, re, textwrap
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "pdf.fonttype": 42, "svg.fonttype": "none"})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Polygon, Rectangle, Ellipse, Arc

INK, INK2, SLATE, TEAL, PANEL, TINT = "#17211E", "#596662", "#526B75", "#13795B", "#F2F4F3", "#DCE9E4"
OA, OB, OC, OCe = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882"
GRID = "#D7DDDA"

W, H = 180, 112
fig = plt.figure(figsize=(7.2, 7.2 * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

def T(x, y, s, fs=7.5, c=INK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=8, **kw)
def plabel(x, y, s): T(x, y, s, fs=9.2, ha="left", fontweight="normal")
def rbox(x, y, w, h, fc, ec="none", lw=0.7, r=1.2, z=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls); ax.add_patch(p); return p
def arrow(p0, p1, color=INK2, lw=0.8, ms=6, style="-|>", ls="-", z=4, rad=0.0, shrinkA=0, shrinkB=0):
    p = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls, zorder=z,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=shrinkA, shrinkB=shrinkB); ax.add_patch(p); return p

# ------------------------------------------------------------------ icons (about 9 x 7 units, centred on cx, cy)
def ic_text(cx, cy):
    rbox(cx - 3.2, cy - 4.0, 6.4, 8.0, "white", SLATE, 0.8, r=0.7, z=4)
    ax.add_patch(Rectangle((cx - 2.3, cy + 1.4), 2.2, 1.8, fc=OA, ec="none", zorder=5))
    for k, yv in enumerate(np.linspace(cy + 2.6, cy - 3.0, 5)):
        ax.plot([cx - 3.2 + (3.2 if k < 2 else 0.9), cx + 2.3], [yv, yv], color=SLATE, lw=0.6, zorder=5)
def ic_eq(cx, cy):
    T(cx, cy + 0.2, r"$W=\int F\,\mathrm{d}x$", fs=7.6, c=INK)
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
    for k, (dx, L, c) in enumerate([(1.0, 4.0, TEAL), (2.2, 5.6, SLATE), (2.2, 3.2, OA), (1.0, 6.2, SLATE)]):
        ax.plot([cx - 5.0 + dx, cx - 5.0 + dx + L], [cy + 0.6 - 1.25 * k] * 2, color=c, lw=1.0, solid_capstyle="round", zorder=5)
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

def tile(cx, cy, name, fn, w=20.0, h=15.0, fc=PANEL):
    rbox(cx - w / 2, cy - h / 2, w, h, fc, r=1.6, z=1)
    fn(cx, cy + 1.6)
    T(cx, cy - h / 2 + 2.3, name, fs=6.4, c=INK2)

# ================================================================== (a) separate languages, separate tools
plabel(1.5, H - 2.5, "(a)")
T(32.0, H - 2.5, "Separate languages, separate tools", fs=8.0, fontweight="normal")
ax_x0, ax_x1 = 2.5, 56.0
cols, rows = [14.5, 42.5], [H - 16.0, H - 38.5, H - 61.0, H - 83.5]
grid = {}
for k, (name, fn) in enumerate(MODS):
    cx, cy = cols[k % 2], rows[k // 2]
    tile(cx, cy, name, fn, w=20.5, h=15.0); grid[name] = (cx, cy)
# a few hand-built converters, most pairs never connected
for a_, b_ in [("Text", "Equations"), ("Images", "Spectra"), ("Structures", "Code")]:
    (xa, ya), (xb, yb) = grid[a_], grid[b_]
    arrow((xa + 10.5, ya), (xb - 10.5, yb), color=INK2, lw=0.7, ms=5, style="<|-|>")
for a_, b_ in [("Text", "Images"), ("Equations", "Spectra"), ("Images", "Structures"), ("Spectra", "Code"), ("Structures", "Sound"), ("Code", "Graphs"), ("Sound", "Graphs")]:
    (xa, ya), (xb, yb) = grid[a_], grid[b_]
    if ya == yb:
        ax.plot([xa + 10.5, xb - 10.5], [ya, yb], color=GRID, lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)
    else:
        ax.plot([xa, xb], [ya - 7.5, yb + 7.5], color=GRID, lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)
    T((xa + xb) / 2, (ya + yb) / 2, "?", fs=7.0, c=SLATE, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
T(28.5, 8.7, "Each converter is written by hand,", fs=6.4, c=INK2)
T(28.5, 4.5, "most pairs are never connected", fs=6.4, c=INK2)

# ================================================================== (b) one learned representation
ax.plot([58.5, 58.5], [3.0, H - 1.0], color=GRID, lw=0.8, zorder=1)
plabel(61.0, H - 2.5, "(b)")
T(121.0, H - 2.5, "One learned representation for all of them", fs=8.6, fontweight="normal")
hx, hy, R = 121.0, 56.0, 40.0
angs = np.linspace(np.pi / 2 + np.pi / 8, np.pi / 2 + np.pi / 8 - 2 * np.pi, 8, endpoint=False)
tiles_b = []
for (name, fn), a in zip(MODS, angs):
    cx, cy = hx + R * np.cos(a) * 1.25, hy + R * np.sin(a) * 0.95
    tile(cx, cy, name, fn, w=20.5, h=15.0); tiles_b.append((cx, cy))
# the shared representation: a disc holding a graph of learned symbols
rc = 16.5
ax.add_patch(Circle((hx, hy), rc + 3.0, fc=TINT, ec="none", zorder=1))
ax.add_patch(Circle((hx, hy), rc, fc=TEAL, ec="white", lw=1.4, zorder=3))
rng = np.random.default_rng(7)
nodes = np.array([[0, 0], [-9.0, 5.5], [8.5, 6.5], [-7.0, -8.0], [8.0, -7.0], [0.5, 10.5], [-0.5, -11.0], [-12.0, -1.5], [12.0, 0.5]]) + [hx, hy]
glyphs = [None, r"$\Sigma$", r"$\partial$", r"$\psi$", r"$\{\,\}$", r"$\lambda$", r"$\langle\rangle$", r"$\otimes$", r"$\cong$"]
edges = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 5), (2, 5), (3, 6), (4, 6), (1, 7), (3, 7), (2, 8), (4, 8), (1, 3), (2, 4)]
for a_, b_ in edges:
    w = rng.uniform(0.3, 1.0)
    ax.plot(*zip(nodes[a_], nodes[b_]), color="white", lw=0.4 + 1.1 * w, alpha=0.45 + 0.45 * w, zorder=4, solid_capstyle="round")
for i, (p, g) in enumerate(zip(nodes, glyphs)):
    if i == 0:
        ax.add_patch(Circle(p, 5.6, fc=TEAL, ec="none", zorder=5))
        T(p[0], p[1] + 1.6, "Shared", fs=6.2, c="white", fontweight="bold"); T(p[0], p[1] - 1.9, "representation", fs=6.2, c="white", fontweight="bold")
        continue
    ax.add_patch(Circle(p, 2.0, fc=TEAL, ec="white", lw=0.7, zorder=5))
    T(p[0], p[1] + 0.1, g, fs=5.8, c="white")
# encode (solid) and decode (dashed) between every modality and the space
for (cx, cy) in tiles_b:
    d = np.array([hx - cx, hy - cy]); L = np.hypot(*d); u = d / L; n = np.array([-u[1], u[0]])
    # start at the tile edge, end at the tinted halo
    t_edge = min(10.25 / max(abs(u[0]), 1e-6), 7.5 / max(abs(u[1]), 1e-6))
    p0 = np.array([cx, cy]) + u * (t_edge + 0.8); p1 = np.array([hx, hy]) - u * (rc + 3.8)
    off = 1.3
    arrow(tuple(p0 + n * off), tuple(p1 + n * off), color=TEAL, lw=0.9, ms=6)
    arrow(tuple(p1 - n * off), tuple(p0 - n * off), color=TEAL, lw=0.8, ms=6, ls=(0, (2.2, 1.6)))
# legend
lx, ly = 63.0, 4.5
arrow((lx, ly + 4.2), (lx + 8, ly + 4.2), color=TEAL, lw=0.9, ms=6); T(lx + 9.5, ly + 4.2, "read any language into the space", fs=6.4, c=INK2, ha="left")
arrow((lx, ly), (lx + 8, ly), color=TEAL, lw=0.8, ms=6, ls=(0, (2.2, 1.6))); T(lx + 9.5, ly, "write any language out of it", fs=6.4, c=INK2, ha="left")
T(146.0, ly + 4.2, "Reasoning happens in the shared space:", fs=6.4, c=INK2)
T(146.0, ly, "a relationship found in one language carries into all", fs=6.4, c=INK2)

stem = "Fig_shared_representation"
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
s = open(f"{stem}.svg").read()
open(f"{stem}.svg", "w").write(re.sub(r'font-family:\s*[^;"\']+', "font-family: Arial, Helvetica, sans-serif", s))
print("saved")
