"""Figure: emergence and generalization from a shared representation.
Three rings: the learned core, the languages it was trained on, and the capabilities that emerge from it, with an open
frontier beyond. Same style as the blog figures (Arial-metric sans, LaTeX only for symbols)."""
import numpy as np, re, textwrap
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "pdf.fonttype": 42, "svg.fonttype": "none"})
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Polygon, Rectangle, Ellipse, Arc

INK, INK2, SLATE, TEAL, PANEL, TINT = "#17211E", "#596662", "#526B75", "#13795B", "#F2F4F3", "#DCE9E4"
OA, OB, OC, OCe = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882"
GRID = "#D7DDDA"


W, H = 228, 183
fig = plt.figure(figsize=(7.2, 7.2 * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
WARM = "#FBF0E7"

def T(x, y, s, fs=7.5, c=INK, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=8, **kw)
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
    T(cx, cy + 0.2, r"$W=\int F\,\mathrm{d}x$", fs=6.6, c=INK)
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
    rbox(cx - w / 2, cy - h / 2, w, h, fc, r=3.4, z=1)
    fn(cx, cy + 1.6)
    T(cx, cy - h / 2 + 2.4, name, fs=6.0, c=INK2)


# ------------------------------------------------------------------ icons for the emergent capabilities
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
    for dx, dy in [(-3.2, 0.8), (-1.6, 1.3), (-2.4, -1.2), (-0.9, -0.5)]: node((cx - 0 + dx, cy + dy), 0.55, TEAL, ec="none")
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
    for k, (L, c) in enumerate([(2.6, TEAL), (3.4, SLATE), (2.0, SLATE)]):
        ax.plot([cx - 3.7, cx - 3.7 + L], [cy + 0.6 - 1.15 * k] * 2, color=c, lw=0.9, solid_capstyle="round", zorder=6)
    ax.add_patch(Polygon([[cx + 1.3, cy + 0.9], [cx + 1.3, cy - 2.1], [cx + 3.7, cy - 0.6]], closed=True, fc=OA, ec="none", zorder=6))
def em_language(cx, cy):
    T(cx, cy + 0.1, r"$\langle\,\bowtie\,|\,\star\,\rangle$", fs=8.2, c=OB)
def em_translate(cx, cy):
    ax.add_patch(Ellipse((cx - 5.6, cy - 1.7), 2.0, 1.4, angle=-20, fc=INK, ec="none", zorder=6))
    ax.plot([cx - 4.75, cx - 4.75], [cy - 1.5, cy + 2.6], color=INK, lw=0.9, zorder=6)
    ax.plot([cx - 4.75, cx - 3.3, cx - 3.3], [cy + 2.6, cy + 2.0, cy + 0.9], color=INK, lw=0.9, zorder=6)
    arrow((cx - 2.5, cy), (cx + 0.5, cy), color=OA, lw=0.8, ms=4.5, z=6, style="<|-|>")
    t = np.linspace(0, 2 * np.pi * 1.0, 40); xs = cx + 1.6 + 4.6 * t / t.max(); ys = cy + 1.6 * np.sin(t)
    ax.plot(xs, ys, color=SLATE, lw=0.7, zorder=5, alpha=0.7)
    for j, i in enumerate([0, 10, 20, 29, 39]): node((xs[i], ys[i]), 0.72, [OA, SLATE, OB][j % 3])
def em_analogy(cx, cy):
    A = np.array([[-5.2, -1.8], [-3.6, 2.0], [-1.8, -1.6]]) + [cx, cy]; B = np.array([[1.8, -1.6], [3.6, 2.0], [5.2, -1.8]]) + [cx, cy]
    for P, c in [(A, SLATE), (B, OA)]:
        for a, b in [(0, 1), (1, 2), (0, 2)]: ax.plot(*zip(P[a], P[b]), color=c, lw=0.7, zorder=5)
        for p in P: node(p, 0.85, c)
    T(cx, cy + 0.2, r"$\cong$", fs=7.4, c=INK)

def scaled(fn, cx, cy, sc):
    """draw an icon enlarged about its own centre"""
    n_p, n_l, n_t = len(ax.patches), len(ax.lines), len(ax.texts)
    fn(cx, cy)
    tr = Affine2D().translate(-cx, -cy).scale(sc).translate(cx, cy) + ax.transData
    for art in list(ax.patches[n_p:]) + list(ax.lines[n_l:]): art.set_transform(tr)
    for t_ in ax.texts[n_t:]: t_.set_fontsize(t_.get_fontsize() * sc)

CAPS = [  # angle (deg), name, descriptor, icon
    (90, "New hypotheses", "links no paper has stated", em_hypothesis),
    (45, "New laws", "equations found in raw data", em_law),
    (0, "New domains", "materials it has never seen", em_domain),
    (-45, "Inverse design", "from property to structure", em_inverse),
    (-90, "New tools", "simulators built on demand", em_tool),
    (-135, "New languages", "symbols the model invents", em_language),
    (180, "Zero-shot translation", "music to protein and back", em_translate),
    (135, "Distant analogies", "one pattern, many fields", em_analogy),
]

# ================================================================== geometry: three rings around one core
hx, hy = W / 2, 91.0
rc = 14.5                       # core disc
AI, BI = 48.0, 35.0             # ring 1: languages
AO, BO = 82.0, 56.5             # ring 2: emergent capabilities
AF, BF = 106.0, 74.5            # open frontier
TW, TH = 20.5, 15.0             # language tile
CW, CH = 37.0, 19.5             # capability card

# ring guides
ax.add_patch(Ellipse((hx, hy), 2 * AI, 2 * BI, fc="none", ec=GRID, lw=0.7, zorder=0.5))
ax.add_patch(Ellipse((hx, hy), 2 * AO, 2 * BO, fc="none", ec=OC, lw=0.8, zorder=0.5))
ax.add_patch(Ellipse((hx, hy), 2 * AF, 2 * BF, fc="none", ec=OCe, lw=1.1, ls=(0, (0.1, 2.6)), capstyle="round", zorder=0.5))

# ---- core: the shared representation
ax.add_patch(Circle((hx, hy), rc + 2.6, fc=TINT, ec="none", zorder=1))
ax.add_patch(Circle((hx, hy), rc, fc=TEAL, ec="white", lw=1.3, zorder=3))
rng = np.random.default_rng(7)
ga = np.deg2rad([147, 106, 64, 31, -33, -70, -110, -147]); gr = np.array([10.6, 10.4, 10.7, 10.9, 10.6, 10.5, 10.8, 10.7])
nodes = np.vstack([[0, 0], np.c_[gr * np.cos(ga), gr * np.sin(ga)]]) + [hx, hy]
glyphs = [None, r"$\Sigma$", r"$\lambda$", r"$\partial$", r"$\cong$", r"$\{\,\}$", r"$\langle\rangle$", r"$\psi$", r"$\otimes$"]
edges = [(i, i % 8 + 1) for i in range(1, 9)] + [(0, 2), (0, 3), (0, 6), (0, 7), (1, 3), (5, 7), (2, 4), (6, 8)]
for a_, b_ in edges:
    w = rng.uniform(0.3, 1.0)
    ax.plot(*zip(nodes[a_], nodes[b_]), color="white", lw=0.35 + 0.9 * w, alpha=0.4 + 0.45 * w, zorder=4, solid_capstyle="round")
ax.add_patch(Ellipse((hx, hy), 19.5, 7.6, fc=TEAL, ec="none", zorder=5))
T(hx, hy + 1.5, "Shared", fs=5.6, c="white", fontweight="bold"); T(hx, hy - 1.6, "representation", fs=5.6, c="white", fontweight="bold")
for p, g in zip(nodes[1:], glyphs[1:]):
    ax.add_patch(Circle(p, 1.75, fc=TEAL, ec="white", lw=0.6, zorder=5)); T(p[0], p[1] + 0.1, g, fs=5.0, c="white")

# ---- ring 1: the languages it was trained on, read in and written out
angs = np.deg2rad(112.5 - 45.0 * np.arange(8))
tiles = []
for (name, fn), a in zip(MODS, angs):
    cx, cy = hx + AI * np.cos(a), hy + BI * np.sin(a)
    tile(cx, cy, name, fn, w=TW, h=TH); tiles.append((cx, cy))
    d = np.array([hx - cx, hy - cy]); u = d / np.hypot(*d)
    t_edge = min(TW / 2 / max(abs(u[0]), 1e-6), TH / 2 / max(abs(u[1]), 1e-6))
    arrow(tuple(np.array([cx, cy]) + u * (t_edge + 0.7)), tuple(np.array([hx, hy]) - u * (rc + 3.2)), color=TEAL, lw=0.85, ms=5.5, style="<|-|>")

# ---- ring 2: emergent capabilities, each growing out of the core through the gaps between languages
def ray_rect(o, u, c, w, h):
    """first intersection of the ray o + t u with the rectangle centred on c"""
    best = None
    for ax_i, half in ((0, w / 2), (1, h / 2)):
        for s in (-1, 1):
            if abs(u[ax_i]) < 1e-9: continue
            t = (c[ax_i] + s * half - o[ax_i]) / u[ax_i]
            if t <= 0: continue
            q = o + t * u; j = 1 - ax_i
            if abs(q[j] - c[j]) <= (h / 2 if j == 1 else w / 2) + 1e-9 and (best is None or t < best): best = t
    return best
def seg_rect_clear(p0, p1, c, w, h, n=200):
    P = p0[None] + np.linspace(0, 1, n)[:, None] * (p1 - p0)[None]
    dx = np.maximum(np.abs(P[:, 0] - c[0]) - w / 2, 0); dy = np.maximum(np.abs(P[:, 1] - c[1]) - h / 2, 0)
    return float(np.min(np.hypot(dx, dy)))

def qbez(p0, pm, p1, n=80):
    """quadratic Bezier from p0 to p1 that passes through pm at its middle"""
    c = 2 * pm - (p0 + p1) / 2; t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1, c
def curve_arrow(p0, pm, p1, color, lw, ms, z=4, ls="-", head=True):
    pts, c = qbez(np.asarray(p0, float), np.asarray(pm, float), np.asarray(p1, float))
    path = Path([p0, c, p1], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>" if head else "-", mutation_scale=ms, lw=lw, color=color, ls=ls, zorder=z, capstyle="round"))
    return pts
def rot(v, deg):
    a = np.deg2rad(deg); return np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)])
def pts_rect_clear(P, c, w, h):
    dx = np.maximum(np.abs(P[:, 0] - c[0]) - w / 2, 0); dy = np.maximum(np.abs(P[:, 1] - c[1]) - h / 2, 0)
    return float(np.min(np.hypot(dx, dy)))
SWIRL = 7.0   # every sprout leaves the core turned the same way, so the whole figure reads as one unfolding motion

o = np.array([hx, hy]); cards = []
fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
for k, (deg, name, desc, fn) in enumerate(CAPS):
    a = np.deg2rad(deg); c = np.array([hx + AO * np.cos(a), hy + BO * np.sin(a)]); cards.append(c)
    rbox(c[0] - CW / 2, c[1] - CH / 2, CW, CH, WARM, ec=OC, lw=0.7, r=4.6, z=2)
    scaled(fn, c[0], c[1] + 4.2, 1.3)
    t1 = T(c[0], c[1] - 3.3, name, fs=6.3, fontweight="normal"); t2 = T(c[0], c[1] - 7.0, desc, fs=5.5, c=INK2)
    for t_ in (t1, t2):
        bb = t_.get_window_extent(rend); (x0, _), (x1, _) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        assert x1 - x0 < CW - 2.0, (name, x1 - x0)
    # the sprout: aim through the middle of the gap between the two neighbouring language tiles
    near = sorted(tiles, key=lambda t: np.hypot(t[0] - c[0], t[1] - c[1]))[:2]
    corners = []
    for tcx, tcy in near:
        cs = [np.array([tcx + sx * TW / 2, tcy + sy * TH / 2]) for sx in (-1, 1) for sy in (-1, 1)]
        other = near[1] if (tcx, tcy) == near[0] else near[0]
        corners.append(min(cs, key=lambda q: np.hypot(q[0] - other[0], q[1] - other[1])))
    mid = (corners[0] + corners[1]) / 2 if deg % 90 else c
    um = (mid - o) / np.hypot(*(mid - o))
    gap_r = np.hypot(*(mid - o)) if deg % 90 else (AI if deg % 180 == 0 else BI)
    pm = o + um * gap_r                                   # middle of the gap between the two languages
    ub = sum((np.array(t) - o) / np.hypot(*(np.array(t) - o)) for t in near); ub = ub / np.hypot(*ub)   # midway between the two teal arrows
    p0 = o + rot(ub, -SWIRL) * (rc + 2.6)                  # leave the core turned back
    u1 = rot(um, 4.0); t_hit = ray_rect(o, u1, c, CW, CH); assert t_hit is not None, name
    p1 = o + u1 * (t_hit - 0.4)
    pts = curve_arrow(p0, pm, p1, OA, 1.15, 6.5)
    for tc in tiles: assert pts_rect_clear(pts, tc, TW, TH) > 1.7, (name, pts_rect_clear(pts, tc, TW, TH))
    ax.add_patch(Circle(p0, 1.35, fc=OA, ec="white", lw=0.6, zorder=6))

# ---- open frontier: growth continues past every capability into domains nobody has mapped
rngf = np.random.default_rng(21)
def ell(a, sc, A=AF, B=BF): return np.array([hx + sc * A * np.cos(a), hy + sc * B * np.sin(a)])
def tendril(p0, p1, bend, color, lw=0.65, node_r=1.15, ec=None):
    d = p1 - p0; n = np.array([-d[1], d[0]]); pm = (p0 + p1) / 2 + n * bend
    pts, c = qbez(p0, pm, p1)
    ax.add_patch(FancyArrowPatch(path=Path([p0, c, p1], [Path.MOVETO, Path.CURVE3, Path.CURVE3]), arrowstyle="-", lw=lw, color=color, zorder=1.5, capstyle="round"))
    ax.add_patch(Circle(p1, node_r, fc="white", ec=ec or color, lw=0.75, zorder=3))
for k, (deg, *_r) in enumerate(CAPS):
    a = np.deg2rad(deg); c = cards[k]
    if deg % 90 == 0:
        u = np.array([np.cos(a), np.sin(a)]); root = c + u * (CW / 2 if deg % 180 == 0 else CH / 2)
        fan = [(-0.10, 0.985, -0.16), (0.0, 1.04, 0.10), (0.10, 0.985, 0.16)]
    else:
        sy = np.sign(np.sin(a)); sx = np.sign(np.cos(a))
        root = c + np.array([sx * CW * 0.24, sy * CH / 2])       # on the long outer edge, away from the corner
        fan = [(-0.085 * sx * sy, 1.035, 0.14 * sx * sy), (0.03 * sx * sy, 1.05, -0.12 * sx * sy)]
    for da, sc, bend in fan:
        tendril(root, ell(a + da, sc + rngf.uniform(-0.006, 0.006)), bend, OA)
# between capabilities: new shoots leave the ring and cross the frontier, turning the same way as the sprouts
for deg in 22.5 + 45.0 * np.arange(8):
    a = np.deg2rad(deg)
    q0, q1 = ell(a - 0.03, 1.0, AO, BO), ell(a + 0.035, 1.045)
    d = q1 - q0; pm = (q0 + q1) / 2 + np.array([-d[1], d[0]]) * (-0.10)
    curve_arrow(q0, pm, q1, OCe, 0.85, 5, z=2)
    ax.add_patch(Circle(q0, 0.85, fc="white", ec=OCe, lw=0.7, zorder=3))

# ---- legend
ly1, ly0 = 9.6, 4.6
xl, xr = 29.0, 135.0
rbox(xl - 2.6, ly1 - 1.7, 5.2, 3.4, PANEL, ec=GRID, lw=0.5, r=1.2); T(xl + 5.0, ly1, "Languages of science, all present in the training data", fs=6.0, c=INK2, ha="left")
ax.add_patch(Circle((xl, ly0), 1.9, fc=TEAL, ec="none", zorder=3)); T(xl + 5.0, ly0, "Shared representation, learned across all of them", fs=6.0, c=INK2, ha="left")
rbox(xr - 2.6, ly1 - 1.7, 5.2, 3.4, WARM, ec=OC, lw=0.6, r=1.2); T(xr + 5.0, ly1, "Emergent capabilities, none of them trained for", fs=6.0, c=INK2, ha="left")
ax.plot([xr - 2.8, xr + 0.5], [ly0, ly0], color=OA, lw=0.65, zorder=2, solid_capstyle="round"); ax.add_patch(Circle((xr + 1.6, ly0), 1.15, fc="white", ec=OA, lw=0.75, zorder=3))
T(xr + 5.0, ly0, "Open frontier: new domains and discoveries still ahead", fs=6.0, c=INK2, ha="left")

stem = "Fig_shared_representation_emergence_smooth"
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
s = open(f"{stem}.svg").read()
open(f"{stem}.svg", "w").write(re.sub(r'font-family:\s*[^;"\']+', "font-family: Arial, Helvetica, sans-serif", s))
print("saved")
