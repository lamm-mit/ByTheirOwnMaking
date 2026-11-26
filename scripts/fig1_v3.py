import numpy as np, re
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, FancyArrow, FancyArrowPatch, Polygon, Rectangle, Arc
from scipy.spatial import Delaunay

mpl.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "cm",
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
INK, INK2, SLATE, TEAL, PANEL, TINT = "#17211E", "#596662", "#526B75", "#13795B", "#F2F4F3", "#DCE9E4"
OA, OB, OC, OCe, WARM, GRID = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882", "#FBF0E7", "#D7DDDA"

W, H = 180, 90
fig = plt.figure(figsize=(7.2, 7.2 * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

pw, gap, x00, yb, yt = 41.5, 3.0, 1.5, 15.5, 81.0
X = [x00 + k * (pw + gap) for k in range(4)]
heads = ["Early stage", "Mathematics", "Computational stage", "AI era"]
for k, (x0, h) in enumerate(zip(X, heads)):
    ax.add_patch(FancyBboxPatch((x0, yb), pw, yt - yb, boxstyle="round,pad=0,rounding_size=3", fc=PANEL, ec="none", zorder=0))
    ax.text(x0 + pw / 2, yt + 2.2, h, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)

def T(x, y, s, fs=8.5, c=INK, ha="left", va="center", **kw):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=5, **kw)

# ---------------- panel 1: early numerals ----------------
x0 = X[0]; sp = 4.15; xs = [x0 + 4 + i * sp for i in range(9)]
T(x0 + 3, 76.5, "Greek numerals", fs=7.5, c=INK2)
for i, xx in enumerate(xs):
    T(xx, 71.5, str(i + 1), fs=8.5, ha="center")
greek = [r"$\bar{\alpha}$", r"$\bar{\beta}$", r"$\bar{\gamma}$", r"$\bar{\delta}$", r"$\bar{\varepsilon}$",
         r"$\bar{\varsigma}$", r"$\bar{\zeta}$", r"$\bar{\eta}$", r"$\bar{\theta}$"]
for xx, g in zip(xs, greek):
    T(xx, 66.0, g, fs=10.5, ha="center")
T(x0 + 3, 60.0, "Examples", fs=7.5, c=INK2)
T(x0 + 5, 54.0, r"$\overline{\mathrm{X}\xi\varsigma}$", fs=10.5)
T(x0 + 16, 54.0, r"$(600 + 60 + 6)$", fs=10)
T(x0 + 5, 46.5, r"$\delta^{\prime}\varsigma^{\prime}$", fs=10.5)
T(x0 + 16, 46.5, r"$\left(\frac{1}{4} + \frac{1}{6}\right)$", fs=10)
T(x0 + 3, 39.0, "Counting rod numerals", fs=7.5, c=INK2)
for i, xx in enumerate(xs):
    T(xx, 34.0, str(i + 1), fs=8.5, ha="center")
def rods_vertical(cx, cy, n, h=3.6, w=2.6):
    ones = n if n <= 5 else n - 5
    if n > 5:
        ax.plot([cx - w / 2, cx + w / 2], [cy + h / 2, cy + h / 2], color=INK, lw=0.9)
    xs_ = np.linspace(cx - w / 2 + 0.2, cx + w / 2 - 0.2, ones) if ones > 1 else [cx]
    for xv in xs_:
        ax.plot([xv, xv], [cy - h / 2, cy + (h / 2 - (0.6 if n > 5 else 0))], color=INK, lw=0.9)
def rods_horizontal(cx, cy, n, h=3.4, w=2.8):
    ones = n if n <= 5 else n - 5
    if n > 5:
        ax.plot([cx, cx], [cy - 0.1, cy + h / 2 + 0.4], color=INK, lw=0.9)
    ys_ = np.linspace(cy - h / 2, cy - h / 2 + 0.75 * (ones - 1), ones) if n > 5 else np.linspace(cy - h / 2, cy + h / 2, ones) if ones > 1 else [cy]
    for yv in ys_:
        ax.plot([cx - w / 2, cx + w / 2], [yv, yv], color=INK, lw=0.9)
for i, xx in enumerate(xs):
    rods_vertical(xx, 28.0, i + 1)
    rods_horizontal(xx, 21.0, i + 1)

# ---------------- panel 2: mathematics ----------------
x0 = X[1]
T(x0 + 4, 76.5, r"$A = \pi r^2$", fs=10.5)
T(x0 + 12, 70.0, r"$W = \int_a^b F(x)\,\mathrm{d}x$", fs=10.5)
T(x0 + 4, 60.3, r"$ax^2 + bx + c = 0$", fs=10.5)
cxs, rys = [x0 + 12.5, x0 + 20.5, x0 + 28.5], [52.3, 47.8, 43.3]
for r, yy in enumerate(rys):
    for c, xx in enumerate(cxs):
        T(xx, yy, rf"$a_{{{r+1}{c+1}}}$", fs=10.5, ha="center")
for xl, d in [(x0 + 8.3, 1), (x0 + 32.7, -1)]:
    ax.plot([xl + d * 1.0, xl, xl, xl + d * 1.0], [55.1, 55.1, 40.5, 40.5], color=INK, lw=0.8)
ia = fig.add_axes([0, 0, 1, 1]); ia.axis("off")
def to_fig(x, y): return x / W, y / H
xa0, xa1, ya0, ya1 = x0 + 4, x0 + pw - 3, 18.0, 37.0
xx = np.linspace(0, 10, 400); yy = np.exp(-0.32 * xx) * np.cos(2.4 * xx)
ax.plot([xa0, xa1], [(ya0 + ya1) / 2] * 2, color=INK2, lw=0.6)
ax.plot([xa0 + 1.5, xa0 + 1.5], [ya0, ya1], color=INK2, lw=0.6)
ax.plot(xa0 + 1.5 + (xa1 - xa0 - 2) * xx / 10, (ya0 + ya1) / 2 + (ya1 - ya0) / 2 * 0.92 * yy, color=SLATE, lw=1.3)
ia.remove()

# ---------------- panel 3: computational stage ----------------
x0 = X[2]
T(x0 + pw / 2, 73.0, r"$M = U \Sigma V^{*}$", fs=11.5, ha="center")
T(x0 + pw / 2, 58.0, r"$\int_a^b f(x)\,\mathrm{d}x \approx \sum_{i=0}^{n} w_i\, f(x_i)$", fs=10.5, ha="center")
T(x0 + pw / 2, 40.0, r"$f^{\prime}(x) = \dfrac{f(x+h) - f(x-h)}{2h}$", fs=9.3, ha="center")
T(x0 + pw / 2, 29.0, r"$+\;\mathcal{O}(h^2)$", fs=11, ha="center")

# ---------------- panel 4: AI era ----------------
# representations are learned from data, integrated and shared; a decentralized swarm of agents
# exchanges them with the learned representation, and the loop returns to new data
x0 = X[3]; ic = SLATE; xc = x0 + pw / 2
def document(cx, cy, w=7.0, h=8.6):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=ic, lw=1.0, zorder=3))
    ax.add_patch(Rectangle((cx - w / 2 + 0.8, cy + h / 2 - 2.9), 2.1, 1.9, fc=OA, ec="none", zorder=4))
    for k, yv in enumerate(np.linspace(cy + h / 2 - 1.2, cy - h / 2 + 1.0, 5)):
        x_start = cx - w / 2 + (3.4 if k < 2 else 0.8)
        ax.plot([x_start, cx + w / 2 - 0.8], [yv, yv], color=ic, lw=0.7, zorder=4)
def scientist(cx, cy, s=1.0):
    ax.add_patch(Circle((cx, cy + 2.6 * s), 1.8 * s, fc=ic, ec="none", zorder=3))
    ax.add_patch(Polygon(np.array([[-3.6, -3.6], [-3.0, -0.2], [-1.2, 0.6], [1.2, 0.6], [3.0, -0.2], [3.6, -3.6]]) * s + [cx, cy], closed=True, fc=ic, ec="none", zorder=3))
def dna(cx, cy, h=10.5, amp=1.9):
    t_ = np.linspace(0, 2 * np.pi, 120); y_ = cy - h / 2 + h * t_ / (2 * np.pi)
    for k in np.linspace(0.35, 2 * np.pi - 0.35, 7):
        yk = cy - h / 2 + h * k / (2 * np.pi)
        ax.plot([cx + amp * np.sin(k), cx - amp * np.sin(k)], [yk, yk], color=ic, lw=0.8, zorder=3)
    ax.plot(cx + amp * np.sin(t_), y_, color=ic, lw=1.2, zorder=4)
    ax.plot(cx - amp * np.sin(t_), y_, color=ic, lw=1.2, zorder=4)
def magnet(cx, cy, r=2.4, w=1.3):
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=180, theta2=360, color=ic, lw=1.2, zorder=3))
    for s in (-1, 1):
        ax.plot([cx + s * r, cx + s * r], [cy, cy + 2.2], color=ic, lw=1.2, solid_capstyle="butt", zorder=3)
        ax.add_patch(Rectangle((cx + s * r - w / 2, cy + 2.2), w, 1.2, fc=OB if s < 0 else OC, ec=ic, lw=0.6, zorder=3))
def atom(cx, cy, a=4.6, b=1.6):
    for ang in (0, 60, 120):
        ax.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=ang, fc="none", ec=ic, lw=0.9, zorder=3))
    ax.add_patch(Circle((cx, cy), 0.8, fc=ic, ec="none", zorder=4))
# AI era, drawn as the paper's picture in miniature and symmetric about the vertical axis:
# one shared representation at the centre; the three earlier languages (top) and raw data (bottom) read into it;
# a ring of agents and new capabilities grows out of it; an open frontier lies beyond.
from matplotlib.path import Path
C = np.array([xc, 48.3]); rc = 5.2
E1, E2, E3 = (11.6, 15.6), (16.0, 23.4), (19.2, 27.0)          # languages, agents and capabilities, frontier
def ep(E, deg): a = np.deg2rad(deg); return C + np.array([E[0] * np.cos(a), E[1] * np.sin(a)])
ax.add_patch(Ellipse(C, 2 * E1[0], 2 * E1[1], fc="none", ec=GRID, lw=0.7, zorder=1))
ax.add_patch(Ellipse(C, 2 * E2[0], 2 * E2[1], fc="none", ec=OC, lw=0.8, zorder=1))
ax.add_patch(Ellipse(C, 2 * E3[0], 2 * E3[1], fc="none", ec=OCe, lw=0.9, ls=(0, (0.1, 2.3)), capstyle="round", zorder=1))
ax.add_patch(Circle(C, rc + 1.3, fc=TINT, ec="none", zorder=2)); ax.add_patch(Circle(C, rc, fc=TEAL, ec="white", lw=1.0, zorder=3))
ga = np.deg2rad([90, 30, -30, -90, -150, 150]); G = np.c_[np.cos(ga), np.sin(ga)] * 3.3 + C
for a_, b_ in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4), (2, 5)]:
    ax.plot(*zip(G[a_], G[b_]), color="white", lw=0.6, alpha=0.85, zorder=4, solid_capstyle="round")
for p in G: ax.add_patch(Circle(p, 0.78, fc="white", ec="none", zorder=5))
TWp, THp = 7.4, 5.0
tiles4 = [(150, "num"), (90, "math"), (30, "comp"), (210, "doc"), (270, "dna"), (330, "atom")]
for deg, kind in tiles4:
    p = ep(E1, deg); u = (C - p) / np.hypot(*(C - p))
    t_edge = min(TWp / 2 / max(abs(u[0]), 1e-6), THp / 2 / max(abs(u[1]), 1e-6))
    ax.plot(*zip(p + u * (t_edge + 0.35), C - u * (rc + 1.6)), color=TEAL, lw=0.9, zorder=2, solid_capstyle="round")
    ax.add_patch(FancyBboxPatch((p[0] - TWp / 2, p[1] - THp / 2), TWp, THp, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=GRID, lw=0.6, zorder=3))
    if kind == "num": T(p[0], p[1], r"$\bar{\alpha}\,\bar{\beta}\,\bar{\gamma}$", fs=5.6, ha="center")
    elif kind == "math": T(p[0], p[1], r"$\int\,F\,\mathrm{d}x$", fs=5.2, ha="center")
    elif kind == "comp": T(p[0], p[1], r"$\sum w_i f_i$", fs=5.0, ha="center")
    elif kind == "doc":
        ax.add_patch(FancyBboxPatch((p[0] - 1.5, p[1] - 1.9), 3.0, 3.8, boxstyle="round,pad=0,rounding_size=0.35", fc="white", ec=ic, lw=0.8, zorder=4))
        for yv in (1.0, 0.2, -0.6, -1.25): ax.plot([p[0] - 0.85, p[0] + (0.85 if yv > -1.2 else 0.2)], [p[1] + yv] * 2, color=ic, lw=0.55, zorder=5)
    elif kind == "dna": dna(p[0], p[1], h=3.9, amp=0.85)
    elif kind == "atom": atom(p[0], p[1], a=2.3, b=0.8)
for deg in (0, 60, 120, 180, 240, 300):
    p = ep(E2, deg); u = (p - C) / np.hypot(*(p - C)); q = ep(E3, deg)
    ax.add_patch(FancyArrowPatch(tuple(C + u * (rc + 1.3)), tuple(p - u * 1.7), arrowstyle="-|>", mutation_scale=5, lw=0.9, color=OA, shrinkA=0, shrinkB=0, zorder=2.5))
    ax.add_patch(Circle(C + u * (rc + 1.3), 0.7, fc=OA, ec="white", lw=0.4, zorder=4))
    ax.plot(*zip(p, q), color=OA, lw=0.55, zorder=1.5)
    ax.add_patch(Circle(p, 1.3, fc=OA, ec="white", lw=0.5, zorder=4))
    ax.add_patch(Circle(q, 0.8, fc="white", ec=OA, lw=0.65, zorder=4))

# ---------------- timeline ----------------
ya = 7.5
ax.add_patch(FancyArrow(x00, ya, W - x00 - 1.0, 0, width=6.2, head_width=9.6, head_length=4.5,
                        length_includes_head=True, fc=SLATE, ec="none", zorder=1))
dates = [
    [("Several centuries BCE", False)],
    [("10", False), ("th", True), ("–19", False), ("th", True), (" century", False)],
    [("Mid-20", False), ("th", True), (" century", False)],
    [("21", False), ("st", True), (" century", False)],
]
fig.canvas.draw(); rr = fig.canvas.get_renderer(); inv = ax.transData.inverted()
def width(s_, fs):
    t_ = ax.text(0, 0, s_, fontsize=fs, fontweight="bold"); w_ = t_.get_window_extent(rr).width; t_.remove()
    return inv.transform((w_, 0))[0] - inv.transform((0, 0))[0]
for x0, segs in zip(X, dates):
    ws_list = [width(s_, 5.6 if is_sup else 8.0) - (0.35 if is_sup else 0.0) for s_, is_sup in segs]
    tot_w = sum(ws_list)
    cur_x = x0 + pw / 2 - tot_w / 2
    for (s_, is_sup), w_seg in zip(segs, ws_list):
        if is_sup:
            T(cur_x - 0.2, ya + 0.1, s_, fs=5.6, c="white", va="baseline", fontweight="bold")
        else:
            T(cur_x, ya - 1.3, s_, fs=8.0, c="white", va="baseline", fontweight="bold")
        cur_x += w_seg
    print(f"Panel x0={x0:.1f}, pw={pw:.1f}, label width={tot_w:.2f}")

stem = "Fig1_language_of_physics_v3"
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
s = open(f"{stem}.svg").read()
open(f"{stem}.svg", "w").write(re.sub(r'font-family:\s*[^;"\']+', "font-family: Arial, Helvetica, sans-serif", s))

print("saved")
