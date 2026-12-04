#!/usr/bin/env python3
"""
Minimalist Iconic Engineering Schematic & Closed-Loop Algorithm Chart:
  `figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.{png,pdf}`

Visual-first, minimal-text schematic:
  - Panel a (Top): Side-by-side Modular Blueprint of the 5 Swarm Families, using literal
    proportional agent dot-grids (`N = 64`, `N = 128`, `N = 256`), stacked weight-matrix blocks
    (`W_base`, `Trunk`, `4-Guild` vs. `N-Comb` Personal LoRAs), whiteboard/filter glyphs, and
    3D isometric crystal oracle icons.
  - Panel b (Bottom): Clean 6-Node Clockwise Algorithmic Circuit Diagram of one round `t -> t+1`
    in the Flagship System (minimal labels, geometric icons, clear signal wires).
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

os.makedirs("figures", exist_ok=True)

G_COLS = ["#D35400", "#117A65", "#1F618D", "#7D3C98"]  # EXP, MICRO, THEO, PRED


def rbox(ax, x, y, w, h, fc="white", ec="#BDC3C7", lw=1.2, rad=0.7, ls="-", alpha=1.0, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z,
    )
    ax.add_patch(p)
    return p


def wire(ax, x0, y0, x1, y1, col="#34495E", lw=1.8, rad=0.0, arrow=True, ls="-", z=5):
    style = "-|>,head_length=5.5,head_width=3.2" if arrow else "-"
    p = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, color=col, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def draw_swarm_dot_grid(ax, cx, cy, w_box, h_box, n_rows_g, n_cols_g, color_mode="mono", z=4):
    """Draws a literal proportional grid of agent dots (e.g., 8x8=64, 8x16=128, 16x16=256)."""
    xs = np.linspace(cx - w_box / 2, cx + w_box / 2, n_cols_g)
    ys = np.linspace(cy - h_box / 2, cy + h_box / 2, n_rows_g)
    xx, yy = np.meshgrid(xs, ys)
    pts_x, pts_y = xx.ravel(), yy.ravel()
    n_tot = len(pts_x)
    s_dot = 15.0 if n_tot <= 64 else (9.5 if n_tot <= 128 else 5.2)

    if color_mode == "mono":
        cols = ["#95A5A6"] * n_tot
    elif color_mode == "guild4":
        cols = [G_COLS[(k * 4) // n_tot] for k in range(n_tot)]
    elif color_mode == "rainbow":
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "guild_spec", ["#D35400", "#C87F0A", "#117A65", "#1F618D", "#7D3C98"]
        )
        cols = [cmap(k / max(1, n_tot - 1)) for k in range(n_tot)]
    else:
        cols = [G_COLS[k % 4] for k in range(n_tot)]

    ax.scatter(pts_x, pts_y, s=s_dot, c=cols, edgecolors="none", alpha=0.92, zorder=z)


def draw_crystal_cube_icon(ax, cx, cy, size=1.45, active=True, z=4):
    """Draws a clean isometric 3D crystal lattice hexagon-cube with atomic vertices."""
    col = "#B9770E" if active else "#BDC3C7"
    fc_top = "#FAD7A0" if active else "#F2F4F4"
    fc_l = "#F5CBA7" if active else "#E5E8E8"
    fc_r = "#EDBB99" if active else "#D5D8DC"

    angles = [math.pi / 2 + k * math.pi / 3 for k in range(6)]
    pts = [(cx + size * math.cos(a), cy + size * 0.88 * math.sin(a)) for a in angles]
    # Top, Left, Right faces of isometric cube
    ax.add_patch(Polygon([pts[0], pts[1], (cx, cy), pts[5]], closed=True, fc=fc_top, ec=col, lw=1.0, zorder=z))
    ax.add_patch(Polygon([pts[1], pts[2], pts[3], (cx, cy)], closed=True, fc=fc_l, ec=col, lw=1.0, zorder=z))
    ax.add_patch(Polygon([(cx, cy), pts[3], pts[4], pts[5]], closed=True, fc=fc_r, ec=col, lw=1.0, zorder=z))
    # Atomic nodes at vertices + center
    vx = [p[0] for p in pts] + [cx]
    vy = [p[1] for p in pts] + [cy]
    ax.scatter(vx, vy, s=14, color=col if active else "#95A5A6", edgecolors="white", lw=0.4, zorder=z + 1)
    if not active:
        ax.plot([cx - size, cx + size], [cy - size, cy + size], color="#C0392B", lw=2.0, zorder=z + 2)
        ax.plot([cx - size, cx + size], [cy + size, cy - size], color="#C0392B", lw=2.0, zorder=z + 2)


def draw_whiteboard_icon(ax, cx, cy, w=5.6, h=3.2, mode="full", z=4):
    """Draws a minimalist whiteboard icon (`off`, `plain`, `scarcity`, `prune`)."""
    active = (mode != "off")
    ec = "#085846" if mode == "prune" else ("#1F618D" if active else "#BDC3C7")
    fc = "#E8F8F5" if mode == "prune" else ("#EBF5FB" if active else "#F8F9F9")
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=1.2, rad=0.35, ls="-" if active else "--", z=z)
    if not active:
        ax.plot([cx - 1.3, cx + 1.3], [cy - 0.9, cy + 0.9], color="#C0392B", lw=1.9, zorder=z + 2)
        ax.plot([cx - 1.3, cx + 1.3], [cy + 0.9, cy - 0.9], color="#C0392B", lw=1.9, zorder=z + 2)
        return
    # Tiny schematic formula bars inside board
    for k, bw in enumerate([0.72, 0.55, 0.65]):
        yy = cy + 0.75 - k * 0.75
        ax.plot([cx - w * 0.36, cx - w * 0.36 + w * bw * 0.62], [yy, yy], color=ec, lw=1.6, alpha=0.75, zorder=z + 1)
    if mode in ("scarcity", "prune"):
        # 4 tiny scarcity gauge bars on right side of board
        for g_i, gh in enumerate([0.9, 0.5, 1.1, 0.4]):
            gx = cx + 0.85 + g_i * 0.42
            ax.add_patch(Rectangle((gx, cy - 1.0), 0.28, gh * 1.6, fc=G_COLS[g_i], ec="none", zorder=z + 1))
    if mode == "prune":
        # Crisp funnel / filter badge on corner
        fx, fy = cx + w / 2 - 0.2, cy + h / 2 - 0.1
        ax.add_patch(Circle((fx, fy), 0.72, fc="#085846", ec="white", lw=0.9, zorder=z + 2))
        ax.text(fx, fy, "BIC", ha="center", va="center", fontsize=5.3, fontweight="bold", color="white", zorder=z + 3)


def draw_radar_star_icon(ax, cx, cy, r=1.15, col="#6C3483", z=4):
    """Draws an 8-axis continuous trait-vector radar polygon `z_i(t)`."""
    angs = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    radii = np.array([0.95, 0.55, 0.85, 0.45, 0.90, 0.60, 0.80, 0.50]) * r
    for a in angs:
        ax.plot([cx, cx + r * math.cos(a)], [cy, cy + r * math.sin(a)], color="#D2B4DE", lw=0.7, zorder=z)
    pts = [(cx + rad * math.cos(a), cy + rad * math.sin(a)) for rad, a in zip(radii, angs)]
    ax.add_patch(Polygon(pts, closed=True, fc="#D7BDE2", ec=col, lw=1.1, alpha=0.85, zorder=z + 1))


def draw_weight_stack_icon(ax, cx, cy, w=13.0, trunk="none", pers="none", z=4):
    """
    Draws the visual 3-tier neural weight architecture:
      - Bottom slab: Frozen Base LLM `W_0`
      - Middle tier: Shared Trunk (`none` / `simple` / `unbounded` / `distilled`)
      - Top tier:    Personal LoRAs (`none` / `guild4` / `comb128` / `comb256`)
    """
    x0 = cx - w / 2
    # 1) Base Model Slab (y = cy - 4.0 .. cy - 1.7)
    rbox(ax, x0, cy - 4.1, w, 2.2, fc="#CFD8DC", ec="#546E7A", lw=1.0, rad=0.3, z=z)
    ax.text(cx, cy - 3.0, "Base LLM $W_0$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#263238", zorder=z + 1)

    # 2) Shared Trunk Tier (y = cy - 1.3 .. cy + 1.2)
    ty = cy - 1.4
    if trunk == "none":
        rbox(ax, x0, ty, w, 2.2, fc="#FAFAFA", ec="#CFD8DC", lw=0.9, rad=0.3, ls="--", z=z)
        ax.text(cx, ty + 1.1, "No Trunk", ha="center", va="center", fontsize=6.8, color="#90A4AE", zorder=z + 1)
    elif trunk == "simple":
        rbox(ax, x0, ty, w, 2.2, fc="#FADBD8", ec="#C0392B", lw=0.95, rad=0.3, z=z)
        ax.text(cx, ty + 1.1, "Shared LoRA", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#922B21", zorder=z + 1)
    elif trunk == "unbounded":
        # Visually stacked thin slices showing unbounded rank growth!
        sh = 2.3 / 4.0
        for s_i in range(4):
            ax.add_patch(Rectangle((x0 + 0.15, ty + s_i * sh), w - 0.3, sh - 0.08, fc="#AED6F1", ec="#2471A3", lw=0.65, zorder=z))
        ax.text(cx, ty + 1.15, "Growing Orth. Trunk", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#154360",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.78), zorder=z + 2)
    elif trunk == "distilled":
        # Trapezoid funnel compressing into compact emerald core slab!
        rbox(ax, x0 + 0.8, ty, w - 1.6, 2.25, fc="#76D7C4", ec="#085846", lw=1.3, rad=0.35, z=z)
        ax.text(cx, ty + 1.12, "Distilled Trunk ($20+4=24$)", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#06392E", zorder=z + 1)

    # 3) Specialist / Personal LoRA Tier (y = cy + 1.55 .. cy + 4.25)
    py = cy + 1.58
    if pers == "none":
        rbox(ax, x0, py, w, 2.3, fc="#FAFAFA", ec="#CFD8DC", lw=0.9, rad=0.3, ls="--", z=z)
        ax.text(cx, py + 1.15, "No Personal LoRAs", ha="center", va="center", fontsize=6.8, color="#90A4AE", zorder=z + 1)
    elif pers == "guild4":
        bw = (w - 0.9) / 4.0
        lbls = ["E", "M", "T", "P"]
        for gi in range(4):
            gx = x0 + gi * (bw + 0.3)
            rbox(ax, gx, py, bw, 2.3, fc=G_COLS[gi], ec="white", lw=0.6, rad=0.25, z=z)
            ax.text(gx + bw / 2, py + 1.15, lbls[gi], ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=z + 1)
    elif pers in ("comb_silo", "comb_orth"):
        n_teeth = 16 if pers == "comb_silo" else 24
        tw = w / float(n_teeth)
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "guild_spec", ["#D35400", "#C87F0A", "#117A65", "#1F618D", "#7D3C98"]
        )
        for ti in range(n_teeth):
            c_t = cmap(ti / max(1, n_teeth - 1))
            ax.add_patch(Rectangle((x0 + ti * tw + 0.04, py + 0.65), tw - 0.08, 1.80, fc=c_t, ec="none", zorder=z))
        lbl = "$N$ Orth. LoRAs ($r=8$)" if pers == "comb_orth" else "$N$ Siloed LoRAs ($r=4$)"
        ax.text(cx, py + 0.16, lbl, ha="center", va="center", fontsize=6.6, fontweight="bold",
                color="#085846" if pers == "comb_orth" else "#BA4A00", zorder=z + 1)


# ==============================================================================
# CREATE FIGURE (No top banner title, matching SI.tex figure conventions)
# ==============================================================================
fig = plt.figure(figsize=(18.0, 10.8), dpi=240)
ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
ax.set_xlim(0, 100)
ax.set_ylim(2.8, 96.2)
ax.axis("off")

# ==============================================================================
# PANEL A: 5 MODULAR SWARM ARCHITECTURES (VISUAL STACK, MINIMAL TEXT)
# ==============================================================================
ax.text(3.2, 93.8, "a  Modular Construction Across Five Swarm Families", ha="left", va="center", fontsize=11.4, fontweight="bold", color="#1C2833")

# Row category labels on far left margin (x = 0.8 .. 6.8)
row_labels = [
    (83.8, "Swarm Size\n& Agents"),
    (69.5, "Weight Stack\n$W_i$"),
    (58.2, "Whiteboard\n& Filter"),
    (50.8, "3D Oracle &\nLaw $R^2$"),
]
for ry, rtxt in row_labels:
    ax.text(3.8, ry, rtxt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#566573")

FAMS = [
    {
        "name": "I. No Whiteboard",
        "n_lbl": "N = 64",
        "grid": (8, 8, "mono"),
        "traits": False,
        "trunk": "unbounded",
        "pers": "none",
        "board": "off",
        "board_lbl": "No Stigmergy",
        "oracle": True,
        "r2": 0.02,
        "r2_lbl": "Live $R^2 = 0.02$",
        "col": "#A93226",
        "bg": "#FDEDEC",
    },
    {
        "name": "II. Shared Brain",
        "n_lbl": "N = 4 .. 128",
        "grid": (8, 12, "mono"),
        "traits": False,
        "trunk": "unbounded",
        "pers": "none",
        "board": "plain",
        "board_lbl": "Shared Board",
        "oracle": True,
        "r2": 0.78,
        "r2_lbl": "Guild $R^2 = 0.78$",
        "col": "#2471A3",
        "bg": "#F4F9FD",
    },
    {
        "name": "III. 4-Guild LoRA",
        "n_lbl": "N = 64",
        "grid": (8, 8, "guild4"),
        "traits": False,
        "trunk": "unbounded",
        "pers": "guild4",
        "board": "scarcity",
        "board_lbl": "Scarcity Board",
        "oracle": True,
        "r2": 0.55,
        "r2_lbl": "Live $R^2 = 0.44\\text{–}0.55$",
        "col": "#B7950B",
        "bg": "#FEFBF1",
    },
    {
        "name": "IV. Siloed N-LoRA",
        "n_lbl": "N = 64 / 128",
        "grid": (8, 14, "rainbow"),
        "traits": True,
        "trunk": "none",
        "pers": "comb_silo",
        "board": "scarcity",
        "board_lbl": "Append-Only",
        "oracle": True,
        "r2": 0.38,
        "r2_lbl": "Live $R^2 = 0.38$ / $0.05$",
        "col": "#CA6F1E",
        "bg": "#FDF6F0",
    },
    {
        "name": "V. Distilled + N-LoRA",
        "n_lbl": "N = 128 & 256",
        "grid": (14, 16, "rainbow"),
        "traits": True,
        "trunk": "distilled",
        "pers": "comb_orth",
        "board": "prune",
        "board_lbl": "Scarcity + BIC Prune",
        "oracle": True,
        "r2": 0.79,
        "r2_lbl": "Last-8 $0.79$ (pk $0.84$)",
        "col": "#085846",
        "bg": "#E8F6F3",
    },
]

col_w = 16.8
xs_f = [8.2 + i * 18.2 for i in range(5)]

for i, (xf, fm) in enumerate(zip(xs_f, FAMS)):
    cx = xf + col_w / 2
    is_win = (i == 4)
    rbox(ax, xf, 46.8, col_w, 45.0, fc=fm["bg"], ec=fm["col"], lw=2.4 if is_win else 1.3, rad=0.9, z=1)

    # Header Pill
    rbox(ax, xf + 0.4, 88.0, col_w - 0.8, 3.4, fc=fm["col"], ec="none", rad=0.5, z=3)
    ax.text(cx, 89.7, fm["name"], ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=4)

    # 1) Swarm Dot Grid (`N` visually shown!) + optional Trait Radar Badge
    nr, nc, cmode = fm["grid"]
    gw = min(11.2, col_w - 3.6) if not fm["traits"] else 9.6
    gx_c = cx - (1.4 if fm["traits"] else 0.0)
    draw_swarm_dot_grid(ax, gx_c, 83.2, gw, 5.2, nr, nc, color_mode=cmode, z=4)
    if fm["traits"]:
        draw_radar_star_icon(ax, xf + col_w - 2.3, 83.2, r=1.25, col=fm["col"], z=4)
        ax.text(xf + col_w - 2.3, 81.1, "8D $z_i$", ha="center", va="center", fontsize=6.4, fontweight="bold", color=fm["col"], zorder=5)
    ax.text(cx, 79.2, fm["n_lbl"], ha="center", va="center", fontsize=8.0, fontweight="bold", color=fm["col"], zorder=4)

    # 2) Neural Weight Stack Icon
    draw_weight_stack_icon(ax, cx, 69.8, w=col_w - 2.4, trunk=fm["trunk"], pers=fm["pers"], z=4)

    # 3) Whiteboard + Filter Icon
    draw_whiteboard_icon(ax, cx, 59.0, w=6.8, h=3.4, mode=fm["board"], z=4)
    ax.text(cx, 56.1, fm["board_lbl"], ha="center", va="center", fontsize=7.1, fontweight="bold", color="#2C3E50", zorder=4)

    # 4) 3D Crystal Oracle Icon + Mini Score Gauge Bar
    draw_crystal_cube_icon(ax, xf + 3.2, 50.8, size=1.45, active=fm["oracle"], z=4)
    # Score bar on right of crystal icon
    bx, by, bw_max = xf + 5.7, 50.1, 9.6
    rbox(ax, bx, by, bw_max, 1.5, fc="white", ec="#CFD8DC", lw=0.8, rad=0.25, z=3)
    rbox(ax, bx, by, max(0.4, bw_max * fm["r2"]), 1.5, fc=fm["col"], ec="none", rad=0.25, z=4)
    ax.text(bx + bw_max / 2, by + 2.35, fm["r2_lbl"], ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=fm["col"], zorder=5)

    # Subtle internal vertical bus connecting Swarm -> Weights -> Board -> Oracle
    for y_top, y_bot in [(78.3, 74.2), (65.3, 61.0), (55.1, 52.6)]:
        ax.plot([cx, cx], [y_top, y_bot], color=fm["col"], lw=1.0, ls=":", alpha=0.55, zorder=2)

# ==============================================================================
# PANEL B: CLEAN 6-BLOCK ALGORITHMIC CIRCUIT OF FAMILY V (ROUND t -> t+1)
# ==============================================================================
ax.axhline(44.2, color="#CFD8DC", lw=1.1)
ax.text(
    3.2, 41.8,
    "b  Algorithmic Control Loop of Family V (One Self-Organizing Discovery Round $t \\to t+1$)",
    ha="left", va="center", fontsize=11.4, fontweight="bold", color="#085846",
)

# 6 Crisp Visual Nodes in a 2x3 Clockwise Circuit:
#   Top Forward Row (Left -> Right):   [1. Population & Traits]  --->  [2. 4 Specialist Guilds]  --->  [3. 3D Crystal Oracle]
#   Bottom Update Row (Right -> Left): [6. Trait Co-Evolution]   <---  [5. Dual LoRA Update]     <---  [4. BIC Prune Whiteboard]

bw_c, bh_c = 25.0, 13.8
xs_loop = [6.0, 37.5, 69.0]
y_top_row = 25.0
y_bot_row = 5.2

# --- NODE 1 (Top-Left): Persistent Swarm Population ---
x = xs_loop[0]
rbox(ax, x, y_top_row, bw_c, bh_c, fc="#F5EEF8", ec="#6C3483", lw=1.6, rad=0.9, z=2)
ax.text(x + bw_c / 2, y_top_row + bh_c - 1.8, "1. Persistent Agent Swarm ($N = 128$ / $256$)",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#4A235A", zorder=4)
draw_swarm_dot_grid(ax, x + 6.6, y_top_row + 6.4, 8.6, 5.2, 10, 14, color_mode="rainbow", z=4)
draw_radar_star_icon(ax, x + 15.2, y_top_row + 6.6, r=2.0, col="#6C3483", z=4)
ax.text(x + 21.0, y_top_row + 6.6, "$z_i(t)$\n$+$  $\\Delta W_i(t)$\n$+$  Temp $\\tau_i$",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#4A235A", zorder=4)
ax.text(x + bw_c / 2, y_top_row + 1.6, "Affinity $p_i(t) \\times$ Board Scarcity",
        ha="center", va="center", fontsize=7.4, color="#566573", zorder=4)

# --- NODE 2 (Top-Center): 4 Parallel Functional Guilds ---
x = xs_loop[1]
rbox(ax, x, y_top_row, bw_c, bh_c, fc="#FEF9E7", ec="#B9770E", lw=1.6, rad=0.9, z=2)
ax.text(x + bw_c / 2, y_top_row + bh_c - 1.8, "2. Parallel Specialist Guilds",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#7E5109", zorder=4)
g_info = [
    ("EXP", "3D Specs", "#D35400"),
    ("MICRO", "Probes $\\phi_k$", "#117A65"),
    ("THEO", "Laws $\\psi_m$", "#1F618D"),
    ("PRED", "Stress / $\\Delta E$", "#7D3C98"),
]
gw_b = 5.3
for gi, (gn, gsub, gcol) in enumerate(g_info):
    gx = x + 1.15 + gi * (gw_b + 0.5)
    rbox(ax, gx, y_top_row + 4.1, gw_b, 5.8, fc="white", ec=gcol, lw=1.25, rad=0.5, z=3)
    rbox(ax, gx + 0.25, y_top_row + 7.4, gw_b - 0.5, 2.2, fc=gcol, ec="none", rad=0.3, z=4)
    ax.text(gx + gw_b / 2, y_top_row + 8.5, gn, ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=5)
    ax.text(gx + gw_b / 2, y_top_row + 5.6, gsub, ha="center", va="center", fontsize=6.8, fontweight="bold", color=gcol, zorder=5)
ax.text(x + bw_c / 2, y_top_row + 1.7, "Directed Pipeline:  EXP $\\to$ MICRO $\\to$ THEO $\\to$ PRED",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#7E5109", zorder=4)

# --- NODE 3 (Top-Right): 3D Atomistic Physics Oracle ---
x = xs_loop[2]
rbox(ax, x, y_top_row, bw_c, bh_c, fc="#FDF2E9", ec="#A04000", lw=1.6, rad=0.9, z=2)
ax.text(x + bw_c / 2, y_top_row + bh_c - 1.8, "3. Atomistic Physics Oracle",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#6E2C00", zorder=4)
draw_crystal_cube_icon(ax, x + 5.6, y_top_row + 6.5, size=2.6, active=True, z=4)
ax.text(x + 16.2, y_top_row + 7.2, "NVIDIA ALCHEMI\nMACE-MP-0 + FIRE2\n32 New 3D Supercells / Rnd",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#6E2C00", zorder=4)
ax.text(x + bw_c / 2, y_top_row + 1.7, "Ground-Truth $(\\sigma_{\\mathrm{hyd}}, \\sigma_{\\mathrm{vM}}, \\Delta E_{\\mathrm{relax}})$ & CV $\\Delta\\mathrm{BIC}$",
        ha="center", va="center", fontsize=7.2, color="#6E2C00", zorder=4)

# --- NODE 4 (Bottom-Right): Stigmergic Whiteboard + Backward-BIC Pruning ---
x = xs_loop[2]
rbox(ax, x, y_bot_row, bw_c, bh_c, fc="#EBF5FB", ec="#1F618D", lw=1.6, rad=0.9, z=2)
ax.text(x + bw_c / 2, y_bot_row + bh_c - 1.8, "4. Stigmergic Board & BIC Pruning",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#154360", zorder=4)
draw_whiteboard_icon(ax, x + 6.4, y_bot_row + 6.7, w=8.2, h=4.6, mode="prune", z=4)
ax.text(x + 17.6, y_bot_row + 6.8, "Keep Sharp $\\phi_k, \\psi_m$\nPrune Superseded Terms\n(Protect Cited $\\phi_k$)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#154360", zorder=4)
ax.text(x + bw_c / 2, y_bot_row + 1.7, "100 Verified Formulas $\\longrightarrow$ Compact 9 Probes + 5 Laws",
        ha="center", va="center", fontsize=7.2, color="#1F618D", fontweight="bold", zorder=4)

# --- NODE 5 (Bottom-Center): Dual-Scale Orthogonal LoRA Consolidation ---
x = xs_loop[1]
rbox(ax, x, y_bot_row, bw_c, bh_c, fc="#E8F8F5", ec="#085846", lw=2.0, rad=0.9, z=2)
ax.text(x + bw_c / 2, y_bot_row + bh_c - 1.8, "5. Dual Orthogonal Weight Update",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#085846", zorder=4)
draw_weight_stack_icon(ax, x + 7.6, y_bot_row + 6.6, w=11.6, trunk="distilled", pers="comb_orth", z=4)
ax.text(x + 19.3, y_bot_row + 6.8, "$W_0$\n$+\\, \\Delta W_{\\mathrm{SVD}}$\n$+\\, \\Delta W_i$\n($\\Delta W_i \\perp$ Trunk)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#085846", zorder=4)
ax.text(x + bw_c / 2, y_bot_row + 1.3, "95% Distinct Specialist Brains ($N_{\\mathrm{eff}} = 121/128$)",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color="#085846", zorder=4)

# --- NODE 6 (Bottom-Left): Phenotypic Trait Co-Evolution ---
x = xs_loop[0]
rbox(ax, x, y_bot_row, bw_c, bh_c, fc="#FDEDEC", ec="#943126", lw=1.6, rad=0.9, z=2)
ax.text(x + bw_c / 2, y_bot_row + bh_c - 1.8, "6. Trait Co-Evolution $z_i(t \\to t+1)$",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#78281F", zorder=4)
# Two clean mini-badges: Winner Lock vs. Loser Shift
rbox(ax, x + 1.5, y_bot_row + 4.4, 10.4, 5.4, fc="white", ec="#117A65", lw=1.1, rad=0.45, z=3)
ax.text(x + 6.7, y_bot_row + 8.2, "Winners ($f_i \\uparrow$)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#117A65", zorder=4)
ax.text(x + 6.7, y_bot_row + 5.9, "Lock guild $p_i$\nCool temp $\\tau_i$", ha="center", va="center", fontsize=6.9, color="#1C2833", zorder=4)

rbox(ax, x + 13.1, y_bot_row + 4.4, 10.4, 5.4, fc="white", ec="#C0392B", lw=1.1, rad=0.45, z=3)
ax.text(x + 18.3, y_bot_row + 8.2, "Non-Winners", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#C0392B", zorder=4)
ax.text(x + 18.3, y_bot_row + 5.9, "Shift to scarce\nRepel & heat $\\tau_i$", ha="center", va="center", fontsize=6.9, color="#1C2833", zorder=4)
ax.text(x + bw_c / 2, y_bot_row + 1.7, "Self-Organized Guild Modularity $Q = +0.24$",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#78281F", zorder=4)

# --- CLOCKWISE CIRCUIT ARROWS (1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 1) ---
# 1 -> 2
wire(ax, xs_loop[0] + bw_c + 0.3, y_top_row + bh_c / 2, xs_loop[1] - 0.3, y_top_row + bh_c / 2, col="#4A235A", lw=2.2)
ax.text(34.25, y_top_row + bh_c / 2 + 1.5, "Charters", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#4A235A")
# 2 -> 3
wire(ax, xs_loop[1] + bw_c + 0.3, y_top_row + bh_c / 2, xs_loop[2] - 0.3, y_top_row + bh_c / 2, col="#B9770E", lw=2.2)
ax.text(65.75, y_top_row + bh_c / 2 + 1.5, "Code & Specs", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#7E5109")
# 3 -> 4 (Down on Right)
wire(ax, xs_loop[2] + bw_c / 2, y_top_row - 0.3, xs_loop[2] + bw_c / 2, y_bot_row + bh_c + 0.3, col="#A04000", lw=2.2)
ax.text(xs_loop[2] + bw_c / 2 + 4.8, 22.0, "Verified\nResiduals", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#A04000")
# 4 -> 5 (Right -> Left along Bottom)
wire(ax, xs_loop[2] - 0.3, y_bot_row + bh_c / 2, xs_loop[1] + bw_c + 0.3, y_bot_row + bh_c / 2, col="#1F618D", lw=2.2)
ax.text(65.75, y_bot_row + bh_c / 2 + 1.5, "Elite Data", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#154360")
# 5 -> 6 (Right -> Left along Bottom)
wire(ax, xs_loop[1] - 0.3, y_bot_row + bh_c / 2, xs_loop[0] + bw_c + 0.3, y_bot_row + bh_c / 2, col="#085846", lw=2.2)
ax.text(34.25, y_bot_row + bh_c / 2 + 1.5, "Fitness $f_i$", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#085846")
# 6 -> 1 (Up on Left — Next Round t+1!)
wire(ax, xs_loop[0] + bw_c / 2, y_bot_row + bh_c + 0.3, xs_loop[0] + bw_c / 2, y_top_row - 0.3, col="#085846", lw=2.4)
ax.text(xs_loop[0] + bw_c / 2 - 4.5, 22.0, "Round\n$t + 1$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#085846")

fig.savefig("figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.png", dpi=240)
fig.savefig("figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.pdf")
plt.close(fig)
print("Saved minimalist iconic SI Schematic -> figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.{png,pdf}")
