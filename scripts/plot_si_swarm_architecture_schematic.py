#!/usr/bin/env python3
"""
SI Architectural Taxonomy & Closed-Loop Algorithmic Flow Schematic:
  `figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.{png,pdf}`

Two-tier vector schematic for Supplementary Information (or Methods):
  - Panel a (Top): Visual Taxonomy of the 5 Swarm System Families Built & Tested (Families I -> V),
    explicitly illustrating for each family:
      * Frozen Base Transformer `W_base`
      * Shared LoRA Trunk `dW_shared` (absent vs. unbounded expanding vs. SVD-bounded rank <= 24)
      * Specialist LoRA Adapters (none vs. 4 Guild LoRAs vs. N siloed LoRAs vs. N orthogonal r=8 Personal LoRAs)
      * Coordination & Trait Layer (No board vs. Stigmergic Board vs. Scarcity + Evolving 8D Traits + BIC Pruning)
  - Panel b (Bottom): Closed-Loop Round-by-Round Execution & Dual-Scale Weight-Consolidation Flow
    inside Flagship Family V (`v7`: `W_i(t) = W_base + dW_shared(t) + dW_i(t)` & `z_i(t) -> z_i(t+1)`).
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

os.makedirs("figures", exist_ok=True)


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, pad=0.35, ls="-", alpha=1.0, z=2):
    patch = FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size=0.75",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x0, y0, x1, y1, col="#34495E", lw=1.6, rad=0.0, style="-|>,head_length=5.5,head_width=3.2", ls="-", z=6):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        color=col, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(arr)
    return arr


fig = plt.figure(figsize=(18.8, 12.6), dpi=240)
ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

# Title Banner
ax.text(
    50.0, 98.1,
    "Architectural Taxonomy of Multi-Agent Scientific Swarms & Closed-Loop Co-Evolution Algorithm",
    ha="center", va="center", fontsize=14.2, fontweight="bold", color="#1C2833",
)
ax.text(
    50.0, 95.8,
    "Progression from Unverified / Shared-Brain Swarms (Families I–III) and Siloed Adapters (Family IV) to Flagship Bounded-Trunk + Per-Agent LoRA + Trait Swarms (Family V)",
    ha="center", va="center", fontsize=9.6, color="#566573",
)

# ==============================================================================
# PANEL A: 5 SWARM SYSTEM FAMILIES SIDE-BY-SIDE (y = 50.5 .. 93.2)
# ==============================================================================
ax.text(1.5, 93.3, "a  Taxonomy of the Five Swarm Architectures Built & Evaluated", ha="left", va="center", fontsize=11.6, fontweight="bold", color="#1C2833")

card_y = 50.5
card_h = 41.2
card_w = 18.6
xs_cards = [1.4 + i * 19.6 for i in range(5)]

FAMILIES = [
    {
        "title": "Family I: Unverified /\nNo-Board Controls",
        "sub": "N = 64  (Control Baselines)",
        "border": "#A93226",
        "bg": "#FDEDEC",
        "hdr_bg": "#A93226",
        "eq": "$W_i = W_{\\mathrm{base}} + \\Delta W_{\\mathrm{shared}}$",
        "board_txt": "No Whiteboard  OR\nNo ALCHEMI Oracle",
        "board_fc": "#F5B7B1",
        "trunk_mode": "shared_simple",
        "pers_mode": "none",
        "trait_txt": "Homogeneous prompts\n(No traits, no roles)",
        "verdict": "Law $R^2 = 0.02–0.03$\nFails: Hallucination / silos",
        "verdict_col": "#922B21",
    },
    {
        "title": "Family II: Unified\nShared-Trunk Swarm",
        "sub": "N = 4..128  (Shared-Brain Swarms)",
        "border": "#2471A3",
        "bg": "#F4F9FD",
        "hdr_bg": "#2471A3",
        "eq": "$W_i = W_{\\mathrm{base}} + \\bigoplus_{q=1}^t \\Delta W_q$",
        "board_txt": "Stigmergic Whiteboard\n(Fixed or Emergent Roles)",
        "board_fc": "#D4E6F1",
        "trunk_mode": "orth_expanding",
        "pers_mode": "none",
        "trait_txt": "Prompt-only role selection\n(All agents share 1 brain)",
        "verdict": "Fixed: $R^2 = 0.788$ | Clones: $0.56$\nLimit: Zero weight diversity",
        "verdict_col": "#1F618D",
    },
    {
        "title": "Family III: Guild-\nBranched LoRA Swarm",
        "sub": "N = 64  (Role-Branched Adapters)",
        "border": "#B7950B",
        "bg": "#FEFBF1",
        "hdr_bg": "#9A7D0A",
        "eq": "$W_i = W_{\\mathrm{base}} + \\Delta W_{\\mathrm{tr}} + \\Delta W_{g(i)}$",
        "board_txt": "Scarcity Whiteboard\n(4 Guild Niches)",
        "board_fc": "#FCF3CF",
        "trunk_mode": "orth_expanding",
        "pers_mode": "guild4",
        "trait_txt": "4 Guild Adapters ($g \\in \\{\\mathrm{E,M,T,P}\\}$)\n(Clones inside each guild)",
        "verdict": "Law $R^2 = 0.612–0.631$\nLimit: Only 4 guild brains",
        "verdict_col": "#7D6608",
    },
    {
        "title": "Family IV: Pure Personal\nLoRAs (No Trunk)",
        "sub": "N = 64 → 128  (Siloed Adapter Ablation)",
        "border": "#CA6F1E",
        "bg": "#FDF6F0",
        "hdr_bg": "#BA4A00",
        "eq": "$W_i = W_{\\mathrm{base}} + \\Delta W_i$  ($\\Delta W_{\\mathrm{tr}}=0$)",
        "board_txt": "Scarcity Whiteboard\n(Append-Only Equations)",
        "board_fc": "#FAD7A0",
        "trunk_mode": "none",
        "pers_mode": "persN",
        "trait_txt": "$N$ Personal LoRAs ($r=4$) +\n$N$ Evolving 8D Traits $z_i(t)$",
        "verdict": "$N=64$: $0.715$ → $N=128$: $0.535$\nFails at $N=128$: $1/N$ silos",
        "verdict_col": "#A04000",
    },
    {
        "title": "Family V: Bounded Trunk\n+ Personal LoRAs + Prune",
        "sub": "N = 128×48R, 256×32R (Flagship)",
        "border": "#085846",
        "bg": "#EBF7F4",
        "hdr_bg": "#085846",
        "eq": "$W_i = W_{\\mathrm{base}} + \\Delta W_{\\mathrm{SVD}} + \\Delta W_i$",
        "board_txt": "Scarcity Whiteboard +\nBackward-BIC Pruning",
        "board_fc": "#A3E4D7",
        "trunk_mode": "svd_bounded",
        "pers_mode": "persN_r8",
        "trait_txt": "$N$ Orth. LoRAs ($r=8$, $\\perp$ Trunk)\n+ $N$ Evolving 8D Traits $z_i(t)$",
        "verdict": "OVERALL WINNER: $R^2 = 0.844$,\nLaw $0.98$ / Neural $1.99$ GPa",
        "verdict_col": "#085846",
    },
]

for idx_f, (xc, fam) in enumerate(zip(xs_cards, FAMILIES)):
    is_v7 = (idx_f == 4)
    rbox(ax, xc, card_y, card_w, card_h, fc=fam["bg"], ec=fam["border"], lw=2.3 if is_v7 else 1.35, z=2)
    # Header pill
    rbox(ax, xc + 0.35, card_y + card_h - 6.3, card_w - 0.7, 5.9, fc=fam["hdr_bg"], ec="none", pad=0.15, z=3)
    ax.text(xc + card_w / 2, card_y + card_h - 2.45, fam["title"], ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=4)
    ax.text(xc + card_w / 2, card_y + card_h - 5.15, fam["sub"], ha="center", va="center", fontsize=7.2, color="#ECF0F1", zorder=4)

    # 1) Whiteboard Box inside card (y = 79.8 .. 84.4)
    rbox(ax, xc + 1.0, 79.7, card_w - 2.0, 4.7, fc=fam["board_fc"], ec=fam["border"], lw=0.9, pad=0.15, z=3)
    ax.text(xc + card_w / 2, 82.05, fam["board_txt"], ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1C2833", zorder=4)

    # 2) Weight Equation Strip (y = 76.2)
    ax.text(xc + card_w / 2, 77.2, fam["eq"], ha="center", va="center", fontsize=7.9, color="#1C2833", fontweight="bold", zorder=4)

    # 3) Visual Neural Weight Stack Diagram (y = 61.8 .. 75.2)
    # Base Model Block `W_base`
    rbox(ax, xc + 1.4, 71.2, card_w - 2.8, 3.8, fc="#D5D8DC", ec="#566573", lw=1.0, pad=0.12, z=3)
    ax.text(xc + card_w / 2, 73.1, "Frozen Base LLM $W_{\\mathrm{base}}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#2C3E50", zorder=4)

    # Shared Trunk Sub-block (y = 66.5 .. 70.6)
    tm = fam["trunk_mode"]
    if tm == "none":
        rbox(ax, xc + 1.4, 66.5, card_w - 2.8, 3.9, fc="#F8F9F9", ec="#BDC3C7", lw=0.9, ls="--", pad=0.12, z=3)
        ax.text(xc + card_w / 2, 68.45, "No Shared Trunk ($\\Delta W_{\\mathrm{shared}} = 0$)", ha="center", va="center", fontsize=7.0, color="#7F8C8D", zorder=4)
    elif tm == "shared_simple":
        rbox(ax, xc + 1.4, 66.5, card_w - 2.8, 3.9, fc="#FADBD8", ec="#A93226", lw=0.95, pad=0.12, z=3)
        ax.text(xc + card_w / 2, 68.45, "Shared Adapter $\\Delta W_{\\mathrm{shared}}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#78281F", zorder=4)
    elif tm == "orth_expanding":
        rbox(ax, xc + 1.4, 66.5, card_w - 2.8, 3.9, fc="#AED6F1", ec="#1F618D", lw=1.0, pad=0.12, z=3)
        ax.text(xc + card_w / 2, 68.45, "Orth. Trunk $\\Delta W_1 \\oplus \\dots \\oplus \\Delta W_t$ (Unbounded)", ha="center", va="center", fontsize=6.85, fontweight="bold", color="#154360", zorder=4)
    elif tm == "svd_bounded":
        rbox(ax, xc + 1.4, 66.5, card_w - 2.8, 3.9, fc="#76D7C4", ec="#085846", lw=1.2, pad=0.12, z=3)
        ax.text(xc + card_w / 2, 68.45, "SVD-Bounded Orth. Trunk ($\\mathrm{rank} \\leq 24$)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#06392E", zorder=4)

    # Personal / Specialist Adapter Sub-blocks (y = 61.4 .. 65.8)
    pm = fam["pers_mode"]
    if pm == "none":
        rbox(ax, xc + 1.4, 61.4, card_w - 2.8, 4.3, fc="#F8F9F9", ec="#BDC3C7", lw=0.9, ls="--", pad=0.12, z=3)
        ax.text(xc + card_w / 2, 63.55, "No Specialist LoRAs ($\\Delta W_i = 0$)", ha="center", va="center", fontsize=7.0, color="#7F8C8D", zorder=4)
    elif pm == "guild4":
        g_cols = ["#D35400", "#117A65", "#1F618D", "#7D3C98"]
        g_lbls = ["E", "M", "T", "P"]
        bw = (card_w - 3.4) / 4.0
        for gi in range(4):
            gx = xc + 1.4 + gi * (bw + 0.2)
            rbox(ax, gx, 61.4, bw, 4.3, fc=g_cols[gi], ec="white", lw=0.8, pad=0.06, alpha=0.88, z=3)
            ax.text(gx + bw / 2, 63.55, f"$\\Delta W_{{\\mathrm{{{g_lbls[gi]}}}}}$", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white", zorder=4)
    elif pm in ("persN", "persN_r8"):
        n_mini = 8
        bw = (card_w - 3.5) / float(n_mini)
        p_cols = ["#D35400", "#E67E22", "#117A65", "#16A085", "#1F618D", "#2980B9", "#7D3C98", "#8E44AD"]
        for mi in range(n_mini):
            mx = xc + 1.4 + mi * (bw + 0.1)
            rbox(ax, mx, 62.3, bw, 3.4, fc=p_cols[mi], ec="white", lw=0.6, pad=0.04, alpha=0.92, z=3)
        lbl_p = "$N$ Personal LoRAs ($r=8$, $\\perp$ Trunk)" if pm == "persN_r8" else "$N$ Siloed Personal LoRAs ($r=4$)"
        ax.text(xc + card_w / 2, 61.45, lbl_p, ha="center", va="center", fontsize=6.9, fontweight="bold", color="#085846" if pm == "persN_r8" else "#A04000", zorder=4)

    # 4) Trait / Routing description (y = 56.8 .. 60.2)
    ax.text(xc + card_w / 2, 58.3, fam["trait_txt"], ha="center", va="center", fontsize=7.15, color="#2C3E50", zorder=4)

    # 5) Bottom Empirical Verdict Box (y = 51.3 .. 55.9)
    rbox(ax, xc + 0.9, 51.3, card_w - 1.8, 4.6, fc="white", ec=fam["verdict_col"], lw=1.2 if is_v7 else 0.9, pad=0.14, z=3)
    ax.text(xc + card_w / 2, 53.6, fam["verdict"], ha="center", va="center", fontsize=7.25, fontweight="bold", color=fam["verdict_col"], zorder=4)

# Progression arrows between Family cards
for i in range(4):
    x_r = xs_cards[i] + card_w - 0.15
    x_l = xs_cards[i + 1] + 0.15
    arrow(ax, x_r, 71.0, x_l, 71.0, col="#085846" if i == 3 else "#7F8C8D", lw=2.0 if i == 3 else 1.3)

# ==============================================================================
# PANEL B: CLOSED-LOOP EXECUTION & CONSOLIDATION FLOW OF FLAGSHIP FAMILY V (v7)
# ==============================================================================
ax.axhline(47.8, color="#BDC3C7", lw=1.1, ls="-")
ax.text(
    1.5, 45.4,
    "b  Closed-Loop Discovery, Pruning & Dual-Scale Weight Consolidation Inside Flagship Family V (Round $t \\to t+1$)",
    ha="left", va="center", fontsize=11.6, fontweight="bold", color="#085846",
)

# 5 Horizontal Stage Boxes across y = 12.0 .. 42.6, plus Feedback Loop along y = 4.2 .. 10.5!
st_y = 12.5
st_h = 30.2
st_w = 18.2
xs_st = [1.4 + i * 19.7 for i in range(5)]

# --- STAGE 1: Trait + Scarcity Routing ---
x1 = xs_st[0]
rbox(ax, x1, st_y, st_w, st_h, fc="#F4ECF7", ec="#6C3483", lw=1.4, z=2)
rbox(ax, x1 + 0.35, st_y + st_h - 4.8, st_w - 0.7, 4.4, fc="#6C3483", ec="none", pad=0.12, z=3)
ax.text(x1 + st_w / 2, st_y + st_h - 2.6, "1. Trait × Scarcity Routing", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

rbox(ax, x1 + 1.0, 29.8, st_w - 2.0, 7.2, fc="white", ec="#8E44AD", lw=0.95, pad=0.15, z=3)
ax.text(x1 + st_w / 2, 35.1, "Persistent Agent $i \\in \\{1..N\\}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#4A235A", zorder=4)
ax.text(x1 + st_w / 2, 32.2, "$z_i(t) = [p_{\\mathrm{E,M,T,P}},\\; u_{\\mathrm{temp}},$\n$u_{\\mathrm{struct}},\\; u_{\\mathrm{outlier}},\\; u_{\\mathrm{nonlin}}]$", ha="center", va="center", fontsize=7.1, color="#1C2833", zorder=4)

rbox(ax, x1 + 1.0, 21.2, st_w - 2.0, 7.3, fc="white", ec="#8E44AD", lw=0.95, pad=0.15, z=3)
ax.text(x1 + st_w / 2, 26.5, "Decentralized Niche Utility", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#4A235A", zorder=4)
ax.text(x1 + st_w / 2, 23.5, "$U_{i,g} = p_{i,g}(t) \\cdot \\mathrm{Scarcity}_g(\\mathrm{board})$\n prevents monoculture stampedes", ha="center", va="center", fontsize=6.95, color="#2C3E50", zorder=4)

rbox(ax, x1 + 1.0, 13.7, st_w - 2.0, 6.3, fc="#EBDEF0", ec="#6C3483", lw=0.9, pad=0.15, z=3)
ax.text(x1 + st_w / 2, 16.85, "Personal LoRA $\\Delta W_i(t)$ + Temp $\\tau_i$\nauthors unique 1-line CHARTER\navoiding last 6 peers' claims", ha="center", va="center", fontsize=6.95, color="#1C2833", zorder=4)

# --- STAGE 2: Parallel Guild Execution + ALCHEMI Oracle ---
x2 = xs_st[1]
rbox(ax, x2, st_y, st_w, st_h, fc="#FEF9E7", ec="#B9770E", lw=1.4, z=2)
rbox(ax, x2 + 0.35, st_y + st_h - 4.8, st_w - 0.7, 4.4, fc="#B9770E", ec="none", pad=0.12, z=3)
ax.text(x2 + st_w / 2, st_y + st_h - 2.6, "2. Parallel Guilds & Oracle", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

guild_rows = [
    (33.4, "#D35400", "EXP: propose_protocols(rng)\n→ 32 new 3D alloy specs/rnd"),
    (28.0, "#117A65", "MICRO: compute_feature(s)\n→ 3D atomic probe $\\phi_k(s)$"),
    (22.6, "#1F618D", "THEO: compute_invariant(d)\n→ nonlinear law $\\psi_m(d)$ citing $\\phi_k$"),
    (17.2, "#7D3C98", "PRED: Ensemble (σ_hyd, σ_vm, ΔE)\n→ fitness-weighted constitutive"),
]
for gy, gcol, gtxt in guild_rows:
    rbox(ax, x2 + 0.9, gy, st_w - 1.8, 4.8, fc="white", ec=gcol, lw=1.05, pad=0.12, z=3)
    ax.text(x2 + st_w / 2, gy + 2.4, gtxt, ha="center", va="center", fontsize=6.85, fontweight="bold", color=gcol, zorder=4)

rbox(ax, x2 + 0.9, 13.3, st_w - 1.8, 3.3, fc="#FAD7A0", ec="#935116", lw=1.1, pad=0.10, z=3)
ax.text(x2 + st_w / 2, 14.95, "NVIDIA ALCHEMI (FIRE2 + MACE-MP-0)", ha="center", va="center", fontsize=6.95, fontweight="bold", color="#6E2C00", zorder=4)

# --- STAGE 3: Stigmergic Whiteboard + Backward-BIC Pruning ---
x3 = xs_st[2]
rbox(ax, x3, st_y, st_w, st_h, fc="#EBF5FB", ec="#1F618D", lw=1.4, z=2)
rbox(ax, x3 + 0.35, st_y + st_h - 4.8, st_w - 0.7, 4.4, fc="#1F618D", ec="none", pad=0.12, z=3)
ax.text(x3 + st_w / 2, st_y + st_h - 2.6, "3. Backward-BIC Pruning", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

rbox(ax, x3 + 1.0, 29.5, st_w - 2.0, 7.5, fc="white", ec="#2471A3", lw=0.95, pad=0.15, z=3)
ax.text(x3 + st_w / 2, 35.1, "Forward Verification Gate", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#154360", zorder=4)
ax.text(x3 + st_w / 2, 32.0, "Accept novel $\\phi_k, \\psi_m$ only if\n$|\\mathrm{corr}| < 0.85$ & 5-fold CV $\\Delta\\mathrm{BIC} > 1$", ha="center", va="center", fontsize=6.95, color="#1C2833", zorder=4)

rbox(ax, x3 + 1.0, 20.6, st_w - 2.0, 7.7, fc="white", ec="#2471A3", lw=0.95, pad=0.15, z=3)
ax.text(x3 + st_w / 2, 26.4, "Backward-BIC Basis Pruning", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#154360", zorder=4)
ax.text(x3 + st_w / 2, 23.3, "Drop superseded early $\\psi_m$ & unused $\\phi_k$\nwhen CV BIC improves (strictly\nprotecting $\\phi_k$ cited inside active $\\psi_m$!)", ha="center", va="center", fontsize=6.8, color="#1C2833", zorder=4)

rbox(ax, x3 + 1.0, 13.5, st_w - 2.0, 5.9, fc="#D4E6F1", ec="#1F618D", lw=0.95, pad=0.15, z=3)
ax.text(x3 + st_w / 2, 16.45, "Scaffolding & Replacement:\n100 verified formulas tested →\ncompact 9 probes + 5 laws ($R^2=0.844$)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#154360", zorder=4)

# --- STAGE 4: Dual-Scale Orthogonal LoRA Consolidation ---
x4 = xs_st[3]
rbox(ax, x4, st_y, st_w, st_h, fc="#E8F8F5", ec="#085846", lw=1.8, z=2)
rbox(ax, x4 + 0.35, st_y + st_h - 4.8, st_w - 0.7, 4.4, fc="#085846", ec="none", pad=0.12, z=3)
ax.text(x4 + st_w / 2, st_y + st_h - 2.6, "4. Dual Orthogonal LoRAs", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

rbox(ax, x4 + 1.0, 28.2, st_w - 2.0, 8.8, fc="white", ec="#0E6E58", lw=1.05, pad=0.15, z=3)
ax.text(x4 + st_w / 2, 35.2, "Step 4a: SVD-Bounded Trunk", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#085846", zorder=4)
ax.text(x4 + st_w / 2, 31.4, "• Thin-QR SVD keeps top rank $\\leq 20$\n• Add $r=4$ block $\\perp V_{\\mathrm{in,ref}}, Q_{\\mathrm{trunk}}$\n• Train on frontier crystals + elite code", ha="center", va="center", fontsize=6.8, color="#1C2833", zorder=4)

rbox(ax, x4 + 1.0, 18.2, st_w - 2.0, 8.9, fc="white", ec="#0E6E58", lw=1.05, pad=0.15, z=3)
ax.text(x4 + st_w / 2, 25.3, "Step 4b: $N$ Personal LoRAs ($r=8$)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#085846", zorder=4)
ax.text(x4 + st_w / 2, 21.4, "• Batched torch.bmm over $N=128/256$\n• Train $(A_i, B_i)$ on own wins + $u_{\\mathrm{outlier}}$\n• Project $Q_{\\mathrm{trunk}}^\\top B_i = 0$ ($\\Delta W_i \\perp \\Delta W_{\\mathrm{SVD}}$)", ha="center", va="center", fontsize=6.8, color="#1C2833", zorder=4)

rbox(ax, x4 + 1.0, 13.5, st_w - 2.0, 3.8, fc="#A3E4D7", ec="#085846", lw=0.95, pad=0.12, z=3)
ax.text(x4 + st_w / 2, 15.4, "Weight Rank $N_{\\mathrm{eff}} = 121/128$ & $227/256$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#06392E", zorder=4)

# --- STAGE 5: Phenotypic Trait Co-Evolution ---
x5 = xs_st[4]
rbox(ax, x5, st_y, st_w, st_h, fc="#FDEDEC", ec="#943126", lw=1.4, z=2)
rbox(ax, x5 + 0.35, st_y + st_h - 4.8, st_w - 0.7, 4.4, fc="#943126", ec="none", pad=0.12, z=3)
ax.text(x5 + st_w / 2, st_y + st_h - 2.6, "5. Trait Co-Evolution", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=4)

rbox(ax, x5 + 1.0, 28.8, st_w - 2.0, 8.2, fc="white", ec="#B03A2E", lw=0.95, pad=0.15, z=3)
ax.text(x5 + st_w / 2, 35.1, "Verified Winners ($f_i > \\mathrm{median}$)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#78281F", zorder=4)
ax.text(x5 + st_w / 2, 31.8, "• Reinforce winning guild $p_i(t+1)$\n• Cool exploration temp $u_{\\mathrm{temp}}$\n• Lock in specialist niche", ha="center", va="center", fontsize=6.9, color="#1C2833", zorder=4)

rbox(ax, x5 + 1.0, 19.3, st_w - 2.0, 8.3, fc="white", ec="#B03A2E", lw=0.95, pad=0.15, z=3)
ax.text(x5 + st_w / 2, 25.7, "Non-Winners ($f_i \\leq \\mathrm{median}$)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#78281F", zorder=4)
ax.text(x5 + st_w / 2, 22.3, "• Shift $p_i$ toward scarce guilds\n• Repel from nearest style neighbor\n• Boost $u_{\\mathrm{temp}}$ to escape rut", ha="center", va="center", fontsize=6.9, color="#1C2833", zorder=4)

rbox(ax, x5 + 1.0, 13.5, st_w - 2.0, 4.7, fc="#F5B7B1", ec="#943126", lw=0.95, pad=0.12, z=3)
ax.text(x5 + st_w / 2, 15.85, "Emergent Network Modularity\n$Q(t) = +0.24$, Citation Pipeline", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#641E16", zorder=4)

# Forward Stage Arrows (1 -> 2 -> 3 -> 4 -> 5)
for i in range(4):
    arrow(ax, xs_st[i] + st_w - 0.1, 27.5, xs_st[i + 1] + 0.1, 27.5, col="#1C2833", lw=2.0)

# Closed-Loop Feedback Return Bus along Bottom (Stage 5 -> Stage 1 for Round t+1)
ax.plot([x5 + st_w / 2, x5 + st_w / 2, x1 + st_w / 2], [12.3, 6.2, 6.2], color="#085846", lw=2.2, zorder=5)
arrow(ax, x1 + st_w / 2, 6.2, x1 + st_w / 2, 12.3, col="#085846", lw=2.2)
rbox(ax, 27.0, 3.8, 46.0, 4.8, fc="#E8F8F5", ec="#085846", lw=1.3, pad=0.15, z=6)
ax.text(
    50.0, 6.2,
    "Closed-Loop Recursive Self-Organization ($t \\to t+1$ across $32–48$ Rounds): Updated $W_i(t+1)$, $z_i(t+1)$ & Pruned Symbolic Basis",
    ha="center", va="center", fontsize=8.3, fontweight="bold", color="#085846", zorder=7,
)

fig.savefig("figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.png", dpi=240)
fig.savefig("figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.pdf")
plt.close(fig)
print("Saved SI Architecture Taxonomy & Flow Schematic -> figures/Fig_SI_Swarm_Architecture_Taxonomy_and_Flow.{png,pdf}")
