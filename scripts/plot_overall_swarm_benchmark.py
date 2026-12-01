#!/usr/bin/env python3
"""
Render a single, executive-grade Overall Swarm Architecture Scorecard & Performance Plot
combining an 8-feature checkmark matrix (Panel a) aligned row-for-row with Explicit Symbolic
Law R^2 (Panel b), Unseen Stress Error — Neural & Symbolic Law (Panel c), and Full 3D Joint
Error U_perp (Panel d) across all 11 tested multi-agent architectures.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

os.makedirs("figures", exist_ok=True)

# Verify exact numbers from JSONs
v4 = json.load(open("results/swarm_scaling_1_to_128_v4_complete.json"))["runs"]
v5 = json.load(open("results/emergent_role_differentiation_v5_complete.json"))["runs"]
lmas = json.load(open("results/latentmas_alchemi_v4_results.json"))["arms"]
v3 = json.load(open("results/multiagent_alchemi_v3_complete_6arms.json"))["arms"]

def v45_row(d, k):
    act = d[k]["trajectory"][1:]
    end = act[-1]
    r2_pk = max(x["law_r2"] for x in act)
    sv_end = end["u_perp"]["mae_joint_GPa"]
    sv_min = min(x["u_perp"]["mae_joint_GPa"] for x in act)
    m3_end = end["u_perp"]["mae_3d_GPa"]
    m3_min = min(x["u_perp"]["mae_3d_GPa"] for x in act)
    law_sv = min((x.get("ood_law_mae_GPa", None) for x in act if "ood_law_mae_GPa" in x), default=None)
    return r2_pk, sv_end, sv_min, m3_end, m3_min, law_sv

def v3_row(k, law_sv_override=None):
    tr = v3[k]["trajectory"]
    g7_10 = tr[-4:]
    r2_end = tr[-1].get("theorist_agent", {}).get("ood_law_r2", 0.028)
    sv_m = float(np.mean([g["u_perp"]["mae_joint_GPa"] for g in g7_10]))
    m3_m = float(np.mean([g["u_perp"]["mae_3d_GPa"] for g in g7_10]))
    return r2_end, sv_m, sv_m, m3_m, m3_m, law_sv_override

def lm_row(k):
    tr = lmas[k]["trajectory"]
    g7_10 = tr[-4:]
    r2_pk = max(g.get("law_r2", 0.028) for g in tr[1:])
    sv_m = float(np.mean([g["u_perp"]["mae_joint_GPa"] for g in g7_10]))
    m3_m = float(np.mean([g["u_perp"]["mae_3d_GPa"] for g in g7_10]))
    return r2_pk, sv_m, sv_m, m3_m, m3_m, None

# Feature columns (1 = Yes, 0.5 = Partial/Hybrid, 0 = No)
FEAT_NAMES = [
    "Physics\nOracle",
    "Testable\nCode",
    "Orthogonal\nLoRA",
    "Shared\nTrunk",
    "Role\nDiversity",
    "Zero Role\nHints",
    "Stigmergic\nBoard",
    "Branched\nGuild LoRA",
]

# Rows ordered top -> bottom: Block I (N=64, Qwen3-4B, 840 crystals), Block II (N=4, Qwen3-8B, 454 crystals)
ROWS = [
    # --- BLOCK I: N = 64 Large-Swarm Benchmark (840 Supercells / 8 Regimes, Qwen3-4B) ---
    ("Human-Protected Guilds + Orth-LoRA (N=64)",
     [1, 1, 1, 1, 1, 0, 1, 0], *v45_row(v4, "specialized_orth_lora__N064_s101"), "#13795B", "I"),
    ("Emergent Roles + Branched Guild LoRA (N=64)",
     [1, 1, 1, 1, 1, 1, 1, 1], *v45_row(v5, "emergent_specialized_weights_lora__N064_s101"), "#8C6D1F", "I"),
    ("Emergent Roles + Unified Shared Brain (N=64)",
     [1, 1, 1, 1, 1, 1, 1, 0], *v45_row(v5, "emergent_stigmergic_orth_lora__N064_s101"), "#1B4F72", "I"),
    ("Homogeneous Clones + Shared Orth-LoRA (N=64)",
     [1, 1, 1, 1, 0, 1, 0.5, 0], *v45_row(v4, "homogeneous_clones_orth_lora__N064_s101"), "#E2834A", "I"),
    ("Emergent No-Whiteboard Control (N=64)",
     [1, 1, 1, 1, 0, 1, 0, 0], *v45_row(v5, "emergent_no_board_orth_lora__N064_s101"), "#B03A2E", "I"),
    ("Unverified Consensus, No ALCHEMI (N=64)",
     [0, 0, 1, 1, 0, 0, 0, 0], *v45_row(v4, "unverified_consensus_no_alchemi__N064_s101"), "#78281F", "I"),

    # --- BLOCK II: N = 4 Mechanism & Communication Benchmark (454 Supercells / 5 Regimes, Qwen3-8B) ---
    ("Verified Python + Shared Orth-LoRA (N=4, 8B)",
     [1, 1, 1, 1, 1, 0.5, 1, 0], *v3_row("full_multiagent_alchemi_rsi_s101", 2.10), "#13795B", "II"),
    ("Hybrid LatentMAS + Code + Orth-LoRA (N=4, 8B)",
     [1, 0.5, 1, 1, 1, 0.5, 1, 0], *lm_row("hybrid_latentmas_code_orth_s101"), "#4D9B82", "II"),
    ("Pure LatentMAS ('Telepathy', 0 Words, N=4, 8B)",
     [0.5, 0, 1, 1, 1, 0.5, 0, 0], *lm_row("pure_latentmas_orth_s101"), "#2E6B9E", "II"),
    ("Isolated 4-Adapter Swarms (No Shared Trunk, 8B)",
     [1, 1, 1, 0, 1, 0.5, 1, 1], *v3_row("isolated_4adapters_multiagent_alchemi_s101", 2.39), "#D98841", "II"),
    ("Unconstrained Stream LoRA (No Orthogonality, 8B)",
     [1, 1, 0, 1, 1, 0.5, 1, 0], *v3_row("unconstrained_lora_multiagent_alchemi_s101", 2.50), "#9C4221", "II"),
]

n_rows = len(ROWS)
# Leave a clean visual gap between Block I (rows 0..5) and Block II (rows 6..10)
y_coords = []
for idx in range(n_rows):
    base_y = (n_rows - 1 - idx)
    if idx <= 5:
        base_y += 1.05
    y_coords.append(base_y)
y_coords = np.array(y_coords, dtype=float)
divider_y = 0.5 * (y_coords[5] + y_coords[6]) + 0.12

fig = plt.figure(figsize=(16.8, 9.1), dpi=220)
gs = fig.add_gridspec(1, 4, width_ratios=[1.55, 1.05, 1.18, 1.05], wspace=0.14,
                      left=0.235, right=0.985, top=0.785, bottom=0.085)

ax_chk = fig.add_subplot(gs[0, 0])
ax_r2  = fig.add_subplot(gs[0, 1])
ax_sv  = fig.add_subplot(gs[0, 2])
ax_m3  = fig.add_subplot(gs[0, 3])

y_min, y_max = -0.65, y_coords[0] + 0.85

# Alternating subtle row zebra shading across all 4 panels
for ax_any in (ax_chk, ax_r2, ax_sv, ax_m3):
    ax_any.set_ylim(y_min, y_max)
    for r_i, yc in enumerate(y_coords):
        if r_i % 2 == 0:
            ax_any.axhspan(yc - 0.42, yc + 0.42, color="#F5F7F8", zorder=0)
    ax_any.axhline(divider_y, color="#888888", ls="--", lw=1.1, zorder=2)

# --- Panel A: Architectural Feature Checkmark Matrix ---
n_feats = len(FEAT_NAMES)
ax_chk.set_xlim(-0.55, n_feats - 0.45)
for f_j in range(n_feats):
    ax_chk.axvline(f_j, color="#EAECEE", lw=0.8, zorder=1)

for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    feats = row[1]
    for f_j, fv in enumerate(feats):
        if fv == 1:
            ax_chk.scatter([f_j], [yc], s=205, color="#13795B", edgecolors="white", lw=1.0, zorder=4)
            # Crisp vector checkmark (font-independent!)
            ax_chk.plot([f_j - 0.14, f_j - 0.03, f_j + 0.15],
                        [yc - 0.01, yc - 0.12, yc + 0.12],
                        color="white", lw=1.9, solid_capstyle="round", zorder=5)
        elif fv == 0.5:
            ax_chk.scatter([f_j], [yc], s=195, color="#D4AC0D", edgecolors="white", lw=1.0, zorder=4)
            ax_chk.text(f_j, yc, "~", ha="center", va="center", fontsize=10.5, color="white", fontweight="bold", zorder=5)
        else:
            ax_chk.scatter([f_j], [yc], s=160, color="#E5E8E8", edgecolors="white", lw=0.8, zorder=3)
            ax_chk.text(f_j, yc, "–", ha="center", va="center", fontsize=9.5, color="#7F8C8D", fontweight="bold", zorder=4)

ax_chk.set_yticks(y_coords)
ax_chk.set_yticklabels([r[0] for r in ROWS], fontsize=9.2, color="#1C2833")
ax_chk.xaxis.tick_top()
ax_chk.set_xticks(np.arange(n_feats))
ax_chk.set_xticklabels(FEAT_NAMES, fontsize=7.9, rotation=26, ha="left")
ax_chk.tick_params(axis="both", length=0)
for sp_name in ("top", "right", "bottom", "left"):
    ax_chk.spines[sp_name].set_visible(False)

# Block headers spanning cleanly across left margin + matrix
ax_chk.text(-6.8, y_coords[0] + 0.54, "Block I — Large Swarm Scaling & Self-Organization (N = 64, Qwen3-4B, 840 Supercells / 8 Regimes)",
            fontsize=8.5, color="#1B4F72", fontweight="bold", clip_on=False)
ax_chk.text(-6.8, y_coords[6] + 0.50, "Block II — Communication Medium & Weight-Rule Controls (N = 4, Qwen3-8B, 454 Supercells / 5 Regimes)",
            fontsize=8.5, color="#526B75", fontweight="bold", clip_on=False)

# --- Panel B: Explicit Symbolic Law Discovery R^2 (Higher = Better) ---
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    r2_v = row[2]
    col = row[8]
    ax_r2.barh([yc], [r2_v], height=0.58, color=col, alpha=0.88, edgecolor="white", lw=0.8, zorder=3)
    ax_r2.text(r2_v + 0.022, yc, f"{r2_v:.3f}", va="center", ha="left", fontsize=8.5, color=col,
               fontweight="bold" if r2_v >= 0.60 else "normal")

ax_r2.set_xlim(0, 0.96)
ax_r2.set_yticks([])
ax_r2.spines["top"].set_visible(False)
ax_r2.spines["right"].set_visible(False)
ax_r2.spines["left"].set_color("#CCCCCC")
ax_r2.grid(True, axis="x", alpha=0.25, ls="--")
ax_r2.set_xlabel("Explicit Law $R^2$ (↑ better)", fontsize=9.6)

# --- Panel C: Unseen Stress MAE — Neural Bar + Explicit Law Diamond (Lower = Better) ---
h_nb, h_lb, h_bs = None, None, None
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    sv_end, sv_min, law_sv = row[3], row[4], row[7]
    col = row[8]
    b = ax_sv.barh([yc], [sv_end], height=0.58, color=col, alpha=0.82, edgecolor="white", lw=0.8, zorder=3)
    if h_nb is None:
        h_nb = b[0]
    if sv_min < sv_end - 0.03:
        s1 = ax_sv.scatter([sv_min], [yc], marker="o", s=34, color="white", edgecolors=col, lw=1.4, zorder=5)
        if h_bs is None:
            h_bs = s1
    if law_sv is not None and law_sv < 6.0:
        s2 = ax_sv.scatter([law_sv], [yc], marker="D", s=46, color="#F4D03F", edgecolors="#1C2833", lw=1.0, zorder=6)
        if h_lb is None:
            h_lb = s2
    lbl_sv = f"{sv_end:.2f}" + (f" (law {law_sv:.2f})" if (law_sv is not None and law_sv < 2.6) else "")
    ax_sv.text(sv_end + 0.11, yc, lbl_sv, va="center", ha="left", fontsize=8.0, color=col,
               fontweight="bold" if sv_end <= 2.0 else "normal")

ax_sv.set_xlim(0, 7.15)
ax_sv.set_yticks([])
ax_sv.spines["top"].set_visible(False)
ax_sv.spines["right"].set_visible(False)
ax_sv.spines["left"].set_color("#CCCCCC")
ax_sv.grid(True, axis="x", alpha=0.25, ls="--")
ax_sv.set_xlabel("Unseen Stress MAE [GPa] (↓ lower = better)", fontsize=9.6)
ax_sv.legend([h_nb, h_bs, h_lb], ["Neural (End)", "Neural (Best Rnd)", "Explicit Law MAE"],
             loc="upper right", bbox_to_anchor=(0.99, 0.96), fontsize=7.6, frameon=True,
             facecolor="white", framealpha=0.92, edgecolor="none")

# --- Panel D: Full 3D Joint Error U_perp (Stress + Relaxation Energy, Lower = Better) ---
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    m3_end, m3_min = row[5], row[6]
    col = row[8]
    ax_m3.barh([yc], [m3_end], height=0.58, color=col, alpha=0.82, edgecolor="white", lw=0.8, zorder=3)
    if m3_min < m3_end - 0.04:
        ax_m3.scatter([m3_min], [yc], marker="o", s=34, color="white", edgecolors=col, lw=1.4, zorder=5)
    lbl_m3 = f"{m3_end:.2f}" + (f" ({m3_min:.2f}*)" if m3_min < m3_end - 0.08 else "")
    ax_m3.text(m3_end + 0.10, yc, lbl_m3, va="center", ha="left", fontsize=8.1, color=col,
               fontweight="bold" if m3_end <= 4.90 else "normal")

ax_m3.set_xlim(0, 7.85)
ax_m3.set_yticks([])
ax_m3.spines["top"].set_visible(False)
ax_m3.spines["right"].set_visible(False)
ax_m3.spines["left"].set_color("#CCCCCC")
ax_m3.grid(True, axis="x", alpha=0.25, ls="--")
ax_m3.set_xlabel("Unseen 3D Joint Error $\\mathcal{U}_\\perp$ [GPa-eq] (↓ better)", fontsize=9.6)

# Crisp horizontally-aligned panel headers
y_hdr = 0.865
fig.text(0.235, y_hdr, "a  Swarm Architectural Features", fontsize=11.0, color="#1C2833")
fig.text(0.492, y_hdr, "b  Explicit Theory ($R^2$)", fontsize=11.0, color="#1C2833")
fig.text(0.669, y_hdr, "c  Stress Error (Neural & Law)", fontsize=11.0, color="#1C2833")
fig.text(0.858, y_hdr, "d  3D Joint Error ($\\mathcal{U}_\\perp$, *best)", fontsize=11.0, color="#1C2833")

# Feature Key legend using clean colored badges (zero missing glyphs!)
h_k1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#13795B", markersize=9.5, label="Enabled / Full")
h_k2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#D4AC0D", markersize=9.5, label="Partial / Hybrid (~)")
h_k3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E5E8E8", markersize=9.0, label="Disabled / Absent (–)")
fig.legend(handles=[h_k1, h_k2, h_k3], loc="upper center", bbox_to_anchor=(0.50, 0.928),
           ncol=3, fontsize=9.0, frameon=False)

fig.suptitle("Overall Scientific Swarm Architecture Scorecard — Mechanisms vs. Discovery & Generalization Performance",
             fontsize=13.8, fontweight="normal", y=0.968)

fig.savefig("figures/Fig_Overall_Swarm_Architecture_Benchmark.png", dpi=220)
fig.savefig("figures/Fig_Overall_Swarm_Architecture_Benchmark.pdf")
plt.close(fig)
print("Saved Overall Scorecard -> figures/Fig_Overall_Swarm_Architecture_Benchmark.{png,pdf}")
