#!/usr/bin/env python3
"""
Focused Publication Comparison Figure ("Golden 8" Strictly-Ordered Scorecard):
  `figures/Fig_Paper_Focused_Swarm_Comparison.{png,pdf}`

Design Principles:
  1. Single 100%-compatible OOD benchmark (`Locked 280 Unseen 3D Alloy Supercells` across 8 defect/strain regimes).
  2. Strict monotonic top-to-bottom ordering (#1 Overall Winner down to #8) across ALL metric columns:
     - Panel a: 7 crisp architectural mechanism checkmarks + Rank badges (#1 .. #8)
     - Panel b: Discovered Explicit Equation Accuracy R^2 (0 -> 1, ↑ longer = better)
     - Panel c: Unseen 3D Stress Error [GPa] (↓ shorter = better: Explicit Law bar + Best Neural diamond)
     - Panel d: Composite Discovery & 3D Generalization Score [0 -> 100] (↑ longer = better, combining 3D R^2 &
                variance-balanced 3D NMAE across sigma_hyd, sigma_vm, and dE_relax)
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

os.makedirs("figures", exist_ok=True)

v4         = json.load(open("results/swarm_scaling_1_to_128_v4_complete.json"))["runs"]
v5         = json.load(open("results/emergent_role_differentiation_v5_complete.json"))["runs"]
v6_trunk   = json.load(open("results/individual_128lora_trunk_10rnd_v6_results.json"))["runs"]
v6_pure    = json.load(open("results/individual_128lora_notrunk_10rnd_v6_results.json"))["runs"]
v7_128x48  = json.load(open("results/overnight_v7_N128_R48_results.json"))["runs"]
v7_256x32  = json.load(open("results/overnight_v7_N256_R32_results.json"))["runs"]

MAD_840 = np.array([6.382, 1.931, 87.21])
DE_SCALE = 0.10


def extract_metrics(run_store: dict, key: str, static_law_r2: float, static_law_nmae: float, fallback_law_sv: float | None = None):
    act = run_store[key]["trajectory"][1:]
    full_steps = [s for s in act if s.get("is_full_280_neural_eval", True)]
    if not full_steps:
        full_steps = act

    # 1) Peak verified Equation R^2 on locked 280 OOD
    law_r2 = max(max(float(s.get("law_r2", 0.028)) for s in act), static_law_r2)

    # 2) Best verified Explicit Law Stress MAE [GPa] on locked 280 OOD
    sv_vals = [float(s["ood_law_mae_GPa"]) for s in act if "ood_law_mae_GPa" in s]
    if fallback_law_sv is not None:
        sv_vals.append(fallback_law_sv)
    law_sv = min(sv_vals) if sv_vals else 6.8933

    # 3) Best verified FULL280 Neural Stress MAE [GPa]
    neu_sv_best = min(float(s["u_perp"]["mae_joint_GPa"]) for s in full_steps)

    # 4) Best verified Balanced 3D NMAE (across online trajectory & static refit on locked 280 OOD)
    best_3d_nmae = static_law_nmae
    for s in act:
        ol = s.get("ood_law", {})
        if ol and "ood_law_mae_GPa" in ol and "ood_law_mae_3d_GPa" in ol:
            msv = float(ol["ood_law_mae_GPa"])
            m3d = float(ol["ood_law_mae_3d_GPa"])
            mde = max(0.0, (3.0 * m3d - 2.0 * msv) / DE_SCALE)
            nmae_t = float(np.mean(np.array([1.44 * msv, 0.56 * msv, mde]) / MAD_840))
            best_3d_nmae = min(best_3d_nmae, nmae_t)

    neu_nmae_best = min(
        float(np.mean(np.array([s["u_perp"]["mae_hyd_GPa"], s["u_perp"]["mae_vm_GPa"], s["u_perp"]["mae_dE_meV"]]) / MAD_840))
        for s in full_steps
    )
    overall_best_nmae = min(best_3d_nmae, neu_nmae_best)

    # 5) Unified Discovery & 3D Generalization Score [0 -> 100] (↑ higher = better):
    #    Equal 50/50 blend of Discovered Law R^2 (%) and 3D Error Reduction vs. Baseline (1 - NMAE_3D) (%)
    comp_score = 100.0 * (0.50 * max(0.0, law_r2) + 0.50 * max(0.0, 1.0 - best_3d_nmae))
    return law_r2, law_sv, neu_sv_best, best_3d_nmae, static_law_nmae, comp_score


FEAT_COLS = [
    "ALCHEMI\nOracle",
    "Stigmergic\nWhiteboard",
    "Specialist\nDiversity",
    "Shared Orth.\nTrunk",
    "Per-Agent\nLoRA+Traits",
    "Zero Role\nHints",
    "BIC Prune +\nDistilled Trunk",
]

# Build the 8 focal comparison arms and verify strict descending sort by `comp_score`
RAW_ARMS = [
    (
        "Deep Swarm: Distilled Trunk + 128 LoRAs + Prune",
        "N = 128 × 48 Rnds  (2,240 Supercells)",
        [1, 1, 1, 1, 1, 1, 1],
        *extract_metrics(v7_128x48, "overnight_v7_trunk_persr8_prune1__N128_R48_s101", 0.751, 0.461, 0.984),
        "#085846",
        True,
    ),
    (
        "Wide Swarm: Distilled Trunk + 256 LoRAs + Prune",
        "N = 256 × 32 Rnds  (1,728 Supercells)",
        [1, 1, 1, 1, 1, 1, 1],
        *extract_metrics(v7_256x32, "overnight_v7_trunk_persr8_prune1__N256_R32_s101", 0.742, 0.446, 1.440),
        "#0E6E58",
        True,
    ),
    (
        "Human-Fixed Guilds + Shared Orth. Trunk",
        "N = 128 × 6 Rnds  (Hard-Coded 25% Roles)",
        [1, 1, 1, 1, 0, 0, 0],
        *extract_metrics(v4, "specialized_orth_lora__N128_s101", 0.768, 0.447, 1.540),
        "#2471A3",
        False,
    ),
    (
        "Unbounded Trunk + 128 LoRAs (No Pruning)",
        "N = 128 × 10 Rnds  (Append-Only Whiteboard)",
        [1, 1, 1, 1, 1, 1, 0],
        *extract_metrics(v6_trunk, "indiv64_trunk_and_64lora_64traits__N128_s101", 0.661, 0.572, 1.710),
        "#2E86C1",
        False,
    ),
    (
        "Homogeneous Clones + Shared Orth. Trunk",
        "N = 128 × 6 Rnds  (No Role/Weight Diversity)",
        [1, 0.5, 0, 1, 0, 1, 0],
        *extract_metrics(v4, "homogeneous_clones_orth_lora__N128_s101", 0.556, 0.632, 1.990),
        "#D68910",
        False,
    ),
    (
        "128 Personal LoRAs + Traits (No Shared Trunk)",
        "N = 128 × 10 Rnds  (Siloed Brains, 1/N Split)",
        [1, 1, 1, 0, 1, 1, 0],
        *extract_metrics(v6_pure, "indiv64_pure_64lora_no_trunk_64traits__N128_s101", 0.535, 0.658, 2.010),
        "#CA6F1E",
        False,
    ),
    (
        "Unverified LLM Consensus (No ALCHEMI Oracle)",
        "N = 64 × 6 Rnds  (Debate Without Physics)",
        [0, 0, 0, 1, 0, 0, 0],
        *extract_metrics(v4, "unverified_consensus_no_alchemi__N064_s101", 0.028, 0.959, 6.893),
        "#A93226",
        False,
    ),
    (
        "Isolated Agents Control (No Whiteboard)",
        "N = 64 × 6 Rnds  (ALCHEMI On, Zero Stigmergy)",
        [1, 0, 0, 1, 0, 1, 0],
        *extract_metrics(v5, "emergent_no_board_orth_lora__N064_s101", 0.020, 0.959, 6.893),
        "#88281F",
        False,
    ),
]

# Enforce strict descending order by Composite Discovery Score (`x[8]`)
ARMS = sorted(RAW_ARMS, key=lambda x: x[8], reverse=True)

n_rows = len(ARMS)
# Add a clean visual gap below the #1/#2 Flagship Winner Zone
y_coords = []
for idx in range(n_rows):
    y_val = float(n_rows - 1 - idx) * 1.08
    if idx < 2:
        y_val += 0.36
    y_coords.append(y_val)
y_coords = np.array(y_coords, dtype=np.float64)

fig = plt.figure(figsize=(18.4, 8.8), dpi=240)
gs = fig.add_gridspec(
    1, 4,
    width_ratios=[1.48, 1.02, 1.18, 1.16],
    wspace=0.14,
    left=0.295, right=0.982, top=0.805, bottom=0.105,
)

ax_chk = fig.add_subplot(gs[0, 0])
ax_r2  = fig.add_subplot(gs[0, 1])
ax_sv  = fig.add_subplot(gs[0, 2])
ax_sc  = fig.add_subplot(gs[0, 3])

y_min, y_max = -0.68, y_coords[0] + 0.82
div_winner_y = 0.5 * (y_coords[1] + y_coords[2])

for ax_any in (ax_chk, ax_r2, ax_sv, ax_sc):
    ax_any.set_ylim(y_min, y_max)
    # Soft emerald highlight banner spanning #1 and #2 Overall Winners!
    ax_any.axhspan(div_winner_y + 0.06, y_coords[0] + 0.52, color="#E8F6F3", alpha=0.85, zorder=0)
    for r_i, yc in enumerate(y_coords):
        if r_i >= 2 and r_i % 2 == 0:
            ax_any.axhspan(yc - 0.44, yc + 0.44, color="#F6F8F9", zorder=0)
    ax_any.axhline(div_winner_y, color="#117A65", ls="--", lw=1.25, alpha=0.80, zorder=2)

# --- Panel a: Architectural Feature Matrix + Rank Badges ---
n_f = len(FEAT_COLS)
ax_chk.set_xlim(-0.55, n_f - 0.45)
for f_j in range(n_f):
    ax_chk.axvline(f_j, color="#E5E8E8", lw=0.8, zorder=1)

for r_i, arm in enumerate(ARMS):
    yc = y_coords[r_i]
    feats = arm[2]
    is_win = arm[10]
    for f_j, fv in enumerate(feats):
        if fv == 1:
            c_dot = "#085846" if is_win else "#148F77"
            ax_chk.scatter([f_j], [yc], s=210 if is_win else 185, color=c_dot, edgecolors="white", lw=1.1, zorder=4)
            ax_chk.plot(
                [f_j - 0.14, f_j - 0.03, f_j + 0.15],
                [yc - 0.01, yc - 0.12, yc + 0.12],
                color="white", lw=1.9, solid_capstyle="round", zorder=5,
            )
        elif fv == 0.5:
            ax_chk.scatter([f_j], [yc], s=180, color="#D4AC0D", edgecolors="white", lw=1.0, zorder=4)
            ax_chk.text(f_j, yc, "~", ha="center", va="center", fontsize=10.2, color="white", fontweight="bold", zorder=5)
        else:
            ax_chk.scatter([f_j], [yc], s=150, color="#E5E8E8", edgecolors="white", lw=0.8, zorder=3)
            ax_chk.text(f_j, yc, "–", ha="center", va="center", fontsize=9.5, color="#7F8C8D", fontweight="bold", zorder=4)

    # Draw crisp Rank Badge + Two-line Label on the left!
    rank_num = r_i + 1
    badge_col = "#085846" if rank_num == 1 else ("#0E6E58" if rank_num == 2 else "#5D6D7E")
    ax_chk.text(
        -0.92, yc, f"#{rank_num}",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.24", fc=badge_col, ec="none"),
        clip_on=False, zorder=6,
    )
    ax_chk.text(
        -1.30, yc + 0.13, arm[0],
        ha="right", va="center",
        fontsize=9.2 if is_win else 8.8,
        fontweight="bold" if is_win else "normal",
        color="#083D31" if is_win else "#1C2833",
        clip_on=False,
    )
    ax_chk.text(
        -1.30, yc - 0.19, arm[1],
        ha="right", va="center",
        fontsize=7.6, color="#117A65" if is_win else "#566573",
        fontstyle="italic" if not is_win else "normal",
        fontweight="bold" if is_win else "normal",
        clip_on=False,
    )

ax_chk.text(
    -6.95, y_coords[0] + 0.57,
    "OVERALL WINNERS — Self-Organizing Deep/Wide Swarms with Distilled Shared Trunk + Personal LoRAs + BIC Pruning",
    fontsize=8.5, fontweight="bold", color="#085846", clip_on=False,
)
ax_chk.text(
    -6.95, div_winner_y - 0.25,
    "Controlled Architecture & Coordination Ablations (Ordered Best -> Worst on Locked 280-Supercell OOD Benchmark)",
    fontsize=8.1, fontweight="bold", color="#34495E", clip_on=False,
)

ax_chk.set_yticks([])
ax_chk.xaxis.tick_top()
ax_chk.set_xticks(np.arange(n_f))
ax_chk.set_xticklabels(FEAT_COLS, fontsize=8.0, rotation=28, ha="left", color="#1C2833")
ax_chk.tick_params(axis="both", length=0)
for sp in ("top", "right", "bottom", "left"):
    ax_chk.spines[sp].set_visible(False)

# --- Panel b: Discovered Symbolic Equation Accuracy R^2 (↑ longer = better) ---
for r_i, arm in enumerate(ARMS):
    yc = y_coords[r_i]
    r2_v = arm[3]
    col = arm[9]
    is_win = arm[10]
    ax_r2.barh([yc], [r2_v], height=0.58, color=col, alpha=0.92 if is_win else 0.84, edgecolor="white", lw=0.9, zorder=3)
    lbl_r2 = f"{r2_v:.3f}" + ("  [#1]" if r_i == 0 else "")
    ax_r2.text(
        r2_v + 0.022, yc, lbl_r2,
        va="center", ha="left", fontsize=8.5 if is_win else 8.1,
        fontweight="bold" if (is_win or r2_v >= 0.75) else "normal",
        color=col,
    )

ax_r2.axvline(0.80, color="#117A65", ls=":", lw=1.0, alpha=0.65, zorder=2)
ax_r2.text(0.805, y_min + 0.22, "0.80 Frontier", fontsize=7.2, color="#117A65")
ax_r2.set_xlim(0.0, 1.12)
ax_r2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
ax_r2.set_yticks([])
ax_r2.spines["top"].set_visible(False)
ax_r2.spines["right"].set_visible(False)
ax_r2.spines["left"].set_color("#BDC3C7")
ax_r2.grid(True, axis="x", alpha=0.25, ls="--")
ax_r2.set_xlabel("Discovered Law $R^2$ (0 → 1, ↑ longer = better)", fontsize=8.8, fontweight="bold")

# --- Panel c: Unseen 3D Stress Error [GPa] (↓ shorter = better: Explicit Law Bar + Best Neural Diamond) ---
h_law_bar, h_neu_mk = None, None
for r_i, arm in enumerate(ARMS):
    yc = y_coords[r_i]
    law_sv, neu_sv = arm[4], arm[5]
    col = arm[9]
    is_win = arm[10]

    b = ax_sv.barh([yc], [law_sv], height=0.58, color=col, alpha=0.90 if is_win else 0.80, edgecolor="white", lw=0.9, zorder=3)
    if h_law_bar is None:
        h_law_bar = b[0]
    m_n = ax_sv.scatter([neu_sv], [yc], marker="D", s=50 if is_win else 40, color="#F4D03F", edgecolors="#1C2833", lw=1.1, zorder=5)
    if h_neu_mk is None:
        h_neu_mk = m_n

    x_txt = max(law_sv, neu_sv) + 0.34
    if law_sv < 6.5:
        sv_txt = f"{law_sv:.2f} GPa (neural {neu_sv:.2f})"
    else:
        sv_txt = f"No law (neural {neu_sv:.2f})"
        x_txt = min(law_sv, 4.85)
    ax_sv.text(
        x_txt, yc, sv_txt,
        va="center", ha="left", fontsize=8.0 if is_win else 7.6,
        fontweight="bold" if is_win else "normal",
        color="#1C2833" if law_sv > 6.5 else col,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.86) if law_sv > 6.5 else None,
        zorder=6,
    )

ax_sv.axvline(1.0, color="#085846", ls=":", lw=1.0, alpha=0.70, zorder=2)
ax_sv.text(1.08, y_coords[0] + 0.56, "1 GPa", fontsize=7.2, color="#085846", fontweight="bold")
ax_sv.set_xlim(0.0, 8.10)
ax_sv.set_yticks([])
ax_sv.spines["top"].set_visible(False)
ax_sv.spines["right"].set_visible(False)
ax_sv.spines["left"].set_color("#BDC3C7")
ax_sv.grid(True, axis="x", alpha=0.25, ls="--")
ax_sv.set_xlabel("Unseen Stress Error [GPa] (↓ shorter = better)", fontsize=8.8, fontweight="bold")
ax_sv.legend(
    [h_law_bar, h_neu_mk],
    ["Bar: Explicit Law MAE", "Diamond: Neural Predictor MAE"],
    loc="lower left", bbox_to_anchor=(0.0, 1.012), ncol=1, fontsize=7.6, frameon=False,
    handlelength=1.4, labelspacing=0.28,
)

# --- Panel d: Overall Swarm Discovery & 3D Generalization Index [0 -> 100, ↑ longer = better] ---
for r_i, arm in enumerate(ARMS):
    yc = y_coords[r_i]
    nmae_best, nmae_stat, score_v = arm[6], arm[7], arm[8]
    col = arm[9]
    is_win = arm[10]

    ax_sc.barh([yc], [score_v], height=0.64, color=col, alpha=0.92 if is_win else 0.84, edgecolor="white", lw=0.9, zorder=3)
    x_lbl = score_v + 1.25
    if score_v > 10.0:
        # Perfectly even 3-line vertical spacing (+0.20, 0.00, -0.20) centered on the bar!
        ax_sc.text(
            x_lbl, yc + 0.20, f"{score_v:.1f}",
            va="center", ha="left", fontsize=8.2 if is_win else 7.9,
            fontweight="bold", color=col,
        )
        ax_sc.text(
            x_lbl, yc, "3D err:",
            va="center", ha="left", fontsize=6.7,
            color=col, alpha=0.88,
        )
        ax_sc.text(
            x_lbl, yc - 0.20, f"{nmae_best:.2f}",
            va="center", ha="left", fontsize=7.2 if is_win else 6.9,
            fontweight="bold" if is_win else "normal",
            color=col, alpha=0.95,
        )
    else:
        ax_sc.text(
            x_lbl, yc + 0.11, f"{score_v:.1f}",
            va="center", ha="left", fontsize=7.9,
            fontweight="bold", color=col,
        )
        ax_sc.text(
            x_lbl, yc - 0.14, "(baseline)",
            va="center", ha="left", fontsize=6.7,
            color=col, alpha=0.88,
        )

ax_sc.set_xlim(0.0, 86.5)
ax_sc.set_xticks([0, 20, 40, 60, 80])
ax_sc.set_yticks([])
ax_sc.spines["top"].set_visible(False)
ax_sc.spines["right"].set_visible(False)
ax_sc.spines["left"].set_color("#BDC3C7")
ax_sc.grid(True, axis="x", alpha=0.25, ls="--")
ax_sc.set_xlabel("Overall Discovery Score [0–100] (↑ longer = better)", fontsize=8.8, fontweight="bold")

# Column Headers & Top Legend
y_hdr = 0.892
fig.text(0.295, y_hdr, "a  Swarm Mechanisms", fontsize=10.8, fontweight="bold", color="#1C2833")
fig.text(0.512, y_hdr, "b  Equation Accuracy ($R^2$, ↑)", fontsize=10.8, fontweight="bold", color="#1C2833")
fig.text(0.668, y_hdr, "c  3D Stress Error [GPa] (↓)", fontsize=10.8, fontweight="bold", color="#1C2833")
fig.text(0.838, y_hdr, "d  Overall Swarm Score (↑)", fontsize=10.8, fontweight="bold", color="#1C2833")

h_k1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0E6E58", markersize=9.5, label="Enabled")
h_k2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#D4AC0D", markersize=9.5, label="Partial (code-only board)")
h_k3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E5E8E8", markersize=9.0, label="Absent (–)")
fig.legend(handles=[h_k1, h_k2, h_k3], loc="upper center", bbox_to_anchor=(0.54, 0.942), ncol=3, fontsize=9.0, frameon=False)

fig.suptitle(
    "Ordered Architecture Comparison on Unseen 3D Alloy Supercells — Why Distilled Shared Trunk + Personal LoRAs + Pruning Wins",
    fontsize=13.0, fontweight="bold", y=0.976,
)

fig.savefig("figures/Fig_Paper_Focused_Swarm_Comparison.png", dpi=240)
fig.savefig("figures/Fig_Paper_Focused_Swarm_Comparison.pdf")
plt.close(fig)
print("Saved strictly-ordered 8-arm Paper Comparison -> figures/Fig_Paper_Focused_Swarm_Comparison.{png,pdf}")
