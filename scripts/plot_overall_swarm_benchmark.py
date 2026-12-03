#!/usr/bin/env python3
"""
Render Overall Scientific Swarm Architecture Scorecard & Performance Plot (pure Swarm focus)
across three 100%-compatible benchmark blocks:
  - Block I:   N = 128 Very-Large Swarm Frontier (Qwen3-4B, locked 840 Supercells / 8 OOD Regimes)
  - Block II:  N = 64 Architecture & Self-Organization Benchmark (Qwen3-4B, locked 840 Supercells / 8 OOD Regimes)
  - Block III: N = 4 Weight-Consolidation Rules (Qwen3-8B, locked 454 Supercells / 5 OOD Regimes)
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

v4 = json.load(open("results/swarm_scaling_1_to_128_v4_complete.json"))["runs"]
v5 = json.load(open("results/emergent_role_differentiation_v5_complete.json"))["runs"]
v5_scarc   = json.load(open("results/emergent_scarcity_branched_64_results.json"))["runs"]
v6_trunk64 = json.load(open("results/individual_64lora_64traits_v6_results.json"))["runs"]
v6_pure64  = json.load(open("results/individual_64lora_notrunk_v6_results.json"))["runs"]
v6_trunk128 = json.load(open("results/individual_128lora_trunk_10rnd_v6_results.json"))["runs"]
v6_pure128  = json.load(open("results/individual_128lora_notrunk_10rnd_v6_results.json"))["runs"]
v7_128x48   = json.load(open("results/overnight_v7_N128_R48_results.json"))["runs"]
v7_256x32   = json.load(open("results/overnight_v7_N256_R32_results.json"))["runs"]
v3 = json.load(open("results/multiagent_alchemi_v3_complete_6arms.json"))["arms"]

# Exact locked OOD test-set Mean Absolute Deviations (MAD around median) for equal 1/3:1/3:1/3 weighting:
# Blocks I & II (280 OOD 3D supercells across 8 regimes): MAD = [6.382 GPa, 1.931 GPa, 87.21 meV/atom]
# Block III     (150 OOD 3D supercells across 5 regimes): MAD = [9.420 GPa, 2.530 GPa, 57.40 meV/atom]
MAD_840 = np.array([6.382, 1.931, 87.21])
MAD_454 = np.array([9.420, 2.530, 57.40])

# Exact verified Symbolic Law OOD evaluation on the identical locked 280-supercell OOD split:
# Tuple: (Static-Refit R^2, Best Law Stress MAE [GPa], Static-Refit Balanced 3D Law NMAE)
LAW_METRICS_840 = {
    # Block I (N = 128 - 256 Large-Scale & Deep-Horizon Frontier)
    "overnight_v7_trunk_persr8_prune1__N128_R48_s101":  (0.751, 0.98, 0.461),
    "overnight_v7_trunk_persr8_prune1__N256_R32_s101":  (0.742, 1.44, 0.446),
    "specialized_orth_lora__N128_s101":                 (0.768, 1.54, 0.447),
    "indiv64_trunk_and_64lora_64traits__N128_s101":     (0.661, 1.71, 0.572),
    "emergent_stigmergic_orth_lora__N128_s101":         (0.500, 1.64, 0.690),
    "homogeneous_clones_orth_lora__N128_s101":          (0.556, 1.99, 0.632),
    "indiv64_pure_64lora_no_trunk_64traits__N128_s101": (0.535, 2.01, 0.658),
    # Block II (N = 64)
    "indiv64_pure_64lora_no_trunk_64traits__N064_s101": (0.715, 1.15, 0.495),
    "specialized_orth_lora__N064_s101":                 (0.697, 1.69, 0.514),
    "emergent_scarcity_branched_orth_lora__N064_s101":  (0.612, 1.45, 0.555),
    "emergent_specialized_weights_lora__N064_s101":     (0.546, 1.22, 0.629),
    "indiv64_trunk_and_64lora_64traits__N064_s101":     (0.528, 1.90, 0.660),
    "emergent_stigmergic_orth_lora__N064_s101":         (0.542, 1.38, 0.611),
    "homogeneous_clones_orth_lora__N064_s101":          (0.586, 1.71, 0.605),
    "emergent_no_board_orth_lora__N064_s101":           (0.020, None, 0.959),
    "unverified_consensus_no_alchemi__N064_s101":       (0.028, None, 0.959),
}


def v456_row(d, k):
    act = d[k]["trajectory"][1:]
    end = act[-1]
    static_r2, law_sv, law_nmae = LAW_METRICS_840[k]
    r2_pk = max(max(x["law_r2"] for x in act), static_r2)
    sv_end = end["u_perp"]["mae_joint_GPa"]
    sv_min = min(x["u_perp"]["mae_joint_GPa"] for x in act)
    u = end["u_perp"]
    neu_nmae = float(np.mean(np.array([u["mae_hyd_GPa"], u["mae_vm_GPa"], u["mae_dE_meV"]]) / MAD_840))
    neu_nmae_min = float(min(
        np.mean(np.array([x["u_perp"]["mae_hyd_GPa"], x["u_perp"]["mae_vm_GPa"], x["u_perp"]["mae_dE_meV"]]) / MAD_840)
        for x in act
    ))
    return r2_pk, sv_end, sv_min, neu_nmae, neu_nmae_min, law_sv, law_nmae


def v3_row(k, law_sv_val, law_nmae_val):
    tr = v3[k]["trajectory"]
    g7_10 = tr[-4:]
    r2_end = tr[-1].get("theorist_agent", {}).get("ood_law_r2", 0.028)
    sv_m = float(np.mean([g["u_perp"]["mae_joint_GPa"] for g in g7_10]))
    mh = float(np.mean([g["u_perp"]["mae_hyd_GPa"] for g in g7_10]))
    mv = float(np.mean([g["u_perp"]["mae_vm_GPa"] for g in g7_10]))
    md = float(np.mean([g["u_perp"]["mae_dE_meV"] for g in g7_10]))
    neu_nmae = float(np.mean(np.array([mh, mv, md]) / MAD_454))
    return r2_end, sv_m, sv_m, neu_nmae, neu_nmae, law_sv_val, law_nmae_val


FEAT_NAMES = [
    "Physics\nOracle",
    "Orthogonal\nLoRA",
    "Shared\nTrunk",
    "Role\nDiversity",
    "Zero Role\nHints",
    "Stigmergic\nBoard",
    "Branched\nGuild LoRA",
    "Per-Agent\nLoRA+Trait",
    "BIC Prune +\nSVD Trunk",
]

ROWS = [
    # --- BLOCK I: N = 128 - 256 Large-Scale & Deep-Horizon Swarm Frontier (Qwen3-4B, Locked 280 OOD Supercells) ---
    ("Bounded Trunk + 128 LoRAs + Prune (N=128, 48R)",
     [1, 1, 1, 1, 1, 1, 0, 1, 1], *v456_row(v7_128x48, "overnight_v7_trunk_persr8_prune1__N128_R48_s101"), "#084C3F"),
    ("Bounded Trunk + 256 LoRAs + Prune (N=256, 32R)",
     [1, 1, 1, 1, 1, 1, 0, 1, 1], *v456_row(v7_256x32, "overnight_v7_trunk_persr8_prune1__N256_R32_s101"), "#0B5345"),
    ("Shared Trunk + 128 LoRAs + Traits (N=128, 10R)",
     [1, 1, 1, 1, 1, 1, 0, 1, 0], *v456_row(v6_trunk128, "indiv64_trunk_and_64lora_64traits__N128_s101"), "#117A65"),
    ("Human-Protected Guilds + Orth-LoRA (N=128, 6R)",
     [1, 1, 1, 1, 0, 1, 0, 0, 0], *v456_row(v4, "specialized_orth_lora__N128_s101"), "#13795B"),
    ("Emergent Roles + Unified Shared Brain (N=128, 6R)",
     [1, 1, 1, 1, 1, 1, 0, 0, 0], *v456_row(v5, "emergent_stigmergic_orth_lora__N128_s101"), "#1B4F72"),
    ("Homogeneous Clones + Shared Orth-LoRA (N=128, 6R)",
     [1, 1, 1, 0, 1, 0.5, 0, 0, 0], *v456_row(v4, "homogeneous_clones_orth_lora__N128_s101"), "#E2834A"),
    ("128 Personal LoRAs + Traits (No Trunk, N=128, 10R)",
     [1, 1, 0, 1, 1, 1, 0, 1, 0], *v456_row(v6_pure128, "indiv64_pure_64lora_no_trunk_64traits__N128_s101"), "#C0392B"),

    # --- BLOCK II: N = 64 Architecture & Self-Organization Benchmark (Qwen3-4B, 840 Supercells / 8 Regimes) ---
    ("64 Personal LoRAs + Evolving Traits (No Trunk, N=64)",
     [1, 1, 0, 1, 1, 1, 0, 1, 0], *v456_row(v6_pure64, "indiv64_pure_64lora_no_trunk_64traits__N064_s101"), "#0E6251"),
    ("Human-Protected Guilds + Orth-LoRA (N=64)",
     [1, 1, 1, 1, 0, 1, 0, 0, 0], *v456_row(v4, "specialized_orth_lora__N064_s101"), "#13795B"),
    ("Emergent + Scarcity Board + Guild LoRA (N=64)",
     [1, 1, 1, 1, 1, 1, 1, 0, 0], *v456_row(v5_scarc, "emergent_scarcity_branched_orth_lora__N064_s101"), "#7D6608"),
    ("Emergent Roles + Branched Guild LoRA (N=64)",
     [1, 1, 1, 1, 1, 1, 1, 0, 0], *v456_row(v5, "emergent_specialized_weights_lora__N064_s101"), "#9A7D0A"),
    ("Shared Trunk + 64 Personal LoRAs + Traits (N=64)",
     [1, 1, 1, 1, 1, 1, 0, 1, 0], *v456_row(v6_trunk64, "indiv64_trunk_and_64lora_64traits__N064_s101"), "#2471A3"),
    ("Emergent Roles + Unified Shared Brain (N=64)",
     [1, 1, 1, 1, 1, 1, 0, 0, 0], *v456_row(v5, "emergent_stigmergic_orth_lora__N064_s101"), "#1B4F72"),
    ("Homogeneous Clones + Shared Orth-LoRA (N=64)",
     [1, 1, 1, 0, 1, 0.5, 0, 0, 0], *v456_row(v4, "homogeneous_clones_orth_lora__N064_s101"), "#E2834A"),
    ("Emergent No-Whiteboard Control (N=64)",
     [1, 1, 1, 0, 1, 0, 0, 0, 0], *v456_row(v5, "emergent_no_board_orth_lora__N064_s101"), "#B03A2E"),
    ("Unverified Consensus, No ALCHEMI (N=64)",
     [0, 1, 1, 0, 0, 0, 0, 0, 0], *v456_row(v4, "unverified_consensus_no_alchemi__N064_s101"), "#78281F"),

    # --- BLOCK III: N = 4 Weight-Consolidation Rules (Qwen3-8B, 454 Supercells / 5 Regimes) ---
    ("Shared Orthogonal LoRA Swarm (N=4, 8B)",
     [1, 1, 1, 1, 0.5, 1, 0, 0, 0], *v3_row("full_multiagent_alchemi_rsi_s101", 2.10, 0.549), "#13795B"),
    ("Isolated 4-Adapter Swarm (No Shared Trunk, 8B)",
     [1, 1, 0, 1, 0.5, 1, 1, 0, 0], *v3_row("isolated_4adapters_multiagent_alchemi_s101", 2.39, 0.743), "#D98841"),
    ("Unconstrained Stream LoRA (No Orthogonality, 8B)",
     [1, 0, 1, 1, 0.5, 1, 0, 0, 0], *v3_row("unconstrained_lora_multiagent_alchemi_alchemi_s101" if False else "unconstrained_lora_multiagent_alchemi_s101", 2.50, 0.699), "#9C4221"),
]

n_rows = len(ROWS)
n_b1 = 7
n_b2 = 9  # rows 7..15

y_coords = []
for idx in range(n_rows):
    base_y = float(n_rows - 1 - idx)
    if idx < n_b1 + n_b2:
        base_y += 1.05
    if idx < n_b1:
        base_y += 1.05
    y_coords.append(base_y)
y_coords = np.array(y_coords, dtype=float)

div1_y = 0.5 * (y_coords[n_b1 - 1] + y_coords[n_b1]) + 0.12
div2_y = 0.5 * (y_coords[n_b1 + n_b2 - 1] + y_coords[n_b1 + n_b2]) + 0.12

fig = plt.figure(figsize=(18.2, 13.0), dpi=220)
gs = fig.add_gridspec(1, 4, width_ratios=[1.66, 1.00, 1.15, 1.15], wspace=0.14,
                      left=0.258, right=0.985, top=0.840, bottom=0.060)

ax_chk = fig.add_subplot(gs[0, 0])
ax_r2  = fig.add_subplot(gs[0, 1])
ax_sv  = fig.add_subplot(gs[0, 2])
ax_m3  = fig.add_subplot(gs[0, 3])

y_min, y_max = -0.65, y_coords[0] + 0.90

for ax_any in (ax_chk, ax_r2, ax_sv, ax_m3):
    ax_any.set_ylim(y_min, y_max)
    for r_i, yc in enumerate(y_coords):
        if r_i % 2 == 0:
            ax_any.axhspan(yc - 0.42, yc + 0.42, color="#F5F7F8", zorder=0)
    ax_any.axhline(div1_y, color="#888888", ls="--", lw=1.1, zorder=2)
    ax_any.axhline(div2_y, color="#888888", ls="--", lw=1.1, zorder=2)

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
            ax_chk.scatter([f_j], [yc], s=185, color="#13795B", edgecolors="white", lw=1.0, zorder=4)
            ax_chk.plot([f_j - 0.14, f_j - 0.03, f_j + 0.15],
                        [yc - 0.01, yc - 0.12, yc + 0.12],
                        color="white", lw=1.75, solid_capstyle="round", zorder=5)
        elif fv == 0.5:
            ax_chk.scatter([f_j], [yc], s=175, color="#D4AC0D", edgecolors="white", lw=1.0, zorder=4)
            ax_chk.text(f_j, yc, "~", ha="center", va="center", fontsize=9.8, color="white", fontweight="bold", zorder=5)
        else:
            ax_chk.scatter([f_j], [yc], s=145, color="#E5E8E8", edgecolors="white", lw=0.8, zorder=3)
            ax_chk.text(f_j, yc, "–", ha="center", va="center", fontsize=9.0, color="#7F8C8D", fontweight="bold", zorder=4)

ax_chk.set_yticks(y_coords)
ax_chk.set_yticklabels([r[0] for r in ROWS], fontsize=8.7, color="#1C2833")
ax_chk.xaxis.tick_top()
ax_chk.set_xticks(np.arange(n_feats))
ax_chk.set_xticklabels(FEAT_NAMES, fontsize=7.5, rotation=32, ha="left")
ax_chk.tick_params(axis="both", length=0)
for sp_name in ("top", "right", "bottom", "left"):
    ax_chk.spines[sp_name].set_visible(False)

ax_chk.text(-8.35, y_coords[0] + 0.58,
            "Block I — Deep-Horizon & Large-Scale Swarm Frontier (N = 128–256, Qwen3-4B, Locked 280 OOD Supercells)",
            fontsize=8.2, color="#0B5345", fontweight="bold", clip_on=False)
ax_chk.text(-8.35, y_coords[n_b1] + 0.52,
            "Block II — Architecture & Self-Organization Benchmark (N = 64, Qwen3-4B, Locked 280 OOD Supercells)",
            fontsize=8.3, color="#1B4F72", fontweight="bold", clip_on=False)
ax_chk.text(-8.35, y_coords[n_b1 + n_b2] + 0.50,
            "Block III — Weight-Consolidation Rules in Multi-Agent Swarms (N = 4, Qwen3-8B, 454 Supercells / 5 Regimes)",
            fontsize=8.3, color="#526B75", fontweight="bold", clip_on=False)

# --- Panel B: Explicit Symbolic Law Discovery R^2 ---
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    r2_v = row[2]
    col = row[9]
    ax_r2.barh([yc], [r2_v], height=0.58, color=col, alpha=0.88, edgecolor="white", lw=0.8, zorder=3)
    ax_r2.text(r2_v + 0.022, yc, f"{r2_v:.3f}", va="center", ha="left", fontsize=8.1, color=col,
               fontweight="bold" if r2_v >= 0.60 else "normal")

ax_r2.set_xlim(0, 0.96)
ax_r2.set_yticks([])
ax_r2.spines["top"].set_visible(False)
ax_r2.spines["right"].set_visible(False)
ax_r2.spines["left"].set_color("#CCCCCC")
ax_r2.grid(True, axis="x", alpha=0.25, ls="--")
ax_r2.set_xlabel("Equation Accuracy $R^2$ (0 to 1, ↑ better)", fontsize=8.6)

# --- Panel C: Unseen Stress MAE — Neural Bar + Explicit Law Diamond ---
h_nb, h_lb, h_bs = None, None, None
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    sv_end, sv_min, law_sv = row[3], row[4], row[7]
    col = row[9]
    b = ax_sv.barh([yc], [sv_end], height=0.58, color=col, alpha=0.82, edgecolor="white", lw=0.8, zorder=3)
    if h_nb is None:
        h_nb = b[0]
    if sv_min < sv_end - 0.03:
        s1 = ax_sv.scatter([sv_min], [yc], marker="o", s=30, color="white", edgecolors=col, lw=1.4, zorder=5)
        if h_bs is None:
            h_bs = s1
    if law_sv is not None:
        s2 = ax_sv.scatter([law_sv], [yc], marker="D", s=42, color="#F4D03F", edgecolors="#1C2833", lw=1.0, zorder=6)
        if h_lb is None:
            h_lb = s2
    lbl_sv = f"{sv_end:.2f}" + (f" (law {law_sv:.2f})" if law_sv is not None else "")
    ax_sv.text(sv_end + 0.11, yc, lbl_sv, va="center", ha="left", fontsize=7.6, color=col,
               fontweight="bold" if (sv_end <= 2.26 or (law_sv is not None and law_sv <= 1.55)) else "normal")

ax_sv.set_xlim(0, 7.15)
ax_sv.set_yticks([])
ax_sv.spines["top"].set_visible(False)
ax_sv.spines["right"].set_visible(False)
ax_sv.spines["left"].set_color("#CCCCCC")
ax_sv.grid(True, axis="x", alpha=0.25, ls="--")
ax_sv.set_xlabel("Stress-Only Error [GPa] (↓ shorter = better)", fontsize=8.6)
ax_sv.legend([h_nb, h_bs, h_lb], ["Neural (End)", "Neural (Best Rnd)", "Explicit Law"],
             loc="center right", bbox_to_anchor=(0.99, 0.255), fontsize=7.4, frameon=True,
             facecolor="white", framealpha=0.92, edgecolor="none")

# --- Panel D: Properly Variance-Balanced 3D Error (NMAE: 1/3 hyd + 1/3 vm + 1/3 dE, 1.0 = baseline) ---
ax_m3.axvline(1.0, color="#888888", ls=":", lw=1.1, zorder=2)
ax_m3.text(1.015, y_coords[0] + 0.44, "1.0 = Baseline", fontsize=7.3, color="#666666")

for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    neu_nmae, neu_min, law_nmae = row[5], row[6], row[8]
    col = row[9]
    ax_m3.barh([yc], [neu_nmae], height=0.58, color=col, alpha=0.82, edgecolor="white", lw=0.8, zorder=3)
    if neu_min < neu_nmae - 0.02:
        ax_m3.scatter([neu_min], [yc], marker="o", s=30, color="white", edgecolors=col, lw=1.4, zorder=5)
    if law_nmae < 0.90:
        ax_m3.scatter([law_nmae], [yc], marker="D", s=42, color="#F4D03F", edgecolors="#1C2833", lw=1.0, zorder=6)
    lbl_nmae = f"{neu_nmae:.2f}" + (f" (law {law_nmae:.2f})" if law_nmae < 0.90 else "")
    ax_m3.text(max(neu_nmae, law_nmae if law_nmae < 0.90 else 0) + 0.03, yc, lbl_nmae,
               va="center", ha="left", fontsize=7.6, color=col,
               fontweight="bold" if (neu_nmae <= 0.76 or neu_min <= 0.68 or law_nmae <= 0.56) else "normal")

ax_m3.set_xlim(0, 1.56)
ax_m3.set_yticks([])
ax_m3.spines["top"].set_visible(False)
ax_m3.spines["right"].set_visible(False)
ax_m3.spines["left"].set_color("#CCCCCC")
ax_m3.grid(True, axis="x", alpha=0.25, ls="--")
ax_m3.set_xlabel("Balanced 3D NMAE (1/3 each, 1.0=baseline; ↓)", fontsize=8.5)

y_hdr = 0.896
fig.text(0.258, y_hdr, "a  Swarm Architectural Features", fontsize=10.6, color="#1C2833")
fig.text(0.494, y_hdr, "b  Discovered Equations ($R^2$, ↑)", fontsize=10.6, color="#1C2833")
fig.text(0.660, y_hdr, "c  Stress Error Only (↓)", fontsize=10.6, color="#1C2833")
fig.text(0.836, y_hdr, "d  Balanced Stress + Energy (↓)", fontsize=10.6, color="#1C2833")

h_k1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#13795B", markersize=9.2, label="Enabled / Full")
h_k2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#D4AC0D", markersize=9.2, label="Partial (code-only board / fixed roles)")
h_k3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E5E8E8", markersize=8.8, label="Disabled / Absent (–)")
fig.legend(handles=[h_k1, h_k2, h_k3], loc="upper center", bbox_to_anchor=(0.50, 0.945),
           ncol=3, fontsize=8.9, frameon=False)

fig.suptitle("Overall Scientific Swarm Architecture Scorecard — Mechanisms vs. Discovery & Variance-Balanced Performance",
             fontsize=13.5, fontweight="normal", y=0.974)

fig.savefig("figures/Fig_Overall_Swarm_Architecture_Benchmark.png", dpi=220)
fig.savefig("figures/Fig_Overall_Swarm_Architecture_Benchmark.pdf")
plt.close(fig)
print("Saved 3-block (N=128 | N=64 | N=4) Overall Swarm Scorecard -> figures/Fig_Overall_Swarm_Architecture_Benchmark.{png,pdf}")
