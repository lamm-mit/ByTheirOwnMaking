#!/usr/bin/env python3
"""
Focused Publication Comparison Figure (8 Law-Discovery Swarm Architectures, Single Seed s = 101):
  `figures/Fig_Paper_Focused_Swarm_Comparison.{png,pdf}`

Updated per Colleague Review Items A1, A3, A7, A8, B1, B2, and B5:
  - Pure Live Online `R^2` in Panel b (never `max(live, static_refit)`):
      * Solid bar = Last-8-round mean +/- SD (for 32R/48R runs) or Live End-of-Run `R^2` (for 6R/10R runs)
      * Open circle `o` = Label-free CV-selected round `R^2` (`argmax cv_r2`)
      * Vertical tick `|` = Live trajectory peak `R^2`
  - Removes hardcoded `unverified_consensus` `R^2 = 0.028` arm (A3), replacing it with the matched
    `N = 128` Unified Shared Brain (`v5`) control so all 8 rows have active symbolic-law discovery.
  - Panel c reports CV-selected-round Law Stress MAE (bar) + End-of-Run Neural Stress MAE (diamond,
    with best-round min shown in label).
  - Panel d reports Post-Hoc 208-Crystal Static-Refit `R^2` & Exact 3D NMAE loaded directly from
    `results/static_refit_840_metrics.json` (computed by `scripts/reproduce_static_refit_840.py`,
    with zero hardcoded literals and exact per-target `hyd`, `vM`, `dE` MAEs).
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
v6_trunk = json.load(open("results/individual_128lora_trunk_10rnd_v6_results.json"))["runs"]
v6_pure = json.load(open("results/individual_128lora_notrunk_10rnd_v6_results.json"))["runs"]
v7_128x48 = json.load(open("results/overnight_v7_N128_R48_results.json"))["runs"]
v7_256x32 = json.load(open("results/overnight_v7_N256_R32_results.json"))["runs"]
refit_db = json.load(open("results/static_refit_840_metrics.json"))["runs"]


def summarize_arm(run_store: dict, key: str, use_last8: bool = False) -> dict:
    act = run_store[key]["trajectory"][1:]
    end = act[-1]
    rf = refit_db[key]

    if use_last8:
        tail = act[-8:]
        r2_primary = float(np.mean([float(s["law_r2"]) for s in tail]))
        r2_sd = float(np.std([float(s["law_r2"]) for s in tail]))
    else:
        r2_primary = float(end["law_r2"])
        r2_sd = 0.0

    r2_end = float(end["law_r2"])
    r2_peak = max(float(s["law_r2"]) for s in act)

    cv_steps = [s for s in act if s.get("ood_law", {}).get("cv_r2") is not None]
    if cv_steps:
        best_cv = max(cv_steps, key=lambda s: float(s["ood_law"]["cv_r2"]))
        r2_cv = float(best_cv["law_r2"])
        cv_rnd = int(best_cv["round"])
        law_sv_cv = float(best_cv.get("ood_law_mae_GPa", best_cv.get("ood_law", {}).get("ood_law_mae_GPa", rf["refit_mae_stress_GPa"])))
        is_refit_sv = False
    else:
        r2_cv = r2_end
        cv_rnd = int(end["round"])
        law_sv_cv = float(end.get("ood_law_mae_GPa", rf["refit_mae_stress_GPa"]))
        is_refit_sv = ("ood_law_mae_GPa" not in end)

    full_steps = [s for s in act if s.get("is_full_280_neural_eval", True)] or act
    neu_sv_end = float(full_steps[-1]["u_perp"]["mae_joint_GPa"])
    neu_sv_min = min(float(s["u_perp"]["mae_joint_GPa"]) for s in full_steps)

    n_disc = len(run_store[key].get("discovered_descriptors", [])) + len(run_store[key].get("discovered_invariants", []))
    refit_r2 = float(rf["refit_r2_3d"]) if n_disc > 0 else float(r2_end)

    return {
        "use_last8": use_last8,
        "r2_primary": r2_primary,
        "r2_sd": r2_sd,
        "r2_end": r2_end,
        "r2_cv": r2_cv,
        "cv_rnd": cv_rnd,
        "r2_peak": r2_peak,
        "law_sv_cv": law_sv_cv,
        "is_refit_sv": is_refit_sv,
        "neu_sv_end": neu_sv_end,
        "neu_sv_min": neu_sv_min,
        "refit_r2": refit_r2,
        "n_disc": n_disc,
    }


FEAT_COLS = [
    "ALCHEMI\nOracle",
    "Stigmergic\nBoard",
    "Role\nDiversity",
    "Shared\nTrunk",
    "Personal\nLoRAs",
    "Self-Sel.\nRoles",
    "BIC Prune\n+ Distill",
]

RAW_ARMS = [
    (
        "Deep Self-Organizing Swarm (128 LoRAs + Prune)",
        "N = 128 × 48 Rnds  (Distilled Trunk, Last-8 Mean)",
        [1, 1, 1, 1, 1, 1, 1],
        summarize_arm(v7_128x48, "overnight_v7_trunk_persr8_prune1__N128_R48_s101", use_last8=True),
        "#085846",
        True,
    ),
    (
        "Human-Assigned Guilds + Shared Orth. Trunk",
        "N = 128 × 6 Rnds  (Pre-Assigned 1:3:3:1 Roles)",
        [1, 1, 1, 1, 0, 0, 0],
        summarize_arm(v4, "specialized_orth_lora__N128_s101", use_last8=False),
        "#1F618D",
        True,
    ),
    (
        "Wide Self-Organizing Swarm (256 LoRAs + Prune)",
        "N = 256 × 32 Rnds  (Distilled Trunk, Last-8 Mean)",
        [1, 1, 1, 1, 1, 1, 1],
        summarize_arm(v7_256x32, "overnight_v7_trunk_persr8_prune1__N256_R32_s101", use_last8=True),
        "#0E6E58",
        True,
    ),
    (
        "Unpruned Trunk + 128 Personal LoRAs",
        "N = 128 × 10 Rnds  (Append-Only Whiteboard)",
        [1, 1, 1, 1, 1, 1, 0],
        summarize_arm(v6_trunk, "indiv64_trunk_and_64lora_64traits__N128_s101", use_last8=False),
        "#2E86C1",
        False,
    ),
    (
        "Homogeneous Clones + Shared Orth. Trunk",
        "N = 128 × 6 Rnds  (No Role Specialization)",
        [1, 0.5, 0, 1, 0, 0, 0],
        summarize_arm(v4, "homogeneous_clones_orth_lora__N128_s101", use_last8=False),
        "#D68910",
        False,
    ),
    (
        "Self-Selected Roles + Unified Shared Brain",
        "N = 128 × 6 Rnds  (No Personal LoRAs)",
        [1, 1, 1, 1, 0, 1, 0],
        summarize_arm(v5, "emergent_stigmergic_orth_lora__N128_s101", use_last8=False),
        "#5D6D7E",
        False,
    ),
    (
        "Siloed 128 Personal LoRAs (No Shared Trunk)",
        "N = 128 × 10 Rnds  (Unpruned Cubic Rnd-4 Crash)",
        [1, 1, 1, 0, 1, 1, 0],
        summarize_arm(v6_pure, "indiv64_pure_64lora_no_trunk_64traits__N128_s101", use_last8=False),
        "#CA6F1E",
        False,
    ),
    (
        "Isolated Agents Control (No Whiteboard)",
        "N = 64 × 6 Rnds  (ALCHEMI Active, 0 Probes/Laws)",
        [1, 0, 0, 1, 0, 1, 0],
        summarize_arm(v5, "emergent_no_board_orth_lora__N064_s101", use_last8=False),
        "#88281F",
        False,
    ),
]

# Sort strictly by primary live online R^2 (`r2_primary`)
ARMS = sorted(RAW_ARMS, key=lambda x: x[3]["r2_primary"], reverse=True)
n_rows = len(ARMS)

y_coords = []
for idx in range(n_rows):
    yv = float(n_rows - 1 - idx) * 1.08
    if idx < 3:
        yv += 0.34
    y_coords.append(yv)
y_coords = np.array(y_coords, dtype=np.float64)

fig = plt.figure(figsize=(18.6, 8.6), dpi=240)
gs = fig.add_gridspec(
    1, 4,
    width_ratios=[1.46, 1.18, 1.14, 1.04],
    wspace=0.14,
    left=0.290, right=0.985, top=0.815, bottom=0.110,
)

ax_chk = fig.add_subplot(gs[0, 0])
ax_r2  = fig.add_subplot(gs[0, 1])
ax_sv  = fig.add_subplot(gs[0, 2])
ax_rf  = fig.add_subplot(gs[0, 3])

y_min, y_max = -0.68, y_coords[0] + 0.82
div_top_y = 0.5 * (y_coords[2] + y_coords[3])

for ax_any in (ax_chk, ax_r2, ax_sv, ax_rf):
    ax_any.set_ylim(y_min, y_max)
    ax_any.axhspan(div_top_y + 0.06, y_coords[0] + 0.52, color="#EBF5F2", alpha=0.78, zorder=0)
    for r_i, yc in enumerate(y_coords):
        if r_i >= 3 and r_i % 2 == 1:
            ax_any.axhspan(yc - 0.44, yc + 0.44, color="#F6F8F9", zorder=0)
    ax_any.axhline(div_top_y, color="#117A65", ls="--", lw=1.2, alpha=0.75, zorder=2)

# --- Panel a: Architectural Feature Matrix ---
n_f = len(FEAT_COLS)
ax_chk.set_xlim(-0.55, n_f - 0.45)
for f_j in range(n_f):
    ax_chk.axvline(f_j, color="#E5E8E8", lw=0.8, zorder=1)

for r_i, (title, sub, feats, m, col, is_top) in enumerate(ARMS):
    yc = y_coords[r_i]
    for f_j, fv in enumerate(feats):
        if fv == 1:
            c_dot = "#085846" if is_top else "#148F77"
            ax_chk.scatter([f_j], [yc], s=205 if is_top else 182, color=c_dot, edgecolors="white", lw=1.1, zorder=4)
            ax_chk.plot([f_j - 0.14, f_j - 0.03, f_j + 0.15], [yc - 0.01, yc - 0.12, yc + 0.12],
                        color="white", lw=1.85, solid_capstyle="round", zorder=5)
        elif fv == 0.5:
            ax_chk.scatter([f_j], [yc], s=178, color="#D4AC0D", edgecolors="white", lw=1.0, zorder=4)
            ax_chk.text(f_j, yc, "~", ha="center", va="center", fontsize=10.0, color="white", fontweight="bold", zorder=5)
        else:
            ax_chk.scatter([f_j], [yc], s=148, color="#E5E8E8", edgecolors="white", lw=0.8, zorder=3)
            ax_chk.text(f_j, yc, "–", ha="center", va="center", fontsize=9.4, color="#7F8C8D", fontweight="bold", zorder=4)

    rank_num = r_i + 1
    badge_col = col if is_top else "#5D6D7E"
    ax_chk.text(-0.92, yc, f"#{rank_num}", ha="center", va="center", fontsize=8.7, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.23", fc=badge_col, ec="none"), clip_on=False, zorder=6)
    ax_chk.text(-1.28, yc + 0.13, title, ha="right", va="center", fontsize=9.0 if is_top else 8.7,
                fontweight="bold" if is_top else "normal", color="#083D31" if is_top else "#1C2833", clip_on=False)
    ax_chk.text(-1.28, yc - 0.19, sub, ha="right", va="center", fontsize=7.45,
                color=col if is_top else "#566573", fontstyle="italic" if not is_top else "normal",
                fontweight="bold" if is_top else "normal", clip_on=False)

ax_chk.text(
    -6.85, y_coords[0] + 0.58,
    "HIGH-PERFORMING TIER — Self-Selected Swarms Reach the Pre-Assigned 1:3:3:1 Guild Benchmark (Single Seed s = 101)",
    fontsize=8.6, fontweight="bold", color="#085846", clip_on=False,
)

ax_chk.set_xticks(range(n_f))
ax_chk.set_xticklabels(FEAT_COLS, fontsize=7.5, fontweight="bold", color="#1C2833")
ax_chk.xaxis.tick_top()
ax_chk.tick_params(axis="x", length=0, pad=5)
ax_chk.set_yticks([])
for sp in ax_chk.spines.values():
    sp.set_visible(False)
ax_chk.set_title("a  Architectural Factors", loc="left", fontsize=10.5, fontweight="bold", pad=28, color="#1C2833")

# --- Panel b: Live Online Symbolic Law R^2 (Locked 280 OOD) ---
ax_r2.axvline(0.028, color="#7F8C8D", ls=":", lw=1.1, zorder=1)
for r_i, (_, _, _, m, col, is_top) in enumerate(ARMS):
    yc = y_coords[r_i]
    bar_v = max(0.0, m["r2_primary"])
    ax_r2.barh(yc, bar_v, height=0.50, color=col, alpha=0.90, edgecolor="white", lw=0.8, zorder=3)
    if m["use_last8"] and m["r2_sd"] > 0:
        ax_r2.errorbar([bar_v], [yc], xerr=[m["r2_sd"]], fmt="none", ecolor="#1C2833", elinewidth=1.4, capsize=3.5, zorder=5)
    # CV-selected round marker (open gold-filled circle) & peak vertical tick
    ax_r2.scatter([max(0.0, m["r2_cv"])], [yc], s=58, marker="o", facecolor="#FEF9E7", edgecolor="#1C2833", lw=1.4, zorder=6)
    ax_r2.plot([m["r2_peak"], m["r2_peak"]], [yc - 0.24, yc + 0.24], color="#1C2833", lw=1.8, zorder=6)

    tx = max(bar_v + (m["r2_sd"] if m["use_last8"] else 0.0), m["r2_peak"], 0.06) + 0.045
    if m["use_last8"]:
        lbl = f"{m['r2_primary']:.3f}±{m['r2_sd']:.2f} (pk {m['r2_peak']:.3f})"
    elif m["r2_primary"] < 0:
        lbl = f"{m['r2_primary']:.2f} (CV/pk {m['r2_peak']:.3f})"
    elif abs(m["r2_peak"] - m["r2_primary"]) > 0.008:
        lbl = f"{m['r2_primary']:.3f} (pk {m['r2_peak']:.3f})"
    else:
        lbl = f"{m['r2_primary']:.3f}"
    ax_r2.text(tx, yc, lbl, ha="left", va="center", fontsize=7.9, fontweight="bold" if is_top else "normal", color="#1C2833")

ax_r2.set_xlim(0.0, 1.25)
ax_r2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax_r2.tick_params(axis="x", labelsize=8.6)
ax_r2.set_yticks([])
ax_r2.spines["top"].set_visible(False)
ax_r2.spines["right"].set_visible(False)
ax_r2.spines["left"].set_color("#BDC3C7")
ax_r2.grid(axis="x", ls="--", alpha=0.25)
ax_r2.set_xlabel("Live Online Law $R^2$ (Bar: Last-8 / End  |  $\\circ$: CV  |  $|$: Peak)", fontsize=8.3, fontweight="bold")
ax_r2.set_title("b  Live Discovered Law $R^2$", loc="left", fontsize=10.5, fontweight="bold", pad=10, color="#1C2833")

# --- Panel c: Unseen 3D Stress Error [GPa] (CV-Selected Law vs. End Neural) ---
for r_i, (_, _, _, m, col, is_top) in enumerate(ARMS):
    yc = y_coords[r_i]
    sv_l = m["law_sv_cv"]
    sv_n = m["neu_sv_end"]
    ax_sv.barh(yc, sv_l, height=0.46, color=col, alpha=0.86, edgecolor="white", lw=0.8, zorder=3)
    ax_sv.scatter([sv_n], [yc], s=70, marker="D", facecolor="#F4D03F", edgecolor="#1C2833", lw=1.1, zorder=6)
    dag = "†" if m["is_refit_sv"] else ""
    tx = max(sv_l, sv_n) + 0.42
    ax_sv.text(tx, yc, f"{sv_l:.2f}{dag}  (Neu {sv_n:.2f})", ha="left", va="center",
               fontsize=7.9, fontweight="bold" if is_top else "normal", color="#1C2833")

ax_sv.set_xlim(0.0, 9.8)
ax_sv.tick_params(axis="x", labelsize=8.6)
ax_sv.set_yticks([])
ax_sv.spines["top"].set_visible(False)
ax_sv.spines["right"].set_visible(False)
ax_sv.spines["left"].set_color("#BDC3C7")
ax_sv.grid(axis="x", ls="--", alpha=0.25)
ax_sv.set_xlabel("Stress MAE [GPa, $\\downarrow$]  (Bar: CV Law  |  $\\diamond$: End Neural)", fontsize=8.3, fontweight="bold")
ax_sv.set_title("c  3D Stress Error (280 OOD)", loc="left", fontsize=10.5, fontweight="bold", pad=10, color="#1C2833")

# --- Panel d: Post-Hoc 208-Crystal Common-Pool Static-Refit R^2 ---
for r_i, (_, _, _, m, col, is_top) in enumerate(ARMS):
    yc = y_coords[r_i]
    rv = m["refit_r2"]
    if m["n_disc"] > 0:
        ax_rf.barh(yc, max(0.0, rv), height=0.48, color="#34495E" if not is_top else col, alpha=0.78, edgecolor="white", lw=0.8, zorder=3)
        ax_rf.text(max(0.0, rv) + 0.025, yc, f"{rv:.3f}", ha="left", va="center",
                   fontsize=8.1, fontweight="bold" if is_top else "normal", color="#1C2833")
    else:
        ax_rf.text(0.04, yc, "0 terms discovered", ha="left", va="center", fontsize=7.9, fontstyle="italic", color="#7F8C8D")

ax_rf.set_xlim(0.0, 1.02)
ax_rf.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
ax_rf.tick_params(axis="x", labelsize=8.6)
ax_rf.set_yticks([])
ax_rf.spines["top"].set_visible(False)
ax_rf.spines["right"].set_visible(False)
ax_rf.spines["left"].set_color("#BDC3C7")
ax_rf.grid(axis="x", ls="--", alpha=0.25)
ax_rf.set_xlabel("Common 208-Crystal Static-Refit $R^2$ ($\\lambda = 2$)", fontsize=8.3, fontweight="bold")
ax_rf.set_title("d  Common-Pool Static Refit", loc="left", fontsize=10.5, fontweight="bold", pad=10, color="#1C2833")

fig.savefig("figures/Fig_Paper_Focused_Swarm_Comparison.png", dpi=240)
fig.savefig("figures/Fig_Paper_Focused_Swarm_Comparison.pdf")
plt.close(fig)
print("Saved updated Fig. 12 -> figures/Fig_Paper_Focused_Swarm_Comparison.{png,pdf}")
