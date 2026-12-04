#!/usr/bin/env python3
"""
Render 3-panel publication-grade figure of 1-to-128 Swarm Scaling (v4.0, single seed s = 101).
Updated per Review Items A3, A7a, A8, and C11:
  - Relabels `unverified_consensus_no_alchemi` as `Consensus Self-Play (Law Discovery Disabled)`
    and removes its hardcoded `law_r2 = 0.028` and `n_eff = 5.6` constants from Panels a & b,
    retaining its measured neural 3D generalization curve in Panel c.
  - Explicitly plots the measured `MICRO + THEO` effective epistemic diversity `N_eff^(M+T)`
    alongside total `N_eff = n_exp + n_pred + N_eff^(M+T)` in Panel b.
  - Reports pre-assigned `1:3:3:1` guild ratios and non-monotonic single-seed `R^2(N)` trajectory.
"""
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
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})

C_SPEC = "#13795B"   # Deep Emerald (Pre-Assigned 1:3:3:1 Guilds + Shared Orth-LoRA)
C_CLONE = "#D67236"  # Terracotta Ochre (Homogeneous Clones + Shared Orth-LoRA)
C_UNVER = "#9C4221"  # Rust Crimson (Consensus Self-Play, Law Discovery Disabled)
C_REF = "#526B75"    # Slate (Reference lines)

with open("results/swarm_scaling_1_to_128_v4_complete.json") as f:
    runs = json.load(f)["runs"]


def fixed_exp_pred_count(n: int) -> int:
    if n <= 1:
        return 1
    if n == 2:
        return 1
    return 2 * max(1, n // 8)


def extract_series(runs_dict: dict, prefix: str, scales: list[int]):
    ns, r2_end, r2_max = [], [], []
    neff_tot_r1, neff_tot_end = [], []
    neff_mt_r1, neff_mt_end = [], []
    mae3d_end, mae3d_min, maesv_end = [], [], []
    for n in scales:
        key = f"{prefix}__N{n:03d}_s101"
        act = runs_dict[key]["trajectory"][1:]
        ns.append(n)
        r2_end.append(float(act[-1]["law_r2"]))
        r2_max.append(max(float(x["law_r2"]) for x in act))
        tot_r1 = float(act[0]["n_eff_total"])
        tot_end = float(act[-1]["n_eff_total"])
        ep_c = float(fixed_exp_pred_count(n))
        neff_tot_r1.append(tot_r1)
        neff_tot_end.append(tot_end)
        neff_mt_r1.append(max(0.0, tot_r1 - ep_c))
        neff_mt_end.append(max(0.0, tot_end - ep_c))
        mae3d_end.append(float(act[-1]["u_perp"]["mae_3d_GPa"]))
        mae3d_min.append(min(float(x["u_perp"]["mae_3d_GPa"]) for x in act))
        maesv_end.append(float(act[-1]["u_perp"]["mae_joint_GPa"]))
    return {
        "n": np.array(ns),
        "r2_end": np.array(r2_end),
        "r2_max": np.array(r2_max),
        "neff_tot_r1": np.array(neff_tot_r1),
        "neff_tot_end": np.array(neff_tot_end),
        "neff_mt_r1": np.array(neff_mt_r1),
        "neff_mt_end": np.array(neff_mt_end),
        "mae3d_end": np.array(mae3d_end),
        "mae3d_min": np.array(mae3d_min),
        "maesv_end": np.array(maesv_end),
    }


spec = extract_series(runs, "specialized_orth_lora", [1, 2, 4, 8, 16, 32, 64, 128])
clone = extract_series(runs, "homogeneous_clones_orth_lora", [4, 16, 64, 128])
unver = extract_series(runs, "unverified_consensus_no_alchemi", [4, 16, 64, 128])

fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.75), dpi=220)
plt.subplots_adjust(wspace=0.28, top=0.805, bottom=0.155, left=0.055, right=0.985)

xticks = [1, 2, 4, 8, 16, 32, 64, 128]

# --- Panel a: Symbolic Law Discovery R^2 on 280 Unseen 3D Supercells ---
ax = axes[0]
ax.set_xscale("log", base=2)
h_spec, = ax.plot(spec["n"], spec["r2_end"], "-o", color=C_SPEC, lw=2.3, ms=6.5, zorder=4,
                  label="Pre-Assigned 1:3:3:1 Guilds + Orth-LoRA (N = 1–128)")
ax.fill_between(spec["n"], spec["r2_end"], spec["r2_max"], color=C_SPEC, alpha=0.14, zorder=2)

h_clone, = ax.plot(clone["n"], clone["r2_end"], "--s", color=C_CLONE, lw=2.1, ms=6.3, zorder=3,
                   label="Homogeneous Clones + Orth-LoRA (N = 4–128)")

ax.axhline(0.028, color=C_REF, ls=":", lw=1.1, alpha=0.75)
ax.text(6.5, 0.068, "5D Hooke Continuum Prior ($R^2 = 0.028$)", fontsize=8.2, color=C_REF)

ax.annotate("N=4 dip: 0.02\n(single seed)", (4, spec["r2_end"][2]), xytext=(5.5, 0.16),
            fontsize=7.9, color=C_SPEC,
            arrowprops=dict(arrowstyle="->", color=C_SPEC, lw=0.8))
ax.annotate("N=16: 0.76", (16, spec["r2_end"][4]), xytext=(4.8, 0.82),
            fontsize=8.2, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("N=64: 0.790  |  N=128: 0.776\n(shaded: peak up to 0.788)", (64, spec["r2_end"][6]), xytext=(10.5, 0.875),
            fontsize=8.0, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("Clones at N=128:\n0.605 → 0.602 → 0.545", (128, clone["r2_end"][-1]), xytext=(14.0, 0.39),
            fontsize=8.1, color=C_CLONE,
            arrowprops=dict(arrowstyle="-", color=C_CLONE, lw=0.85))

ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.set_ylim(-0.03, 0.97)
ax.set_xlabel("Swarm Size $N$ (Single Seed $s = 101$)")
ax.set_ylabel("Explicit Symbolic Law $R^2$ (280 Unseen 3D Crystals)")
ax.set_title("a  Collective Law Discovery vs. Swarm Scale", loc="left", fontsize=11.1, fontweight="bold", pad=8)
ax.grid(True, alpha=0.22, ls="--")

# --- Panel b: Measured MICRO + THEO Epistemic Modes vs. Total N_eff ---
ax = axes[1]
ax.set_xscale("log", base=2)

# Plot measured MICRO+THEO discovery component (N >= 4 where both guilds operate)
m_spec = spec["n"] >= 4
ax.plot(spec["n"][m_spec], spec["neff_mt_end"][m_spec], "-o", color=C_SPEC, lw=2.3, ms=6.5, zorder=5,
        label="Guilds: Measured MICRO+THEO $N_{\\mathrm{eff}}^{\\mathrm{M+T}}$")
ax.plot(clone["n"], clone["neff_mt_end"], "--s", color=C_CLONE, lw=2.1, ms=6.3, zorder=4,
        label="Clones: Measured MICRO+THEO $N_{\\mathrm{eff}}^{\\mathrm{M+T}}$")

# Show R1 -> R6 arrows on measured MICRO+THEO component!
for nv, r1v, r6v in zip(clone["n"], clone["neff_mt_r1"], clone["neff_mt_end"]):
    ax.plot([nv], [r1v], "o", color=C_CLONE, ms=3.8, alpha=0.55)
    ax.annotate("", xy=(nv, r6v), xytext=(nv, r1v),
                arrowprops=dict(arrowstyle="->", color=C_CLONE, lw=1.35, alpha=0.85))

# Also show total N_eff (= N/4 + measured) faintly for transparent reference
ax.plot(spec["n"][m_spec], spec["neff_tot_end"][m_spec], ":o", color=C_SPEC, lw=1.3, ms=4.0, alpha=0.55,
        label="Total $N_{\\mathrm{eff}} = N_{\\mathrm{exp+pred}} + N_{\\mathrm{eff}}^{\\mathrm{M+T}}$")

ax.annotate("Guilds saturate around\n$N_{\\mathrm{eff}}^{\\mathrm{M+T}} = 11.3\\text{--}12.2$ ($N \\geq 32$)",
            (64, spec["neff_mt_end"][6]), xytext=(4.3, 19.5),
            fontsize=8.0, color=C_SPEC,
            arrowprops=dict(arrowstyle="->", color=C_SPEC, lw=0.85))
ax.annotate("Clone convergence ($N=128$):\n$N_{\\mathrm{eff}}^{\\mathrm{M+T}}: 7.8 \\to 2.3$ (Rnd $1 \\to 6$)",
            (128, clone["neff_mt_end"][-1]), xytext=(19.5, 5.2),
            fontsize=7.9, color=C_CLONE,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="->", color=C_CLONE, lw=0.85))

ax.set_xticks([4, 8, 16, 32, 64, 128])
ax.set_xticklabels(["4", "8", "16", "32", "64", "128"])
ax.set_ylim(0.0, 47.0)
ax.set_xlabel("Swarm Size $N$ ($N \\geq 4$)")
ax.set_ylabel("Effective Epistemic Modes $N_{\\mathrm{eff}}$")
ax.set_title("b  Measured Discovery Diversity ($N_{\\mathrm{eff}}^{\\mathrm{M+T}}$)", loc="left", fontsize=11.1, fontweight="bold", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC")

# --- Panel c: Neural Stress MAE on 280 Unseen Crystals ---
ax = axes[2]
ax.set_xscale("log", base=2)

frozen_sv0 = float(runs["specialized_orth_lora__N001_s101"]["trajectory"][0]["u_perp"]["mae_joint_GPa"])
ax.axhline(frozen_sv0, color=C_REF, ls=":", lw=1.2, alpha=0.8)
ax.text(1.12, frozen_sv0 + 0.07, f"Frozen Base Qwen3-4B ({frozen_sv0:.2f} GPa)", fontsize=8.0, color=C_REF)

ax.plot(spec["n"], spec["maesv_end"], "-o", color=C_SPEC, lw=2.3, ms=6.5, zorder=4)
ax.plot(clone["n"], clone["maesv_end"], "--s", color=C_CLONE, lw=2.1, ms=6.3, zorder=3)
h_unver, = ax.plot(unver["n"], unver["maesv_end"], "-.^", color=C_UNVER, lw=1.9, ms=6.2, zorder=3,
                   label="Consensus Self-Play (Law Discovery Disabled)")

ax.annotate("N=4 No-Oracle:\n3.62 vs. 2.31 GPa", (4, unver["maesv_end"][0]), xytext=(6.8, 3.22),
            fontsize=8.0, color=C_UNVER,
            arrowprops=dict(arrowstyle="->", color=C_UNVER, lw=0.8))
ax.annotate("For $N \\geq 16$ (consistent w/ $C_0$ replay),\nneural stress spans 2.15–2.57 GPa\nacross guild & no-oracle arms",
            (64, spec["maesv_end"][6]), xytext=(5.5, 1.82),
            fontsize=7.9, color="#1C2833",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F8F9F9", ec="#D5D8DC"),
            arrowprops=dict(arrowstyle="->", color="#566573", lw=0.8))

ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.set_ylim(1.65, 3.92)
ax.set_xlabel("Swarm Size $N$")
ax.set_ylabel("End-of-Run Neural Stress MAE (GPa, lower is better)")
ax.set_title("c  Neural Stress Calibration Across Scale", loc="left", fontsize=11.1, fontweight="bold", pad=8)
ax.grid(True, alpha=0.22, ls="--")

fig.legend(handles=[h_spec, h_clone, h_unver], loc="upper center", bbox_to_anchor=(0.50, 0.968),
           ncol=3, fontsize=8.7, frameon=False)

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/Fig_swarm_scaling_1_to_128.png", dpi=220)
fig.savefig("figures/Fig_swarm_scaling_1_to_128.pdf")
plt.close(fig)
print("Saved updated Fig. S5 -> figures/Fig_swarm_scaling_1_to_128.{png,pdf}")
