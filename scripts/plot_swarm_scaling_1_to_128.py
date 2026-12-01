#!/usr/bin/env python3
"""Render complete 16/16 3-panel publication-grade figure of 1-to-128 Swarm Scaling (v4.0)."""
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
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})

# Mineral palette
C_SPEC = "#13795B"   # Deep Emerald (Specialized Orth-LoRA)
C_CLONE = "#E2834A"  # Terracotta Ochre (Homogeneous Clones Orth-LoRA)
C_UNVER = "#9C4221"  # Rust Crimson (Unverified Consensus, No ALCHEMI)
C_REF = "#526B75"    # Slate (Reference / Ideal lines)

with open("results/swarm_scaling_1_to_128_v4_complete.json") as f:
    runs = json.load(f)["runs"]

def extract_series(runs_dict, prefix, scales):
    ns, r2_end, r2_max, neff_r1, neff_end, mae3d_end, mae3d_min = [], [], [], [], [], [], []
    for n in scales:
        key = f"{prefix}__N{n:03d}_s101"
        tr = runs_dict[key]["trajectory"]
        act = tr[1:]
        ns.append(n)
        r2_end.append(act[-1]["law_r2"])
        r2_max.append(max(x["law_r2"] for x in act))
        neff_r1.append(act[0]["n_eff_total"])
        neff_end.append(act[-1]["n_eff_total"])
        mae3d_end.append(act[-1]["u_perp"]["mae_3d_GPa"])
        mae3d_min.append(min(x["u_perp"]["mae_3d_GPa"] for x in act))
    return (np.array(ns), np.array(r2_end), np.array(r2_max),
            np.array(neff_r1), np.array(neff_end),
            np.array(mae3d_end), np.array(mae3d_min))

spec = extract_series(runs, "specialized_orth_lora", [1, 2, 4, 8, 16, 32, 64, 128])
clone = extract_series(runs, "homogeneous_clones_orth_lora", [4, 16, 64, 128])
unver = extract_series(runs, "unverified_consensus_no_alchemi", [4, 16, 64, 128])

# Fit power law N_eff = c * N^alpha on Specialized Orth-LoRA (End of Round 6)
alpha, log_c = np.polyfit(np.log(spec[0]), np.log(spec[4]), 1)
c_fit = np.exp(log_c)

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.95), dpi=220)
plt.subplots_adjust(wspace=0.27, top=0.77, bottom=0.15, left=0.055, right=0.985)

xticks = [1, 2, 4, 8, 16, 32, 64, 128]

# --- Panel A: Symbolic Law Discovery R^2 on 280 Unseen 3D Supercells ---
ax = axes[0]
ax.set_xscale("log", base=2)
h_spec, = ax.plot(spec[0], spec[1], "-o", color=C_SPEC, lw=2.3, ms=6.5, zorder=4,
                  label="Specialized Guilds + Shared Orth-LoRA (N = 1–128)")
ax.fill_between(spec[0], spec[1], spec[2], color=C_SPEC, alpha=0.14, zorder=2)

h_clone, = ax.plot(clone[0], clone[1], "--s", color=C_CLONE, lw=2.1, ms=6.3, zorder=3,
                   label="Homogeneous Clones + Shared Orth-LoRA (N = 4–128)")

h_unver, = ax.plot(unver[0], unver[1], "-.^", color=C_UNVER, lw=1.9, ms=6.2, zorder=3,
                   label="Unverified Consensus, No ALCHEMI (N = 4–128)")

ax.axhline(0.028, color=C_REF, ls=":", lw=1.1, alpha=0.75)
ax.text(8.5, 0.068, "5D Continuum Prior ($R^2 = 0.028$)", fontsize=8.3, color=C_REF)

ax.annotate("N=16: 0.760", (16, 0.760), xytext=(4.2, 0.825), fontsize=8.3, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("N=64: 0.790\n(7 probes + 7 laws)", (64, 0.790), xytext=(14.5, 0.865), fontsize=8.3, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("N=128: 0.776\n(peak 0.788, 12+12)", (128, 0.776), xytext=(50, 0.855), fontsize=8.1, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("Clones invert at N=128:\n0.605 → 0.602 → 0.545", (128, 0.545), xytext=(14.5, 0.425),
            fontsize=8.2, color=C_CLONE,
            arrowprops=dict(arrowstyle="-", color=C_CLONE, lw=0.85))

ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.set_ylim(-0.03, 0.96)
ax.set_xlabel("Swarm Size N (Agents Sharing 1 Orthogonal LoRA Brain)")
ax.set_ylabel("Explicit Symbolic Law $R^2$ (280 Unseen 3D Crystals)")
ax.set_title("a  Collective Law Discovery vs. Swarm Scale", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")

# --- Panel B: Effective Epistemic Diversity N_eff(N) ---
ax = axes[1]
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)

n_grid = np.logspace(0, 7, 100, base=2)
ax.plot(n_grid, n_grid, ":", color="#888888", lw=1.2, label="Linear Limit ($N_{\\mathrm{eff}} = N$)")
ax.plot(n_grid, c_fit * (n_grid ** alpha), "--", color=C_SPEC, lw=1.3, alpha=0.65,
        label=f"Fit: $N_{{\\mathrm{{eff}}}} = {c_fit:.2f}\\,N^{{{alpha:.2f}}}$")

ax.plot(spec[0], spec[4], "-o", color=C_SPEC, lw=2.3, ms=6.5, zorder=4)
for n_val, r1_v, r6_v in zip(spec[0], spec[3], spec[4]):
    if n_val >= 16 and abs(r6_v - r1_v) > 0.5:
        ax.annotate("", xy=(n_val, r6_v), xytext=(n_val, r1_v),
                    arrowprops=dict(arrowstyle="->", color=C_SPEC, lw=1.4, alpha=0.75))

ax.plot(clone[0], clone[4], "--s", color=C_CLONE, lw=2.1, ms=6.3, zorder=3)
for n_val, r1_v, r6_v in zip(clone[0], clone[3], clone[4]):
    ax.plot([n_val], [r1_v], "o", color=C_CLONE, ms=3.5, alpha=0.55)
    ax.annotate("", xy=(n_val, r6_v), xytext=(n_val, r1_v),
                arrowprops=dict(arrowstyle="->", color=C_CLONE, lw=1.4, alpha=0.85))

ax.plot(unver[0], unver[4], "-.^", color=C_UNVER, lw=1.9, ms=6.2, zorder=3)

ax.annotate("N=128 Spec: $N_{\\mathrm{eff}} = 43.3$\n(peak 45.2)", (128, 43.28), xytext=(14.5, 68),
            fontsize=8.3, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("Clone groupthink (N=128):\n39.8 → 34.3 (-14%)\nN=64: 22.0 → 19.0 (-14%)", (128, 34.26), xytext=(1.12, 8.8),
            fontsize=7.9, color=C_CLONE,
            arrowprops=dict(arrowstyle="-", color=C_CLONE, lw=0.75, alpha=0.75))
ax.annotate("Unverified collapses ($N_{\\mathrm{eff}} = 5.6$ at N=128)", (128, 5.60), xytext=(4.2, 0.82),
            fontsize=8.0, color=C_UNVER,
            arrowprops=dict(arrowstyle="-", color=C_UNVER, lw=0.8))

ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.set_yticks([1, 2, 4, 8, 16, 32, 64, 128])
ax.set_yticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
ax.set_ylim(0.68, 150)
ax.set_xlabel("Swarm Size N")
ax.set_ylabel("Effective Independent Modes $N_{\\mathrm{eff}}$")
ax.set_title("b  Sub-Linear Epistemic Scaling ($N^{0.79}$) vs. Groupthink", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

# --- Panel C: Neural 3D Joint Error on 280 Unseen Crystals ---
ax = axes[2]
ax.set_xscale("log", base=2)

frozen_r0 = runs["specialized_orth_lora__N001_s101"]["trajectory"][0]["u_perp"]["mae_3d_GPa"]
ax.axhline(frozen_r0, color=C_REF, ls=":", lw=1.2, alpha=0.8)
ax.text(1.12, frozen_r0 + 0.055, f"Frozen Single-Agent Baseline ({frozen_r0:.2f} GPa)", fontsize=8.2, color=C_REF)

ax.plot(spec[0], spec[5], "-o", color=C_SPEC, lw=2.3, ms=6.5, zorder=4)
h_best, = ax.plot(spec[0], spec[6], ":o", color=C_SPEC, lw=1.3, ms=4.2, alpha=0.75, label="Specialized Best Round")
ax.fill_between(spec[0], spec[6], spec[5], color=C_SPEC, alpha=0.13)

ax.plot(clone[0], clone[5], "--s", color=C_CLONE, lw=2.1, ms=6.3, zorder=3)
ax.plot(unver[0], unver[5], "-.^", color=C_UNVER, lw=1.9, ms=6.2, zorder=3)

ax.annotate("N=32 Best: 4.51 GPa\n(End: 4.86 GPa, SV: 2.06 GPa)", (32, 4.51), xytext=(3.8, 4.41),
            fontsize=8.1, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("N=128 Spec: 4.88 GPa\nvs Clones: 5.19 GPa", (128, 4.88), xytext=(15.5, 5.54),
            fontsize=8.1, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("N=4 Unverified:\n5.81 GPa (NLL=0.96)", (4, 5.81), xytext=(4.6, 5.84),
            fontsize=8.0, color=C_UNVER)

ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.set_ylim(4.32, 6.32)
ax.set_xlabel("Swarm Size N")
ax.set_ylabel("Unseen 3D Joint Error $\\mathcal{U}_\\perp$ (GPa-eq, lower is better)")
ax.set_title("c  3D Atomistic Generalization Across 8 Regimes", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(handles=[h_best], loc="upper right", bbox_to_anchor=(0.99, 0.91), fontsize=8.0, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

fig.legend(handles=[h_spec, h_clone, h_unver], loc="upper center", bbox_to_anchor=(0.51, 0.905),
           ncol=3, fontsize=8.8, frameon=False)

fig.suptitle("Complete Multi-Agent Scientific Swarm Scaling (16/16 Runs, N = 1 to 128 on Qwen3-4B, 840 3D Supercells)",
             fontsize=13.0, fontweight="normal", y=0.965)

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/Fig_swarm_scaling_1_to_128.png", dpi=220)
fig.savefig("figures/Fig_swarm_scaling_1_to_128.pdf")
print("Saved complete 16/16 figure -> figures/Fig_swarm_scaling_1_to_128.{png,pdf}")
