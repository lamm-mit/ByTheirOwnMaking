#!/usr/bin/env python3
"""Merge all 9/9 v5.0 Emergent Role Differentiation runs and render publication-grade 3-panel figure."""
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
    "axes.labelsize": 10.3,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
})

os.makedirs("figures", exist_ok=True)
merged = json.load(open("results/emergent_role_differentiation_v5_complete.json"))
assert len(merged["runs"]) == 9 and all(len(v["trajectory"]) == 7 for v in merged["runs"].values()), "Expected 9 complete 6-round runs!"

v4 = json.load(open("results/swarm_scaling_1_to_128_v4_complete.json"))["runs"]
v5 = merged["runs"]

# Mineral palette
C_EMERG = "#1B4F72"   # Deep Sapphire-Slate (Emergent Stigmergic + Unified Shared Orth-LoRA)
C_GWTS  = "#7D6608"   # Bronze Olive (Emergent Stigmergic + Per-Guild Differentiated LoRA Weights)
C_HUMAN = "#13795B"   # Deep Emerald (Human-Assigned 1:3:3:1 + 32 Specialist Lenses)
C_CLONE = "#E2834A"   # Terracotta Ochre (Homogeneous Clones)
C_NOBRD = "#9C4221"   # Rust Crimson (Emergent No-Whiteboard Control)

def get_metrics(runs_d, prefix, scales):
    ns, sv_min, sv_end, m3d_min, m3d_end, r2_max, r2_end = [], [], [], [], [], [], []
    for n in scales:
        k = f"{prefix}__N{n:03d}_s101"
        if k not in runs_d or len(runs_d[k]["trajectory"]) < 7:
            continue
        act = runs_d[k]["trajectory"][1:]
        ns.append(n)
        sv_min.append(min(x["u_perp"]["mae_joint_GPa"] for x in act))
        sv_end.append(act[-1]["u_perp"]["mae_joint_GPa"])
        m3d_min.append(min(x["u_perp"]["mae_3d_GPa"] for x in act))
        m3d_end.append(act[-1]["u_perp"]["mae_3d_GPa"])
        r2_max.append(max(x["law_r2"] for x in act))
        r2_end.append(act[-1]["law_r2"])
    return [np.array(a) for a in (ns, sv_min, sv_end, m3d_min, m3d_end, r2_max, r2_end)]

em = get_metrics(v5, "emergent_stigmergic_orth_lora", [8, 16, 32, 64, 128])
gw = get_metrics(v5, "emergent_specialized_weights_lora", [16, 64])
nb = get_metrics(v5, "emergent_no_board_orth_lora", [16, 64])
hu = get_metrics(v4, "specialized_orth_lora", [8, 16, 32, 64, 128])
cl = get_metrics(v4, "homogeneous_clones_orth_lora", [16, 64, 128])

fig, axes = plt.subplots(1, 3, figsize=(15.9, 5.10), dpi=220)
plt.subplots_adjust(wspace=0.27, top=0.76, bottom=0.15, left=0.052, right=0.988)

xticks = [8, 16, 32, 64, 128]

# --- Panel A: Unseen Neural Stress MAE (280 3D Crystals Across 8 Regimes) ---
ax = axes[0]
ax.set_xscale("log", base=2)

h_em, = ax.plot(em[0], em[2], "-D", color=C_EMERG, lw=2.4, ms=6.2, zorder=5,
                label="Emergent Stigmergic + Unified Shared Orth-LoRA (N=8–128)")
ax.plot(em[0], em[1], ":D", color=C_EMERG, lw=1.2, ms=4.0, alpha=0.75)
ax.fill_between(em[0], em[1], em[2], color=C_EMERG, alpha=0.13)

h_gw, = ax.plot(gw[0], gw[2], "-P", color=C_GWTS, lw=2.1, ms=7.2, zorder=6,
                label="Emergent Stigmergic + Per-Guild Differentiated LoRA (N=16, 64)")

h_hu, = ax.plot(hu[0], hu[2], "-o", color=C_HUMAN, lw=2.1, ms=5.8, zorder=4,
                label="Human-Assigned 1:3:3:1 Quotas + 32 Lenses (v4.0)")

h_cl, = ax.plot(cl[0], cl[2], "--s", color=C_CLONE, lw=1.9, ms=5.6, zorder=3,
                label="Homogeneous Clones + Shared Orth-LoRA (v4.0)")

h_nb, = ax.plot(nb[0], nb[2], "-.^", color=C_NOBRD, lw=1.9, ms=6.0, zorder=3,
                label="Emergent No-Whiteboard Control (N=16, 64)")

ax.annotate("Emergent Unified N=64:\n1.83 GPa end (1.76 best!)\n3D MAE: 4.64 GPa best",
            (64, 1.83), xytext=(8.5, 1.65), fontsize=7.9, color=C_EMERG,
            arrowprops=dict(arrowstyle="-", color=C_EMERG, lw=0.85))
ax.annotate("Per-Guild Weights N=64:\n1.98 GPa (3D: 4.81 GPa)",
            (64, 1.98), xytext=(62.0, 1.88), fontsize=7.7, color=C_GWTS,
            arrowprops=dict(arrowstyle="-", color=C_GWTS, lw=0.8))
ax.annotate("Human-Quota N=64:\n2.37 GPa", (64, 2.37), xytext=(29.0, 2.39),
            fontsize=7.8, color=C_HUMAN,
            arrowprops=dict(arrowstyle="-", color=C_HUMAN, lw=0.8))
ax.annotate("Clones N=128:\n2.72 GPa", (128, 2.72), xytext=(56, 2.79),
            fontsize=7.9, color=C_CLONE)
ax.annotate("No-Board N=64:\n2.54 GPa (3D: 5.56)", (64, 2.54), xytext=(15.5, 2.73),
            fontsize=7.9, color=C_NOBRD,
            arrowprops=dict(arrowstyle="-", color=C_NOBRD, lw=0.8))

ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.set_ylim(1.58, 2.92)
ax.set_xlabel("Swarm Size N")
ax.set_ylabel("Unseen Neural Stress MAE (GPa, lower is better)")
ax.set_title("a  Emergent Swarms Beat Human Quotas on Neural Stress", loc="left", fontsize=10.9, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")

# --- Panel B: Peak Symbolic Law Discovery R^2 ---
ax = axes[1]
ax.set_xscale("log", base=2)

ax.plot(hu[0], hu[5], "-o", color=C_HUMAN, lw=2.1, ms=5.8, zorder=4)
ax.plot(em[0], em[5], "-D", color=C_EMERG, lw=2.3, ms=6.2, zorder=5)
ax.plot(gw[0], gw[5], "-P", color=C_GWTS, lw=2.2, ms=7.2, zorder=6)
ax.plot(cl[0], cl[5], "--s", color=C_CLONE, lw=1.9, ms=5.6, zorder=3)
ax.plot(nb[0], nb[5], "-.^", color=C_NOBRD, lw=1.9, ms=6.0, zorder=3)

ax.axhline(0.020, color="#666666", ls=":", lw=1.1)
ax.text(13.5, 0.055, "No-Whiteboard Stampede (91–94% EXP → Law $R^2 = 0.020$)", fontsize=7.9, color=C_NOBRD)

ax.annotate("Human Quotas protect 37.5% MICRO:\n7 probes invented → $R^2 = 0.790$",
            (64, 0.790), xytext=(9.5, 0.845), fontsize=8.0, color=C_HUMAN,
            arrowprops=dict(arrowstyle="-", color=C_HUMAN, lw=0.8))
ax.annotate("Per-Guild Weights N=64:\n$R^2 = 0.631$ (beats Clones!)\nRecord Law Stress: 1.22 GPa!",
            (64, 0.631), xytext=(44.0, 0.44), fontsize=7.7, color=C_GWTS,
            arrowprops=dict(arrowstyle="-", color=C_GWTS, lw=0.85))
ax.annotate("Emergent N=32:\n$R^2 = 0.623$ (1.38 GPa)",
            (32, 0.623), xytext=(8.2, 0.33), fontsize=7.9, color=C_EMERG,
            arrowprops=dict(arrowstyle="-", color=C_EMERG, lw=0.8))
ax.annotate("Unified Brain N=64–128:\n78–85% crowd THEO (<5% MICRO)\n→ macro-only ($R^2 = 0.36–0.39$)",
            (64, 0.362), xytext=(14.5, 0.145), fontsize=7.8, color=C_EMERG,
            arrowprops=dict(arrowstyle="-", color=C_EMERG, lw=0.85))

ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.set_ylim(-0.03, 0.95)
ax.set_xlabel("Swarm Size N")
ax.set_ylabel("Peak Explicit Symbolic Law $R^2$ (280 Unseen Crystals)")
ax.set_title("b  Per-Guild Weights Unlock $R^2 = 0.631$ & 1.22 GPa Law Error", loc="left", fontsize=10.9, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")

# --- Panel C: Spontaneous Guild Allocation Across Regimes (Stacked Fractions) ---
ax = axes[2]
cats = [
    "N=8\nRnd 1", "N=8\nRnd 4\n(Probe!)", "N=8\nRnd 6",
    "N=32\nRnd 1", "N=64\nPer-Guild\n(Avg)", "N=64\nNo-Board\n(Avg)"
]

def role_vec(run_key, rnd_idx=None):
    tr = v5[run_key]["trajectory"][1:]
    if rnd_idx is not None:
        c = tr[rnd_idx]["emergent_roles"]
        tot = sum(c.values())
        return [c[k] / tot for k in ("EXP", "MICRO", "THEO", "PRED")]
    arr = np.mean([[x["emergent_roles"][k] for k in ("EXP", "MICRO", "THEO", "PRED")] for x in tr], axis=0)
    return (arr / arr.sum()).tolist()

mat = np.array([
    role_vec("emergent_stigmergic_orth_lora__N008_s101", 0),
    role_vec("emergent_stigmergic_orth_lora__N008_s101", 3),
    role_vec("emergent_stigmergic_orth_lora__N008_s101", 5),
    role_vec("emergent_stigmergic_orth_lora__N032_s101", 0),
    role_vec("emergent_specialized_weights_lora__N064_s101", None),
    role_vec("emergent_no_board_orth_lora__N064_s101", None),
])

x_pos = np.arange(len(cats))
role_cols = ["#D98841", "#13795B", "#2E6B9E", "#8E7CC3"]
role_lbls = ["EXP (Experiments)", "MICRO (3D Probes)", "THEO (Equations)", "PRED (Calibration)"]

bottom = np.zeros(len(cats))
for r_i in range(4):
    vals = mat[:, r_i] * 100.0
    ax.bar(x_pos, vals, bottom=bottom, width=0.58, color=role_cols[r_i], edgecolor="white", lw=0.8, label=role_lbls[r_i])
    for b_idx, v in enumerate(vals):
        if v >= 13.0:
            ax.text(x_pos[b_idx], bottom[b_idx] + 0.5 * v, f"{v:.0f}%", ha="center", va="center",
                    fontsize=8.0, color="white", fontweight="bold")
    bottom += vals

ax.set_xticks(x_pos)
ax.set_xticklabels(cats, fontsize=8.1)
ax.set_ylim(0, 116)
ax.set_ylabel("Self-Selected Swarm Guild Share (%)")
ax.set_title("c  Autonomous Division of Labor vs. Crowding", loc="left", fontsize=10.9, fontweight="normal", pad=8)
ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=False, bbox_to_anchor=(0.5, 1.02))
ax.grid(True, axis="y", alpha=0.20, ls="--")

fig.legend(handles=[h_em, h_gw, h_hu, h_cl, h_nb], loc="upper center", bbox_to_anchor=(0.50, 0.915),
           ncol=3, fontsize=8.4, frameon=False)
fig.suptitle("Complete Emergent Role Differentiation Study (9/9 Runs, 'By Their Own Making', v5.0 on 840 3D Supercells)",
             fontsize=13.0, fontweight="normal", y=0.968)

fig.savefig("figures/Fig_emergent_role_differentiation_v5.png", dpi=220)
fig.savefig("figures/Fig_emergent_role_differentiation_v5.pdf")
print("Saved complete 9/9 figures -> figures/Fig_emergent_role_differentiation_v5.{png,pdf}")
