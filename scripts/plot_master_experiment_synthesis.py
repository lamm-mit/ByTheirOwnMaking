#!/usr/bin/env python3
"""
Render TWO dense, publication-grade 2x2 Master Synthesis Plots summarizing all
28 GPU experiments across Swarm Scaling (N=1..128), LatentMAS Hidden-State Communication,
and Autonomous Role & Weight Differentiation ('By Their Own Making', v5.0).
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
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
})

# Mineral & Earthy Scientific Palette
C_SPEC  = "#13795B"   # Deep Emerald (Human-Specialized 1:3:3:1 + Orth-LoRA)
C_EMERG = "#1B4F72"   # Deep Sapphire-Slate (Emergent Stigmergic + Unified Brain)
C_GWTS  = "#8C6D1F"   # Rich Ochre-Bronze (Emergent Stigmergic + Per-Guild LoRA Weights)
C_CLONE = "#E2834A"   # Terracotta (Homogeneous Clones + Orth-LoRA)
C_UNVER = "#9C4221"   # Rust Crimson (Unverified Consensus / No-Whiteboard)
C_LMAS  = "#4D9B82"   # Seafoam Sage (LatentMAS)
C_SLATE = "#526B75"   # Neutral Slate

v4 = json.load(open("results/swarm_scaling_1_to_128_v4_complete.json"))["runs"]
v5 = json.load(open("results/emergent_role_differentiation_v5_complete.json"))["runs"]
lmas = json.load(open("results/latentmas_alchemi_v4_results.json"))["arms"]
v3 = json.load(open("results/multiagent_alchemi_v3_complete_6arms.json"))["arms"]

os.makedirs("figures", exist_ok=True)


def series_from_runs(runs_d, prefix, scales):
    out = {k: [] for k in ("n", "r2_end", "r2_max", "sv_end", "sv_min", "m3_end", "m3_min", "neff_r1", "neff_end", "law_sv_min")}
    for n in scales:
        key = f"{prefix}__N{n:03d}_s101"
        if key not in runs_d:
            continue
        act = runs_d[key]["trajectory"][1:]
        out["n"].append(n)
        out["r2_end"].append(act[-1]["law_r2"])
        out["r2_max"].append(max(x["law_r2"] for x in act))
        out["sv_end"].append(act[-1]["u_perp"]["mae_joint_GPa"])
        out["sv_min"].append(min(x["u_perp"]["mae_joint_GPa"] for x in act))
        out["m3_end"].append(act[-1]["u_perp"]["mae_3d_GPa"])
        out["m3_min"].append(min(x["u_perp"]["mae_3d_GPa"] for x in act))
        out["neff_r1"].append(act[0]["n_eff_total"])
        out["neff_end"].append(act[-1]["n_eff_total"])
        out["law_sv_min"].append(min(x.get("ood_law_mae_GPa", 6.89) for x in act))
    return {k: np.array(v) for k, v in out.items()}


sp = series_from_runs(v4, "specialized_orth_lora", [1, 2, 4, 8, 16, 32, 64, 128])
cl = series_from_runs(v4, "homogeneous_clones_orth_lora", [4, 16, 64, 128])
uv = series_from_runs(v4, "unverified_consensus_no_alchemi", [4, 16, 64, 128])
em = series_from_runs(v5, "emergent_stigmergic_orth_lora", [8, 16, 32, 64, 128])
gw = series_from_runs(v5, "emergent_specialized_weights_lora", [16, 64])
nb = series_from_runs(v5, "emergent_no_board_orth_lora", [16, 64])

# ==============================================================================
# MASTER PLOT 1: Scaling Collective Discovery (N = 1 -> 128) & Verifiable Media
# ==============================================================================

fig1, axes1 = plt.subplots(2, 2, figsize=(14.8, 10.5), dpi=220)
plt.subplots_adjust(wspace=0.24, hspace=0.33, top=0.855, bottom=0.07, left=0.065, right=0.98)

xticks_all = [1, 2, 4, 8, 16, 32, 64, 128]

# --- 1A: Symbolic Law Discovery R^2 Across Swarm Scale (N = 1 -> 128) ---
ax = axes1[0, 0]
ax.set_xscale("log", base=2)
h1, = ax.plot(sp["n"], sp["r2_end"], "-o", color=C_SPEC, lw=2.4, ms=6.2, zorder=5,
              label="Human-Specialized Guilds + Shared Orth-LoRA (N=1–128)")
ax.fill_between(sp["n"], sp["r2_end"], sp["r2_max"], color=C_SPEC, alpha=0.14)

h2, = ax.plot(gw["n"], gw["r2_max"], "-P", color=C_GWTS, lw=2.3, ms=7.5, zorder=6,
              label="Emergent Roles + Per-Guild LoRA Weights (Zero Lenses)")
h3, = ax.plot(em["n"], em["r2_max"], "-D", color=C_EMERG, lw=2.1, ms=5.8, zorder=4,
              label="Emergent Roles + Unified Shared Brain (Zero Lenses)")
h4, = ax.plot(cl["n"], cl["r2_end"], "--s", color=C_CLONE, lw=2.0, ms=5.8, zorder=3,
              label="Homogeneous Clones + Shared Orth-LoRA (N=4–128)")
h5, = ax.plot(uv["n"], uv["r2_end"], "-.^", color=C_UNVER, lw=1.9, ms=5.8, zorder=3,
              label="Unverified Consensus / No-Whiteboard Controls")

ax.axhline(0.028, color=C_SLATE, ls=":", lw=1.1, alpha=0.75)
ax.text(8.5, 0.062, "Unverified & No-Board Flatline ($R^2 = 0.020–0.028$)", fontsize=8.3, color=C_UNVER)

ax.annotate("N=64–128 Specialized: $R^2 = 0.790$\n(7 3D probes + 12 nonlinear laws)",
            (64, 0.790), xytext=(8.5, 0.845), fontsize=8.2, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.85))
ax.annotate("Emergent Per-Guild N=64:\n$R^2 = 0.631$ (1.22 GPa law stress!)",
            (64, 0.631), xytext=(1.15, 0.74), fontsize=8.0, color=C_GWTS,
            arrowprops=dict(arrowstyle="-", color=C_GWTS, lw=0.8, alpha=0.75))
ax.annotate("Clones invert at N=128\n(0.605 → 0.545)",
            (128, 0.545), xytext=(48.0, 0.45), fontsize=8.0, color=C_CLONE,
            arrowprops=dict(arrowstyle="-", color=C_CLONE, lw=0.8))
ax.annotate("Unified Brain crowds THEO\nat N=64–128 ($R^2 = 0.36–0.39$)",
            (64, 0.362), xytext=(12.5, 0.20), fontsize=8.0, color=C_EMERG,
            arrowprops=dict(arrowstyle="-", color=C_EMERG, lw=0.8))

ax.set_xticks(xticks_all)
ax.set_xticklabels([str(x) for x in xticks_all])
ax.set_ylim(-0.03, 0.96)
ax.set_xlabel("Swarm Size N (Agents Collaborating on 840-Supercell World)")
ax.set_ylabel("Explicit Symbolic Law $R^2$ (280 Unseen Crystals)")
ax.set_title("a  Symbolic Theory Discovery Scales Only With Role Diversity", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")

# --- 1B: Sub-Linear Epistemic Scaling vs. Groupthink Shrinkage ---
ax = axes1[0, 1]
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)

alpha, log_c = np.polyfit(np.log(sp["n"]), np.log(sp["neff_end"]), 1)
c_fit = np.exp(log_c)
n_grid = np.logspace(0, 7, 100, base=2)
ax.plot(n_grid, n_grid, ":", color="#888888", lw=1.2, label="Ideal Independence ($N_{\\mathrm{eff}} = N$)")
ax.plot(n_grid, c_fit * (n_grid ** alpha), "--", color=C_SPEC, lw=1.4, alpha=0.68,
        label=f"Power Law: $N_{{\\mathrm{{eff}}}} = {c_fit:.2f}\\,N^{{{alpha:.2f}}}$")

ax.plot(sp["n"], sp["neff_end"], "-o", color=C_SPEC, lw=2.4, ms=6.2, zorder=5,
        label="Specialized (Diversity Expands Rnd 1→6)")
for nv, r1, r6 in zip(sp["n"], sp["neff_r1"], sp["neff_end"]):
    if nv >= 16 and abs(r6 - r1) > 0.5:
        ax.annotate("", xy=(nv, r6), xytext=(nv, r1),
                    arrowprops=dict(arrowstyle="->", color=C_SPEC, lw=1.5, alpha=0.8))

ax.plot(cl["n"], cl["neff_end"], "--s", color=C_CLONE, lw=2.0, ms=5.8, zorder=4,
        label="Clones (Groupthink Shrinks Rnd 1→6)")
for nv, r1, r6 in zip(cl["n"], cl["neff_r1"], cl["neff_end"]):
    ax.plot([nv], [r1], "o", color=C_CLONE, ms=3.5, alpha=0.55)
    ax.annotate("", xy=(nv, r6), xytext=(nv, r1),
                arrowprops=dict(arrowstyle="->", color=C_CLONE, lw=1.5, alpha=0.85))

ax.plot(uv["n"], uv["neff_end"], "-.^", color=C_UNVER, lw=1.9, ms=5.8, zorder=3,
        label="Unverified Consensus (96% Mode Collapse)")

ax.annotate("N=128 Specialized:\n$N_{\\mathrm{eff}} = 43.3$ (peak 45.2)",
            (128, 43.28), xytext=(15.5, 68), fontsize=8.3, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("Clone Groupthink (N=128):\n39.8 → 34.3 (-14% loss)",
            (128, 34.26), xytext=(1.15, 8.8), fontsize=8.1, color=C_CLONE,
            arrowprops=dict(arrowstyle="-", color=C_CLONE, lw=0.75, alpha=0.75))
ax.annotate("Unverified N=128 collapses\nto $N_{\\mathrm{eff}} = 5.6$ (NLL=1.04)",
            (128, 5.60), xytext=(4.5, 0.84), fontsize=8.1, color=C_UNVER,
            arrowprops=dict(arrowstyle="-", color=C_UNVER, lw=0.8))

ax.set_xticks(xticks_all)
ax.set_xticklabels([str(x) for x in xticks_all])
ax.set_yticks(xticks_all)
ax.set_yticklabels([str(x) for x in xticks_all])
ax.set_ylim(0.68, 155)
ax.set_xlabel("Swarm Size N")
ax.set_ylabel("Effective Independent Hypothesis Modes $N_{\\mathrm{eff}}$")
ax.set_title("b  Epistemic Diversity Scaling ($N^{0.79}$) vs. Echo Chambers", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

# --- 1C: Direct Neural Constitutive Generalization (Unseen Stress MAE, N=1..128) ---
ax = axes1[1, 0]
ax.set_xscale("log", base=2)

frozen_sv = v4["specialized_orth_lora__N001_s101"]["trajectory"][0]["u_perp"]["mae_joint_GPa"]
ax.axhline(frozen_sv, color=C_SLATE, ls=":", lw=1.2)
ax.text(1.12, frozen_sv - 0.14, f"Frozen Single-Agent Prior ({frozen_sv:.2f} GPa)", fontsize=8.2, color=C_SLATE)

ax.plot(sp["n"], sp["sv_end"], "-o", color=C_SPEC, lw=2.2, ms=5.8, zorder=4)
ax.plot(em["n"], em["sv_end"], "-D", color=C_EMERG, lw=2.4, ms=6.2, zorder=6)
ax.fill_between(em["n"], em["sv_min"], em["sv_end"], color=C_EMERG, alpha=0.14)
ax.plot(gw["n"], gw["sv_end"], "-P", color=C_GWTS, lw=2.2, ms=7.2, zorder=6)
ax.plot(cl["n"], cl["sv_end"], "--s", color=C_CLONE, lw=1.9, ms=5.6, zorder=3)
ax.plot(nb["n"], nb["sv_end"], "-.^", color=C_UNVER, lw=1.9, ms=5.8, zorder=3)

ax.annotate("Emergent Self-Differentiation N=64:\n1.83 GPa end (1.76 GPa best!)\nAutonomous EXP surge beats human quotas",
            (64, 1.83), xytext=(1.15, 1.63), fontsize=8.0, color=C_EMERG,
            arrowprops=dict(arrowstyle="-", color=C_EMERG, lw=0.85))
ax.annotate("Per-Guild LoRA N=64:\n1.98 GPa (3D: 4.81 GPa)",
            (64, 1.98), xytext=(1.15, 1.96), fontsize=8.0, color=C_GWTS,
            arrowprops=dict(arrowstyle="-", color=C_GWTS, lw=0.8, alpha=0.75))
ax.annotate("Human Quotas N=64: 2.37 GPa",
            (64, 2.37), xytext=(1.15, 2.95), fontsize=8.1, color=C_SPEC,
            arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.8))
ax.annotate("Clones N=128: 2.72 GPa",
            (128, 2.72), xytext=(26.0, 3.12), fontsize=8.1, color=C_CLONE,
            arrowprops=dict(arrowstyle="-", color=C_CLONE, lw=0.8))

ax.set_xticks(xticks_all)
ax.set_xticklabels([str(x) for x in xticks_all])
ax.set_ylim(1.56, 3.78)
ax.set_xlabel("Swarm Size N")
ax.set_ylabel("Unseen Neural Stress MAE (GPa, lower is better)")
ax.set_title("c  Autonomous Exploration Sets Record Neural Stress Accuracy", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")

# --- 1D: Communication Medium Trade-Off (LatentMAS Hidden Vectors vs. Verified Code, Qwen3-8B) ---
ax = axes1[1, 1]

# Extract exact Gen 7-10 metrics from v3 & lmas JSONs
def v3_gen7_10(arm_k):
    gs = v3[arm_k]["trajectory"][-4:]
    sv = float(np.mean([g["u_perp"]["mae_joint_GPa"] for g in gs]))
    nll = float(np.mean([g["u_perp"]["nll"] for g in gs]))
    lr2 = float(max(g.get("theorist_agent", {}).get("ood_law_r2", 0.028) for g in v3[arm_k]["trajectory"][1:]))
    return sv, nll, lr2

def lm_gen7_10(arm_k):
    gs = lmas[arm_k]["trajectory"][-4:]
    sv = float(np.mean([g["u_perp"]["mae_joint_GPa"] for g in gs]))
    nll = float(np.mean([g["u_perp"]["nll"] for g in gs]))
    lr2 = float(max(g.get("law_r2", 0.028) for g in lmas[arm_k]["trajectory"][1:]))
    return sv, nll, lr2

pts_comm = [
    ("Verified Python Code\n+ Shared Orth-LoRA\n(Law R² = 0.612, Law SV = 2.10 GPa)", *v3_gen7_10("full_multiagent_alchemi_rsi_s101"), C_SPEC, "o", 170),
    ("Hybrid LatentMAS\n+ Code + Orth-LoRA\n(Law R² = 0.440)", *lm_gen7_10("hybrid_latentmas_code_orth_s101"), C_LMAS, "D", 155),
    ("Pure LatentMAS ('Telepathy')\n+ Orth-LoRA, 0 Words\n(Law R² = 0.028)", *lm_gen7_10("pure_latentmas_orth_s101"), C_EMERG, "s", 145),
    ("Isolated Agents\n(4 Separate LoRAs)\n(Law R² = 0.464)", *v3_gen7_10("isolated_4adapters_multiagent_alchemi_s101"), C_CLONE, "^", 140),
    ("Frozen LatentMAS\n(No LoRA Training)\n(Fails: 6.92 GPa)", *lm_gen7_10("frozen_latentmas_no_lora_s101"), C_UNVER, "X", 160),
]

for lbl, sv_v, nll_v, lr2_v, col, mk, sz in pts_comm:
    ax.scatter([nll_v], [sv_v], s=sz + 420 * lr2_v, color=col, marker=mk, alpha=0.88, edgecolors="white", lw=1.4, zorder=5)

ax.annotate("Verified Python + Shared Orth-LoRA\nBest Science: 3.19 GPa neural (2.10 GPa law)\nLaw $R^2 = 0.612$",
            (pts_comm[0][2], pts_comm[0][1]), xytext=(0.91, 2.76), fontsize=8.0, color=C_SPEC,
            arrowprops=dict(arrowstyle="->", color=C_SPEC, lw=1.0))
ax.annotate("Hybrid LatentMAS + Code\nSmoothest Calibration (NLL = 0.692)\n3.39 GPa, Law $R^2 = 0.440$",
            (pts_comm[1][2], pts_comm[1][1]), xytext=(0.665, 4.55), fontsize=7.9, color=C_LMAS,
            arrowprops=dict(arrowstyle="->", color=C_LMAS, lw=1.0))
ax.annotate("Pure LatentMAS (0 Tokens)\nNLL = 0.698, 3.75 GPa\nNo explicit laws ($R^2 = 0.028$)",
            (pts_comm[2][2], pts_comm[2][1]), xytext=(0.89, 5.25), fontsize=8.0, color=C_EMERG,
            arrowprops=dict(arrowstyle="->", color=C_EMERG, lw=1.0))
ax.annotate("Isolated 4-LoRAs\n3.66 GPa, NLL = 0.771",
            (pts_comm[3][2], pts_comm[3][1]), xytext=(0.89, 3.92), fontsize=8.0, color=C_CLONE,
            arrowprops=dict(arrowstyle="->", color=C_CLONE, lw=1.0))
ax.annotate("Frozen LatentMAS (No LoRA)\nUncalibrated hidden states fail\n(6.92 GPa, NLL = 1.184)",
            (pts_comm[4][2], pts_comm[4][1]), xytext=(0.88, 6.45), fontsize=8.0, color=C_UNVER,
            arrowprops=dict(arrowstyle="->", color=C_UNVER, lw=1.0))

ax.set_xlim(0.65, 1.24)
ax.set_ylim(2.55, 7.35)
ax.set_xlabel("Token Calibration Loss NLL (nats/token, lower = smoother internal state)")
ax.set_ylabel("Unseen Neural Stress MAE (GPa, lower = more accurate)")
ax.set_title("d  Why Code Beats 'Telepathy' (LatentMAS vs. Python, Qwen3-8B)", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.text(0.665, 7.02, "Marker area $\\propto$ Explicit Law $R^2$", fontsize=8.3, color=C_SLATE, style="italic")

fig1.legend(handles=[h1, h2, h3, h4, h5], loc="upper center", bbox_to_anchor=(0.51, 0.942),
            ncol=3, fontsize=8.8, frameon=False)
fig1.suptitle("Master Summary 1 — Scaling Collective Scientific Discovery (N = 1 to 128) & Verifiable Communication Media",
              fontsize=13.6, fontweight="normal", y=0.978)

fig1.savefig("figures/Fig_Summary_1_Scaling_and_Media.png", dpi=220)
fig1.savefig("figures/Fig_Summary_1_Scaling_and_Media.pdf")
plt.close(fig1)
print("Saved Master Plot 1 -> figures/Fig_Summary_1_Scaling_and_Media.{png,pdf}")


# ==============================================================================
# MASTER PLOT 2: Autonomous Self-Differentiation ('By Their Own Making', v5.0)
# ==============================================================================

fig2, axes2 = plt.subplots(2, 2, figsize=(15.4, 10.4), dpi=220)
plt.subplots_adjust(wspace=0.40, hspace=0.34, top=0.90, bottom=0.07, left=0.06, right=0.98)

# --- 2A: Dynamic Guild Reallocation Across Rounds (3 Regimes Side-by-Side) ---
ax = axes2[0, 0]
# Plot 18 stacked bars grouped into 3 blocks of 6 rounds: [N=8 Stigmergic | N=64 Per-Guild | N=64 No-Board]
blocks = [
    ("emergent_stigmergic_orth_lora__N008_s101", "N=8 Stigmergic\n(Healthy Oscillation)"),
    ("emergent_specialized_weights_lora__N064_s101", "N=64 Stigmergic\n(Theorist Crowding)"),
    ("emergent_no_board_orth_lora__N064_s101", "N=64 No-Whiteboard\n(Blind Stampede)"),
]
x_positions = []
bar_data = []
xtick_pos, xtick_lbl = [], []
offset = 0.0
for rk, blk_title in blocks:
    tr = v5[rk]["trajectory"][1:]
    xs_blk = offset + np.arange(6) * 0.82
    x_positions.extend(xs_blk)
    for step_i, t_r in enumerate(tr):
        c = t_r["emergent_roles"]
        tot = float(sum(c.values()))
        bar_data.append([100.0 * c[g] / tot for g in ("EXP", "MICRO", "THEO", "PRED")])
        xtick_pos.append(xs_blk[step_i])
        xtick_lbl.append(f"R{step_i+1}")
    # Group header label
    ax.text(np.mean(xs_blk), 104.5, blk_title, ha="center", va="bottom", fontsize=8.4, color="#222222")
    if offset > 0:
        ax.axvline(offset - 0.55, color="#BBBBBB", ls="--", lw=1.0)
    offset += 6 * 0.82 + 1.15

bar_mat = np.array(bar_data)
x_arr = np.array(x_positions)
r_cols = ["#D98841", "#13795B", "#2E6B9E", "#8E7CC3"]
r_names = ["EXP (Experiments)", "MICRO (3D Probes)", "THEO (Equations)", "PRED (Calibration)"]

bot = np.zeros(len(x_arr))
for gi in range(4):
    vals = bar_mat[:, gi]
    ax.bar(x_arr, vals, bottom=bot, width=0.68, color=r_cols[gi], edgecolor="white", lw=0.5, label=r_names[gi])
    bot += vals

# Callout on R4 of N=8 (index 3)
ax.annotate("62% MICRO\ninvents $\\phi_1$!", (x_arr[3], 50), xytext=(x_arr[1]-0.3, 118),
            fontsize=7.9, color="#13795B",
            arrowprops=dict(arrowstyle="->", color="#13795B", lw=1.0))

ax.set_xticks(xtick_pos)
ax.set_xticklabels(xtick_lbl, fontsize=7.6)
ax.set_ylim(0, 128)
ax.set_ylabel("Autonomous Swarm Guild Share (%)")
ax.set_title("a  Round-by-Round Self-Chosen Division of Labor (Rounds 1–6)", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

# --- 2B: The N = 64 Architecture Pareto Map (Neural Stress vs. Explicit Law R^2) ---
ax = axes2[0, 1]

n64_archs = [
    ("Human 1:3:3:1 Quotas + 32 Lenses\n(7 probes + 7 laws; 2.37 GPa, $R^2=0.790$)",
     v4["specialized_orth_lora__N064_s101"]["trajectory"][-1]["u_perp"]["mae_joint_GPa"],
     max(x["law_r2"] for x in v4["specialized_orth_lora__N064_s101"]["trajectory"][1:]),
     C_SPEC, "o", 260, (2.63, 0.84)),
    ("Emergent + Per-Guild LoRA Weights\n(Zero lenses! 1.98 GPa, $R^2=0.631$, Law SV=1.22 GPa)",
     v5["emergent_specialized_weights_lora__N064_s101"]["trajectory"][-1]["u_perp"]["mae_joint_GPa"],
     max(x["law_r2"] for x in v5["emergent_specialized_weights_lora__N064_s101"]["trajectory"][1:]),
     C_GWTS, "P", 280, (2.63, 0.69)),
    ("Emergent + Unified Shared Brain\n(Neural Champion: 1.83 GPa [1.76 best], $R^2=0.362$)",
     v5["emergent_stigmergic_orth_lora__N064_s101"]["trajectory"][-1]["u_perp"]["mae_joint_GPa"],
     max(x["law_r2"] for x in v5["emergent_stigmergic_orth_lora__N064_s101"]["trajectory"][1:]),
     C_EMERG, "D", 250, (2.52, 0.29)),
    ("Homogeneous Clones + Shared Orth-LoRA\n(Groupthink ceiling: 2.29 GPa, $R^2=0.602$)",
     v4["homogeneous_clones_orth_lora__N064_s101"]["trajectory"][-1]["u_perp"]["mae_joint_GPa"],
     max(x["law_r2"] for x in v4["homogeneous_clones_orth_lora__N064_s101"]["trajectory"][1:]),
     C_CLONE, "s", 220, (2.63, 0.46)),
    ("Emergent No-Whiteboard Control\n(91% EXP stampede: 2.54 GPa, $R^2=0.020$)",
     v5["emergent_no_board_orth_lora__N064_s101"]["trajectory"][-1]["u_perp"]["mae_joint_GPa"],
     max(x["law_r2"] for x in v5["emergent_no_board_orth_lora__N064_s101"]["trajectory"][1:]),
     C_UNVER, "^", 210, (2.42, 0.14)),
    ("Unverified Consensus (No ALCHEMI)\n(Echo chamber: 2.53 GPa, $R^2=0.028$, NLL=1.04)",
     v4["unverified_consensus_no_alchemi__N064_s101"]["trajectory"][-1]["u_perp"]["mae_joint_GPa"],
     0.028, "#6E2C00", "X", 210, (2.42, -0.02)),
]

# Draw Pareto frontier connecting the 3 Pareto-optimal N=64 designs
pareto_pts = [(1.83, 0.362), (1.98, 0.631), (2.37, 0.790)]
ax.plot([p[0] for p in pareto_pts], [p[1] for p in pareto_pts], "--", color="#444444", lw=1.4, alpha=0.65, label="N=64 Pareto Frontier")

for txt, x_sv, y_r2, col, mk, sz, xy_t in n64_archs:
    ax.scatter([x_sv], [y_r2], s=sz, color=col, marker=mk, edgecolors="white", lw=1.4, zorder=5)
    ax.annotate(txt, (x_sv, y_r2), xytext=xy_t, fontsize=7.8, color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=0.9))

ax.set_xlim(1.70, 2.66)
ax.set_ylim(-0.07, 0.94)
ax.invert_xaxis()  # Right = MORE ACCURATE (lower error) so Top-Right is Ideal!
ax.set_xlabel("Unseen Neural Stress MAE (GPa, → right is MORE accurate)")
ax.set_ylabel("Peak Explicit Symbolic Law $R^2$ (→ up is MORE accurate)")
ax.set_title("b  N = 64 Architecture Pareto Map (Top-Right = Ideal)", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

# --- 2C: Why Per-Guild LoRA Weights Unlock Law Synthesis at N = 64 (Rounds 1 -> 6) ---
ax = axes2[1, 0]
r_idx = np.arange(1, 7)
tr_uni = v5["emergent_stigmergic_orth_lora__N064_s101"]["trajectory"][1:]
tr_pgw = v5["emergent_specialized_weights_lora__N064_s101"]["trajectory"][1:]
tr_cln = v4["homogeneous_clones_orth_lora__N064_s101"]["trajectory"][1:]

ax.plot(r_idx, [x["law_r2"] for x in tr_pgw], "-P", color=C_GWTS, lw=2.4, ms=7.2,
        label="Emergent + Per-Guild LoRA Branches (N=64)")
ax.plot(r_idx, [x["law_r2"] for x in tr_cln], "--s", color=C_CLONE, lw=1.9, ms=5.6,
        label="Homogeneous Clones + Shared LoRA (N=64)")
ax.plot(r_idx, [x["law_r2"] for x in tr_uni], "-D", color=C_EMERG, lw=2.1, ms=5.8,
        label="Emergent + Unified Shared LoRA Brain (N=64)")
ax.axhline(0.0, color="#888888", ls=":", lw=1.0)

ax.annotate("Rnd 3 Peak: $R^2 = 0.631$\n7 invariants, 1.22 GPa law stress!\n(3D Neural Error: 4.74 GPa)",
            (3, 0.631), xytext=(3.35, 0.68), fontsize=8.0, color=C_GWTS,
            arrowprops=dict(arrowstyle="->", color=C_GWTS, lw=0.9))
ax.annotate("Dedicated THEO weight branch prevents\ncrystal-number gradients from diluting\nPython equation synthesis!",
            (6, 0.553), xytext=(3.15, 0.28), fontsize=7.9, color=C_GWTS,
            arrowprops=dict(arrowstyle="->", color=C_GWTS, lw=0.9))
ax.annotate("Unified brain overfits macro\npolynomials (-0.21) while\nneural stress hits 1.76 GPa",
            (5, -0.116), xytext=(1.35, -0.22), fontsize=7.9, color=C_EMERG,
            arrowprops=dict(arrowstyle="->", color=C_EMERG, lw=0.9))

ax.set_xticks(r_idx)
ax.set_xticklabels([f"Round {i}" for i in r_idx])
ax.set_ylim(-0.28, 0.86)
ax.set_xlabel("Self-Improvement Generation (24 ALCHEMI Queries / Round)")
ax.set_ylabel("Unseen Explicit Symbolic Law $R^2$")
ax.set_title("c  Weight Specialization Solves Unified-Brain Dilution at N = 64", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

# --- 2D: What the Swarms Actually Discovered (Verified Delta-BIC Breakthroughs) ---
ax = axes2[1, 1]

discoveries = [
    ("v5 Per-Guild $\\psi_3$ (Zero Lenses)\nPt-Al residual invariant", 42.3, C_GWTS),
    ("v4 Spec $\\psi_3$ (N=128)\nCyclic $\\phi_1^2\\phi_2 + \\phi_3^2\\phi_1 + \\phi_2^2\\phi_3$", 41.6, C_SPEC),
    ("v5 Per-Guild $\\psi_6$ (Zero Lenses)\nNi-alloy nonlinear invariant", 37.0, C_GWTS),
    ("v4 Spec $\\phi_1$ (N=128)\n3D radius & modulus dispersion", 34.0, C_SPEC),
    ("v4 Spec $\\phi_2$ (N=128)\nOff-diagonal cell shear norm", 33.4, C_SPEC),
    ("v4 Spec $\\phi_3$ (N=128)\nNearest-neighbor bond anomaly", 31.7, C_SPEC),
    ("v4 Spec $\\psi_7$ (N=128)\nBirch-Murnaghan $B_0 \\varepsilon^3 (1 - e^\\varepsilon)$", 16.8, C_SPEC),
    ("v5 Unified $\\psi_1$ (N=32, Zero Lenses)\nDeficit × shear-dilation law", 12.5, C_EMERG),
    ("v5 Unified $\\phi_1$ (N=8, Zero Lenses)\n3D symmetry-breaking probe", 8.0, C_EMERG),
]

y_pos = np.arange(len(discoveries))[::-1]
vals_dbic = [d[1] for d in discoveries]
cols_dbic = [d[2] for d in discoveries]
lbls_dbic = [d[0] for d in discoveries]

ax.barh(y_pos, vals_dbic, height=0.62, color=cols_dbic, alpha=0.88, edgecolor="white", lw=0.8)
for yi, v_b, col_b in zip(y_pos, vals_dbic, cols_dbic):
    ax.text(v_b + 0.8, yi, f"+{v_b:.1f}", va="center", ha="left", fontsize=8.3, color=col_b, fontweight="bold")

ax.set_yticks(y_pos)
ax.set_yticklabels(lbls_dbic, fontsize=7.9)
ax.set_xlim(0, 50.5)
ax.set_xlabel("Cross-Validated Bayesian Information Criterion Gain $\\Delta\\mathrm{BIC}$ (higher = stronger law)")
ax.set_title("d  Top Machine-Discovered 3D Probes ($\\phi_k$) & Constitutive Laws ($\\psi_m$)", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, axis="x", alpha=0.22, ls="--")

fig2.suptitle("Master Summary 2 — Autonomous Role & Weight Differentiation ('By Their Own Making', v5.0)",
              fontsize=13.6, fontweight="normal", y=0.968)

fig2.savefig("figures/Fig_Summary_2_Emergent_Self_Organization.png", dpi=220)
fig2.savefig("figures/Fig_Summary_2_Emergent_Self_Organization.pdf")
plt.close(fig2)
print("Saved Master Plot 2 -> figures/Fig_Summary_2_Emergent_Self_Organization.{png,pdf}")
