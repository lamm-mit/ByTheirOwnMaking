#!/usr/bin/env python3
"""
Render Master Summary 3: Direct Visualization of Individual & Collective Agent Traits
Evolving Over Iterations (Rounds 0/1 -> 6) from saved v4.0 and v5.0 JSON trajectories.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import json
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10.4,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
})

v4 = json.load(open("results/swarm_scaling_1_to_128_v4_complete.json"))["runs"]
v5 = json.load(open("results/emergent_role_differentiation_v5_complete.json"))["runs"]
os.makedirs("figures", exist_ok=True)

ROLE_COLORS = {
    "EXP":   "#D98841",  # Warm Ochre-Terracotta
    "MICRO": "#13795B",  # Deep Emerald
    "THEO":  "#2E6B9E",  # Sapphire Slate
    "PRED":  "#7D6BA8",  # Muted Amethyst
}

def short_trait_tag(role: str, charter: str, is_win_phi1: bool = False) -> str:
    c = charter.lower()
    if is_win_phi1:
        return "WIN $\\phi_1$!\n3D Symm"
    if role == "MICRO":
        if "symmetry" in c:
            return "3D\nSymm"
        if "dist_mat" in c or "r_cov" in c:
            return "dist +\nr_cov"
        if "bcc" in c:
            return "FCC/BCC\nPos"
        return "3D Pos\n/ Cell"
    if role == "THEO":
        if "mixing" in c or "de_relax" in c:
            return "Mix dE\nLaw"
        if "stability" in c or ("net_deficit" in c and "eps_vol" not in c):
            return "Deficit\n× B0"
        if "phi_k" in c:
            return "Coupled\n$\\phi_k$"
        return "B0·eps\n·gam"
    if role == "PRED":
        return "3D\nCalib"
    # EXP
    if "rh" in c or "pd" in c or "ni" in c or "ag" in c or "pt" in c:
        return "Alloy\nTarget"
    if "slip" in c or "vac" in c:
        return "Vac +\nSlip"
    if "shear" in c:
        return "Shear\nStrain"
    return "High-Err\nExp"


fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.7), dpi=220)
plt.subplots_adjust(wspace=0.27, hspace=0.34, top=0.905, bottom=0.065, left=0.095, right=0.98)

# ==============================================================================
# Panel A: Individual Agent Phenotype Matrix Over Iterations (Agent 0..7 x Rnd 1..6)
# ==============================================================================
ax = axes[0, 0]
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_visible(False)

stig_tr = v5["emergent_stigmergic_orth_lora__N008_s101"]["trajectory"][1:]
nobd_tr = v5["emergent_no_board_orth_lora__N016_s101"]["trajectory"][1:]

# Left 6 columns: Stigmergic N=8 (Agents 0..7); Right 6 columns: Blind No-Board (Agents 0..7)
col_gap = 0.85
for side_idx, (tr_src, is_stig) in enumerate([(stig_tr, True), (nobd_tr, False)]):
    x_off = 0.0 if side_idx == 0 else (6.0 + col_gap)
    for r_i, t_step in enumerate(tr_src):
        entries = t_step["sample_charters"][:8]
        for a_i, ent in enumerate(entries):
            y_row = 7 - a_i  # Agent 0 at top
            x_col = x_off + r_i
            role = ent["role"]
            rep = bool(ent["repelled_retry"])
            is_win = (is_stig and r_i == 3 and a_i == 3)
            tag = short_trait_tag(role, ent["charter"], is_win_phi1=is_win)
            if rep and not is_win:
                parts_t = tag.split("\n", 1)
                tag = "• " + parts_t[0] + ("\n" + parts_t[1] if len(parts_t) > 1 else "")

            box = FancyBboxPatch(
                (x_col + 0.05, y_row + 0.07), 0.90, 0.86,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                facecolor=ROLE_COLORS[role],
                edgecolor="#FFD700" if is_win else "white",
                linewidth=2.0 if is_win else 0.7,
            )
            ax.add_patch(box)
            ax.text(
                x_col + 0.50, y_row + 0.50, tag,
                ha="center", va="center", fontsize=5.8, linespacing=1.05,
                color="#FFF8DC" if is_win else "white",
                fontweight="bold" if is_win else "normal",
            )

# Headers & axis formatting for Panel A
ax.text(3.0, 8.28, "Stigmergic Self-Differentiation (N=8)\nDynamic Role Shifts + Niche Adaptation (•)",
        ha="center", va="bottom", fontsize=8.5, color="#1B4F72")
ax.text(6.0 + col_gap + 3.0, 8.28, "No-Whiteboard Control (First 8 Agents)\nMonoculture Collapse Into EXP",
        ha="center", va="bottom", fontsize=8.5, color="#9C4221")
ax.axvline(6.0 + 0.5 * col_gap, color="#BBBBBB", ls="--", lw=1.1, ymin=0.02, ymax=0.92)

xt_p = [i + 0.5 for i in range(6)] + [6.0 + col_gap + i + 0.5 for i in range(6)]
xt_l = [f"R{i+1}" for i in range(6)] * 2
ax.set_xticks(xt_p)
ax.set_xticklabels(xt_l, fontsize=8.2)
ax.set_yticks([7 - i + 0.5 for i in range(8)])
ax.set_yticklabels([f"Agent {i}" for i in range(8)], fontsize=8.3)
ax.tick_params(length=0)
ax.set_xlim(-0.05, 12.0 + col_gap + 0.05)
ax.set_ylim(-0.05, 9.25)

# Role color mini-legend inside top of Panel A
for idx_lg, (rk_l, rcol_l) in enumerate([("EXP", ROLE_COLORS["EXP"]), ("MICRO", ROLE_COLORS["MICRO"]),
                                         ("THEO", ROLE_COLORS["THEO"]), ("PRED", ROLE_COLORS["PRED"])]):
    ax.scatter([], [], color=rcol_l, marker="s", s=55, label=rk_l)
ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.02), ncol=4, fontsize=7.8, frameon=False, handletextpad=0.3, columnspacing=1.0)
ax.set_title("a  Individual Agent Phenotypes Over Iterations (Rounds 1–6)", loc="left", fontsize=11.3, fontweight="normal", pad=12)

# ==============================================================================
# Panel B: Evolution of Semantic Hypothesis Traits in Agent Charters (Rounds 1..6)
# ==============================================================================
ax = axes[0, 1]
rounds = np.arange(1, 7)

trait_defs = [
    ("Specific Chemistry (Pt, Ni, Al, BCC)", r"\b(pt|ni|al|pd|cu|au|ag|rh|mo|ta|nb|bcc)\b", "#8C6D1F", "-o"),
    ("Residual Anomaly Focus (d_hyd, worst)", r"\b(d_hyd|d_vm|d_de|de_relax|residual\w*|fail\w*|worst|highest)\b", "#1B4F72", "-D"),
    ("3D Geometry & Probes (pos, dist, $\\phi_k$)", r"\b(pos|dist_mat|cell|r_cov|b0_atom|g0_atom|symmetry|geometric|phi_\w*)\b", "#13795B", "-s"),
    ("Elastic & Strain Coupling (B0, G0, $\\gamma$)", r"\b(b0_mix|g0_mix|eps_vol|gamma_oct)\b", "#4D9B82", "-^"),
]

pgw_tr = v5["emergent_specialized_weights_lora__N064_s101"]["trajectory"][1:]
nb64_tr = v5["emergent_no_board_orth_lora__N064_s101"]["trajectory"][1:]

for lbl_t, rgx_t, col_t, sty_t in trait_defs:
    y_stig = [100.0 * sum(1 for e in t["sample_charters"] if re.search(rgx_t, e["charter"].lower())) / len(t["sample_charters"]) for t in pgw_tr]
    ax.plot(rounds, y_stig, sty_t, color=col_t, lw=2.2, ms=5.8, label=f"Stigmergic: {lbl_t}")

# Contrast against No-Board trait extinction (dashed crimson lines for 3D Geometry & Residual Focus)
for lbl_nb, rgx_nb, ls_nb in [
    ("No-Board: Residual Anomaly Focus (88% → 0%!)", r"\b(d_hyd|d_vm|d_de|de_relax|residual\w*|fail\w*|worst|highest)\b", "--v"),
    ("No-Board: 3D Geometry & Probes (19% → 0%!)", r"\b(pos|dist_mat|cell|r_cov|b0_atom|g0_atom|symmetry|geometric|phi_\w*)\b", ":x"),
]:
    y_nb = [100.0 * sum(1 for e in t["sample_charters"] if re.search(rgx_nb, e["charter"].lower())) / len(t["sample_charters"]) for t in nb64_tr]
    ax.plot(rounds, y_nb, ls_nb, color="#9C4221", lw=1.9, ms=5.8, label=lbl_nb)

ax.annotate("Chemistry specificity surges 19% → 100%\nas agents cite failing Pt-Al & Ni alloys!",
            (3, 87.5), xytext=(1.02, 103), fontsize=7.9, color="#8C6D1F",
            arrowprops=dict(arrowstyle="->", color="#8C6D1F", lw=0.9))
ax.annotate("Without whiteboard, analytical\n& 3D traits go extinct (→ 0%)",
            (5, 0.0), xytext=(4.05, 16), fontsize=7.9, color="#9C4221",
            arrowprops=dict(arrowstyle="->", color="#9C4221", lw=0.9))

ax.set_xticks(rounds)
ax.set_xticklabels([f"Round {r}" for r in rounds])
ax.set_ylim(-5, 118)
ax.set_xlabel("Iteration (Self-Improvement Round)")
ax.set_ylabel("Agents Expressing Charter Trait (%)")
ax.set_title("b  Charter Trait Sharpening vs. Trait Extinction (N = 64)", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.43), fontsize=7.3, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

# ==============================================================================
# Panel C: Sharpening of 8 Physical Defect-Regime Competence Traits (Rounds 0..6)
# ==============================================================================
ax = axes[1, 0]

regime_order = [
    ("octa_crowdion", "Octa Crowdions"),
    ("dumbbell_interstitials", "Split Dumbbells"),
    ("planar_slip", "Planar Slip"),
    ("vac_assisted_slip", "Vacancy + Slip"),
    ("bcc_refractory_aniso", "BCC Anisotropy"),
    ("void_clusters", "4-Vacancy Voids"),
    ("hea_sro_order", "MPEA SRO Order"),
    ("hea_sro_cluster", "MPEA SRO Cluster"),
]

uni64_all = v5["emergent_stigmergic_orth_lora__N064_s101"]["trajectory"]  # Rnd 0..6
heat_mat = np.zeros((len(regime_order), 7))
for col_r, t_step in enumerate(uni64_all):
    rm = t_step["u_perp"]["regime_mae_GPa"]
    for row_k, (rk_name, _) in enumerate(regime_order):
        heat_mat[row_k, col_r] = rm[rk_name]

im = ax.imshow(heat_mat, aspect="auto", cmap="YlGnBu_r", vmin=0.75, vmax=6.3)
for i_r in range(heat_mat.shape[0]):
    for j_c in range(heat_mat.shape[1]):
        val = heat_mat[i_r, j_c]
        txt_c = "white" if val < 2.35 else "#1A1A1A"
        ax.text(j_c, i_r, f"{val:.2f}", ha="center", va="center", fontsize=7.9, color=txt_c,
                fontweight="bold" if j_c == 6 else "normal")

cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
cbar.set_label("Unseen Stress MAE (GPa, darker = mastered)", fontsize=8.5)
cbar.ax.tick_params(labelsize=8.0)

ax.set_xticks(np.arange(7))
ax.set_xticklabels(["Rnd 0\n(Prior)"] + [f"Rnd {i}" for i in range(1, 7)], fontsize=8.2)
ax.set_yticks(np.arange(len(regime_order)))
ax.set_yticklabels([lbl for _, lbl in regime_order], fontsize=8.5)
ax.set_xlabel("Iteration (Round 0 Prior → Round 6 Consolidated Brain)")
ax.set_title("c  Physical Competence Fingerprint Across 8 Regimes (N = 64)", loc="left", fontsize=11.3, fontweight="normal", pad=8)

# ==============================================================================
# Panel D: Epistemic Mode Divergence vs. Clone Convergence Over Iterations
# ==============================================================================
ax = axes[1, 1]
rounds = np.arange(1, 7)

curves_d = [
    ("Specialized N=64 (+2.2 modes; +14 probes/laws)", v4["specialized_orth_lora__N064_s101"]["trajectory"][1:], "#13795B", "-o"),
    ("Specialized N=16 (+2.5 modes; +5 probes/laws)", v4["specialized_orth_lora__N016_s101"]["trajectory"][1:], "#4D9B82", "-D"),
    ("Specialized N=32 (+1.9 modes; +5 probes/laws)", v4["specialized_orth_lora__N032_s101"]["trajectory"][1:], "#2E6B9E", "-^"),
    ("Clones N=16 (-2.2 modes lost to groupthink)", v4["homogeneous_clones_orth_lora__N016_s101"]["trajectory"][1:], "#E2834A", "--s"),
    ("Clones N=64 (-3.0 modes lost to groupthink)", v4["homogeneous_clones_orth_lora__N064_s101"]["trajectory"][1:], "#C85A17", "--v"),
    ("Clones N=128 (-5.6 modes lost to groupthink!)", v4["homogeneous_clones_orth_lora__N128_s101"]["trajectory"][1:], "#9C4221", "-.X"),
]

ax.axhline(0.0, color="#666666", ls=":", lw=1.2)
for lbl_d, tr_d, col_d, sty_d in curves_d:
    n0 = tr_d[0]["n_eff_total"]
    delta_neff = [x["n_eff_total"] - n0 for x in tr_d]
    ax.plot(rounds, delta_neff, sty_d, color=col_d, lw=2.1, ms=5.8, label=lbl_d)

# Annotate cumulative discovered coordinates (phi + psi) along Specialized N=64
sp64_tr = v4["specialized_orth_lora__N064_s101"]["trajectory"][1:]
for r_idx_pt in (0, 2, 5):
    n_disc = (sp64_tr[r_idx_pt]["basis_dim"] - 5) + sp64_tr[r_idx_pt]["n_invariants"]
    dy = sp64_tr[r_idx_pt]["n_eff_total"] - sp64_tr[0]["n_eff_total"]
    x_sh = 0.05 if r_idx_pt != 2 else 0.16
    y_sh = 0.48 if r_idx_pt != 2 else 0.36
    ax.annotate(f"{n_disc} traits", (r_idx_pt + 1, dy),
                xytext=(r_idx_pt + 1 + x_sh, dy + y_sh), fontsize=7.6, color="#13795B", fontweight="bold")

ax.text(1.03, 3.52, "↑ Agents Differentiate Further Over Time (Specialization)", fontsize=8.1, color="#13795B")
ax.text(2.85, -6.05, "↓ Agents Imitate Each Other Over Time (Clone Groupthink)", fontsize=8.1, color="#9C4221")

ax.set_xticks(rounds)
ax.set_xticklabels([f"Round {r}" for r in rounds])
ax.set_ylim(-6.45, 4.15)
ax.set_xlabel("Iteration (Self-Improvement Round)")
ax.set_ylabel("Change in Independent Modes $\\Delta N_{\\mathrm{eff}}(t) = N_{\\mathrm{eff}}(t) - N_{\\mathrm{eff}}(1)$")
ax.set_title("d  Trait Divergence vs. Clone Convergence Over Iterations", loc="left", fontsize=11.3, fontweight="normal", pad=8)
ax.grid(True, alpha=0.22, ls="--")
ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.13), fontsize=7.4, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

fig.suptitle("Master Summary 3 — Evolution of Individual & Collective Agent Traits Over Iterations (Rounds 0 → 6)",
             fontsize=13.6, fontweight="normal", y=0.968)

fig.savefig("figures/Fig_Summary_3_Agent_Traits_Over_Iterations.png", dpi=220)
fig.savefig("figures/Fig_Summary_3_Agent_Traits_Over_Iterations.pdf")
plt.close(fig)
print("Saved Master Plot 3 -> figures/Fig_Summary_3_Agent_Traits_Over_Iterations.{png,pdf}")
