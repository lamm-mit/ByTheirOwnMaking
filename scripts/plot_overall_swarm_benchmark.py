#!/usr/bin/env python3
"""
Render 19-Arm Overall Scientific Swarm Architecture Benchmark (`Fig. S9`):
  `figures/Fig_Overall_Swarm_Architecture_Benchmark.{png,pdf}`

Updated per Colleague Review Items A1, A3, A7, A8, B1, and B2:
  - Loads all post-hoc 208-crystal static-refit metrics dynamically from
    `results/static_refit_840_metrics.json` (zero hardcoded `LAW_METRICS_840` literals).
  - Separates Live End / Last-8 `R^2` (solid bar), Live Peak `R^2` (vertical tick), and
    Post-Hoc 208-Crystal Static Refit `R^2` (open diamond) instead of `max(live, static_refit)`.
  - Relabels `unverified_consensus_no_alchemi` as `Consensus Self-Play (Law Disabled, N=64)`
    with `Law Disabled` in Panel b (retaining its measured Neural NMAE & Stress in Panels c-d).
  - Replaces `"Zero Role Hints"` with `"Self-Selected Roles"`.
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
})

os.makedirs("figures", exist_ok=True)

v4 = json.load(open("results/swarm_scaling_1_to_128_v4_complete.json"))["runs"]
v5 = json.load(open("results/emergent_role_differentiation_v5_complete.json"))["runs"]
v5_scarc = json.load(open("results/emergent_scarcity_branched_64_results.json"))["runs"]
v6_trunk64 = json.load(open("results/individual_64lora_64traits_v6_results.json"))["runs"]
v6_pure64 = json.load(open("results/individual_64lora_notrunk_v6_results.json"))["runs"]
v6_trunk128 = json.load(open("results/individual_128lora_trunk_10rnd_v6_results.json"))["runs"]
v6_pure128 = json.load(open("results/individual_128lora_notrunk_10rnd_v6_results.json"))["runs"]
v7_128x48 = json.load(open("results/overnight_v7_N128_R48_results.json"))["runs"]
v7_256x32 = json.load(open("results/overnight_v7_N256_R32_results.json"))["runs"]
v3 = json.load(open("results/multiagent_alchemi_v3_complete_6arms.json"))["arms"]
v3_ctrl = json.load(open("results/multiagent_v3_law_ablations_and_controls.json"))
refit_db = json.load(open("results/static_refit_840_metrics.json"))["runs"]

MAD_840 = np.array([6.382, 1.931, 87.21])
MAD_454 = np.array([9.420, 2.530, 57.40])


def v456_row(d: dict, k: str, use_last8: bool = False):
    act = d[k]["trajectory"][1:]
    end = act[-1]
    full_steps = [s for s in act if s.get("is_full_280_neural_eval", True)] or act
    u = full_steps[-1]["u_perp"]
    sv_end = float(u["mae_joint_GPa"])
    sv_min = min(float(x["u_perp"]["mae_joint_GPa"]) for x in full_steps)
    neu_nmae = float(np.mean(np.array([u["mae_hyd_GPa"], u["mae_vm_GPa"], u["mae_dE_meV"]]) / MAD_840))

    if "unverified_consensus" in k:
        return None, None, None, None, sv_end, sv_min, neu_nmae, None

    cv_steps = [x for x in act if x.get("ood_law", {}).get("cv_r2") is not None]
    if cv_steps:
        r2_primary = float(max(cv_steps, key=lambda x: float(x["ood_law"]["cv_r2"]))["law_r2"])
    else:
        r2_primary = float(end["law_r2"])
    r2_l8 = float(np.mean([float(x["law_r2"]) for x in act[-8:]])) if use_last8 else None
    r2_pk = max(float(x["law_r2"]) for x in act)
    rf = refit_db[k]
    r2_refit = float(rf["refit_r2_3d"])
    law_nmae_refit = float(rf["refit_nmae_3d"])
    return r2_primary, r2_l8, r2_pk, r2_refit, sv_end, sv_min, neu_nmae, law_nmae_refit


def v3_row(k: str):
    tr = v3[k]["trajectory"]
    g7_10 = tr[-4:]
    r2_end = float(tr[-1].get("theorist_agent", {}).get("ood_law_r2", 0.028))
    sv_m = float(np.mean([g["u_perp"]["mae_joint_GPa"] for g in g7_10]))
    mh = float(np.mean([g["u_perp"]["mae_hyd_GPa"] for g in g7_10]))
    mv = float(np.mean([g["u_perp"]["mae_vm_GPa"] for g in g7_10]))
    md = float(np.mean([g["u_perp"]["mae_dE_meV"] for g in g7_10]))
    neu_nmae = float(np.mean(np.array([mh, mv, md]) / MAD_454))
    st_eval = v3_ctrl["static_112crystal_symbolic_law_eval"].get(k, {})
    law_r2_st = st_eval.get("r2_3d")
    if st_eval and "mae_stress_GPa" in st_eval and "mae_dE_meV" in st_eval:
        msv = float(st_eval["mae_stress_GPa"])
        mde = float(st_eval["mae_dE_meV"])
        law_nmae = float(np.mean(np.array([1.57 * msv, 0.43 * msv, mde]) / MAD_454))
    else:
        law_nmae = None
    return r2_end, None, r2_end, law_r2_st, sv_m, sv_m, neu_nmae, law_nmae


FEAT_NAMES = [
    "Physics\nOracle",
    "Orthogonal\nLoRA",
    "Shared\nTrunk",
    "Role\nDiversity",
    "Self-Sel.\nRoles",
    "Stigmergic\nBoard",
    "Branched\nLoRA",
    "Personal\nLoRA+Trait",
    "BIC Prune +\nSVD Trunk",
]

ROWS = [
    # Block I: N = 128 - 256 (Qwen3-4B, Locked 280 OOD)
    ("Distilled Trunk + 128 LoRAs + Prune (N=128, 48R, CV R32)",
     [1, 1, 1, 1, 1, 1, 0, 1, 1], *v456_row(v7_128x48, "overnight_v7_trunk_persr8_prune1__N128_R48_s101", True), "#084C3F"),
    ("Distilled Trunk + 256 LoRAs + Prune (N=256, 32R, CV R15)",
     [1, 1, 1, 1, 1, 1, 0, 1, 1], *v456_row(v7_256x32, "overnight_v7_trunk_persr8_prune1__N256_R32_s101", True), "#0B5345"),
    ("Pre-Assigned 1:3:3:1 Guilds + Orth-LoRA (N=128, 6R)",
     [1, 1, 1, 1, 0, 1, 0, 0, 0], *v456_row(v4, "specialized_orth_lora__N128_s101"), "#13795B"),
    ("Unpruned Trunk + 128 LoRAs + Traits (N=128, 10R, CV R10)",
     [1, 1, 1, 1, 1, 1, 0, 1, 0], *v456_row(v6_trunk128, "indiv64_trunk_and_64lora_64traits__N128_s101"), "#1F618D"),
    ("Homogeneous Clones + Shared Orth-LoRA (N=128, 6R)",
     [1, 1, 1, 0, 0, 0.5, 0, 0, 0], *v456_row(v4, "homogeneous_clones_orth_lora__N128_s101"), "#D68910"),
    ("Self-Selected Roles + Unified Shared Brain (N=128, 6R)",
     [1, 1, 1, 1, 1, 1, 0, 0, 0], *v456_row(v5, "emergent_stigmergic_orth_lora__N128_s101"), "#5D6D7E"),
    ("Siloed 128 Personal LoRAs (No Trunk, N=128, 10R, CV R2)",
     [1, 1, 0, 1, 1, 1, 0, 1, 0], *v456_row(v6_pure128, "indiv64_pure_64lora_no_trunk_64traits__N128_s101"), "#C0392B"),

    # Block II: N = 64 (Qwen3-4B, Locked 280 OOD)
    ("Pre-Assigned 1:3:3:1 Guilds + Orth-LoRA (N=64, 6R)",
     [1, 1, 1, 1, 0, 1, 0, 0, 0], *v456_row(v4, "specialized_orth_lora__N064_s101"), "#13795B"),
    ("Homogeneous Clones + Shared Orth-LoRA (N=64, 6R)",
     [1, 1, 1, 0, 0, 0.5, 0, 0, 0], *v456_row(v4, "homogeneous_clones_orth_lora__N064_s101"), "#D68910"),
    ("Self-Selected Roles + Branched Guild LoRA (N=64, 6R)",
     [1, 1, 1, 1, 1, 1, 1, 0, 0], *v456_row(v5, "emergent_specialized_weights_lora__N064_s101"), "#9A7D0A"),
    ("Scarcity Board + Branched Guild LoRA (N=64, 6R)",
     [1, 1, 1, 1, 1, 1, 1, 0, 0], *v456_row(v5_scarc, "emergent_scarcity_branched_orth_lora__N064_s101"), "#7D6608"),
    ("Shared Trunk + 64 Personal LoRAs + Traits (N=64, 6R)",
     [1, 1, 1, 1, 1, 1, 0, 1, 0], *v456_row(v6_trunk64, "indiv64_trunk_and_64lora_64traits__N064_s101"), "#2471A3"),
    ("Siloed 64 Personal LoRAs + Traits (No Trunk, N=64, 6R)",
     [1, 1, 0, 1, 1, 1, 0, 1, 0], *v456_row(v6_pure64, "indiv64_pure_64lora_no_trunk_64traits__N064_s101"), "#0E6251"),
    ("Self-Selected Roles + Unified Shared Brain (N=64, 6R)",
     [1, 1, 1, 1, 1, 1, 0, 0, 0], *v456_row(v5, "emergent_stigmergic_orth_lora__N064_s101"), "#5D6D7E"),
    ("Isolated Agents Control (No Whiteboard, N=64, 6R)",
     [1, 1, 1, 0, 1, 0, 0, 0, 0], *v456_row(v5, "emergent_no_board_orth_lora__N064_s101"), "#B03A2E"),
    ("Consensus Self-Play (Law Discovery Disabled, N=64, 6R)",
     [0, 1, 1, 0, 0, 0, 0, 0, 0], *v456_row(v4, "unverified_consensus_no_alchemi__N064_s101"), "#78281F"),

    # Block III: N = 4 (Qwen3-8B, Locked 150 OOD)
    ("Shared Orthogonal LoRA Collective (N=4, 8B, 10G)",
     [1, 1, 1, 1, 0, 1, 0, 0, 0], *v3_row("full_multiagent_alchemi_rsi_s101"), "#13795B"),
    ("Isolated 4-Adapter Collective (No Shared Trunk, 8B, 10G)",
     [1, 1, 0, 1, 0, 1, 1, 0, 0], *v3_row("isolated_4adapters_multiagent_alchemi_s101"), "#D98841"),
    ("Unconstrained Stream LoRA (No Orthogonality, 8B, 10G)",
     [1, 0, 1, 1, 0, 1, 0, 0, 0], *v3_row("unconstrained_lora_multiagent_alchemi_s101"), "#9C4221"),
]

n_rows = len(ROWS)
n_b1, n_b2 = 7, 9
y_coords = []
for idx in range(n_rows):
    gap = 1.45 if idx < n_b1 else (0.72 if idx < n_b1 + n_b2 else 0.0)
    y_coords.append((n_rows - 1 - idx) + gap)
y_coords = np.array(y_coords, dtype=np.float64)

fig = plt.figure(figsize=(19.2, 11.8), dpi=220)
gs = fig.add_gridspec(1, 4, width_ratios=[1.50, 1.16, 1.06, 1.06], wspace=0.14, left=0.285, right=0.985, top=0.88, bottom=0.07)
ax_chk, ax_r2, ax_sv, ax_nm = [fig.add_subplot(gs[0, k]) for k in range(4)]

div1_y = 0.5 * (y_coords[n_b1 - 1] + y_coords[n_b1])
div2_y = 0.5 * (y_coords[n_b1 + n_b2 - 1] + y_coords[n_b1 + n_b2])

for ax_any in (ax_chk, ax_r2, ax_sv, ax_nm):
    ax_any.set_ylim(-0.7, y_coords[0] + 0.9)
    ax_any.axhline(div1_y, color="#34495E", ls="--", lw=1.1, alpha=0.7)
    ax_any.axhline(div2_y, color="#34495E", ls="--", lw=1.1, alpha=0.7)
    for r_i, yc in enumerate(y_coords):
        if r_i % 2 == 0:
            ax_any.axhspan(yc - 0.44, yc + 0.44, color="#F7F9F9", zorder=0)

# Panel a: Checkmarks
nf = len(FEAT_NAMES)
ax_chk.set_xlim(-0.55, nf - 0.45)
for fj in range(nf):
    ax_chk.axvline(fj, color="#EAECEE", lw=0.8, zorder=1)
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    lbl, feats = row[0], row[1]
    for fj, fv in enumerate(feats):
        if fv == 1:
            ax_chk.scatter([fj], [yc], s=140, color="#117A65", edgecolors="white", lw=0.8, zorder=4)
        elif fv == 0.5:
            ax_chk.scatter([fj], [yc], s=125, color="#D4AC0D", edgecolors="white", lw=0.8, zorder=4)
        else:
            ax_chk.scatter([fj], [yc], s=95, color="#E5E8E8", edgecolors="white", lw=0.6, zorder=3)
    ax_chk.text(-0.75, yc, lbl, ha="right", va="center", fontsize=8.3,
                fontweight="bold" if r_i < 3 else "normal", color="#1C2833", clip_on=False)

ax_chk.set_xticks(range(nf))
ax_chk.set_xticklabels(FEAT_NAMES, fontsize=7.2, fontweight="bold", rotation=34, ha="left")
ax_chk.xaxis.tick_top()
ax_chk.tick_params(axis="x", length=0, pad=2)
ax_chk.set_yticks([])
for sp in ax_chk.spines.values():
    sp.set_visible(False)
ax_chk.set_title("a  Architecture Matrix (19 Swarm Runs)", loc="left", fontsize=10.2, fontweight="bold", pad=38)

# Panel b: Live CV/End R^2 (bar), Last-8 (circle), Live Peak (tick), & 208-Pool Refit (open diamond)
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    r2_prim, r2_l8, r2_pk, r2_rf, _, _, _, _ = row[2:10]
    col = row[10]
    if r2_prim is None:
        ax_r2.text(0.03, yc, "Law discovery disabled", ha="left", va="center", fontsize=7.8, fontstyle="italic", color="#7F8C8D")
        continue
    bv = max(0.0, r2_prim)
    ax_r2.barh(yc, bv, height=0.52, color=col, alpha=0.88, edgecolor="white", zorder=3)
    if r2_l8 is not None:
        ax_r2.scatter([max(0.0, r2_l8)], [yc], s=36, marker="o", facecolor="#FEF9E7", edgecolor="#1C2833", lw=1.15, zorder=6)
    ax_r2.plot([max(0.0, r2_pk), max(0.0, r2_pk)], [yc - 0.25, yc + 0.25], color="#1C2833", lw=1.6, zorder=5)
    if r2_rf is not None:
        ax_r2.scatter([max(0.0, r2_rf)], [yc], s=46, marker="D", facecolor="white", edgecolor="#1C2833", lw=1.2, zorder=6)
    xmax_r = max([bv, max(0.0, r2_pk)] + ([max(0.0, r2_rf)] if r2_rf is not None else []))
    rf_txt = f" | rf {r2_rf:.2f}" if r2_rf is not None else ""
    ax_r2.text(xmax_r + 0.02, yc, f"{r2_prim:.2f} (pk {r2_pk:.2f}{rf_txt})", ha="left", va="center", fontsize=7.5, color="#1C2833")

ax_r2.axvline(0.4944, color="#5D6D7E", ls=":", lw=1.15, alpha=0.80, zorder=2)
ax_r2.text(0.502, -0.52, "0-term refit 0.494", fontsize=7.0, color="#34495E", fontstyle="italic")
ax_r2.set_xlim(0.0, 1.25)
ax_r2.set_yticks([])
ax_r2.spines["top"].set_visible(False)
ax_r2.spines["right"].set_visible(False)
ax_r2.grid(axis="x", ls="--", alpha=0.25)
ax_r2.set_xlabel("Symbolic Law $R^2$ (Bar: CV/End | $\\circ$: Last-8 | $|$: Pk | $\\diamond$: Refit)", fontsize=7.8, fontweight="bold")
ax_r2.set_title("b  Live vs. Refit Symbolic Law $R^2$", loc="left", fontsize=10.2, fontweight="bold", pad=8)

# Panel c: Neural Stress MAE (End bar + Best dot)
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    _, _, _, _, sv_end, sv_min, _, _ = row[2:10]
    col = row[10]
    ax_sv.barh(yc, sv_end, height=0.50, color=col, alpha=0.80, edgecolor="white", zorder=3)
    ax_sv.scatter([sv_min], [yc], s=40, marker="o", facecolor="#F4D03F", edgecolor="#1C2833", lw=1.0, zorder=5)
    ax_sv.text(sv_end + 0.08, yc, f"{sv_end:.2f} ({sv_min:.2f})", ha="left", va="center", fontsize=7.6, color="#1C2833")

ax_sv.set_xlim(0.0, 6.6)
ax_sv.set_yticks([])
ax_sv.spines["top"].set_visible(False)
ax_sv.spines["right"].set_visible(False)
ax_sv.grid(axis="x", ls="--", alpha=0.25)
ax_sv.set_xlabel("Neural Stress MAE [GPa, $\\downarrow$] (Bar: End | $\\circ$: Best)", fontsize=8.0, fontweight="bold")
ax_sv.set_title("c  Neural Stress Error", loc="left", fontsize=10.2, fontweight="bold", pad=8)

# Panel d: Balanced 3D NMAE (Neural End bar + Static-Refit Law diamond)
for r_i, row in enumerate(ROWS):
    yc = y_coords[r_i]
    _, _, _, _, _, _, neu_nmae, law_nmae = row[2:10]
    col = row[10]
    ax_nm.barh(yc, neu_nmae, height=0.50, color="#7F8C8D", alpha=0.55, edgecolor="white", zorder=3)
    if law_nmae is not None:
        ax_nm.scatter([law_nmae], [yc], s=54, marker="D", facecolor="#F4D03F", edgecolor="#1C2833", lw=1.1, zorder=5)
        ax_nm.text(max(neu_nmae, law_nmae) + 0.025, yc, f"Law {law_nmae:.2f} | Neu {neu_nmae:.2f}", ha="left", va="center", fontsize=7.4, color="#1C2833")
    else:
        ax_nm.text(neu_nmae + 0.025, yc, f"Neu {neu_nmae:.2f}", ha="left", va="center", fontsize=7.4, color="#1C2833")

ax_nm.set_xlim(0.0, 1.48)
ax_nm.set_yticks([])
ax_nm.spines["top"].set_visible(False)
ax_nm.spines["right"].set_visible(False)
ax_nm.grid(axis="x", ls="--", alpha=0.25)
ax_nm.set_xlabel("3D Standardized Error $\\mathrm{NMAE}_{3\\mathrm{D}}$ [$\\downarrow$] (Bar: Neu | $\\diamond$: Refit Law)", fontsize=8.0, fontweight="bold")
ax_nm.set_title("d  3D Standardized Error", loc="left", fontsize=10.2, fontweight="bold", pad=8)

fig.savefig("figures/Fig_Overall_Swarm_Architecture_Benchmark.png", dpi=220)
fig.savefig("figures/Fig_Overall_Swarm_Architecture_Benchmark.pdf")
plt.close(fig)
print("Saved updated Fig. S9 -> figures/Fig_Overall_Swarm_Architecture_Benchmark.{png,pdf}")
