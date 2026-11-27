"""
Generate clean, zero-overlap PDF and PNG figures for the Foundation-Model Scaling Study
(8M to 32.8B parameters):
  1. figures/Fig_foundation_scaling.pdf & .png (Main 2x2 regime-boundary figure)
  2. figures/Fig_S1_scaling_diagnostics.pdf & .png (SI 2x2 continuous scaling & verifier diagnostics)
  3. figures/Fig_S2_cross_modal_controls.pdf & .png (SI 2x2 48-pair heatmaps & retrieval controls)

Visual style rules:
  - Arial / Helvetica sans-serif, Computer Modern math symbols, Type 42 PDF fonts
  - Strictly NO bolded titles or labels (fontweight='normal' everywhere)
  - NO text callout boxes or arrows inside plots (all explanations live in captions)
  - Clean legends placed INSIDE open plot regions with zero overlap with curves/data
"""

from __future__ import annotations

import json
import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_discovery_regime")
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": "#B8C2BE",
    "axes.linewidth": 0.65,
})
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TEAL_MID, TINT, PANEL = "#13795B", "#4D9B82", "#DCE9E4", "#F2F4F3"
OA, OB, OC, OCe, GRID = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882", "#D7DDDA"
WARM = "#FBF0E7"


def _style_ax(ax, grid_axis: str = "both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.8, width=0.6, length=2.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.45, alpha=0.72, zorder=0)


def _inside_legend(ax, handles=None, labels=None, loc: str = "upper left", fs: float = 5.6, **kwargs):
    leg_kw = dict(
        loc=loc,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor=GRID,
        fontsize=fs,
        handlelength=1.8,
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.32,
    )
    leg_kw.update(kwargs)
    if handles is not None:
        return ax.legend(handles, labels, **leg_kw)
    return ax.legend(**leg_kw)


# ===========================================================================
# MAIN FIGURE: 4 Regime-Boundary Contrasts (Fig_foundation_scaling.pdf / .png)
# ===========================================================================

def plot_main_scaling_figure(res: dict, fig_dir: str, rev_ctrl: dict | None = None):
    llms = res["llm_ladder"]
    plms = res["plm_ladder"]
    base = res["baselines"]
    cm = res["cross_modal_matrix"]
    grid = cm["grid"]
    ctrl = cm["controls_vs_qwen3_32b"]

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.4), dpi=300)
    plt.subplots_adjust(left=0.08, right=0.935, top=0.94, bottom=0.085, wspace=0.40, hspace=0.36)

    q_params_b = np.array([m["params_m"] / 1000.0 for m in llms])
    q_labels = [m["label"] for m in llms]
    p_params_m = np.array([p["params_m"] for p in plms])
    p_ticks = [7.5, 34, 148, 333, 652, 2840, 6000]
    p_ticklabels = ["8M", "35M", "150M", "300M", "650M", "3B", "6B"]

    # ------------------------------------------------------------------
    # Panel (a): Two-Regime Token Compression Flip (Syntax vs. Proof Target)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    _style_ax(ax, grid_axis="both")

    def _tok_rel_drop(key: str):
        vals = np.array([m["nll"][key]["token_weighted_nll"] for m in llms])
        return (vals[0] - vals) / vals[0] * 100.0, vals

    pct_syn, raw_syn = _tok_rel_drop("syntactic")
    pct_sem, raw_sem = _tok_rel_drop("semantic")
    pct_sym, raw_sym = _tok_rel_drop("symbolic")
    pct_box, raw_box = _tok_rel_drop("boxed")

    ax.axvspan(0.50, 2.05, color=PANEL, alpha=0.85, zorder=0)
    ax.plot(q_params_b, pct_syn, "--o", color=SLATE, lw=1.35, ms=4.0, zorder=3,
            label=f"Syntax $H(X\\mid U)$ ({raw_syn[0]:.2f}$\\to${raw_syn[-1]:.2f} nats)")
    ax.plot(q_params_b, pct_sem, "-s", color=TEAL, lw=1.4, ms=4.0, zorder=4,
            label=f"Scientific $I(X;U)$ ({raw_sem[0]:.2f}$\\to${raw_sem[-1]:.2f} nats)")
    ax.plot(q_params_b, pct_sym, "-D", color=OA, lw=1.35, ms=3.8, zorder=4,
            label=f"Math symbols ({raw_sym[0]:.2f}$\\to${raw_sym[-1]:.2f} nats)")
    ax.plot(q_params_b, pct_box, "-^", color=OB, lw=1.55, ms=4.4, zorder=5,
            label=f"Proof boxed answer ({raw_box[0]:.2f}$\\to${raw_box[-1]:.2f} nats)")

    ax.set_xscale("log")
    ax.set_xticks(q_params_b)
    ax.set_xticklabels(q_labels, fontsize=6.6)
    ax.minorticks_off()
    ax.set_xlim(0.50, 39.0)
    ax.set_ylim(-3, 75)
    ax.set_xlabel("Language model parameters (Qwen3)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Token NLL compression vs. 0.6B (%)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("a  Regime flip from syntax saturation to answer compression", loc="left", fontsize=7.9, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper left", fs=5.5)

    # ------------------------------------------------------------------
    # Panel (b): Anti-Physical Shortcut to Sharp Causal Phase Transition
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    _style_ax(ax, grid_axis="both")

    # Use uniform exact constrained LogProb across all 6 Qwen3 scales (zero token-limit truncation confound)
    phys_all = np.array([m["constitutive_physics"]["logprob_constrained"]["accuracy"] * 100.0 for m in llms])
    phys_lo = np.array([m["constitutive_physics"]["logprob_constrained"]["ci95"][0] * 100.0 for m in llms])
    phys_hi = np.array([m["constitutive_physics"]["logprob_constrained"]["ci95"][1] * 100.0 for m in llms])
    p2_models = (rev_ctrl or {}).get("phase2_llm_controls", {}).get("per_model", {})
    if all(m["tag"] in p2_models for m in llms):
        phys_neu = np.array([
            p2_models[m["tag"]]["constitutive_3way_logprob"]["neutral"]["acc"] * 100.0 for m in llms
        ])
        sub_lbl = "Causal-invariance laws ($B=1$)"
    else:
        phys_neu = np.array([m["constitutive_physics"]["logprob_constrained"]["inverse_acc"] * 100.0 for m in llms])
        sub_lbl = "Non-direct physical laws ($B=1$)"
    dp_b1 = np.array([m["math500"]["deep_L4_L5"]["greedy_acc"] * 100.0 for m in llms])
    dp_b8 = np.array([m["math500"]["deep_L4_L5"]["verified_pass8"] * 100.0 for m in llms])

    ax.axhspan(0, 33.33, color=WARM, alpha=0.65, zorder=0)
    l_ch = ax.axhline(33.33, color=SLATE, ls=":", lw=0.9, zorder=1, label="Physics guessing floor (33.3%)")

    ax.errorbar(q_params_b, phys_all, yerr=[phys_all - phys_lo, phys_hi - phys_all],
                fmt="-D", color=INK, lw=1.45, ms=3.9, capsize=1.8, elinewidth=0.7, zorder=5,
                label="Constitutive physics all ($B=1$)")
    ax.plot(q_params_b, phys_neu, "-o", color=OB, lw=1.5, ms=4.0, zorder=5,
            label=sub_lbl)
    ax.plot(q_params_b, dp_b8, "-^", color=TEAL, lw=1.4, ms=4.0, zorder=4,
            label="Deep MATH L4–5 (oracle pass@8)")
    ax.plot(q_params_b, dp_b1, "--s", color=TEAL_MID, lw=1.25, ms=3.6, zorder=4,
            label="Deep MATH L4–5 (greedy $B=1$)")

    ax.set_xscale("log")
    ax.set_xticks(q_params_b)
    ax.set_xticklabels(q_labels, fontsize=6.6)
    ax.minorticks_off()
    ax.set_xlim(0.50, 39.0)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Language model parameters (Qwen3)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Task accuracy (%)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("b  Sharp accuracy inflection & oracle pass@8 gain", loc="left", fontsize=7.9, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper left", fs=5.35)

    # ------------------------------------------------------------------
    # Panel (c): Partial Spontaneous CKA Plateau vs. Multimodal Bridge
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="both")

    q_small = llms[0]["tag"]
    q_top = llms[-1]["tag"]
    cka_32b = np.array([grid[p["tag"]][q_top]["unaligned_zero_shot"]["unbiased_cka"] for p in plms])
    null95 = np.array([grid[p["tag"]][q_top]["unaligned_zero_shot"]["cka_null_p95"] for p in plms])
    r10_32b = np.array([grid[p["tag"]][q_top]["multimodal_bridge"]["recall_at_10"] * 100.0 for p in plms])
    r10_06b = np.array([grid[p["tag"]][q_small]["multimodal_bridge"]["recall_at_10"] * 100.0 for p in plms])

    aac_r10 = ctrl["amino_acid_composition_21d"]["bridge"]["recall_at_10"] * 100.0
    ss_r10 = ctrl["crystallographic_ss_scalars_oracle_4d"]["bridge"]["recall_at_10"] * 100.0

    l_b32, = ax.plot(p_params_m, r10_32b, "-s", color=TEAL, lw=1.5, ms=4.1, zorder=5,
                     label="Aligned bridge $\\times$ Qwen3-32B")
    l_b06, = ax.plot(p_params_m, r10_06b, "--o", color=TEAL_MID, lw=1.2, ms=3.6, zorder=4,
                     label="Aligned bridge $\\times$ Qwen3-0.6B")
    l_aac = ax.axhline(aac_r10, color=SLATE, ls=":", lw=0.95, zorder=2,
                       label=f"20-AA ({aac_r10:.1f}%) / fold scalars ({ss_r10:.1f}%)")
    ax.axhline(ss_r10, color=SLATE, ls="-.", lw=0.75, alpha=0.65, zorder=2)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(OB)
    ax2.tick_params(axis="y", colors=OB, labelsize=6.3, width=0.6, length=2.5)
    l_cka, = ax2.plot(p_params_m, cka_32b, "-^", color=OA, lw=1.35, ms=3.9, zorder=3,
                      label="Unaligned CKA $\\times$ Qwen3-32B")
    ax2.fill_between(p_params_m, 0.0, null95, color=OC, alpha=0.45, zorder=1)
    ax2.set_ylim(0.0, 0.36)
    ax2.set_ylabel("Unaligned unbiased CKA", fontsize=6.7, color=OB, fontweight="normal")

    ax.set_xscale("log")
    ax.set_xticks(p_ticks)
    ax.set_xticklabels(p_ticklabels, fontsize=6.4)
    ax.minorticks_off()
    ax.set_ylim(0, 49.0)
    ax.set_xlabel("Protein model parameters (ESM-2 & ESM-C)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Held-out <30%-id. Recall@10 (%)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("c  Partial unaligned CKA plateau vs. multimodal grounding", loc="left", fontsize=7.9, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, handles=[l_b32, l_b06, l_cka, l_aac],
                   labels=[h.get_label() for h in [l_b32, l_b06, l_cka, l_aac]],
                   loc="upper left", fs=5.35)

    # ------------------------------------------------------------------
    # Panel (d): The Epistemic Wall (PDB U_parallel vs SilkomeDB U_perp)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="both")

    r2_ah = np.array([p["pdb_probes"]["AH"]["r2"] for p in plms])
    r2_bs = np.array([p["pdb_probes"]["BS"]["r2"] for p in plms])
    silk_mean = np.array([
        np.mean([p["silkome_genus_cv_r2"][k] for k in ["cryst", "birefri", "youngs_modulus", "toughness"]])
        for p in plms
    ])
    aac_ah = base["aac_pdb"]["AH"]

    ax.axhline(0.0, color=INK2, ls=":", lw=0.85, zorder=1)
    ax.plot(p_params_m, r2_ah, "-o", color=TEAL, lw=1.45, ms=4.0, zorder=5,
            label="PDB crystal $\\alpha$-helix $R^2$ ($U_{\\parallel}$)")
    ax.plot(p_params_m, r2_bs, "-s", color=TEAL_MID, lw=1.4, ms=3.9, zorder=4,
            label="PDB crystal $\\beta$-sheet $R^2$ ($U_{\\parallel}$)")
    ax.axhline(aac_ah, color=SLATE, ls="--", lw=0.85, alpha=0.8, zorder=2,
               label=f"20-AA $\\alpha$-helix baseline ($R^2={aac_ah:.2f}$)")
    ax.plot(p_params_m, silk_mean, "-^", color=OB, lw=1.55, ms=4.2, zorder=5,
            label="SilkomeDB fiber mechanics $R^2$ ($U_{\\perp}$)")

    ax.set_xscale("log")
    ax.set_xticks(p_ticks)
    ax.set_xticklabels(p_ticklabels, fontsize=6.4)
    ax.minorticks_off()
    ax.set_ylim(-0.15, 0.98)
    ax.set_xlabel("Protein model parameters (ESM-2 & ESM-C)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Out-of-distribution linear-probe $R^2$", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("d  Observable folding ($U_{\\parallel}$) vs. unmeasured process ($U_{\\perp}$) wall", loc="left", fontsize=7.9, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="center left", bbox_to_anchor=(0.03, 0.27), fs=5.4)

    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = os.path.join(fig_dir, f"Fig_foundation_scaling.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig_foundation_scaling.pdf and .png")


# ===========================================================================
# SI FIGURE S1: Continuous Underlying Scaling & Verifier Diagnostics
# ===========================================================================

def plot_si_diagnostics_figure(res: dict, fig_dir: str, rev_ctrl: dict | None = None):
    llms = res["llm_ladder"]
    plms = res["plm_ladder"]
    base = res["baselines"]

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.4), dpi=300)
    plt.subplots_adjust(left=0.08, right=0.935, top=0.94, bottom=0.085, wspace=0.40, hspace=0.36)

    q_params_b = np.array([m["params_m"] / 1000.0 for m in llms])
    q_labels = [m["label"] for m in llms]
    p_params_m = np.array([p["params_m"] for p in plms])
    p_ticks = [7.5, 34, 148, 333, 652, 2840, 6000]
    p_ticklabels = ["8M", "35M", "150M", "300M", "650M", "3B", "6B"]

    # Panel (a): Raw Token-Weighted NLL Trajectories Across Qwen3 (0.6B -> 32B)
    ax = axes[0, 0]
    _style_ax(ax, grid_axis="both")
    for key, lbl, col, mk, ls in [
        ("semantic", "Scientific & semantic NLL", TEAL, "s", "-"),
        ("total", "Total corpus NLL", INK, "o", "-"),
        ("syntactic", "Syntactic scaffolding NLL", SLATE, "D", "--"),
        ("symbolic", "Mathematical symbol NLL", OA, "v", "-"),
        ("boxed", "Boxed answer (w/ deriv.)", OB, "^", "-"),
    ]:
        vals = np.array([m["nll"][key]["token_weighted_nll"] for m in llms])
        ax.plot(q_params_b, vals, linestyle=ls, marker=mk, color=col, lw=1.35, ms=3.8, label=lbl)

    p2_models = (rev_ctrl or {}).get("phase2_llm_controls", {}).get("per_model", {})
    if all(m["tag"] in p2_models for m in llms):
        ao_vals = np.array([p2_models[m["tag"]]["boxed_nll_answer_only_no_derivation"] for m in llms])
        ax.plot(q_params_b, ao_vals, linestyle=":", marker="^", color=OB, lw=1.2, ms=3.4, alpha=0.85,
                label="Boxed answer (no deriv.)")

    ax.set_xscale("log")
    ax.set_xticks(q_params_b)
    ax.set_xticklabels(q_labels, fontsize=6.6)
    ax.minorticks_off()
    ax.set_ylim(0.0, 4.45)
    ax.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax.set_xlabel("Qwen3 parameters (identical BPE tokenizer)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Held-out cross-entropy NLL (nats/token)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("a  Absolute token NLL trajectories across 250 docs", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper right", fs=5.3)

    # Panel (b): MATH-500 Overall (Distilled Smoothness), Shallow vs Deep, & B_eff
    ax = axes[0, 1]
    _style_ax(ax, grid_axis="both")
    g_ov = [m["math500"]["overall"]["greedy_acc"] * 100.0 for m in llms]
    m8_ov = [m["math500"]["overall"]["maj8_acc"] * 100.0 for m in llms]
    v8_ov = [m["math500"]["overall"]["verified_pass8"] * 100.0 for m in llms]
    sh_b1 = [m["math500"]["shallow_L1_L2"]["greedy_acc"] * 100.0 for m in llms]
    b_eff = [m["math500"]["overall"]["b_eff_8"] for m in llms]

    l1, = ax.plot(q_params_b, sh_b1, ":o", color=SLATE, lw=1.25, ms=3.6, label="Shallow L1–2 ($B=1$)")
    l2, = ax.plot(q_params_b, v8_ov, "-^", color=OB, lw=1.45, ms=4.0, label="All levels oracle pass@8")
    l3, = ax.plot(q_params_b, m8_ov, "--s", color=TEAL_MID, lw=1.25, ms=3.6, label="All levels maj@8")
    l4, = ax.plot(q_params_b, g_ov, "-D", color=TEAL, lw=1.35, ms=3.8, label="All levels greedy $B=1$")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(OA)
    ax2.tick_params(axis="y", colors=OA, labelsize=6.3, width=0.6, length=2.5)
    l5, = ax2.plot(q_params_b, b_eff, "-.v", color=OA, lw=1.2, ms=3.6, label="Effective rollouts $B_{\\mathrm{eff}}(8)$")
    ax2.set_ylim(0.9, 5.2)
    ax2.set_yticks([1.0, 2.0, 3.0, 4.0])
    ax2.set_ylabel("Empirical $B_{\\mathrm{eff}}(8)$", fontsize=6.7, color=OA, fontweight="normal")

    ax.set_xscale("log")
    ax.set_xticks(q_params_b)
    ax.set_xticklabels(q_labels, fontsize=6.6)
    ax.minorticks_off()
    ax.set_ylim(24, 115)
    ax.set_yticks([30, 50, 70, 90])
    ax.set_xlabel("Qwen3 parameters", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("MATH-500 accuracy (%)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("b  MATH-500 distillation baseline, verifier gain, & $B_{\\mathrm{eff}}(8)$", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, handles=[l1, l2, l3, l4, l5], labels=[h.get_label() for h in [l1, l2, l3, l4, l5]],
                   loc="upper left", ncol=2, fs=5.0, columnspacing=0.6)

    # Panel (c): Continuous Log-Linear Per-Residue Q3/Q8 vs Masked 20-AA NLL
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="both")
    q3_acc = np.array([p["pdb_probes"]["residue_q3"]["acc"] * 100.0 for p in plms])
    q8_acc = np.array([p["pdb_probes"]["residue_q8"]["acc"] * 100.0 for p in plms])
    seq_nll = np.array([p["masked_seq_nll"]["token_weighted_nll"] for p in plms])
    q3_base = base["aac_pdb"]["single_aa_q3"] * 100.0
    q8_base = base["aac_pdb"]["single_aa_q8"] * 100.0

    la1, = ax.plot(p_params_m, q3_acc, "-o", color=TEAL, lw=1.45, ms=4.0, label="Per-residue Q3")
    la2, = ax.plot(p_params_m, q8_acc, "-s", color=SLATE, lw=1.4, ms=3.9, label="Per-residue Q8")
    la3 = ax.axhline(q3_base, color=TEAL, ls=":", lw=0.9, label=f"1-AA Q3 ({q3_base:.1f}%) / Q8 ({q8_base:.1f}%)")
    ax.axhline(q8_base, color=SLATE, ls=":", lw=0.9)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(OB)
    ax2.tick_params(axis="y", colors=OB, labelsize=6.3, width=0.6, length=2.5)
    la4, = ax2.plot(p_params_m, seq_nll, "--^", color=OB, lw=1.3, ms=3.8, label="Masked 20-AA NLL")
    ax2.set_ylim(0.68, 2.08)
    ax2.set_yticks([0.8, 1.1, 1.4, 1.7])
    ax2.set_ylabel("Masked 20-AA NLL (nats)", fontsize=6.7, color=OB, fontweight="normal")

    ax.set_xscale("log")
    ax.set_xticks(p_ticks)
    ax.set_xticklabels(p_ticklabels, fontsize=6.4)
    ax.minorticks_off()
    ax.set_ylim(33, 105)
    ax.set_yticks([40, 55, 70, 85])
    ax.set_xlabel("Protein model parameters (ESM-2 & ESM-C)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Out-of-distribution residue accuracy (%)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("c  Continuous log-linear crystallographic Q3/Q8 vs. NLL", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, handles=[la1, la2, la4, la3], labels=[h.get_label() for h in [la1, la2, la4, la3]],
                   loc="upper left", ncol=2, fs=5.05, columnspacing=0.6)

    # Panel (d): Individual SilkomeDB Wet-Lab Properties vs PDB Invariants
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="both")
    r2_unstr = [p["pdb_probes"]["UNSTRUCTURED"]["r2"] for p in plms]
    r2_turn = [p["pdb_probes"]["T"]["r2"] for p in plms]
    s_cryst = [p["silkome_genus_cv_r2"]["cryst"] for p in plms]
    s_ym = [p["silkome_genus_cv_r2"]["youngs_modulus"] for p in plms]
    s_tough = [p["silkome_genus_cv_r2"]["toughness"] for p in plms]

    ax.axhline(0.0, color=INK2, ls=":", lw=0.85)
    ax.plot(p_params_m, r2_unstr, "-o", color=TEAL, lw=1.35, ms=3.8, label="PDB coil $R^2$ ($U_{\\parallel}$)")
    ax.plot(p_params_m, r2_turn, "-s", color=TEAL_MID, lw=1.3, ms=3.7, label="PDB $\\beta$-turn $R^2$ ($U_{\\parallel}$)")
    ax.plot(p_params_m, s_cryst, "--^", color=OA, lw=1.25, ms=3.6, label="Silk crystallinity $R^2$ ($U_{\\perp}$)")
    ax.plot(p_params_m, s_ym, "-.D", color=OB, lw=1.25, ms=3.5, label="Silk modulus $R^2$ ($U_{\\perp}$)")
    ax.plot(p_params_m, s_tough, ":v", color=SLATE, lw=1.2, ms=3.5, label="Silk toughness $R^2$ ($U_{\\perp}$)")

    ax.set_xscale("log")
    ax.set_xticks(p_ticks)
    ax.set_xticklabels(p_ticklabels, fontsize=6.4)
    ax.minorticks_off()
    ax.set_ylim(-0.16, 0.68)
    ax.set_yticks([-0.1, 0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Protein model parameters (ESM-2 & ESM-C)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Out-of-distribution linear-probe $R^2$", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("d  Fine-grained crystallographic ($U_{\\parallel}$) vs. silk ($U_{\\perp}$) $R^2$", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper left", ncol=2, fs=5.0, columnspacing=0.6)

    for ext in ("pdf", "png"):
        out_p = os.path.join(fig_dir, f"Fig_S1_scaling_diagnostics.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig_S1_scaling_diagnostics.pdf and .png")


# ===========================================================================
# SI FIGURE S2: 48-Pair Cross-Modal Matrices & Nuisance Controls
# ===========================================================================

def plot_si_cross_modal_figure(res: dict, fig_dir: str, rev_ctrl: dict | None = None):
    llms = res["llm_ladder"]
    plms = res["plm_ladder"]
    cm = res["cross_modal_matrix"]
    grid = cm["grid"]
    ctrl = cm["controls_vs_qwen3_32b"]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.5), dpi=300)
    plt.subplots_adjust(left=0.10, right=0.96, top=0.94, bottom=0.085, wspace=0.42, hspace=0.38)

    p_params_m = np.array([p["params_m"] for p in plms])
    p_ticks = [7.5, 34, 148, 333, 652, 2840, 6000]
    p_ticklabels = ["8M", "35M", "150M", "300M", "650M", "3B", "6B"]

    cmap_teal = LinearSegmentedColormap.from_list("lamm_teal", ["#F2F4F3", "#DCE9E4", "#4D9B82", "#13795B"])
    cmap_warm = LinearSegmentedColormap.from_list("lamm_warm", ["#FBF0E7", "#F5D3BA", "#E2834A", "#9C4221"])

    # Panel (a): 8 x 6 Unaligned Frozen Unbiased CKA Heatmap
    ax = axes[0, 0]
    mat_cka = np.array([[grid[p["tag"]][q["tag"]]["unaligned_zero_shot"]["unbiased_cka"] for q in llms] for p in plms])
    im1 = ax.imshow(mat_cka, aspect="auto", cmap=cmap_teal, origin="lower", vmin=0.065, vmax=0.185)
    ax.set_xticks(range(len(llms)))
    ax.set_xticklabels([q["label"] for q in llms], fontsize=6.4, color=INK2)
    ax.set_yticks(range(len(plms)))
    ax.set_yticklabels([f"{p['family']} {p['label']}" for p in plms], fontsize=6.2, color=INK2)
    for i in range(len(plms)):
        for j in range(len(llms)):
            c_txt = "white" if mat_cka[i, j] >= 0.138 else INK
            ax.text(j, i, f"{mat_cka[i, j]:.3f}", ha="center", va="center", fontsize=5.3, color=c_txt, fontweight="normal")
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.035)
    cb1.ax.tick_params(labelsize=5.9, colors=INK2)
    ax.set_xlabel("Qwen3 language model scale", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Protein foundation model scale", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("a  Unaligned unbiased CKA across 48 pairs (all p = 0.001)", loc="left", fontsize=7.7, color=INK, fontweight="normal", pad=6)

    # Panel (b): 8 x 6 Multimodal Bridge Recall@10 (%) Heatmap
    ax = axes[0, 1]
    mat_r10 = np.array([[grid[p["tag"]][q["tag"]]["multimodal_bridge"]["recall_at_10"] * 100.0 for q in llms] for p in plms])
    im2 = ax.imshow(mat_r10, aspect="auto", cmap=cmap_warm, origin="lower", vmin=15.0, vmax=41.5)
    ax.set_xticks(range(len(llms)))
    ax.set_xticklabels([q["label"] for q in llms], fontsize=6.4, color=INK2)
    ax.set_yticks(range(len(plms)))
    ax.set_yticklabels([f"{p['family']} {p['label']}" for p in plms], fontsize=6.2, color=INK2)
    for i in range(len(plms)):
        for j in range(len(llms)):
            c_txt = "white" if mat_r10[i, j] >= 31.0 else INK
            ax.text(j, i, f"{mat_r10[i, j]:.1f}%", ha="center", va="center", fontsize=5.2, color=c_txt, fontweight="normal")
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.035)
    cb2.ax.tick_params(labelsize=5.9, colors=INK2)
    ax.set_xlabel("Qwen3 language model scale", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Protein foundation model scale", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("b  Held-out <30%-id. cross-modal Recall@10 (chance = 3.8%)", loc="left", fontsize=7.7, color=INK, fontweight="normal", pad=6)

    # Panel (c): Unaligned Zero-Shot Mutual-kNN (k=10) Across Scale
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="both")
    for q_idx, col, mk, ls in [(0, SLATE, "o", "--"), (2, TEAL_MID, "s", "-."), (5, TEAL, "^", "-")]:
        q = llms[q_idx]
        mknn_vals = [grid[p["tag"]][q["tag"]]["unaligned_zero_shot"]["mutual_knn"] * 100.0 for p in plms]
        ax.plot(p_params_m, mknn_vals, linestyle=ls, marker=mk, color=col, lw=1.35, ms=3.8,
                label=f"Unaligned mKNN $\\times$ Qwen3-{q['label']}")

    null95_mknn = grid[plms[-1]["tag"]][llms[-1]["tag"]]["unaligned_zero_shot"]["mknn_null_p95"] * 100.0
    chance_mknn = grid[plms[-1]["tag"]][llms[-1]["tag"]]["unaligned_zero_shot"]["mknn_chance"] * 100.0
    ax.axhline(null95_mknn, color=OA, ls=":", lw=0.9, label=f"95th pct null ({null95_mknn:.1f}%) / chance ({chance_mknn:.1f}%)")
    ax.axhline(chance_mknn, color=INK2, ls=":", lw=0.75, alpha=0.65)

    ax.set_xscale("log")
    ax.set_xticks(p_ticks)
    ax.set_xticklabels(p_ticklabels, fontsize=6.4)
    ax.minorticks_off()
    ax.set_ylim(2.8, 13.8)
    ax.set_yticks([4, 6, 8, 10, 12])
    ax.set_xlabel("Protein model parameters (ESM-2 & ESM-C)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Unaligned mutual-kNN (%, k = 10)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("c  Dimension-free mutual-kNN overlap vs. permutation null", loc="left", fontsize=7.7, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper left", fs=5.15)

    # Panel (d): Retrieval Controls Bar Chart Against Qwen3-32B
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="x")
    q_top = llms[-1]["tag"]
    bars = [
        ("Random chance", ctrl["random_chance_recall_at_10"] * 100.0, GRID),
        ("Crystal $(f_\\alpha, f_\\beta, f_t)$", ctrl["crystallographic_ss_scalars_oracle_4d"]["bridge"]["recall_at_10"] * 100.0, OC),
        ("Seq. length (1D)", ctrl["sequence_length_1d"]["recall_at_10"] * 100.0, SLATE),
        ("20-AA comp.", ctrl["amino_acid_composition_21d"]["bridge"]["recall_at_10"] * 100.0, OCe),
        ("ESM-2 8M $\\times$ 32B", grid["esm2_8m"][q_top]["multimodal_bridge"]["recall_at_10"] * 100.0, TEAL_MID),
        ("ESM-2 650M $\\times$ 32B", grid["esm2_650m"][q_top]["multimodal_bridge"]["recall_at_10"] * 100.0, TEAL),
        ("ESM-2 3B $\\times$ 32B", grid["esm2_3b"][q_top]["multimodal_bridge"]["recall_at_10"] * 100.0, "#0F5C45"),
    ]
    org_scr = (rev_ctrl or {}).get("phase2_llm_controls", {}).get("organism_scrubbed_pdb_control")
    if org_scr and "esmc_6b_x_qwen3_32b_organism_scrubbed_bridge" in org_scr:
        bars.append((
            "ESM-C 6B $\\times$ 32B (no org.)",
            org_scr["esmc_6b_x_qwen3_32b_organism_scrubbed_bridge"]["recall_at_10"] * 100.0,
            OA,
        ))
    bars.append(("ESM-C 6B $\\times$ 32B", grid["esmc_6b"][q_top]["multimodal_bridge"]["recall_at_10"] * 100.0, OB))
    y_pos = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax.barh(y_pos, vals, height=0.62, color=cols, edgecolor=INK2, linewidth=0.45, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[0] for b in bars], fontsize=6.2, color=INK)
    for yi, v in enumerate(vals):
        ax.text(v + 0.6, yi, f"{v:.1f}%", va="center", fontsize=5.8, color=INK, fontweight="normal")
    ax.set_xlim(0, 47.0)
    ax.set_xlabel("Held-out <30%-id. cross-modal Recall@10 (%)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("d  Retrieval scaling vs. length, composition, & fold scalars", loc="left", fontsize=7.7, color=INK, fontweight="normal", pad=6)

    for ext in ("pdf", "png"):
        out_p = os.path.join(fig_dir, f"Fig_S2_cross_modal_controls.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig_S2_cross_modal_controls.pdf and .png")


def plot_perplexity_inflection_figure(res: dict, fig_dir: str):
    """Compact 1x2 figure showing non-linear log-perplexity / perplexity steepening vs. model size."""
    llms = res["llm_ladder"]
    q_params_b = np.array([m["params_m"] / 1000.0 for m in llms])
    q_labels = [m["label"] for m in llms]
    log10_n = np.log10(np.array([m["params_m"] for m in llms]))

    sem = np.array([m["nll"]["semantic"]["token_weighted_nll"] for m in llms])
    tot = np.array([m["nll"]["total"]["token_weighted_nll"] for m in llms])
    syn = np.array([m["nll"]["syntactic"]["token_weighted_nll"] for m in llms])
    sym = np.array([m["nll"]["symbolic"]["token_weighted_nll"] for m in llms])

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.05), dpi=300)
    plt.subplots_adjust(left=0.075, right=0.925, top=0.89, bottom=0.165, wspace=0.38)

    # ------------------------------------------------------------------
    # Panel (a): Non-linear log-perplexity & perplexity vs. small-scale trend
    # ------------------------------------------------------------------
    ax = axes[0]
    _style_ax(ax, grid_axis="both")
    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_color("#B8C2BE")

    ax.axvspan(q_params_b[2], 38.0, color=WARM, alpha=0.68, zorder=0)

    # Uniform small-scale log-linear extrapolation window (0.6B-4B) for all three curves
    x_grid_b = np.geomspace(q_params_b[0], q_params_b[-1], 60)
    x_grid_log = np.log10(x_grid_b * 1000.0)

    c_sem = np.polyfit(log10_n[:3], sem[:3], 1)
    c_tot = np.polyfit(log10_n[:3], tot[:3], 1)
    c_syn = np.polyfit(log10_n[:3], syn[:3], 1)

    ax.plot(x_grid_b, np.polyval(c_sem, x_grid_log), ls=":", lw=1.0, color=TEAL, alpha=0.75, zorder=2)
    ax.plot(x_grid_b, np.polyval(c_tot, x_grid_log), ls=":", lw=1.0, color=INK, alpha=0.70, zorder=2,
            label="Small-scale log-linear trend")
    ax.plot(x_grid_b, np.polyval(c_syn, x_grid_log), ls=":", lw=1.0, color=SLATE, alpha=0.70, zorder=2)

    ax.plot(q_params_b, sem, "-s", color=TEAL, lw=1.55, ms=4.2, zorder=4,
            label="Scientific $I(X; U)$ ($\\mathcal{P}: 33.1 \\rightarrow 12.2$)")
    ax.plot(q_params_b, tot, "-o", color=INK, lw=1.50, ms=4.0, zorder=4,
            label="Total corpus ($\\mathcal{P}: 18.8 \\rightarrow 8.6$)")
    ax.plot(q_params_b, syn, "--D", color=SLATE, lw=1.35, ms=3.8, zorder=3,
            label="Syntax $H(X \\mid U)$ ($\\mathcal{P}: 7.0 \\rightarrow 4.7$)")

    ax.set_xscale("log")
    ax.set_xticks(q_params_b)
    ax.set_xticklabels(q_labels, fontsize=6.6)
    ax.minorticks_off()
    ax.set_xlim(0.50, 38.0)
    ax.set_ylim(1.12, 4.35)
    ax.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_xlabel("Language model parameters (Qwen3)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Held-out $\\ln\\mathcal{P}$ (nats/token)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_title("a  Non-linear steepening of perplexity above 4B", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)

    secax = ax.secondary_yaxis(
        "right",
        functions=(np.exp, lambda v: np.log(np.maximum(v, 1e-12))),
    )
    secax.set_yticks([4, 7, 12, 20, 35, 60])
    secax.set_yticklabels(["4", "7", "12", "20", "35", "60"], fontsize=6.4, color=INK2)
    secax.tick_params(colors=INK2, width=0.6, length=2.8)
    secax.spines["right"].set_color("#B8C2BE")
    secax.set_ylabel("Perplexity $\\mathcal{P} = e^{\\mathrm{NLL}}$", fontsize=6.9, color=INK2, fontweight="normal")

    _inside_legend(ax, loc="upper right", fs=5.25)

    # ------------------------------------------------------------------
    # Panel (b): Compression slope per 10x parameters (-d NLL / d log10 N)
    # ------------------------------------------------------------------
    ax = axes[1]
    _style_ax(ax, grid_axis="y")

    def _rate(arr, i0, i1):
        return float(-(arr[i1] - arr[i0]) / (log10_n[i1] - log10_n[i0]))

    groups = ["Small scale\n(0.6B–4B)", "Inflection step\n(4B–8B)", "Post-inflection\n(8B–32B)"]
    idx_pairs = [(0, 2), (2, 3), (3, 5)]
    series = [
        ("Syntax $H(X \\mid U)$", syn, SLATE),
        ("Math symbols", sym, OA),
        ("Total corpus $\\ln\\mathcal{P}$", tot, INK),
        ("Scientific $I(X; U)$", sem, TEAL),
    ]

    x = np.arange(len(groups))
    w = 0.175
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (lbl, arr, col), off in zip(series, offsets):
        rates = [_rate(arr, i0, i1) for (i0, i1) in idx_pairs]
        ax.bar(x + off, rates, width=w * 0.92, color=col, edgecolor=INK2, linewidth=0.45, label=lbl, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=6.5, color=INK)
    ax.set_ylim(0.0, 1.32)
    ax.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2])
    ax.set_xlabel("Foundation-model scaling regime (Qwen3)", fontsize=7.0, color=INK, fontweight="normal")
    ax.set_ylabel("Compression rate $-\\Delta\\ln\\mathcal{P} / \\Delta\\log_{10} N$ (nats/decade)", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_title("b  Acceleration of semantic compression rate vs. syntax", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper left", fs=5.3)

    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = os.path.join(fig_dir, f"Fig_perplexity_inflection.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig_perplexity_inflection.pdf and .png")


def main():
    res_path = os.path.join(ROOT, "results", "foundation_scaling_results.json")
    res = json.load(open(res_path, "r", encoding="utf-8"))
    rev_path = os.path.join(ROOT, "results", "reviewer_controls_results.json")
    rev_ctrl = json.load(open(rev_path, "r", encoding="utf-8")) if os.path.exists(rev_path) else None
    fig_dir = os.path.join(ROOT, "figures")
    plot_perplexity_inflection_figure(res, fig_dir)
    plot_main_scaling_figure(res, fig_dir, rev_ctrl=rev_ctrl)
    plot_si_diagnostics_figure(res, fig_dir, rev_ctrl=rev_ctrl)
    plot_si_cross_modal_figure(res, fig_dir, rev_ctrl=rev_ctrl)


if __name__ == "__main__":
    main()
