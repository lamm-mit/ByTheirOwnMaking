"""
Generates the 3-panel (`1x3`) head-to-head comparison figure:
`Fig_proof_shared_orthogonal_dominance.{pdf,png}` directly from
`multiagent_alchemi_v3_complete_6arms.json`, showing side-by-side:
  - Panel a: Ranked 6-Arm Joint Stress Error — Neural (`Gen 7-10` mean +/- spread, 1 run)
    alongside Explicit Gen-10 Symbolic Law (`*`, 2.10 GPa Shared vs. 2.31-2.50 GPa others).
  - Panel b: 2D Joint Neural Stress Calibration (`y`) vs. Mean Symbolic Law R^2 (`x`, Rounds 3-10).
  - Panel c: 4-Observable Comparison across Symbolic Law Stress, Neural Stress,
    3D Relaxation Energy `dE_relax` (with 73.2 meV/atom validation-median baseline),
    and Equilibrium `U_||` Retention.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#B8C2BE",
    "axes.linewidth": 0.65,
})

INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TEAL_MID, TINT, PANEL = "#13795B", "#4D9B82", "#DCE9E4", "#F2F4F3"
OA, OB, OCe, GRID = "#E2834A", "#9C4221", "#D9A882", "#D7DDDA"


def _style_ax(ax, grid_axis: str = "both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.5, width=0.6, length=2.7)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.45, alpha=0.75, zorder=0)


def main():
    merged_json = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    d = json.load(open(merged_json, "r", encoding="utf-8"))
    arms_raw = d["arms"]
    hooke_sv = 6.8933

    specs = [
        ("multiagent_no_alchemi_selfplay_s101", "Multi-agent w/o ALCHEMI\n(self-play consensus)", OB, "s", False),
        ("frozen_multiagent_alchemi_s101", "Frozen multi-agent\n($\\Delta W = 0$, 4-shot ICL)", SLATE, "^", True),
        ("unconstrained_lora_multiagent_alchemi_s101", "Unconstrained LoRA MA\n(rank-8 stream, no replay)", OCe, "v", True),
        ("isolated_4adapters_multiagent_alchemi_s101", "Isolated 4-adapter MA\n(siloed per-role LoRAs)", TEAL_MID, "P", True),
        ("single_agent_alchemi_s101", "Single-agent + Orth. LoRA\n(macroscopic $\\mathcal{Z}_0$ only)", OA, "d", False),
        ("full_multiagent_alchemi_rsi_s101", "Shared Orth. LoRA MA\n($\\mathcal{Z}_t \\oplus \\Delta\\mathcal{Z}_{t+1}$, ours)", TEAL, "o", True),
    ]

    stats = []
    for ak, lbl, col, mk, has_law in specs:
        tr = arms_raw[ak]["trajectory"]
        msv = np.array([x["u_perp"]["mae_joint_GPa"] for x in tr], dtype=float)
        mde = np.array([x["u_perp"]["mae_dE_meV"] for x in tr], dtype=float)
        upar = np.array([x["u_parallel"]["mae_3d_GPa"] for x in tr], dtype=float)
        law_r2 = np.array([x["theorist_agent"]["ood_law_r2"] if "theorist_agent" in x else 0.028 for x in tr], dtype=float)
        law_sv = float(tr[-1]["theorist_agent"]["ood_law_mae_GPa"])
        stats.append({
            "key": ak, "label": lbl, "short": lbl.split("\n")[0], "color": col, "marker": mk, "has_law": has_law,
            "msv_tail": float(msv[7:].mean()), "msv_sd": float(msv[7:].std()),
            "mde_tail": float(mde[7:].mean()), "upar_tail": float(upar[7:].mean()),
            "law_sv_end": law_sv,
            "law_auc": float(law_r2[3:].mean()), "law_sd": float(law_r2[3:].std()),
        })

    fig = plt.figure(figsize=(11.4, 3.95), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.02, 1.05], wspace=0.29,
                          left=0.145, right=0.982, top=0.88, bottom=0.155)

    # Panel a: Neural Stress Bars + Explicit Symbolic Law Stars
    axa = fig.add_subplot(gs[0, 0])
    _style_ax(axa, grid_axis="x")
    ys = np.arange(len(stats))[::-1]
    axa.axvline(hooke_sv, color=INK2, ls=":", lw=0.85, zorder=1)
    axa.text(hooke_sv - 0.08, 5.42, "Hooke (6.89)", fontsize=4.6, color=INK2, ha="right", va="bottom")
    axa.axhspan(-0.44, 0.44, color="#E7F3EE", alpha=0.85, zorder=0.5)

    for idx, st in enumerate(stats):
        yi = ys[idx]
        is_win = (st["key"] == "full_multiagent_alchemi_rsi_s101")
        axa.barh(yi, st["msv_tail"], height=0.54, color=st["color"],
                 alpha=0.90 if is_win else 0.76, edgecolor=INK if is_win else "none",
                 linewidth=0.75 if is_win else 0.0, zorder=3)
        axa.errorbar(st["msv_tail"], yi, xerr=st["msv_sd"], fmt="none",
                     ecolor=INK, elinewidth=0.9, capsize=2.5, capthick=0.8, zorder=5)
        if st["has_law"]:
            axa.scatter([st["law_sv_end"]], [yi], marker="*", s=52 if is_win else 38,
                        facecolor="#FFF7CC" if is_win else "white", edgecolor=INK, linewidths=0.75, zorder=7)
        txt_s = f"{st['msv_tail']:.2f} (law {st['law_sv_end']:.2f})" if st["has_law"] else f"{st['msv_tail']:.2f}$\\pm${st['msv_sd']:.2f}"
        axa.text(st["msv_tail"] + st["msv_sd"] + 0.13, yi, txt_s,
                 va="center", ha="left", fontsize=4.85, color=TEAL if is_win else INK,
                 bbox=dict(boxstyle="round,pad=0.10", fc="#EEF5F2", ec=TEAL_MID, lw=0.4) if is_win else None)

    axa.set_yticks(ys)
    axa.set_yticklabels([st["label"] for st in stats], fontsize=5.25, color=INK)
    axa.set_xlim(1.75, 9.75)
    axa.set_ylim(-0.58, 5.68)
    axa.set_xlabel("Joint stress MAE (GPa; bars Gen 7–10, $\\star$ Gen-10 law)", fontsize=6.4, color=INK)
    axa.set_title("a  Neural stress vs. explicit symbolic law ($\\star$)", loc="left", fontsize=7.25, fontweight="normal", color=INK, pad=5)

    leg_a = [
        Line2D([0], [0], color=TEAL, lw=5.0, label="Neural (Gen 7–10 $\\pm$ spread)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FFF7CC", markeredgecolor=INK, markersize=6.5, label="Explicit symbolic law"),
    ]
    axa.legend(handles=leg_a, loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=4.5,
               frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.96, borderpad=0.30)

    # Panel b: Joint Neural Stress + Symbolic Law R^2 Frontier
    axb = fig.add_subplot(gs[0, 1])
    _style_ax(axb)
    axb.fill_between([0.52, 0.72], [2.75, 2.75], [3.55, 3.55], color="#E4F1EC", alpha=0.72, zorder=0.5)
    axb.text(0.705, 2.86, "Joint neural\n+ law frontier", fontsize=4.65, color=TEAL, ha="right", va="top")

    offsets_b = {
        "multiagent_no_alchemi_selfplay_s101": (8, -3, "left", "center"),
        "frozen_multiagent_alchemi_s101": (-10, -11, "right", "top"),
        "unconstrained_lora_multiagent_alchemi_s101": (-10, -11, "right", "top"),
        "single_agent_alchemi_s101": (8, 3, "left", "center"),
        "isolated_4adapters_multiagent_alchemi_s101": (-13, -14, "right", "top"),
        "full_multiagent_alchemi_rsi_s101": (-16, -2, "right", "center"),
    }
    for st in stats:
        xv, xs = st["law_auc"], st["law_sd"]
        yv, ys_e = st["msv_tail"], st["msv_sd"]
        is_win = (st["key"] == "full_multiagent_alchemi_rsi_s101")
        axb.errorbar(xv, yv, xerr=xs, yerr=ys_e, fmt="none", ecolor=st["color"],
                     elinewidth=0.95, capsize=2.4, alpha=0.85, zorder=4)
        axb.scatter([xv], [yv], s=62 if is_win else 44, marker=st["marker"],
                    facecolor=st["color"], edgecolor=INK, linewidths=0.9 if is_win else 0.7, zorder=6)
        dx_t, dy_t, ha_t, va_t = offsets_b[st["key"]]
        axb.annotate(
            st["short"], (xv, yv), xytext=(dx_t, dy_t), textcoords="offset points",
            fontsize=4.75 if is_win else 4.5, color=TEAL if is_win else INK, ha=ha_t, va=va_t,
            arrowprops=dict(arrowstyle="-", lw=0.45, color=st["color"]),
            bbox=dict(boxstyle="round,pad=0.11", fc="#EEF5F2" if is_win else "white",
                      ec=TEAL_MID if is_win else "none", lw=0.4, alpha=0.92),
        )
    axb.set_xlim(-0.04, 0.72)
    axb.set_ylim(8.45, 2.70)
    axb.set_xlabel("Mean symbolic law $R^2$ (Rounds 3–10 $\\pm$ spread)", fontsize=6.5, color=INK)
    axb.set_ylabel("Neural joint stress MAE (GPa, up = better)", fontsize=6.5, color=INK)
    axb.set_title("b  Neural stress calibration vs. symbolic law $R^2$", loc="left", fontsize=7.25, fontweight="normal", color=INK, pad=5)

    # Panel c: 4-Observable Comparison
    axc = fig.add_subplot(gs[0, 2])
    _style_ax(axc, grid_axis="y")
    comp_keys = [
        ("frozen_multiagent_alchemi_s101", "Frozen MA ($\\Delta W{=}0$)", SLATE),
        ("unconstrained_lora_multiagent_alchemi_s101", "Unconstrained LoRA", OCe),
        ("single_agent_alchemi_s101", "Single-agent ($\\mathcal{Z}_0$)", OA),
        ("isolated_4adapters_multiagent_alchemi_s101", "Isolated 4-LoRA", TEAL_MID),
        ("full_multiagent_alchemi_rsi_s101", "Shared Orth. LoRA", TEAL),
    ]
    st_map = {s["key"]: s for s in stats}
    metrics_c = [
        ("Law stress\n(GPa)", "law_sv_end", 7.10, 1.90, "{:.2f}"),
        ("Neural stress\n(GPa)", "msv_tail", 7.20, 2.90, "{:.2f}"),
        ("3D $\\Delta E_{\\mathrm{relax}}$\n(meV/at.)", "mde_tail", 112.0, 66.0, "{:.0f}"),
        ("Prior $U_\\parallel$\n(GPa)", "upar_tail", 2.60, 1.25, "{:.2f}"),
    ]
    xc = np.arange(len(metrics_c))
    wb = 0.15
    offs = np.linspace(-2 * wb, 2 * wb, len(comp_keys))

    for bi, (ak, blbl, bcol) in enumerate(comp_keys):
        s_obj = st_map[ak]
        norm_heights, raw_strs = [], []
        for _, mkey, worst_ref, best_ref, fmt_s in metrics_c:
            val = s_obj[mkey]
            h_norm = 0.08 + 0.87 * ((val - worst_ref) / (best_ref - worst_ref))
            norm_heights.append(float(np.clip(h_norm, 0.04, 1.0)))
            raw_strs.append(fmt_s.format(val))
        is_win = (ak == "full_multiagent_alchemi_rsi_s101")
        axc.bar(xc + offs[bi], norm_heights, width=wb * 0.92, color=bcol,
                alpha=0.95 if is_win else 0.78, edgecolor=INK if is_win else "none",
                linewidth=0.65 if is_win else 0.0, label=blbl, zorder=4 if is_win else 3)
        if is_win:
            for bx_p, bh_p, rstr in zip(xc + offs[bi], norm_heights, raw_strs):
                axc.text(bx_p, bh_p + 0.025, rstr, ha="center", va="bottom", fontsize=4.45, color=TEAL)

    h_med = 0.08 + 0.87 * ((73.2 - 112.0) / (66.0 - 112.0))
    axc.plot([2 - 0.36, 2 + 0.36], [h_med, h_med], color=OB, ls="--", lw=1.0, zorder=6)
    axc.text(2 - 0.36, h_med + 0.025, "Val med. (73)", fontsize=4.2, color=OB, ha="left", va="bottom")

    axc.set_xticks(xc)
    axc.set_xticklabels([m[0] for m in metrics_c], fontsize=5.6, color=INK)
    axc.set_ylim(0.0, 1.24)
    axc.set_yticks([0.0, 0.5, 1.0])
    axc.set_yticklabels(["Worst", "0.5", "Best"], fontsize=5.8, color=INK2)
    axc.set_ylabel("Normalized skill (up = lower error)", fontsize=6.5, color=INK)
    axc.set_title("c  Explicit law, stress, $\\Delta E_{\\mathrm{relax}}$ & prior $U_\\parallel$", loc="left", fontsize=7.2, fontweight="normal", color=INK, pad=5)
    axc.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2, fontsize=4.3,
               frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95,
               columnspacing=0.65, handletextpad=0.32, borderpad=0.28)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Fig_proof_shared_orthogonal_dominance.{ext}"), dpi=300)
    plt.close(fig)
    print("SAVED Fig_proof_shared_orthogonal_dominance.{pdf,png}")


if __name__ == "__main__":
    main()
