"""
Generates the unified 9-panel (`3x3`) flagship Figure 10 (`v3.2`):
`Fig_multiagent_alchemi.{pdf,png}` (and `Fig_proposed_multiagent_alchemi.{pdf,png}`)
using the exact visual style and mineral color palette of `main.pdf`:
  - Row 1 (`a-c`): Self-organizing epistemic discovery network at Round 0, Round 4, Round 10
  - Row 2 (`d-f`): 10-round 150-crystal Joint Stress MAE across all 6 neural arms + explicit
    Shared Symbolic Law (`d`), autonomous symbolic law R^2 + full frontier NLL trajectory (`e`),
    and 5-regime stress-only defect breakdown (Gen 7-10 bars + Gen-10 markers) (`f`)
  - Row 3 (`g-i`): 6-arm neural + symbolic law comparison — ranked neural joint stress MAE
    (Gen 7-10 spread, 1 run) alongside explicit Gen-10 symbolic law stress stars (`g`),
    2D joint neural stress + Rounds 3-10 symbolic law R^2 frontier (`h`), and 4-metric
    comparison across symbolic law stress, neural stress, 3D dE_relax (with 73.2 meV/atom
    val-median baseline), and equilibrium prior U_|| (`i`).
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
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_discovery_animations_v3 import EpistemicNetworkSim, get_theme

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


def _capture_network_snapshots() -> dict[int, dict]:
    th = get_theme("light")
    sim = EpistemicNetworkSim(box_x0=0.0, box_y0=0.0, box_w=1124.0, box_h=790.0, th=th)
    snaps = {}
    for f_idx in range(740):
        if f_idx < 60:
            cur_rnd, sub_p = 0, 0.0
        elif f_idx < 660:
            u = (f_idx - 60) / 60.0
            cur_rnd = min(10, int(np.floor(u)) + 1)
            sub_p = u - np.floor(u)
        else:
            cur_rnd, sub_p = 10, 0.99
        sim.trigger_round_events(cur_rnd, sub_p)
        sim.step_physics()
        if f_idx in (45, 295, 720):
            rk = 0 if f_idx == 45 else (4 if f_idx == 295 else 10)
            snaps[rk] = {
                "cx": sim.cx, "cy": sim.cy,
                "nodes": [dict(n) for n in sim.nodes if n["kind"] != "rejected"],
                "edges": [dict(e) for e in sim.edges],
            }
    return snaps


def _style_ax(ax, grid_axis: str = "both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.4, width=0.6, length=2.6)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.45, alpha=0.76, zorder=0)


def main():
    results_json = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    data = json.load(open(results_json, "r", encoding="utf-8"))
    arms = data["arms"]
    snaps = _capture_network_snapshots()

    ma_arm = arms["full_multiagent_alchemi_rsi_s101"]
    n_final_dim = ma_arm["trajectory"][-1]["basis_dim"]

    fig = plt.figure(figsize=(10.9, 9.30), dpi=300)
    gs = fig.add_gridspec(
        3, 3, height_ratios=[1.03, 1.00, 1.00],
        hspace=0.36, wspace=0.29,
        left=0.098, right=0.980, top=0.935, bottom=0.062,
    )

    # ==================================================================
    # Row 1 (a-c): Self-Organizing Epistemic Discovery Network Snapshots
    # ==================================================================
    snap_specs = [
        (0, "a  Round 0: Macroscopic prior $\\mathcal{Z}_0$ ($5$ features)"),
        (4, "b  Round 4: 3D probes $\\phi_k$ & symbolic invariants emerge"),
        (10, f"c  Round 10: Consolidated ${n_final_dim}$D discovery graph"),
    ]
    cryst_pal = {
        "cryst:void_clusters": TEAL,
        "cryst:interstitials": OA,
        "cryst:hea_sro": TEAL_MID,
        "cryst:planar_slip_comp": OB,
        "cryst:bcc_refractory": SLATE,
    }

    for col_i, (rk, title_s) in enumerate(snap_specs):
        ax = fig.add_subplot(gs[0, col_i])
        ax.set_facecolor("#FAFCFB")
        st = snaps[rk]
        id_map = {n["id"]: n for n in st["nodes"]}

        for rr in (102, 188, 276):
            ax.add_patch(plt.Circle((st["cx"], -st["cy"]), rr, fill=False, ec="#E2EAE6", lw=0.55, zorder=0))

        for ed in st["edges"]:
            na, nb = id_map.get(ed["src"]), id_map.get(ed["dst"])
            if na is None or nb is None:
                continue
            kd_e = ed["kind"]
            if kd_e in ("inst_core", "inst_bridge"):
                ce, lwe, ale = TEAL, 1.15, 0.85
            elif kd_e == "probe_link":
                ce, lwe, ale = TEAL_MID, 0.55, 0.42
            elif "law" in kd_e:
                ce, lwe, ale = TEAL_MID, 0.78, 0.65
            elif kd_e == "backbone":
                ce, lwe, ale = "#9AA8A3", 0.88, 0.65
            else:
                ce, lwe, ale = "#C2CECA", 0.52, 0.55
            ax.plot([na["x"], nb["x"]], [-na["y"], -nb["y"]], color=ce, lw=lwe, alpha=ale, zorder=1)

        nc = id_map["consol"]
        for bi in range(1, rk + 1):
            ax.add_patch(plt.Circle((nc["x"], -nc["y"]), 24 + bi * 2.5, fill=False, ec=OA, lw=0.62, alpha=0.55, ls="--", zorder=2))

        inst_idx = 0
        for n in st["nodes"]:
            x, y = n["x"], -n["y"]
            kd = n["kind"]
            if kd == "oracle":
                ax.scatter([x], [y], s=135, color=OA, edgecolors=INK, linewidths=0.85, zorder=6)
                ax.text(x, y + 34, "ALCHEMI 3D oracle", fontsize=5.5, ha="center", va="bottom", color=INK,
                        bbox=dict(boxstyle="round,pad=0.13", fc="#FAFCFB", ec="none", alpha=0.88), zorder=7)
            elif kd == "agent":
                col_ag = {"exp": SLATE, "micro": TEAL, "theo": TEAL_MID, "consol": OA}.get(n["id"], SLATE)
                ax.scatter([x], [y], s=82, color=col_ag, edgecolors=INK, linewidths=0.8, zorder=6)
                lbl_ag = {
                    "exp": "Experimentalist",
                    "micro": "3D Microscopist",
                    "theo": "Symbolic Theorist",
                    "consol": "Predictor & LoRA ($\\mathcal{Z}_t \\oplus \\Delta\\mathcal{Z}$)",
                }[n["id"]]
                if n["id"] == "consol":
                    ax.text(x + 78, y + 62, lbl_ag, fontsize=5.2, ha="right", va="center", color=INK,
                            bbox=dict(boxstyle="round,pad=0.1", fc="#FAFCFB", ec="none", alpha=0.86), zorder=8)
                elif n["id"] == "exp":
                    ax.text(x - 35, y + 30, lbl_ag, fontsize=5.4, ha="left", va="center", color=INK,
                            bbox=dict(boxstyle="round,pad=0.1", fc="#FAFCFB", ec="none", alpha=0.86), zorder=8)
                elif n["id"] == "micro":
                    ax.text(x - 35, y - 28, lbl_ag, fontsize=5.4, ha="left", va="center", color=INK,
                            bbox=dict(boxstyle="round,pad=0.1", fc="#FAFCFB", ec="none", alpha=0.86), zorder=8)
                else:
                    ax.text(x + 42, y - 28, lbl_ag, fontsize=5.4, ha="right", va="center", color=INK,
                            bbox=dict(boxstyle="round,pad=0.1", fc="#FAFCFB", ec="none", alpha=0.86), zorder=8)
            elif kd == "instrument":
                inst_idx += 1
                ax.scatter([x], [y], s=86, marker="h", color=TEAL, edgecolors=INK, linewidths=0.8, zorder=7)
                ax.text(x, y - 24, f"$\\phi_{{{inst_idx}}}$", fontsize=6.1, ha="center", va="top", color=TEAL,
                        bbox=dict(boxstyle="round,pad=0.1", fc="#FAFCFB", ec="none", alpha=0.85), zorder=8)
            elif kd == "law":
                ax.scatter([x], [y], s=26, marker="D", color=TEAL_MID, edgecolors=INK, linewidths=0.4, alpha=0.92, zorder=5)
            elif kd == "z0":
                ax.scatter([x], [y], s=20, color=SLATE, edgecolors="white", linewidths=0.4, zorder=4)
            else:
                cc = cryst_pal.get(kd, SLATE)
                ax.scatter([x], [y], s=14, color=cc, alpha=0.86, edgecolors="white", linewidths=0.3, zorder=3)

        nv, ne = len(st["nodes"]), len(st["edges"])
        ax.text(0.03, 0.04, f"$|V|={nv},\\;|E|={ne}$", transform=ax.transAxes, fontsize=5.6, color=INK,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=GRID, lw=0.55), zorder=9)
        ax.set_xlim(st["cx"] - 445, st["cx"] + 465)
        ax.set_ylim(-st["cy"] - 305, -st["cy"] + 340)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#B8C2BE"); sp.set_linewidth(0.6)
        ax.set_title(title_s, loc="left", fontsize=7.15, fontweight="normal", color=INK, pad=4)

        if col_i == 0:
            leg_h = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor=OA, markeredgecolor=INK, markersize=5.2, label="NVIDIA ALCHEMI 3D oracle"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, markeredgecolor=INK, markersize=4.8, label="Specialist agent hub"),
                Line2D([0], [0], marker="h", color="w", markerfacecolor=TEAL, markeredgecolor=INK, markersize=5.2, label="Invented 3D descriptor $\\phi_k$"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL_MID, markeredgecolor=INK, markersize=4.2, label="Symbolic invariant $\\psi_m$"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor=OB, markersize=4.0, label="Evaluated 108/128-atom supercell"),
            ]
            fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.535, 0.991), ncol=5,
                       fontsize=5.5, frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.96,
                       handletextpad=0.3, columnspacing=1.05, borderpad=0.30)

    def _xy(k, fn):
        tr = arms[k]["trajectory"]
        return np.array([x["generation"] for x in tr]), np.array([fn(x) for x in tr], dtype=float)

    # ==================================================================
    # Row 2 (d-f): Joint Stress Trajectories, Symbolic Law R^2 & Stress-Only Regimes
    # ==================================================================
    axd = fig.add_subplot(gs[1, 0])
    _style_ax(axd)
    m_fn = lambda s: s["u_perp"]["mae_joint_GPa"]
    hooke_sv = 6.8933
    axd.axhline(hooke_sv, color=INK2, ls=":", lw=0.85, label="Linear Hooke (6.89 GPa)")

    arm_d_specs = [
        ("multiagent_no_alchemi_selfplay_s101", OB, "--s", 1.15, 2.8, "MA w/o ALCHEMI"),
        ("frozen_multiagent_alchemi_s101", SLATE, "--^", 1.15, 2.9, "Frozen MA ($\\Delta W = 0$)"),
        ("unconstrained_lora_multiagent_alchemi_s101", OCe, ":v", 1.2, 2.9, "Unconst. stream LoRA"),
        ("isolated_4adapters_multiagent_alchemi_s101", TEAL_MID, "-P", 1.25, 3.0, "Isolated 4-LoRA MA"),
        ("single_agent_alchemi_s101", OA, "-.d", 1.25, 3.0, "Single-agent ($\\mathcal{Z}_0$)"),
        ("full_multiagent_alchemi_rsi_s101", TEAL, "-o", 1.5, 3.3, "Shared Orth. neural"),
    ]
    for ak, col, fmt, lw, ms, base_lbl in arm_d_specs:
        g, y = _xy(ak, m_fn)
        axd.plot(g, y, fmt, color=col, lw=lw, ms=ms, label=f"{base_lbl} ({y[7:].mean():.2f})",
                 zorder=5 if ak.startswith("full_") else 4)

    g_law, y_law = _xy("full_multiagent_alchemi_rsi_s101", lambda s: s["theorist_agent"]["ood_law_mae_GPa"])
    axd.plot(g_law, y_law, "-*", color="#0A4F3C", lw=1.45, ms=4.8,
             label=f"Shared explicit law ({y_law[-1]:.2f})", zorder=6)

    g_ma, y_ma = _xy("full_multiagent_alchemi_rsi_s101", m_fn)
    axd.fill_between(g_ma, y_law, y_ma, where=(y_ma >= y_law), color=TEAL, alpha=0.10, zorder=2)
    axd.set_ylim(1.55, 11.75)
    axd.set_xlabel("Discovery generation $t$ ($16$ ALCHEMI supercells/gen)", fontsize=6.5, color=INK)
    axd.set_ylabel("Unseen 150-crystal joint stress MAE (GPa)", fontsize=6.5, color=INK)
    axd.set_title("d  Explicit law (2.10 GPa) & neural LoRA calibration", loc="left", fontsize=7.1, fontweight="normal", color=INK, pad=4)
    axd.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), ncol=2, fontsize=4.05, frameon=True,
               facecolor="white", edgecolor=GRID, framealpha=0.96, labelspacing=0.28,
               columnspacing=0.55, handletextpad=0.3, borderpad=0.26)

    # Panel e: Autonomous Un-Hinted 3D Symbolic Law R^2 + Full Frontier NLL Trajectory
    axe = fig.add_subplot(gs[1, 1])
    _style_ax(axe)
    g_t, r2_ma = _xy("full_multiagent_alchemi_rsi_s101", lambda s: s["theorist_agent"]["ood_law_r2"])
    _, r2_fr = _xy("frozen_multiagent_alchemi_s101", lambda s: s["theorist_agent"]["ood_law_r2"])
    g_iso, r2_iso = _xy("isolated_4adapters_multiagent_alchemi_s101", lambda s: s["theorist_agent"]["ood_law_r2"])
    _, r2_unc = _xy("unconstrained_lora_multiagent_alchemi_s101", lambda s: s["theorist_agent"]["ood_law_r2"])

    axe.axhline(0.028, color=INK2, ls=":", lw=0.8, label="Macroscopic Hooke ($R^2{=}0.03$)")
    axe.plot(g_t, r2_fr, "--^", color=SLATE, lw=1.15, ms=2.9, label=f"Frozen MA (R3–10: {r2_fr[3:].mean():.2f}; end {r2_fr[-1]:.2f})", zorder=4)
    axe.plot(g_t, r2_unc, ":v", color=OCe, lw=1.15, ms=2.9, label=f"Unconst. LoRA (R3–10: {r2_unc[3:].mean():.2f}; end {r2_unc[-1]:.2f})", zorder=4.2)
    axe.plot(g_iso, r2_iso, "-P", color=TEAL_MID, lw=1.25, ms=3.1, label=f"Isolated 4-LoRA (R3–10: {r2_iso[3:].mean():.2f}; end {r2_iso[-1]:.2f})", zorder=4.5)
    axe.plot(g_t, r2_ma, "-o", color=TEAL, lw=1.55, ms=3.5, label=f"Shared Orth. (R3–10: {r2_ma[3:].mean():.2f}; end {r2_ma[-1]:.2f})", zorder=5)
    axe.fill_between(g_t, r2_iso, r2_ma, where=(r2_ma >= r2_iso), color=TEAL, alpha=0.10, zorder=2)

    acc_cnt = 0
    for tr_step in ma_arm["trajectory"]:
        if tr_step["microscopist_agent"].get("accepted"):
            acc_cnt += 1
            if acc_cnt <= 3:
                gt_i = tr_step["generation"]
                yv_i = tr_step["theorist_agent"]["ood_law_r2"]
                dx_a, dy_a = (0, 8) if gt_i < 10 else (-6, 8)
                axe.annotate(f"$+\\phi_{{{acc_cnt}}}$", (gt_i, yv_i), xytext=(dx_a, dy_a),
                             textcoords="offset points", ha="center", fontsize=4.9, color=TEAL,
                             arrowprops=dict(arrowstyle="-", lw=0.45, color=TEAL))

    axe.set_xlim(-0.4, 10.6)
    axe.set_ylim(-0.20, 1.12)
    axe.set_xlabel("Discovery generation $t$ (un-hinted code synthesis)", fontsize=6.5, color=INK)
    axe.set_ylabel("Unseen 150-crystal symbolic law $R^2$", fontsize=6.6, color=INK)
    axe.set_title("e  Symbolic law $R^2$ & full frontier NLL trajectory", loc="left", fontsize=7.1, fontweight="normal", color=INK, pad=4)
    axe.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=4.15, frameon=True,
               facecolor="white", edgecolor=GRID, framealpha=0.96, labelspacing=0.30, borderpad=0.26)

    ax_nll = inset_axes(axe, width="41%", height="27%", loc="lower right",
                        bbox_to_anchor=(0.0, 0.05, 0.98, 0.90), bbox_transform=axe.transAxes, borderpad=0.3)
    ax_nll.set_facecolor("white")
    for ak, col, ls in [
        ("frozen_multiagent_alchemi_s101", SLATE, "--"),
        ("single_agent_alchemi_s101", OA, "-."),
        ("full_multiagent_alchemi_rsi_s101", TEAL, "-"),
    ]:
        gn, yn = _xy(ak, lambda s: s["u_perp"]["nll"])
        ax_nll.plot(gn, yn, ls=ls, color=col, lw=1.05)
    ax_nll.set_title("Frontier NLL (0.77→0.72→0.89)", fontsize=4.2, fontweight="normal", color=INK, pad=1.5)
    ax_nll.tick_params(labelsize=3.9, colors=INK2, length=1.6, width=0.5)
    ax_nll.spines["top"].set_visible(False); ax_nll.spines["right"].set_visible(False)
    ax_nll.spines["left"].set_color("#B8C2BE"); ax_nll.spines["bottom"].set_color("#B8C2BE")

    # Panel f: 5-Regime Stress-Only Breakdown (Gen 7-10 Bars + Gen-10 Open Circles)
    axf = fig.add_subplot(gs[1, 2])
    _style_ax(axf, grid_axis="y")
    reg_keys = ["void_clusters", "hea_sro", "bcc_refractory", "interstitials", "planar_slip_comp"]
    reg_lbls = ["Void\nclusters", "MPEA\n+ SRO", "BCC\nrefract.", "Octa/dumb.\ninterstit.", "Planar\nslip"]
    xi = np.arange(len(reg_keys))
    wb = 0.20

    bar_max = 1.0
    for off, k, col, lbl in [
        (-1.5 * wb, "multiagent_no_alchemi_selfplay_s101", OB, "MA w/o ALCHEMI"),
        (-0.5 * wb, "frozen_multiagent_alchemi_s101", SLATE, "Frozen MA ($\\Delta W = 0$)"),
        ( 0.5 * wb, "single_agent_alchemi_s101", OA, "Single-agent ($\\mathcal{Z}_0$)"),
        ( 1.5 * wb, "full_multiagent_alchemi_rsi_s101", TEAL, "Shared Orth. LoRA MA"),
    ]:
        tail = list(arms[k]["trajectory"][7:11])
        g10_reg = arms[k]["trajectory"][10]["u_perp"]["regime_mae_GPa"]
        vals = [float(np.mean([t["u_perp"]["regime_mae_GPa"][rk] for t in tail])) for rk in reg_keys]
        v10 = [float(g10_reg[rk]) for rk in reg_keys]
        bar_max = max(bar_max, max(vals), max(v10))
        axf.bar(xi + off, vals, width=wb, color=col, alpha=0.90, label=lbl, zorder=3)
        axf.scatter(xi + off, v10, s=11, marker="o", facecolor="white", edgecolor=INK, linewidths=0.55, zorder=5)

    axf.scatter([], [], s=12, marker="o", facecolor="white", edgecolor=INK, linewidths=0.55, label="Gen-10 stress MAE")
    axf.set_ylim(0, bar_max * 1.38)
    axf.set_xticks(xi)
    axf.set_xticklabels(reg_lbls, fontsize=5.6, color=INK)
    axf.set_ylabel("Joint stress MAE (GPa)", fontsize=6.6, color=INK)
    axf.set_title("f  Per-regime stress MAE (Gen 7–10 bars & Gen 10)", loc="left", fontsize=7.1, fontweight="normal", color=INK, pad=4)
    axf.legend(loc="upper left", fontsize=4.25, frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95, labelspacing=0.30)

    # ==================================================================
    # Row 3 (g-i): Neural Stress + Explicit Law Comparison, Frontier, 4-Metric View
    # ==================================================================
    specs_dom = [
        ("multiagent_no_alchemi_selfplay_s101", "w/o ALCHEMI", "MA w/o ALCHEMI", OB, "s", False),
        ("frozen_multiagent_alchemi_s101", "Frozen MA", "Frozen MA", SLATE, "^", True),
        ("unconstrained_lora_multiagent_alchemi_s101", "Unconst. LoRA", "Unconst. LoRA MA", OCe, "v", True),
        ("isolated_4adapters_multiagent_alchemi_s101", "Isolated 4-LoRA", "Isolated 4-LoRA MA", TEAL_MID, "P", True),
        ("single_agent_alchemi_s101", "Single ($\\mathcal{Z}_0$)", "Single-agent ($\\mathcal{Z}_0$)", OA, "d", False),
        ("full_multiagent_alchemi_rsi_s101", "Shared Orth.", "Shared Orth. LoRA MA", TEAL, "o", True),
    ]
    stats = []
    for ak, ylbl, short_lbl, col, mk, has_law in specs_dom:
        tr = arms[ak]["trajectory"]
        msv = np.array([x["u_perp"]["mae_joint_GPa"] for x in tr], dtype=float)
        m3d = np.array([x["u_perp"]["mae_3d_GPa"] for x in tr], dtype=float)
        mde = np.array([x["u_perp"]["mae_dE_meV"] for x in tr], dtype=float)
        upar = np.array([x["u_parallel"]["mae_3d_GPa"] for x in tr], dtype=float)
        law_r2 = np.array([x["theorist_agent"]["ood_law_r2"] if "theorist_agent" in x else 0.028 for x in tr], dtype=float)
        law_sv = float(tr[-1]["theorist_agent"]["ood_law_mae_GPa"])
        stats.append({
            "key": ak, "ylbl": ylbl, "short": short_lbl, "color": col, "marker": mk, "has_law": has_law,
            "msv_tail": float(msv[7:].mean()), "msv_sd": float(msv[7:].std()), "msv_best": float(msv.min()),
            "m3d_tail": float(m3d[7:].mean()), "mde_tail": float(mde[7:].mean()),
            "upar_tail": float(upar[7:].mean()),
            "law_sv_end": law_sv,
            "law_auc": float(law_r2[3:].mean()), "law_sd": float(law_r2[3:].std()),
        })

    # Panel g: Neural Joint Stress MAE (Gen 7-10 spread, 1 run) + Explicit Symbolic Law Stars
    axg = fig.add_subplot(gs[2, 0])
    _style_ax(axg, grid_axis="x")
    ys = np.arange(len(stats))[::-1]
    axg.axvline(hooke_sv, color=INK2, ls=":", lw=0.8, zorder=1)
    axg.text(hooke_sv - 0.08, 5.40, "Hooke (6.89)", fontsize=4.4, color=INK2, ha="right", va="bottom")
    axg.axhspan(-0.44, 0.44, color="#E7F3EE", alpha=0.85, zorder=0.5)

    for idx, st_i in enumerate(stats):
        yi = ys[idx]
        is_win = (st_i["key"] == "full_multiagent_alchemi_rsi_s101")
        axg.barh(yi, st_i["msv_tail"], height=0.54, color=st_i["color"],
                 alpha=0.90 if is_win else 0.76, edgecolor=INK if is_win else "none",
                 linewidth=0.75 if is_win else 0.0, zorder=3)
        axg.errorbar(st_i["msv_tail"], yi, xerr=st_i["msv_sd"], fmt="none",
                     ecolor=INK, elinewidth=0.85, capsize=2.3, capthick=0.75, zorder=5)
        if st_i["has_law"]:
            axg.scatter([st_i["law_sv_end"]], [yi], marker="*", s=46 if is_win else 34,
                        facecolor="#FFF7CC" if is_win else "white", edgecolor=INK, linewidths=0.7, zorder=7)
        lbl_g = (
            f"{st_i['msv_tail']:.2f} (law {st_i['law_sv_end']:.2f})"
            if st_i["has_law"] else f"{st_i['msv_tail']:.2f}$\\pm${st_i['msv_sd']:.2f}"
        )
        axg.text(st_i["msv_tail"] + st_i["msv_sd"] + 0.12, yi, lbl_g,
                 va="center", ha="left", fontsize=4.55, color=TEAL if is_win else INK,
                 bbox=dict(boxstyle="round,pad=0.08", fc="#EEF5F2", ec=TEAL_MID, lw=0.4) if is_win else None)

    axg.set_yticks(ys)
    axg.set_yticklabels([s["ylbl"] for s in stats], fontsize=5.35, color=INK)
    axg.set_xlim(1.75, 9.75)
    axg.set_ylim(-0.58, 5.68)
    axg.set_xlabel("Joint stress MAE (GPa; bars Gen 7–10, $\\star$ Gen-10 law)", fontsize=6.2, color=INK)
    axg.set_title("g  Neural stress vs. explicit symbolic law ($\\star$)", loc="left", fontsize=7.1, fontweight="normal", color=INK, pad=4)
    leg_g = [
        Line2D([0], [0], color=TEAL, lw=4.5, label="Neural (Gen 7–10 $\\pm$ spread)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FFF7CC", markeredgecolor=INK, markersize=6.2, label="Explicit symbolic law"),
    ]
    axg.legend(handles=leg_g, loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=4.25,
               frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.96, borderpad=0.26)

    # Panel h: 2D Joint Neural Stress + Symbolic Law R^2 (Rounds 3-10) Frontier
    axh = fig.add_subplot(gs[2, 1])
    _style_ax(axh)
    axh.fill_between([0.52, 0.72], [2.75, 2.75], [3.55, 3.55], color="#E4F1EC", alpha=0.72, zorder=0.5)
    axh.text(0.705, 2.86, "Joint neural\n+ law frontier", fontsize=4.45, color=TEAL, ha="right", va="top")

    offsets_h = {
        "multiagent_no_alchemi_selfplay_s101": (7, -3, "left", "center"),
        "frozen_multiagent_alchemi_s101": (-10, -10, "right", "top"),
        "unconstrained_lora_multiagent_alchemi_s101": (-10, -10, "right", "top"),
        "single_agent_alchemi_s101": (8, 3, "left", "center"),
        "isolated_4adapters_multiagent_alchemi_s101": (-12, -13, "right", "top"),
        "full_multiagent_alchemi_rsi_s101": (-15, -2, "right", "center"),
    }
    for st_i in stats:
        xv, xs = st_i["law_auc"], st_i["law_sd"]
        yv, ys_e = st_i["msv_tail"], st_i["msv_sd"]
        is_win = (st_i["key"] == "full_multiagent_alchemi_rsi_s101")
        axh.errorbar(xv, yv, xerr=xs, yerr=ys_e, fmt="none", ecolor=st_i["color"],
                     elinewidth=0.9, capsize=2.2, alpha=0.85, zorder=4)
        axh.scatter([xv], [yv], s=56 if is_win else 40, marker=st_i["marker"],
                    facecolor=st_i["color"], edgecolor=INK, linewidths=0.85 if is_win else 0.65, zorder=6)
        dx_t, dy_t, ha_t, va_t = offsets_h[st_i["key"]]
        axh.annotate(
            st_i["short"], (xv, yv), xytext=(dx_t, dy_t), textcoords="offset points",
            fontsize=4.55 if is_win else 4.35, color=TEAL if is_win else INK, ha=ha_t, va=va_t,
            arrowprops=dict(arrowstyle="-", lw=0.42, color=st_i["color"]),
            bbox=dict(boxstyle="round,pad=0.10", fc="#EEF5F2" if is_win else "white",
                      ec=TEAL_MID if is_win else "none", lw=0.4, alpha=0.92),
        )
    axh.set_xlim(-0.04, 0.72)
    axh.set_ylim(8.45, 2.70)
    axh.set_xlabel("Mean symbolic law $R^2$ (Rounds 3–10 $\\pm$ spread)", fontsize=6.4, color=INK)
    axh.set_ylabel("Neural joint stress MAE (GPa, up = better)", fontsize=6.4, color=INK)
    axh.set_title("h  Neural stress calibration vs. symbolic law $R^2$", loc="left", fontsize=7.1, fontweight="normal", color=INK, pad=4)

    # Panel i: 4-Observable Comparison (Law Stress, Neural Stress, dE_relax w/ 73.2 median, Prior U_||)
    axi = fig.add_subplot(gs[2, 2])
    _style_ax(axi, grid_axis="y")
    comp_keys = [
        ("frozen_multiagent_alchemi_s101", "Frozen MA ($\\Delta W{=}0$)", SLATE),
        ("unconstrained_lora_multiagent_alchemi_s101", "Unconst. LoRA", OCe),
        ("single_agent_alchemi_s101", "Single-agent ($\\mathcal{Z}_0$)", OA),
        ("isolated_4adapters_multiagent_alchemi_s101", "Isolated 4-LoRA", TEAL_MID),
        ("full_multiagent_alchemi_rsi_s101", "Shared Orth. LoRA", TEAL),
    ]
    st_map = {s["key"]: s for s in stats}
    metrics_i = [
        ("Law stress\n(GPa)", "law_sv_end", 7.10, 1.90, "{:.2f}"),
        ("Neural stress\n(GPa)", "msv_tail", 7.20, 2.90, "{:.2f}"),
        ("3D $\\Delta E_{\\mathrm{relax}}$\n(meV/at.)", "mde_tail", 112.0, 66.0, "{:.0f}"),
        ("Prior $U_\\parallel$\n(GPa)", "upar_tail", 2.60, 1.25, "{:.2f}"),
    ]
    xc = np.arange(len(metrics_i))
    wb_i = 0.15
    offs_i = np.linspace(-2 * wb_i, 2 * wb_i, len(comp_keys))

    for bi, (ak, blbl, bcol) in enumerate(comp_keys):
        s_obj = st_map[ak]
        norm_heights, raw_strs = [], []
        for _, mkey, worst_ref, best_ref, fmt_s in metrics_i:
            val = s_obj[mkey]
            h_norm = 0.08 + 0.87 * ((val - worst_ref) / (best_ref - worst_ref))
            norm_heights.append(float(np.clip(h_norm, 0.04, 1.0)))
            raw_strs.append(fmt_s.format(val))
        is_win = (ak == "full_multiagent_alchemi_rsi_s101")
        axi.bar(xc + offs_i[bi], norm_heights, width=wb_i * 0.92, color=bcol,
                alpha=0.95 if is_win else 0.78, edgecolor=INK if is_win else "none",
                linewidth=0.65 if is_win else 0.0, label=blbl, zorder=4 if is_win else 3)
        if is_win:
            for bx_p, bh_p, rstr in zip(xc + offs_i[bi], norm_heights, raw_strs):
                axi.text(bx_p, bh_p + 0.02, rstr, ha="center", va="bottom", fontsize=4.35, color=TEAL)

    # Mark the validation-median baseline (73.2 meV/atom) across the dE_relax cluster (xc = 2)
    h_med = 0.08 + 0.87 * ((73.2 - 112.0) / (66.0 - 112.0))
    axi.plot([2 - 0.36, 2 + 0.36], [h_med, h_med], color=OB, ls="--", lw=0.95, zorder=6)
    axi.text(2 - 0.36, h_med + 0.025, "Val med. (73)", fontsize=4.0, color=OB, ha="left", va="bottom")

    axi.set_xticks(xc)
    axi.set_xticklabels([m[0] for m in metrics_i], fontsize=5.45, color=INK)
    axi.set_ylim(0.0, 1.25)
    axi.set_yticks([0.0, 0.5, 1.0])
    axi.set_yticklabels(["Worst", "0.5", "Best"], fontsize=5.6, color=INK2)
    axi.set_ylabel("Normalized skill (up = lower error)", fontsize=6.4, color=INK)
    axi.set_title("i  Explicit law, stress, $\\Delta E_{\\mathrm{relax}}$ & prior $U_\\parallel$", loc="left", fontsize=7.1, fontweight="normal", color=INK, pad=4)
    axi.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2, fontsize=4.15,
               frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95,
               columnspacing=0.62, handletextpad=0.30, borderpad=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Fig_multiagent_alchemi.{ext}"), dpi=300)
    plt.close(fig)
    print("SAVED 3x3 Fig_multiagent_alchemi.{pdf,png}")


if __name__ == "__main__":
    main()
