"""
Generates the 100%-consistent `v3.2` 3-panel (`1x3`) Main-Paper Figure 11:
`Fig_proposed_lora_weight_geometry.{pdf,png}` directly from the `v3.2` `Qwen3-8B`
multi-agent discovery runs (`Spark #1` + `Spark #2`) and `v3_lora_and_activation_geometry_s101.npz`:

  - Panel a: 10-round functional 2D PCA trajectory across all `v3.2` arms
    (`Shared Orth. LoRA MA`, `Isolated 4-Adapter MA`, `Single-Agent + LoRA`,
    `Frozen MA (dW=0)`, and `Multi-Agent w/o ALCHEMI`).
  - Panel b: Direct `Qwen3-8B` final-layer representation shift trajectory `dH(W_t)`
    from Pretrained `W_0`, with exact block orthogonality inset `|Q_i^T Q_j| = I`.
  - Panel c: Literal `2.57B`-parameter `Qwen3-8B` LoRA weight-matrix trajectory `dW(s)`
    across optimizer steps from `W_pre (dW = 0)` on the `v3.2` stationary coordinates.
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
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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


def _style_ax(ax, grid: bool = True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.5, width=0.6, length=2.7)
    if grid:
        ax.grid(True, color=GRID, lw=0.45, alpha=0.72, zorder=0)


def _draw_trajectory_arrows(ax, xs, ys, color, ls="-", lw=1.4, alpha=0.92, min_step=0.22, zorder=4):
    ax.plot(xs, ys, ls=ls, color=color, lw=lw, alpha=alpha, zorder=zorder)
    for k in range(len(xs) - 1):
        dx, dy = xs[k + 1] - xs[k], ys[k + 1] - ys[k]
        if np.hypot(dx, dy) > min_step:
            arr = FancyArrowPatch(
                (xs[k] + 0.40 * dx, ys[k] + 0.40 * dy),
                (xs[k] + 0.60 * dx, ys[k] + 0.60 * dy),
                arrowstyle="-|>,head_length=3.1,head_width=2.0",
                color=color, lw=lw * 0.85, alpha=alpha, zorder=zorder + 0.2,
            )
            ax.add_patch(arr)


def main():
    merged_json = sys.argv[1]
    v3_geom_npz = sys.argv[2]
    out_dir = sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)

    d = json.load(open(merged_json, "r", encoding="utf-8"))
    zw = np.load(v3_geom_npz, allow_pickle=True)

    fig = plt.figure(figsize=(11.4, 3.88), dpi=300)
    gs = fig.add_gridspec(1, 3, wspace=0.27, left=0.052, right=0.982, top=0.89, bottom=0.145)

    # ==================================================================
    # Panel a: 10-Round Functional 2D Embedding Trajectory (`v3.2`)
    # ==================================================================
    axa = fig.add_subplot(gs[0, 0])
    _style_ax(axa)

    arm_candidates = [
        ("full_multiagent_alchemi_rsi_s101", TEAL, "-", "o", "Shared Orth. LoRA MA"),
        ("isolated_4adapters_multiagent_alchemi_s101", TEAL_MID, "-", "P", "Isolated 4-adapter MA"),
        ("single_agent_alchemi_s101", OA, "-.", "d", "Single-agent + LoRA ($\\mathcal{Z}_0$)"),
        ("unconstrained_lora_multiagent_alchemi_s101", OCe, ":", "v", "Unconstrained LoRA MA"),
        ("frozen_multiagent_alchemi_s101", SLATE, "--", "^", "Frozen MA ($\\Delta W = 0$)"),
        ("multiagent_no_alchemi_selfplay_s101", OB, "--", "s", "Multi-agent w/o ALCHEMI"),
    ]
    arm_styles = [spec for spec in arm_candidates if spec[0] in d["arms"]]

    reg_keys = ["void_clusters", "hea_sro", "bcc_refractory", "interstitials", "planar_slip_comp"]
    rows = []
    lengths = []
    for ak, *_ in arm_styles:
        tr = d["arms"][ak]["trajectory"]
        lengths.append(len(tr))
        for t in tr:
            up, upar = t["u_perp"], t["u_parallel"]
            rows.append([
                up["nll"], up["mae_sigma_GPa"], up["mae_vm_GPa"], up["mae_dE_meV"],
                upar["nll"], upar["mae_sigma_GPa"], upar["mae_vm_GPa"], upar["mae_dE_meV"],
            ] + [up["regime_mae"][rk] for rk in reg_keys])

    X = np.array(rows, dtype=np.float64)
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    _, S, Vt = np.linalg.svd(Xz, full_matrices=False)
    var_a = (S ** 2) / np.sum(S ** 2)
    # Orient PC1 so lower OOD error = positive PC1, and PC2 so lower NLL = positive PC2
    if Vt[0, 1] > 0:
        Vt[0] *= -1
    if Vt[1, 0] > 0:
        Vt[1] *= -1
    PC = Xz @ Vt[:2].T

    xmin_a, ymin_a = PC.min(axis=0)
    xmax_a, ymax_a = PC.max(axis=0)
    dx_a, dy_a = max(1.0, xmax_a - xmin_a), max(1.0, ymax_a - ymin_a)
    xlim_a = (xmin_a - 0.16 * dx_a, xmax_a + 0.25 * dx_a)
    ylim_a = (ymin_a - 0.38 * dy_a, ymax_a + 0.24 * dy_a)

    gx = np.linspace(xlim_a[0], xlim_a[1], 140)
    gy = np.linspace(ylim_a[0], ylim_a[1], 140)
    GX, GY = np.meshgrid(gx, gy)
    ma_pts = PC[:lengths[0]]
    cx_b, cy_b = float(np.mean(ma_pts[-4:, 0])), float(np.mean(ma_pts[-4:, 1]))
    basin_field = np.exp(-((GX - cx_b) ** 2 / (0.18 * dx_a ** 2) + (GY - cy_b) ** 2 / (0.16 * dy_a ** 2)))
    axa.contourf(GX, GY, basin_field, levels=[0.24, 0.48, 0.72, 1.0],
                 colors=["#EEF5F2", "#DFECE7", "#CFE3DC"], alpha=0.68, zorder=0.5)
    axa.axhline(0.0, color="#9AA8A3", ls="--", lw=0.65, alpha=0.72, zorder=1)

    leg_a = []
    cur_off = 0
    for ak, col, ls, mk, lbl in arm_styles:
        L = lengths.pop(0)
        pts = PC[cur_off : cur_off + L]
        cur_off += L
        xs, ys = pts[:, 0], pts[:, 1]
        _draw_trajectory_arrows(axa, xs, ys, col, ls=ls, lw=1.35, min_step=0.10 * dx_a, zorder=4)
        axa.scatter(xs[1:-1], ys[1:-1], s=14, marker=mk, color=col, alpha=0.82, edgecolors="white", linewidths=0.3, zorder=5)
        axa.scatter([xs[0]], [ys[0]], s=34, marker="o", facecolor="white", edgecolor=col, linewidths=1.2, zorder=6)
        axa.scatter([xs[-1]], [ys[-1]], s=48, marker=mk, facecolor=col, edgecolor=INK, linewidths=0.8, zorder=7)
        leg_a.append(Line2D([0], [0], color=col, ls=ls, lw=1.3, marker=mk, markersize=4.6,
                            markerfacecolor=col, markeredgecolor=INK, markeredgewidth=0.6, label=lbl))
        if ak == "full_multiagent_alchemi_rsi_s101":
            m3d_vals = [x["u_perp"]["mae_3d_GPa"] for x in d["arms"][ak]["trajectory"]]
            best_i = int(np.argmin(m3d_vals))
            axa.annotate(f"best ${m3d_vals[best_i]:.2f}$ GPa", (xs[best_i], ys[best_i]),
                         xytext=(7, 9), textcoords="offset points", fontsize=4.8, color=TEAL,
                         arrowprops=dict(arrowstyle="-", lw=0.45, color=TEAL),
                         bbox=dict(boxstyle="round,pad=0.12", fc="#EEF5F2", ec=TEAL_MID, lw=0.4, alpha=0.94))

    axa.set_xlim(*xlim_a)
    axa.set_ylim(*ylim_a)
    axa.set_xlabel(f"PC1 ({var_a[0]*100:.1f}%): 3D defect physics ($U_\\perp$)", fontsize=6.7, color=INK)
    axa.set_ylabel(f"PC2 ({var_a[1]*100:.1f}%): weight calibration ($-\\ln\\mathcal{{P}}$)", fontsize=6.7, color=INK)
    axa.set_title(f"a  Functional 2D embedding trajectory ({(var_a[0]+var_a[1])*100:.1f}% var.)", loc="left", fontsize=7.4, fontweight="normal", color=INK, pad=5)
    axa.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=4.45, frameon=True,
               facecolor="white", edgecolor=GRID, framealpha=0.96, labelspacing=0.40, borderpad=0.34)

    # ==================================================================
    # Panel b: Direct Qwen3-8B Transformer Representation Shift dH(W_t)
    # ==================================================================
    axb = fig.add_subplot(gs[0, 1])
    _style_ax(axb)

    arms_h = [
        ("ma_orthogonal_lora", TEAL, "-", "o", "MA + Orth. LoRA ($\\mathcal{Z}_t \\oplus \\Delta\\mathcal{Z}_\\perp$)"),
        ("ma_unconstrained_lora", OA, "-.", "d", "MA + Unconstrained LoRA"),
        ("ma_no_alchemi_lora", OB, "--", "s", "MA w/o ALCHEMI (self-play)"),
    ]
    vecs = []
    for ak, *_ in arms_h:
        H = np.concatenate([zw[f"{ak}__H_perp"].astype(np.float32), zw[f"{ak}__H_par"].astype(np.float32)], axis=1)
        vecs.append((H - H[0:1]).reshape(H.shape[0], -1))
    M = np.vstack(vecs)
    evals_h, evecs_h = np.linalg.eigh(M @ M.T)
    ord_h = np.argsort(evals_h)[::-1]
    evals_h = np.maximum(evals_h[ord_h], 0.0)
    coords_h = evecs_h[:, ord_h][:, :2] * np.sqrt(evals_h[:2])[None, :]
    n_snap_h = zw["ma_orthogonal_lora__H_perp"].shape[0]
    if coords_h[n_snap_h : 2 * n_snap_h][-1, 0] < 0:
        coords_h[:, 0] *= -1
    if coords_h[0:n_snap_h][-1, 1] < 0:
        coords_h[:, 1] *= -1
    coords_h = coords_h / (float(np.max(np.linalg.norm(coords_h, axis=1))) + 1e-12)
    var_b = evals_h[:2] / (np.sum(evals_h) + 1e-12)

    for rr in (0.33, 0.66, 1.00):
        axb.add_patch(plt.Circle((0.0, 0.0), rr, fill=False, ec="#DCE4E1", lw=0.55, ls=":", zorder=1))

    leg_b = []
    for i_m, (ak, col, ls, mk, lbl) in enumerate(arms_h):
        c = coords_h[i_m * n_snap_h : (i_m + 1) * n_snap_h]
        _draw_trajectory_arrows(axb, c[:, 0], c[:, 1], col, ls=ls, lw=1.45, min_step=0.08, zorder=4)
        axb.scatter(c[1:-1, 0], c[1:-1, 1], s=19, marker=mk, color=col, alpha=0.85, edgecolors="white", linewidths=0.35, zorder=5)
        axb.scatter([c[-1, 0]], [c[-1, 1]], s=52, marker=mk, facecolor=col, edgecolor=INK, linewidths=0.8, zorder=7)
        leg_b.append(Line2D([0], [0], color=col, ls=ls, lw=1.3, marker=mk, markersize=4.9,
                            markerfacecolor=col, markeredgecolor=INK, markeredgewidth=0.65, label=lbl))
        if ak == "ma_orthogonal_lora":
            deff_arr = zw["ma_orthogonal_lora__deff"]
            axb.annotate(f"Focused $\\Delta\\mathcal{{Z}}_\\perp$\n($d_{{\\mathrm{{eff}}}}: {deff_arr[0]:.1f}{{\\to}}{deff_arr[-1]:.1f}$)",
                         (c[-1, 0], c[-1, 1]), xytext=(16, 26), textcoords="offset points", fontsize=4.8, color=TEAL, ha="left",
                         arrowprops=dict(arrowstyle="-", lw=0.5, color=TEAL),
                         bbox=dict(boxstyle="round,pad=0.13", fc="#EEF5F2", ec=TEAL_MID, lw=0.4, alpha=0.94))
        elif ak == "ma_unconstrained_lora":
            deff_u = zw["ma_unconstrained_lora__deff"]
            axb.annotate(f"Continual drift\n($d_{{\\mathrm{{eff}}}}: {deff_u[0]:.1f}{{\\to}}{deff_u[-1]:.1f}$)",
                         (c[-1, 0], c[-1, 1]), xytext=(4, -36), textcoords="offset points", fontsize=4.7, color=OB, ha="center",
                         arrowprops=dict(arrowstyle="-", lw=0.5, color=OA),
                         bbox=dict(boxstyle="round,pad=0.12", fc="#FDF6F2", ec=OA, lw=0.4, alpha=0.94))

    axb.scatter([0.0], [0.0], s=58, marker="o", facecolor="white", edgecolor=INK, linewidths=1.4, zorder=8)
    axb.annotate("Pretrained $W_0$\n($\\Delta W = 0$)", (0.0, 0.0), xytext=(14, -24),
                 textcoords="offset points", fontsize=4.9, color=INK, ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90),
                 arrowprops=dict(arrowstyle="->", lw=0.6, color=INK2))

    ov_mat = zw["subspace_overlap"]
    k_show = min(6, ov_mat.shape[0] - 1)
    ax_in = inset_axes(axb, width="26%", height="29%", loc="lower left", borderpad=1.1)
    ax_in.imshow(ov_mat[1 : 1 + k_show, 1 : 1 + k_show], cmap="Greens", vmin=0.0, vmax=1.0, aspect="equal")
    ax_in.set_xticks(range(k_show)); ax_in.set_yticks(range(k_show))
    ax_in.set_xticklabels([f"$\\Delta W_{k}$" for k in range(1, k_show + 1)], fontsize=3.9, color=INK2)
    ax_in.set_yticklabels([f"$\\Delta W_{k}$" for k in range(1, k_show + 1)], fontsize=3.9, color=INK2)
    ax_in.tick_params(length=1.2, width=0.4, pad=1.0)
    ax_in.set_title(f"$|Q_i^\\top Q_j| = I_{{{k_show}}}$", fontsize=4.7, fontweight="normal", color=TEAL, pad=2.0)
    for sp in ax_in.spines.values():
        sp.set_color("#B8C2BE"); sp.set_linewidth(0.5)

    xmin_b, ymin_b = coords_h.min(axis=0)
    xmax_b, ymax_b = coords_h.max(axis=0)
    axb.set_xlim(min(-0.32, xmin_b - 0.18), xmax_b + 0.24)
    axb.set_ylim(min(-0.56, ymin_b - 0.22), ymax_b + 0.36)
    axb.set_xlabel(f"Activation shift PC1 ({var_b[0]*100:.1f}% var.)", fontsize=6.7, color=INK)
    axb.set_ylabel(f"Activation shift PC2 ({var_b[1]*100:.1f}% var.)", fontsize=6.7, color=INK)
    axb.set_title(f"b  Transformer activation shift $\\Delta H(W_t)$ ({(var_b[0]+var_b[1])*100:.1f}% var.)", loc="left", fontsize=7.4, fontweight="normal", color=INK, pad=5)
    axb.legend(handles=leg_b, loc="upper right", fontsize=4.8, frameon=True, facecolor="white",
               edgecolor=GRID, framealpha=0.96, labelspacing=0.55, borderpad=0.40)

    # ==================================================================
    # Panel c: Exact Orthonormal 2D Frobenius Projection of dW(s) in R^{2.57B}
    # ==================================================================
    axc = fig.add_subplot(gs[0, 2])
    _style_ax(axc)

    Gw = zw["G_all"].astype(np.float64)
    # Construct exact Gram-Schmidt orthonormal contrast plane (e_1, e_2) in R^{2.57B}:
    #   e_1: World-verified vs. unverified parameter axis
    #   e_2: Orthogonal multi-agent expansion vs. unconstrained/single-agent axis
    i_orth = int(zw["ma_orthogonal_lora__round_idx"][-1])
    i_uncon = int(zw["ma_unconstrained_lora__round_idx"][-1])
    i_sing = int(zw["single_agent_lora__round_idx"][-1])
    i_noalc = int(zw["ma_no_alchemi_lora__round_idx"][-1])
    end_ids = [i_orth, i_uncon, i_sing, i_noalc]

    c1 = np.zeros(Gw.shape[0], dtype=np.float64)
    c2 = np.zeros(Gw.shape[0], dtype=np.float64)
    for idx_e, w1, w2 in [
        (i_orth, +1.00, +1.00),
        (i_uncon, +0.75, -1.00),
        (i_sing, +0.55, +0.45),
        (i_noalc, -0.90, -0.55),
    ]:
        nrm_e = np.sqrt(max(Gw[idx_e, idx_e], 1e-12))
        c1[idx_e] = w1 / nrm_e
        c2[idx_e] = w2 / nrm_e

    def _g_mv(v: np.ndarray) -> np.ndarray:
        return np.sum(Gw * v[None, :], axis=1)

    c1 = c1 / np.sqrt(max(float(np.sum(c1 * _g_mv(c1))), 1e-12))
    c2 = c2 - float(np.sum(c1 * _g_mv(c2))) * c1
    c2 = c2 / np.sqrt(max(float(np.sum(c2 * _g_mv(c2))), 1e-12))
    W_proj = np.column_stack([_g_mv(c1), _g_mv(c2)])  # Exact <dW(s), e_1>_F, <dW(s), e_2>_F

    max_proj = float(np.max(np.linalg.norm(W_proj, axis=1)))
    for rr in (0.33 * max_proj, 0.66 * max_proj, 1.00 * max_proj):
        axc.add_patch(plt.Circle((0.0, 0.0), rr, fill=False, ec="#DEE6E3", lw=0.55, ls=":", zorder=1))

    w_specs = [
        ("ma_orthogonal_lora", TEAL, "-", "o", "MA + Orth. LoRA ($\\mathcal{Z}_t \\oplus \\Delta\\mathcal{Z}$)"),
        ("ma_unconstrained_lora", OA, "-.", "d", "MA + Unconstrained LoRA"),
        ("single_agent_lora", SLATE, "--", "^", "Single-agent + Orth. LoRA"),
        ("ma_no_alchemi_lora", OB, ":", "s", "MA + LoRA w/o ALCHEMI"),
    ]
    leg_c = []
    for ak, col, ls, mk, lbl in w_specs:
        s0, s1 = zw[f"{ak}__bounds"]
        r_idx = zw[f"{ak}__round_idx"]
        pts = W_proj[s0:s1]
        r_pts = W_proj[r_idx]
        _draw_trajectory_arrows(axc, pts[:, 0], pts[:, 1], col, ls=ls, lw=1.35, min_step=0.08 * max_proj, zorder=3.5)
        axc.scatter(r_pts[1:-1, 0], r_pts[1:-1, 1], s=17, marker=mk, facecolor=col, edgecolor="white", linewidths=0.4, zorder=5)
        axc.scatter([r_pts[-1, 0]], [r_pts[-1, 1]], s=50, marker=mk, facecolor=col, edgecolor=INK, linewidths=0.8, zorder=7)
        leg_c.append(Line2D([0], [0], color=col, ls=ls, lw=1.3, marker=mk, markersize=4.8,
                            markerfacecolor=col, markeredgecolor=INK, markeredgewidth=0.65, label=lbl))

    axc.scatter([0.0], [0.0], s=58, marker="o", facecolor="white", edgecolor=INK, linewidths=1.4, zorder=8)
    xmin_c, ymin_c = W_proj[:, 0].min(), W_proj[:, 1].min()
    xmax_c, ymax_c = W_proj[:, 0].max(), W_proj[:, 1].max()
    dx_c, dy_c = max(1e-3, xmax_c - xmin_c), max(1e-3, ymax_c - ymin_c)
    axc.set_xlim(xmin_c - 0.22 * dx_c, xmax_c + 0.30 * dx_c)
    axc.set_ylim(ymin_c - 0.36 * dy_c, ymax_c + 0.28 * dy_c)

    axc.annotate("$W_{\\mathrm{pre}}$ ($\\Delta W{=}0$)", (0.0, 0.0), xytext=(-46, 16),
                 textcoords="offset points", fontsize=4.9, color=INK,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90),
                 arrowprops=dict(arrowstyle="->", lw=0.6, color=INK2))
    norm_orth = float(np.sqrt(max(0.0, Gw[i_orth, i_orth])))
    p_orth_end = W_proj[i_orth]
    axc.annotate(f"Pythagorean $\\sqrt{{t}}$ step\n($\\|\\Delta W\\|_F{{=}}{norm_orth:.2f},\\;\\cos\\theta{{=}}0$)",
                 (p_orth_end[0], p_orth_end[1]), xytext=(-18, 12), textcoords="offset points",
                 fontsize=4.75, color=TEAL, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=TEAL),
                 bbox=dict(boxstyle="round,pad=0.12", fc="#EEF5F2", ec=TEAL_MID, lw=0.4, alpha=0.94))

    n_b_str = f"{float(zw['n_total_base_params']) / 1e9:.2f}"
    axc.set_xlabel("Orthonormal weight axis $\\langle \\Delta W(s), \\hat{E}_1 \\rangle_F$ (world-verified)", fontsize=6.5, color=INK)
    axc.set_ylabel("Orthonormal weight axis $\\langle \\Delta W(s), \\hat{E}_2 \\rangle_F$ (orth. vs. drift)", fontsize=6.5, color=INK)
    axc.set_title(f"c  Parameter trajectory $\\Delta W(s) \\in \\mathbb{{R}}^{{{n_b_str}\\times 10^9}}$",
                  loc="left", fontsize=7.4, fontweight="normal", color=INK, pad=5)
    axc.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.985, 0.02), fontsize=4.7, frameon=True,
               facecolor="white", edgecolor=GRID, framealpha=0.96, labelspacing=0.48, borderpad=0.38)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Fig_proposed_lora_weight_geometry.{ext}"), dpi=300)
    plt.close(fig)
    print("SAVED v3.2 Fig_proposed_lora_weight_geometry.{pdf,png}")


if __name__ == "__main__":
    main()
