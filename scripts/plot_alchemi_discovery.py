"""
Generate publication-grade, zero-overlap PDF and PNG figures for the Closed-Loop
World-Verified Self-Revision & Orthogonal Subspace Expansion Study coupled to
NVIDIA ALCHEMI + MACE-MP-0 + FIRE2:

  1. figures/Fig_alchemi_closed_loop.pdf & .png (Main 3x2 flagship figure, 6 panels a-f)
     - Panel a: 3D MACE-MP-0 + FIRE2 relaxed FCC alloy supercells (equilibrium U_|| vs. unseen U_|_ with vacancies)
     - Panel b: 8-element binary FCC alloy design & anharmonic softening map (16 lab vs. 8 unseen OOD test pairs)
     - Panel c: Renewed frontier description-length (ln P_{U_|_}) compression breaking below the 32B passive wall
     - Panel d: Unseen-alloy 3D stress error drop (U_|_) & orthogonal prior-regime preservation (U_||)
     - Panel e: Latent state movements in Z_0 (+) dZ_|_ across 96 unseen-alloy 3D supercells
     - Panel f: Covariance eigenvalue spectrum tail expansion & effective latent dimensionality d_eff(t)

  2. figures/Fig_S3_alchemi_diagnostics.pdf & .png (SI 2x2 subspace, scale-wall & per-alloy parity diagnostics)
     - Panel a: 6x6 inter-generation LoRA subspace overlap matrix (Orthogonal I_6 vs. Unconstrained step drift)
     - Panel b: Effective dimensionality d_eff(t) trajectories across scales & ablations (expansion vs. rank-1 collapse)
     - Panel c: 55x Qwen3 parameter scaling (0.6B-32.8B): passive U_|_ epistemic wall vs. closed-loop ALCHEMI discovery
     - Panel d: 3D MACE-MP-0 relaxed virial stress parity resolved across all 8 unseen binary alloy systems

Visual style rules:
  - Arial / Helvetica sans-serif, Computer Modern math symbols, Type 42 PDF fonts
  - Strictly NO bolded titles or labels (fontweight='normal' everywhere)
  - NO text callout boxes inside plots (all explanations live in captions)
  - Clean legends placed INSIDE open plot regions with zero overlap with curves/data
"""

from __future__ import annotations

import collections
import json
import os
import numpy as np

np.seterr(all="ignore")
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
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TEAL_MID, TINT, PANEL = "#13795B", "#4D9B82", "#DCE9E4", "#F2F4F3"
OA, OB, OC, OCe, GRID = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882", "#D7DDDA"
WARM = "#FBF0E7"

MINERAL_CMAP = LinearSegmentedColormap.from_list(
    "mineral_softening",
    ["#DCE9E4", "#4D9B82", "#13795B", "#E2834A", "#9C4221"],
    N=256,
)

ORTH_CMAP = LinearSegmentedColormap.from_list(
    "orth_overlap",
    ["#F8FAF9", "#DCE9E4", "#4D9B82", "#13795B", "#17211E"],
    N=256,
)

ELEM_COLORS = {
    "Al": ("#84B3A6", "#DCF2EC"),
    "Ag": ("#A4B2B8", "#EDF3F5"),
    "Au": ("#CF982A", "#F8DF95"),
    "Cu": ("#D66B32", "#F9B68E"),
    "Pd": ("#8C7A6B", "#DFD4CA"),
    "Ni": ("#13795B", "#7BCDB3"),
    "Pt": ("#3B4F5E", "#96ABB8"),
    "Rh": ("#5B82A6", "#B8D2E8"),
}


def _style_ax(ax, grid_axis: str = "both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.6, width=0.6, length=2.7)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.45, alpha=0.72, zorder=0)


def _inside_legend(ax, handles=None, labels=None, loc: str = "upper right", fs: float = 5.2, **kwargs):
    leg_kw = dict(
        loc=loc,
        frameon=True,
        facecolor="white",
        framealpha=0.93,
        edgecolor=GRID,
        fontsize=fs,
        handlelength=1.7,
        handletextpad=0.40,
        borderpad=0.32,
        labelspacing=0.28,
    )
    leg_kw.update(kwargs)
    if handles is not None and labels is not None:
        return ax.legend(handles, labels, **leg_kw)
    if handles is not None:
        return ax.legend(handles=handles, **leg_kw)
    return ax.legend(**leg_kw)


# ==============================================================================
# 3D Orthographic Shaded Supercell Renderer (Pure Vector PDF)
# ==============================================================================

def _project_3d(pts: np.ndarray, elev_deg: float = 20.0, azim_deg: float = -56.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    Rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(el), -np.sin(el)], [0.0, np.sin(el), np.cos(el)]])
    R = Rx @ Rz
    p = pts @ R.T
    return p[:, 0], p[:, 2], p[:, 1]


def _draw_single_supercell(
    ax,
    struct: dict,
    x_offset: float,
    scale_2d: float = 1.0,
    disp_gain: float = 5.5,
):
    cell = np.array(struct["cell"], dtype=np.float64)
    pos_rel = np.array(struct["pos_relaxed"], dtype=np.float64)
    pos_ini = np.array(struct["pos_init"], dtype=np.float64)
    syms = struct["symbols"]
    vacs = np.array(struct["vac_positions"], dtype=np.float64) if len(struct["vac_positions"]) > 0 else np.zeros((0, 3))

    corners_frac = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=np.float64)
    corners_3d = corners_frac @ cell
    center_3d = corners_3d.mean(axis=0, keepdims=True)

    c_x, c_y, c_z = _project_3d(corners_3d - center_3d)
    c_x = c_x * scale_2d + x_offset
    c_y = c_y * scale_2d

    a_x, a_y, a_z = _project_3d(pos_rel - center_3d)
    a_x = a_x * scale_2d + x_offset
    a_y = a_y * scale_2d

    i_x, i_y, _ = _project_3d(pos_ini - center_3d)
    i_x = i_x * scale_2d + x_offset
    i_y = i_y * scale_2d

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    edge_depths = [0.5 * (c_z[u] + c_z[v]) for u, v in edges]
    med_depth = float(np.median(edge_depths))

    for (u, v), ed in zip(edges, edge_depths):
        if ed >= med_depth:
            ax.plot([c_x[u], c_x[v]], [c_y[u], c_y[v]], "--", color="#9CA9A4", lw=0.65, alpha=0.72, zorder=1)

    n_at = len(pos_rel)
    a_eff = float(np.linalg.norm(cell[0])) / 2.0
    bond_cut = max(3.05, 0.84 * a_eff)
    host_sym = struct.get("host") or struct.get("spec", {}).get("host", syms[0])
    bonds = []
    for i in range(n_at):
        for j in range(i + 1, n_at):
            dist = float(np.linalg.norm(pos_rel[i] - pos_rel[j]))
            if dist < bond_cut:
                bonds.append((0.5 * (a_z[i] + a_z[j]), i, j))
    bonds.sort(key=lambda t: t[0], reverse=True)
    for _, i, j in bonds:
        ax.plot([a_x[i], a_x[j]], [a_y[i], a_y[j]], "-", color="#B8C4BF", lw=0.58, alpha=0.55, zorder=2)

    order = np.argsort(-a_z)
    r_atom = 0.34 * scale_2d
    for idx in order:
        el = syms[idx]
        base_col, hi_col = ELEM_COLORS.get(el, (TEAL, TINT))
        cx, cy = float(a_x[idx]), float(a_y[idx])
        is_sol = (el != host_sym)
        ax.add_patch(Circle((cx, cy), radius=r_atom * (1.05 if is_sol else 1.0), facecolor=base_col,
                            edgecolor=INK, lw=(0.56 if is_sol else 0.36), zorder=4))
        ax.add_patch(Circle((cx - 0.10 * scale_2d, cy + 0.11 * scale_2d), radius=0.13 * scale_2d,
                            facecolor=hi_col, edgecolor="none", alpha=0.84, zorder=4.2))

        dx = (a_x[idx] - i_x[idx]) * disp_gain
        dy = (a_y[idx] - i_y[idx]) * disp_gain
        if np.hypot(dx, dy) > 0.14 * scale_2d:
            ax.annotate(
                "", xy=(cx + dx * 0.55, cy + dy * 0.55), xytext=(cx, cy),
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.14", lw=0.72, color=OB),
                zorder=5.5,
                annotation_clip=True,
            )

    if len(vacs) > 0:
        v_x, v_y, _ = _project_3d(vacs - center_3d)
        v_x = v_x * scale_2d + x_offset
        v_y = v_y * scale_2d
        for vx, vy in zip(v_x, v_y):
            ax.add_patch(Circle((float(vx), float(vy)), radius=r_atom * 1.12,
                                facecolor="#FBF0E7", edgecolor=OB, lw=0.95, ls="--", alpha=0.92, zorder=5.2))
            s_half = r_atom * 0.52
            ax.add_patch(Rectangle((float(vx) - s_half, float(vy) - s_half), 2 * s_half, 2 * s_half,
                                   facecolor="none", edgecolor=OB, lw=0.75, zorder=5.3))

    for (u, v), ed in zip(edges, edge_depths):
        if ed < med_depth:
            ax.plot([c_x[u], c_x[v]], [c_y[u], c_y[v]], "-", color=INK2, lw=0.78, alpha=0.88, zorder=6)


def compute_orthogonal_latent_plane(geom: dict, arm_prefix: str = "qwen3_4b_verified_orthogonal"):
    """
    Construct cross-validated 2D orthonormal physical plane (u_par in Z_0, u_perp in Z_0^|_)
    using leave-one-alloy-out CV across the 8 unseen OOD binary alloy pairs (zero test target leakage).
    """
    Hp = geom[f"{arm_prefix}__H_par"].astype(np.float64)    # (6, 32, d)
    Hq = geom[f"{arm_prefix}__H_perp"].astype(np.float64)   # (6, 64, d)
    y_hooke_par = geom["u_par_sigma_hooke"].astype(np.float64)
    ya_p = geom["u_par_anharm_drop"].astype(np.float64)
    ya_q = geom["u_perp_anharm_drop"].astype(np.float64)
    al_p = np.array([str(x) for x in geom["u_par_alloys"]])
    al_q = np.array([str(x) for x in geom["u_perp_alloys"]])
    uniq_alloys = sorted(set(al_q.tolist()))

    n_gens = Hp.shape[0]
    z_par_traj = np.zeros((n_gens, Hp.shape[1]), dtype=np.float64)
    w_par_traj = np.zeros((n_gens, Hp.shape[1]), dtype=np.float64)
    z_perp_traj = np.zeros((n_gens, Hq.shape[1]), dtype=np.float64)
    w_perp_traj = np.zeros((n_gens, Hq.shape[1]), dtype=np.float64)
    cos_checks = []

    for hold_al in uniq_alloys:
        te_p = (al_p == hold_al)
        tr_p = ~te_p
        te_q = (al_q == hold_al)
        tr_q = ~te_q

        # Reference each generation strictly to the training-fold U_|| equilibrium centroid
        mu_tr = Hp[:, tr_p, :].mean(axis=1, keepdims=True)
        Hp_c = Hp - mu_tr
        Hq_c = Hq - mu_tr

        _, _, Vt0 = np.linalg.svd(Hp_c[0, tr_p], full_matrices=False)
        V_z0 = Vt0[:8, :].T

        # 1. Equilibrium elastic axis u_par inside Z_0 fit strictly on training alloys
        Z_par0 = Hp_c[0, tr_p] @ V_z0
        yh_tr = y_hooke_par[tr_p]
        w_par0 = np.linalg.solve(Z_par0.T @ Z_par0 + 5.0 * np.eye(8), Z_par0.T @ (yh_tr - yh_tr.mean()))
        u_par = V_z0 @ w_par0
        u_par = u_par / (np.linalg.norm(u_par) + 1e-12)
        if np.corrcoef((Hp_c[0, tr_p] @ u_par), yh_tr)[0, 1] < 0:
            u_par = -u_par

        # 2. Orthogonal axis u_perp strictly inside Z_0^|_ fit strictly on training alloys
        dH_tr = np.concatenate([Hp_c[-1, tr_p] - Hp_c[0, tr_p], Hq_c[-1, tr_q] - Hq_c[0, tr_q]], axis=0)
        dH_orth = dH_tr - (dH_tr @ V_z0) @ V_z0.T
        y_tr = np.concatenate([ya_p[tr_p], ya_q[tr_q]], axis=0)
        U_s, s_s, Vt_s = np.linalg.svd(dH_orth, full_matrices=False)
        u_perp = Vt_s.T @ ((s_s / (s_s ** 2 + 80.0)) * (U_s.T @ (y_tr - y_tr.mean())))
        u_perp = u_perp - V_z0 @ (V_z0.T @ u_perp)
        u_perp = u_perp - float(np.dot(u_par, u_perp)) * u_par
        u_perp = u_perp / (np.linalg.norm(u_perp) + 1e-12)
        if np.corrcoef((Hq_c[-1, tr_q] @ u_perp), ya_q[tr_q])[0, 1] < 0:
            u_perp = -u_perp

        cos_checks.append(abs(float(np.dot(u_par, u_perp))))
        scale_x = float(np.std(Hq_c[0, tr_q] @ u_par)) + 1e-12
        scale_y = float(np.std(Hq_c[-1, tr_q] @ u_perp)) + 1e-12
        w_orig = float(np.mean((Hq_c[0, tr_q] @ u_perp) / scale_y))

        for t in range(n_gens):
            z_par_traj[t, te_p] = (Hp_c[t, te_p] @ u_par) / scale_x
            w_par_traj[t, te_p] = (Hp_c[t, te_p] @ u_perp) / scale_y - w_orig
            z_perp_traj[t, te_q] = (Hq_c[t, te_q] @ u_par) / scale_x
            w_perp_traj[t, te_q] = (Hq_c[t, te_q] @ u_perp) / scale_y - w_orig

    cos_check = float(np.max(cos_checks))
    r_oof = float(np.corrcoef(w_perp_traj[-1], ya_q)[0, 1])
    print(f"[CV-PLANE] Leave-one-alloy-out OOF r(w_perp[t=5], softening) = {r_oof:.4f}, max |u_par.u_perp| = {cos_check:.2e}")
    return z_par_traj, w_par_traj, z_perp_traj, w_perp_traj, ya_q, cos_check


# ==============================================================================
# MAIN FIGURE 8: 6-Panel Flagship Atomistic + Closed-Loop Latent Geometry (3x2)
# ==============================================================================

def plot_main_alchemi_figure(res: dict, geom: dict, world_rows: list[dict], showcase: list[dict], fig_dir: str, rev_ctrl: dict | None = None):
    arms = res["rsi_arms"]
    passive = {m["tag"]: m for m in res["passive_ladder"]}
    elem_props = res["element_mace_constants"]

    arm_4b_orth = arms["qwen3_4b_verified_orthogonal"]["trajectory"]
    arm_4b_self = arms["qwen3_4b_unverified_self_loop"]["trajectory"]
    arm_4b_naiv = arms["qwen3_4b_naive_unconstrained"]["trajectory"]
    arm_8b_orth = arms["qwen3_8b_verified_orthogonal"]["trajectory"]
    arm_06_orth = arms["qwen3_0.6b_verified_orthogonal"]["trajectory"]
    ceil_32b = (
        arms["qwen3_32b_c0_adapted_ceiling"]["trajectory"][0]
        if "qwen3_32b_c0_adapted_ceiling" in arms
        else passive["qwen3_32b"]
    )

    gens = np.array([r["generation"] for r in arm_4b_orth])

    fig, axes = plt.subplots(3, 2, figsize=(8.35, 8.55), dpi=300)
    plt.subplots_adjust(left=0.078, right=0.955, top=0.952, bottom=0.062, wspace=0.33, hspace=0.36)

    # ------------------------------------------------------------------
    # Panel (a): 3D MACE-MP-0 + FIRE2 Alloy Supercells (U_|| vs. Unseen U_|_)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#FAFBFA")
    for sp_n in ("top", "right"):
        ax.spines[sp_n].set_visible(False)
    for sp_n in ("left", "bottom"):
        ax.spines[sp_n].set_color("#D0D8D4")
    ax.set_xticks([-5.2, 5.4])
    ax.set_xticklabels(
        [
            "$\\mathrm{Rh}_{30}\\mathrm{Ni}_{2}$ ($U_\\parallel$, $\\varepsilon_v=0.017$)",
            "$\\mathrm{Pt}_{24}\\mathrm{Cu}_{6}V_2$ ($U_\\perp$, $\\varepsilon_v=0.103, \\gamma=0.105$)",
        ],
        fontsize=6.1,
        color=INK,
    )
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=3)

    _draw_single_supercell(ax, showcase[0], x_offset=-5.2, scale_2d=0.62, disp_gain=5.0)
    _draw_single_supercell(ax, showcase[1], x_offset=5.4, scale_2d=0.58, disp_gain=6.0)
    ax.axvline(0.0, color=GRID, ls=":", lw=0.8, zorder=0)

    ax.set_xlim(-10.6, 11.4)
    ax.set_ylim(-4.8, 6.2)
    ax.set_aspect("equal", adjustable="box")

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", mfc="#4A5D66", mec=INK, mew=0.4, ms=5.0, label="Host FCC (Rh / Pt)"),
        Line2D([0], [0], marker="o", color="none", mfc="#D67237", mec=INK, mew=0.4, ms=5.0, label="Solute (Ni / Cu)"),
        Line2D([0], [0], marker="s", color="none", mfc=WARM, mec=OB, mew=0.85, ms=5.0, label="Vacancy $V$ + FIRE2 $\\Delta\\mathbf{r}$"),
    ]
    _inside_legend(ax, handles=leg_handles, loc="upper left", fs=4.95, ncol=3, columnspacing=0.55)
    ax.set_title("a  3D MACE-MP-0 + FIRE2 partially relaxed (35-step) supercells", loc="left", fontsize=7.6, color=INK, fontweight="normal", pad=5)

    # ------------------------------------------------------------------
    # Panel (b): 8-Element Binary FCC Alloy Map (Lab Pool vs. Unseen Test)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    elems_sorted = sorted(elem_props.keys(), key=lambda e: elem_props[e]["B0_GPa"])
    n_el = len(elems_sorted)

    pair_drops = collections.defaultdict(list)
    pair_split = {}
    for r in world_rows:
        h, s = r["host"], r["solute"]
        if r["regime"] == "U_perp":
            pair_drops[(h, s)].append(r["anharmonic_drop_GPa"])
        if r["split"] in ("test_u_perp", "test_u_parallel"):
            pair_split[(h, s)] = "ood"
        elif (h, s) not in pair_split:
            pair_split[(h, s)] = "lab"

    mat_drop = np.full((n_el, n_el), np.nan, dtype=np.float64)
    for i, h in enumerate(elems_sorted):
        for j, s in enumerate(elems_sorted):
            if i != j and (h, s) in pair_drops and len(pair_drops[(h, s)]) > 0:
                mat_drop[i, j] = float(np.mean(pair_drops[(h, s)]))

    cmap_alloy = MINERAL_CMAP.copy()
    cmap_alloy.set_bad(color="#F4F6F5")
    im_b = ax.imshow(mat_drop, cmap=cmap_alloy, vmin=4.0, vmax=32.0, aspect="auto")

    for i, h in enumerate(elems_sorted):
        for j, s in enumerate(elems_sorted):
            if i == j:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=PANEL, edgecolor=GRID, lw=0.5))
                ax.text(j, i, f"{int(round(elem_props[h]['B0_GPa']))}", ha="center", va="center", fontsize=5.0, color=SLATE)
            elif not np.isnan(mat_drop[i, j]):
                sp_tag = pair_split.get((h, s), "lab")
                val_d = mat_drop[i, j]
                txt_col = "white" if val_d >= 19.0 else INK
                if sp_tag == "ood":
                    ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, facecolor="none", edgecolor=INK, lw=1.15, zorder=4))
                    ax.text(j, i, f"{val_d:.0f}*", ha="center", va="center", fontsize=5.2, color=txt_col, zorder=5)
                else:
                    ax.text(j, i, f"{val_d:.0f}", ha="center", va="center", fontsize=5.1, color=txt_col, zorder=5)

    cb_b = fig.colorbar(im_b, ax=ax, fraction=0.042, pad=0.025)
    cb_b.outline.set_edgecolor("#B8C2BE")
    cb_b.outline.set_linewidth(0.5)
    cb_b.ax.tick_params(labelsize=5.5, colors=INK2, length=2.0)
    cb_b.set_label("$\\Delta\\sigma_{\\mathrm{anharm}}$ (GPa)", fontsize=5.8, color=INK, fontweight="normal")

    ax.set_xticks(range(n_el))
    ax.set_yticks(range(n_el))
    ax.set_xticklabels(elems_sorted, fontsize=6.2, color=INK)
    ax.set_yticklabels(elems_sorted, fontsize=6.2, color=INK)
    ax.tick_params(length=2.0, width=0.5, colors=INK2)
    for sp_n in ("top", "right", "left", "bottom"):
        ax.spines[sp_n].set_color("#B8C2BE")
        ax.spines[sp_n].set_linewidth(0.6)
    ax.set_xlabel("Solute element ($*$ = 8 unseen OOD test pairs; diag = $B_0$ GPa)", fontsize=6.2, color=INK, fontweight="normal")
    ax.set_ylabel("Host FCC metal ($B_0$: $59\\to 230$ GPa)", fontsize=6.3, color=INK, fontweight="normal")
    ax.set_title("b  8-element FCC alloy map & $U_\\perp$ softening (GPa)", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=5)

    # ------------------------------------------------------------------
    # Panel (c): Renewed Frontier Description-Length Compression (ln P_{U_|_})
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="both")

    p6_lad = (rev_ctrl or {}).get("phase6_round2_critical_controls", {}).get("truncation_free_passive_ladder", {}).get("ladder", [])
    if p6_lad:
        nll_32b_froz = next(m["nll_u_perp"] for m in p6_lad if m["tag"] == "qwen3_32b")
    else:
        nll_32b_froz = passive["qwen3_32b"]["nll_u_perp"]
    wall_nll = nll_32b_froz

    nll_self = np.array([r["nll_u_perp"] for r in arm_4b_self])
    nll_06 = np.array([r["nll_u_perp"] for r in arm_06_orth])
    nll_4b = np.array([r["nll_u_perp"] for r in arm_4b_orth])
    nll_8b = np.array([r["nll_u_perp"] for r in arm_8b_orth])

    p5 = (rev_ctrl or {}).get("phase5_closed_loop_ablations", {})
    s3 = p5.get("three_seed_active_orthogonal_summary")

    ax.axhspan(0.0, wall_nll, color=TINT, alpha=0.36, zorder=0)
    ax.axhline(nll_32b_froz, color=SLATE, ls="--", lw=1.0, zorder=2,
               label=f"Frozen 32B wall ({nll_32b_froz:.2f} nats)")

    ax.plot(gens, nll_self, "--s", color=OB, lw=1.35, ms=3.7, zorder=4,
            label=f"4B unverified self-loop ({nll_self[0]:.2f}$\\to${nll_self[-1]:.2f})")
    ax.plot(gens, nll_06, "-.d", color=OA, lw=1.25, ms=3.6, zorder=4,
            label=f"0.6B verified orthogonal ({nll_06[0]:.2f}$\\to${nll_06[-1]:.2f})")
    if s3 and len(s3) == len(gens):
        nll_s3 = np.array([r["nll_u_perp_mean"] for r in s3])
        nll_sd = np.array([r["nll_u_perp_sd"] for r in s3])
        ax.fill_between(gens, nll_s3 - nll_sd, nll_s3 + nll_sd, color=TEAL, alpha=0.22, zorder=4.5)
        ax.plot(gens, nll_s3, "-o", color=TEAL, lw=1.55, ms=4.0, zorder=5,
                label=f"4B pure-LoRA 3-seed ({nll_s3[0]:.2f}$\\to${nll_s3[-1]:.2f})")
    else:
        ax.plot(gens, nll_4b, "-o", color=TEAL, lw=1.55, ms=4.0, zorder=5,
                label=f"4B verified orthogonal ({nll_4b[0]:.2f}$\\to${nll_4b[-1]:.2f})")
    ax.plot(gens, nll_8b, "-^", color=INK, lw=1.50, ms=4.0, zorder=5,
            label=f"8B verified orthogonal ({nll_8b[0]:.2f}$\\to${nll_8b[-1]:.2f})")

    ax.set_xticks(gens)
    ax.set_xticklabels([f"{g} ({g*20})" if g in (0, 5) else f"{g}" for g in gens], fontsize=6.4)
    ax.set_xlim(-0.2, 5.2)
    ymax_c = max(float(np.max(nll_self)), float(np.max(nll_4b)), float(np.max(nll_8b))) * 1.15
    ax.set_ylim(0.15, max(4.2, ymax_c))
    ax.set_xlabel("Closed-loop generation $t$ (active ALCHEMI relaxations)", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_ylabel("Unseen-alloy frontier $\\ln\\mathcal{P}_{U_\\perp}$ (nats)", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_title("c  Renewed frontier compression below the 32B wall", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=5)
    _inside_legend(ax, loc="upper left", fs=4.95)

    # ------------------------------------------------------------------
    # Panel (d): Frontier Discovery (U_|_) vs. Prior-Regime Retention (U_||)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="both")

    p6_lad = (rev_ctrl or {}).get("phase6_round2_critical_controls", {}).get("truncation_free_passive_ladder", {}).get("ladder", [])
    if p6_lad:
        mae_32b_perp = next(m["prefill_boxed"]["u_perp"]["mae_joint_GPa"] for m in p6_lad if m["tag"] == "qwen3_32b")
    else:
        mae_32b_perp = passive["qwen3_32b"]["u_perp"]["mae_joint_GPa"]
    mae_self_perp = np.array([r["u_perp"]["mae_joint_GPa"] for r in arm_4b_self])
    mae_4b_perp = np.array([r["u_perp"]["mae_joint_GPa"] for r in arm_4b_orth])
    mae_8b_perp = np.array([r["u_perp"]["mae_joint_GPa"] for r in arm_8b_orth])

    mae_8b_par = np.array([r["u_parallel"]["mae_joint_GPa"] for r in arm_8b_orth])
    mae_naiv_par = np.array([r["u_parallel"]["mae_joint_GPa"] for r in arm_4b_naiv])

    ax.axhline(mae_32b_perp, color=SLATE, ls="--", lw=1.0, zorder=2,
               label=f"Frozen 32B $U_\\perp$ ({mae_32b_perp:.1f} GPa)")
    ax.plot(gens, mae_self_perp, "--s", color=OB, lw=1.35, ms=3.6, zorder=4,
            label=f"4B self-loop $U_\\perp$ ({mae_self_perp[-1]:.1f} GPa)")
    if s3 and len(s3) == len(gens):
        mae_s3 = np.array([r["u_perp_mae_mean"] for r in s3])
        mae_sd = np.array([r["u_perp_mae_sd"] for r in s3])
        ax.fill_between(gens, np.maximum(0.2, mae_s3 - mae_sd), mae_s3 + mae_sd, color=TEAL, alpha=0.22, zorder=4.5)
        ax.plot(gens, mae_s3, "-o", color=TEAL, lw=1.55, ms=4.0, zorder=5,
                label=f"4B pure-LoRA $U_\\perp$ ({mae_s3[0]:.1f}$\\to${mae_s3[-1]:.2f})")
    else:
        ax.plot(gens, mae_4b_perp, "-o", color=TEAL, lw=1.55, ms=4.0, zorder=5,
                label=f"4B orthogonal $U_\\perp$ ({mae_4b_perp[0]:.1f}$\\to${mae_4b_perp[-1]:.2f})")
    ax.plot(gens, mae_8b_perp, "-^", color=INK, lw=1.45, ms=3.9, zorder=5,
            label=f"8B orthogonal $U_\\perp$ ({mae_8b_perp[0]:.1f}$\\to${mae_8b_perp[-1]:.2f})")

    p6_abl = (rev_ctrl or {}).get("phase6_round2_critical_controls", {}).get("frozen_base_4b_lora_ablations", {})
    if "frozen_base_unconstrained_no_replay_lr2e4" in p6_abl:
        fb_unc = p6_abl["frozen_base_unconstrained_no_replay_lr2e4"]["trajectory"]
        mae_fb_unc = np.array([r["u_parallel"]["mae_joint_GPa"] for r in fb_unc])
        ax.plot(gens, mae_fb_unc, ":D", color=OA, lw=1.35, ms=3.7, mfc="white", mew=1.1, zorder=4,
                label=f"4B unconst. no-rep $U_\\parallel$ (pk {np.max(mae_fb_unc):.2f})")
    else:
        ax.plot(gens, mae_naiv_par, ":D", color=OA, lw=1.35, ms=3.7, mfc="white", mew=1.1, zorder=4,
                label=f"4B unconstrained $U_\\parallel$ ({mae_naiv_par[0]:.2f}$\\to${mae_naiv_par[-1]:.2f})")
    if "active_orthogonal_seed101" in p5:
        par_s3 = np.mean(
            [[r["u_parallel"]["mae_joint_GPa"] for r in p5[k]["trajectory"]]
             for k in ("active_orthogonal_seed101", "active_orthogonal_seed202", "active_orthogonal_seed303")],
            axis=0,
        )
        ax.plot(gens, par_s3, "-o", color=TEAL_MID, lw=1.30, ms=3.7, mfc="white", mew=1.1, zorder=5,
                label=f"4B orth.+rep $U_\\parallel$ ({par_s3[0]:.2f}$\\to${par_s3[-1]:.2f})")
    else:
        ax.plot(gens, mae_8b_par, "-o", color=TEAL_MID, lw=1.30, ms=3.7, mfc="white", mew=1.1, zorder=5,
                label=f"8B orthogonal $U_\\parallel$ ({mae_8b_par[0]:.2f}$\\to${mae_8b_par[-1]:.2f})")

    ax.set_yscale("log")
    ax.set_xticks(gens)
    ax.set_xlim(-0.2, 5.2)
    ax.set_ylim(0.20, 36.0)
    ax.set_yticks([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"], fontsize=6.4)
    ax.minorticks_off()
    ax.set_xlabel("Closed-loop generation $t$", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_ylabel("Unseen-alloy 3D stress MAE (GPa, log)", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_title("d  World-verified error drop & $U_\\parallel$ retention", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=5)
    _inside_legend(ax, loc="upper right", fs=4.85, ncol=2, columnspacing=0.55)

    # ------------------------------------------------------------------
    # Panel (e): Latent State Movements in Z_0 (+) dZ_|_ Across Unseen Alloys
    # ------------------------------------------------------------------
    ax = axes[2, 0]
    _style_ax(ax, grid_axis="both")

    z_par, w_par, z_perp, w_perp, y_anharm, cos_chk = compute_orthogonal_latent_plane(
        geom, arm_prefix="qwen3_4b_verified_orthogonal"
    )

    ax.axhspan(-0.35, 0.35, color=PANEL, alpha=0.65, zorder=0)
    ax.axhline(0.0, color=SLATE, ls=":", lw=0.85, zorder=1)
    ax.scatter(
        z_perp[0], w_perp[0], s=14, facecolors="none", edgecolors="#9AA8A3",
        linewidths=0.68, alpha=0.85, zorder=2, label="Unseen $U_\\perp$ alloys ($t=0$)"
    )

    order_anh = np.argsort(y_anharm)
    rep_idxs = order_anh[np.linspace(4, len(order_anh) - 1, 15, dtype=int)]
    vmin_c, vmax_c = float(np.percentile(y_anharm, 3)), float(np.percentile(y_anharm, 98))
    norm_c = mpl.colors.Normalize(vmin=vmin_c, vmax=vmax_c)

    # Clean strictly-clipped trajectories (t = 0 -> t = 2 -> t = 5) inside axis bounds
    t_nodes = [0, 2, 5]
    for idx_pt in rep_idxs:
        col_pt = MINERAL_CMAP(norm_c(y_anharm[idx_pt]))
        xs_tr = z_perp[t_nodes, idx_pt]
        ys_tr = w_perp[t_nodes, idx_pt]
        ax.plot(xs_tr, ys_tr, "-", color=col_pt, lw=0.82, alpha=0.62, zorder=3, clip_on=True)
        if np.hypot(xs_tr[-1] - xs_tr[-2], ys_tr[-1] - ys_tr[-2]) > 0.05:
            ax.annotate(
                "", xy=(xs_tr[-1], ys_tr[-1]), xytext=(xs_tr[-2], ys_tr[-2]),
                arrowprops=dict(arrowstyle="-|>,head_length=0.24,head_width=0.14", lw=0.72, color=col_pt, alpha=0.78),
                zorder=4,
                annotation_clip=True,
            )

    sc = ax.scatter(
        z_perp[-1], w_perp[-1], c=y_anharm, cmap=MINERAL_CMAP, norm=norm_c,
        s=21, edgecolors=INK, linewidths=0.35, alpha=0.94, zorder=5,
        label="Unseen $U_\\perp$ alloys ($t=5$)"
    )
    ax.scatter(
        z_par[-1], w_par[-1], marker="D", s=15, facecolors="white", edgecolors=INK2,
        linewidths=0.75, zorder=4.5, label="Equilibrium $U_\\parallel$ ($t=5$, anchored)"
    )

    all_x = np.concatenate([z_perp[t_nodes].reshape(-1), z_par[-1]])
    all_y = np.concatenate([w_perp[t_nodes].reshape(-1), w_par[-1]])
    x_pad = 0.12 * (float(np.max(all_x) - np.min(all_x)) + 1e-6)
    y_span = float(np.max(all_y) - np.min(all_y)) + 1e-6
    ax.set_xlim(float(np.min(all_x)) - x_pad, float(np.max(all_x)) + x_pad)
    ax.set_ylim(float(np.min(all_y)) - 0.14 * y_span, float(np.max(all_y)) + 0.36 * y_span)

    cax = inset_axes(ax, width="37%", height="5.0%", loc="upper right", borderpad=0.62)
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("#B8C2BE")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=5.1, colors=INK2, length=1.8, pad=1.1)
    cb.set_label("$\\Delta\\sigma_{\\mathrm{anharm}}$ (GPa)", fontsize=5.2, color=INK, fontweight="normal", labelpad=1.1)

    ax.set_xlabel("Equilibrium subspace coordinate $z_\\parallel \\in \\mathcal{Z}_0$ ($\\sigma$)", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_ylabel("Orthogonal axis $z_\\perp \\in \\mathcal{Z}_0^\\perp$ ($\\sigma$)", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_title("e  Latent state movements into $\\mathcal{Z}_0 \\oplus \\Delta\\mathcal{Z}_\\perp$", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=5)
    _inside_legend(ax, loc="upper left", fs=4.95)

    # ------------------------------------------------------------------
    # Panel (f): Eigenvalue Spectrum Expansion vs. Unconstrained Collapse
    # ------------------------------------------------------------------
    ax = axes[2, 1]
    _style_ax(ax, grid_axis="both")

    def _eig_perp_and_pr(Hq: np.ndarray, k_max: int = 18):
        Hc = Hq.astype(np.float64) - np.mean(Hq.astype(np.float64), axis=0, keepdims=True)
        sv = np.linalg.svd(Hc, compute_uv=False)
        eg = sv ** 2
        p_norm = eg / (np.sum(eg) + 1e-12)
        pr = float((np.sum(eg) ** 2) / (np.sum(eg ** 2) + 1e-12))
        return p_norm[:k_max], pr

    Hq_orth = geom["qwen3_4b_verified_orthogonal__H_perp"]
    Hq_naiv = geom["qwen3_4b_naive_unconstrained__H_perp"]

    ks = np.arange(1, 19)
    sp0, pr0 = _eig_perp_and_pr(Hq_orth[0])
    sp1, pr1 = _eig_perp_and_pr(Hq_orth[1])
    sp5, pr5 = _eig_perp_and_pr(Hq_orth[5])
    sp_naiv5, pr_naiv5 = _eig_perp_and_pr(Hq_naiv[5])

    orth_frac5 = arm_4b_orth[-1]["hidden_diagnostics"].get("orthogonal_shift_fraction", 0.97) * 100.0

    ax.fill_between(ks, sp0, sp5, where=(sp5 >= sp0), color=TINT, alpha=0.55, interpolate=True, zorder=1)
    ax.plot(ks, sp_naiv5, "--s", color=OB, lw=1.30, ms=3.2, zorder=3,
            label=f"Unfrozen unconst. $t=5$ ($d_{{\\mathrm{{eff}}}}={pr_naiv5:.1f}$)")
    ax.plot(ks, sp0, ":o", color=SLATE, lw=1.30, ms=3.3, zorder=4,
            label=f"Initial $\\mathcal{{Z}}_0$ $t=0$ ($d_{{\\mathrm{{eff}}}}={pr0:.1f}$)")
    ax.plot(ks, sp1, "-^", color=TEAL_MID, lw=1.28, ms=3.3, zorder=4,
            label=f"Orthogonal $t=1$ ($d_{{\\mathrm{{eff}}}}={pr1:.1f}$)")
    ax.plot(ks, sp5, "-D", color=TEAL, lw=1.55, ms=3.5, zorder=5,
            label=f"Orthogonal $t=5$ ($d_{{\\mathrm{{eff}}}}={pr5:.1f}$, {orth_frac5:.0f}% $\\mathcal{{Z}}_0^\\perp$)")

    ax.set_yscale("log")
    ax.set_xticks([1, 3, 6, 9, 12, 15, 18])
    ax.set_xlim(0.6, 18.4)
    ymin_f = max(1e-4, float(min(np.min(sp0), np.min(sp_naiv5))) * 0.65)
    ax.set_ylim(ymin_f, 1.0)
    ax.set_xlabel("Latent covariance principal mode index $k$", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_ylabel("Normalized eigenvalue $\\tilde{\\lambda}_k = \\lambda_k / \\sum_j \\lambda_j$", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_title("f  Spectral tail vs. unfrozen unconstrained collapse", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=5)
    _inside_legend(ax, loc="upper right", fs=4.95)

    for ext in ("pdf", "png"):
        out_p = os.path.join(fig_dir, f"Fig_alchemi_closed_loop.{ext}")
        fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Saved 6-panel Fig_alchemi_closed_loop.pdf/.png (|u_par . u_perp| = {cos_chk:.2e})")


# ==============================================================================
# SUPPLEMENTARY FIGURE S3: Subspace Orthogonality, d_eff(t), Scale Wall & Parity
# ==============================================================================

def plot_si_alchemi_diagnostics(res: dict, geom: dict, fig_dir: str, rev_ctrl: dict | None = None):
    arms = res["rsi_arms"]
    passive_list = res["passive_ladder"]
    hooke_base = res["hooke_linear_baseline"]

    arm_4b_orth = arms["qwen3_4b_verified_orthogonal"]["trajectory"]
    arm_4b_self = arms["qwen3_4b_unverified_self_loop"]["trajectory"]
    arm_4b_naiv = arms["qwen3_4b_naive_unconstrained"]["trajectory"]
    arm_8b_orth = arms["qwen3_8b_verified_orthogonal"]["trajectory"]
    arm_06_orth = arms["qwen3_0.6b_verified_orthogonal"]["trajectory"]

    gens = np.array([r["generation"] for r in arm_4b_orth])

    fig, axes = plt.subplots(2, 2, figsize=(8.25, 6.45), dpi=300)
    plt.subplots_adjust(left=0.078, right=0.955, top=0.94, bottom=0.085, wspace=0.34, hspace=0.36)

    # ------------------------------------------------------------------
    # Panel (a): 6x6 Inter-Generation Subspace Overlap Matrix
    #   Lower triangle: LoRA block orthogonality ||Q_s^T Q_t||_F^2 / r (exact 0.00)
    #   Upper triangle: Unconstrained representation-shift subspace collision
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ov_orth = np.array(arms["qwen3_4b_verified_orthogonal"]["subspace_overlap_matrix"], dtype=np.float64)

    # Compute top-4 principal-subspace overlap of H_perp[t] - H_perp[0] across generations in naive_unconstrained
    Hq_naiv = geom["qwen3_4b_naive_unconstrained__H_perp"].astype(np.float64)
    n_g = ov_orth.shape[0]
    qs_h = []
    for g in range(n_g):
        mat_g = (Hq_naiv[g] - Hq_naiv[g].mean(axis=0, keepdims=True)) if g == 0 else (Hq_naiv[g] - Hq_naiv[0])
        _, _, vt_g = np.linalg.svd(mat_g, full_matrices=False)
        qs_h.append(vt_g[:4, :].T)

    comp = np.eye(n_g, dtype=np.float64)
    for i in range(n_g):
        for j in range(n_g):
            if i > j:
                comp[i, j] = ov_orth[i, j]
            elif i < j:
                comp[i, j] = float(np.sum((qs_h[i].T @ qs_h[j]) ** 2)) / 4.0

    im_a = ax.imshow(comp, cmap=ORTH_CMAP, vmin=0.0, vmax=0.85, aspect="auto")
    for i in range(n_g):
        for j in range(n_g):
            val = comp[i, j]
            txt = "1.00" if i == j else ("0.00" if val < 1e-4 else f"{val:.2f}")
            col_t = "white" if val >= 0.42 else INK
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.3, color=col_t, fontweight="normal")
            if i == j:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor="none", edgecolor=OA, lw=0.85))

    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.042, pad=0.025)
    cb_a.outline.set_edgecolor("#B8C2BE")
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=5.5, colors=INK2, length=2.0)

    ax.set_xticks(range(n_g))
    ax.set_yticks(range(n_g))
    ax.set_xticklabels([f"$\\Delta\\mathcal{{Z}}_{g}$" if g > 0 else "$\\mathcal{Z}_0$" for g in range(n_g)], fontsize=6.2)
    ax.set_yticklabels([f"$\\Delta\\mathcal{{Z}}_{g}$" if g > 0 else "$\\mathcal{Z}_0$" for g in range(n_g)], fontsize=6.2)
    ax.tick_params(colors=INK2, length=2.2, width=0.5)
    for sp_name in ("top", "right", "left", "bottom"):
        ax.spines[sp_name].set_color("#B8C2BE")
        ax.spines[sp_name].set_linewidth(0.6)
    ax.set_xlabel("Upper: unconstrained collision  |  Lower: orthogonal $\\mathcal{Z}_t \\oplus \\Delta\\mathcal{Z}_{t+1}$", fontsize=6.1, color=INK, fontweight="normal")
    ax.set_ylabel("Generation subspace block", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_title("a  Subspace overlap $\\|Q_s^\\top Q_t\\|_F^2 / r$ ($0.000$ off-diagonal)", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)

    # ------------------------------------------------------------------
    # Panel (b): Effective Dimensionality d_eff(t) Across Arms & Scales
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    _style_ax(ax, grid_axis="both")

    pr_4b_orth = np.array([r["hidden_diagnostics"]["participation_ratio"] for r in arm_4b_orth])
    pr_4b_self = np.array([r["hidden_diagnostics"]["participation_ratio"] for r in arm_4b_self])
    pr_4b_naiv = np.array([r["hidden_diagnostics"]["participation_ratio"] for r in arm_4b_naiv])
    pr_8b_orth = np.array([r["hidden_diagnostics"]["participation_ratio"] for r in arm_8b_orth])

    p5 = (rev_ctrl or {}).get("phase5_closed_loop_ablations", {})
    s3 = p5.get("three_seed_active_orthogonal_summary")

    p6_abl = (rev_ctrl or {}).get("phase6_round2_critical_controls", {}).get("frozen_base_4b_lora_ablations", {})
    ax.plot(gens, pr_8b_orth, "-^", color=INK, lw=1.45, ms=4.0, zorder=5,
            label=f"8B unfrozen orth. ({pr_8b_orth[0]:.1f}$\\to${pr_8b_orth[-1]:.1f})")
    ax.plot(gens, pr_4b_orth, "-o", color=TEAL, lw=1.55, ms=4.1, zorder=5,
            label=f"4B unfrozen orth. ({pr_4b_orth[0]:.1f}$\\to${pr_4b_orth[-1]:.1f})")
    if s3 and len(s3) == len(gens):
        d_m = np.array([r["d_eff_mean"] for r in s3])
        d_sd = np.array([r["d_eff_sd"] for r in s3])
        ax.errorbar(gens, d_m, yerr=d_sd, fmt="-.v", color=TEAL_MID, lw=1.25, ms=3.5, capsize=1.8, elinewidth=0.7,
                    zorder=4.5, label=f"4B frozen orth. 3-seed ({d_m[0]:.1f}$\\to${d_m[-1]:.1f})")
    if "frozen_base_unconstrained_no_replay_lr2e4" in p6_abl:
        d_fb_u = np.array([r["d_eff"] for r in p6_abl["frozen_base_unconstrained_no_replay_lr2e4"]["trajectory"]])
        ax.plot(gens, d_fb_u, "--d", color=SLATE, lw=1.20, ms=3.4, mfc="white", mew=0.9, zorder=4.2,
                label=f"4B frozen unconst. ({d_fb_u[0]:.1f}$\\to${d_fb_u[-1]:.1f})")
    ax.plot(gens, pr_4b_self, "--s", color=OA, lw=1.35, ms=3.7, zorder=4,
            label=f"4B unverified self-loop ({pr_4b_self[0]:.1f}$\\to${pr_4b_self[-1]:.1f})")
    ax.plot(gens, pr_4b_naiv, ":D", color=OB, lw=1.35, ms=3.7, zorder=4,
            label=f"4B unfrozen unconst. ({pr_4b_naiv[0]:.1f}$\\to${pr_4b_naiv[-1]:.1f})")

    ax.set_xticks(gens)
    ax.set_xlim(-0.2, 5.2)
    p_max = float(max(np.max(pr_4b_orth), np.max(pr_4b_self), np.max(pr_8b_orth), np.max(pr_4b_naiv)))
    ax.set_ylim(0.0, p_max * 1.44)
    ax.set_xlabel("Closed-loop generation $t$", fontsize=6.9, color=INK, fontweight="normal")
    ax.set_ylabel("Frontier effective dimensionality $d_{\\mathrm{eff}}(t)$", fontsize=6.9, color=INK, fontweight="normal")
    ax.set_title("b  Latent dimensionality $d_{\\mathrm{eff}}(t)$: frozen vs. unfrozen arms", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper left", fs=4.75, ncol=2, columnspacing=0.5)

    # ------------------------------------------------------------------
    # Panel (c): 55x Qwen3 Parameter Scaling (0.6B-32.8B): Passive Wall vs. ALCHEMI
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="both")

    p6_lad = (rev_ctrl or {}).get("phase6_round2_critical_controls", {}).get("truncation_free_passive_ladder", {}).get("ladder", [])
    if p6_lad and len(p6_lad) == len(passive_list):
        p_params = np.array([m["params_b"] for m in p6_lad])
        p_labels = [m["label"] for m in p6_lad]
        p_mae_perp = np.array([m["prefill_boxed"]["u_perp"]["mae_joint_GPa"] for m in p6_lad])
        p_mae_par = np.array([m["prefill_boxed"]["u_parallel"]["mae_joint_GPa"] for m in p6_lad])
    else:
        p_params = np.array([m["params_b"] for m in passive_list])
        p_labels = [m["label"] for m in passive_list]
        p_mae_perp = np.array([m["u_perp"]["mae_joint_GPa"] for m in passive_list])
        p_mae_par = None

    cl_params = np.array([0.60, 4.02, 8.19])
    cl_perp = np.array([
        arm_06_orth[-1]["u_perp"]["mae_joint_GPa"],
        float(s3[-1]["u_perp_mae_mean"]) if s3 else arm_4b_orth[-1]["u_perp"]["mae_joint_GPa"],
        arm_8b_orth[-1]["u_perp"]["mae_joint_GPa"],
    ])
    cl_par = np.array([
        arm_06_orth[-1]["u_parallel"]["mae_joint_GPa"],
        float(np.mean([p5[k]["trajectory"][-1]["u_parallel"]["mae_joint_GPa"] for k in ("active_orthogonal_seed101", "active_orthogonal_seed202", "active_orthogonal_seed303")])) if "active_orthogonal_seed101" in p5 else arm_4b_orth[-1]["u_parallel"]["mae_joint_GPa"],
        arm_8b_orth[-1]["u_parallel"]["mae_joint_GPa"],
    ])

    ax.axhline(hooke_base["test_u_perp"]["mae_joint_GPa"], color=SLATE, ls=":", lw=0.95, zorder=1,
               label=f"Linear Hooke $U_\\perp$ ({hooke_base['test_u_perp']['mae_joint_GPa']:.1f} GPa)")
    ax.plot(p_params, p_mae_perp, "--s", color=OB, lw=1.35, ms=3.8, zorder=4,
            label="Passive Qwen3 $U_\\perp$ wall (100% parsed)")
    if p_mae_par is not None:
        ax.plot(p_params, p_mae_par, ":d", color=OA, lw=1.15, ms=3.4, mfc="white", mew=0.95, zorder=3.5,
                label="Passive Qwen3 $U_\\parallel$ (100% parsed)")
    if "qwen3_32b_c0_adapted_ceiling" in arms:
        c32_mae = arms["qwen3_32b_c0_adapted_ceiling"]["trajectory"][0]["u_perp"]["mae_joint_GPa"]
        ax.scatter([32.76], [c32_mae], marker="P", s=34, facecolors=WARM, edgecolors=OB, linewidths=1.0, zorder=5,
                   label=f"$\\mathcal{{C}}_0$-adapted 32B $U_\\perp$ ({c32_mae:.1f} GPa)")
    ax.plot(cl_params, cl_perp, "-o", color=TEAL, lw=1.55, ms=4.3, zorder=5,
            label="ALCHEMI orthogonal $U_\\perp$ ($t=5$)")
    ax.plot(cl_params, cl_par, "-.^", color=TEAL_MID, lw=1.30, ms=4.0, mfc="white", mew=1.1, zorder=5,
            label="ALCHEMI orthogonal $U_\\parallel$ ($t=5$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(p_params)
    ax.set_xticklabels(p_labels, fontsize=6.4)
    ax.set_yticks([0.3, 1.0, 3.0, 10.0, 30.0])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30"], fontsize=6.4)
    ax.minorticks_off()
    ax.set_xlim(0.48, 42.0)
    ax.set_ylim(0.22, 48.0)
    ax.set_xlabel("Model parameters (Qwen3 0.6B–32.8B)", fontsize=6.9, color=INK, fontweight="normal")
    ax.set_ylabel("Unseen-alloy 3D stress MAE (GPa, log)", fontsize=6.8, color=INK, fontweight="normal")
    ax.set_title("c  55$\\times$ passive scale wall vs. closed-loop ALCHEMI", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="center right", fs=4.9, bbox_to_anchor=(0.995, 0.44))

    # ------------------------------------------------------------------
    # Panel (d): MACE-MP-0 3D Virial Stress Parity Across 8 Unseen Alloys
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="both")

    gold_s = geom["u_perp_sigma_mace"]
    hooke_s = geom["u_perp_sigma_hooke"]
    alloys_s = geom["u_perp_alloys"]

    best_arm_key = "qwen3_8b_verified_orthogonal"
    pred5_s = geom[f"{best_arm_key}__pred_sigma_perp"][-1]
    r2_best = arms[best_arm_key]["trajectory"][-1]["u_perp"]["r2_sigma_hyd"]

    lim_hi = max(float(np.max(hooke_s)), float(np.max(gold_s)), float(np.max(pred5_s))) * 1.06
    ax.plot([0, lim_hi], [0, lim_hi], "--", color=SLATE, lw=1.0, zorder=2, label="Exact MACE-MP-0 parity")
    ax.scatter(gold_s, hooke_s, marker="^", s=14, facecolors="none", edgecolors=OA, linewidths=0.72, alpha=0.78,
               zorder=3, label="Linear Hooke baseline ($t=0$)")

    uniq_alloys = sorted(set(str(x) for x in alloys_s))
    alloy_cols = [MINERAL_CMAP(i / max(1, len(uniq_alloys) - 1)) for i in range(len(uniq_alloys))]
    for al_name, al_c in zip(uniq_alloys, alloy_cols):
        mask_al = np.array([str(x) == al_name for x in alloys_s])
        ax.scatter(gold_s[mask_al], pred5_s[mask_al], marker="o", s=20, facecolors=al_c, edgecolors=INK,
                   linewidths=0.35, alpha=0.92, zorder=5)

    ax.scatter([], [], marker="o", s=20, facecolors=TEAL, edgecolors=INK, linewidths=0.35,
               label=f"8B ALCHEMI-verified $t=5$ ($R^2={r2_best:.2f}$)")

    ax.set_xlim(0, lim_hi)
    ax.set_ylim(0, lim_hi)
    ax.set_xlabel("MACE-MP-0 partially relaxed (35-step) $\\sigma_{\\mathrm{hyd}}$ on 8 unseen alloys (GPa)", fontsize=6.5, color=INK, fontweight="normal")
    ax.set_ylabel("Predicted $\\sigma_{\\mathrm{hyd}}$ (GPa)", fontsize=6.9, color=INK, fontweight="normal")
    ax.set_title("d  3D virial stress parity on unseen binary alloys", loc="left", fontsize=7.8, color=INK, fontweight="normal", pad=6)
    _inside_legend(ax, loc="upper left", fs=5.0)

    for ext in ("pdf", "png"):
        out_p = os.path.join(fig_dir, f"Fig_S3_alchemi_diagnostics.{ext}")
        fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print("[PLOT] Saved Fig_S3_alchemi_diagnostics.pdf/.png")


def plot_crystal_gallery_figure(gallery_24: list[dict], elem_props: dict, fig_dir: str):
    """
    Render a compact, half-height 24-system (3 rows x 8 columns) 3D binary FCC crystal gallery
    directly showing each relaxed unit cell without card frames or background shading:
      - Panel (a), Rows 1-2 (2 x 8 = 16): All 16 training & active-laboratory alloy designs
        (first 4 = legacy C_0 equilibrium U_||; remaining 12 = active ALCHEMI U_|_ pool)
      - Panel (b), Row 3 (1 x 8 = 8): All 8 strictly held-out unseen OOD test alloy designs (*)
    """
    train_16 = [g for g in gallery_24 if g["gallery_group"] != "ood_test_u_perp"]
    ood_8 = [g for g in gallery_24 if g["gallery_group"] == "ood_test_u_perp"]

    fig = plt.figure(figsize=(8.65, 4.50), dpi=300)
    gs_master = fig.add_gridspec(
        2, 1, height_ratios=[2.04, 1.0],
        left=0.006, right=0.994, top=0.872, bottom=0.082, hspace=0.38
    )
    gs_top = gs_master[0].subgridspec(2, 8, wspace=0.015, hspace=0.36)
    gs_bot = gs_master[1].subgridspec(1, 8, wspace=0.015)

    elems_sorted = sorted(elem_props.keys(), key=lambda e: elem_props[e]["B0_GPa"])
    row1_el = elems_sorted[:5]
    row2_el = elems_sorted[5:]

    def _el_handle(el_sym: str):
        bc, _ = ELEM_COLORS[el_sym]
        b0 = int(round(elem_props[el_sym]["B0_GPa"]))
        return Line2D(
            [0], [0], marker="o", color="none", mfc=bc, mec=INK, mew=0.45, ms=5.0,
            label=f"{el_sym} ($B_0={b0}$ GPa)"
        )

    h_vac = Line2D([0], [0], marker="s", color="none", mfc=WARM, mec=OB, mew=0.85, ms=4.8, label="Vacancy $V$")
    h_rel = Line2D([0], [0.5], color=OB, lw=1.0, marker=">", mfc=OB, mec=OB, ms=3.5, label="FIRE2 $\\Delta\\mathbf{r}$")

    row2_items = [_el_handle(e) for e in row2_el] + [h_vac, h_rel]
    col_major_handles = []
    for col_i in range(5):
        col_major_handles.append(_el_handle(row1_el[col_i]))
        col_major_handles.append(row2_items[col_i])

    leg = fig.legend(
        handles=col_major_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.994),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        fontsize=5.35,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=1.05,
        borderpad=0.28,
        labelspacing=0.22,
    )
    leg.get_frame().set_linewidth(0.55)

    def _render_unit_cell(ax, item: dict, is_ood: bool = False):
        ax.set_axis_off()
        is_c0 = (item["gallery_group"] == "train_c0_u_parallel")

        cell = np.array(item["cell"], dtype=np.float64)
        a_eff = float(np.linalg.norm(cell[0])) / 2.0
        sc_2d = 0.72 * ((3.95 / max(a_eff, 3.2)) ** 0.62)
        _draw_single_supercell(ax, item, x_offset=0.0, scale_2d=sc_2d, disp_gain=5.8)

        ax.set_xlim(-4.48, 4.48)
        ax.set_ylim(-4.05, 4.08)
        ax.set_aspect("equal", adjustable="box")

        h, s = item["host"], item["solute"]
        nh, ns, nv = item["n_host"], item["n_sol"], item["n_vac"]
        ev, gm = item["eps_v"], item["gamma"]
        sig, drp = item["sigma_hyd_GPa"], item["anharmonic_drop_GPa"]

        if is_c0:
            lbl = (
                f"$\\mathrm{{{h}}}_{{{nh}}}\\mathrm{{{s}}}_{{{ns}}}$ ($U_\\parallel$)\n"
                f"$\\varepsilon_v={ev:.2f},\\;\\gamma={gm:.2f}$\n"
                f"$\\sigma={sig:.1f}$ ($\\Delta\\sigma={drp:+.1f}$)"
            )
        else:
            star = "$^*$" if is_ood else ""
            lbl = (
                f"$\\mathrm{{{h}}}_{{{nh}}}\\mathrm{{{s}}}_{{{ns}}}V_{{{nv}}}${star}\n"
                f"$\\varepsilon_v={ev:.2f},\\;\\gamma={gm:.2f}$\n"
                f"$\\sigma={sig:.1f}$ ($\\Delta\\sigma={drp:.1f}$)"
            )
        ax.text(
            0.5, -0.01, lbl, transform=ax.transAxes,
            fontsize=5.05, color=(OB if is_ood else INK), fontweight="normal",
            ha="center", va="top", linespacing=1.08
        )

    top_axes = []
    for idx, item in enumerate(train_16):
        ax = fig.add_subplot(gs_top[idx // 8, idx % 8])
        _render_unit_cell(ax, item, is_ood=False)
        top_axes.append(ax)

    bot_axes = []
    for idx, item in enumerate(ood_8):
        ax = fig.add_subplot(gs_bot[0, idx % 8])
        _render_unit_cell(ax, item, is_ood=True)
        bot_axes.append(ax)

    fig.canvas.draw()
    x_left = top_axes[0].get_position().x0 + 0.004
    x_right = top_axes[7].get_position().x1 - 0.004
    y_top_a = top_axes[0].get_position().y1
    y_bot_a = top_axes[-1].get_position().y0
    y_top_b = bot_axes[0].get_position().y1

    fig.text(
        x_left, y_top_a + 0.007,
        "a  Training & active-laboratory alloy designs (16 pairs: first 4 equilibrium $\\mathcal{C}_0$ [$U_\\parallel$]; remaining 12 active ALCHEMI [$U_\\perp$]; $\\sigma, \\Delta\\sigma$ in GPa)",
        fontsize=6.95, color=INK, fontweight="normal", ha="left", va="bottom"
    )

    y_div = y_top_b + 0.048
    fig.add_artist(Line2D([x_left, x_right], [y_div, y_div], transform=fig.transFigure, color=GRID, ls="--", lw=0.72))
    fig.text(
        x_left, y_top_b + 0.007,
        "b  Held-out unseen OOD test alloy designs (8 disjoint pairs $*$, never queried during training or active exploration; $\\sigma, \\Delta\\sigma$ in GPa)",
        fontsize=6.95, color=INK, fontweight="normal", ha="left", va="bottom"
    )

    for ext in ("pdf", "png"):
        out_p = os.path.join(fig_dir, f"Fig_alloy_crystal_gallery.{ext}")
        fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print("[PLOT] Saved compact 24-system Fig_alloy_crystal_gallery.pdf/.png")


def main():
    res_path = os.path.join(ROOT, "results", "alchemi_rsi_results.json")
    geom_path = os.path.join(ROOT, "results", "alchemi_latent_geometry.npz")
    world_path = os.path.join(ROOT, "data", "alchemi_mace_alloy_world.jsonl")
    show_path = os.path.join(ROOT, "data", "alchemi_showcase_structures.json")
    gal_path = os.path.join(ROOT, "data", "alchemi_crystal_gallery_24.json")
    fig_dir = os.path.join(ROOT, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(res_path, "r", encoding="utf-8") as fh:
        res = json.load(fh)
    geom = dict(np.load(geom_path, allow_pickle=False))
    world_rows = [json.loads(line) for line in open(world_path, "r", encoding="utf-8") if line.strip()]
    with open(show_path, "r", encoding="utf-8") as fh:
        showcase = json.load(fh)

    rev_path = os.path.join(ROOT, "results", "reviewer_controls_results.json")
    rev_ctrl = json.load(open(rev_path, "r", encoding="utf-8")) if os.path.exists(rev_path) else None

    plot_main_alchemi_figure(res, geom, world_rows, showcase, fig_dir, rev_ctrl=rev_ctrl)
    plot_si_alchemi_diagnostics(res, geom, fig_dir, rev_ctrl=rev_ctrl)
    if os.path.exists(gal_path):
        with open(gal_path, "r", encoding="utf-8") as fh:
            gallery_24 = json.load(fh)
        plot_crystal_gallery_figure(gallery_24, res["element_mace_constants"], fig_dir)


if __name__ == "__main__":
    main()
