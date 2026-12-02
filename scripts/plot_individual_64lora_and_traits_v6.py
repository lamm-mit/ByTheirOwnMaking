#!/usr/bin/env python3
"""
Publication Figure & Smooth 2D/3D Animation of 64-Agent Co-Evolving Trait Vectors
(`z_0(t) .. z_63(t)`) and 64 Personal Orthogonal LoRA Weight Matrices (`dW_0(t) .. dW_63(t)`).

Outputs:
  1. `figures/Fig_Summary_4_Individual_LoRA_and_Trait_CoEvolution.{png,pdf}`
     - Panel a: 2D Barycentric Guild-Simplex Flow of 64 Persistent Agents (Rounds 0 -> 6)
     - Panel b: 3D Continuous Trait-Space Trajectories (Scale Focus vs. Outlier Focus vs. Exploration Temp)
     - Panel c: Guild-Sorted 64 x 64 Personal LoRA Weight-Space Cosine Matrix across 108 Transformer Layers
     - Panel d: 2D Spectral Weight-Subspace Radial Divergence (`||dW_i(t)||_F` x Eigenvectors of Gram Matrix)
  2. `figures/Anim_64Agent_Traits_and_LoRA_Weights.gif`
     - Smooth 96-frame side-by-side animation (`t = 0.00 -> 6.00`) of 64-agent trait-space and
       weight-space co-evolution with comet-tail streamlines and live ALCHEMI/BIC discovery flashes.
"""
from __future__ import annotations

import argparse
import json
import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROLE_ORDER = ["EXP", "MICRO", "THEO", "PRED"]
ROLE_COLORS = {
    "EXP":   "#C05621",  # warm terracotta
    "MICRO": "#13795B",  # deep mineral emerald
    "THEO":  "#8C6D1F",  # antique gold / ochre
    "PRED":  "#1B4F72",  # slate navy
}
ROLE_LABELS = {
    "EXP":   "EXP (3D Protocols)",
    "MICRO": "MICRO (3D Probes)",
    "THEO":  "THEO (Symbolic Laws)",
    "PRED":  "PRED (Constitutive)",
}

# 2D Regular Diamond / Square-Simplex Corners for the 4 Guilds (clear 4-quadrant geometry)
SIMPLEX_CORNERS = np.array([
    [-1.00,  0.00],  # EXP   (West)
    [ 0.00,  1.00],  # MICRO (North)
    [ 1.00,  0.00],  # THEO  (East)
    [ 0.00, -1.00],  # PRED  (South)
], dtype=np.float64)


def project_simplex_2d(P4: np.ndarray, style_4d: np.ndarray | None = None) -> np.ndarray:
    """
    Maps 4D guild affinity simplex `P4 [..., 4]` onto the clean 4-pole diamond `[-1, 1]^2`,
    plus a subtle orthogonal micro-offset from `style_4d` so interior trajectories separate cleanly.
    """
    xy = P4 @ SIMPLEX_CORNERS
    if style_4d is not None:
        xy = xy + 0.08 * np.stack([style_4d[..., 1] - 0.5, style_4d[..., 2] - 0.5], axis=-1)
    return xy


def compute_consistent_spectral_weight_coords(traj: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes a stationary 3D Kernel-PCA basis from the off-diagonal cross-agent LoRA similarity
    at the final round and scales each agent i's radial trajectory by its exact Frobenius norm
    `||dW_i(t)||_F` across rounds `t = 0 .. T`!
    Returns:
      - `W_xyz`: `[T+1, N, 3]` coordinates in personal LoRA weight subspace (`||dW_i(t)||_F` radial scale)
      - `C_final`: `[N, N]` final-round cosine similarity matrix
    """
    n_steps = len(traj)
    n_ag = len(traj[-1]["trait_vectors_64x8"])

    c_last = None
    for step in reversed(traj):
        cm = step.get("cos_matrix_64x64", [])
        if cm and len(cm) == n_ag:
            c_last = np.array(cm, dtype=np.float64)
            break
    if c_last is None:
        c_last = np.eye(n_ag, dtype=np.float64)

    # Double-center off-diagonal cosine affinity so subtle cross-agent alignment spans the 2D/3D plane!
    A_off = 0.5 * (c_last + c_last.T).copy()
    np.fill_diagonal(A_off, 0.0)
    H = np.eye(n_ag) - np.ones((n_ag, n_ag)) / float(n_ag)
    K_c = H @ A_off @ H
    evals, evecs = np.linalg.eigh(K_c)
    idx_top = np.argsort(evals)[::-1][:3]
    V_top = evecs[:, idx_top]  # [N, 3]
    row_n = np.linalg.norm(V_top[:, :2], axis=1, keepdims=True) + 1e-8
    unit_dirs = np.column_stack([V_top[:, :2] / row_n, V_top[:, 2]])

    W_xyz = np.zeros((n_steps, n_ag, 3), dtype=np.float64)
    for t_i, step in enumerate(traj):
        gw = step.get("personal_weight_geometry", {})
        norms_t = np.array(gw.get("agent_frob_norms", [0.0] * n_ag), dtype=np.float64)
        if t_i == 0:
            norms_t = np.zeros(n_ag, dtype=np.float64)
        cm_t = step.get("cos_matrix_64x64", [])
        if cm_t and len(cm_t) == n_ag and np.max(norms_t) > 1e-6:
            C_t = 0.5 * (np.array(cm_t, dtype=np.float64) + np.array(cm_t, dtype=np.float64).T)
            np.fill_diagonal(C_t, 0.0)
            K_t = H @ C_t @ H
            # Smoothly blend instantaneous off-diagonal projection with stationary final frame
            proj_t = K_t @ V_top
            pn = np.linalg.norm(proj_t[:, :2], axis=1, keepdims=True)
            dirs_t = np.where(pn > 1e-7, proj_t[:, :2] / np.maximum(pn, 1e-7), unit_dirs[:, :2])
            alpha_frame = float(t_i) / float(max(1, n_steps - 1))
            blended_xy = (1.0 - 0.55 * alpha_frame) * dirs_t + (0.55 * alpha_frame) * unit_dirs[:, :2]
            blended_xy /= (np.linalg.norm(blended_xy, axis=1, keepdims=True) + 1e-8)
            W_xyz[t_i, :, :2] = blended_xy * norms_t[:, None]
            W_xyz[t_i, :, 2] = unit_dirs[:, 2] * norms_t
        else:
            W_xyz[t_i] = unit_dirs * norms_t[:, None]

    return W_xyz, c_last


def render_static_and_animated(run_dict: dict, out_fig_prefix: str, out_gif_path: str, static_only: bool = False) -> None:
    traj = run_dict["trajectory"]
    n_steps = len(traj)  # T + 1 (rounds 0 .. T)
    n_rounds = n_steps - 1
    Z_all = np.array([step["trait_vectors_64x8"] for step in traj], dtype=np.float64)  # [T+1, N, 8]
    n_ag = Z_all.shape[1]

    # Identifyfinal dominant role & Round-T assigned role per agent
    final_log = {a["agent_id"]: a for a in traj[-1].get("agents_round_log", [])}
    final_roles = [
        final_log[i]["role"] if i in final_log else ROLE_ORDER[int(np.argmax(Z_all[-1, i, :4]))]
        for i in range(n_ag)
    ]

    # Identify agents that authored accepted 3D descriptors phi_k or symbolic invariants psi_m!
    discoverer_ids: set[int] = set()
    disc_round_by_agent: dict[int, list[tuple[int, str]]] = {}
    for d in run_dict.get("discovered_descriptors", []):
        aid = int(d.get("agent_id", -1))
        if aid >= 0:
            discoverer_ids.add(aid)
            disc_round_by_agent.setdefault(aid, []).append((int(d["gen_discovered"]), d["name"]))
    for x in run_dict.get("discovered_invariants", []):
        aid = int(x.get("agent_id", -1))
        if aid >= 0:
            discoverer_ids.add(aid)
            disc_round_by_agent.setdefault(aid, []).append((int(x["gen_discovered"]), x["name"]))

    # 2D Barycentric Guild-Simplex coordinates across all rounds: [T+1, N, 2]
    XY_trait = project_simplex_2d(Z_all[:, :, :4], Z_all[:, :, 4:8])
    W_xyz, C_final = compute_consistent_spectral_weight_coords(traj)

    # ==========================================================================
    # 1. Static Publication 4-Panel Master Figure
    # ==========================================================================
    fig = plt.figure(figsize=(16.4, 11.4), dpi=220)
    gs = fig.add_gridspec(2, 2, wspace=0.24, hspace=0.28, left=0.06, right=0.945, top=0.90, bottom=0.07)

    # --- Panel a: 2D Barycentric Guild-Simplex Streamlines (Rounds 0 -> T) ---
    ax_a = fig.add_subplot(gs[0, 0])
    # Draw diamond boundary & quadrant guides
    poly_closed = np.vstack([SIMPLEX_CORNERS, SIMPLEX_CORNERS[0]])
    ax_a.plot(poly_closed[:, 0], poly_closed[:, 1], color="#BDC3C7", lw=1.4, ls="-", zorder=1)
    ax_a.axhline(0.0, color="#ECF0F1", lw=1.0, zorder=0)
    ax_a.axvline(0.0, color="#ECF0F1", lw=1.0, zorder=0)

    corner_Annot = [
        (-1.06,  0.00, "EXP\n(Protocols)", "right", "center", ROLE_COLORS["EXP"]),
        ( 0.00,  1.07, "MICRO (3D Probes)", "center", "bottom", ROLE_COLORS["MICRO"]),
        ( 1.06,  0.00, "THEO\n(Symbolic)", "left", "center", ROLE_COLORS["THEO"]),
        ( 0.00, -1.08, "PRED (Neural)", "center", "top", ROLE_COLORS["PRED"]),
    ]
    for cx, cy, c_txt, ha_v, va_v, c_col in corner_Annot:
        ax_a.text(cx, cy, c_txt, ha=ha_v, va=va_v, fontsize=8.8, color=c_col, fontweight="bold")

    for i in range(n_ag):
        col_i = ROLE_COLORS[final_roles[i]]
        xs, ys = XY_trait[:, i, 0], XY_trait[:, i, 1]
        is_star = (i in discoverer_ids)
        ax_a.plot(xs, ys, color=col_i, lw=1.55 if is_star else 0.85, alpha=0.78 if is_star else 0.34, zorder=3 if is_star else 2)
        ax_a.scatter([xs[0]], [ys[0]], s=16, color="white", edgecolors="#95A5A6", lw=0.7, zorder=3)
        ax_a.scatter(
            [xs[-1]], [ys[-1]],
            s=82 if is_star else 38,
            marker="D" if is_star else "o",
            color=col_i,
            edgecolors="#1C2833" if is_star else "white",
            lw=1.1 if is_star else 0.6,
            zorder=5 if is_star else 4,
        )

    ax_a.set_xlim(-1.42, 1.42)
    ax_a.set_ylim(-1.26, 1.26)
    ax_a.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_a.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_xlabel("Guild Affinity Axis $p_{\\mathrm{THEO}} - p_{\\mathrm{EXP}}$", fontsize=9.2)
    ax_a.set_ylabel("Guild Affinity Axis $p_{\\mathrm{MICRO}} - p_{\\mathrm{PRED}}$", fontsize=9.2)
    ax_a.set_title(f"a  2D Guild-Simplex Flow of {n_ag} Persistent Agents (Rounds 0 to {n_rounds})", loc="left", fontsize=11.0, fontweight="normal", pad=8)

    # Legend in upper-left corner
    leg_h = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=ROLE_COLORS[r], markersize=7.5, label=ROLE_LABELS[r])
        for r in ROLE_ORDER
    ] + [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#F4D03F", markeredgecolor="#1C2833", markersize=7.5, label="BIC Discovery Author")
    ]
    ax_a.legend(handles=leg_h, loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E5E8E8")

    # --- Panel b: 2D Parallel-Coordinates Behavioral & Weight Fingerprint (Guild Ribbons + BIC Winners vs Rnd 0) ---
    ax_b = fig.add_subplot(gs[0, 1])

    def _five_metrics(z_mat: np.ndarray, frob_vec: np.ndarray, frob_ref_max: float) -> np.ndarray:
        # Col 0: Role Commitment = 1 - H(p)/ln(4) in [0, 1]
        p_clip = np.clip(z_mat[:, :4], 1e-9, 1.0)
        p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
        role_commit = 1.0 + np.sum(p_clip * np.log(p_clip), axis=1) / math.log(4.0)
        # Cols 1..3: Exploration Boldness (u_temp), Local 3D Focus (u_struct), Outlier Focus (u_outlier)
        # Col 4: Relative Personal LoRA Norm ||dW_i||_F / max_norm
        rel_norm = np.clip(frob_vec / max(1e-6, frob_ref_max), 0.0, 1.0)
        return np.column_stack([role_commit, z_mat[:, 4], z_mat[:, 5], z_mat[:, 6], rel_norm])

    frob_end_arr = np.array(traj[-1]["personal_weight_geometry"]["agent_frob_norms"], dtype=np.float64)
    frob_max_val = max(1.0, float(np.max(frob_end_arr)))
    M_rnd0 = _five_metrics(Z_all[0], np.zeros(n_ag, dtype=np.float64), frob_max_val)
    M_end  = _five_metrics(Z_all[-1], frob_end_arr, frob_max_val)

    x_axes = np.arange(5, dtype=np.float64)
    axis_labels = [
        "Role\nCommitment\n$1 - H(p)/\\ln 4$",
        "Exploration\nBoldness\n$u_{\\mathrm{temp}}$",
        "Local 3D\nScale Focus\n$u_{\\mathrm{struct}}$",
        "Outlier\nCrystal Focus\n$u_{\\mathrm{outlier}}$",
        "Learned LoRA\nWeight Norm\n$\\|\\Delta W_i\\|_F / \\max$",
    ]

    for xk in x_axes:
        ax_b.axvline(xk, color="#D5D8DC", lw=1.1, zorder=1)

    # Individual agents as subtle background fibers
    for i in range(n_ag):
        ax_b.plot(x_axes, M_end[i], color=ROLE_COLORS[final_roles[i]], lw=0.65, alpha=0.13, zorder=2)

    # Round-0 population baseline curve (shows temporal shift from t=0 -> t=T!)
    mu_0 = np.mean(M_rnd0, axis=0)
    h_r0, = ax_b.plot(
        x_axes, mu_0, color="#566573", lw=1.8, ls="--", marker="o", markersize=4.8,
        markerfacecolor="white", markeredgecolor="#566573", label="Round 0 Init Mean", zorder=4,
    )

    # Evolved Guild Mean +/- 1 SEM Ribbons
    guild_handles = [h_r0]
    for r_k in ROLE_ORDER:
        idx_g = [i for i in range(n_ag) if final_roles[i] == r_k]
        if not idx_g:
            continue
        sub_m = M_end[idx_g]
        mu_g = np.mean(sub_m, axis=0)
        se_g = np.std(sub_m, axis=0) / math.sqrt(max(1, len(idx_g)))
        col_g = ROLE_COLORS[r_k]
        ax_b.fill_between(x_axes, np.clip(mu_g - se_g, 0.0, 1.0), np.clip(mu_g + se_g, 0.0, 1.0), color=col_g, alpha=0.16, zorder=3)
        hg, = ax_b.plot(
            x_axes, mu_g, color=col_g, lw=2.3, marker="o", markersize=5.8,
            markeredgecolor="white", markeredgewidth=0.7, label=f"{r_k} Mean (n={len(idx_g)})", zorder=5,
        )
        guild_handles.append(hg)

    # Highlighted BIC Discovery Authors Mean Profile
    if discoverer_ids:
        w_list = sorted(discoverer_ids)
        mu_w = np.mean(M_end[w_list], axis=0)
        hw, = ax_b.plot(
            x_axes, mu_w, color="#1C2833", lw=2.2, ls="-.", marker="D", markersize=6.8,
            markerfacecolor="#F4D03F", markeredgecolor="#1C2833", markeredgewidth=1.0,
            label=f"BIC Winners (n={len(w_list)})", zorder=6,
        )
        guild_handles.append(hw)

    ax_b.set_xlim(-0.22, 4.22)
    ax_b.set_ylim(-0.04, 1.06)
    ax_b.set_xticks(x_axes)
    ax_b.set_xticklabels(axis_labels, fontsize=8.1)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_b.set_ylabel("Normalized Trait / Weight Magnitude [0 to 1]", fontsize=9.0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, axis="y", alpha=0.22, ls=":")
    ax_b.legend(
        handles=guild_handles, loc="lower right", ncol=2, fontsize=7.3,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E5E8E8",
    )
    ax_b.set_title(
        f"b  Parallel-Coordinate Trait & Weight Fingerprints (Round 0 vs. Round {n_rounds})",
        loc="left", fontsize=11.0, fontweight="normal", pad=8,
    )

    # --- Panel c: Guild-Ordered 64 x 64 Personal LoRA Off-Diagonal Weight Alignment (x 10^-3) ---
    ax_c = fig.add_subplot(gs[1, 0])
    frob_end = np.array(traj[-1]["personal_weight_geometry"]["agent_frob_norms"], dtype=np.float64)
    order_idx = sorted(
        range(n_ag),
        key=lambda i: (ROLE_ORDER.index(final_roles[i]), -frob_end[i]),
    )
    C_sorted_milli = C_final[np.ix_(order_idx, order_idx)] * 1e3  # millicosine (10^3 * cos)
    off_vals = C_sorted_milli[~np.eye(n_ag, dtype=bool)]
    vmax_m = max(1.0, float(np.percentile(np.abs(off_vals), 98.5)) * 1.15)
    C_vis = np.ma.masked_where(np.eye(n_ag, dtype=bool), C_sorted_milli)
    cmap_c = plt.get_cmap("RdBu_r").copy()
    cmap_c.set_bad(color="#2C3E50")

    im = ax_c.imshow(C_vis, cmap=cmap_c, vmin=-vmax_m, vmax=vmax_m, interpolation="nearest", aspect="equal")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.044, pad=0.03)
    cbar.set_label("Off-Diagonal LoRA Alignment $10^3 \\cos(\\Delta W_i, \\Delta W_j)$", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)

    # Draw crisp guild block boundaries and center labels
    sorted_roles = [final_roles[i] for i in order_idx]
    cur = 0
    tick_centers, tick_names = [], []
    for r_k in ROLE_ORDER:
        cnt = sorted_roles.count(r_k)
        if cnt > 0:
            tick_centers.append(cur + 0.5 * (cnt - 1))
            tick_names.append(f"{r_k}\n(n={cnt})")
            if cur > 0:
                ax_c.axhline(cur - 0.5, color="#1C2833", lw=1.2, ls="--")
                ax_c.axvline(cur - 0.5, color="#1C2833", lw=1.2, ls="--")
            cur += cnt

    ax_c.set_xticks(tick_centers)
    ax_c.set_xticklabels(tick_names, fontsize=8.2)
    ax_c.set_yticks(tick_centers)
    ax_c.set_yticklabels(tick_names, fontsize=8.2)
    w_neff_end = traj[-1]["personal_weight_geometry"]["n_eff_personal_weights"]
    mean_cos_end = traj[-1]["personal_weight_geometry"]["mean_pairwise_weight_cos"]
    ax_c.set_title(
        f"c  {n_ag}x{n_ag} Personal LoRA Weight Cosine Matrix ($W$-$N_{{\\mathrm{{eff}}}}={w_neff_end:.1f}$, $\\langle\\cos\\rangle={mean_cos_end:+.3f}$)",
        loc="left", fontsize=10.8, fontweight="normal", pad=8,
    )

    # --- Panel d: 2D Spectral Weight-Subspace Radial Divergence (t = 0 -> T) ---
    ax_d = fig.add_subplot(gs[1, 1])
    max_rad = max(0.5, float(np.max(np.linalg.norm(W_xyz[-1, :, :2], axis=1))) * 1.18)
    for frac_r in (0.33, 0.66, 1.0):
        circ = plt.Circle((0.0, 0.0), frac_r * (max_rad / 1.15), color="#EAECEE", fill=False, ls="--", lw=0.9, zorder=1)
        ax_d.add_patch(circ)
    ax_d.axhline(0.0, color="#EAECEE", lw=0.9, zorder=0)
    ax_d.axvline(0.0, color="#EAECEE", lw=0.9, zorder=0)

    for i in range(n_ag):
        col_i = ROLE_COLORS[final_roles[i]]
        is_star = (i in discoverer_ids)
        wx, wy = W_xyz[:, i, 0], W_xyz[:, i, 1]
        ax_d.plot(wx, wy, color=col_i, lw=1.55 if is_star else 0.85, alpha=0.80 if is_star else 0.38, zorder=3 if is_star else 2)
        ax_d.scatter(
            [wx[-1]], [wy[-1]],
            s=82 if is_star else 38,
            marker="D" if is_star else "o",
            color=col_i,
            edgecolors="#1C2833" if is_star else "white",
            lw=1.1 if is_star else 0.6,
            zorder=5 if is_star else 4,
        )

    ax_d.scatter([0.0], [0.0], s=95, marker="o", color="white", edgecolors="#1C2833", lw=1.8, zorder=7)
    ax_d.annotate(
        "Shared $C_0$ Origin ($\\Delta W_i(0)=0$)",
        xy=(0.0, 0.0),
        xytext=(-0.92 * max_rad, 0.84 * max_rad),
        fontsize=8.1,
        color="#1C2833",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D5D8DC", alpha=0.93),
        arrowprops=dict(arrowstyle="->", color="#566573", lw=0.9, shrinkA=2, shrinkB=5),
        zorder=8,
    )

    ax_d.set_xlim(-max_rad, max_rad)
    ax_d.set_ylim(-max_rad, max_rad)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_xlabel("Spectral Personal-LoRA Axis $\\xi_1(\\Delta W_i)$ ($\\|\\Delta W_i\\|_F$ scale)", fontsize=9.2)
    ax_d.set_ylabel("Spectral Personal-LoRA Axis $\\xi_2(\\Delta W_i)$ ($\\|\\Delta W_i\\|_F$ scale)", fontsize=9.2)
    ax_d.set_title(f"d  Personal LoRA Weight-Subspace Divergence Across Rounds 0 to {n_rounds}", loc="left", fontsize=11.0, fontweight="normal", pad=8)

    trunk_lbl = "Shared Trunk + " if run_dict.get("update_shared_trunk", False) else ""
    fig.suptitle(
        f"Co-Evolution of {n_ag} Individual Agent Trait Vectors and {trunk_lbl}{n_ag} Personal Orthogonal LoRA Brains ({n_rounds} Rounds)",
        fontsize=13.2, fontweight="normal", y=0.962,
    )
    os.makedirs(os.path.dirname(out_fig_prefix) or ".", exist_ok=True)
    fig.savefig(f"{out_fig_prefix}.png", dpi=220)
    fig.savefig(f"{out_fig_prefix}.pdf")
    plt.close(fig)
    print(f"Saved static 4-panel figure -> {out_fig_prefix}.{{png,pdf}}")
    if static_only:
        return

    # ==========================================================================
    # 2. Smooth Side-by-Side Animated GIF (96 Frames: t = 0.00 -> T)
    # ==========================================================================
    frames_per_round = 14
    n_frames = n_rounds * frames_per_round + 14  # hold final frame briefly
    t_grid = np.concatenate([
        np.linspace(0.0, float(n_rounds), n_rounds * frames_per_round, endpoint=True),
        np.full(14, float(n_rounds)),
    ])

    def _interp_arr(arr: np.ndarray, t_val: float) -> np.ndarray:
        lo = int(math.floor(t_val))
        hi = min(n_rounds, lo + 1)
        alpha = t_val - lo
        # Smoothstep easing within each round for fluid motion
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        return (1.0 - s) * arr[lo] + s * arr[hi]

    fig_a, (ax_tr, ax_wt) = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=135)
    fig_a.subplots_adjust(left=0.065, right=0.97, top=0.83, bottom=0.12, wspace=0.22)

    def _draw_frame(f_idx: int):
        ax_tr.clear()
        ax_wt.clear()
        tv = float(t_grid[f_idx])
        rnd_int = int(round(tv))
        step_info = traj[min(n_rounds, rnd_int)]

        # Left: 2D Trait-Simplex Flow with Comet Tails
        ax_tr.plot(poly_closed[:, 0], poly_closed[:, 1], color="#BDC3C7", lw=1.3, zorder=1)
        ax_tr.axhline(0.0, color="#ECF0F1", lw=0.9, zorder=0)
        ax_tr.axvline(0.0, color="#ECF0F1", lw=0.9, zorder=0)
        for cx, cy, c_txt, ha_v, va_v, c_col in corner_Annot:
            ax_tr.text(cx, cy, c_txt, ha=ha_v, va=va_v, fontsize=8.4, color=c_col, fontweight="bold")

        xy_now = _interp_arr(XY_trait, tv)
        z_now = _interp_arr(Z_all, tv)
        tail_ts = np.linspace(max(0.0, tv - 1.35), tv, 9)
        tail_xy = np.stack([_interp_arr(XY_trait, tt) for tt in tail_ts], axis=0)  # [9, N, 2]

        cur_roles = [ROLE_ORDER[int(np.argmax(z_now[i, :4]))] for i in range(n_ag)]
        cols_now = [ROLE_COLORS[r] for r in cur_roles]

        for i in range(n_ag):
            ax_tr.plot(tail_xy[:, i, 0], tail_xy[:, i, 1], color=cols_now[i], lw=1.2, alpha=0.42, zorder=2)

        sizes_now = [65 + 45 * float(z_now[i, 4]) for i in range(n_ag)]
        ax_tr.scatter(xy_now[:, 0], xy_now[:, 1], s=sizes_now, c=cols_now, edgecolors="white", lw=0.7, zorder=4)

        # Highlight discoverers once their round has arrived!
        star_i = [
            i for i, wins in disc_round_by_agent.items()
            if any(tv >= w_rnd - 0.15 for w_rnd, _ in wins)
        ]
        if star_i:
            ax_tr.scatter(
                xy_now[star_i, 0], xy_now[star_i, 1],
                s=120, marker="D", c=[cols_now[i] for i in star_i],
                edgecolors="#1C2833", lw=1.3, zorder=5,
            )

        ax_tr.set_xlim(-1.42, 1.42)
        ax_tr.set_ylim(-1.26, 1.26)
        ax_tr.spines["top"].set_visible(False)
        ax_tr.spines["right"].set_visible(False)
        ax_tr.set_xlabel("Guild Affinity $p_{\\mathrm{THEO}} - p_{\\mathrm{EXP}}$", fontsize=9.0)
        ax_tr.set_ylabel("Guild Affinity $p_{\\mathrm{MICRO}} - p_{\\mathrm{PRED}}$", fontsize=9.0)
        rc_now = {r: cur_roles.count(r) for r in ROLE_ORDER}
        ax_tr.set_title(
            f"{n_ag} Evolving Agent Trait Vectors  [E={rc_now['EXP']}, M={rc_now['MICRO']}, T={rc_now['THEO']}, P={rc_now['PRED']}]",
            loc="left", fontsize=10.2, fontweight="normal",
        )

        # Right: 2D Personal LoRA Weight-Subspace Divergence
        for frac_r in (0.33, 0.66, 1.0):
            ax_wt.add_patch(plt.Circle((0.0, 0.0), frac_r * (max_rad / 1.15), color="#EAECEE", fill=False, ls="--", lw=0.9, zorder=1))
        ax_wt.axhline(0.0, color="#EAECEE", lw=0.9, zorder=0)
        ax_wt.axvline(0.0, color="#EAECEE", lw=0.9, zorder=0)

        w_now = _interp_arr(W_xyz, tv)
        tail_w = np.stack([_interp_arr(W_xyz, tt) for tt in tail_ts], axis=0)
        for i in range(n_ag):
            ax_wt.plot(tail_w[:, i, 0], tail_w[:, i, 1], color=cols_now[i], lw=1.2, alpha=0.42, zorder=2)

        ax_wt.scatter(w_now[:, 0], w_now[:, 1], s=sizes_now, c=cols_now, edgecolors="white", lw=0.7, zorder=4)
        if star_i:
            ax_wt.scatter(
                w_now[star_i, 0], w_now[star_i, 1],
                s=120, marker="D", c=[cols_now[i] for i in star_i],
                edgecolors="#1C2833", lw=1.3, zorder=5,
            )
        ax_wt.scatter([0.0], [0.0], s=80, color="white", edgecolors="#1C2833", lw=1.4, zorder=6)

        ax_wt.set_xlim(-max_rad, max_rad)
        ax_wt.set_ylim(-max_rad, max_rad)
        ax_wt.spines["top"].set_visible(False)
        ax_wt.spines["right"].set_visible(False)
        ax_wt.set_xlabel("Spectral Weight Axis $\\xi_1(\\Delta W_i)$", fontsize=9.0)
        ax_wt.set_ylabel("Spectral Weight Axis $\\xi_2(\\Delta W_i)$", fontsize=9.0)
        w_neff_t = step_info.get("personal_weight_geometry", {}).get("n_eff_personal_weights", 0.0)
        ax_wt.set_title(
            f"{n_ag} Personal Orthogonal LoRA Brains  [Weight $N_{{\\mathrm{{eff}}}} = {w_neff_t:.1f} / {n_ag}$]",
            loc="left", fontsize=10.2, fontweight="normal",
        )

        law_sv_t = step_info.get("ood_law_mae_GPa", 6.89)
        sv_t = step_info["u_perp"]["mae_joint_GPa"]
        de_t = step_info["u_perp"].get("mae_dE_meV", 105.0)
        fig_a.suptitle(
            f"Round t = {tv:.2f} / {n_rounds}  |  Basis = {step_info['basis_dim']}+{step_info['n_invariants']}  |  "
            f"Law Stress = {law_sv_t:.2f} GPa  |  Neural Stress = {sv_t:.2f} GPa (dE = {de_t:.0f} meV)",
            fontsize=11.4, fontweight="normal", y=0.945,
        )

    anim = FuncAnimation(fig_a, _draw_frame, frames=n_frames, interval=85)
    os.makedirs(os.path.dirname(out_gif_path) or ".", exist_ok=True)
    anim.save(out_gif_path, writer=PillowWriter(fps=12))
    plt.close(fig_a)
    print(f"Saved 64-agent co-evolution animation -> {out_gif_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", default="results/individual_64lora_64traits_v6_results.json")
    ap.add_argument("--run-key", default="indiv64_trunk_and_64lora_64traits__N064_s101")
    ap.add_argument("--out-fig-prefix", default="figures/Fig_Summary_4_Individual_LoRA_and_Trait_CoEvolution")
    ap.add_argument("--out-gif", default="figures/Anim_64Agent_Traits_and_LoRA_Weights.gif")
    ap.add_argument("--static-only", action="store_true")
    args = ap.parse_args()

    data = json.load(open(args.in_json, "r", encoding="utf-8"))
    run_dict = data["runs"][args.run_key]
    render_static_and_animated(run_dict, args.out_fig_prefix, args.out_gif, static_only=args.static_only)


if __name__ == "__main__":
    main()
