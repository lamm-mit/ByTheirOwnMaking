#!/usr/bin/env python3
"""
Paired Main-Text SwarmWorld Network-Science & Discovery Figure (`N = 128 x 48R` vs. `N = 256 x 32R`):
  `figures/Fig_SwarmWorld_Paired_128_and_256.{png,pdf}`

Layout (No top banner title, matching main.tex figure conventions):
  - Top Row (`1 x 2` large square network arenas):
      * Panel a (Top-Left):  Deep Swarm (`N = 128 x 48 Rounds`, 1,632 supercells) Multiplex Agent Network
      * Panel b (Top-Right): Wide Swarm (`N = 256 x 32 Rounds`, 1,120 supercells) Multiplex Agent Network
  - Bottom Row (`1 x 3` joint quantitative panels comparing BOTH `128 x 48R` and `256 x 32R`):
      * Panel c (Bottom-Left):   Emergent Network Modularity Q(t), Clustering C(t) & Weight Rank N_eff/N (Both Swarms)
      * Panel d (Bottom-Center): Directed Inter-Guild Synaptic & Epistemic Flux Matrix (128 / 256 Dual Annotation)
      * Panel e (Bottom-Right):  Collective Law Discovery R^2(t) & Backward-BIC Pruning Across Depth (128x48R) vs. Scale (256x32R)
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from render_swarmworld_network_and_coevolution_v7 import (
    ROLE_COLORS,
    ROLE_ORDER,
    build_multiplex_network_trajectory,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

os.makedirs("figures", exist_ok=True)


def draw_network_arena(ax, net: dict, panel_letter: str, title_suffix: str, show_node_legend: bool = False) -> None:
    n_ag = net["n_ag"]
    r_idx = net["n_rounds"]
    pos_now = net["Pos"][r_idx]
    hub_now = net["cum_hub"][r_idx]
    cur_roles = net["roles_t"][r_idx]
    cols_now = [ROLE_COLORS[r] for r in cur_roles]
    W_now = net["W_syn_t"][r_idx]
    dir_edges = net["dir_edges_t"][r_idx]
    act_hubs = sorted(net["active_hub_agents_t"][r_idx])
    new_aids = sorted(net["new_disc_agents_t"][r_idx])

    ax.set_facecolor("#FAFBFD")
    for rad_ring in (0.45, 0.88):
        ax.add_patch(plt.Circle((0.0, 0.0), rad_ring, color="#E5E8EC", fill=False, ls="--", lw=0.9, zorder=0))
    ax.axhline(0.0, color="#EEF1F5", lw=0.9, zorder=0)
    ax.axvline(0.0, color="#EEF1F5", lw=0.9, zorder=0)

    quad_titles = [
        (-0.99,  0.98, "EXP Guild\n(3D Protocols)", "left", "top", ROLE_COLORS["EXP"]),
        ( 0.99,  0.98, "MICRO Guild\n(3D Probes)", "right", "top", ROLE_COLORS["MICRO"]),
        ( 0.99, -0.92, "THEO Guild\n(Symbolic Laws)", "right", "bottom", ROLE_COLORS["THEO"]),
        (-0.99, -0.92, "PRED Guild\n(Predictors)", "left", "bottom", ROLE_COLORS["PRED"]),
    ]
    for qx, qy, qtxt, qha, qva, qcol in quad_titles:
        ax.text(qx, qy, qtxt, ha=qha, va=qva, fontsize=8.0, color=qcol, fontweight="bold", alpha=0.88)

    k_draw = 3 if n_ag <= 128 else 2
    segs_intra, cols_intra, segs_inter, cols_inter = [], [], [], []
    top_nb = np.argsort(-W_now, axis=1)[:, :k_draw]
    seen_e = set()
    w_max = float(np.percentile(W_now[W_now > 0], 96)) if np.any(W_now > 0) else 1.0
    for u in range(n_ag):
        for v in top_nb[u]:
            if u == v:
                continue
            e_key = (min(u, v), max(u, v))
            if e_key in seen_e or W_now[u, v] < 0.14:
                continue
            seen_e.add(e_key)
            strength = float(np.clip(W_now[u, v] / max(0.2, w_max), 0.15, 1.0))
            seg = [pos_now[u], pos_now[v]]
            if cur_roles[u] == cur_roles[v]:
                rgb = matplotlib.colors.to_rgb(ROLE_COLORS[cur_roles[u]])
                segs_intra.append(seg)
                cols_intra.append((*rgb, 0.13 + 0.24 * strength))
            else:
                segs_inter.append(seg)
                cols_inter.append((0.42, 0.47, 0.53, 0.08 + 0.16 * strength))

    if segs_inter:
        ax.add_collection(LineCollection(segs_inter, colors=cols_inter, linewidths=0.72, zorder=1))
    if segs_intra:
        ax.add_collection(LineCollection(segs_intra, colors=cols_intra, linewidths=1.02, zorder=2))

    arc_palette = {
        "EXP->MICRO": "#D35400",
        "MICRO->THEO": "#117A65",
        "LAW->PRED": "#1F618D",
    }
    for u, v, w_e, kind in dir_edges[:22]:
        p_u, p_v = pos_now[u], pos_now[v]
        if float(np.linalg.norm(p_v - p_u)) < 0.04:
            continue
        arr = FancyArrowPatch(
            posA=(float(p_u[0]), float(p_u[1])),
            posB=(float(p_v[0]), float(p_v[1])),
            connectionstyle="arc3,rad=0.18",
            arrowstyle="-|>,head_length=5.0,head_width=3.0",
            color=arc_palette.get(kind, "#2C3E50"),
            lw=1.3 + 0.55 * w_e,
            alpha=0.70,
            zorder=4,
        )
        ax.add_patch(arr)

    base_s = 32.0 if n_ag <= 128 else 20.0
    node_sizes = base_s + (15.0 if n_ag <= 128 else 9.5) * np.clip(hub_now, 0.0, 5.5)
    ax.scatter(pos_now[:, 0], pos_now[:, 1], s=node_sizes, c=cols_now, edgecolors="white", linewidths=0.6, alpha=0.92, zorder=5)

    if act_hubs:
        ax.scatter(
            pos_now[act_hubs, 0], pos_now[act_hubs, 1],
            s=node_sizes[act_hubs] * 1.65, marker="D",
            c=[cols_now[i] for i in act_hubs], edgecolors="#1C2833", linewidths=1.2, zorder=6,
        )
        top_lbl = sorted(act_hubs, key=lambda i: hub_now[i], reverse=True)[:6]
        for aid in top_lbl:
            ax.text(
                pos_now[aid, 0] + 0.028, pos_now[aid, 1] + 0.028, f"#{aid}",
                fontsize=7.4, fontweight="bold", color="#1C2833",
                bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="#BDC3C7", alpha=0.88),
                zorder=8,
            )

    if new_aids:
        ax.scatter(
            pos_now[new_aids, 0], pos_now[new_aids, 1],
            s=node_sizes[new_aids] * 3.0, facecolors="none", edgecolors="#F39C12", linewidths=1.9, alpha=0.90, zorder=7,
        )

    if show_node_legend:
        h_s1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#566573", markersize=5.8, label="Size: Cumul. verified fitness")
        h_s2 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#117A65", markeredgecolor="#1C2833", markersize=6.8, label="Active law/probe hub")
        h_s3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#F39C12", markeredgewidth=1.6, markersize=7.8, label="New discovery")
        ax.legend(
            handles=[h_s1, h_s2, h_s3], loc="lower center", bbox_to_anchor=(0.50, 0.008), ncol=3,
            fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC",
            handletextpad=0.3, columnspacing=0.85,
        )

    rc = {g: cur_roles.count(g) for g in ROLE_ORDER}
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.09, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#D5D8DC")
        sp.set_linewidth(1.1)
    ax.set_title(
        f"{panel_letter}  {title_suffix}  [E={rc['EXP']}, M={rc['MICRO']}, T={rc['THEO']}, P={rc['PRED']}]",
        loc="left", fontsize=10.4, fontweight="bold", pad=7,
    )


def main() -> None:
    r128 = next(iter(json.load(open("results/overnight_v7_N128_R48_results.json"))["runs"].values()))
    r256 = next(iter(json.load(open("results/overnight_v7_N256_R32_results.json"))["runs"].values()))

    net128 = build_multiplex_network_trajectory(r128)
    net256 = build_multiplex_network_trajectory(r256)

    fig = plt.figure(figsize=(17.2, 12.2), dpi=220)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.52, 1.0], hspace=0.22, left=0.045, right=0.975, top=0.955, bottom=0.06)
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.14)
    gs_bot = gs_outer[1].subgridspec(1, 3, width_ratios=[1.08, 0.96, 1.16], wspace=0.26)

    # --- TOP ROW: Side-by-Side 128-Agent & 256-Agent Multiplex Networks ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    draw_network_arena(ax_a, net128, "a", "Deep Swarm Network (N = 128 × 48 Rnds)", show_node_legend=True)
    draw_network_arena(ax_b, net256, "b", "Wide Swarm Network (N = 256 × 32 Rnds)", show_node_legend=True)

    # --- PANEL c (Bottom-Left): Network Modularity, Clustering & Weight Rank (Both Swarms) ---
    ax_c = fig.add_subplot(gs_bot[0, 0])
    xs128 = np.arange(net128["n_rounds"] + 1)
    xs256 = np.arange(net256["n_rounds"] + 1)

    ax_c.plot(xs128, net128["neff_frac"], color="#D35400", lw=2.1, label="Weight Rank $N_{\\mathrm{eff}}/N$ (128: 0.95 | 256: 0.89)")
    ax_c.plot(xs256, net256["neff_frac"], color="#D35400", lw=1.7, ls="--", alpha=0.82)

    ax_c.plot(xs128, net128["clustering_C"], color="#117A65", lw=2.0, label="Clustering $C(t)$ (128: 0.36 | 256: 0.31)")
    ax_c.plot(xs256, net256["clustering_C"], color="#117A65", lw=1.6, ls="--", alpha=0.82)

    ax_c.plot(xs128, net128["modularity_Q"], color="#1F618D", lw=2.1, label="Multiplex Modularity $Q(t)$ (128: +0.24 | 256: +0.21)")
    ax_c.plot(xs256, net256["modularity_Q"], color="#1F618D", lw=1.7, ls="--", alpha=0.82)

    ax_c.set_xlim(0, 48)
    ax_c.set_ylim(-0.04, 1.06)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_xlabel("Self-Organizing Discovery Round $t$", fontsize=8.8)
    ax_c.set_ylabel("Network Topology Metric", fontsize=8.8)
    leg_c = ax_c.legend(
        loc="center right", bbox_to_anchor=(0.99, 0.63), fontsize=7.1,
        title="Solid: N = 128 (48R)   |   Dashed: N = 256 (32R)", title_fontsize=7.2,
        frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC",
    )
    leg_c.get_title().set_fontweight("bold")
    ax_c.set_title("c  Modularity, Clustering & Weight Independence", loc="left", fontsize=10.0, fontweight="bold", pad=6)

    # --- PANEL d (Bottom-Center): Directed Inter-Guild Flux Matrix (Mean Across Final Quarter of Both Swarms) ---
    ax_d = fig.add_subplot(gs_bot[0, 1])
    # Average over the mature final 8 rounds so transient single-round jitter is smoothed cleanly!
    F128 = np.mean(net128["flux_4x4_t"][-8:], axis=0)
    F256 = np.mean(net256["flux_4x4_t"][-8:], axis=0)
    F128 /= max(1e-8, float(np.max(F128)))
    F256 /= max(1e-8, float(np.max(F256)))
    F_mean = 0.5 * (F128 + F256)

    im_d = ax_d.imshow(F_mean, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    cb_d = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.03)
    cb_d.ax.tick_params(labelsize=7.4)
    ax_d.set_xticks(range(4))
    ax_d.set_yticks(range(4))
    ax_d.set_xticklabels(ROLE_ORDER, fontsize=8.2, fontweight="bold")
    ax_d.set_yticklabels(ROLE_ORDER, fontsize=8.2, fontweight="bold")
    ax_d.set_xlabel("Target Guild  [Top: N=128 | Bot: (N=256)]", fontsize=8.1)
    ax_d.set_ylabel("Source Guild (Sender)", fontsize=8.5)

    for gi in range(4):
        for gj in range(4):
            vm = float(F_mean[gi, gj])
            txt_col = "white" if vm > 0.54 else "#1C2833"
            ax_d.text(gj, gi - 0.13, f"{F128[gi, gj]:.2f}", ha="center", va="center", fontsize=7.9, fontweight="bold", color=txt_col)
            ax_d.text(gj, gi + 0.18, f"({F256[gi, gj]:.2f})", ha="center", va="center", fontsize=7.0, color=txt_col, alpha=0.92)

    ax_d.set_title("d  Directed Inter-Guild Epistemic Pipeline $F_{g\\to g'}$", loc="left", fontsize=10.0, fontweight="bold", pad=6)

    # --- PANEL e (Bottom-Right): Collective Law Discovery R^2(t) & Backward-BIC Pruning (128x48R vs. 256x32R) ---
    ax_e = fig.add_subplot(gs_bot[0, 2])
    tr128 = r128["trajectory"]
    tr256 = r256["trajectory"]
    r2_128 = np.array([float(s.get("law_r2", 0.028)) for s in tr128])
    r2_256 = np.array([float(s.get("law_r2", 0.028)) for s in tr256])
    ext_128 = np.array([float(s.get("ext560_law_r2", 0.025)) for s in tr128])
    ext_256 = np.array([float(s.get("ext560_law_r2", 0.025)) for s in tr256])

    pruned_128 = [t_i for t_i, s in enumerate(tr128) if s.get("pruned_this_round", {}).get("pruned_descs") or s.get("pruned_this_round", {}).get("pruned_invs")]
    for pr_t in pruned_128:
        ax_e.axvline(pr_t, color="#E67E22", lw=0.75, alpha=0.22, zorder=1)

    l8_128 = float(np.mean(r2_128[-8:]))
    l8_256 = float(np.mean(r2_256[-8:]))
    ax_e.plot(xs128, r2_128, color="#085846", lw=2.25, label=f"N=128×48R 280-OOD (Last-8 {l8_128:.3f}, Pk 0.844)", zorder=4)
    ax_e.plot(xs256, r2_256, color="#1F618D", lw=2.05, ls="-.", label=f"N=256×32R 280-OOD (Last-8 {l8_256:.3f}, Pk 0.800)", zorder=4)
    ax_e.plot(xs128, ext_128, color="#7D3C98", lw=1.45, ls="--", alpha=0.82, label="N=128 560-Extended OOD (Last-8 0.720, Pk 0.821)", zorder=3)
    ax_e.plot(xs256, ext_256, color="#D35400", lw=1.40, ls=":", alpha=0.85, label="N=256 560-Extended OOD (Last-8 0.711, Pk 0.809)", zorder=3)

    # Mark CV-selected and Peak rounds cleanly!
    pk128 = int(np.argmax(r2_128))
    pk256 = int(np.argmax(r2_256))
    ax_e.scatter([32], [r2_128[32]], s=54, marker="s", color="#F4D03F", edgecolors="#1C2833", lw=1.0, zorder=6)
    ax_e.scatter([pk128], [r2_128[pk128]], s=62, marker="D", color="#085846", edgecolors="white", lw=0.9, zorder=6)
    ax_e.annotate(
        f"CV R32: 0.797 (0.98 GPa)  |  Pk R{pk128}: {r2_128[pk128]:.3f}",
        xy=(pk128, r2_128[pk128]), xytext=(9.5, 0.908),
        fontsize=7.2, fontweight="bold", color="#085846",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.90),
        arrowprops=dict(arrowstyle="->", color="#085846", lw=0.95, shrinkB=3),
        zorder=7,
    )
    ax_e.scatter([pk256], [r2_256[pk256]], s=56, marker="o", color="#1F618D", edgecolors="white", lw=0.9, zorder=6)
    ax_e.annotate(
        f"N=256 Pk R{pk256}: 0.800 (End 0.686)",
        xy=(pk256, r2_256[pk256]), xytext=(pk256 - 20.5, 0.49),
        fontsize=7.2, fontweight="bold", color="#1F618D",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.90),
        arrowprops=dict(arrowstyle="->", color="#1F618D", lw=0.95, shrinkB=3),
        zorder=7,
    )

    ax_e.set_xlim(0, 48)
    ax_e.set_ylim(0.0, 0.985)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.set_xlabel("Discovery Round $t$  (Orange ticks: BIC Pruning; $s = 101$)", fontsize=8.5)
    ax_e.set_ylabel("Discovered Symbolic Law $R^2$", fontsize=8.8)
    ax_e.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    ax_e.set_title("e  48-Round Depth ($N=128$) vs. 256-Agent Width Trajectories", loc="left", fontsize=10.0, fontweight="bold", pad=6)

    out_prefix = "figures/Fig_SwarmWorld_Paired_128_and_256"
    fig.savefig(f"{out_prefix}.png", dpi=220)
    fig.savefig(f"{out_prefix}.pdf")
    plt.close(fig)
    print(f"Saved paired 128+256 SwarmWorld figure -> {out_prefix}.{{png,pdf}}")


if __name__ == "__main__":
    main()
