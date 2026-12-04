#!/usr/bin/env python3
"""
Unfolded 13-Generation Circular LoRA Phylogenetic Trees & Quantitative Swarm Discovery Law
(High-Legibility Publication Typography — Large Trees & Large Labels, No Top Suptitle):
  `figures/Fig_LoRA_Phylogenetic_Trees_128_and_256.{png,pdf}`
"""
from __future__ import annotations

import json
import math
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Circle, Wedge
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


# ==============================================================================
# Pure-NumPy Hierarchical Phylogenetics (Zero SciPy Dependency)
# ==============================================================================

def lora_profile_distance_matrix(C: np.ndarray) -> np.ndarray:
    n = C.shape[0]
    C_clean = np.clip(0.5 * (C + C.T), -1.0, 1.0)
    C_off = C_clean.copy()
    np.fill_diagonal(C_off, np.nan)
    row_med = np.nanmedian(C_off, axis=1)
    for i in range(n):
        C_off[i, i] = row_med[i]
    X = (C_off - C_off.mean(axis=1, keepdims=True)) / (C_off.std(axis=1, keepdims=True) + 1e-12)
    R = np.clip(np.einsum("ik,jk->ij", X, X) / float(n), -1.0, 1.0)
    D = np.sqrt(np.maximum(0.0, 1.0 - R))
    np.fill_diagonal(D, 0.0)
    return D


def hierarchical_linkage_numpy(D: np.ndarray, method: str = "ward") -> np.ndarray:
    n = D.shape[0]
    dist = D.astype(np.float64).copy()
    np.fill_diagonal(dist, np.inf)
    Z = []
    next_id = n
    sizes = {i: 1 for i in range(n)}
    ids = list(range(n))
    for _ in range(n - 1):
        idx = int(np.argmin(dist))
        u, v = divmod(idx, dist.shape[1])
        if u > v:
            u, v = v, u
        d_uv = float(dist[u, v])
        id_u, id_v = ids[u], ids[v]
        sz_u, sz_v = sizes[id_u], sizes[id_v]
        sz_new = sz_u + sz_v
        Z.append([id_u, id_v, d_uv, sz_new])
        for k in range(dist.shape[0]):
            if k == u or k == v:
                continue
            sz_k = sizes[ids[k]]
            if method == "average":
                d_new = (sz_u * dist[u, k] + sz_v * dist[v, k]) / sz_new
            elif method == "ward":
                d_new = math.sqrt(max(
                    0.0,
                    ((sz_u + sz_k) * dist[u, k] ** 2 + (sz_v + sz_k) * dist[v, k] ** 2 - sz_k * d_uv ** 2)
                    / (sz_new + sz_k),
                ))
            else:
                raise ValueError(f"Unknown linkage method: {method}")
            dist[u, k] = dist[k, u] = d_new
        dist = np.delete(np.delete(dist, v, axis=0), v, axis=1)
        ids[u] = next_id
        ids.pop(v)
        sizes[next_id] = sz_new
        next_id += 1
    return np.array(Z, dtype=np.float64)


def cophenetic_matrix(n: int, Z: np.ndarray) -> np.ndarray:
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    C_coph = np.zeros((n, n), dtype=np.float64)
    for s_i, (c1, c2, h, _) in enumerate(Z):
        m1, m2 = members[int(c1)], members[int(c2)]
        for a in m1:
            for b in m2:
                C_coph[a, b] = C_coph[b, a] = h
        members[n + s_i] = m1 + m2
    return C_coph


def compute_phylo_bundle(run_dict: dict) -> dict:
    net = build_multiplex_network_trajectory(run_dict)
    n_ag = net["n_ag"]
    n_rounds = net["n_rounds"]
    traj = run_dict["trajectory"]

    C_final = net["C_lora"][-1].copy()
    norms_final = np.array(traj[-1]["personal_weight_geometry"]["agent_frob_norms"], dtype=np.float64)
    final_roles = net["roles_t"][-1]

    role_counts = np.zeros((n_ag, 4), dtype=np.float64)
    for r_list in net["roles_t"][1:]:
        for i, r in enumerate(r_list):
            role_counts[i, ROLE_ORDER.index(r)] += 1.0
    role_fracs = role_counts / np.maximum(1.0, role_counts.sum(axis=1, keepdims=True))
    career_roles = [ROLE_ORDER[int(np.argmax(role_counts[i]))] for i in range(n_ag)]

    D_corr = lora_profile_distance_matrix(C_final)
    Z_ward = hierarchical_linkage_numpy(D_corr, method="ward")
    Z_avg = hierarchical_linkage_numpy(D_corr, method="average")

    iu = np.triu_indices(n_ag, k=1)
    C_coph_ward = cophenetic_matrix(n_ag, Z_ward)
    C_coph_avg = cophenetic_matrix(n_ag, Z_avg)
    r_coph_avg = float(np.corrcoef(D_corr[iu], C_coph_avg[iu])[0, 1])

    Cc_norm = C_coph_avg / max(1e-8, float(np.max(C_coph_avg)))
    d_sis = np.min(Cc_norm + np.eye(n_ag) * 99.0, axis=1)

    disc_counts = np.zeros(n_ag, dtype=int)
    for ev in net["disc_events"]:
        disc_counts[int(ev["agent_id"])] += 1

    D_pheno = np.sqrt(np.sum((role_fracs[:, None, :] - role_fracs[None, :, :]) ** 2, axis=-1))
    r_mantel_end = float(np.corrcoef(C_coph_ward[iu], D_pheno[iu])[0, 1])

    ckpts = [i for i, s in enumerate(traj) if len(s.get("cos_matrix_64x64", [])) == n_ag and i > 0]
    t_rounds, t_mantel, t_coph = [], [], []
    for t_i in ckpts:
        C_t = np.array(traj[t_i]["cos_matrix_64x64"], dtype=np.float64)
        D_t = lora_profile_distance_matrix(C_t)
        Zw_t = hierarchical_linkage_numpy(D_t, method="ward")
        Za_t = hierarchical_linkage_numpy(D_t, method="average")
        rc_t = float(np.corrcoef(D_t[iu], cophenetic_matrix(n_ag, Za_t)[iu])[0, 1])

        rcnt_t = np.zeros((n_ag, 4), dtype=np.float64)
        for r_list in net["roles_t"][1 : t_i + 1]:
            for i, r in enumerate(r_list):
                rcnt_t[i, ROLE_ORDER.index(r)] += 1.0
        rf_t = rcnt_t / np.maximum(1.0, rcnt_t.sum(axis=1, keepdims=True))
        Dp_t = np.sqrt(np.sum((rf_t[:, None, :] - rf_t[None, :, :]) ** 2, axis=-1))
        rm_t = float(np.corrcoef(cophenetic_matrix(n_ag, Zw_t)[iu], Dp_t[iu])[0, 1])
        t_rounds.append(t_i)
        t_mantel.append(rm_t)
        t_coph.append(rc_t)

    def subtree_leaves(nid: int) -> list[int]:
        if nid < n_ag:
            return [nid]
        c1, c2 = int(Z_ward[nid - n_ag, 0]), int(Z_ward[nid - n_ag, 1])
        l1 = subtree_leaves(c1)
        l2 = subtree_leaves(c2)
        key1 = float(np.mean([ROLE_ORDER.index(career_roles[x]) + 0.05 * len(l1) * 0.01 for x in l1]))
        key2 = float(np.mean([ROLE_ORDER.index(career_roles[x]) + 0.05 * len(l2) * 0.01 for x in l2]))
        return (l1 + l2) if key1 <= key2 else (l2 + l1)

    root_id = n_ag + len(Z_ward) - 1
    leaf_order = subtree_leaves(root_id)

    # Label-free nearest-neighbor agreement directly on `D_corr` (independent of leaf-order rotation!)
    D_nn = D_corr + np.eye(n_ag) * 99.0
    nn_idx = np.argmin(D_nn, axis=1)
    hemi_labels = ["EXP" if r == "EXP" else "SYNTH" for r in career_roles]
    nn_guild_agree = float(np.mean([career_roles[i] == career_roles[int(nn_idx[i])] for i in range(n_ag)]))
    nn_hemi_agree = float(np.mean([hemi_labels[i] == hemi_labels[int(nn_idx[i])] for i in range(n_ag)]))

    ord_c = [career_roles[i] for i in leaf_order]
    ord_h = ["EXP" if r == "EXP" else "SYNTH" for r in ord_c]
    guild_purity = float(np.mean([ord_c[k] == ord_c[k + 1] for k in range(n_ag - 1)]))
    hemi_purity = float(np.mean([ord_h[k] == ord_h[k + 1] for k in range(n_ag - 1)]))
    rand_guild = float(sum((career_roles.count(g) / n_ag) ** 2 for g in ROLE_ORDER))
    rand_hemi = float((hemi_labels.count("EXP") / n_ag) ** 2 + (hemi_labels.count("SYNTH") / n_ag) ** 2)

    return {
        "net": net,
        "n_ag": n_ag,
        "n_rounds": n_rounds,
        "Z_ward": Z_ward,
        "leaf_order": leaf_order,
        "norms_final": norms_final,
        "d_sis": d_sis,
        "disc_counts": disc_counts,
        "career_roles": career_roles,
        "final_roles": final_roles,
        "C_coph_ward": C_coph_ward,
        "D_pheno": D_pheno,
        "r_coph_avg": r_coph_avg,
        "r_mantel_end": r_mantel_end,
        "t_rounds": np.array(t_rounds),
        "t_mantel": np.array(t_mantel),
        "t_coph": np.array(t_coph),
        "guild_purity": guild_purity,
        "hemi_purity": hemi_purity,
        "nn_guild_agree": nn_guild_agree,
        "nn_hemi_agree": nn_hemi_agree,
        "rand_guild": rand_guild,
        "rand_hemi": rand_hemi,
    }


def compute_54checkpoint_iss_model() -> list[dict]:
    specs = [
        ("64 Siloed (No Trunk)",         "results/individual_64lora_notrunk_v6_results.json",       0, "#CA6F1E", "^"),
        ("64 Trunk + LoRAs",             "results/individual_64lora_64traits_v6_results.json",      1, "#5DADE2", "v"),
        ("128 Siloed (No Trunk)",        "results/individual_128lora_notrunk_10rnd_v6_results.json",0, "#A93226", "D"),
        ("128 Trunk + LoRAs",            "results/individual_128lora_trunk_10rnd_v6_results.json",  1, "#2471A3", "s"),
        ("128×48R Distilled + Prune",    "results/overnight_v7_N128_R48_results.json",              1, "#085846", "o"),
        ("256×32R Distilled + Prune",    "results/overnight_v7_N256_R32_results.json",              1, "#1F618D", "h"),
    ]
    pts = []
    for label, fn, has_trunk, col, mk in specs:
        d = next(iter(json.load(open(fn))["runs"].values()))
        tr = d["trajectory"]
        n_ag = d.get("n_agents", len(tr[1]["trait_vectors_64x8"]))
        ckpts = [i for i, s in enumerate(tr) if len(s.get("cos_matrix_64x64", [])) == n_ag and i > 0]
        for t_i in ckpts:
            s = tr[t_i]
            C = np.array(s["cos_matrix_64x64"], dtype=np.float64)
            pw = s.get("personal_weight_geometry", {})
            norms = np.array(pw.get("agent_frob_norms", np.ones(n_ag)), dtype=np.float64)
            mean_norm = float(np.mean(norms))
            w_neff_frac = float(pw.get("n_eff_personal_weights", 0.0)) / float(n_ag)

            D = lora_profile_distance_matrix(C)
            Za = hierarchical_linkage_numpy(D, "average")
            Cc_a = cophenetic_matrix(n_ag, Za)
            Cc_norm = Cc_a / max(1e-8, float(np.max(Cc_a)))
            mean_sis = float(np.mean(np.min(Cc_norm + np.eye(n_ag) * 99.0, axis=1)))

            c_trunk = 1.0 if has_trunk else min(1.0, (16.0 / float(n_ag)) * math.sqrt(float(t_i)))
            m_evol = math.tanh(mean_norm / 3.0)
            u_phylo = w_neff_frac * mean_sis
            n_terms = float(s.get("basis_dim", 5) - 5 + s.get("n_invariants", 0))
            s_board = 1.0 / (1.0 + max(0.0, n_terms - 16.0) / 24.0)

            phi_2fac = c_trunk * m_evol
            phi_4fac = c_trunk * m_evol * u_phylo * s_board
            r2_cum = max(float(x.get("law_r2", 0.028)) for x in tr[1 : t_i + 1])
            r2_cur = float(s.get("law_r2", 0.028))
            pts.append({
                "label": label, "color": col, "marker": mk,
                "t": t_i, "phi": phi_2fac, "phi_4fac": phi_4fac,
                "c_trunk": c_trunk, "m_evol": m_evol,
                "r2": r2_cum, "r2_cur": r2_cur,
            })
    return pts


# ==============================================================================
# Large, High-Legibility Unfolded 13-Generation Circular Phylogram Renderer
# ==============================================================================

def draw_unfolded_circular_phylogram(ax, bundle: dict, panel_lbl: str, title_str: str) -> None:
    n_ag = bundle["n_ag"]
    Z = bundle["Z_ward"]
    leaf_order = bundle["leaf_order"]
    career_roles = bundle["career_roles"]
    final_roles = bundle["final_roles"]
    d_sis = bundle["d_sis"]
    disc_counts = bundle["disc_counts"]
    net = bundle["net"]
    act_hubs = sorted(net["active_hub_agents_t"][-1])
    hub_scores = net["cum_hub"][-1]

    # 36-degree right-hand opening so large 9.2pt ring labels fit cleanly inside tight xlim!
    deg_start, deg_end = 18.0, 342.0
    leaf_degs = np.linspace(deg_start, deg_end, n_ag, endpoint=True)
    leaf_pos_deg = {leaf_id: float(leaf_degs[pos_k]) for pos_k, leaf_id in enumerate(leaf_order)}

    H_rem: dict[int, int] = {i: 0 for i in range(n_ag)}
    node_deg: dict[int, float] = {i: leaf_pos_deg[i] for i in range(n_ag)}
    node_desc_roles: dict[int, set[str]] = {i: {career_roles[i]} for i in range(n_ag)}
    ordered_children: dict[int, tuple[int, int]] = {}

    for s_i in range(len(Z)):
        nid = n_ag + s_i
        c1, c2 = int(Z[s_i, 0]), int(Z[s_i, 1])
        if node_deg[c1] > node_deg[c2]:
            c1, c2 = c2, c1
        ordered_children[nid] = (c1, c2)
        H_rem[nid] = 1 + max(H_rem[c1], H_rem[c2])
        node_deg[nid] = 0.5 * (node_deg[c1] + node_deg[c2])
        node_desc_roles[nid] = node_desc_roles[c1] | node_desc_roles[c2]

    r_root, r_tip = 0.115, 0.960
    root_nid = n_ag + len(Z) - 1
    node_r: dict[int, float] = {root_nid: r_root}

    for s_i in range(len(Z) - 1, -1, -1):
        nid = n_ag + s_i
        rp = node_r[nid]
        for ch in ordered_children[nid]:
            if ch < n_ag:
                node_r[ch] = r_tip
            else:
                node_r[ch] = rp + (r_tip - rp) / float(H_rem[ch] + 1.05)

    def clade_color(nid: int) -> str:
        rs = node_desc_roles[nid]
        if len(rs) == 1:
            return ROLE_COLORS[next(iter(rs))]
        if "EXP" not in rs:
            return "#146C78"
        return "#34495E"

    for r_g in (0.30, 0.52, 0.74, r_tip):
        th = np.deg2rad(np.linspace(deg_start, deg_end, 180))
        ax.plot(r_g * np.cos(th), r_g * np.sin(th), color="#E6EBF0", lw=0.9, ls=":", zorder=0)

    th_root = math.radians(node_deg[root_nid])
    ax.plot([0.0, r_root * math.cos(th_root)], [0.0, r_root * math.sin(th_root)], color="#1C2833", lw=2.3, zorder=3)

    segs_deep, cols_deep = [], []
    segs_mid, cols_mid = [], []
    segs_tip, cols_tip = [], []

    for s_i in range(len(Z)):
        nid = n_ag + s_i
        c1, c2 = ordered_children[nid]
        rn = node_r[nid]
        d1, d2 = node_deg[c1], node_deg[c2]
        col_n = clade_color(nid)

        n_arc = max(4, int((d2 - d1) / 1.6) + 2)
        arc_rads = np.deg2rad(np.linspace(d1, d2, n_arc))
        arc_pts = np.column_stack([rn * np.cos(arc_rads), rn * np.sin(arc_rads)])
        target_s = segs_deep if rn < 0.44 else (segs_mid if rn < 0.74 else segs_tip)
        target_c = cols_deep if rn < 0.44 else (cols_mid if rn < 0.74 else cols_tip)

        for k_pt in range(len(arc_pts) - 1):
            target_s.append([arc_pts[k_pt], arc_pts[k_pt + 1]])
            target_c.append(col_n)

        for ch in (c1, c2):
            rc = node_r[ch]
            rad_c = math.radians(node_deg[ch])
            seg = [[rn * math.cos(rad_c), rn * math.sin(rad_c)], [rc * math.cos(rad_c), rc * math.sin(rad_c)]]
            col_c = clade_color(ch)
            ts = segs_deep if rn < 0.44 else (segs_mid if rn < 0.74 else segs_tip)
            tc = cols_deep if rn < 0.44 else (cols_mid if rn < 0.74 else cols_tip)
            ts.append(seg)
            tc.append(col_c)

    scale_lw = 1.08 if n_ag <= 128 else 0.84
    ax.add_collection(LineCollection(segs_tip,  colors=cols_tip,  linewidths=0.95 * scale_lw, alpha=0.90, zorder=2))
    ax.add_collection(LineCollection(segs_mid,  colors=cols_mid,  linewidths=1.40 * scale_lw, alpha=0.93, zorder=3))
    ax.add_collection(LineCollection(segs_deep, colors=cols_deep, linewidths=2.20 * scale_lw, alpha=0.97, zorder=3))

    # Larger Central LUCA Ancestor Badge (`W_0`)
    ax.add_patch(Circle((0.0, 0.0), 0.102, facecolor="#1C2833", edgecolor="white", lw=1.4, zorder=6))
    ax.text(0.0, 0.0, "$W_0$", ha="center", va="center", fontsize=10.6, fontweight="bold", color="white", zorder=7)

    # --- Concentric iTOL Perimeter Rings + Evolutionary Uniqueness Bars + Inventor Stars ---
    d_step = (deg_end - deg_start) / max(1, n_ag - 1)
    half_w = 0.46 * d_step
    wedges_r1, cols_r1 = [], []
    wedges_r2, cols_r2 = [], []
    bar_segs, bar_cols = [], []
    inv_x, inv_y = [], []

    sis_min, sis_max = float(np.min(d_sis)), float(np.max(d_sis))
    for pos_k, aid in enumerate(leaf_order):
        dg = float(leaf_degs[pos_k])
        wedges_r1.append(Wedge((0.0, 0.0), 1.048, dg - half_w, dg + half_w, width=0.068))
        cols_r1.append(ROLE_COLORS[career_roles[aid]])

        wedges_r2.append(Wedge((0.0, 0.0), 1.126, dg - half_w, dg + half_w, width=0.068))
        cols_r2.append(ROLE_COLORS[final_roles[aid]])

        rad = math.radians(dg)
        r_b0 = 1.140
        u_rel = (float(d_sis[aid]) - 0.82 * sis_min) / max(1e-6, sis_max - 0.82 * sis_min)
        r_b1 = r_b0 + 0.165 * max(0.08, u_rel)
        bar_segs.append([[r_b0 * math.cos(rad), r_b0 * math.sin(rad)], [r_b1 * math.cos(rad), r_b1 * math.sin(rad)]])
        bar_cols.append(ROLE_COLORS[career_roles[aid]] if disc_counts[aid] > 0 else "#B2BABB")

        if disc_counts[aid] > 0:
            inv_x.append((r_b1 + 0.024) * math.cos(rad))
            inv_y.append((r_b1 + 0.024) * math.sin(rad))

    ax.add_collection(PatchCollection(wedges_r1, facecolors=cols_r1, edgecolors="none", zorder=4))
    ax.add_collection(PatchCollection(wedges_r2, facecolors=cols_r2, edgecolors="none", zorder=4))
    ax.add_collection(LineCollection(bar_segs, colors=bar_cols, linewidths=1.75 if n_ag <= 128 else 1.02, alpha=0.92, zorder=4))

    if inv_x:
        ax.scatter(inv_x, inv_y, s=24 if n_ag <= 128 else 16, marker="o", c="#F39C12", edgecolors="#7E5109", lw=0.55, zorder=6)

    if act_hubs:
        hub_rads = [math.radians(leaf_pos_deg[i]) for i in act_hubs]
        r_mk = [
            1.140 + 0.165 * max(0.08, (float(d_sis[i]) - 0.82 * sis_min) / max(1e-6, sis_max - 0.82 * sis_min)) + 0.032
            for i in act_hubs
        ]
        hx = [rm * math.cos(rd) for rm, rd in zip(r_mk, hub_rads)]
        hy = [rm * math.sin(rd) for rm, rd in zip(r_mk, hub_rads)]
        ax.scatter(
            hx, hy, s=68 if n_ag <= 128 else 56, marker="D",
            c=[ROLE_COLORS[final_roles[i]] for i in act_hubs],
            edgecolors="#1C2833", linewidths=1.15, zorder=7,
        )
        ranked_hubs = sorted(act_hubs, key=lambda i: float(hub_scores[i]), reverse=True)
        chosen_lbls: list[int] = []
        for aid in ranked_hubs:
            dg_a = leaf_pos_deg[aid]
            if all(abs(dg_a - leaf_pos_deg[prev]) >= 22.0 for prev in chosen_lbls):
                chosen_lbls.append(aid)
            if len(chosen_lbls) >= 5:
                break
        for aid in chosen_lbls:
            dg_a = leaf_pos_deg[aid]
            rad_a = math.radians(dg_a)
            r_lbl = 1.355
            tx = float(np.clip(r_lbl * math.cos(rad_a), -1.32, 1.32))
            ty = float(np.clip(r_lbl * math.sin(rad_a), -1.29, 1.29))
            ha_v = "left" if math.cos(rad_a) >= 0.15 else ("right" if math.cos(rad_a) <= -0.15 else "center")
            ax.text(
                tx, ty, f"#{aid}",
                ha=ha_v, va="center", fontsize=9.2, fontweight="bold", color="#1C2833",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#BDC3C7", alpha=0.92),
                zorder=8,
            )

    # Curved plain-English pointers touching the exact Spoke, Outer Ring, and Inner Ring edges!
    from matplotlib.patches import FancyArrowPatch
    rad_top = math.radians(deg_start)
    rad_edge_top = math.radians(deg_start - half_w)
    rad_edge_bot = math.radians(deg_end + half_w)

    # 1) Top label -> starts from top of "Spokes" and goes cleanly up to first Spoke (zero crossing!)
    r_sp_touch = 1.140 + 0.085
    p_sp = FancyArrowPatch(
        posA=(1.195, 0.195),
        posB=(r_sp_touch * math.cos(rad_top), r_sp_touch * math.sin(rad_top)),
        connectionstyle="arc3,rad=0.10",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color="#4A5568", lw=1.1, zorder=8,
    )
    ax.add_patch(p_sp)
    ax.text(1.080, 0.135, "Spokes: Sister distance", ha="left", va="center", fontsize=8.7, fontweight="bold", color="#2C3E50")

    # 2) Middle label -> curves LEFTWARD (`rad = -0.20`) well clear of "Spokes" text up to Outer Ring tile!
    r_out_touch = 1.092
    p_out = FancyArrowPatch(
        posA=(1.068, 0.005),
        posB=(r_out_touch * math.cos(rad_edge_top), r_out_touch * math.sin(rad_edge_top)),
        connectionstyle="arc3,rad=-0.20",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color="#4A5568", lw=1.1, zorder=8,
    )
    ax.add_patch(p_out)
    ax.text(1.080, 0.000, "Outer ring: Final role", ha="left", va="center", fontsize=8.7, fontweight="bold", color="#2C3E50")

    # 3) Bottom label -> curves DOWN-LEFT to Inner Ring tile edge at -(deg_start - half_w)
    r_in_touch = 1.014
    p_in = FancyArrowPatch(
        posA=(1.068, -0.135),
        posB=(r_in_touch * math.cos(rad_edge_bot), r_in_touch * math.sin(rad_edge_bot)),
        connectionstyle="arc3,rad=-0.18",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color="#4A5568", lw=1.1, zorder=8,
    )
    ax.add_patch(p_in)
    ax.text(1.080, -0.135, "Inner ring: Career role", ha="left", va="center", fontsize=8.7, fontweight="bold", color="#2C3E50")

    if n_ag > 128:
        ax.annotate(
            "Scarcity Role Shift\n(EXP $\\to$ MICRO)",
            xy=(-0.92, 0.64), xytext=(-1.39, 1.19),
            fontsize=8.8, fontweight="bold", color="#117A65",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#A3E4D7", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#117A65", lw=1.15),
            zorder=8,
        )

    max_gen = int(H_rem[root_nid])
    ax.text(
        -1.40, -1.37,
        f"Blind LoRA Tree ({max_gen} Split Levels)\n"
        f"NN Hemi: {100*bundle['nn_hemi_agree']:.1f}% (chance {100*bundle['rand_hemi']:.1f}%)\n"
        f"NN Guild: {100*bundle['nn_guild_agree']:.1f}% ({100*bundle['rand_guild']:.1f}%) | $r_{{\\mathrm{{coph}}}}={bundle['r_coph_avg']:.2f}$",
        ha="left", va="bottom", fontsize=7.8, fontweight="bold", color="#1C2833",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F8F9F9", ec="#D5D8DC", alpha=0.95),
        zorder=8,
    )

    leg_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=ROLE_COLORS[g], markersize=8.2, label=g)
        for g in ROLE_ORDER
    ] + [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#F39C12", markeredgecolor="#7E5109", markersize=7.0, label="Inventor"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#117A65", markeredgecolor="#1C2833", markersize=7.4, label="Hub"),
    ]
    ax.legend(
        handles=leg_handles, loc="lower right", bbox_to_anchor=(1.00, 0.002), ncol=2,
        fontsize=8.6, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D5D8DC",
        handletextpad=0.28, columnspacing=0.60, labelspacing=0.28,
    )

    ax.set_aspect("equal")
    # Tight bounds with room on right for "Spokes: Brain uniqueness"
    ax.set_xlim(-1.41, 1.66)
    ax.set_ylim(-1.38, 1.36)
    ax.axis("off")
    ax.set_title(f"{panel_lbl}  {title_str}", loc="left", fontsize=13.0, fontweight="bold", pad=5)


# ==============================================================================
# Main 5-Panel Master Plate (Large Trees + Large Publication Typography)
# ==============================================================================

def main() -> None:
    r128 = next(iter(json.load(open("results/overnight_v7_N128_R48_results.json"))["runs"].values()))
    r256 = next(iter(json.load(open("results/overnight_v7_N256_R32_results.json"))["runs"].values()))

    b128 = compute_phylo_bundle(r128)
    b256 = compute_phylo_bundle(r256)
    iss_pts = compute_54checkpoint_iss_model()

    # Compact 15.6 x 13.0 canvas so fonts render 40-50% larger when placed at 1.0\textwidth in LaTeX!
    fig = plt.figure(figsize=(15.6, 13.0), dpi=240)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.72, 1.0], hspace=0.18, left=0.052, right=0.985, top=0.962, bottom=0.065)
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.03)
    gs_bot = gs_outer[1].subgridspec(1, 3, width_ratios=[1.05, 1.00, 1.08], wspace=0.26)

    # --- Panel a & Panel b: Large Unfolded 13-Generation Circular LoRA Trees ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    draw_unfolded_circular_phylogram(ax_a, b128, "a", "128-Agent LoRA Phylogeny (After 48 Rounds)")
    draw_unfolded_circular_phylogram(ax_b, b256, "b", "256-Agent LoRA Phylogeny (After 32 Rounds)")

    # --- Panel c: Role-Routed Curriculum Imprinting Into LoRA Weights (`Rounds 1 -> 48`) ---
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_c.axhspan(-0.04, 0.04, color="#BDC3C7", alpha=0.26, zorder=0, label="Null ($r_M \\approx 0$)")
    ax_c.axvspan(1, 20, color="#FEF9E7", alpha=0.38, zorder=0)
    ax_c.axvspan(20, 49.5, color="#E8F8F5", alpha=0.38, zorder=0)

    rc_min, rc_max = float(np.min(b128["t_coph"])), float(np.max(b128["t_coph"]))
    rm0_128, rm1_128 = float(b128["t_mantel"][0]), float(b128["t_mantel"][-1])
    rm0_256, rmpk_256, rm1_256 = float(b256["t_mantel"][0]), float(np.max(b256["t_mantel"])), float(b256["t_mantel"][-1])

    ax_c.plot(b128["t_rounds"], b128["t_coph"], "--s", color="#5D6D7E", lw=1.8, ms=5.0, alpha=0.88,
              label=f"Tree Fidelity $r_{{\\mathrm{{coph}}}}$ ({rc_min:.2f}–{rc_max:.2f})")
    ax_c.plot(b128["t_rounds"], b128["t_mantel"], "-o", color="#085846", lw=2.6, ms=6.2, zorder=5,
              label=f"$N=128\\times 48\\mathrm{{R}}$ ({rm0_128:.2f} $\\to$ {rm1_128:.2f})")
    ax_c.plot(b256["t_rounds"], b256["t_mantel"], "-^", color="#1F618D", lw=2.2, ms=6.0, zorder=4,
              label=f"$N=256\\times 32\\mathrm{{R}}$ ({rm0_256:.2f} $\\to$ {rmpk_256:.2f} $\\to$ {rm1_256:.2f})")

    ax_c.text(10.5, 0.75, "Early Sorting\n($r_M = 0.24\\text{–}0.31$)", ha="center", va="center",
              fontsize=8.8, fontweight="bold", color="#7E5109",
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#F5CBA7", alpha=0.93))
    ax_c.text(33.5, 0.75, "Deep Weight Imprinting\n($N=128$, Rnds 20–48)", ha="center", va="center",
              fontsize=8.8, fontweight="bold", color="#085846",
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#A3E4D7", alpha=0.93))

    ax_c.annotate(
        f"$r_M = {rm1_128:.2f}$",
        xy=(48, rm1_128), xytext=(36.2, 0.54),
        fontsize=9.4, fontweight="bold", color="#085846",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
        arrowprops=dict(arrowstyle="->", color="#085846", lw=1.2, shrinkB=3),
    )
    ax_c.set_xlim(0, 49.5)
    ax_c.set_ylim(-0.07, 1.07)
    ax_c.tick_params(axis="both", labelsize=10.3)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_xlabel("Discovery Round $t$", fontsize=11.4, fontweight="bold")
    ax_c.set_ylabel("Tree–Role Alignment ($r_M, r_{\\mathrm{coph}}$)", fontsize=11.2, fontweight="bold")
    ax_c.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D5D8DC")
    ax_c.set_title("c  Curriculum Imprinting Into Weights", loc="left", fontsize=12.2, fontweight="bold", pad=7)

    # --- Panel d: Within-Guild Sister Distance (`MICRO + THEO` Careers) & Guild Stratification ---
    ax_d = fig.add_subplot(gs_bot[0, 1])
    q_labels = ["Q1\nClosest", "Q2\nCousins", "Q3\nClades", "Q4\nWidest"]
    x_q = np.arange(4, dtype=np.float64)

    def within_mt_quartile_stats(bundle_obj: dict, seed_perm: int = 2026) -> tuple[np.ndarray, float, float, float]:
        cr = np.array(bundle_obj["career_roles"])
        ds = bundle_obj["d_sis"]
        dc = (bundle_obj["disc_counts"] > 0).astype(np.float64)
        mt = (cr == "MICRO") | (cr == "THEO")
        ds_mt = ds[mt]
        dc_mt = dc[mt]
        qs = np.quantile(ds_mt, [0.0, 0.25, 0.50, 0.75, 1.0])
        masks = [
            (ds_mt >= qs[k]) & (ds_mt < qs[k + 1]) if k < 3 else (ds_mt >= qs[k]) & (ds_mt <= qs[k + 1])
            for k in range(4)
        ]
        rates = np.array([100.0 * float(np.mean(dc_mt[m])) for m in masks])
        obs_diff = abs(float(np.mean(dc_mt[masks[3]]) - np.mean(dc_mt[masks[0]])))
        rng_p = np.random.default_rng(seed_perm)
        ge_cnt = 0
        n_perm = 20000
        for _ in range(n_perm):
            perm_y = rng_p.permutation(dc_mt)
            if abs(float(np.mean(perm_y[masks[3]]) - np.mean(perm_y[masks[0]]))) >= obs_diff - 1e-12:
                ge_cnt += 1
        p_val = (ge_cnt + 1.0) / (n_perm + 1.0)
        exp_mean_ds = float(np.mean(ds[cr == "EXP"]))
        mt_mean_ds = float(np.mean(ds_mt))
        return rates, p_val, exp_mean_ds, mt_mean_ds

    rates_128, p_mt_128, exp_ds_128, mt_ds_128 = within_mt_quartile_stats(b128, seed_perm=101)
    rates_256, p_mt_256, _, _ = within_mt_quartile_stats(b256, seed_perm=202)

    w_bar = 0.37
    b1 = ax_d.bar(x_q - w_bar / 2, rates_128, width=w_bar, color="#085846", alpha=0.92, edgecolor="white", lw=0.9,
                  label=f"$N=128$ MICRO+THEO ($p = {p_mt_128:.2f}$)")
    b2 = ax_d.bar(x_q + w_bar / 2, rates_256, width=w_bar, color="#1F618D", alpha=0.88, edgecolor="white", lw=0.9,
                  label=f"$N=256$ MICRO+THEO ($p = {p_mt_256:.2f}$)")

    for rect, v in zip(b1, rates_128):
        ax_d.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom",
                  fontsize=9.2, fontweight="bold", color="#085846")
    for rect, v in zip(b2, rates_256):
        ax_d.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom",
                  fontsize=9.0, fontweight="bold", color="#1F618D")

    ax_d.text(
        -0.44, 92.0,
        f"Guild stratification ($N=128$):\nEXP $\\bar{{d}}_{{\\mathrm{{sis}}}}={exp_ds_128:.2f}$ vs. M+T ${mt_ds_128:.2f}$\n(code wins widen M+T branches)",
        ha="left", va="top", fontsize=8.4, fontweight="bold", color="#1C2833",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF9E7", ec="#F5CBA7", alpha=0.95),
    )

    ax_d.set_xticks(x_q)
    ax_d.set_xticklabels(q_labels, fontsize=9.8, fontweight="bold")
    ax_d.tick_params(axis="y", labelsize=10.3)
    ax_d.set_ylim(0, 108.0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_xlabel("Within-(MICRO+THEO) Sister Distance Quartile", fontsize=10.5, fontweight="bold")
    ax_d.set_ylabel("Retained Formula Authors [%]", fontsize=11.0, fontweight="bold")
    ax_d.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D5D8DC")
    ax_d.set_title("d  Within-Guild Sister Distance", loc="left", fontsize=12.2, fontweight="bold", pad=7)

    # --- Panel e: Parsimonious Two-Factor Scaling Across All 54 Checkpoints & 6 Runs ---
    ax_e = fig.add_subplot(gs_bot[0, 2])
    X_phi = np.array([p["phi"] for p in iss_pts], dtype=np.float64)
    Y_r2 = np.array([p["r2"] for p in iss_pts], dtype=np.float64)
    A_ols = np.column_stack([X_phi, np.ones_like(X_phi)])
    w_ols, _, _, _ = np.linalg.lstsq(A_ols, Y_r2, rcond=None)
    Y_pred = np.clip(A_ols @ w_ols, 0.0, 1.0)
    r2_fit = 1.0 - float(np.sum((Y_r2 - Y_pred) ** 2)) / float(np.sum((Y_r2 - np.mean(Y_r2)) ** 2))
    r_pearson = float(np.corrcoef(X_phi, Y_r2)[0, 1])

    Y_loro = np.zeros_like(Y_r2)
    for hold_lbl in {p["label"] for p in iss_pts}:
        tr_m = np.array([p["label"] != hold_lbl for p in iss_pts])
        w_cv, _, _, _ = np.linalg.lstsq(A_ols[tr_m], Y_r2[tr_m], rcond=None)
        Y_loro[~tr_m] = np.clip(A_ols[~tr_m] @ w_cv, 0.0, 1.0)
    r2_loro = 1.0 - float(np.sum((Y_r2 - Y_loro) ** 2)) / float(np.sum((Y_r2 - np.mean(Y_r2)) ** 2))

    x_lo = max(0.0, float(-w_ols[1] / w_ols[0]))
    x_hi = min(float(np.max(X_phi)) * 1.03, float((0.92 - w_ols[1]) / w_ols[0]))
    x_grid = np.linspace(x_lo, x_hi, 80)
    y_line = w_ols[0] * x_grid + w_ols[1]
    ax_e.plot(x_grid, y_line, "--", color="#1C2833", lw=1.9, zorder=2)

    seen_lbls = []
    for p in iss_pts:
        lbl_arg = p["label"] if p["label"] not in seen_lbls else None
        if lbl_arg:
            seen_lbls.append(p["label"])
        ax_e.scatter(
            [p["phi"]], [p["r2"]], s=58, marker=p["marker"], color=p["color"],
            edgecolors="white", linewidths=0.65, alpha=0.92, label=lbl_arg, zorder=4,
        )

    ax_e.annotate(
        "128 Siloed\n(No Trunk)",
        xy=(0.28, 0.053), xytext=(0.40, 0.16),
        fontsize=8.6, fontweight="bold", color="#A93226",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#FADBD8", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#A93226", lw=1.1),
    )
    ax_e.text(
        0.03, 0.935,
        f"$R^2 = {r2_fit:.2f}$ ($r = {r_pearson:.2f}$)\nLeave-One-Run-Out $R^2 = {r2_loro:.2f}$",
        ha="left", va="top", fontsize=9.2, fontweight="bold", color="#085846",
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec="#A3E4D7", alpha=0.96),
        zorder=6,
    )

    ax_e.set_xlim(0.0, 1.06)
    ax_e.set_ylim(-0.02, 0.98)
    ax_e.tick_params(axis="both", labelsize=10.3)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.set_xlabel("Two-Factor Index $\\mathcal{C}_{\\mathrm{trunk}}\\,\\tanh(\\|\\Delta W\\|_F / 3)$", fontsize=10.8, fontweight="bold")
    ax_e.set_ylabel("Cumulative Best Law $R^2_{\\max}(t)$", fontsize=11.0, fontweight="bold")
    ax_e.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D5D8DC",
                handletextpad=0.3, borderpad=0.35)
    ax_e.set_title("e  Two-Factor Scaling (54 Checkpoints)", loc="left", fontsize=12.2, fontweight="bold", pad=7)

    out_prefix = "figures/Fig_LoRA_Phylogenetic_Trees_128_and_256"
    fig.savefig(f"{out_prefix}.png", dpi=240)
    fig.savefig(f"{out_prefix}.pdf")
    plt.close(fig)
    print(f"Saved High-Legibility 5-Panel Phylogenetic Figure -> {out_prefix}.{{png,pdf}}")


if __name__ == "__main__":
    main()
