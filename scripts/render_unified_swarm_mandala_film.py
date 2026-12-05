#!/usr/bin/env python3
"""
Unified Single-Canvas Long-Form Swarm Film Renderer (`78.0 s` Unbroken Choreography):
  `The Living Epistemic Mandala: Agents, Citations, Tree-Ring Trait Kymograph & LoRA Phylogeny`

Fuses ALL FOUR dimensions of the self-organizing scientific collective onto ONE continuous,
unbroken polar-Cartesian coordinate system (`[-1.52, 1.52]^2`, zero jump cuts, zero title cards):

  1. Movement I (`0s - 19s`, Rounds `0 -> T/2` — Genesis & Free-Swimming Spectral Arena):
     All `N` persistent agents (`128` or `256`) burst outward from central `W_0 + Shared Trunk`
     into 2D Spectral LoRA/Trait space, trailing silk wakes and exchanging curved epistemic
     citation comets (`EXP -> MICRO -> THEO -> PRED`), while concentric **Tree-Ring Trait
     Kymograph strata** (`r in [0.82, 1.13]`) accrete round-by-round around the perimeter.
  2. Movement II (`19s - 39s`, Rounds `T/2 -> T` — Discovery Shockwaves & Tree-Ring Imprinting):
     Verified `Delta BIC > 0` breakthroughs flash golden shockwaves around hub agents and fire
     radial laser tethers to `(r_ring(t), theta_leaf[i])`, embedding Burnished Gold Discovery
     Diamonds into the accreting `T`-ring behavioral kymograph.
  3. Movement III (`39s - 59s` — The Great Phylogenetic Docking & Living Tree Bifurcation):
     All `N` free-swimming agents glide along smooth spiral trajectories to dock directly at
     the base of their own kymograph life-history columns `(r = 0.785, theta_leaf[i])`, while
     from `W_0` (`r = 0.088`) the `108`-layer **LoRA Neural Phylogenetic Tree** organically
     divides and buds outward (`1 -> 2 -> 4 -> ... -> N` living shoots) to plug every neural
     lineage directly into its docked agent and behavioral tree-ring ray!
  4. Movement IV (`59s - 78s` — Sister-Divergence Crown & Celestial Epistemic Orbital Arches):
     Radial sister-divergence spokes and gold formula-author stars bloom at `r in [1.15, 1.29]`,
     crowned by **Celestial Epistemic Citation Arches** (`r in [1.31, 1.47]`) carrying live
     traveling light pulses between collaborating `EXP -> MICRO -> THEO -> PRED` lineages.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Circle
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from render_swarmworld_network_and_coevolution_v7 import ROLE_ORDER
from plot_lora_phylogenetic_trees_128_and_256 import compute_phylo_bundle
from render_social_media_5act_films import (
    bezier_arc_points,
    draw_guild_dot_key,
    fig_to_rgb_bytes,
    get_theme,
    interp_arr,
    open_ffmpeg_pipe,
    resolve_clade_color,
    smoothstep,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})


def precompute_mandala_bundle(n_agents: int = 128) -> dict[str, Any]:
    res_rel = (
        "results/overnight_v7_N256_R32_results.json"
        if n_agents == 256
        else "results/overnight_v7_N128_R48_results.json"
    )
    r_run = next(iter(json.load(open(os.path.join(ROOT_DIR, res_rel)))["runs"].values()))
    b_run = compute_phylo_bundle(r_run)
    net = b_run["net"]
    n_ag = net["n_ag"]
    T_rnd = net["n_rounds"]
    Z = b_run["Z_ward"]
    leaf_order = b_run["leaf_order"]
    career_roles = b_run["career_roles"]
    final_roles = b_run["final_roles"]
    d_sis = b_run["d_sis"]
    disc_counts = b_run["disc_counts"]
    Z_all = net["Z_all"]
    C_mat = net["C_lora"]

    # 1) Polar Phylogenetic Layout inside `r in [0.088, 0.785]`, azimuth `deg in [13, 347]`
    deg_start, deg_end = 13.0, 347.0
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

    r_w0 = 0.088
    r_root = 0.125
    r_dock = 0.785
    root_nid = n_ag + len(Z) - 1
    node_r: dict[int, float] = {root_nid: r_root}
    h_max = float(Z[-1, 2]) + 1e-8

    for s_i in range(len(Z) - 1, -1, -1):
        nid = n_ag + s_i
        rp = node_r[nid]
        for ch in ordered_children[nid]:
            if ch < n_ag:
                node_r[ch] = r_dock
            else:
                r_topo = rp + (r_dock - rp) / float(H_rem[ch] + 1.05)
                h_ch = float(Z[ch - n_ag, 2])
                r_ward = r_root + (r_dock - 0.065 - r_root) * ((1.0 - h_ch / h_max) ** 0.72)
                node_r[ch] = max(rp + 0.026, min(r_dock - 0.036, 0.65 * r_topo + 0.35 * r_ward))

    def clade_tag(nid: int) -> str:
        rs = node_desc_roles[nid]
        if len(rs) == 1:
            return next(iter(rs))
        if "EXP" not in rs:
            return "ANALYTIC"
        return "ANCESTRAL"

    t_raw_map: dict[int, float] = {root_nid: 0.0}
    smin, smax = float(np.min(d_sis)), float(np.max(d_sis))
    for s_i in range(len(Z) - 1, -1, -1):
        nid = n_ag + s_i
        tp = t_raw_map[nid]
        rp = node_r[nid]
        for ch in ordered_children[nid]:
            rc = node_r[ch]
            dr = max(0.025, (rc - rp) / max(1e-6, r_dock - r_root))
            if ch < n_ag:
                u_sis = (float(d_sis[ch]) - smin) / max(1e-6, smax - smin)
                t_raw_map[ch] = tp + dr + 0.07 * u_sis
            else:
                t_raw_map[ch] = tp + dr

    max_leaf_t = max(t_raw_map[i] for i in range(n_ag)) + 1e-8
    t_root_val = 0.055
    t_arrive = {
        nid_k: t_root_val + (0.995 - t_root_val) * (val / max_leaf_t)
        for nid_k, val in t_raw_map.items()
    }

    branches = []
    for s_i in range(len(Z)):
        nid = n_ag + s_i
        rp, dp, tp = node_r[nid], node_deg[nid], t_arrive[nid]
        tag_p = clade_tag(nid)
        for ch in ordered_children[nid]:
            rc, dc, tc = node_r[ch], node_deg[ch], t_arrive[ch]
            lw_v = 2.35 if rp < 0.36 else (1.55 if rp < 0.62 else 1.05)
            branches.append({
                "child": ch,
                "is_leaf": (ch < n_ag),
                "rp": rp, "rc": rc,
                "dp": dp, "dc": dc,
                "tp": tp, "tc": tc,
                "arc_tag": tag_p,
                "stem_tag": clade_tag(ch),
                "lw": lw_v,
            })

    # Docked Cartesian coordinates `(r_dock, leaf_pos_deg[aid])` for every agent `0..N-1`
    dock_xy = np.zeros((n_ag, 2), dtype=np.float64)
    for aid in range(n_ag):
        rad = math.radians(leaf_pos_deg[aid])
        dock_xy[aid] = [r_dock * math.cos(rad), r_dock * math.sin(rad)]

    # 2) Inner Free-Swimming Arena Coordinates `Arena_xy[t, i]` (`r <= 0.72`, born at `(0,0)`)
    # Blend 65% Spectral LoRA Trajectory + 35% Force-Directed SwarmWorld Pos so agents burst from `W_0`
    # and orient naturally toward their phylogenetic hemispheres (`EXP` upper vs `Synthesizers` lower)!
    def _dbl_center(M: np.ndarray) -> np.ndarray:
        return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + float(M.mean())

    A_off = C_mat[-1].copy()
    np.fill_diagonal(A_off, 0.0)
    ev, evec = np.linalg.eigh(_dbl_center(A_off))
    V_top = evec[:, np.argsort(ev)[::-1][:2]]
    u_fin = V_top / (np.linalg.norm(V_top, axis=1, keepdims=True) + 1e-8)

    W_xy = np.zeros((T_rnd + 1, n_ag, 2), dtype=np.float64)
    for t_i, st in enumerate(r_run["trajectory"]):
        norms_t = np.array(st.get("personal_weight_geometry", {}).get("agent_frob_norms", [0.0] * n_ag), dtype=np.float64)
        if t_i == 0:
            norms_t = np.zeros(n_ag, dtype=np.float64)
        if np.max(norms_t) > 1e-6:
            Ct = C_mat[t_i].copy()
            np.fill_diagonal(Ct, 0.0)
            pj = np.einsum("ij,jk->ik", _dbl_center(Ct), V_top)
            pn = np.linalg.norm(pj, axis=1, keepdims=True)
            dt = np.where(pn > 1e-7, pj / np.maximum(pn, 1e-7), u_fin)
            af = float(t_i) / float(max(1, T_rnd))
            bl = (1.0 - 0.55 * af) * dt + (0.55 * af) * u_fin
            bl /= (np.linalg.norm(bl, axis=1, keepdims=True) + 1e-8)
            W_xy[t_i] = bl * norms_t[:, None]

    # Rotate `W_xy` so `EXP` centroid points toward `+Y` (`95 deg`, matching upper `EXP` tree hemisphere!)
    exp_idx = [i for i, r in enumerate(career_roles) if r == "EXP"]
    syn_idx = [i for i, r in enumerate(career_roles) if r != "EXP"]
    if exp_idx and syn_idx:
        v_exp = np.mean(W_xy[-1, exp_idx], axis=0) - np.mean(W_xy[-1, syn_idx], axis=0)
        if float(np.linalg.norm(v_exp)) > 1e-6:
            ang_target = math.radians(95.0) - math.atan2(float(v_exp[1]), float(v_exp[0]))
            ca_r, sa_r = math.cos(ang_target), math.sin(ang_target)
            R_rot = np.array([[ca_r, -sa_r], [sa_r, ca_r]], dtype=np.float64)
            W_xy = np.einsum("tni,ji->tnj", W_xy, R_rot)

    w_max = max(1e-6, float(np.percentile(np.linalg.norm(W_xy[-1], axis=-1), 98)))
    W_scaled = (W_xy / w_max) * 0.68
    Pos_net = net["Pos"] * 0.68

    Arena_xy = np.zeros((T_rnd + 1, n_ag, 2), dtype=np.float64)
    for t_i in range(T_rnd + 1):
        grow_u = smoothstep(min(1.0, float(t_i) / 3.5))
        mix_pt = 0.68 * W_scaled[t_i] + 0.32 * Pos_net[t_i]
        rad_pt = np.linalg.norm(mix_pt, axis=-1, keepdims=True)
        # Keep clear of central `W_0` (`r >= 0.115` once moving) and inside `r <= 0.725`
        dir_pt = mix_pt / np.maximum(1e-6, rad_pt)
        r_clamped = np.clip(rad_pt, 0.115 * grow_u, 0.725)
        Arena_xy[t_i] = grow_u * dir_pt * r_clamped

    # 3) Fast Vector Polar Quads for Concentric Tree-Ring Trait Kymograph (`r in [0.820, 1.132]`)
    r_kymo_in, r_kymo_out = 0.820, 1.132
    n_rings = T_rnd + 1
    r_edges = np.linspace(r_kymo_in, r_kymo_out, n_rings + 1)
    d_step = (deg_end - deg_start) / max(1, n_ag - 1)
    hw_deg = 0.47 * d_step

    # Precompute `[T+1, N, 6, 2]` polygon vertices & `(role_idx, conf)` per cell!
    kymo_polys = np.zeros((n_rings, n_ag, 6, 2), dtype=np.float64)
    kymo_ridx = np.zeros((n_rings, n_ag), dtype=int)
    kymo_conf = np.zeros((n_rings, n_ag), dtype=np.float64)

    for pos_k, aid in enumerate(leaf_order):
        dg = float(leaf_degs[pos_k])
        angs_out = np.deg2rad([dg - hw_deg, dg, dg + hw_deg])
        angs_in = angs_out[::-1]
        cos_o, sin_o = np.cos(angs_out), np.sin(angs_out)
        cos_i, sin_i = np.cos(angs_in), np.sin(angs_in)
        for t_i in range(n_rings):
            r0, r1 = float(r_edges[t_i]), float(r_edges[t_i + 1])
            xs_q = np.concatenate([r1 * cos_o, r0 * cos_i])
            ys_q = np.concatenate([r1 * sin_o, r0 * sin_i])
            kymo_polys[t_i, pos_k, :, 0] = xs_q
            kymo_polys[t_i, pos_k, :, 1] = ys_q
            kymo_ridx[t_i, pos_k] = ROLE_ORDER.index(net["roles_t"][t_i][aid])
            kymo_conf[t_i, pos_k] = float(np.max(Z_all[t_i, aid, :4]))

    # Discovery jewels `(round_t, aid, kymo_xy)` for radial laser tethers & tree-ring stars!
    disc_jewels = []
    for rnd, aset in enumerate(net.get("new_disc_agents_t", [])):
        if 1 <= rnd <= T_rnd:
            rc_ring = 0.5 * (float(r_edges[rnd]) + float(r_edges[rnd + 1]))
            for aid in sorted(aset):
                rad_l = math.radians(leaf_pos_deg[aid])
                disc_jewels.append((rnd, aid, np.array([rc_ring * math.cos(rad_l), rc_ring * math.sin(rad_l)])))

    # Elite final cross-guild citation bridges for the Celestial Outer Halo (`r >= 1.305`)
    # Collect unique directed pairs from the last 6 rounds so all major `EXP->MICRO->THEO->PRED` bridges appear!
    seen_pairs: dict[tuple[int, int], tuple[float, str]] = {}
    for t_tail in range(max(1, T_rnd - 5), T_rnd + 1):
        for u, v, w_e, kind in net["dir_edges_t"][t_tail]:
            if abs(leaf_pos_deg[u] - leaf_pos_deg[v]) < 4.0:
                continue
            key = (int(u), int(v))
            if key not in seen_pairs or w_e > seen_pairs[key][0]:
                seen_pairs[key] = (float(w_e), str(kind))
    # Stratified mix across all 3 epistemic pipeline stages (`EXP->MICRO`, `MICRO->THEO`, `LAW->PRED`)!
    all_c_edges = [(u, v, w_e, kind) for (u, v), (w_e, kind) in seen_pairs.items()]
    e_em = sorted([e for e in all_c_edges if e[3] == "EXP->MICRO"], key=lambda x: -x[2])[:7]
    e_mt = sorted([e for e in all_c_edges if e[3] == "MICRO->THEO"], key=lambda x: -x[2])[:9]
    e_lp = sorted([e for e in all_c_edges if e[3] == "LAW->PRED"], key=lambda x: -x[2])[:6]
    celestial_edges = e_em + e_mt + e_lp

    return {
        "n_ag": n_ag,
        "n_rounds": T_rnd,
        "r_run": r_run,
        "b_run": b_run,
        "net": net,
        "deg_start": deg_start,
        "deg_end": deg_end,
        "leaf_degs": leaf_degs,
        "leaf_order": leaf_order,
        "leaf_pos_deg": leaf_pos_deg,
        "r_w0": r_w0,
        "r_root": r_root,
        "r_dock": r_dock,
        "root_deg": node_deg[root_nid],
        "t_root": t_arrive[root_nid],
        "branches": branches,
        "dock_xy": dock_xy,
        "Arena_xy": Arena_xy,
        "r_kymo_in": r_kymo_in,
        "r_kymo_out": r_kymo_out,
        "r_edges": r_edges,
        "kymo_polys": kymo_polys,
        "kymo_ridx": kymo_ridx,
        "kymo_conf": kymo_conf,
        "disc_jewels": disc_jewels,
        "celestial_edges": celestial_edges,
        "career_roles": career_roles,
        "final_roles": final_roles,
        "d_sis": d_sis,
        "disc_counts": disc_counts,
    }


def render_mandala_frame(fig: plt.Figure, aspect: str, p: float, mb: dict[str, Any], th: dict[str, Any]) -> None:
    fig.clf()
    bg = th["bg"]
    roles = th["roles"]
    fig.patch.set_facecolor(bg)
    ax_hud = fig.add_axes([0, 0, 1, 1], facecolor=bg, zorder=0)
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")

    clean = bool(th.get("clean", False))
    if aspect == "16x9":
        ax = fig.add_axes([0.025, 0.025, 0.95, 0.95] if clean else [0.04, 0.03, 0.92, 0.91], facecolor=bg, zorder=2)
    elif aspect == "1x1":
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.96] if clean else [0.025, 0.065, 0.95, 0.87], facecolor=bg, zorder=2)
    else:
        ax = fig.add_axes([0.015, 0.08, 0.97, 0.84] if clean else [0.015, 0.11, 0.97, 0.78], facecolor=bg, zorder=2)
    ax.axis("off")

    n_ag = mb["n_ag"]
    T_rnd = mb["n_rounds"]
    net = mb["net"]
    traj = mb["r_run"]["trajectory"]

    # Master 4-Movement Continuous Timeline (`p in [0, 1]` = `78.0 s`)
    #   Movement I-II (`p in [0.00, 0.48]`): Round `0 -> T` arena co-evolution + live Tree-Ring Kymograph accretion
    #   Movement III  (`p in [0.48, 0.74]`): Agents spiral-dock to `r_dock` as Bifurcating LoRA Tree buds from `W_0`
    #   Movement IV   (`p in [0.74, 1.00]`): Sister-Divergence Crown + Gold Stars + Celestial Epistemic Arches
    tv = float(T_rnd) * smoothstep(min(1.0, p / 0.48))
    r_idx = min(T_rnd, int(round(tv)))
    u_dock = smoothstep((p - 0.47) / 0.17)
    tau_tree = smoothstep((p - 0.50) / 0.24)
    u_spoke = smoothstep((p - 0.72) / 0.11)
    u_celest = smoothstep((p - 0.56) / 0.18)

    deg_s, deg_e = mb["deg_start"], mb["deg_end"]
    th_arc = np.deg2rad(np.linspace(deg_s, deg_e, 220))

    # Subtle architectural guide circles
    for rg in (0.42, mb["r_dock"], mb["r_kymo_in"], mb["r_kymo_out"]):
        ax.plot(rg * np.cos(th_arc), rg * np.sin(th_arc), color=th["grid"], lw=0.85, ls=":", zorder=1)

    # ==========================================================================
    # LAYER 1: Concentric Tree-Ring Spatiotemporal Trait Kymograph (`r in [0.82, 1.13]`)
    # ==========================================================================
    role_rgbs = np.array([matplotlib.colors.to_rgb(roles[g]) for g in ROLE_ORDER], dtype=np.float64)
    mist_hex = "#EEF2F6" if th["mode"] == "white" else ("#0A0F16" if th["mode"] == "black" else "#1A2330")
    mist_rgb = np.array(matplotlib.colors.to_rgb(mist_hex), dtype=np.float64)

    n_full_rings = min(T_rnd + 1, int(math.floor(tv)) + 1)
    if n_full_rings > 0:
        polys_vis = mb["kymo_polys"][:n_full_rings].reshape(-1, 6, 2)
        ridx_vis = mb["kymo_ridx"][:n_full_rings].reshape(-1)
        conf_vis = mb["kymo_conf"][:n_full_rings].reshape(-1)
        w_fg = np.clip(0.18 + 0.82 * conf_vis, 0.0, 1.0)[:, None]
        cols_vis = (1.0 - w_fg) * mist_rgb + w_fg * role_rgbs[ridx_vis]
        ax.add_collection(PolyCollection(polys_vis, facecolors=cols_vis, edgecolors="none", zorder=2.5))

    # Glowing active growth-ring frontier arc while kymograph accretes (`p < 0.49`)
    if p < 0.49:
        r_front_k = mb["r_kymo_in"] + (mb["r_kymo_out"] - mb["r_kymo_in"]) * (tv / float(T_rnd))
        ax.plot(r_front_k * np.cos(th_arc), r_front_k * np.sin(th_arc), color=th["gold"], lw=1.6, alpha=0.85, zorder=3.5)

    # Crisp radial time-scale whisper inside the `0 deg` cleft (`x in [0.82, 1.13], y = 0`)
    if not clean:
        ax.plot([mb["r_kymo_in"], mb["r_kymo_out"]], [0.0, 0.0], color=th["spine"], lw=1.1, zorder=4)
        ax.text(mb["r_kymo_in"] - 0.015, -0.032, "$t{=}0$", ha="center", va="top", fontsize=7.8, color=th["txt_sub"], fontweight="bold")
        ax.text(mb["r_kymo_out"] + 0.018, -0.032, f"$t{{=}}{T_rnd}$", ha="center", va="top", fontsize=7.8, color=th["txt_sub"], fontweight="bold")
        ax.text(0.5 * (mb["r_kymo_in"] + mb["r_kymo_out"]), 0.034, "Trait Rings", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=th["txt_main"])

    # ==========================================================================
    # LAYER 2: Moving Scientist Agents (`Arena -> Spiral Docking at r_dock = 0.785`)
    # ==========================================================================
    arena_now = interp_arr(mb["Arena_xy"], tv)
    dock_xy = mb["dock_xy"]

    if u_dock <= 0.001:
        ag_xy = arena_now
    elif u_dock >= 0.999:
        ag_xy = dock_xy
    else:
        # Smooth polar-spiral interpolation `(r, theta)` so agents swirl gracefully out to their exact leaf slots!
        r_a = np.linalg.norm(arena_now, axis=-1)
        th_a = np.arctan2(arena_now[:, 1], arena_now[:, 0])
        r_d = np.linalg.norm(dock_xy, axis=-1)
        th_d = np.arctan2(dock_xy[:, 1], dock_xy[:, 0])
        d_th = (th_d - th_a + math.pi) % (2.0 * math.pi) - math.pi
        r_m = (1.0 - u_dock) * r_a + u_dock * r_d
        th_m = th_a + u_dock * d_th
        ag_xy = np.column_stack([r_m * np.cos(th_m), r_m * np.sin(th_m)])

    cur_roles = net["roles_t"][r_idx] if u_dock < 0.6 else mb["final_roles"]
    cols_now = [roles[r] for r in cur_roles]
    hub_now = interp_arr(net["cum_hub"], tv)
    act_hubs = sorted(net["active_hub_agents_t"][r_idx])

    # Inner Arena Silk Wakes & Live Epistemic Citation Comets (fade out smoothly as u_dock -> 1)
    arena_fade = max(0.0, 1.0 - 1.25 * u_dock)
    if arena_fade > 0.02 and tv > 0.15:
        n_tail = 14
        t_tails = np.linspace(max(0.0, tv - 8.5), tv, n_tail)
        tail_arr = np.stack([interp_arr(mb["Arena_xy"], float(tt)) for tt in t_tails], axis=0)
        w_segs, w_cols = [], []
        base_al = (0.19 if n_ag > 128 else 0.28) * arena_fade
        for i in range(n_ag):
            rgb_i = matplotlib.colors.to_rgb(cols_now[i])
            pts_i = tail_arr[:, i, :]
            segs_i = np.stack([pts_i[:-1], pts_i[1:]], axis=1)
            w_segs.extend(segs_i)
            w_cols.extend([(*rgb_i, base_al)] * len(segs_i))
        ax.add_collection(LineCollection(w_segs, colors=w_cols, linewidths=0.85, zorder=2))

        # Inner directed citation arcs + traveling comets during Movements I-II
        arc_pal = {"EXP->MICRO": roles["EXP"], "MICRO->THEO": roles["MICRO"], "LAW->PRED": roles["THEO"]}
        px_l, py_l, pc_l, ps_l = [], [], [], []
        for e_i, (u, v, w_e, kind) in enumerate(net["dir_edges_t"][r_idx][:20]):
            pu, pv = ag_xy[u], ag_xy[v]
            if float(np.linalg.norm(pv - pu)) < 0.04:
                continue
            c_arc = arc_pal.get(kind, th["gold"])
            b_pts = bezier_arc_points(pu, pv, rad=0.20, n_pts=26)
            ax.plot(b_pts[:, 0], b_pts[:, 1], color=c_arc, lw=1.2, alpha=0.38 * arena_fade, zorder=3)
            ph = (p * 18.0 + 0.17 * e_i) % 1.0
            ih = min(len(b_pts) - 1, int(ph * (len(b_pts) - 1)))
            px_l.append(b_pts[ih, 0])
            py_l.append(b_pts[ih, 1])
            pc_l.append(c_arc)
            ps_l.append(40.0 + 18.0 * w_e)
        if px_l:
            ax.scatter(px_l, py_l, s=ps_l, c=pc_l, edgecolors=th["node_edge"], linewidths=0.65, alpha=arena_fade, zorder=5)

    # Embedded Gold Discovery Jewels on the Tree-Ring Kymograph + Live Laser Tethers on active discovery round!
    jewels_vis = [jw for jw in mb["disc_jewels"] if jw[0] <= tv + 0.2]
    if jewels_vis:
        jx = [jw[2][0] for jw in jewels_vis]
        jy = [jw[2][1] for jw in jewels_vis]
        ax.scatter(jx, jy, s=22 if n_ag > 128 else 30, marker="D", c=th["gold_fill"],
                   edgecolors=th["gold_edge"], linewidths=0.55, zorder=5.5)

        if arena_fade > 0.10:
            # Draw luminous golden laser tethers for discoveries occurring in `[tv - 1.3, tv + 0.2]`!
            tether_segs = []
            for rnd_j, aid_j, k_xy in jewels_vis:
                if abs(float(rnd_j) - tv) <= 1.15:
                    tether_segs.append([ag_xy[aid_j], k_xy])
                    ax.scatter([ag_xy[aid_j, 0]], [ag_xy[aid_j, 1]], s=180, facecolors="none",
                               edgecolors=th["gold"], linewidths=1.9, alpha=arena_fade, zorder=7)
            if tether_segs:
                ax.add_collection(LineCollection(
                    tether_segs, colors=[(*matplotlib.colors.to_rgb(th["gold"]), 0.65 * arena_fade)],
                    linewidths=1.35, linestyles="--", zorder=4.8,
                ))

    # ==========================================================================
    # LAYER 3: True Bifurcating & Budding LoRA Phylogenetic Tree (`r in [0.088, 0.785]`)
    # ==========================================================================
    if tau_tree > 0.002:
        segs_tr, cols_tr, lws_tr = [], [], []
        bud_x, bud_y, bud_c = [], [], []

        r0_rt, r1_rt = mb["r_w0"], mb["r_root"]
        deg_rt, t_rt = mb["root_deg"], mb["t_root"]
        u_rt = smoothstep(min(1.0, tau_tree / t_rt))
        rc_rt = r0_rt + u_rt * (r1_rt - r0_rt)
        rad_rt = math.radians(deg_rt)
        segs_tr.append([[r0_rt * math.cos(rad_rt), r0_rt * math.sin(rad_rt)],
                        [rc_rt * math.cos(rad_rt), rc_rt * math.sin(rad_rt)]])
        cols_tr.append(th["spine"])
        lws_tr.append(2.6)
        if u_rt < 1.0:
            bud_x.append(rc_rt * math.cos(rad_rt))
            bud_y.append(rc_rt * math.sin(rad_rt))
            bud_c.append(th["gold"])

        lw_sc = 0.78 if n_ag > 128 else 1.08
        for br in mb["branches"]:
            tp, tc = br["tp"], br["tc"]
            if tau_tree <= tp:
                continue
            rp, rc, dp, dc = br["rp"], br["rc"], br["dp"], br["dc"]
            c_arc = resolve_clade_color(br["arc_tag"], th)
            c_stem = resolve_clade_color(br["stem_tag"], th)
            lw_b = br["lw"] * lw_sc

            l_arc = max(1e-5, rp * abs(math.radians(dc - dp)))
            l_stem = max(1e-5, rc - rp)
            u_b = smoothstep(min(1.0, (tau_tree - tp) / max(1e-5, tc - tp)))
            s_dist = u_b * (l_arc + l_stem)

            f_arc = min(1.0, s_dist / l_arc)
            d_cur = dp + f_arc * (dc - dp)
            n_a = max(3, int(abs(d_cur - dp) / 1.8) + 2)
            ar = np.deg2rad(np.linspace(dp, d_cur, n_a))
            pts_a = np.column_stack([rp * np.cos(ar), rp * np.sin(ar)])
            for k_p in range(len(pts_a) - 1):
                segs_tr.append([pts_a[k_p], pts_a[k_p + 1]])
                cols_tr.append(c_arc)
                lws_tr.append(lw_b)

            if s_dist < l_arc:
                bud_x.append(pts_a[-1, 0])
                bud_y.append(pts_a[-1, 1])
                bud_c.append(c_stem)
            else:
                f_stem = min(1.0, (s_dist - l_arc) / l_stem)
                r_cur = rp + f_stem * (rc - rp)
                rad_c = math.radians(dc)
                p_end = [r_cur * math.cos(rad_c), r_cur * math.sin(rad_c)]
                segs_tr.append([[rp * math.cos(rad_c), rp * math.sin(rad_c)], p_end])
                cols_tr.append(c_stem)
                lws_tr.append(lw_b)
                if u_b < 0.999:
                    bud_x.append(p_end[0])
                    bud_y.append(p_end[1])
                    bud_c.append(c_stem)

        if segs_tr:
            ax.add_collection(LineCollection(segs_tr, colors=cols_tr, linewidths=lws_tr, zorder=3.2))
        if bud_x:
            ax.scatter(bud_x, bud_y, s=46 if n_ag <= 128 else 30, c=bud_c, edgecolors="none", alpha=0.30, zorder=4.5)
            ax.scatter(bud_x, bud_y, s=18 if n_ag <= 128 else 12, c=bud_c, edgecolors=th["node_edge"], linewidths=0.6, zorder=5)

    # Render Persistent Agent Nodes & Hub Diamonds (shrink slightly when docked so all 128/256 rim pearls resolve!)
    dock_shrink = 1.0 - 0.36 * u_dock
    base_s = (24.0 if n_ag > 128 else 38.0) * dock_shrink
    node_sz = base_s + (10.0 if n_ag > 128 else 15.0) * dock_shrink * np.clip(hub_now, 0.0, 5.0)
    ax.scatter(ag_xy[:, 0], ag_xy[:, 1], s=node_sz, c=cols_now, edgecolors=th["node_edge"], linewidths=0.65, zorder=6)
    if act_hubs:
        ax.scatter(ag_xy[act_hubs, 0], ag_xy[act_hubs, 1], s=node_sz[act_hubs] * 1.65,
                   marker="D", c=[cols_now[i] for i in act_hubs], edgecolors=th["hub_outer"], linewidths=0.95, zorder=6.5)

    # Central `W_0` Ancestral Seed + Shared Trunk Core
    ax.add_patch(Circle((0.0, 0.0), mb["r_w0"], fc=th["panel_bg"], ec=th["trunk_main"], lw=2.1, zorder=7))
    if clean:
        ax.scatter([0.0], [0.0], s=26, color=th["trunk_main"], zorder=8)
    else:
        ax.text(0.0, 0.0, "$W_0$", ha="center", va="center", fontsize=11.5, fontweight="bold", color=th["txt_main"], zorder=8)

    # ==========================================================================
    # LAYER 4: Sister-Divergence Crown (`r in [1.148, 1.285]`) + Celestial Citation Arches (`r >= 1.30`)
    # ==========================================================================
    if u_spoke > 0.01:
        d_sis = mb["d_sis"]
        smin, smax = float(np.min(d_sis)), float(np.max(d_sis))
        b_segs, b_cols = [], []
        ix, iy = [], []
        for pos_k, aid in enumerate(mb["leaf_order"]):
            dg = float(mb["leaf_degs"][pos_k])
            rad = math.radians(dg)
            rb0 = mb["r_kymo_out"] + 0.016
            u_rel = (float(d_sis[aid]) - 0.82 * smin) / max(1e-6, smax - 0.82 * smin)
            rb1 = rb0 + u_spoke * 0.135 * max(0.08, u_rel)
            b_segs.append([[rb0 * math.cos(rad), rb0 * math.sin(rad)], [rb1 * math.cos(rad), rb1 * math.sin(rad)]])
            b_cols.append(roles[mb["career_roles"][aid]] if mb["disc_counts"][aid] > 0 else th["non_inv_spoke"])
            if mb["disc_counts"][aid] > 0 and u_spoke > 0.45:
                ix.append((rb1 + 0.022) * math.cos(rad))
                iy.append((rb1 + 0.022) * math.sin(rad))
        ax.add_collection(LineCollection(b_segs, colors=b_cols, linewidths=1.15 if n_ag > 128 else 1.75, zorder=4))
        if ix:
            st_al = smoothstep((u_spoke - 0.45) / 0.55)
            ax.scatter(ix, iy, s=(24.0 if n_ag > 128 else 36.0) * st_al, marker="o",
                       c=th["gold_fill"], edgecolors=th["gold_edge"], lw=0.75, zorder=6)

    # Outer Celestial Epistemic Citation Arches (`r(s) = r_base + h_arch * sin(pi * s)`) with Traveling Pulses!
    if u_celest > 0.01:
        arc_pal = {"EXP->MICRO": roles["EXP"], "MICRO->THEO": roles["MICRO"], "LAW->PRED": roles["THEO"]}
        r_arch_base = mb["r_kymo_out"] + (0.185 if u_spoke > 0.05 else 0.045 + 0.140 * smoothstep((p - 0.68) / 0.10))
        cx_p, cy_p, cc_p, cs_p = [], [], [], []
        for e_k, (u, v, w_e, kind) in enumerate(mb["celestial_edges"]):
            du = mb["leaf_pos_deg"][u]
            dv = mb["leaf_pos_deg"][v]
            span_deg = abs(dv - du)
            h_arch = 0.042 + 0.115 * min(1.0, span_deg / 185.0)
            s_ar = np.linspace(0.0, 1.0, max(24, int(span_deg / 3.0) + 12))
            ang_s = np.deg2rad(du + s_ar * (dv - du))
            rad_s = r_arch_base + h_arch * np.sin(math.pi * s_ar) * u_celest
            pts_c = np.column_stack([rad_s * np.cos(ang_s), rad_s * np.sin(ang_s)])

            c_col = arc_pal.get(kind, th["gold"])
            ax.plot(pts_c[:, 0], pts_c[:, 1], color=c_col, lw=1.05 + 0.35 * w_e, alpha=0.34 * u_celest, zorder=4.2)

            # Traveling light comet along each celestial citation arch!
            ph_c = (p * 14.0 + 0.21 * e_k) % 1.0
            idx_c = min(len(pts_c) - 1, int(ph_c * (len(pts_c) - 1)))
            cx_p.append(pts_c[idx_c, 0])
            cy_p.append(pts_c[idx_c, 1])
            cc_p.append(c_col)
            cs_p.append(34.0 + 16.0 * w_e)
            if idx_c >= 3:
                seg_tail = pts_c[idx_c - 3:idx_c + 1]
                ax.plot(seg_tail[:, 0], seg_tail[:, 1], color=c_col, lw=2.2, alpha=0.82 * u_celest, zorder=5.2)

        if cx_p:
            ax.scatter(cx_p, cy_p, s=cs_p, c=cc_p, edgecolors=th["node_edge"], linewidths=0.7, alpha=u_celest, zorder=6.2)

    ax.set_aspect("equal")
    ax.set_xlim(-1.58, 1.58)
    ax.set_ylim(-1.56, 1.56)

    if not clean:
        # Minimalist HUD Whisper (adapts smoothly from Live Co-Evolution -> Unified Phylogenetic Mandala!)
        law_r2 = float(traj[r_idx].get("law_r2", 0.028))
        rm_end = float(mb["b_run"]["t_mantel"][-1])
        if p < 0.50:
            status_str = f"{n_ag} Agents   •   Round {r_idx:02d}/{T_rnd}   •   Law $R^2 = {law_r2:.2f}$"
            hdr_c = th["txt_main"]
        elif p < 0.74:
            status_str = f"Docking {n_ag} Agents to {T_rnd}-Ring Kymograph & Budding LoRA Tree"
            hdr_c = th["trunk_main"]
        else:
            r2_tail = "$R^2 = 0.80$" if n_ag == 128 else "$R^2 = 0.78$ (Peak 0.80)"
            status_str = f"LoRA Tree + {T_rnd}-Ring Trait Kymograph + Citation Halo   •   $r_M = {rm_end:.2f}$   •   {r2_tail}"
            hdr_c = th["gold"]

        if aspect == "16x9":
            draw_guild_dot_key(ax_hud, 4.2, 95.5, th, spacing=7.0, fontsize=10.8)
            ax_hud.text(95.8, 95.5, status_str, ha="right", va="center", fontsize=11.6, fontweight="bold", color=hdr_c)
        elif aspect == "1x1":
            draw_guild_dot_key(ax_hud, 4.0, 96.5, th, spacing=11.2, fontsize=9.2)
            ax_hud.text(50.0, 2.8, status_str, ha="center", va="center", fontsize=9.1, fontweight="bold", color=hdr_c)
        else:
            draw_guild_dot_key(ax_hud, 7.5, 94.0, th, spacing=21.5, fontsize=11.2)
            ax_hud.text(50.0, 5.5, status_str, ha="center", va="center", fontsize=11.2, fontweight="bold", color=hdr_c)


def render_mandala_suite(
    aspect: str,
    mb: dict[str, Any],
    out_dir: str,
    theme_mode: str = "white",
    duration_s: float = 78.0,
    fps: int = 30,
    preview_only: bool = False,
    clean: bool = False,
    res: str = "1080p",
) -> None:
    th = get_theme(theme_mode)
    th["clean"] = bool(clean)
    n_ag = mb["n_ag"]
    ag_tag = "_256" if n_ag == 256 else "_128"
    tm_tag = "_White" if theme_mode == "white" else ("_Black" if theme_mode == "black" else "")
    cl_tag = "_Clean" if clean else ""
    res_tag = "_4K" if res == "4k" else ""

    dpi_val = 240 if res == "4k" else 120
    if aspect == "16x9":
        figsize = (16.0, 9.0)
        width, height = (3840, 2160) if res == "4k" else (1920, 1080)
    elif aspect == "9x16":
        figsize = (9.0, 16.0)
        width, height = (2160, 3840) if res == "4k" else (1080, 1920)
    else:
        figsize = (9.0, 9.0)
        width, height = (2160, 2160) if res == "4k" else (1080, 1080)
    fig = plt.figure(figsize=figsize, dpi=dpi_val)

    if preview_only:
        os.makedirs(out_dir, exist_ok=True)
        stages = [
            (0.24, "M1_Arena_and_Rings"),
            (0.45, "M2_Discovery_Tethers"),
            (0.64, "M3_Docking_and_Budding"),
            (0.90, "M4_Complete_Mandala"),
        ]
        for p_st, st_name in stages:
            render_mandala_frame(fig, aspect, p_st, mb, th)
            out_png = os.path.join(out_dir, f"Mandala_{st_name}{ag_tag}{tm_tag}{cl_tag}{res_tag}_{aspect}.png")
            fig.savefig(out_png, dpi=dpi_val, facecolor=th["bg"])
            print(f"Saved Mandala stage keyframe -> {out_png}", flush=True)
        plt.close(fig)
        return

    out_mp4 = os.path.join(out_dir, f"Swarm_Unified_Mandala{ag_tag}{tm_tag}{cl_tag}{res_tag}_{aspect}.mp4")
    proc = open_ffmpeg_pipe(out_mp4, width, height, fps=fps)
    n_frames = int(round(duration_s * fps))
    print(f"[{theme_mode}:{aspect}:N={n_ag}:clean={clean}:res={res}] Rendering Unified Mandala ({n_frames} frames = {duration_s:.1f}s)...", flush=True)

    for f_k in range(n_frames):
        p = float(f_k) / float(max(1, n_frames - 1))
        render_mandala_frame(fig, aspect, p, mb, th)
        rgb = fig_to_rgb_bytes(fig, width, height)
        assert proc.stdin is not None
        proc.stdin.write(rgb.tobytes())

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    print(f"=== SAVED UNIFIED MANDALA FILM -> {out_mp4} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures/social_media")
    ap.add_argument("--n-agents", choices=["128", "256", "both"], default="both")
    ap.add_argument("--aspect", choices=["16x9", "9x16", "1x1", "both", "all"], default="both")
    ap.add_argument("--theme", choices=["white", "dark", "black", "both"], default="white")
    ap.add_argument("--res", choices=["1080p", "4k"], default="1080p")
    ap.add_argument("--duration", type=float, default=78.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--clean", action="store_true", help="Render pure wordless dynamics without text/legends")
    ap.add_argument("--preview-keyframes", action="store_true")
    args = ap.parse_args()

    if not shutil.which("ffmpeg") and not args.preview_keyframes:
        raise RuntimeError("ffmpeg is required for MP4 encoding")

    n_list = [128, 256] if args.n_agents == "both" else [int(args.n_agents)]
    themes = ["white", "dark"] if args.theme == "both" else [args.theme]
    if args.aspect == "all":
        aspects = ["16x9", "9x16", "1x1"]
    elif args.aspect == "both":
        aspects = ["16x9", "9x16"]
    else:
        aspects = [args.aspect]

    for n_ag in n_list:
        mb = precompute_mandala_bundle(n_agents=n_ag)
        for tm in themes:
            for asp in aspects:
                render_mandala_suite(
                    asp, mb, args.out_dir, theme_mode=tm,
                    duration_s=args.duration, fps=args.fps,
                    preview_only=args.preview_keyframes, clean=args.clean, res=args.res,
                )


if __name__ == "__main__":
    main()
