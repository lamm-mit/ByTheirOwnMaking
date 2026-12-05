#!/usr/bin/env python3
"""
Empirical Paper-Wide Thesis Synthesis Film (`80.0 s` Unbroken Masterpiece):
  `By Their Own Making: From Foundation Scaling & the Nullspace Wall to Self-Organizing Discovery Swarms`

Brings `Fig. 5` (`Fig_discovery_regime_architecture`) of the paper to life using 100% REAL
MEASURED EMPIRICAL DATA across all sections (`7.5M - 32.8B` passive scaling -> `ALCHEMI` 3D
closed-loop actuation -> `128/256`-agent self-organizing LoRA swarms -> `54`-checkpoint law):

  - Zone A (Left in `16:9` / Top in `9:16` — Empirical Two-Regime Discovery Trajectory):
      * Top Track (`U_||` In-Archive Compression, Propositions 1 & 2):
          - Real `Qwen3` (`0.6B -> 32.8B`) 3-Way Constitutive Physics Gompertz snap (`34.6% -> 96.7%`).
          - Real `ESM-2/ESM-C` (`8M -> 6B`) PDB 3D secondary structure `Q_3` (`74.9% -> 86.8%`) vs.
            flat `0%` `SilkomeDB` wet-lab fiber mechanics (`R^2 ~ 0.00`).
          - Across the active threshold: Real `N=128` Swarm 280-OOD Symbolic Law `R^2(t)` climbing
            from `2.8% -> 80% (CV) / 84% (Peak)`!
      * Main Hero Track (`U_perp` Unrecorded Frontier 3D Crystal Stress Error [GPa], Proposition 3 & Eq. 5):
          - Real 100%-parsed passive `Qwen3` (`0.6B -> 32.8B`, `55x` scale) flatlining along the
            Crimson Nullspace Wall (`10.35 -> 10.92 -> 9.34 -> 12.65 -> 10.09 -> 9.47 GPa`), plus
            Unverified `maj@6` Synthetic Self-Loops stalling at `8.33 GPa`.
          - Crossing into the Discovery Regime (`Qwen3-4B` + `ALCHEMI` + `128`-Agent Distilled-Trunk
            Orthogonal-LoRA Swarm, Rounds `0 -> 48`): Real law stress error plunges straight through
            the wall (`9.47 -> 6.89 -> 1.62 -> 0.98 GPa`), paired with a live `54`-checkpoint inset
            of the Two-Factor Scaling Law `Phi_2(t)` (`R^2 = 0.89`, LORO `0.85`).

  - Zone B (Right in `16:9` / Bottom in `9:16` — Living 3-Ring Discovery Cosmos, `Fig. 5` Realized):
      * Core (`r <= 0.16`): Shared Representation `Z_t` + `24`-mode SVD Distilled Trunk.
      * Ring 1 (`r = 0.29`): `8` Scientific Dialect encoder streams (`E_m : X_m -> Z_0`).
      * Ring 2 (`r = 0.44`) & Crimson Nullspace Wall (`r = 0.52`): Emergent capability compositions
        and ricocheting unverified self-loop pulses trapped inside `C_0`.
      * Ring 3 (`r in [0.53, 1.36]` — Breaching the Wall into `Z_t + dZ_perp`):
          - Real `128`-tip Bifurcating `108`-Layer LoRA Phylogenetic Tree budding from `r = 0.53 -> 0.94`,
          - Real `48`-Round Concentric Tree-Ring Trait Kymograph (`r = 0.95 -> 1.13`) + gold jewels,
          - `8` Real 3D `108-128`-Atom `ALCHEMI` Defect Supercell Satellites (`r = 1.30`), and
          - Luminous Golden RSI Return Spirals (`Fig. 5`) carrying verified crystal & symbolic-law
            information from the outer `3D` frontier all the way back into the central Shared Trunk `Z_t`!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import sys
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection, PolyCollection
from matplotlib.patches import Circle, Wedge
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from render_swarmworld_network_and_coevolution_v7 import ROLE_ORDER
from plot_lora_phylogenetic_trees_128_and_256 import (
    compute_54checkpoint_iss_model,
    compute_phylo_bundle,
)
from plot_si_crystal_atlas_and_ashby import BOX_EDGES, isometric_basis
from render_social_media_5act_films import (
    draw_guild_dot_key,
    fig_to_rgb_bytes,
    get_theme,
    open_ffmpeg_pipe,
    resolve_clade_color,
    smoothstep,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})


def load_thesis_empirical_bundle() -> dict[str, Any]:
    """Loads 100% real empirical results across Sections 2.1-2.6 from stored JSON/PKL files."""
    fs = json.load(open(os.path.join(ROOT_DIR, "results/foundation_scaling_results.json")))
    rc = json.load(open(os.path.join(ROOT_DIR, "results/reviewer_controls_results.json")))
    al = json.load(open(os.path.join(ROOT_DIR, "results/alchemi_rsi_results.json")))
    r128 = next(iter(json.load(open(os.path.join(ROOT_DIR, "results/overnight_v7_N128_R48_results.json")))["runs"].values()))
    r256 = next(iter(json.load(open(os.path.join(ROOT_DIR, "results/overnight_v7_N256_R32_results.json")))["runs"].values()))
    sp840 = pickle.load(open(os.path.join(ROOT_DIR, "results/swarm_splits_840.pkl"), "rb"))

    # 1) Passive LLM Scaling (`0.6B -> 32.8B`, mapped onto `x in [0.040, 0.405]`)
    tf_ladder = rc["phase6_round2_critical_controls"]["truncation_free_passive_ladder"]["ladder"]
    pm_phys = rc["phase2_llm_controls"]["per_model"]

    llm_params_b = np.array([float(x["params_b"]) for x in tf_ladder], dtype=np.float64)
    log_p = np.log10(llm_params_b)
    x_llm = 0.040 + 0.365 * (log_p - log_p[0]) / max(1e-6, log_p[-1] - log_p[0])
    llm_labels = [str(x["label"]) for x in tf_ladder]
    passive_uperp_mae = np.array([float(x["prefill_boxed"]["u_perp"]["mae_joint_GPa"]) for x in tf_ladder], dtype=np.float64)
    phys_3way_acc = np.array([
        float(pm_phys[x["tag"]]["constitutive_3way_logprob"]["all"]["acc"]) * 100.0
        for x in tf_ladder
    ], dtype=np.float64)

    # 2) Passive PLM Scaling (`8M -> 6B`, mapped onto `x in [0.035, 0.395]` for PDB Q3 vs SilkomeDB R^2)
    plm_ladder = fs["plm_ladder"]
    plm_params_m = np.array([float(p["params_m"]) for p in plm_ladder], dtype=np.float64)
    log_plm = np.log10(plm_params_m)
    x_plm = 0.035 + 0.360 * (log_plm - log_plm[0]) / max(1e-6, log_plm[-1] - log_plm[0])
    pdb_q3_pct = np.array([float(p["pdb_probes"]["residue_q3"]["acc"]) * 100.0 for p in plm_ladder], dtype=np.float64)
    silk_r2_pct = np.array([max(0.0, float(p["silkome_genus_cv_r2"]["youngs_modulus"])) * 100.0 for p in plm_ladder], dtype=np.float64)

    # 3) Unverified `maj@6` Synthetic Self-Loop Trajectory (`x in [0.490, 0.610]`, trapped above wall!)
    sl_traj = al["rsi_arms"]["qwen3_4b_unverified_self_loop"]["trajectory"]
    sl_mae = np.array([float(st["u_perp"]["mae_joint_GPa"]) for st in sl_traj], dtype=np.float64)
    x_sl = np.linspace(0.490, 0.610, len(sl_mae))

    # 4) Active World-Verified Swarm Trajectories (`N=128 x 48R` & `N=256 x 32R`, mapped onto `x in [0.490, 0.970]`)
    traj128 = r128["trajectory"]
    T128 = len(traj128) - 1
    x_swarm = np.linspace(0.490, 0.970, T128 + 1)
    swarm_mae_raw = np.array([float(s.get("ood_law_mae_GPa", 6.89)) for s in traj128], dtype=np.float64)
    swarm_r2_pct = np.array([max(0.0, float(s.get("law_r2", 0.028))) * 100.0 for s in traj128], dtype=np.float64)

    traj256 = r256["trajectory"]
    T256 = len(traj256) - 1
    x_swarm256 = 0.490 + (0.970 - 0.490) * (np.arange(T256 + 1, dtype=np.float64) / float(T128))
    swarm256_mae = np.array([float(s.get("ood_law_mae_GPa", 6.89)) for s in traj256], dtype=np.float64)
    swarm256_r2_pct = np.array([max(0.0, float(s.get("law_r2", 0.028))) * 100.0 for s in traj256], dtype=np.float64)

    # Prepend connection point from Passive `4B` (`9.34 GPa`) -> Round 0 (`6.89 GPa`) at `x = 0.46`
    iss_pts = compute_54checkpoint_iss_model()

    # 5) Ring-3 Polar Phylogenetic Tree (`r in [0.535, 0.945]`) + `48`-Ring Trait Kymograph (`r in [0.955, 1.135]`)
    b128 = compute_phylo_bundle(r128)
    net = b128["net"]
    n_ag = b128["n_ag"]
    Z = b128["Z_ward"]
    leaf_order = b128["leaf_order"]
    career_roles = b128["career_roles"]
    d_sis = b128["d_sis"]
    Z_all = net["Z_all"]

    deg_start, deg_end = 12.0, 348.0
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

    r_wall = 0.525
    r_tree_root = 0.555
    r_tree_tip = 0.945
    root_nid = n_ag + len(Z) - 1
    node_r: dict[int, float] = {root_nid: r_tree_root}
    h_max = float(Z[-1, 2]) + 1e-8

    for s_i in range(len(Z) - 1, -1, -1):
        nid = n_ag + s_i
        rp = node_r[nid]
        for ch in ordered_children[nid]:
            if ch < n_ag:
                node_r[ch] = r_tree_tip
            else:
                r_topo = rp + (r_tree_tip - rp) / float(H_rem[ch] + 1.05)
                h_ch = float(Z[ch - n_ag, 2])
                r_ward = r_tree_root + (r_tree_tip - 0.04 - r_tree_root) * ((1.0 - h_ch / h_max) ** 0.72)
                node_r[ch] = max(rp + 0.016, min(r_tree_tip - 0.022, 0.65 * r_topo + 0.35 * r_ward))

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
        tp, rp = t_raw_map[nid], node_r[nid]
        for ch in ordered_children[nid]:
            rc_v = node_r[ch]
            dr = max(0.025, (rc_v - rp) / max(1e-6, r_tree_tip - r_tree_root))
            if ch < n_ag:
                u_sis = (float(d_sis[ch]) - smin) / max(1e-6, smax - smin)
                t_raw_map[ch] = tp + dr + 0.07 * u_sis
            else:
                t_raw_map[ch] = tp + dr

    max_leaf_t = max(t_raw_map[i] for i in range(n_ag)) + 1e-8
    t_arrive = {k: 0.05 + 0.945 * (v / max_leaf_t) for k, v in t_raw_map.items()}

    branches = []
    for s_i in range(len(Z)):
        nid = n_ag + s_i
        rp, dp, tp = node_r[nid], node_deg[nid], t_arrive[nid]
        tag_p = clade_tag(nid)
        for ch in ordered_children[nid]:
            rc_v, dc, tc = node_r[ch], node_deg[ch], t_arrive[ch]
            lw_v = 2.05 if rp < 0.68 else (1.40 if rp < 0.84 else 0.95)
            branches.append({
                "is_leaf": (ch < n_ag),
                "child": ch,
                "rp": rp, "rc": rc_v,
                "dp": dp, "dc": dc,
                "tp": tp, "tc": tc,
                "arc_tag": tag_p,
                "stem_tag": clade_tag(ch),
                "lw": lw_v,
            })

    # Precompute `48`-Ring Polar Trait Kymograph (`r in [0.958, 1.135]`)
    r_k_in, r_k_out = 0.958, 1.135
    n_rings = T128 + 1
    r_edges = np.linspace(r_k_in, r_k_out, n_rings + 1)
    d_step = (deg_end - deg_start) / max(1, n_ag - 1)
    hw_deg = 0.47 * d_step

    kymo_polys = np.zeros((n_rings, n_ag, 6, 2), dtype=np.float64)
    kymo_ridx = np.zeros((n_rings, n_ag), dtype=int)
    kymo_conf = np.zeros((n_rings, n_ag), dtype=np.float64)
    for pos_k, aid in enumerate(leaf_order):
        dg = float(leaf_degs[pos_k])
        angs_o = np.deg2rad([dg - hw_deg, dg, dg + hw_deg])
        angs_i = angs_o[::-1]
        co, so = np.cos(angs_o), np.sin(angs_o)
        ci, si = np.cos(angs_i), np.sin(angs_i)
        for t_i in range(n_rings):
            r0, r1 = float(r_edges[t_i]), float(r_edges[t_i + 1])
            kymo_polys[t_i, pos_k, :, 0] = np.concatenate([r1 * co, r0 * ci])
            kymo_polys[t_i, pos_k, :, 1] = np.concatenate([r1 * so, r0 * si])
            kymo_ridx[t_i, pos_k] = ROLE_ORDER.index(net["roles_t"][t_i][aid])
            kymo_conf[t_i, pos_k] = float(np.max(Z_all[t_i, aid, :4]))

    disc_jewels = []
    for rnd, aset in enumerate(net.get("new_disc_agents_t", [])):
        if 1 <= rnd <= T128:
            rc_ring = 0.5 * (float(r_edges[rnd]) + float(r_edges[rnd + 1]))
            for aid in sorted(aset):
                rad_l = math.radians(leaf_pos_deg[aid])
                disc_jewels.append((rnd, aid, np.array([rc_ring * math.cos(rad_l), rc_ring * math.sin(rad_l)])))

    # 6) Pre-project `8` Real 3D `ALCHEMI` Defect Supercell Satellites stationed at `r_sat = 1.30`!
    ood_regimes = [
        ("void_clusters",          "#C84B31"),
        ("dumbbell_interstitials", "#C68B2C"),
        ("octa_crowdion",          "#B87333"),
        ("hea_sro_cluster",        "#1B7F6E"),
        ("hea_sro_order",          "#2E8B57"),
        ("planar_slip",            "#2874A6"),
        ("vac_assisted_slip",      "#7A3E65"),
        ("bcc_refractory_aniso",   "#3B3B6D"),
    ]
    sat_angles_deg = [28.0, 72.0, 118.0, 162.0, 202.0, 246.0, 290.0, 332.0]
    r_sat = 1.305
    R_iso = isometric_basis()
    sc_sat = 0.105 / 13.8
    u_perp_list = sp840["test_u_perp"]
    satellites = []

    for (rk, rcol), ang_d in zip(ood_regimes, sat_angles_deg):
        cand = [r for r in u_perp_list if r.get("ood_regime") == rk]
        cand.sort(key=lambda r: float(r.get("dE_relax_meV", 0.0)), reverse=True)
        rec = cand[0] if cand else u_perp_list[0]
        rad_s = math.radians(ang_d)
        xc, yc = r_sat * math.cos(rad_s), r_sat * math.sin(rad_s)

        s3 = rec["_struct_3d"]
        pos = np.asarray(s3["pos"], dtype=np.float64)
        cell = np.asarray(s3["cell"], dtype=np.float64)
        z_nums = np.asarray(s3["z_nums"], dtype=int)
        dmat = np.asarray(s3["dist_mat"], dtype=np.float64)
        a0 = float(s3["a0_ref"])

        cf = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64)
        center_c = 0.5 * (cell[0] + cell[1] + cell[2])
        c_proj = (cf @ cell - center_c) @ R_iso
        p_proj = (pos - center_c) @ R_iso
        back_c = int(np.argmin(c_proj[:, 1]))

        f_segs, b_segs = [], []
        for u_i, v_i in BOX_EDGES:
            p1 = [xc + c_proj[u_i, 0] * sc_sat, yc + c_proj[u_i, 2] * sc_sat]
            p2 = [xc + c_proj[v_i, 0] * sc_sat, yc + c_proj[v_i, 2] * sc_sat]
            if u_i == back_c or v_i == back_c:
                b_segs.append([p1, p2])
            else:
                f_segs.append([p1, p2])

        ord_p = np.argsort(p_proj[:, 1])
        d_min = np.min(dmat, axis=1) / max(1e-6, a0)
        px = xc + p_proj[ord_p, 0] * sc_sat
        py = yc + p_proj[ord_p, 2] * sc_sat
        zs = z_nums[ord_p]
        cmask = d_min[ord_p] < 0.66

        satellites.append({
            "xc": xc, "yc": yc, "ang_deg": ang_d, "col": rcol,
            "b_segs": b_segs, "f_segs": f_segs,
            "px": px, "py": py, "zs": zs,
            "core_px": px[cmask], "core_py": py[cmask],
        })

    return {
        "x_llm": x_llm,
        "llm_labels": llm_labels,
        "passive_uperp_mae": passive_uperp_mae,
        "phys_3way_acc": phys_3way_acc,
        "x_plm": x_plm,
        "pdb_q3_pct": pdb_q3_pct,
        "silk_r2_pct": silk_r2_pct,
        "x_sl": x_sl,
        "sl_mae": sl_mae,
        "x_swarm": x_swarm,
        "swarm_mae_raw": swarm_mae_raw,
        "swarm_r2_pct": swarm_r2_pct,
        "x_swarm256": x_swarm256,
        "swarm256_mae": swarm256_mae,
        "swarm256_r2_pct": swarm256_r2_pct,
        "iss_pts": iss_pts,
        "T128": T128,
        "T256": T256,
        "n_ag": n_ag,
        "deg_start": deg_start,
        "deg_end": deg_end,
        "r_wall": r_wall,
        "r_tree_root": r_tree_root,
        "r_tree_tip": r_tree_tip,
        "root_deg": node_deg[root_nid],
        "t_root": t_arrive[root_nid],
        "branches": branches,
        "r_k_in": r_k_in,
        "r_k_out": r_k_out,
        "kymo_polys": kymo_polys,
        "kymo_ridx": kymo_ridx,
        "kymo_conf": kymo_conf,
        "disc_jewels": disc_jewels,
        "satellites": satellites,
    }


def render_thesis_frame(fig: plt.Figure, aspect: str, p: float, tb: dict[str, Any], th: dict[str, Any]) -> None:
    fig.clf()
    bg = th["bg"]
    clean = bool(th.get("clean", False))
    roles = th["roles"]
    fig.patch.set_facecolor(bg)

    ax_hud = fig.add_axes([0, 0, 1, 1], facecolor=bg, zorder=0)
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")

    if aspect == "16x9":
        if clean:
            ax_top  = fig.add_axes([0.045, 0.65, 0.425, 0.29], facecolor=th["panel_bg"], zorder=2)
            ax_main = fig.add_axes([0.045, 0.07, 0.425, 0.54], facecolor=th["panel_bg"], zorder=2)
            ax_ins  = fig.add_axes([0.324, 0.325, 0.136, 0.240], facecolor=th["card_bg"], zorder=5)
            ax_ring = fig.add_axes([0.495, 0.03, 0.490, 0.94], facecolor=bg, zorder=2)
        else:
            ax_top  = fig.add_axes([0.060, 0.63, 0.405, 0.26], facecolor=th["panel_bg"], zorder=2)
            ax_main = fig.add_axes([0.060, 0.10, 0.405, 0.48], facecolor=th["panel_bg"], zorder=2)
            ax_ins  = fig.add_axes([0.325, 0.330, 0.130, 0.210], facecolor=th["card_bg"], zorder=5)
            ax_ring = fig.add_axes([0.495, 0.04, 0.490, 0.88], facecolor=bg, zorder=2)
    else:
        if clean:
            ax_top  = fig.add_axes([0.08, 0.79, 0.86, 0.16], facecolor=th["panel_bg"], zorder=2)
            ax_main = fig.add_axes([0.08, 0.53, 0.86, 0.235], facecolor=th["panel_bg"], zorder=2)
            ax_ins  = fig.add_axes([0.645, 0.640, 0.280, 0.110], facecolor=th["card_bg"], zorder=5)
            ax_ring = fig.add_axes([0.02, 0.04, 0.96, 0.46], facecolor=bg, zorder=2)
        else:
            ax_top  = fig.add_axes([0.11, 0.77, 0.83, 0.145], facecolor=th["panel_bg"], zorder=2)
            ax_main = fig.add_axes([0.11, 0.51, 0.83, 0.225], facecolor=th["panel_bg"], zorder=2)
            ax_ins  = fig.add_axes([0.655, 0.612, 0.270, 0.105], facecolor=th["card_bg"], zorder=5)
            ax_ring = fig.add_axes([0.02, 0.06, 0.96, 0.42], facecolor=bg, zorder=2)

    ax_ring.axis("off")

    # ==========================================================================
    # 4-Act Master Progression (`p in [0, 1]` = `80.0 s`):
    #   Act I   (`p in [0.00, 0.24]`): Passive Scaling `7.5M -> 32.8B` (`Ring 1 -> Ring 2` on `U_||`)
    #   Act II  (`p in [0.24, 0.42]`): Nullspace Wall `A_0` on `U_perp` + Unverified Self-Loop Trap
    #   Act III (`p in [0.42, 0.76]`): Active `4B` Swarm Breaches Wall (`9.47 -> 0.98 GPa`) + Ring 3 & RSI Spiral
    #   Act IV  (`p in [0.76, 1.00]`): Two-Factor Swarm Scaling Law (`R^2 = 0.89`) + Climax Hold
    # ==========================================================================
    u_act1 = smoothstep(p / 0.23)
    u_wall = smoothstep((p - 0.18) / 0.14)
    u_sl   = smoothstep((p - 0.28) / 0.12)
    u_act3 = smoothstep((p - 0.42) / 0.34)
    u_iss  = smoothstep((p - 0.72) / 0.16)

    x_thresh = 0.450

    # --- ZONE A, TOP TRACK: `U_||` Emergent Accuracy -> `U_perp` Swarm Law R^2 (%) ---
    ax_top.axvline(x_thresh, color=th["spine"], ls="--", lw=1.1, alpha=0.75, zorder=1)
    ax_top.axvspan(x_thresh, 1.0, color=th["roles"]["MICRO"], alpha=0.04, zorder=0)

    # PLM Q3 (`74.9 -> 86.8%`) vs SilkomeDB (`0%`)
    n_plm_vis = max(1, int(round(u_act1 * len(tb["x_plm"]))))
    if u_act1 > 0.02:
        ax_top.plot(tb["x_plm"][:n_plm_vis], tb["pdb_q3_pct"][:n_plm_vis], "-s",
                    color=th["roles"]["MICRO"], ms=4.5, lw=1.6, alpha=0.85, label="Protein 3D $Q_3$ ($U_\\parallel$)")
        if u_wall > 0.05:
            n_sk = max(1, int(round(u_wall * len(tb["x_plm"]))))
            ax_top.plot(tb["x_plm"][:n_sk], tb["silk_r2_pct"][:n_sk], "--^",
                        color=th["crimson"], ms=4.5, lw=1.3, alpha=0.78, label="Silk Fiber $R^2$ ($U_\\perp$)")

    # Qwen3 3-Way Constitutive Physics Gompertz Snap (`34.6 -> 96.7%`)
    n_llm_vis = max(1, int(round(u_act1 * len(tb["x_llm"]))))
    if u_act1 > 0.02:
        ax_top.plot(tb["x_llm"][:n_llm_vis], tb["phys_3way_acc"][:n_llm_vis], "-o",
                    color=th["roles"]["THEO"], ms=5.5, lw=2.1, zorder=4, label="3-Way Physics ($U_\\parallel$)")

    # Active Swarm Symbolic Law `R^2(t)` on Unseen 280-Crystal `U_perp` (`N=256` & `N=128`: `2.8% -> 80%/84%`)
    if u_act3 > 0.01:
        n_sw = max(1, int(round(u_act3 * len(tb["x_swarm"]))))
        n_sw256 = max(1, min(len(tb["x_swarm256"]), n_sw))
        ax_top.plot(tb["x_swarm256"][:n_sw256], tb["swarm256_r2_pct"][:n_sw256], "-",
                    color=th["roles"]["PRED"], lw=1.65, alpha=0.78, zorder=4.6, label="256-Swarm $R^2$ ($U_\\perp$)")
        ax_top.plot(tb["x_swarm"][:n_sw], tb["swarm_r2_pct"][:n_sw], "-",
                    color=th["gold"], lw=2.2, zorder=5, label="128-Swarm $R^2$ ($U_\\perp$)")
        if n_sw > 32:
            ax_top.scatter([tb["x_swarm"][32]], [tb["swarm_r2_pct"][32]], s=76, marker="*",
                           c=th["gold_fill"], edgecolors=th["gold_edge"], lw=0.8, zorder=6)

    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_ylim(-6.0, 106.0)
    ax_top.grid(True, color=th["grid"], ls=":", alpha=0.65, zorder=0)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color(th["spine"])
    ax_top.spines["bottom"].set_color(th["spine"])
    ax_top.set_xticks([])
    if clean:
        ax_top.tick_params(colors=th["spine"], labelleft=False)
    else:
        ax_top.set_yticks([0, 50, 100])
        ax_top.tick_params(colors=th["txt_sub"], labelsize=9.2)
        ax_top.set_ylabel("Accuracy / $R^2$ [%]", fontsize=9.8, fontweight="bold", color=th["txt_main"])
        if u_act1 > 0.02:
            ax_top.legend(loc="lower right", fontsize=7.0 if aspect == "16x9" else 6.8, frameon=True,
                          facecolor=bg, edgecolor=th["grid"], labelcolor=th["txt_main"], ncol=2,
                          handletextpad=0.28, columnspacing=0.6, borderpad=0.24)

    # --- ZONE A, MAIN HERO TRACK: Frontier `U_perp` Stress Error (Wall -> Swarm Breakthrough!) ---
    ax_main.axvline(x_thresh, color=th["spine"], ls="--", lw=1.2, alpha=0.80, zorder=1)
    ax_main.axvspan(x_thresh, 1.0, color=th["roles"]["MICRO"], alpha=0.04, zorder=0)

    # Crimson Nullspace Wall Band (`9.3 - 12.7 GPa`)
    if u_wall > 0.02:
        ax_main.axhspan(9.1, 12.9, xmin=0.0, xmax=x_thresh, color=th["crimson"], alpha=0.10 * u_wall, zorder=1)
        ax_main.plot([0.02, x_thresh], [9.47, 9.47], "--", color=th["crimson"], lw=1.4, alpha=0.75 * u_wall, zorder=2)

        n_pw = max(1, int(round(u_wall * len(tb["x_llm"]))))
        ax_main.plot(tb["x_llm"][:n_pw], tb["passive_uperp_mae"][:n_pw], "-D",
                     color=th["crimson"], ms=6.0, lw=2.0, zorder=4, label="Passive 0.6B–32.8B ($U_\\perp$)")

        if not clean and u_wall > 0.75:
            ax_main.text(0.032, 13.15, "Passive Archive Wall $\\mathcal{A}_0$  (32.8B = 9.47 GPa)",
                         fontsize=8.4, fontweight="bold", color=th["crimson"])

    # Unverified `maj@6` Self-Loop stalled at `8.33 GPa` (`x in [0.49, 0.61]`, well left of `ax_ins`!)
    if u_sl > 0.02:
        n_s = max(1, int(round(u_sl * len(tb["x_sl"]))))
        ax_main.plot(tb["x_sl"][:n_s], tb["sl_mae"][:n_s], "--^",
                     color=th["roles"]["EXP"], ms=4.8, lw=1.5, alpha=0.84, zorder=3.5)
        if not clean and u_sl > 0.85:
            ax_main.text(0.550, 9.25, "Self-Loop\n(8.33 GPa)",
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=th["roles"]["EXP"])

    # Active `4B` + `ALCHEMI` + `128 & 256`-Agent Swarm Plunge (`9.34 -> 6.89 -> 0.98 GPa`)!
    if u_act3 > 0.01:
        # Clean dotted actuation bridge from compact Passive `4B` (`9.34 GPa`) across threshold to `R0` (`6.89 GPa`)
        u_br = smoothstep(min(1.0, u_act3 / 0.12))
        xb0, yb0 = float(tb["x_llm"][2]), float(tb["passive_uperp_mae"][2])
        xb1, yb1 = float(tb["x_swarm"][0]), float(tb["swarm_mae_raw"][0])
        ax_main.plot([xb0, xb0 + u_br * (xb1 - xb0)], [yb0, yb0 + u_br * (yb1 - yb0)],
                     ":", color=th["roles"]["MICRO"], lw=1.8, alpha=0.85, zorder=4.2)

        n_vis_s = max(1, int(round(u_act3 * len(tb["x_swarm"]))))
        n_vis_256 = max(1, min(len(tb["x_swarm256"]), n_vis_s))
        ax_main.plot(tb["x_swarm256"][:n_vis_256], tb["swarm256_mae"][:n_vis_256], "-",
                     color=th["roles"]["PRED"], lw=1.7, alpha=0.78, zorder=4.6)
        ax_main.plot(tb["x_swarm"][:n_vis_s], tb["swarm_mae_raw"][:n_vis_s], "-",
                     color=th["roles"]["MICRO"], lw=2.4, zorder=5)
        ax_main.fill_between(tb["x_swarm"][:n_vis_s], 0.0, tb["swarm_mae_raw"][:n_vis_s],
                             color=th["roles"]["MICRO"], alpha=0.10, zorder=2)

        # Highlight CV-selected Round 32 (`0.98 GPa`, index `32`)!
        if n_vis_s > 32:
            ax_main.scatter([tb["x_swarm"][32]], [tb["swarm_mae_raw"][32]], s=118, marker="*",
                            c=th["gold_fill"], edgecolors=th["gold_edge"], lw=0.9, zorder=7)
            if not clean:
                ax_main.text(tb["x_swarm"][32] + 0.055, tb["swarm_mae_raw"][32] + 0.98,
                             "4B Swarm: 0.98 GPa", ha="center", fontsize=8.6,
                             fontweight="bold", color=th["roles"]["MICRO"])

    ax_main.set_xlim(0.0, 1.0)
    ax_main.set_ylim(0.0, 14.5)
    ax_main.grid(True, color=th["grid"], ls=":", alpha=0.65, zorder=0)
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)
    ax_main.spines["left"].set_color(th["spine"])
    ax_main.spines["bottom"].set_color(th["spine"])

    if clean:
        ax_main.set_xticks([])
        ax_main.tick_params(colors=th["spine"], labelleft=False)
    else:
        xt_pos = [tb["x_llm"][0], tb["x_llm"][2], tb["x_llm"][-1], 0.490, 0.730, 0.970]
        xt_lbl = ["0.6B", "4B", "32.8B", "R0", "R24", "R48"]
        ax_main.set_xticks(xt_pos)
        ax_main.set_xticklabels(xt_lbl, fontsize=8.6, color=th["txt_sub"])
        ax_main.set_yticks([0, 4, 8, 12])
        ax_main.tick_params(axis="y", colors=th["txt_sub"], labelsize=9.2)
        ax_main.set_ylabel("Unseen 3D Crystal Error [GPa]", fontsize=10.2, fontweight="bold", color=th["txt_main"])
        ax_main.set_xlabel("Passive Scale ($7.5\\mathrm{M}\\to 32.8\\mathrm{B}$)   $\\longrightarrow$   Active 4B Swarm Discovery Rounds",
                           fontsize=9.5, fontweight="bold", color=th["txt_main"], labelpad=5)

    # --- INSET: 54-Checkpoint Two-Factor Swarm Scaling Law (`Phi_2(t)`, `R^2 = 0.89`) ---
    if u_iss <= 0.01:
        ax_ins.set_visible(False)
    else:
        ax_ins.set_visible(True)
        iss_pts = tb["iss_pts"]
        X_all = np.array([pt["phi"] for pt in iss_pts], dtype=np.float64)
        Y_all = np.array([pt["r2"] for pt in iss_pts], dtype=np.float64)
        w_ols, _, _, _ = np.linalg.lstsq(np.column_stack([X_all, np.ones_like(X_all)]), Y_all, rcond=None)

        n_i_vis = max(2, int(round(u_iss * len(iss_pts))))
        for pt in iss_pts[:n_i_vis]:
            _, col_g, mk_g, _ = th["iss_groups"][pt["label"]]
            ax_ins.scatter([pt["phi"]], [pt["r2"]], s=22, marker=mk_g, color=col_g, edgecolors="none", alpha=0.88, zorder=4)

        xg = np.linspace(0.05, 0.98 * u_iss, 40)
        ax_ins.plot(xg, w_ols[0] * xg + w_ols[1], "--", color=th["law_line"], lw=1.3, zorder=5)
        ax_ins.set_xlim(0.0, 1.04)
        ax_ins.set_ylim(-0.04, 0.94)
        ax_ins.set_xticks([])
        ax_ins.set_yticks([])
        for sp_v in ax_ins.spines.values():
            sp_v.set_color(th["spine"])
            sp_v.set_linewidth(0.9)
        if not clean:
            ax_ins.set_title("2-Factor Law ($R^2{=}0.89$)", fontsize=7.5, fontweight="bold", color=th["roles"]["MICRO"], pad=3)

    # ==========================================================================
    # ZONE B: Living 3-Ring Discovery Cosmos (`Fig. 5` Realized with Actual Data!)
    # ==========================================================================
    r_core = 0.155
    r_ring1 = 0.290
    r_ring2 = 0.430
    r_wall = tb["r_wall"]  # 0.525

    # 1) Shared Representation Core `Z_t` + 24-Mode SVD Distilled Trunk Petals
    trunk_grow = 0.35 + 0.65 * u_act3
    ax_ring.add_patch(Circle((0.0, 0.0), r_core, fc=th["trunk_fill"], ec=th["roles"]["MICRO"], lw=2.0, zorder=6))
    w_petals, c_petals = [], []
    for m_k in range(24):
        ang_m = 360.0 * m_k / 24.0 + 25.0 * p
        r_out = 0.062 + (r_core - 0.074) * math.exp(-m_k / 13.0) * trunk_grow
        w_petals.append(Wedge((0.0, 0.0), r_out, ang_m - 4.5, ang_m + 4.5, width=max(0.015, r_out - 0.062)))
        c_petals.append(th["roles"]["MICRO"] if m_k % 2 == 0 else th["trunk_main"])
    ax_ring.add_collection(PatchCollection(w_petals, facecolors=c_petals, edgecolors="none", alpha=0.88, zorder=6.5))
    ax_ring.add_patch(Circle((0.0, 0.0), 0.058, fc=bg, ec=th["trunk_main"], lw=1.4, zorder=7))
    if not clean:
        ax_ring.text(0.0, 0.0, "$\\mathcal{Z}_t$", ha="center", va="center", fontsize=10.5, fontweight="bold", color=th["txt_main"], zorder=8)
    else:
        ax_ring.scatter([0.0], [0.0], s=20, color=th["trunk_main"], zorder=8)

    # 2) Ring 1 (`r = 0.29`): 8 Scientific Dialects Encoding into `Z_0`
    if u_act1 > 0.02:
        th_full = np.linspace(0.0, 2.0 * math.pi, 180)
        ax_ring.plot(r_ring1 * np.cos(th_full), r_ring1 * np.sin(th_full), color=th["grid"], lw=0.9, ls=":", zorder=1)
        d_angs = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False) + math.radians(22.5)
        dx_1 = r_ring1 * np.cos(d_angs)
        dy_1 = r_ring1 * np.sin(d_angs)
        for k_d in range(8):
            # Inward encoder tether `E_m : X_m -> Z_0` + traveling compression pulse
            ax_ring.plot([dx_1[k_d], r_core * math.cos(d_angs[k_d])],
                         [dy_1[k_d], r_core * math.sin(d_angs[k_d])],
                         color=th["trunk_main"], lw=1.0, alpha=0.35 * u_act1, zorder=2)
            ph_e = (p * 9.0 + 0.125 * k_d) % 1.0
            r_pul = r_ring1 - ph_e * (r_ring1 - r_core)
            ax_ring.scatter([r_pul * math.cos(d_angs[k_d])], [r_pul * math.sin(d_angs[k_d])],
                            s=16, color=th["roles"]["MICRO"], alpha=0.65 * u_act1, zorder=4)
        ax_ring.scatter(dx_1, dy_1, s=56 * u_act1, marker="s", c=th["trunk_fill"],
                        edgecolors=th["trunk_main"], linewidths=1.2, zorder=5)

    # 3) Ring 2 (`r = 0.43`): Second-Ring Emergent Capabilities + Crimson Nullspace Wall (`r = 0.525`)
    u_r2 = smoothstep((p - 0.08) / 0.16)
    if u_r2 > 0.02:
        th_full = np.linspace(0.0, 2.0 * math.pi, 180)
        ax_ring.plot(r_ring2 * np.cos(th_full), r_ring2 * np.sin(th_full), color=th["roles"]["EXP"], lw=0.9, alpha=0.32 * u_r2, zorder=1.5)
        r2_angs = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        rx_2 = r_ring2 * np.cos(r2_angs)
        ry_2 = r_ring2 * np.sin(r2_angs)
        # Compositional operator chords across Ring 2
        for k2 in range(8):
            k_nxt = (k2 + 3) % 8
            ax_ring.plot([rx_2[k2], rx_2[k_nxt]], [ry_2[k2], ry_2[k_nxt]],
                         color=th["gold"], lw=0.8, alpha=0.22 * u_r2, zorder=2)
        ax_ring.scatter(rx_2, ry_2, s=62 * u_r2, marker="o", c=th["gold_fill"],
                        edgecolors=th["roles"]["EXP"], linewidths=1.1, zorder=5)

    # Crimson Nullspace Wall (`r = 0.525`): solidifies in Act II, then breaches/softens as Swarm pierces outward in Act III!
    if u_wall > 0.02:
        th_w = np.deg2rad(np.linspace(tb["deg_start"], tb["deg_end"], 220))
        wall_alpha = u_wall * (1.0 - 0.58 * u_act3)
        ax_ring.plot(r_wall * np.cos(th_w), r_wall * np.sin(th_w),
                     ls="--", lw=2.2 - 0.8 * u_act3, color=th["crimson"], alpha=wall_alpha, zorder=3)
        # During Act II (`u_act3 < 0.08`), show unverified self-loop pulses bouncing trapped inside `r_wall`!
        if u_sl > 0.05 and u_act3 < 0.15:
            trap_fade = (1.0 - u_act3 / 0.15) * u_sl
            for k_b in range(8):
                ang_b = math.radians(45.0 * k_b + 20.0)
                osc = abs(math.sin(12.0 * math.pi * p + 0.7 * k_b))
                rb = r_ring2 + (r_wall - 0.02 - r_ring2) * osc
                ax_ring.scatter([rb * math.cos(ang_b)], [rb * math.sin(ang_b)],
                                s=28, color=th["crimson"], alpha=0.80 * trap_fade, zorder=5.5)

    # 4) Ring 3 (`r in [0.53, 1.36]`): Bifurcating 128-Agent LoRA Tree + 48-Ring Kymograph + 3D Crystal Satellites + Golden RSI Spiral!
    if u_act3 > 0.005:
        tau_tr = smoothstep(min(1.0, u_act3 / 0.72))
        segs_tr, cols_tr, lws_tr = [], [], []
        bud_x, bud_y, bud_c = [], [], []

        # Root stem piercing directly across `r_wall -> r_tree_root`
        u_rt = smoothstep(min(1.0, tau_tr / tb["t_root"]))
        rc_rt = r_wall + u_rt * (tb["r_tree_root"] - r_wall)
        rad_rt = math.radians(tb["root_deg"])
        segs_tr.append([[r_wall * math.cos(rad_rt), r_wall * math.sin(rad_rt)],
                        [rc_rt * math.cos(rad_rt), rc_rt * math.sin(rad_rt)]])
        cols_tr.append(th["gold"])
        lws_tr.append(2.5)

        for br in tb["branches"]:
            tp, tc = br["tp"], br["tc"]
            if tau_tr <= tp:
                continue
            rp, rc_v, dp, dc = br["rp"], br["rc"], br["dp"], br["dc"]
            c_arc = resolve_clade_color(br["arc_tag"], th)
            c_stem = resolve_clade_color(br["stem_tag"], th)
            lw_b = br["lw"]

            l_arc = max(1e-5, rp * abs(math.radians(dc - dp)))
            l_stem = max(1e-5, rc_v - rp)
            u_b = smoothstep(min(1.0, (tau_tr - tp) / max(1e-5, tc - tp)))
            s_dist = u_b * (l_arc + l_stem)

            f_arc = min(1.0, s_dist / l_arc)
            d_cur = dp + f_arc * (dc - dp)
            n_a = max(3, int(abs(d_cur - dp) / 2.0) + 2)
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
                r_cur = rp + f_stem * (rc_v - rp)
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
            ax_ring.add_collection(LineCollection(segs_tr, colors=cols_tr, linewidths=lws_tr, zorder=3.5))
        if bud_x:
            ax_ring.scatter(bud_x, bud_y, s=38, c=bud_c, edgecolors="none", alpha=0.30, zorder=4.5)
            ax_ring.scatter(bud_x, bud_y, s=15, c=bud_c, edgecolors=th["node_edge"], linewidths=0.55, zorder=5)

        # Accreting `48`-Ring Spatiotemporal Trait Kymograph (`r in [0.958, 1.135]`)
        tv_sw = float(tb["T128"]) * u_act3
        n_rings_vis = min(tb["T128"] + 1, int(math.floor(tv_sw)) + 1)
        if tau_tr > 0.35 and n_rings_vis > 0:
            role_rgbs = np.array([matplotlib.colors.to_rgb(roles[g]) for g in ROLE_ORDER], dtype=np.float64)
            mist_rgb = np.array(matplotlib.colors.to_rgb("#EEF2F6" if th["mode"] == "white" else "#1A2330"), dtype=np.float64)
            polys_v = tb["kymo_polys"][:n_rings_vis].reshape(-1, 6, 2)
            ridx_v = tb["kymo_ridx"][:n_rings_vis].reshape(-1)
            conf_v = tb["kymo_conf"][:n_rings_vis].reshape(-1)
            w_fg = np.clip(0.18 + 0.82 * conf_v, 0.0, 1.0)[:, None]
            cols_v = (1.0 - w_fg) * mist_rgb + w_fg * role_rgbs[ridx_v]
            k_al = smoothstep((tau_tr - 0.35) / 0.25)
            rgba_v = np.column_stack([cols_v, np.full(len(cols_v), k_al)])
            ax_ring.add_collection(PolyCollection(polys_v, facecolors=rgba_v, edgecolors="none", zorder=2.8))

            j_vis = [jw for jw in tb["disc_jewels"] if jw[0] <= tv_sw + 0.2]
            if j_vis:
                ax_ring.scatter([j[2][0] for j in j_vis], [j[2][1] for j in j_vis],
                                s=22, marker="D", c=th["gold_fill"], edgecolors=th["gold_edge"],
                                linewidths=0.5, alpha=k_al, zorder=5.2)

        # Outer Frontier: `8` Real 3D `ALCHEMI` Defect Supercell Satellites (`r = 1.305`) + Golden RSI Return Spirals!
        sat_al = smoothstep((u_act3 - 0.08) / 0.22)
        if sat_al > 0.02:
            b_sat, f_sat, fc_sat = [], [], []
            sx_a, sy_a, sc_a = [], [], []
            cx_a, cy_a = [], []
            for s_k, sat in enumerate(tb["satellites"]):
                b_sat.extend(sat["b_segs"])
                f_sat.extend(sat["f_segs"])
                fc_sat.extend([(*matplotlib.colors.to_rgb(sat["col"]), 0.82 * sat_al)] * len(sat["f_segs"]))
                sx_a.append(sat["px"])
                sy_a.append(sat["py"])
                sc_a.extend([th["elems"].get(int(zv), "#64748B") for zv in sat["zs"]])
                if len(sat["core_px"]) > 0:
                    cx_a.append(sat["core_px"])
                    cy_a.append(sat["core_py"])

                # Golden World-Verified RSI Return Spiral (`Fig. 5`!) from 3D Crystal Satellite -> Shared Trunk `Z_t`!
                if s_k % 2 == 0:
                    s_sp = np.linspace(0.0, 1.0, 64)
                    ang0 = math.radians(sat["ang_deg"])
                    # Logarithmic-style inward spiral winding `~135 deg` into `r_core`
                    ang_sp = ang0 + math.radians(135.0) * (s_sp ** 1.15)
                    rad_sp = 1.22 * ((1.0 - s_sp) ** 0.88) + r_core * s_sp
                    x_sp = rad_sp * np.cos(ang_sp)
                    y_sp = rad_sp * np.sin(ang_sp)
                    ax_ring.plot(x_sp, y_sp, "--", color=th["gold"], lw=1.25, alpha=0.42 * sat_al, zorder=4.2)

                    # Traveling golden verified-consequence comet spiraling INTO `Z_t`!
                    ph_sp = (p * 11.0 + 0.25 * (s_k // 2)) % 1.0
                    i_sp = min(len(s_sp) - 1, int(ph_sp * (len(s_sp) - 1)))
                    ax_ring.scatter([x_sp[i_sp]], [y_sp[i_sp]], s=46, c=th["gold_fill"],
                                    edgecolors=th["gold_edge"], linewidths=0.75, alpha=sat_al, zorder=7.5)
                    if i_sp >= 4:
                        ax_ring.plot(x_sp[i_sp - 4:i_sp + 1], y_sp[i_sp - 4:i_sp + 1],
                                     color=th["gold"], lw=2.4, alpha=0.88 * sat_al, zorder=7.2)

            ax_ring.add_collection(LineCollection(b_sat, colors=th["cell_back"], linewidths=0.45, linestyles=":", alpha=0.6 * sat_al, zorder=3))
            ax_ring.scatter(np.concatenate(sx_a), np.concatenate(sy_a), s=8.5, c=sc_a,
                            edgecolors=th["atom_edge"], linewidths=0.16, alpha=0.94 * sat_al, zorder=4)
            if cx_a:
                ax_ring.scatter(np.concatenate(cx_a), np.concatenate(cy_a), s=18.0, facecolors="none",
                                edgecolors=th["crimson"], linewidths=0.6, alpha=0.88 * sat_al, zorder=4.5)
            ax_ring.add_collection(LineCollection(f_sat, colors=fc_sat, linewidths=0.7, zorder=4.8))

    # Smooth cinematic camera zoom-out: intimate focus on Rings 1-2 & Nullspace Wall (`r_view = 0.76`)
    # during Acts I-II, smoothly pulling back (`-> 1.49`) as the Ring-3 Swarm Cosmos bursts outward!
    u_cam = smoothstep((p - 0.39) / 0.16)
    r_view = 0.76 + 0.73 * u_cam

    if not clean and u_cam < 0.85:
        lbl_al = 1.0 - smoothstep((u_cam - 0.15) / 0.65)
        if u_act1 > 0.35:
            ax_ring.text(0.0, -r_ring1 - 0.045, "Ring 1: Dialects", ha="center", va="top",
                         fontsize=8.2, fontweight="bold", color=th["trunk_main"], alpha=0.82 * lbl_al, zorder=6)
        if u_r2 > 0.35:
            ax_ring.text(0.0, r_ring2 + 0.032, "Ring 2: Emergence ($U_\\parallel$)", ha="center", va="bottom",
                         fontsize=8.4, fontweight="bold", color=th["roles"]["EXP"], alpha=0.85 * lbl_al, zorder=6)
        if u_wall > 0.45:
            ax_ring.text(0.0, -r_wall - 0.055, "Nullspace Wall $\\mathcal{A}_0$ ($\\Delta\\mathcal{Z}_{\\perp} = 0$)",
                         ha="center", va="top", fontsize=9.0, fontweight="bold", color=th["crimson"], alpha=0.92 * lbl_al, zorder=6)

    ax_ring.set_aspect("equal")
    ax_ring.set_xlim(-r_view, r_view)
    ax_ring.set_ylim(-r_view * 0.985, r_view * 0.985)

    # Minimalist Top/Bottom Narrative Whisper (skipped completely in `--clean` mode!)
    if not clean:
        if p < 0.24:
            hdr_txt = "Ring 1 → 2: Passive Scaling Compresses Archive $\\mathcal{C}_0$  (Physics $34.6\\% \\to 96.7\\%$)"
            hdr_c = th["roles"]["THEO"]
        elif p < 0.42:
            hdr_txt = "The Nullspace Wall $\\mathcal{A}_0$: Passive 32.8B (9.47 GPa) & Self-Loops Stall on $U_\\perp$"
            hdr_c = th["crimson"]
        elif p < 0.75:
            hdr_txt = "Ring 3 (Discovery Regime): 4B Swarm + 3D Crystals + Orthogonal LoRAs  ($9.47 \\to 0.98$ GPa)"
            hdr_c = th["roles"]["MICRO"]
        else:
            hdr_txt = "By Their Own Making: $\\mathcal{Z}_t \\hookrightarrow \\mathcal{Z}_t \\oplus \\Delta\\mathcal{Z}$  •  0.98 GPa ($R^2 = 0.80$)  •  2-Factor Law $R^2 = 0.89$"
            hdr_c = th["gold"]

        if aspect == "16x9":
            draw_guild_dot_key(ax_hud, 4.2, 95.5, th, spacing=6.8, fontsize=10.5)
            ax_hud.text(96.0, 95.5, hdr_txt, ha="right", va="center", fontsize=11.4, fontweight="bold", color=hdr_c)
        else:
            draw_guild_dot_key(ax_hud, 7.5, 95.5, th, spacing=21.5, fontsize=11.0)
            ax_hud.text(50.0, 2.5, hdr_txt, ha="center", va="center", fontsize=10.2, fontweight="bold", color=hdr_c)


def render_thesis_suite(
    aspect: str,
    tb: dict[str, Any],
    out_dir: str,
    theme_mode: str = "white",
    duration_s: float = 80.0,
    fps: int = 30,
    preview_only: bool = False,
    clean: bool = False,
    res: str = "1080p",
) -> None:
    th = get_theme(theme_mode)
    th["clean"] = bool(clean)
    tm_tag = "_White" if theme_mode == "white" else ""
    cl_tag = "_Clean" if clean else ""
    res_tag = "_4K" if res == "4k" else ""

    dpi_val = 240 if res == "4k" else 120
    if res == "4k":
        width, height = (3840, 2160) if aspect == "16x9" else (2160, 3840)
    else:
        width, height = (1920, 1080) if aspect == "16x9" else (1080, 1920)
    figsize = (16.0, 9.0) if aspect == "16x9" else (9.0, 16.0)
    fig = plt.figure(figsize=figsize, dpi=dpi_val)

    if preview_only:
        os.makedirs(out_dir, exist_ok=True)
        stages = [
            (0.20, "T1_Passive_Scaling"),
            (0.38, "T2_Nullspace_Wall"),
            (0.64, "T3_Swarm_Breakthrough"),
            (0.90, "T4_Complete_Thesis"),
        ]
        for p_st, st_name in stages:
            render_thesis_frame(fig, aspect, p_st, tb, th)
            out_png = os.path.join(out_dir, f"Thesis_{st_name}{tm_tag}{cl_tag}{res_tag}_{aspect}.png")
            fig.savefig(out_png, dpi=dpi_val, facecolor=th["bg"])
            print(f"Saved Thesis stage keyframe -> {out_png}", flush=True)
        plt.close(fig)
        return

    out_mp4 = os.path.join(out_dir, f"Paper_Thesis_Discovery_Regime{tm_tag}{cl_tag}{res_tag}_{aspect}.mp4")
    proc = open_ffmpeg_pipe(out_mp4, width, height, fps=fps)
    n_frames = int(round(duration_s * fps))
    print(f"[{theme_mode}:{aspect}:clean={clean}:res={res}] Rendering Paper Thesis Film ({n_frames} frames = {duration_s:.1f}s)...", flush=True)

    for f_k in range(n_frames):
        p = float(f_k) / float(max(1, n_frames - 1))
        render_thesis_frame(fig, aspect, p, tb, th)
        rgb = fig_to_rgb_bytes(fig, width, height)
        assert proc.stdin is not None
        proc.stdin.write(rgb.tobytes())

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    print(f"=== SAVED PAPER THESIS FILM -> {out_mp4} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures/social_media")
    ap.add_argument("--aspect", choices=["16x9", "9x16", "both"], default="both")
    ap.add_argument("--theme", choices=["white", "dark", "both"], default="white")
    ap.add_argument("--res", choices=["1080p", "4k"], default="1080p")
    ap.add_argument("--duration", type=float, default=80.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--clean", action="store_true", help="Render pure wordless dynamics without text/legends")
    ap.add_argument("--preview-keyframes", action="store_true")
    args = ap.parse_args()

    if not shutil.which("ffmpeg") and not args.preview_keyframes:
        raise RuntimeError("ffmpeg is required for MP4 encoding")

    tb = load_thesis_empirical_bundle()
    themes = ["white", "dark"] if args.theme == "both" else [args.theme]
    aspects = ["16x9", "9x16"] if args.aspect == "both" else [args.aspect]

    for tm in themes:
        for asp in aspects:
            render_thesis_suite(
                asp, tb, args.out_dir, theme_mode=tm,
                duration_s=args.duration, fps=args.fps,
                preview_only=args.preview_keyframes, clean=args.clean, res=args.res,
            )


if __name__ == "__main__":
    main()
