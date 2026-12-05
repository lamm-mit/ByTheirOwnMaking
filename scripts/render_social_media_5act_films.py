#!/usr/bin/env python3
"""
Pure-Visual, Minimal-Text, Title-Free Swarm Dynamics Film Renderer (v2)
(Gallery-White & Refined Dark Editions — Classy Mineral & Metallic Swatch)

Upgrades per Prof. Buehler:
  - Act 1 (`14.0s`): SwarmWorld Multiplex Epistemic Network & Traveling Citation Comets.
  - Act 2 (`16.0s`): Live-Weaving Spatiotemporal Role Kymograph (`Fig. 13b`, with shuttle
    scanline + gold discovery sparks) paired side-by-side with Unobstructed Full-Ribbon
    `Fig. 13d` Personal LoRA Weight-Subspace Flow streaming from `(0, 0)` (`W_0 + Shared Trunk`)
    into opposing `EXP` vs. `MICRO/THEO/PRED` hemispheres.
  - Act 3 (`16.0s`): Rapid-Fire 3D Crystal Design Stream (flashing 60 real strained/defective
    3D supercells—NO slow single rotating crystal!) + Live-Stamping 72-Cell (`~8,100`-Atom)
    3D Supercell Atlas + Movie-Ready Animated Log–Log Ashby Shear Modulus–Strength Landscape
    (`638` cached supercells / `71,411` atoms, representing `2,192` -> `7,264` swarm designs)
    with a crisp Hooke (`6.89 GPa`) -> Swarm Law (`0.98 GPa`) parity inset.
  - Act 4 (`16.5s`): True Topological Branch-by-Branch Construction & Lateral Budding of the
    128-Agent LoRA Phylogenetic Tree from `W_0` (`1 -> 2 -> 4 -> ... -> 128` living bud tips
    physically dividing at every fork, blooming individual guild ring tiles on arrival, and
    igniting gold formula-author stars; `Role–Weight Imprinting r_M: 0.31 -> 0.82`).
  - Act 5 (`13.5s`): 54-Checkpoint Two-Factor Swarm Scaling Law (`R^2 = 0.89`, LORO `0.85`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
for _p in (SCRIPT_DIR, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from render_swarmworld_network_and_coevolution_v7 import ROLE_ORDER
from plot_lora_phylogenetic_trees_128_and_256 import (
    compute_54checkpoint_iss_model,
    compute_phylo_bundle,
)
from plot_si_crystal_atlas_and_ashby import (
    BOX_EDGES,
    ELEM_Z_TO_SYM,
    isometric_basis,
    load_all_cached_supercells,
    short_formula,
)
from run_multiagent_alchemi_rsi import _exec_with_timeout, compute_feature_matrix
from multiagent_alchemi_v3 import build_symbolic_design
from run_overnight_scale_depth_swarm_v7 import prune_superseded_basis_terms

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})

# 6 clean movie-level crystal regime groups (mapped from the 9 detailed SI regimes)
MOVIE_REGIME_GROUPS = [
    ("eq_ref",       "Equilibrium Lattice",   ("eq_ref",),                                 "o"),
    ("voids",        "Multi-Vacancy Voids",   ("void_clusters",),                          "o"),
    ("interstitial", "Interstitial Cores",    ("dumbbell_interstitials", "octa_crowdion"), "^"),
    ("hea",          "Quaternary HEAs",       ("hea_sro_cluster", "hea_sro_order"),        "D"),
    ("slip",         "Planar & Vac. Slip",    ("planar_slip", "vac_assisted_slip"),        "s"),
    ("bcc",          "Refractory BCC Shear",  ("bcc_refractory_aniso",),                   "P"),
]


def get_theme(mode: str = "white") -> dict[str, Any]:
    """Returns a cohesive fine-art mineral & crystallographic metallic palette."""
    if mode == "white":
        roles = {
            "EXP":   "#C84B31",  # Venetian Terracotta
            "MICRO": "#1B7F6E",  # Deep Viridian Teal
            "THEO":  "#1F567D",  # Prussian Sapphire
            "PRED":  "#7A3E65",  # Imperial Aubergine
        }
        reg_cols = {
            "eq_ref":       "#64748B",
            "voids":        "#C84B31",
            "interstitial": "#C68B2C",
            "hea":          "#1B7F6E",
            "slip":         "#2874A6",
            "bcc":          "#3B3B6D",
        }
        return {
            "mode": "white",
            "bg": "#FFFFFF",
            "panel_bg": "#FFFFFF",
            "canvas_soft": "#F8FAFC",
            "card_bg": "#F4F7FA",
            "grid": "#E5E7EB",
            "hairline": "#EEF0F3",
            "spine": "#475569",
            "txt_main": "#18202C",
            "txt_sub": "#4A5568",
            "txt_muted": "#94A3B8",
            "node_edge": "#FFFFFF",
            "hub_outer": "#18202C",
            "gold": "#C68B2C",
            "gold_fill": "#E0A63A",
            "gold_edge": "#6B460B",
            "crimson": "#B22D30",
            "trunk_main": "#1F567D",
            "trunk_alt": "#4F86A6",
            "trunk_fill": "#F1F5F8",
            "trunk_core": "#FFFFFF",
            "cross_edge_rgb": (0.45, 0.52, 0.60),
            "ancestral_stem": "#7B8794",
            "non_inv_spoke": "#CBD5E1",
            "law_line": "#18202C",
            "law_band": "#1B7F6E",
            "cell_front": "#475569",
            "cell_back": "#CBD5E1",
            "bond_rgb": (0.52, 0.58, 0.66),
            "atom_edge": "#2D3748",
            "roles": roles,
            "reg_cols": reg_cols,
            "elems": {
                13: "#7FA1B0",  # Al: Brushed Ice-Steel
                23: "#688B72",  # V:  Mineral Sage
                28: "#1B7F6E",  # Ni: Deep Verdigris Teal
                29: "#C85A3A",  # Cu: Burnished Venetian Copper
                41: "#3C6E9E",  # Nb: Dusty Cobalt
                42: "#1F3B5B",  # Mo: Prussian Indigo
                45: "#5E738B",  # Rh: Cool Pewter Slate
                46: "#9A8672",  # Pd: Warm Champagne Bronze
                47: "#AEB6BF",  # Ag: Sterling Silver
                73: "#5E4B78",  # Ta: Royal Plum-Slate
                78: "#3B4C56",  # Pt: Dark Gunmetal
                79: "#D49B35",  # Au: Antique Ochre Gold
            },
            "iss_groups": {
                "64 Siloed (No Trunk)":       (1, "#C97A63", "^", "64 Siloed (No Trunk)"),
                "128 Siloed (No Trunk)":      (1, "#A63A50", "D", "128 Siloed (No Trunk)"),
                "64 Trunk + LoRAs":           (2, "#5B85AA", "v", "64 Shared Trunk"),
                "128 Trunk + LoRAs":          (2, "#1F567D", "s", "128 Shared Trunk"),
                "128×48R Distilled + Prune":  (3, "#1B7F6E", "o", "128 Distilled + Prune"),
                "256×32R Distilled + Prune":  (3, "#C68B2C", "h", "256 Distilled + Prune"),
            },
        }
    else:
        roles = {
            "EXP":   "#D96B43",  # Warm Terracotta Ochre
            "MICRO": "#2A9D8F",  # Mineral Verdigris
            "THEO":  "#4A89B0",  # Chiaroscuro Sapphire
            "PRED":  "#9E6385",  # Muted Byzantium Plum
        }
        reg_cols = {
            "eq_ref":       "#8896A6",
            "voids":        "#D96B43",
            "interstitial": "#E0A83B",
            "hea":          "#2A9D8F",
            "slip":          "#5BA1C7",
            "bcc":          "#8E7CC3",
        }
        if mode == "black":
            return {
                "mode": "black",
                "bg": "#000000",
                "panel_bg": "#000000",
                "canvas_soft": "#05070A",
                "card_bg": "#080B10",
                "grid": "#161B24",
                "hairline": "#11161F",
                "spine": "#475569",
                "txt_main": "#F1F5F9",
                "txt_sub": "#94A3B8",
                "txt_muted": "#64748B",
                "node_edge": "#000000",
                "hub_outer": "#FFFFFF",
                "gold": "#F59E0B",
                "gold_fill": "#FBBF24",
                "gold_edge": "#000000",
                "crimson": "#F43F5E",
                "trunk_main": "#38BDF8",
                "trunk_alt": "#0284C7",
                "trunk_fill": "#081420",
                "trunk_core": "#000000",
                "cross_edge_rgb": (0.52, 0.60, 0.70),
                "ancestral_stem": "#8896A6",
                "non_inv_spoke": "#2D3748",
                "law_line": "#F1F5F9",
                "law_band": "#10B981",
                "cell_front": "#64748B",
                "cell_back": "#1E293B",
                "bond_rgb": (0.45, 0.53, 0.64),
                "atom_edge": "#000000",
                "roles": {
                    "EXP":   "#F97316",
                    "MICRO": "#10B981",
                    "THEO":  "#38BDF8",
                    "PRED":  "#C084FC",
                },
                "reg_cols": reg_cols,
                "elems": {
                    13: "#8FAAC2", 23: "#7CA187", 28: "#389185", 29: "#D46948",
                    41: "#5B90B3", 42: "#4A82B0", 45: "#7288A1", 46: "#C2B09B",
                    47: "#C2C9D2", 73: "#856E94", 78: "#9AA5B4", 79: "#D8A648",
                },
                "iss_groups": {
                    "64 Siloed (No Trunk)":       (1, "#D4846A", "^", "64 Siloed (No Trunk)"),
                    "128 Siloed (No Trunk)":      (1, "#C45164", "D", "128 Siloed (No Trunk)"),
                    "64 Trunk + LoRAs":           (2, "#6E98BD", "v", "64 Shared Trunk"),
                    "128 Trunk + LoRAs":          (2, "#4A89B0", "s", "128 Shared Trunk"),
                    "128×48R Distilled + Prune":  (3, "#2A9D8F", "o", "128 Distilled + Prune"),
                    "256×32R Distilled + Prune":  (3, "#DFAA44", "h", "256 Distilled + Prune"),
                },
            }
        return {
            "mode": "dark",
            "bg": "#0D1117",
            "panel_bg": "#121821",
            "canvas_soft": "#141B25",
            "card_bg": "#151D28",
            "grid": "#1F2937",
            "hairline": "#17202C",
            "spine": "#475569",
            "txt_main": "#ECEFF4",
            "txt_sub": "#9AA5B4",
            "txt_muted": "#64748B",
            "node_edge": "#0D1117",
            "hub_outer": "#FFFFFF",
            "gold": "#DFAA44",
            "gold_fill": "#E5B454",
            "gold_edge": "#0D1117",
            "crimson": "#D14949",
            "trunk_main": "#5BA1C7",
            "trunk_alt": "#3A7295",
            "trunk_fill": "#142230",
            "trunk_core": "#0D1117",
            "cross_edge_rgb": (0.58, 0.65, 0.75),
            "ancestral_stem": "#8896A6",
            "non_inv_spoke": "#334155",
            "law_line": "#ECEFF4",
            "law_band": "#2A9D8F",
            "cell_front": "#64748B",
            "cell_back": "#283445",
            "bond_rgb": (0.45, 0.53, 0.64),
            "atom_edge": "#0D1117",
            "roles": roles,
            "reg_cols": reg_cols,
            "elems": {
                13: "#8FAAC2", 23: "#7CA187", 28: "#389185", 29: "#D46948",
                41: "#5B90B3", 42: "#4A82B0", 45: "#7288A1", 46: "#C2B09B",
                47: "#C2C9D2", 73: "#856E94", 78: "#9AA5B4", 79: "#D8A648",
            },
            "iss_groups": {
                "64 Siloed (No Trunk)":       (1, "#D4846A", "^", "64 Siloed (No Trunk)"),
                "128 Siloed (No Trunk)":      (1, "#C45164", "D", "128 Siloed (No Trunk)"),
                "64 Trunk + LoRAs":           (2, "#6E98BD", "v", "64 Shared Trunk"),
                "128 Trunk + LoRAs":          (2, "#4A89B0", "s", "128 Shared Trunk"),
                "128×48R Distilled + Prune":  (3, "#2A9D8F", "o", "128 Distilled + Prune"),
                "256×32R Distilled + Prune":  (3, "#DFAA44", "h", "256 Distilled + Prune"),
            },
        }


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def interp_arr(arr: np.ndarray, tv: float) -> np.ndarray:
    n_max = len(arr) - 1
    lo = max(0, min(n_max, int(math.floor(tv))))
    hi = min(n_max, lo + 1)
    s = smoothstep(tv - lo)
    return (1.0 - s) * arr[lo] + s * arr[hi]


def bezier_arc_points(p0: np.ndarray, p1: np.ndarray, rad: float = 0.22, n_pts: int = 32) -> np.ndarray:
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    perp = np.array([-d[1], d[0]], dtype=np.float64)
    ctrl = mid + rad * perp
    ts = np.linspace(0.0, 1.0, n_pts)[:, None]
    return ((1.0 - ts) ** 2) * p0 + 2.0 * (1.0 - ts) * ts * ctrl + (ts ** 2) * p1


def blend_with_bg(hex_col: str, bg_hex: str, weight_fg: float) -> tuple[float, float, float]:
    fg = np.array(matplotlib.colors.to_rgb(hex_col), dtype=np.float64)
    bg = np.array(matplotlib.colors.to_rgb(bg_hex), dtype=np.float64)
    w = max(0.0, min(1.0, weight_fg))
    c = w * fg + (1.0 - w) * bg
    return (float(c[0]), float(c[1]), float(c[2]))


def map_movie_regime(canon_reg: str) -> str:
    for m_key, _, sub_keys, _ in MOVIE_REGIME_GROUPS:
        if canon_reg in sub_keys:
            return m_key
    return "slip"


# ==============================================================================
# Preload & Precompute All Real Trajectories, Crystals, Ashby & Bifurcating Tree
# ==============================================================================

def precompute_bifurcating_polar_tree(bundle: dict) -> dict:
    """
    Precomputes exact parent->child polar branching edges & strict causal growth
    times `t_start -> t_end` so the phylogenetic tree genuinely divides and buds
    outward generation-by-generation (`1 -> 2 -> 4 -> ... -> 128` tips) rather than
    revealing a static drawing via a radial clip mask.
    """
    n_ag = bundle["n_ag"]
    Z = bundle["Z_ward"]
    leaf_order = bundle["leaf_order"]
    career_roles = bundle["career_roles"]
    final_roles = bundle["final_roles"]
    d_sis = bundle["d_sis"]
    disc_counts = bundle["disc_counts"]

    deg_start, deg_end = 10.0, 350.0
    leaf_degs = np.linspace(deg_start, deg_end, n_ag, endpoint=True)
    leaf_pos_deg = {leaf_id: float(leaf_degs[pos_k]) for pos_k, leaf_id in enumerate(leaf_order)}

    H_rem: dict[int, int] = {i: 0 for i in range(n_ag)}
    node_deg: dict[int, float] = {i: leaf_pos_deg[i] for i in range(n_ag)}
    node_desc_roles: dict[int, set[str]] = {i: {career_roles[i]} for i in range(n_ag)}
    ordered_children: dict[int, tuple[int, int]] = {}
    parent_of: dict[int, int] = {}

    for s_i in range(len(Z)):
        nid = n_ag + s_i
        c1, c2 = int(Z[s_i, 0]), int(Z[s_i, 1])
        if node_deg[c1] > node_deg[c2]:
            c1, c2 = c2, c1
        ordered_children[nid] = (c1, c2)
        parent_of[c1] = nid
        parent_of[c2] = nid
        H_rem[nid] = 1 + max(H_rem[c1], H_rem[c2])
        node_deg[nid] = 0.5 * (node_deg[c1] + node_deg[c2])
        node_desc_roles[nid] = node_desc_roles[c1] | node_desc_roles[c2]

    r_w0_edge = 0.105
    r_root, r_tip = 0.145, 0.960
    root_nid = n_ag + len(Z) - 1
    node_r: dict[int, float] = {root_nid: r_root}

    # Combine subtree topological depth + Ward merge height so deep evolutionary clades split first
    h_max = float(Z[-1, 2]) + 1e-8
    for s_i in range(len(Z) - 1, -1, -1):
        nid = n_ag + s_i
        rp = node_r[nid]
        for ch in ordered_children[nid]:
            if ch < n_ag:
                node_r[ch] = r_tip
            else:
                r_topo = rp + (r_tip - rp) / float(H_rem[ch] + 1.05)
                h_ch = float(Z[ch - n_ag, 2])
                r_ward = r_root + (r_tip - 0.08 - r_root) * ((1.0 - h_ch / h_max) ** 0.72)
                node_r[ch] = max(rp + 0.032, min(r_tip - 0.045, 0.65 * r_topo + 0.35 * r_ward))

    def clade_tag(nid: int) -> str:
        rs = node_desc_roles[nid]
        if len(rs) == 1:
            return next(iter(rs))
        if "EXP" not in rs:
            return "ANALYTIC"
        return "ANCESTRAL"

    # Strict causal timing `t_arrive[nid] in [0, 1]`, normalized so 100% of leaves finish by `tau = 1.0`!
    t_raw_map: dict[int, float] = {root_nid: 0.0}
    smin, smax = float(np.min(d_sis)), float(np.max(d_sis))
    for s_i in range(len(Z) - 1, -1, -1):
        nid = n_ag + s_i
        tp = t_raw_map[nid]
        rp = node_r[nid]
        for ch in ordered_children[nid]:
            rc = node_r[ch]
            dr = max(0.025, (rc - rp) / max(1e-6, r_tip - r_root))
            if ch < n_ag:
                u_sis = (float(d_sis[ch]) - smin) / max(1e-6, smax - smin)
                t_raw_map[ch] = tp + dr + 0.08 * u_sis
            else:
                t_raw_map[ch] = tp + dr

    max_leaf_t = max(t_raw_map[i] for i in range(n_ag)) + 1e-8
    t_root_val = 0.055
    t_arrive: dict[int, float] = {
        nid_k: t_root_val + (0.995 - t_root_val) * (val / max_leaf_t)
        for nid_k, val in t_raw_map.items()
    }

    # Build explicit directed branch segments: each has shoulder arc `(r_p, deg_p -> deg_c)` + radial shoot `(r_p -> r_c, deg_c)`
    branches = []
    for s_i in range(len(Z)):
        nid = n_ag + s_i
        rp = node_r[nid]
        dp = node_deg[nid]
        tp = t_arrive[nid]
        tag_p = clade_tag(nid)
        for ch in ordered_children[nid]:
            rc = node_r[ch]
            dc = node_deg[ch]
            tc = t_arrive[ch]
            lw_v = 2.45 if rp < 0.42 else (1.65 if rp < 0.74 else 1.12)
            branches.append({
                "parent": nid,
                "child": ch,
                "is_leaf": (ch < n_ag),
                "rp": rp,
                "rc": rc,
                "dp": dp,
                "dc": dc,
                "tp": tp,
                "tc": tc,
                "arc_tag": tag_p,
                "stem_tag": clade_tag(ch),
                "lw": lw_v,
            })

    return {
        "deg_start": deg_start,
        "deg_end": deg_end,
        "leaf_degs": leaf_degs,
        "leaf_order": leaf_order,
        "r_w0_edge": r_w0_edge,
        "r_root": r_root,
        "r_tip": r_tip,
        "root_deg": node_deg[root_nid],
        "t_root": t_arrive[root_nid],
        "t_arrive": t_arrive,
        "branches": branches,
        "career_roles": career_roles,
        "final_roles": final_roles,
        "d_sis": d_sis,
        "disc_counts": disc_counts,
    }


def precompute_crystal_stream_and_ashby(r_run: dict[str, Any]) -> dict[str, Any]:
    """
    Preloads all 638 cached 3D supercells (71,411 atoms), pre-projects a 72-cell (12x6)
    orthographic 3D Supercell Atlas for ultra-fast 30 fps stamping, selects 60 diverse
    flash-stream spotlight supercells, and computes the exact 280-OOD Hooke vs. Swarm Law parity!
    """
    sp840, all_recs = load_all_cached_supercells()
    for r in all_recs:
        r["_mreg"] = map_movie_regime(r["_canon_reg"])

    # Order all 638 Ashby points progressively from mild elastic -> extreme defect/strain regimes
    reg_rank = {k: idx for idx, (k, _, _, _) in enumerate(MOVIE_REGIME_GROUPS)}
    ashby_sorted = sorted(
        all_recs,
        key=lambda r: (
            0.55 * reg_rank.get(r["_mreg"], 3)
            + 2.2 * abs(float(r.get("eps_vol", 0.0)))
            + 1.8 * float(r.get("gamma_oct", 0.0))
            + 0.002 * float(r.get("dE_relax_meV", 0.0))
        ),
    )

    # Select 60 diverse spotlight crystals interleaved across regimes so rapid-fire flashing shows stark variety!
    pools_by_mreg = {
        k: sorted(
            [r for r in all_recs if r["_mreg"] == k],
            key=lambda r: float(r.get("dE_relax_meV", 0.0)) + 15.0 * float(r.get("gamma_oct", 0.0)),
            reverse=True,
        )
        for k, _, _, _ in MOVIE_REGIME_GROUPS
    }
    flash_seq = []
    non_eq_keys = ["voids", "interstitial", "hea", "slip", "bcc", "eq_ref"]
    for step_k in range(10):
        for mk in non_eq_keys:
            pl = pools_by_mreg[mk]
            if pl:
                idx_pick = int((step_k * max(1, len(pl) // 10)) % len(pl))
                flash_seq.append(pl[idx_pick])
    # End on a vibrant 4-element FCC HEA crystal (Cu/Ni/Pd/Pt/Au) with strained short-contact core!
    hero_candidates = [
        r for r in all_recs
        if len(r.get("spec", {}).get("composition", {})) >= 4
        and r.get("spec", {}).get("lattice", "fcc") == "fcc"
        and ("Cu" in r.get("spec", {}).get("composition", {}) or "Au" in r.get("spec", {}).get("composition", {}))
        and float(r.get("dE_relax_meV", 0.0)) > 35.0
    ]
    if hero_candidates:
        flash_seq[-1] = hero_candidates[0]

    # Pre-project `12 cols x 6 rows = 72` 3D supercells for the live-stamping Atlas grid!
    n_cols, n_rows = 12, 6
    dx, dy = 1.00, 1.05
    R_iso = isometric_basis()
    scale_box = 0.435 / 13.8
    atlas_cells = []

    for r_idx, (m_key, m_lbl, _, _) in enumerate(MOVIE_REGIME_GROUPS):
        yc = (n_rows - 1 - r_idx) * dy
        pl = sorted(
            [r for r in all_recs if r["_mreg"] == m_key],
            key=lambda r: float(r.get("eps_vol", 0.0)) + 0.65 * float(r.get("gamma_oct", 0.0)),
        )
        idxs = np.linspace(0, len(pl) - 1, min(n_cols, len(pl)), dtype=int)
        for c_idx, pick_i in enumerate(idxs):
            rec = pl[int(pick_i)]
            xc = c_idx * dx
            s3 = rec["_struct_3d"]
            pos = np.asarray(s3["pos"], dtype=np.float64)
            cell = np.asarray(s3["cell"], dtype=np.float64)
            z_nums = np.asarray(s3["z_nums"], dtype=int)
            dmat = np.asarray(s3["dist_mat"], dtype=np.float64)
            a0 = float(s3["a0_ref"])

            corners_f = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64)
            corners_c = corners_f @ cell
            center_c = 0.5 * (cell[0] + cell[1] + cell[2])
            c_proj = (corners_c - center_c) @ R_iso
            p_proj = (pos - center_c) @ R_iso

            back_corner = int(np.argmin(c_proj[:, 1]))
            b_segs, f_segs = [], []
            for u_i, v_i in BOX_EDGES:
                p1 = [xc + c_proj[u_i, 0] * scale_box, yc + c_proj[u_i, 2] * scale_box]
                p2 = [xc + c_proj[v_i, 0] * scale_box, yc + c_proj[v_i, 2] * scale_box]
                if u_i == back_corner or v_i == back_corner:
                    b_segs.append([p1, p2])
                else:
                    f_segs.append([p1, p2])

            order = np.argsort(p_proj[:, 1])
            d_min_atom = np.min(dmat, axis=1) / max(1e-6, a0)
            z_lo, z_hi = float(np.min(p_proj[:, 1])), float(np.max(p_proj[:, 1]) + 1e-6)
            depth_u = (p_proj[order, 1] - z_lo) / (z_hi - z_lo)

            px = xc + p_proj[order, 0] * scale_box
            py = yc + p_proj[order, 2] * scale_box
            sz = 7.0 + 6.5 * depth_u
            zs_ord = z_nums[order]
            core_mask = d_min_atom[order] < 0.66

            atlas_cells.append({
                "xc": xc,
                "yc": yc,
                "col": c_idx,
                "row": r_idx,
                "mreg": m_key,
                "b_segs": b_segs,
                "f_segs": f_segs,
                "px": px,
                "py": py,
                "sz": sz,
                "zs": zs_ord,
                "core_px": px[core_mask],
                "core_py": py[core_mask],
            })

    # Order atlas stamping in sweeping diagonal/column waves so the whole 6-regime matrix fills dynamically!
    atlas_cells.sort(key=lambda c: (c["col"] + 0.35 * c["row"]))

    # Precompute 280-OOD Hooke vs. Swarm Law Hydrostatic Stress Parity for the header card!
    tr_208 = list(sp840["c0_archive"]) + list(sp840["val_split"]) + list(sp840["test_u_parallel"])
    te_280 = list(sp840["test_u_perp"])
    dl = [{**d, "fn": _exec_with_timeout(d["code"], 2)["compute_feature"]} for d in r_run["discovered_descriptors"]]
    il = [{**x, "fn": _exec_with_timeout(x["code"], 2)["compute_invariant"]} for x in r_run["discovered_invariants"]]
    prune_superseded_basis_terms(tr_208, dl, il, rnd=999)

    Xtr, nm = compute_feature_matrix(tr_208, dl)
    Xte, _ = compute_feature_matrix(te_280, dl)
    Dtr = build_symbolic_design(Xtr, nm, il)
    Dte = build_symbolic_design(Xte, nm, il)
    mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-7
    Dtr_s = np.column_stack([np.clip((Dtr - mu) / sd, -10.0, 10.0), np.ones(len(tr_208))])
    Dte_s = np.column_stack([np.clip((Dte - mu) / sd, -10.0, 10.0), np.ones(len(te_280))])
    Ytr = np.column_stack([
        [r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"] for r in tr_208],
        [r["sigma_vm_GPa"] - r["vm_hooke_GPa"] for r in tr_208],
    ])
    reg = 2.0 * np.eye(Dtr_s.shape[1])
    reg[-1, -1] = 0.0
    W_fit = np.linalg.solve(Dtr_s.T @ Dtr_s + reg, Dtr_s.T @ Ytr)
    P_res = Dte_s @ W_fit

    yt_280 = np.array([float(r["sigma_hyd_GPa"]) for r in te_280])
    yh_280 = np.array([float(r["sigma_hooke_GPa"]) for r in te_280])
    yl_280 = np.clip(yh_280 + P_res[:, 0], -120.0, 120.0)

    return {
        "all_recs": all_recs,
        "n_cached_cells": len(all_recs),
        "n_cached_atoms": sum(int(r["n_atoms"]) for r in all_recs),
        "ashby_sorted": ashby_sorted,
        "flash_seq": flash_seq,
        "atlas_cells": atlas_cells,
        "atlas_dims": (n_cols, n_rows, dx, dy),
        "parity_280": (yt_280, yh_280, yl_280),
    }


def load_all_movie_data(n_agents: int = 128) -> dict[str, Any]:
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
    C_mat = net["C_lora"]
    Z_all = net["Z_all"]

    # Exact `Fig. 13d` / `Fig. S6d` 2D Spectral Personal-LoRA Weight-Subspace Trajectories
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

    # Rigidly align arbitrary 2D eigenspace rotation so `EXP` centroid points left (`-X`) and Synthesizers right (`+X`)
    career_roles = b_run["career_roles"]
    exp_idx = [i for i, r in enumerate(career_roles) if r == "EXP"]
    syn_idx = [i for i, r in enumerate(career_roles) if r != "EXP"]
    if exp_idx and syn_idx:
        axis_vec = np.mean(W_xy[-1, syn_idx], axis=0) - np.mean(W_xy[-1, exp_idx], axis=0)
        if float(np.linalg.norm(axis_vec)) > 1e-6:
            ang_align = -math.atan2(float(axis_vec[1]), float(axis_vec[0]))
            ca_r, sa_r = math.cos(ang_align), math.sin(ang_align)
            R_align = np.array([[ca_r, -sa_r], [sa_r, ca_r]], dtype=np.float64)
            W_xy = np.einsum("tni,ji->tnj", W_xy, R_align)

    # Sort agents by final guild + Frobenius norm for Kymograph (`Fig. 13b` / `Fig. S6b`)
    final_roles = net["roles_t"][-1]
    final_norms = np.linalg.norm(W_xy[-1], axis=-1)
    sort_ord = sorted(range(n_ag), key=lambda i: (ROLE_ORDER.index(final_roles[i]), -float(final_norms[i])))
    agent_to_row = {aid: row_k for row_k, aid in enumerate(sort_ord)}

    # Precompute Kymograph affinity confidence & active role indices
    n_sub = T_rnd * 5 + 1
    sub_ts = np.linspace(0.0, float(T_rnd), n_sub)
    kymo_role_idx = np.zeros((n_ag, n_sub), dtype=int)
    kymo_conf = np.zeros((n_ag, n_sub), dtype=np.float64)
    for col_k, tt in enumerate(sub_ts):
        z_t = interp_arr(Z_all[:, :, :4], float(tt))
        r_near = min(T_rnd, int(round(float(tt))))
        roles_near = net["roles_t"][r_near]
        for row_k, aid in enumerate(sort_ord):
            kymo_role_idx[row_k, col_k] = ROLE_ORDER.index(roles_near[aid])
            kymo_conf[row_k, col_k] = float(np.max(z_t[aid]))

    # Extract verified discovery spark coordinates `(round_t, row_k, role)` for the kymograph!
    kymo_sparks = []
    for rnd, aset in enumerate(net.get("new_disc_agents_t", [])):
        if 1 <= rnd <= T_rnd:
            for aid in sorted(aset):
                if aid in agent_to_row:
                    kymo_sparks.append((float(rnd), float(agent_to_row[aid]), net["roles_t"][rnd][aid]))

    phylo_geom = precompute_bifurcating_polar_tree(b_run)
    crystal_bundle = precompute_crystal_stream_and_ashby(r_run)
    iss_pts = compute_54checkpoint_iss_model()

    return {
        "n_agents": n_ag,
        "r128": r_run,
        "b128": b_run,
        "W_xy_128": W_xy,
        "sort_128": sort_ord,
        "kymo_sub_ts": sub_ts,
        "kymo_role_idx": kymo_role_idx,
        "kymo_conf": kymo_conf,
        "kymo_sparks": kymo_sparks,
        "phylo_geom_128": phylo_geom,
        "crystal_bundle": crystal_bundle,
        "iss_pts": iss_pts,
    }


def resolve_clade_color(tag: str, th: dict) -> str:
    if tag in th["roles"]:
        return th["roles"][tag]
    if tag == "ANALYTIC":
        return th["trunk_main"]
    if tag == "ROOT":
        return th["spine"]
    return th["ancestral_stem"]


def draw_guild_dot_key(ax_hud, x: float, y: float, th: dict, spacing: float = 8.5, fontsize: float = 10.5):
    for k, g in enumerate(ROLE_ORDER):
        gx = x + k * spacing
        ax_hud.scatter([gx], [y], s=54, color=th["roles"][g], edgecolors="none", zorder=10)
        ax_hud.text(gx + 0.9, y, g, ha="left", va="center", fontsize=fontsize,
                    fontweight="bold", color=th["roles"][g], zorder=10)


# ==============================================================================
# PART 1 (14.0s): SwarmWorld Interaction Dynamics & Traveling Citation Pulses
# ==============================================================================

def render_part1_interactions(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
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
        ax = fig.add_axes([0.03, 0.03, 0.94, 0.94] if clean else [0.04, 0.06, 0.92, 0.88], facecolor=bg, zorder=2)
    else:
        ax = fig.add_axes([0.02, 0.10, 0.96, 0.80] if clean else [0.03, 0.13, 0.94, 0.74], facecolor=bg, zorder=2)
    ax.axis("off")

    r128 = data["r128"]
    net = data["b128"]["net"]
    n_ag = net["n_ag"]
    n_rounds = net["n_rounds"]
    traj = r128["trajectory"]

    tv = float(n_rounds) * smoothstep(min(1.0, p / 0.80))
    r_idx = min(n_rounds, int(round(tv)))
    pos_now = interp_arr(net["Pos"], tv)
    hub_now = interp_arr(net["cum_hub"], tv)
    W_now = interp_arr(net["W_syn_t"], tv)
    cur_roles = net["roles_t"][r_idx]
    cols_now = [roles[r] for r in cur_roles]

    for rad_ring in (0.44, 0.88):
        ax.add_patch(Circle((0.0, 0.0), rad_ring, color=th["grid"], fill=False, ls="--", lw=1.1, zorder=1))
    ax.plot([-0.96, 0.96], [0, 0], color=th["hairline"], lw=1.0, zorder=1)
    ax.plot([0, 0], [-0.96, 0.96], color=th["hairline"], lw=1.0, zorder=1)

    if tv > 0.05:
        k_nb = 2 if n_ag > 128 else 3
        top_nb = np.argsort(-W_now, axis=1)[:, :k_nb]
        segs, cols_e = [], []
        seen = set()
        w_max = float(np.percentile(W_now[W_now > 0], 96)) if np.any(W_now > 0) else 1.0
        for u in range(n_ag):
            for v in top_nb[u]:
                if u == v:
                    continue
                ek = (min(u, v), max(u, v))
                if ek in seen or W_now[u, v] < 0.14:
                    continue
                seen.add(ek)
                st = float(np.clip(W_now[u, v] / max(0.2, w_max), 0.15, 1.0))
                if cur_roles[u] == cur_roles[v]:
                    rgb = matplotlib.colors.to_rgb(roles[cur_roles[u]])
                    cols_e.append((*rgb, 0.14 + 0.32 * st))
                else:
                    cr = th["cross_edge_rgb"]
                    cols_e.append((*cr, 0.08 + 0.15 * st))
                segs.append([pos_now[u], pos_now[v]])
        if segs:
            ax.add_collection(LineCollection(segs, colors=cols_e, linewidths=1.2, zorder=2))

    arc_pal = {"EXP->MICRO": roles["EXP"], "MICRO->THEO": roles["MICRO"], "LAW->PRED": roles["THEO"]}
    pulse_x, pulse_y, pulse_c, pulse_s = [], [], [], []
    for e_i, (u, v, w_e, kind) in enumerate(net["dir_edges_t"][r_idx][:22]):
        pu, pv = pos_now[u], pos_now[v]
        if float(np.linalg.norm(pv - pu)) < 0.05:
            continue
        c_arc = arc_pal.get(kind, th["gold"])
        b_pts = bezier_arc_points(pu, pv, rad=0.22, n_pts=28)
        ax.plot(b_pts[:, 0], b_pts[:, 1], color=c_arc, lw=1.15 + 0.40 * w_e, alpha=0.36, zorder=3)

        phase = (p * 11.0 + 0.19 * e_i) % 1.0
        idx_head = min(len(b_pts) - 1, int(phase * (len(b_pts) - 1)))
        pulse_x.append(b_pts[idx_head, 0])
        pulse_y.append(b_pts[idx_head, 1])
        pulse_c.append(c_arc)
        pulse_s.append(48.0 + 24.0 * w_e)
        if idx_head >= 2:
            tail = b_pts[max(0, idx_head - 4):idx_head + 1]
            ax.plot(tail[:, 0], tail[:, 1], color=c_arc, lw=2.3, alpha=0.80, zorder=4)

    if pulse_x:
        ax.scatter(pulse_x, pulse_y, s=pulse_s, c=pulse_c, edgecolors=th["node_edge"], linewidths=0.8, zorder=5)

    node_sz = (28.0 if n_ag > 128 else 46.0) + (14.0 if n_ag > 128 else 22.0) * np.clip(hub_now, 0.0, 5.5)
    ax.scatter(pos_now[:, 0], pos_now[:, 1], s=node_sz * 2.1, c=cols_now, edgecolors="none", alpha=0.14, zorder=5)
    ax.scatter(pos_now[:, 0], pos_now[:, 1], s=node_sz, c=cols_now, edgecolors=th["node_edge"], linewidths=0.75 if n_ag > 128 else 0.9, zorder=6)

    act_hubs = sorted(net["active_hub_agents_t"][r_idx])
    if act_hubs:
        if th["mode"] == "white":
            ax.scatter(pos_now[act_hubs, 0], pos_now[act_hubs, 1], s=node_sz[act_hubs] * 2.0,
                       marker="D", c=th["hub_outer"], edgecolors="none", alpha=0.85, zorder=6.8)
        ax.scatter(pos_now[act_hubs, 0], pos_now[act_hubs, 1], s=node_sz[act_hubs] * 1.65,
                   marker="D", c=[cols_now[i] for i in act_hubs], edgecolors="#FFFFFF", linewidths=1.2, zorder=7)

    new_disc = sorted(net["new_disc_agents_t"][r_idx])
    if new_disc:
        pulse_scale = 2.6 + 0.5 * math.sin(14.0 * math.pi * p)
        ax.scatter(pos_now[new_disc, 0], pos_now[new_disc, 1], s=node_sz[new_disc] * pulse_scale,
                   facecolors="none", edgecolors=th["gold"], linewidths=2.0, zorder=8)

    ax.set_aspect("equal")
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.04, 1.04)

    if not clean:
        law_r2 = float(traj[r_idx].get("law_r2", 0.028))
        climax_str = "CV-Best Law $R^2 = 0.78$  (Peak 0.80)" if n_ag == 256 else "CV-Best Law $R^2 = 0.80$  (0.98 GPa)"
        r2_disp = climax_str if p >= 0.82 else f"Round {r_idx:02d}/{n_rounds}   •   Law $R^2 = {law_r2:.2f}$"
        if aspect == "16x9":
            draw_guild_dot_key(ax_hud, 4.5, 95.2, th, spacing=7.2, fontsize=11.0)
            ax_hud.text(95.5, 95.2, f"{n_ag} Agents   •   {r2_disp}",
                        ha="right", va="center", fontsize=12.5, fontweight="bold", color=th["txt_main"])
        else:
            draw_guild_dot_key(ax_hud, 7.5, 93.5, th, spacing=21.5, fontsize=11.5)
            ax_hud.text(50.0, 6.8, f"{n_ag} Agents  •  {r2_disp}",
                        ha="center", va="center", fontsize=13.0, fontweight="bold", color=th["txt_main"])


# ==============================================================================
# PART 2 (16.0s): Live-Weaving Role Kymograph (`Fig. 13b`) + `Fig. 13d` LoRA Flow
# ==============================================================================

def render_part2_kymograph_and_lora_flow(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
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
        ax_ky = fig.add_axes([0.045, 0.08, 0.435, 0.84] if clean else [0.065, 0.12, 0.415, 0.76], facecolor=th["canvas_soft"], zorder=2)
        ax_wt = fig.add_axes([0.525, 0.06, 0.450, 0.88] if clean else [0.535, 0.10, 0.435, 0.80], facecolor=bg, zorder=2)
    else:
        ax_ky = fig.add_axes([0.08, 0.52, 0.86, 0.39] if clean else [0.12, 0.53, 0.82, 0.35], facecolor=th["canvas_soft"], zorder=2)
        ax_wt = fig.add_axes([0.06, 0.07, 0.88, 0.41] if clean else [0.08, 0.10, 0.84, 0.39], facecolor=bg, zorder=2)

    r128 = data["r128"]
    net = data["b128"]["net"]
    W_xy = data["W_xy_128"]
    n_ag = net["n_ag"]
    n_rounds = net["n_rounds"]
    traj = r128["trajectory"]
    sort_128 = data["sort_128"]

    tv = float(n_rounds) * smoothstep(min(1.0, p / 0.80))
    r_idx = min(n_rounds, int(round(tv)))

    # --- PANEL A: Live-Weaving Spatiotemporal Role Kymograph (`Fig. 13b`) ---
    sub_ts = data["kymo_sub_ts"]
    role_idx_mat = data["kymo_role_idx"]
    conf_mat = data["kymo_conf"]
    n_sub = len(sub_ts)

    role_rgbs = np.array([matplotlib.colors.to_rgb(roles[g]) for g in ROLE_ORDER], dtype=np.float64)
    soft_bg_rgb = np.array(matplotlib.colors.to_rgb(th["canvas_soft"]), dtype=np.float64)
    mist_rgb = np.array(matplotlib.colors.to_rgb("#EEF2F6" if th["mode"] == "white" else "#1A2330"), dtype=np.float64)

    col_cut = max(1, int(np.searchsorted(sub_ts, tv, side="right")))
    img = np.broadcast_to(soft_bg_rgb, (n_ag, n_sub, 3)).copy()
    w_fg = np.clip(0.16 + 0.84 * conf_mat[:, :col_cut], 0.0, 1.0)[:, :, None]
    active_c = role_rgbs[role_idx_mat[:, :col_cut]]
    img[:, :col_cut, :] = (1.0 - w_fg) * mist_rgb + w_fg * active_c

    ax_ky.imshow(
        img, aspect="auto", interpolation="bilinear",
        extent=[0.0, float(n_rounds), float(n_ag) - 0.5, -0.5], zorder=2,
    )

    # Subtle loom thread hairlines + vertical round markers
    row_step = 16 if n_ag > 128 else 8
    for r_line in range(row_step, n_ag, row_step):
        ax_ky.axhline(r_line - 0.5, color=bg, lw=0.35, alpha=0.35, zorder=3)
    x_ticks = [0, 8, 16, 24, 32] if n_rounds == 32 else [0, 12, 24, 36, 48]
    for x_grid in x_ticks[1:-1]:
        if x_grid > tv:
            ax_ky.axvline(x_grid, color=th["grid"], lw=0.7, ls=":", alpha=0.8, zorder=2.5)

    # Guild boundary dividers & crisp left-margin guild names
    final_roles_sorted = [net["roles_t"][-1][i] for i in sort_128]
    cum_g = 0
    for g_nm in ROLE_ORDER:
        cnt_g = final_roles_sorted.count(g_nm)
        if cnt_g > 0:
            mid_y = cum_g + 0.5 * cnt_g - 0.5
            if not clean:
                ax_ky.text(
                    -0.024 * n_rounds, mid_y, g_nm, ha="right", va="center",
                    fontsize=9.6, fontweight="bold", color=roles[g_nm], clip_on=False,
                )
            if cum_g + cnt_g < n_ag:
                ax_ky.axhline(cum_g + cnt_g - 0.5, color=th["spine"], ls="--", lw=1.0, alpha=0.78, zorder=4)
        cum_g += cnt_g

    # Verified discovery sparks (`Delta BIC > 0` probes/laws) embedded into the woven kymograph
    sparks_vis = [(rt, rk, rg) for (rt, rk, rg) in data["kymo_sparks"] if rt <= tv + 0.15]
    if sparks_vis:
        sx = [s[0] for s in sparks_vis]
        sy = [s[1] for s in sparks_vis]
        ax_ky.scatter(sx, sy, s=28 if n_ag > 128 else 34, marker="D", c=th["gold_fill"], edgecolors=th["gold_edge"], linewidths=0.65, zorder=6)

    # Luminous weaving shuttle scanline + live frontier thread beads at `x = tv`
    if tv < float(n_rounds) - 0.05:
        ax_ky.axvline(tv, color=th["gold"], lw=2.0, alpha=0.92, zorder=7)
        c_front = active_c[:, col_cut - 1, :]
        b_stride = 4 if n_ag > 128 else 2
        y_beads = np.arange(0, n_ag, b_stride, dtype=np.float64)
        ax_ky.scatter(
            np.full_like(y_beads, tv), y_beads,
            s=14, c=c_front[::b_stride], edgecolors=th["node_edge"], linewidths=0.35, zorder=8,
        )

    ax_ky.set_xlim(0.0, float(n_rounds))
    ax_ky.set_ylim(float(n_ag) - 0.5, -0.5)
    ax_ky.set_yticks([])
    if clean:
        ax_ky.set_xticks([])
    else:
        ax_ky.set_xticks(x_ticks)
        ax_ky.tick_params(axis="x", colors=th["txt_sub"], labelsize=10.5)
        ax_ky.set_xlabel(f"Discovery Round $t$  (Role Kymograph, {n_ag} Agents)", fontsize=11.2, fontweight="bold", color=th["txt_main"], labelpad=6)
    for sp_k, sp_v in ax_ky.spines.items():
        sp_v.set_color(th["spine"] if sp_k in ("bottom", "left") else th["grid"])
        sp_v.set_linewidth(1.0 if sp_k in ("bottom", "left") else 0.7)

    # --- PANEL B: True `Fig. 13d` 2D Spectral Personal-LoRA Weight-Subspace Flow ---
    max_rad = float(np.max(np.linalg.norm(W_xy, axis=-1))) * 1.13
    for fr in (0.35, 0.68, 1.00):
        ax_wt.add_patch(Circle((0.0, 0.0), fr * (max_rad / 1.11), color=th["grid"], fill=False, ls="--", lw=0.95, zorder=1))
    ax_wt.axhline(0.0, color=th["hairline"], lw=1.0, zorder=1)
    ax_wt.axvline(0.0, color=th["grid"], lw=1.1, ls=":", zorder=1)

    w_now = interp_arr(W_xy, tv)
    cur_roles = net["roles_t"][r_idx]
    cols_now = [roles[r] for r in cur_roles]
    act_h = sorted(net["active_hub_agents_t"][r_idx])
    hub_set = set(act_h)

    # Full continuous silk ribbon trajectories from `(0, 0)` out to `w_now` (exact `Fig. 13d` aesthetic!)
    if tv > 0.08:
        n_path = max(4, min(64, int(tv * 1.4) + 3))
        path_ts = np.linspace(0.0, tv, n_path)
        path_w = np.stack([interp_arr(W_xy, float(tt)) for tt in path_ts], axis=0)  # [P, N, 2]

        bg_segs, bg_cols = [], []
        hb_segs, hb_cols = [], []
        bg_alpha = 0.20 if n_ag > 128 else 0.27
        for i in range(n_ag):
            pts_i = path_w[:, i, :]
            segs_i = np.stack([pts_i[:-1], pts_i[1:]], axis=1)
            rgb_i = matplotlib.colors.to_rgb(cols_now[i])
            if i in hub_set:
                hb_segs.extend(segs_i)
                hb_cols.extend([(*rgb_i, 0.82)] * len(segs_i))
            else:
                bg_segs.extend(segs_i)
                bg_cols.extend([(*rgb_i, bg_alpha)] * len(segs_i))

        if bg_segs:
            ax_wt.add_collection(LineCollection(bg_segs, colors=bg_cols, linewidths=0.70 if n_ag > 128 else 0.90, zorder=2))
        if hb_segs:
            ax_wt.add_collection(LineCollection(hb_segs, colors=hb_cols, linewidths=1.75 if n_ag > 128 else 1.95, zorder=3.5))

    s_dot = 25 if n_ag > 128 else 36
    ax_wt.scatter(w_now[:, 0], w_now[:, 1], s=s_dot * 2.1, c=cols_now, edgecolors="none", alpha=0.14, zorder=4)
    ax_wt.scatter(w_now[:, 0], w_now[:, 1], s=s_dot, c=cols_now, edgecolors=th["node_edge"], lw=0.65 if n_ag > 128 else 0.75, zorder=5)
    if act_h:
        if th["mode"] == "white":
            ax_wt.scatter(w_now[act_h, 0], w_now[act_h, 1], s=104 if n_ag > 128 else 118, marker="D",
                          c=th["hub_outer"], edgecolors="none", alpha=0.88, zorder=5.8)
        ax_wt.scatter(w_now[act_h, 0], w_now[act_h, 1], s=80 if n_ag > 128 else 92, marker="D",
                      c=[cols_now[i] for i in act_h], edgecolors="#FFFFFF", lw=1.1, zorder=6)

    # Compact jewel-like Shared Trunk anchor right at `(0, 0)` so full `(0,0)` outward burst is 100% visible!
    ax_wt.add_patch(Circle((0.0, 0.0), max_rad * 0.052, fc=th["trunk_core"], ec=th["trunk_main"], lw=2.1, zorder=7))
    ax_wt.scatter([0.0], [0.0], s=26, color=th["trunk_main"], zorder=8)
    if not clean:
        ax_wt.text(
            0.0, -max_rad * 0.095, "Shared Trunk",
            ha="center", va="top", fontsize=8.8, fontweight="bold", color=th["trunk_main"],
            bbox=dict(boxstyle="round,pad=0.14", fc=bg, ec="none", alpha=0.82), zorder=8,
        )
        ax_wt.text(-max_rad * 0.94, max_rad * 0.90, "EXP Explorers", ha="left", va="top",
                   fontsize=10.2, fontweight="bold", color=roles["EXP"], alpha=0.90)
        ax_wt.text(max_rad * 0.94, max_rad * 0.90, "MICRO • THEO • PRED", ha="right", va="top",
                   fontsize=10.2, fontweight="bold", color=roles["THEO"], alpha=0.90)

    ax_wt.set_aspect("equal")
    ax_wt.set_xlim(-max_rad, max_rad)
    ax_wt.set_ylim(-max_rad * 0.96, max_rad * 0.98)
    ax_wt.set_xticks([])
    ax_wt.set_yticks([])
    for sp_v in ax_wt.spines.values():
        sp_v.set_visible(False)
    if not clean:
        ax_wt.set_xlabel("Orthogonal Personal-LoRA Subspace  $(\\xi_1, \\xi_2) \\perp \\mathrm{Trunk}$",
                         fontsize=11.2, fontweight="bold", color=th["txt_main"], labelpad=4)

        w_neff = float(traj[r_idx].get("personal_weight_geometry", {}).get("n_eff_personal_weights", 0.0))
        if aspect == "16x9":
            draw_guild_dot_key(ax_hud, 4.5, 95.2, th, spacing=7.2, fontsize=11.0)
            ax_hud.text(95.5, 95.2, f"Round {r_idx:02d}/{n_rounds}   •   {w_neff:.0f} / {n_ag} Orthogonal LoRA Brains",
                        ha="right", va="center", fontsize=12.2, fontweight="bold", color=th["txt_main"])
        else:
            draw_guild_dot_key(ax_hud, 7.5, 93.5, th, spacing=21.5, fontsize=11.5)
            ax_hud.text(50.0, 4.2, f"Round {r_idx:02d}/{n_rounds}  •  {w_neff:.0f}/{n_ag} Orthogonal LoRAs",
                        ha="center", va="center", fontsize=12.6, fontweight="bold", color=th["txt_main"])


# ==============================================================================
# PART 3 (16.0s): Rapid-Fire 3D Crystal Stream + Supercell Atlas + Movie Ashby
# ==============================================================================

def _draw_spotlight_3d_supercell(ax_cr, rec: dict, th: dict) -> str:
    """Draws a crisp, stationary isometric 3D ball-and-stick supercell (NO slow spin!)."""
    bg = th["card_bg"]
    s3d = rec["_struct_3d"]
    pos = np.asarray(s3d["pos"], dtype=np.float64)
    cell = np.asarray(s3d["cell"], dtype=np.float64)
    z_nums = np.asarray(s3d["z_nums"], dtype=int)

    center = 0.5 * (cell[0] + cell[1] + cell[2])
    pts = pos - center
    az = math.radians(33.0)
    el = math.radians(22.0)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)

    def _p3(P: np.ndarray):
        x1 = ca * P[:, 0] - sa * P[:, 1]
        y1 = sa * P[:, 0] + ca * P[:, 1]
        z1 = P[:, 2]
        y2 = ce * y1 - se * z1
        dp = se * y1 + ce * z1
        sc = 38.0 / np.maximum(20.0, 38.0 - dp)
        return x1 * sc, y2 * sc, dp

    cf = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64)
    cx, cy, cdp = _p3(cf @ cell - center)
    c_mid_dp = float(np.median(cdp))
    m_col = th["reg_cols"].get(rec.get("_mreg", "slip"), th["cell_front"])
    for u, v in BOX_EDGES:
        is_front = (0.5 * (cdp[u] + cdp[v])) >= c_mid_dp
        ax_cr.plot(
            [cx[u], cx[v]], [cy[u], cy[v]],
            color=m_col if is_front else th["cell_back"],
            lw=1.35 if is_front else 0.85,
            ls="-" if is_front else ":",
            zorder=6 if is_front else 1,
        )

    px, py, pdp = _p3(pts)
    ord_p = np.argsort(pdp)
    dn = (pdp - float(np.min(pdp))) / max(1e-5, float(np.max(pdp) - np.min(pdp)))

    diff_3d = pts[:, None, :] - pts[None, :, :]
    euclid_d = np.linalg.norm(diff_3d, axis=-1)
    iu_b, ju_b = np.where(np.triu((euclid_d > 0.5) & (euclid_d < 2.95), k=1))
    if len(iu_b) > 0:
        b_segs, b_cols = [], []
        brgb = th["bond_rgb"]
        for a_i, b_i in zip(iu_b, ju_b):
            d_avg = 0.5 * (dn[a_i] + dn[b_i])
            b_segs.append([[px[a_i], py[a_i]], [px[b_i], py[b_i]]])
            b_cols.append((*brgb, 0.12 + 0.24 * d_avg))
        ax_cr.add_collection(LineCollection(b_segs, colors=b_cols, linewidths=0.75, zorder=2))

    sz = 46.0 + 58.0 * dn
    body_cols = [blend_with_bg(th["elems"].get(int(z_nums[i]), "#6C8BA6"), bg, 0.48 + 0.52 * float(dn[i])) for i in ord_p]
    rim_cols = [blend_with_bg(th["atom_edge"], bg, 0.35 + 0.55 * float(dn[i])) for i in ord_p]

    ax_cr.scatter(px[ord_p], py[ord_p], s=sz[ord_p], c=body_cols, edgecolors=rim_cols, linewidths=0.65, zorder=4)
    ax_cr.scatter(px[ord_p] - 0.09, py[ord_p] + 0.09, s=sz[ord_p] * 0.085, c="#FFFFFF", edgecolors="none", alpha=0.38, zorder=5)

    # Highlight repulsive short-contact pair (< 0.72 a0) in Alizarin Crimson + Gold!
    a0 = float(s3d.get("a0_ref", 3.8))
    iu = np.triu_indices(len(pos), k=1)
    mk = int(np.argmin(euclid_d[iu]))
    ai, aj = int(iu[0][mk]), int(iu[1][mk])
    if euclid_d[ai, aj] < 0.72 * a0:
        ax_cr.plot([px[ai], px[aj]], [py[ai], py[aj]], color=th["crimson"], lw=2.6, zorder=7)
        ax_cr.scatter([px[ai], px[aj]], [py[ai], py[aj]], s=135.0, facecolors="none", edgecolors=th["gold"], lw=1.7, zorder=8)

    m_ext = max(7.2, float(np.max(np.abs(np.concatenate([cx, cy])))) * 1.12)
    ax_cr.set_aspect("equal")
    ax_cr.set_xlim(-m_ext, m_ext)
    ax_cr.set_ylim(-m_ext, m_ext)
    ax_cr.axis("off")

    fml = short_formula(rec.get("spec", {}).get("composition", {}))
    m_lbl = dict((k, lbl) for k, lbl, _, _ in MOVIE_REGIME_GROUPS).get(rec.get("_mreg", "slip"), "Strained Lattice")
    ev_pct = 100.0 * float(rec.get("eps_vol", 0.0))
    return fml, f"{m_lbl} ({ev_pct:+.0f}%)"


def render_part3_crystal_stream_and_ashby(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
    fig.clf()
    bg = th["bg"]
    fig.patch.set_facecolor(bg)
    ax_hud = fig.add_axes([0, 0, 1, 1], facecolor=bg, zorder=0)
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")

    cb = data["crystal_bundle"]
    flash_seq = cb["flash_seq"]
    atlas_cells = cb["atlas_cells"]
    n_cols, n_rows, dx, dy = cb["atlas_dims"]
    ashby_sorted = cb["ashby_sorted"]

    clean = bool(th.get("clean", False))
    prog = smoothstep(min(1.0, p / 0.80))

    if aspect == "16x9":
        if clean:
            ax_card = fig.add_axes([0.04, 0.57, 0.455, 0.36], facecolor=th["card_bg"], zorder=2)
            ax_fl = fig.add_axes([0.055, 0.585, 0.215, 0.33], facecolor=th["card_bg"], zorder=3)
            ax_pa = fig.add_axes([0.295, 0.60, 0.18, 0.30], facecolor=bg, zorder=4)
            ax_at = fig.add_axes([0.04, 0.06, 0.455, 0.48], facecolor=th["canvas_soft"], zorder=2)
            ax_as = fig.add_axes([0.535, 0.06, 0.425, 0.87], facecolor=bg, zorder=2)
        else:
            ax_card = fig.add_axes([0.04, 0.59, 0.455, 0.30], facecolor=th["card_bg"], zorder=2)
            ax_fl = fig.add_axes([0.045, 0.60, 0.145, 0.28], facecolor=th["card_bg"], zorder=3)
            ax_pa = fig.add_axes([0.368, 0.615, 0.116, 0.215], facecolor=bg, zorder=4)
            ax_at = fig.add_axes([0.04, 0.10, 0.455, 0.455], facecolor=th["canvas_soft"], zorder=2)
            ax_as = fig.add_axes([0.555, 0.12, 0.405, 0.77], facecolor=bg, zorder=2)
    else:
        if clean:
            ax_card = fig.add_axes([0.06, 0.73, 0.88, 0.21], facecolor=th["card_bg"], zorder=2)
            ax_fl = fig.add_axes([0.08, 0.74, 0.40, 0.19], facecolor=th["card_bg"], zorder=3)
            ax_pa = fig.add_axes([0.53, 0.75, 0.38, 0.17], facecolor=bg, zorder=4)
            ax_at = fig.add_axes([0.06, 0.45, 0.88, 0.255], facecolor=th["canvas_soft"], zorder=2)
            ax_as = fig.add_axes([0.08, 0.06, 0.86, 0.365], facecolor=bg, zorder=2)
        else:
            ax_card = fig.add_axes([0.06, 0.725, 0.88, 0.175], facecolor=th["card_bg"], zorder=2)
            ax_fl = fig.add_axes([0.068, 0.732, 0.245, 0.16], facecolor=th["card_bg"], zorder=3)
            ax_pa = fig.add_axes([0.695, 0.742, 0.228, 0.122], facecolor=bg, zorder=4)
            ax_at = fig.add_axes([0.06, 0.465, 0.88, 0.235], facecolor=th["canvas_soft"], zorder=2)
            ax_as = fig.add_axes([0.12, 0.085, 0.82, 0.335], facecolor=bg, zorder=2)

    ax_card.set_xlim(0, 100)
    ax_card.set_ylim(0, 100)
    ax_card.set_xticks([])
    ax_card.set_yticks([])
    for sp_v in ax_card.spines.values():
        sp_v.set_color(th["grid"])
        sp_v.set_linewidth(1.1)

    # 1) Rapid-Fire 3D Crystal Design Spotlight (`~6 crystals/sec`, locking on final hero supercell at p >= 0.80)
    if p < 0.80:
        idx_fl = min(len(flash_seq) - 1, int((p / 0.80) * len(flash_seq)))
    else:
        idx_fl = len(flash_seq) - 1
    cur_rec = flash_seq[idx_fl]
    fml_str, reg_str = _draw_spotlight_3d_supercell(ax_fl, cur_rec, th)

    n_ag_cur = int(data.get("n_agents", 128))
    n_run_tot = 1680 if n_ag_cur == 256 else 2192
    n_live_128 = int(round(n_run_tot * prog))
    n_camp_all = int(round(7264 * prog))
    g_val = float(cur_rec.get("G0_mix", 40.0))
    s_val = float(cur_rec.get("sigma_vm_GPa", 2.0))
    m_col_cur = th["reg_cols"].get(cur_rec.get("_mreg", "slip"), th["gold"])

    if not clean:
        tx0 = 33.8 if aspect == "16x9" else 30.0
        ax_card.text(tx0, 81.0, fml_str, ha="left", va="center", fontsize=11.8, fontweight="bold", color=th["txt_main"])
        ax_card.text(tx0, 61.5, reg_str, ha="left", va="center", fontsize=9.6, fontweight="bold", color=m_col_cur)
        ax_card.text(tx0, 41.0, f"$G_0 = {g_val:.0f}$ GPa  •  $\\sigma_{{\\mathrm{{vM}}}} = {s_val:.1f}$ GPa",
                     ha="left", va="center", fontsize=9.5, color=th["txt_sub"])
        ax_card.text(tx0, 19.5, f"{n_live_128:,} Cells  •  {n_camp_all:,} Total",
                     ha="left", va="center", fontsize=10.0, fontweight="bold", color=th["gold"])

    # 2) Live-Stamping 72-Supercell (`12 x 6`) 3D Orthographic Crystal Atlas (`~8,100` atoms)
    n_vis_at = max(1, int(round(prog * len(atlas_cells))))
    b_lines, f_lines, f_cols = [], [], []
    ax_xs, ax_ys, ax_ss, ax_cs = [], [], [], []
    cx_xs, cx_ys = [], []

    for k_c in range(n_vis_at):
        cell_d = atlas_cells[k_c]
        b_lines.extend(cell_d["b_segs"])
        f_lines.extend(cell_d["f_segs"])
        rc_hex = th["reg_cols"].get(cell_d["mreg"], th["spine"])
        is_fresh = (k_c >= n_vis_at - 3) and (p < 0.80)
        f_cols.extend([th["gold"] if is_fresh else rc_hex] * len(cell_d["f_segs"]))

        ax_xs.append(cell_d["px"])
        ax_ys.append(cell_d["py"])
        ax_ss.append(cell_d["sz"] * (0.72 if aspect == "9x16" else 1.0))
        ax_cs.append([th["elems"].get(int(zv), "#64748B") for zv in cell_d["zs"]])
        if len(cell_d["core_px"]) > 0:
            cx_xs.append(cell_d["core_px"])
            cx_ys.append(cell_d["core_py"])

        if is_fresh:
            ax_at.add_patch(Rectangle(
                (cell_d["xc"] - 0.46, cell_d["yc"] - 0.46), 0.92, 0.92,
                fc="none", ec=th["gold"], lw=1.5, alpha=0.85, zorder=5,
            ))

    if b_lines:
        ax_at.add_collection(LineCollection(b_lines, colors=th["cell_back"], linewidths=0.45, linestyles=":", alpha=0.65, zorder=1))
    if ax_xs:
        px_all = np.concatenate(ax_xs)
        py_all = np.concatenate(ax_ys)
        sz_all = np.concatenate(ax_ss)
        cs_all = [c for sub in ax_cs for c in sub]
        ax_at.scatter(px_all, py_all, s=sz_all, c=cs_all, edgecolors=th["atom_edge"], linewidths=0.18, alpha=0.95, zorder=2)
    if cx_xs:
        ax_at.scatter(np.concatenate(cx_xs), np.concatenate(cx_ys), s=18.0, facecolors="none",
                      edgecolors=th["crimson"], linewidths=0.65, alpha=0.90, zorder=3)
    if f_lines:
        ax_at.add_collection(LineCollection(f_lines, colors=f_cols, linewidths=0.65, alpha=0.80, zorder=4))

    ax_at.set_xlim(-0.62, (n_cols - 1) * dx + 0.62)
    ax_at.set_ylim(-0.62, (n_rows - 1) * dy + 0.62)
    ax_at.set_xticks([])
    ax_at.set_yticks([])
    for sp_v in ax_at.spines.values():
        sp_v.set_color(th["grid"])
        sp_v.set_linewidth(1.0)
    if not clean:
        ax_at.set_xlabel("3D Atomistic Supercell Atlas  (6 Regimes × 12 Strain Levels)",
                         fontsize=10.6, fontweight="bold", color=th["txt_sub"], labelpad=5)

    # 3) Movie-Ready Animated Log–Log Ashby Shear Modulus–Strength Map (`638` Supercells, `71,411` Atoms)
    g_grid = np.logspace(np.log10(7.5), np.log10(118.0), 100)
    for ratio, lbl_r, xg_t in [
        (0.005, "0.5% $G_0$ (Elastic)", 33.0),
        (0.020, "2% $G_0$",             11.5),
        (0.080, "8% $G_0$ (Slip)",      9.8),
        (0.200, "20% $G_0$ (Ideal)",    9.5),
    ]:
        ax_as.plot(g_grid, ratio * g_grid, ls="--", lw=0.95, color=th["txt_muted"], alpha=0.65, zorder=1)
        if not clean:
            ax_as.text(xg_t, ratio * xg_t * 1.12, lbl_r, fontsize=8.6, color=th["txt_sub"], rotation=24, zorder=2)

    n_vis_as = max(4, int(round(prog * len(ashby_sorted))))
    vis_recs = ashby_sorted[:n_vis_as]
    mk_map = {k: mk for k, _, _, mk in MOVIE_REGIME_GROUPS}
    lbl_map = {k: lbl for k, lbl, _, _ in MOVIE_REGIME_GROUPS}

    for m_key, m_lbl, _, m_mk in MOVIE_REGIME_GROUPS:
        sub = [r for r in vis_recs if r["_mreg"] == m_key]
        if not sub:
            continue
        gx = np.array([max(7.8, float(r["G0_mix"])) for r in sub])
        vy = np.array([max(0.12, float(r["sigma_vm_GPa"])) for r in sub])
        sz_b = np.clip(26.0 + 0.11 * np.array([float(r["dE_relax_meV"]) for r in sub]), 26.0, 80.0)
        ax_as.scatter(
            gx, vy, s=sz_b, c=th["reg_cols"][m_key], marker=m_mk, alpha=0.80,
            edgecolors=th["node_edge"], linewidths=0.45, label=m_lbl, zorder=3,
        )

    # Highlight currently flashed spotlight crystal right on the Ashby plot!
    ax_as.scatter(
        [max(7.8, g_val)], [max(0.12, s_val)],
        s=195.0, facecolors="none", edgecolors=th["gold"], linewidths=2.3, zorder=6,
    )

    ax_as.set_xscale("log")
    ax_as.set_yscale("log")
    ax_as.set_xlim(7.5, 118.0)
    ax_as.set_ylim(0.11, 36.0)
    ax_as.set_xticks([10, 20, 40, 80])
    ax_as.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_as.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax_as.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_as.spines["top"].set_visible(False)
    ax_as.spines["right"].set_visible(False)
    ax_as.spines["left"].set_color(th["spine"])
    ax_as.spines["bottom"].set_color(th["spine"])
    ax_as.grid(True, which="major", color=th["grid"], ls=":", alpha=0.65, zorder=0)
    if clean:
        ax_as.tick_params(colors=th["spine"], labelbottom=False, labelleft=False)
    else:
        ax_as.tick_params(colors=th["txt_sub"], labelsize=10.2)
        ax_as.set_xlabel("Alloy Shear Modulus  $G_0$ [GPa]", fontsize=11.5, fontweight="bold", color=th["txt_main"], labelpad=5)
        ax_as.set_ylabel("Relaxed Shear Strength  $\\sigma_{\\mathrm{vM}}$ [GPa]", fontsize=11.5, fontweight="bold", color=th["txt_main"], labelpad=4)
        if aspect == "16x9" and ax_as.get_legend_handles_labels()[0]:
            ax_as.legend(
                loc="upper left", fontsize=8.6, frameon=True, facecolor=bg,
                edgecolor=th["grid"], labelcolor=th["txt_main"], ncol=2,
                handletextpad=0.25, columnspacing=0.7, borderpad=0.35,
            )

    # 4) Mini Swarm-Law Parity Plot (`Hooke 6.89 GPa -> Swarm Law 0.98 GPa`) cleanly housed on right of header card
    yt_280, yh_280, yl_280 = cb["parity_280"]
    n_p_vis = max(6, int(round(prog * len(yt_280))))
    ax_pa.plot([-30, 32], [-30, 32], "--", color=th["law_line"], lw=1.05, alpha=0.85, zorder=2)
    ax_pa.scatter(yt_280[:n_p_vis], yh_280[:n_p_vis], s=8, marker="^", color=th["txt_muted"], alpha=0.40, edgecolors="none", zorder=2)
    ax_pa.scatter(yt_280[:n_p_vis], yl_280[:n_p_vis], s=11, marker="o", color=th["roles"]["MICRO"], alpha=0.86, edgecolors="none", zorder=4)
    ax_pa.set_xlim(-31, 32)
    ax_pa.set_ylim(-31, 58)
    ax_pa.set_xticks([])
    ax_pa.set_yticks([])
    for sp_v in ax_pa.spines.values():
        sp_v.set_color(th["grid"])
        sp_v.set_linewidth(0.9)
    if not clean:
        par_lbl = "Law Parity (1.54 GPa)" if n_ag_cur == 256 else "Law Parity (0.98 GPa)"
        ax_pa.set_title(par_lbl, fontsize=8.0, fontweight="bold", color=th["roles"]["MICRO"], pad=4)

        if aspect == "16x9":
            ax_hud.text(4.0, 95.2, "3D Atomistic Discovery Stream  &  Materials Ashby Landscape",
                        ha="left", va="center", fontsize=12.2, fontweight="bold", color=th["txt_main"])
            ax_hud.text(96.0, 95.2, f"{cb['n_cached_cells']} Cached 3D Supercells ({cb['n_cached_atoms']:,} Atoms)",
                        ha="right", va="center", fontsize=11.8, fontweight="bold", color=th["gold"])
        else:
            ax_hud.text(50.0, 94.0, "3D Crystal Discovery Stream & Ashby Landscape",
                        ha="center", va="center", fontsize=12.6, fontweight="bold", color=th["txt_main"])
            err_lbl = "1.44 GPa Peak" if n_ag_cur == 256 else "0.98 GPa"
            ax_hud.text(50.0, 3.6, f"{n_camp_all:,} Swarm Crystal Designs  •  Law Error {err_lbl}",
                        ha="center", va="center", fontsize=12.0, fontweight="bold", color=th["gold"])


# ==============================================================================
# PART 4 (16.5s): True Bifurcating & Budding LoRA Phylogenetic Tree (`W_0 -> 128`)
# ==============================================================================

def render_part4_phylogeny(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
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
        ax = fig.add_axes([0.04, 0.03, 0.92, 0.94] if clean else [0.06, 0.05, 0.88, 0.90], facecolor=bg, zorder=2)
    elif aspect == "1x1":
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.96] if clean else [0.03, 0.07, 0.94, 0.86], facecolor=bg, zorder=2)
    else:
        ax = fig.add_axes([0.02, 0.10, 0.96, 0.80] if clean else [0.03, 0.13, 0.94, 0.74], facecolor=bg, zorder=2)
    ax.axis("off")

    b128 = data["b128"]
    pg = data["phylo_geom_128"]
    n_ag = b128["n_ag"]
    r_tip = pg["r_tip"]

    # Tree builds organically via true parent->child lateral budding + radial shoots over `p in [0, 0.72]`!
    tau = smoothstep(min(1.0, p / 0.72))
    spoke_p = smoothstep((p - 0.71) / 0.13)
    star_p = smoothstep((p - 0.78) / 0.10)

    # Subtle polar guide rings appear softly behind active growth
    for r_g in (0.32, 0.54, 0.76, r_tip):
        if tau >= (r_g / r_tip) * 0.70:
            th_rad = np.deg2rad(np.linspace(pg["deg_start"], pg["deg_end"], 180))
            ax.plot(r_g * np.cos(th_rad), r_g * np.sin(th_rad), color=th["grid"], lw=0.85, ls=":", zorder=1)

    segs_draw, cols_draw, lws_draw = [], [], []
    bud_xs, bud_ys, bud_cs = [], [], []

    # 1) Initial ancestral trunk shoot from `W_0` rim (`r_w0_edge`) -> `r_root`
    r0_root = pg["r_w0_edge"]
    r1_root = pg["r_root"]
    deg_root = pg["root_deg"]
    t_root = pg["t_root"]
    if tau > 0.002:
        u_rt = smoothstep(min(1.0, tau / t_root))
        rc_rt = r0_root + u_rt * (r1_root - r0_root)
        rad_rt = math.radians(deg_root)
        segs_draw.append([[r0_root * math.cos(rad_rt), r0_root * math.sin(rad_rt)],
                          [rc_rt * math.cos(rad_rt), rc_rt * math.sin(rad_rt)]])
        cols_draw.append(th["spine"])
        lws_draw.append(2.8)
        if u_rt < 1.0:
            bud_xs.append(rc_rt * math.cos(rad_rt))
            bud_ys.append(rc_rt * math.sin(rad_rt))
            bud_cs.append(th["gold"])

    # 2) Cascade through every parent->child bifurcation (`1 -> 2 -> 4 -> ... -> 128` living shoots)
    arrived_leaves: dict[int, float] = {}
    for br in pg["branches"]:
        tp, tc = br["tp"], br["tc"]
        if tau <= tp:
            continue

        rp, rc = br["rp"], br["rc"]
        dp, dc = br["dp"], br["dc"]
        c_arc = resolve_clade_color(br["arc_tag"], th)
        c_stem = resolve_clade_color(br["stem_tag"], th)
        lw_scale = 0.80 if n_ag > 128 else 1.15
        lw_b = br["lw"] * lw_scale

        l_arc = max(1e-5, rp * abs(math.radians(dc - dp)))
        l_stem = max(1e-5, rc - rp)
        l_tot = l_arc + l_stem

        u_b = smoothstep(min(1.0, (tau - tp) / max(1e-5, tc - tp)))
        s_dist = u_b * l_tot

        # Stage A: Angular shoulder bifurcation (`dp -> d_cur` at radius `rp`)
        f_arc = min(1.0, s_dist / l_arc)
        d_cur = dp + f_arc * (dc - dp)
        n_a = max(3, int(abs(d_cur - dp) / 1.8) + 2)
        ar = np.deg2rad(np.linspace(dp, d_cur, n_a))
        pts_a = np.column_stack([rp * np.cos(ar), rp * np.sin(ar)])
        for k_p in range(len(pts_a) - 1):
            segs_draw.append([pts_a[k_p], pts_a[k_p + 1]])
            cols_draw.append(c_arc)
            lws_draw.append(lw_b)

        if s_dist < l_arc:
            # Actively budding laterally along the shoulder arc!
            bud_xs.append(pts_a[-1, 0])
            bud_ys.append(pts_a[-1, 1])
            bud_cs.append(c_stem)
        else:
            # Stage B: Radial outward shoot (`rp -> r_cur` along `dc`)
            f_stem = min(1.0, (s_dist - l_arc) / l_stem)
            r_cur = rp + f_stem * (rc - rp)
            rad_c = math.radians(dc)
            p_end = [r_cur * math.cos(rad_c), r_cur * math.sin(rad_c)]
            segs_draw.append([[rp * math.cos(rad_c), rp * math.sin(rad_c)], p_end])
            cols_draw.append(c_stem)
            lws_draw.append(lw_b)

            if u_b < 0.999:
                bud_xs.append(p_end[0])
                bud_ys.append(p_end[1])
                bud_cs.append(c_stem)
            elif br["is_leaf"]:
                # Record leaf arrival progress so its own Career/Final ring tiles bloom right on impact!
                bloom_u = smoothstep(min(1.0, (p - tc * 0.72) / 0.06))
                arrived_leaves[br["child"]] = max(0.25, bloom_u)

    if segs_draw:
        ax.add_collection(LineCollection(segs_draw, colors=cols_draw, linewidths=lws_draw, zorder=3))

    # Living dividing growth buds riding active branch tips!
    if bud_xs:
        b_glow = 42 if n_ag > 128 else 68
        b_core = 16 if n_ag > 128 else 26
        ax.scatter(bud_xs, bud_ys, s=b_glow, c=bud_cs, edgecolors="none", alpha=0.28, zorder=4.5)
        ax.scatter(bud_xs, bud_ys, s=b_core, c=bud_cs, edgecolors=th["node_edge"], linewidths=0.65, zorder=5)

    # Central `W_0` ancestral seed node
    ax.add_patch(Circle((0.0, 0.0), pg["r_w0_edge"], fc=th["panel_bg"], ec=th["txt_main"], lw=2.0, zorder=6))
    if clean:
        ax.scatter([0.0], [0.0], s=28, color=th["txt_main"], zorder=7)
    else:
        ax.text(0.0, 0.0, "$W_0$", ha="center", va="center", fontsize=12.5, fontweight="bold", color=th["txt_main"], zorder=7)

    # 3) Individual Career (inner) & Final-Role (outer) ring tiles bloom as each leaf branch lands!
    if arrived_leaves:
        d_step = (pg["deg_end"] - pg["deg_start"]) / max(1, n_ag - 1)
        hw = 0.46 * d_step
        w1, c1, w2, c2 = [], [], [], []
        for pos_k, aid in enumerate(pg["leaf_order"]):
            if aid not in arrived_leaves:
                continue
            bu = arrived_leaves[aid]
            dg = float(pg["leaf_degs"][pos_k])
            w_cur = 0.068 * bu
            w1.append(Wedge((0.0, 0.0), 0.977 + w_cur, dg - hw, dg + hw, width=w_cur))
            c1.append(roles[pg["career_roles"][aid]])
            if bu > 0.45:
                bu2 = (bu - 0.45) / 0.55
                w_cur2 = 0.068 * bu2
                w2.append(Wedge((0.0, 0.0), 1.054 + w_cur2, dg - hw, dg + hw, width=w_cur2))
                c2.append(roles[pg["final_roles"][aid]])
        if w1:
            ax.add_collection(PatchCollection(w1, facecolors=c1, edgecolors="none", zorder=4))
        if w2:
            ax.add_collection(PatchCollection(w2, facecolors=c2, edgecolors="none", zorder=4))

    # 4) Sister-distance spokes & Burnished Gold Formula-Author Stars
    if spoke_p > 0.01:
        d_sis = pg["d_sis"]
        smin, smax = float(np.min(d_sis)), float(np.max(d_sis))
        b_segs, b_cols = [], []
        ix, iy = [], []
        for pos_k, aid in enumerate(pg["leaf_order"]):
            dg = float(pg["leaf_degs"][pos_k])
            rad = math.radians(dg)
            rb0 = 1.138
            u_rel = (float(d_sis[aid]) - 0.82 * smin) / max(1e-6, smax - 0.82 * smin)
            rb1 = rb0 + spoke_p * 0.18 * max(0.08, u_rel)
            b_segs.append([[rb0 * math.cos(rad), rb0 * math.sin(rad)], [rb1 * math.cos(rad), rb1 * math.sin(rad)]])
            b_cols.append(roles[pg["career_roles"][aid]] if pg["disc_counts"][aid] > 0 else th["non_inv_spoke"])
            if pg["disc_counts"][aid] > 0 and star_p > 0.05:
                ix.append((rb1 + 0.028) * math.cos(rad))
                iy.append((rb1 + 0.028) * math.sin(rad))
        ax.add_collection(LineCollection(b_segs, colors=b_cols, linewidths=1.25 if n_ag > 128 else 2.0, zorder=4))
        if ix:
            s_star = 28.0 if n_ag > 128 else 44.0
            ax.scatter(ix, iy, s=s_star * star_p, marker="o", c=th["gold_fill"], edgecolors=th["gold_edge"], lw=0.75, zorder=6)

    ax.set_aspect("equal")
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.38, 1.38)

    if not clean:
        n_rounds_tree = float(b128["net"]["n_rounds"])
        t_equiv = n_rounds_tree * smoothstep(min(1.0, p / 0.76))
        rm_now = float(np.interp(t_equiv, b128["t_rounds"], b128["t_mantel"]))
        hdr_col = th["gold"] if star_p > 0.35 else th["txt_main"]
        if aspect == "16x9":
            draw_guild_dot_key(ax_hud, 4.5, 95.2, th, spacing=7.2, fontsize=11.0)
            ax_hud.text(95.5, 95.2, f"{n_ag}-Agent LoRA Phylogeny   •   Imprinting $r_M = {rm_now:.2f}$   •   ● Gold = Authors",
                        ha="right", va="center", fontsize=12.0, fontweight="bold", color=hdr_col)
        elif aspect == "1x1":
            draw_guild_dot_key(ax_hud, 4.0, 96.4, th, spacing=11.2, fontsize=9.2)
            ax_hud.text(50.0, 3.0, f"{n_ag}-Agent LoRA Phylogeny   •   Imprinting $r_M = {rm_now:.2f}$   •   ● Gold = Authors",
                        ha="center", va="center", fontsize=9.4, fontweight="bold", color=hdr_col)
        else:
            draw_guild_dot_key(ax_hud, 7.5, 93.5, th, spacing=21.5, fontsize=11.5)
            ax_hud.text(50.0, 6.8, f"{n_ag} LoRAs  •  Imprinting $r_M = {rm_now:.2f}$  •  ● Authors",
                        ha="center", va="center", fontsize=12.6, fontweight="bold", color=hdr_col)


# ==============================================================================
# PART 5 (13.5s): Swarm Discovery Law Building Up (54 Checkpoints)
# ==============================================================================

def render_part5_swarm_law(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
    fig.clf()
    bg = th["bg"]
    clean = bool(th.get("clean", False))
    fig.patch.set_facecolor(bg)
    ax_hud = fig.add_axes([0, 0, 1, 1], facecolor=bg, zorder=0)
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")

    if aspect == "16x9":
        ax = fig.add_axes([0.07, 0.08, 0.88, 0.85] if clean else [0.10, 0.13, 0.84, 0.78], facecolor=th["panel_bg"], zorder=2)
    else:
        ax = fig.add_axes([0.09, 0.20, 0.84, 0.62] if clean else [0.13, 0.22, 0.81, 0.60], facecolor=th["panel_bg"], zorder=2)

    iss_pts = data["iss_pts"]
    X_all = np.array([pt["phi"] for pt in iss_pts], dtype=np.float64)
    Y_all = np.array([pt["r2"] for pt in iss_pts], dtype=np.float64)
    A_ols = np.column_stack([X_all, np.ones_like(X_all)])
    w_ols, _, _, _ = np.linalg.lstsq(A_ols, Y_all, rcond=None)

    wave1_p = smoothstep(p / 0.22)
    wave2_p = smoothstep((p - 0.22) / 0.22)
    wave3_p = smoothstep((p - 0.44) / 0.26)
    line_p  = smoothstep((p - 0.55) / 0.20)

    by_lbl: dict[str, list[dict]] = {}
    for pt in iss_pts:
        by_lbl.setdefault(pt["label"], []).append(pt)

    for lbl, plist in by_lbl.items():
        w_id, col_g, mk_g, short_lbl = th["iss_groups"][lbl]
        wp = wave1_p if w_id == 1 else (wave2_p if w_id == 2 else wave3_p)
        if wp <= 0.01:
            continue
        n_vis = max(1, int(round(wp * len(plist))))
        sub = plist[:n_vis]
        xs = [q["phi"] for q in sub]
        ys = [q["r2"] for q in sub]
        if len(xs) > 1:
            ax.plot(xs, ys, "-", color=col_g, lw=1.45, alpha=0.42, zorder=3 + w_id)
        edge_pt = "#FFFFFF" if th["mode"] == "white" else th["bg"]
        if th["mode"] == "white" and lbl == "256×32R Distilled + Prune":
            edge_pt = th["gold_edge"]
        ax.scatter(xs, ys, s=118, marker=mk_g, color=col_g, edgecolors=edge_pt, linewidths=0.95,
                   alpha=0.95, label=short_lbl, zorder=4 + w_id)

    if line_p > 0.01:
        x_start = max(0.0, float(-w_ols[1] / w_ols[0]))
        x_end_full = min(float(np.max(X_all)) * 1.02, float((0.915 - w_ols[1]) / w_ols[0]))
        x_end = x_start + (x_end_full - x_start) * line_p
        if x_end > x_start + 1e-4:
            xg = np.linspace(x_start, x_end, 80)
            yg = w_ols[0] * xg + w_ols[1]
            ax.fill_between(xg, np.maximum(0.0, yg - 0.055), np.minimum(0.95, yg + 0.055),
                            color=th["law_band"], alpha=0.08, zorder=2)
            ax.plot(xg, yg, "--", color=th["law_line"], lw=2.8, alpha=0.92, zorder=8)

    if not clean:
        if wave1_p > 0.8:
            ax.text(0.18, 0.09, "No Shared Trunk", fontsize=11.5, fontweight="bold", color=th["crimson"])
        if wave3_p > 0.85:
            ax.text(0.05, 0.88, "$R^2 = 0.89$   (Leave-One-Run-Out $0.85$)", fontsize=14.5, fontweight="bold", color=th["roles"]["MICRO"])

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.03, 0.96)
    ax.grid(True, color=th["grid"], ls="--", alpha=0.85, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(th["spine"])
    ax.spines["bottom"].set_color(th["spine"])
    if clean:
        ax.tick_params(colors=th["spine"], labelbottom=False, labelleft=False)
    else:
        ax.tick_params(colors=th["txt_sub"], labelsize=11.5)
        ax.set_xlabel("Two-Factor Index  $\\mathcal{C}_{\\mathrm{trunk}}(t)\\,\\tanh(\\|\\Delta W\\|_F / 3)$",
                      fontsize=13.5, fontweight="bold", color=th["txt_main"], labelpad=8)
        ax.set_ylabel("Cumulative Best Law $R^2_{\\max}(t)$", fontsize=13.5, fontweight="bold", color=th["txt_main"], labelpad=8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", fontsize=10.5, frameon=True, facecolor=bg,
                      edgecolor=th["grid"], labelcolor=th["txt_main"])


# ==============================================================================
# Direct `ffmpeg` Raw-RGB Streaming Pipeline
# ==============================================================================

PARTS = [
    ("Part1_SwarmWorld_Interactions",  14.0, render_part1_interactions),
    ("Part2_Kymograph_and_LoRA_Flow",  16.0, render_part2_kymograph_and_lora_flow),
    ("Part3_Crystal_Stream_and_Ashby", 16.0, render_part3_crystal_stream_and_ashby),
    ("Part4_Growing_LoRA_Phylogeny",   16.5, render_part4_phylogeny),
    ("Part5_Swarm_Discovery_Law",      13.5, render_part5_swarm_law),
]


def open_ffmpeg_pipe(out_mp4: str, width: int, height: int, fps: int = 30) -> subprocess.Popen:
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart",
        out_mp4,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def fig_to_rgb_bytes(fig: plt.Figure, width: int, height: int) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = buf[:, :, :3].copy()
    if rgb.shape[1] != width or rgb.shape[0] != height:
        from PIL import Image
        rgb = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)
    return rgb


def render_aspect_suite(
    aspect: str,
    data: dict,
    out_dir: str,
    theme_mode: str = "white",
    fps: int = 30,
    preview_only: bool = False,
    clean: bool = False,
    res: str = "1080p",
) -> None:
    th = get_theme(theme_mode)
    th["clean"] = bool(clean)
    n_ag = int(data.get("n_agents", 128))
    ag_tag = "_256" if n_ag == 256 else ""
    tm_tag = "_White" if theme_mode == "white" else ("_Black" if theme_mode == "black" else "")
    cl_tag = "_Clean" if clean else ""
    res_tag = "_4K" if res == "4k" else ""
    suffix = f"{ag_tag}{tm_tag}{cl_tag}{res_tag}"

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

    only_part = data.get("_only_part")
    parts_run = [pt for pt in PARTS if (not only_part or pt[0] == only_part)]

    if preview_only:
        os.makedirs(out_dir, exist_ok=True)
        for idx, (slug, _, fn_part) in enumerate(parts_run):
            p_hero = 0.86
            fn_part(fig, aspect, p_hero, (idx + 0.85) / len(PARTS), data, th)
            out_png = os.path.join(out_dir, f"Preview_{slug}{suffix}_{aspect}.png")
            fig.savefig(out_png, dpi=dpi_val, facecolor=th["bg"])
            print(f"Saved preview keyframe -> {out_png}", flush=True)
        plt.close(fig)
        return

    if only_part:
        os.makedirs(out_dir, exist_ok=True)
        for slug, dur_s, fn_part in parts_run:
            n_f = int(round(dur_s * fps))
            clip_mp4 = os.path.join(out_dir, f"{slug}{suffix}_{aspect}.mp4")
            clip_proc = open_ffmpeg_pipe(clip_mp4, width, height, fps=fps)
            print(f"[{theme_mode}:{aspect}:res={res}] Rendering standalone {slug} ({n_f} frames = {dur_s:.1f}s)...", flush=True)
            for f_k in range(n_f):
                p_loc = float(f_k) / float(max(1, n_f - 1))
                fn_part(fig, aspect, p_loc, p_loc, data, th)
                rgb = fig_to_rgb_bytes(fig, width, height)
                assert clip_proc.stdin is not None
                clip_proc.stdin.write(rgb.tobytes())
            assert clip_proc.stdin is not None
            clip_proc.stdin.close()
            clip_proc.wait()
            print(f"=== SAVED STANDALONE CLIP -> {clip_mp4} ===", flush=True)
        plt.close(fig)
        return

    master_mp4 = os.path.join(out_dir, f"Swarm_Dynamics{ag_tag}{tm_tag}{cl_tag}_Full_Film{res_tag}_{aspect}.mp4")
    master_proc = open_ffmpeg_pipe(master_mp4, width, height, fps=fps)

    n_fade = 18  # smooth 0.6-second crossfade between parts
    total_frames = sum(int(round(dur * fps)) for _, dur, _ in PARTS)
    global_f = 0
    prev_tail: np.ndarray | None = None

    for slug, dur_s, fn_part in PARTS:
        n_f = int(round(dur_s * fps))
        clip_mp4 = os.path.join(out_dir, f"{slug}{suffix}_{aspect}.mp4")
        clip_proc = open_ffmpeg_pipe(clip_mp4, width, height, fps=fps)
        print(f"[{theme_mode}:{aspect}] Rendering {slug} ({n_f} frames = {dur_s:.1f}s)...", flush=True)

        for f_k in range(n_f):
            p_loc = float(f_k) / float(max(1, n_f - 1))
            g_p = float(global_f) / float(max(1, total_frames - 1))
            fn_part(fig, aspect, p_loc, g_p, data, th)
            rgb = fig_to_rgb_bytes(fig, width, height)

            assert clip_proc.stdin is not None
            clip_proc.stdin.write(rgb.tobytes())

            assert master_proc.stdin is not None
            if prev_tail is not None and f_k < n_fade:
                alpha = float(f_k + 1) / float(n_fade + 1)
                blended = ((1.0 - alpha) * prev_tail.astype(np.float32) + alpha * rgb.astype(np.float32)).astype(np.uint8)
                master_proc.stdin.write(blended.tobytes())
            else:
                master_proc.stdin.write(rgb.tobytes())

            if f_k == n_f - 1:
                prev_tail = rgb.copy()
            global_f += 1

        assert clip_proc.stdin is not None
        clip_proc.stdin.close()
        clip_proc.wait()
        print(f"  -> Saved standalone clip: {clip_mp4}", flush=True)

    assert master_proc.stdin is not None
    master_proc.stdin.close()
    master_proc.wait()
    plt.close(fig)
    print(f"=== SAVED MASTER [{theme_mode}:{aspect}] FILM -> {master_mp4} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures/social_media")
    ap.add_argument("--n-agents", choices=["128", "256", "both"], default="128")
    ap.add_argument("--aspect", choices=["16x9", "9x16", "1x1", "both", "all"], default="both")
    ap.add_argument("--theme", choices=["white", "dark", "black", "both"], default="white")
    ap.add_argument("--res", choices=["1080p", "4k"], default="1080p")
    ap.add_argument("--clean", action="store_true", help="Render pure wordless dynamics without text/legends")
    ap.add_argument("--only-part", default=None, help="Render only a single standalone part slug (e.g. Part4_Growing_LoRA_Phylogeny)")
    ap.add_argument("--master-only", action="store_true", help="Skip writing 5 per-act standalone clips when only master film is needed")
    ap.add_argument("--fps", type=int, default=30)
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
        data = load_all_movie_data(n_agents=n_ag)
        data["_master_only"] = bool(args.master_only)
        data["_only_part"] = args.only_part
        for tm in themes:
            for asp in aspects:
                render_aspect_suite(
                    asp, data, args.out_dir, theme_mode=tm, fps=args.fps,
                    preview_only=args.preview_keyframes, clean=args.clean, res=args.res,
                )


if __name__ == "__main__":
    main()
