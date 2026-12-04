#!/usr/bin/env python3
"""
Pure-Visual, Minimal-Text, Title-Free Swarm Dynamics Film Renderer
(Gallery-White & Refined Dark Editions — Classy Mineral & Metallic Swatch)

Design Philosophy (per Prof. Buehler):
  - Clean Gallery-White (`#FFFFFF`) canvas by default (plus optional refined Dark edition).
  - Classy, expressive fine-art mineral & metallic palette:
      * EXP   : Venetian Terracotta (`#C84B31`)
      * MICRO : Deep Viridian Teal  (`#1B7F6E`)
      * THEO  : Prussian Sapphire   (`#1F567D`)
      * PRED  : Imperial Aubergine  (`#7A3E65`)
      * GOLD  : Burnished Ochre     (`#C68B2C` / `#E0A83B`)
  - 3D Atomistic Oracle (`Part 3`) rendered as an authentic crystallographic ball-and-stick
    metallic lattice (Brushed Copper, Steel-Slate Pd, Platinum Pewter, Gunmetal-Teal Ni)
    with nearest-neighbor coordination bonds, 3-layer shaded spheres, depth fog, and an
    Alizarin Crimson interstitial short-contact strain bond.
  - NO top titles, NO banner headers, NO bulky text boxes; 92-96% full-bleed visuals with
    generous 2.5-3.5s climax holds across all 5 sequences (~72s at 30 fps).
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
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Circle, Wedge
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from render_swarmworld_network_and_coevolution_v7 import ROLE_ORDER
from plot_lora_phylogenetic_trees_128_and_256 import (
    compute_54checkpoint_iss_model,
    compute_phylo_bundle,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})


def get_theme(mode: str = "white") -> dict[str, Any]:
    """Returns a cohesive fine-art mineral & crystallographic metallic palette."""
    if mode == "white":
        roles = {
            "EXP":   "#C84B31",  # Venetian Terracotta
            "MICRO": "#1B7F6E",  # Deep Viridian Teal
            "THEO":  "#1F567D",  # Prussian Sapphire
            "PRED":  "#7A3E65",  # Imperial Aubergine
        }
        matrix_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "gallery_prussian_terracotta",
            ["#1B4965", "#669BBC", "#F6F5F0", "#DE7A5E", "#9B2226"],
        )
        return {
            "mode": "white",
            "bg": "#FFFFFF",
            "panel_bg": "#FFFFFF",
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
            "tether_rgba": (0.12, 0.34, 0.49, 0.34),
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
            "matrix_cmap": matrix_cmap,
            "matrix_div": "#334155",
            "elems": {
                29: "#C85A3A",  # Cu: Burnished Venetian Copper
                46: "#2B5B84",  # Pd: Prussian Cobalt Steel
                78: "#C8B69B",  # Pt: Warm Champagne Platinum
                28: "#2E7B70",  # Ni: Deep Verdigris Mineral Teal
                79: "#C8963E",  # Au: Antique Gold
                47: "#AEB6BF",  # Ag: Sterling Silver
                13: "#7F9BB3",  # Al: Anodized Slate
                45: "#5E738B",  # Rh
                23: "#6D597A",  # V
                41: "#457B9D",  # Nb
                73: "#577590",  # Ta
                42: "#8D5B4C",  # Mo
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
        matrix_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "obsidian_prussian_terracotta",
            ["#4A89B0", "#1D3549", "#10141B", "#8C3B2B", "#D96B43", "#E6B85C"],
        )
        return {
            "mode": "dark",
            "bg": "#0D1117",
            "panel_bg": "#121821",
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
            "tether_rgba": (0.36, 0.63, 0.78, 0.34),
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
            "matrix_cmap": matrix_cmap,
            "matrix_div": "#E2E8F0",
            "elems": {
                29: "#D46948",  # Cu: Burnished Venetian Copper
                46: "#4A82B0",  # Pd: Prussian Cobalt Steel
                78: "#D2C2AA",  # Pt: Warm Champagne Platinum
                28: "#389185",  # Ni: Deep Verdigris Mineral Teal
                79: "#D8A648",  # Au: Antique Gold
                47: "#C2C9D2",  # Ag: Sterling Silver
                13: "#8FAAC2",
                45: "#7288A1",
                23: "#856E94",
                41: "#5B90B3",
                73: "#6C8BA6",
                42: "#A36E5E",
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


# ==============================================================================
# Preload & Precompute All Real Trajectories Once
# ==============================================================================

def load_all_movie_data() -> dict[str, Any]:
    pkl_candidates = [
        "results/swarm_splits_840.pkl",
        "/Users/mbuehler/.gemini/antigravity/brain/e72a6720-6817-4ffa-b08e-26ee9bc9d89b/scratch/swarm_splits_840.pkl",
    ]
    pkl_path = next((p for p in pkl_candidates if os.path.exists(p)), None)
    if pkl_path is None:
        raise FileNotFoundError("Could not find swarm_splits_840.pkl")
    sp = pickle.load(open(pkl_path, "rb"))
    u_perp = sp["test_u_perp"]
    c_int = next((r for r in u_perp if float(r.get("c_int", 0)) >= 0.008), u_perp[0])
    c_void = next((r for r in u_perp if float(r.get("c_vac", 0)) >= 0.025), u_perp[1])
    c_mpea = next((r for r in u_perp if len(r.get("spec", {}).get("composition", {})) >= 3), u_perp[2])

    r128 = next(iter(json.load(open("results/overnight_v7_N128_R48_results.json"))["runs"].values()))
    r256 = next(iter(json.load(open("results/overnight_v7_N256_R32_results.json"))["runs"].values()))
    b128 = compute_phylo_bundle(r128)
    b256 = compute_phylo_bundle(r256)

    net256 = b256["net"]
    C256 = net256["C_lora"]
    n256 = net256["n_ag"]
    T256 = net256["n_rounds"]

    def _dbl_center(M: np.ndarray) -> np.ndarray:
        return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + float(M.mean())

    A_off = C256[-1].copy()
    np.fill_diagonal(A_off, 0.0)
    ev, evec = np.linalg.eigh(_dbl_center(A_off))
    V_top = evec[:, np.argsort(ev)[::-1][:2]]
    u_fin = V_top / (np.linalg.norm(V_top, axis=1, keepdims=True) + 1e-8)

    W_xy_256 = np.zeros((T256 + 1, n256, 2), dtype=np.float64)
    r_trunk_ring = 1.85
    for t_i, st in enumerate(r256["trajectory"]):
        norms_t = np.array(st.get("personal_weight_geometry", {}).get("agent_frob_norms", [0.0] * n256), dtype=np.float64)
        if t_i == 0:
            angs0 = np.linspace(0.0, 2.0 * math.pi, n256, endpoint=False)
            W_xy_256[0] = 0.35 * r_trunk_ring * np.column_stack([np.cos(angs0), np.sin(angs0)])
        elif np.max(norms_t) > 1e-6:
            Ct = C256[t_i].copy()
            np.fill_diagonal(Ct, 0.0)
            pj = np.einsum("ij,jk->ik", _dbl_center(Ct), V_top)
            pn = np.linalg.norm(pj, axis=1, keepdims=True)
            dt = np.where(pn > 1e-7, pj / np.maximum(pn, 1e-7), u_fin)
            af = float(t_i) / float(T256)
            bl = (1.0 - 0.55 * af) * dt + (0.55 * af) * u_fin
            bl /= (np.linalg.norm(bl, axis=1, keepdims=True) + 1e-8)
            rad_i = r_trunk_ring + norms_t[:, None]
            W_xy_256[t_i] = bl * rad_i

    net128 = b128["net"]
    n128 = net128["n_ag"]
    T128 = net128["n_rounds"]
    final_roles_128 = net128["roles_t"][-1]
    final_norms_128 = b128["norms_final"]
    sort_128 = sorted(range(n128), key=lambda i: (ROLE_ORDER.index(final_roles_128[i]), -float(final_norms_128[i])))

    Z_cos_128 = np.zeros((T128 + 1, n128, n128), dtype=np.float64)
    rng_noise = np.random.default_rng(7)
    Z_cos_128[0] = rng_noise.normal(0.0, 0.16, size=(n128, n128))
    Z_cos_128[0] = 0.5 * (Z_cos_128[0] + Z_cos_128[0].T)
    np.fill_diagonal(Z_cos_128[0], 0.0)

    for t_i in range(1, T128 + 1):
        Cs = net128["C_lora"][t_i][np.ix_(sort_128, sort_128)].copy()
        np.fill_diagonal(Cs, np.nan)
        ov = Cs[np.isfinite(Cs)]
        med = float(np.median(ov)) if ov.size else 0.0
        iqr = (float(np.percentile(ov, 75) - np.percentile(ov, 25)) if ov.size else 1.0) + 1e-8
        Zm = (Cs - med) / (iqr / 1.349)
        np.fill_diagonal(Zm, 0.0)
        mat_scale = min(1.0, float(t_i) / 4.0)
        Z_cos_128[t_i] = mat_scale * Zm

    phylo_geom_128 = precompute_polar_tree_geometry(b128)
    iss_pts = compute_54checkpoint_iss_model()

    return {
        "crystals": [c_int, c_void, c_mpea],
        "r128": r128,
        "r256": r256,
        "b128": b128,
        "b256": b256,
        "W_xy_256": W_xy_256,
        "r_trunk_ring": r_trunk_ring,
        "Z_cos_128": Z_cos_128,
        "sort_128": sort_128,
        "phylo_geom_128": phylo_geom_128,
        "iss_pts": iss_pts,
    }


def precompute_polar_tree_geometry(bundle: dict) -> dict:
    """Precomputes theme-agnostic polar tree topology (`role_tag` resolved per theme at render time)."""
    n_ag = bundle["n_ag"]
    Z = bundle["Z_ward"]
    leaf_order = bundle["leaf_order"]
    career_roles = bundle["career_roles"]
    final_roles = bundle["final_roles"]
    d_sis = bundle["d_sis"]
    disc_counts = bundle["disc_counts"]
    act_hubs = sorted(bundle["net"]["active_hub_agents_t"][-1])

    deg_start, deg_end = 10.0, 350.0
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

    r_root, r_tip = 0.11, 0.96
    root_nid = n_ag + len(Z) - 1
    node_r: dict[int, float] = {root_nid: r_root}
    for s_i in range(len(Z) - 1, -1, -1):
        nid = n_ag + s_i
        rp = node_r[nid]
        for ch in ordered_children[nid]:
            node_r[ch] = r_tip if ch < n_ag else rp + (r_tip - rp) / float(H_rem[ch] + 1.05)

    def clade_tag(nid: int) -> str:
        rs = node_desc_roles[nid]
        if len(rs) == 1:
            return next(iter(rs))
        if "EXP" not in rs:
            return "ANALYTIC"
        return "ANCESTRAL"

    arcs, stems = [], []
    stems.append((0.0, r_root, node_deg[root_nid], "ROOT", 2.5))
    for s_i in range(len(Z)):
        nid = n_ag + s_i
        c1, c2 = ordered_children[nid]
        rn = node_r[nid]
        d1, d2 = node_deg[c1], node_deg[c2]
        lw_v = 2.3 if rn < 0.44 else (1.55 if rn < 0.74 else 1.05)
        arcs.append((rn, d1, d2, clade_tag(nid), lw_v))
        for ch in (c1, c2):
            stems.append((rn, node_r[ch], node_deg[ch], clade_tag(ch), lw_v))

    return {
        "deg_start": deg_start, "deg_end": deg_end,
        "leaf_degs": leaf_degs, "leaf_order": leaf_order,
        "arcs": arcs, "stems": stems, "r_tip": r_tip,
        "career_roles": career_roles, "final_roles": final_roles,
        "d_sis": d_sis, "disc_counts": disc_counts, "act_hubs": act_hubs,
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
# PART 1 (14.5s): SwarmWorld Interaction Dynamics & Traveling Citation Pulses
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

    if aspect == "16x9":
        ax = fig.add_axes([0.04, 0.06, 0.92, 0.88], facecolor=bg, zorder=2)
    else:
        ax = fig.add_axes([0.03, 0.13, 0.94, 0.74], facecolor=bg, zorder=2)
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
        top_nb = np.argsort(-W_now, axis=1)[:, :3]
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

    # Directed epistemic citation arcs + traveling mineral/gold signal comets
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
            tail_col = c_arc if th["mode"] == "white" else "#FFFFFF"
            ax.plot(b_pts[max(0, idx_head - 5) : idx_head + 1, 0],
                    b_pts[max(0, idx_head - 5) : idx_head + 1, 1],
                    color=tail_col, lw=2.5, alpha=0.88, zorder=5)

    if pulse_x:
        ax.scatter(pulse_x, pulse_y, s=[s * 2.1 for s in pulse_s], c=pulse_c, edgecolors="none", alpha=0.22, zorder=5)
        head_fill = "#FFFDF8" if th["mode"] == "white" else "#FFFFFF"
        ax.scatter(pulse_x, pulse_y, s=pulse_s, c=head_fill, edgecolors=pulse_c, linewidths=2.0, zorder=6)

    node_s = 56.0 + 26.0 * np.clip(hub_now, 0.0, 5.5)
    ax.scatter(pos_now[:, 0], pos_now[:, 1], s=node_s * 2.3, c=cols_now, edgecolors="none", alpha=0.14, zorder=4)
    ax.scatter(pos_now[:, 0], pos_now[:, 1], s=node_s, c=cols_now, edgecolors=th["node_edge"], linewidths=0.95, zorder=5)

    act_hubs = sorted(net["active_hub_agents_t"][r_idx])
    if act_hubs:
        if th["mode"] == "white":
            ax.scatter(pos_now[act_hubs, 0], pos_now[act_hubs, 1], s=node_s[act_hubs] * 2.05, marker="D",
                       c=th["hub_outer"], edgecolors="none", alpha=0.85, zorder=6)
        ax.scatter(pos_now[act_hubs, 0], pos_now[act_hubs, 1], s=node_s[act_hubs] * 1.75, marker="D",
                   c=[cols_now[i] for i in act_hubs], edgecolors="#FFFFFF", linewidths=1.35, zorder=7)

    new_aids = sorted(net["new_disc_agents_t"][r_idx])
    if new_aids:
        rip = 1.0 + 1.8 * ((p * 9.0) % 1.0)
        ax.scatter(pos_now[new_aids, 0], pos_now[new_aids, 1], s=node_s[new_aids] * 2.5 * rip,
                   facecolors="none", edgecolors=th["gold"], linewidths=2.1, alpha=0.88, zorder=8)

    ax.set_aspect("equal")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)

    r2_pk = max(float(s.get("law_r2", 0.028)) for s in traj[: r_idx + 1])
    sv_b = min([float(s.get("ood_law_mae_GPa", 6.89)) for s in traj[: r_idx + 1]] or [6.89])
    if aspect == "16x9":
        draw_guild_dot_key(ax_hud, 4.5, 95.2, th, spacing=7.2, fontsize=11.0)
        ax_hud.text(95.5, 95.2, f"t = {r_idx:02d} / {n_rounds}   •   R² = {r2_pk:.2f}   •   {sv_b:.2f} GPa",
                    ha="right", va="center", fontsize=12.5, fontweight="bold", color=th["txt_main"])
    else:
        draw_guild_dot_key(ax_hud, 7.5, 93.5, th, spacing=21.5, fontsize=11.5)
        ax_hud.text(50.0, 6.8, f"Round {r_idx:02d} / {n_rounds}   •   Law R² = {r2_pk:.2f}   •   {sv_b:.2f} GPa",
                    ha="center", va="center", fontsize=13.5, fontweight="bold", color=th["txt_main"])


# ==============================================================================
# PART 2 (15.0s): Dual-Scale LoRA Evolution (Shared SVD Trunk + 256 Personal LoRAs)
# ==============================================================================

def render_part2_dual_lora(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
    fig.clf()
    bg = th["bg"]
    roles = th["roles"]
    fig.patch.set_facecolor(bg)
    ax_hud = fig.add_axes([0, 0, 1, 1], facecolor=bg, zorder=0)
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")

    if aspect == "16x9":
        ax = fig.add_axes([0.04, 0.06, 0.92, 0.88], facecolor=bg, zorder=2)
    else:
        ax = fig.add_axes([0.03, 0.13, 0.94, 0.74], facecolor=bg, zorder=2)
    ax.axis("off")

    r256 = data["r256"]
    net = data["b256"]["net"]
    W_xy = data["W_xy_256"]
    r_trunk = data["r_trunk_ring"]
    n_ag = net["n_ag"]
    n_rounds = net["n_rounds"]
    traj = r256["trajectory"]

    tv = float(n_rounds) * smoothstep(min(1.0, p / 0.80))
    r_idx = min(n_rounds, int(round(tv)))
    w_now = interp_arr(W_xy, tv)
    cur_roles = net["roles_t"][r_idx]
    cols_now = [roles[r] for r in cur_roles]

    max_rad = float(np.max(np.linalg.norm(W_xy, axis=-1))) * 1.08

    for fr in (0.45, 0.72, 0.96):
        ax.add_patch(Circle((0.0, 0.0), fr * max_rad, color=th["grid"], fill=False, ls=":", lw=1.05, zorder=1))

    # Central 24-mode SVD-Distilled Shared Trunk (`dW_SVD`)
    trunk_growth = smoothstep(min(1.0, tv / 4.0))
    ax.add_patch(Circle((0.0, 0.0), r_trunk, fc=th["trunk_fill"], ec=th["trunk_main"], lw=2.1, alpha=0.96, zorder=5))
    ax.add_patch(Circle((0.0, 0.0), r_trunk * 1.08, fc="none", ec=th["trunk_main"], lw=1.0, ls="--", alpha=0.45, zorder=4))

    n_modes = 24
    w_bars, c_bars = [], []
    for m_k in range(n_modes):
        ang_m = 360.0 * m_k / n_modes + 18.0 * p
        sv_rel = math.exp(-m_k / 11.0) * trunk_growth * (0.86 + 0.14 * math.sin(8.0 * math.pi * p + 0.5 * m_k))
        r_in = 0.68
        r_out = r_in + (r_trunk - 0.78) * sv_rel
        w_bars.append(Wedge((0.0, 0.0), r_out, ang_m - 4.8, ang_m + 4.8, width=max(0.05, r_out - r_in)))
        c_bars.append(th["trunk_main"] if m_k % 2 == 0 else th["trunk_alt"])
    ax.add_collection(PatchCollection(w_bars, facecolors=c_bars, edgecolors="none", alpha=0.90, zorder=6))
    ax.add_patch(Circle((0.0, 0.0), 0.63, fc=th["trunk_core"], ec=th["trunk_main"], lw=1.5, zorder=7))
    ax.text(0.0, 0.0, "Shared\nTrunk", ha="center", va="center", fontsize=8.4,
            fontweight="bold", color=th["trunk_main"], zorder=8)

    act_h = sorted(net["active_hub_agents_t"][r_idx])
    if act_h and tv > 0.5:
        tether_segs = []
        for aid in act_h:
            pt = w_now[aid]
            norm_p = max(1e-6, float(np.linalg.norm(pt)))
            rim_pt = pt * (r_trunk / norm_p)
            tether_segs.append([rim_pt, pt])
        ax.add_collection(LineCollection(tether_segs, colors=[th["tether_rgba"]], linewidths=1.15, linestyles="--", zorder=2))

    tail_ts = np.linspace(max(0.0, tv - 4.2), tv, 11)
    tail_w = np.stack([interp_arr(W_xy, tt) for tt in tail_ts], axis=0)
    segs_t, cols_t, lws_t = [], [], []
    for i in range(n_ag):
        rgb = matplotlib.colors.to_rgb(cols_now[i])
        for k_s in range(len(tail_ts) - 1):
            frac_k = (k_s + 1) / float(len(tail_ts))
            segs_t.append([tail_w[k_s, i], tail_w[k_s + 1, i]])
            cols_t.append((*rgb, 0.06 + 0.48 * (frac_k ** 1.55)))
            lws_t.append(0.75 + 1.15 * frac_k)
    if segs_t:
        ax.add_collection(LineCollection(segs_t, colors=cols_t, linewidths=lws_t, zorder=3))

    ax.scatter(w_now[:, 0], w_now[:, 1], s=86, c=cols_now, edgecolors="none", alpha=0.14, zorder=4)
    ax.scatter(w_now[:, 0], w_now[:, 1], s=38, c=cols_now, edgecolors=th["node_edge"], lw=0.75, zorder=5)
    if act_h:
        if th["mode"] == "white":
            ax.scatter(w_now[act_h, 0], w_now[act_h, 1], s=132, marker="D",
                       c=th["hub_outer"], edgecolors="none", alpha=0.85, zorder=6)
        ax.scatter(w_now[act_h, 0], w_now[act_h, 1], s=108, marker="D",
                   c=[cols_now[i] for i in act_h], edgecolors="#FFFFFF", lw=1.25, zorder=7)

    ax.set_aspect("equal")
    ax.set_xlim(-max_rad, max_rad)
    ax.set_ylim(-max_rad, max_rad)

    w_neff = float(traj[r_idx].get("personal_weight_geometry", {}).get("n_eff_personal_weights", 0.0))
    if aspect == "16x9":
        draw_guild_dot_key(ax_hud, 4.5, 95.2, th, spacing=7.2, fontsize=11.0)
        ax_hud.text(95.5, 95.2, f"Shared Trunk (24 SVD modes)  +  {w_neff:.0f} / 256 Orthogonal LoRAs",
                    ha="right", va="center", fontsize=12.2, fontweight="bold", color=th["txt_main"])
    else:
        draw_guild_dot_key(ax_hud, 7.5, 93.5, th, spacing=21.5, fontsize=11.5)
        ax_hud.text(50.0, 6.8, f"Shared Trunk (24 modes)  +  {w_neff:.0f}/256 LoRAs",
                    ha="center", va="center", fontsize=13.0, fontweight="bold", color=th["txt_main"])


# ==============================================================================
# PART 3 (13.5s): Crystallographic 3D Atomistic Oracle + Live 128x128 LoRA Matrix
# ==============================================================================

def render_part3_crystal_and_matrix(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
    fig.clf()
    bg = th["bg"]
    roles = th["roles"]
    fig.patch.set_facecolor(bg)
    ax_hud = fig.add_axes([0, 0, 1, 1], facecolor=bg, zorder=0)
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")

    if aspect == "16x9":
        ax_cr = fig.add_axes([0.04, 0.08, 0.44, 0.82], facecolor=bg, zorder=2)
        ax_mx = fig.add_axes([0.53, 0.10, 0.41, 0.78], facecolor=bg, zorder=2)
    else:
        ax_cr = fig.add_axes([0.06, 0.51, 0.88, 0.39], facecolor=bg, zorder=2)
        ax_mx = fig.add_axes([0.11, 0.11, 0.78, 0.38], facecolor=bg, zorder=2)

    # --- Side A: Crystallographic Ball-and-Stick 3D Metallic Lattice (`ALCHEMI`) ---
    crystals = data["crystals"]
    rec = crystals[2]  # Continuous 180-deg rotation of 4-element MPEA defect supercell (no mid-scene jump cut)
    s3d = rec["_struct_3d"]
    pos = np.asarray(s3d["pos"], dtype=np.float64)
    cell = np.asarray(s3d["cell"], dtype=np.float64)
    z_nums = np.asarray(s3d["z_nums"], dtype=int)
    dist_mat = np.asarray(s3d["dist_mat"], dtype=np.float64)

    center = 0.5 * (cell[0] + cell[1] + cell[2])
    pts = pos - center
    az = math.radians(26.0 + 148.0 * p)
    el = math.radians(21.5 + 5.5 * math.sin(2.0 * math.pi * p))
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)

    def _p3(P: np.ndarray):
        x1 = ca * P[:, 0] - sa * P[:, 1]
        y1 = sa * P[:, 0] + ca * P[:, 1]
        z1 = P[:, 2]
        y2 = ce * y1 - se * z1
        dp = se * y1 + ce * z1
        sc = 36.0 / np.maximum(18.0, 36.0 - dp)
        return x1 * sc, y2 * sc, dp

    # Unit-cell wireframe with depth-sorted back/front architectural lines
    cf = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64)
    cx, cy, cdp = _p3(cf @ cell - center)
    c_mid_dp = float(np.median(cdp))
    for u, v in [(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7)]:
        is_front = (0.5 * (cdp[u] + cdp[v])) >= c_mid_dp
        ax_cr.plot(
            [cx[u], cx[v]], [cy[u], cy[v]],
            color=th["cell_front"] if is_front else th["cell_back"],
            lw=1.25 if is_front else 0.9,
            ls="-" if is_front else "--",
            zorder=6 if is_front else 1,
        )

    px, py, pdp = _p3(pts)
    ord_p = np.argsort(pdp)
    dn = (pdp - float(np.min(pdp))) / max(1e-5, float(np.max(pdp) - np.min(pdp)))

    # Nearest-neighbor coordination lattice bonds (non-PBC Euclidean < 2.95 Å so no wrap-around lines)
    diff_3d = pts[:, None, :] - pts[None, :, :]
    euclid_d = np.linalg.norm(diff_3d, axis=-1)
    iu_b, ju_b = np.where(np.triu((euclid_d > 0.5) & (euclid_d < 2.92), k=1))
    if len(iu_b) > 0:
        b_segs, b_cols = [], []
        brgb = th["bond_rgb"]
        for a_i, b_i in zip(iu_b, ju_b):
            d_avg = 0.5 * (dn[a_i] + dn[b_i])
            b_segs.append([[px[a_i], py[a_i]], [px[b_i], py[b_i]]])
            b_cols.append((*brgb, 0.10 + 0.28 * d_avg))
        ax_cr.add_collection(LineCollection(b_segs, colors=b_cols, linewidths=0.95, zorder=2))

    # 3-layer shaded metallic atoms with smooth atmospheric depth cueing!
    sz = 96.0 + 122.0 * dn
    body_cols = []
    rim_cols = []
    for idx_atom in ord_p:
        base_hex = th["elems"].get(int(z_nums[idx_atom]), "#6C8BA6")
        depth_w = 0.44 + 0.56 * float(dn[idx_atom])
        body_cols.append(blend_with_bg(base_hex, bg, depth_w))
        rim_cols.append(blend_with_bg(th["atom_edge"], bg, 0.35 + 0.55 * float(dn[idx_atom])))

    # Layer 1: metallic body + crisp ambient rim
    ax_cr.scatter(
        px[ord_p], py[ord_p],
        s=sz[ord_p], c=body_cols, edgecolors=rim_cols, linewidths=0.85, zorder=4,
    )
    # Layer 2: warm inner luster
    ax_cr.scatter(
        px[ord_p] - 0.055, py[ord_p] + 0.055,
        s=sz[ord_p] * 0.42, c="#FFFFFF", edgecolors="none", alpha=0.18, zorder=4.5,
    )
    # Layer 3: tight studio specular highlight
    ax_cr.scatter(
        px[ord_p] - 0.105, py[ord_p] + 0.105,
        s=sz[ord_p] * 0.13, c="#FFFFFF", edgecolors="none", alpha=0.58, zorder=5,
    )

    # Highlight shortest interstitial / strain pair contact (`d_min`) in Alizarin Crimson + Burnished Gold!
    iu = np.triu_indices(len(pos), k=1)
    # Pick shortest direct 3D pair inside the supercell so the strain vector connects visible neighbors
    euclid_upper = euclid_d[iu]
    mk = int(np.argmin(euclid_upper))
    ai, aj = int(iu[0][mk]), int(iu[1][mk])
    ax_cr.plot([px[ai], px[aj]], [py[ai], py[aj]], color=th["crimson"], lw=3.2, zorder=7)
    pulse_ring = 1.0 + 0.18 * math.sin(10.0 * math.pi * p)
    ax_cr.scatter(
        [px[ai], px[aj]], [py[ai], py[aj]],
        s=285.0 * pulse_ring, facecolors="none", edgecolors=th["gold"], lw=2.1, zorder=8,
    )

    m_ext = max(7.5, float(np.max(np.abs(np.concatenate([cx, cy])))) * 1.14)
    ax_cr.set_aspect("equal")
    ax_cr.set_xlim(-m_ext, m_ext)
    ax_cr.set_ylim(-m_ext, m_ext)
    ax_cr.axis("off")

    # Subtle metallic element swatch caption right beneath the 3D crystal
    elem_names = {29: "Cu", 46: "Pd", 78: "Pt", 28: "Ni", 79: "Au", 47: "Ag"}
    present_z = [int(z) for z in np.unique(z_nums) if int(z) in elem_names]
    comp_label = "–".join(elem_names[z] for z in present_z)

    # --- Side B: Live 128x128 Personal LoRA Alignment Matrix (`t = 0 -> 48`) ---
    Z_cos = data["Z_cos_128"]
    T128 = len(Z_cos) - 1
    tv = float(T128) * smoothstep(min(1.0, p / 0.80))
    Z_now = interp_arr(Z_cos, tv)

    ax_mx.imshow(Z_now, cmap=th["matrix_cmap"], vmin=-2.3, vmax=2.8, aspect="equal", interpolation="nearest")

    final_roles = data["b128"]["net"]["roles_t"][-1]
    sorted_r = [final_roles[i] for i in data["sort_128"]]
    cum = 0
    for g_nm in ROLE_ORDER:
        cnt = sorted_r.count(g_nm)
        if cnt > 0:
            mid = cum + cnt / 2.0 - 0.5
            ax_mx.text(-3.2, mid, g_nm, ha="right", va="center", fontsize=9.5, fontweight="bold",
                       color=roles[g_nm], clip_on=False)
            if cum + cnt < len(sorted_r):
                ax_mx.axhline(cum + cnt - 0.5, color=th["matrix_div"], ls="--", lw=0.85, alpha=0.50)
                ax_mx.axvline(cum + cnt - 0.5, color=th["matrix_div"], ls="--", lw=0.85, alpha=0.50)
        cum += cnt

    ax_mx.set_xticks([])
    ax_mx.set_yticks([])
    for sp_v in ax_mx.spines.values():
        sp_v.set_color(th["spine"])
        sp_v.set_linewidth(1.2)

    r_idx = min(T128, int(round(tv)))
    if aspect == "16x9":
        ax_hud.text(26.0, 6.0, f"3D Atomistic Oracle  ({comp_label} Lattice)", ha="center", va="center",
                    fontsize=11.5, fontweight="bold", color=th["txt_sub"])
        ax_hud.text(73.5, 6.0, f"128×128 LoRA Alignment Matrix  (t = {r_idx:02d} / {T128})", ha="center", va="center",
                    fontsize=11.5, fontweight="bold", color=th["txt_main"])
    else:
        ax_hud.text(50.0, 93.5, f"3D Atomistic Oracle ({comp_label})  +  LoRA Matrix", ha="center", va="center",
                    fontsize=12.5, fontweight="bold", color=th["txt_main"])
        ax_hud.text(50.0, 6.5, f"Round {r_idx:02d} / {T128}   •   121 / 128 Distinct Specialist Brains",
                    ha="center", va="center", fontsize=12.5, fontweight="bold", color=th["gold"])


# ==============================================================================
# PART 4 (15.5s): Growing Circular LoRA Phylogenetic Tree (`W_0 -> Tips`)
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

    if aspect == "16x9":
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90], facecolor=bg, zorder=2)
    else:
        ax = fig.add_axes([0.03, 0.13, 0.94, 0.74], facecolor=bg, zorder=2)
    ax.axis("off")

    b128 = data["b128"]
    pg = data["phylo_geom_128"]
    n_ag = b128["n_ag"]
    r_tip = pg["r_tip"]

    r_front = r_tip * smoothstep(min(1.0, p / 0.50))
    ring_p = smoothstep((p - 0.48) / 0.15)
    spoke_p = smoothstep((p - 0.62) / 0.15)

    for r_g in (0.30, 0.52, 0.74, r_tip):
        if r_front >= r_g * 0.85:
            th_rad = np.deg2rad(np.linspace(pg["deg_start"], pg["deg_end"], 180))
            ax.plot(r_g * np.cos(th_rad), r_g * np.sin(th_rad), color=th["grid"], lw=0.9, ls=":", zorder=1)

    segs_draw, cols_draw, lws_draw = [], [], []
    for r0, r1, deg, tag, lw in pg["stems"]:
        if r_front <= r0:
            continue
        rc = min(r1, r_front)
        rad = math.radians(deg)
        segs_draw.append([[r0 * math.cos(rad), r0 * math.sin(rad)], [rc * math.cos(rad), rc * math.sin(rad)]])
        cols_draw.append(resolve_clade_color(tag, th))
        lws_draw.append(lw * 1.15)

    for rn, d1, d2, tag, lw in pg["arcs"]:
        if r_front < rn:
            continue
        n_a = max(4, int((d2 - d1) / 1.8) + 2)
        ar = np.deg2rad(np.linspace(d1, d2, n_a))
        pts = np.column_stack([rn * np.cos(ar), rn * np.sin(ar)])
        col_resolved = resolve_clade_color(tag, th)
        for k_p in range(len(pts) - 1):
            segs_draw.append([pts[k_p], pts[k_p + 1]])
            cols_draw.append(col_resolved)
            lws_draw.append(lw * 1.15)

    if segs_draw:
        ax.add_collection(LineCollection(segs_draw, colors=cols_draw, linewidths=lws_draw, zorder=3))

    ax.add_patch(Circle((0.0, 0.0), 0.105, fc=th["panel_bg"], ec=th["txt_main"], lw=1.9, zorder=6))
    ax.text(0.0, 0.0, "$W_0$", ha="center", va="center", fontsize=12.5, fontweight="bold", color=th["txt_main"], zorder=7)

    if ring_p > 0.01:
        n_show = max(1, int(round(ring_p * n_ag)))
        d_step = (pg["deg_end"] - pg["deg_start"]) / max(1, n_ag - 1)
        hw = 0.46 * d_step
        w1, c1, w2, c2 = [], [], [], []
        for pos_k in range(n_show):
            aid = pg["leaf_order"][pos_k]
            dg = float(pg["leaf_degs"][pos_k])
            w1.append(Wedge((0.0, 0.0), 1.045, dg - hw, dg + hw, width=0.068))
            c1.append(roles[pg["career_roles"][aid]])
            w2.append(Wedge((0.0, 0.0), 1.122, dg - hw, dg + hw, width=0.068))
            c2.append(roles[pg["final_roles"][aid]])
        ax.add_collection(PatchCollection(w1, facecolors=c1, edgecolors="none", zorder=4))
        ax.add_collection(PatchCollection(w2, facecolors=c2, edgecolors="none", zorder=4))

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
            if pg["disc_counts"][aid] > 0 and spoke_p > 0.50:
                ix.append((rb1 + 0.028) * math.cos(rad))
                iy.append((rb1 + 0.028) * math.sin(rad))
        ax.add_collection(LineCollection(b_segs, colors=b_cols, linewidths=2.0, zorder=4))
        if ix:
            ax.scatter(ix, iy, s=42, marker="o", c=th["gold_fill"], edgecolors=th["gold_edge"], lw=0.85, zorder=6)

    ax.set_aspect("equal")
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.38, 1.38)

    t_equiv = 48.0 * smoothstep(min(1.0, p / 0.76))
    rm_now = float(np.interp(t_equiv, b128["t_rounds"], b128["t_mantel"]))
    hdr_col = th["gold"] if spoke_p > 0.5 else th["txt_main"]
    if aspect == "16x9":
        draw_guild_dot_key(ax_hud, 4.5, 95.2, th, spacing=7.2, fontsize=11.0)
        ax_hud.text(95.5, 95.2, f"LoRA Weight Tree   •   Role–Weight $r_M = {rm_now:.2f}$   •   ● Gold = Authors",
                    ha="right", va="center", fontsize=12.0, fontweight="bold", color=hdr_col)
    else:
        draw_guild_dot_key(ax_hud, 7.5, 93.5, th, spacing=21.5, fontsize=11.5)
        ax_hud.text(50.0, 6.8, f"LoRA Weight Tree  •  Role–Weight $r_M = {rm_now:.2f}$  •  ● Authors",
                    ha="center", va="center", fontsize=12.8, fontweight="bold", color=hdr_col)


# ==============================================================================
# PART 5 (13.5s): Swarm Discovery Law Building Up (54 Checkpoints)
# ==============================================================================

def render_part5_swarm_law(fig: plt.Figure, aspect: str, p: float, _g: float, data: dict, th: dict) -> None:
    fig.clf()
    bg = th["bg"]
    fig.patch.set_facecolor(bg)
    ax_hud = fig.add_axes([0, 0, 1, 1], facecolor=bg, zorder=0)
    ax_hud.set_xlim(0, 100)
    ax_hud.set_ylim(0, 100)
    ax_hud.axis("off")

    if aspect == "16x9":
        ax = fig.add_axes([0.10, 0.13, 0.84, 0.78], facecolor=th["panel_bg"], zorder=2)
    else:
        ax = fig.add_axes([0.13, 0.22, 0.81, 0.60], facecolor=th["panel_bg"], zorder=2)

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

    if wave1_p > 0.8:
        ax.text(0.18, 0.09, "No Shared Trunk", fontsize=11.5, fontweight="bold", color=th["crimson"])
    if wave3_p > 0.85:
        ax.text(0.05, 0.88, "$R^2 = 0.89$   (Leave-One-Run-Out $0.85$)", fontsize=14.5, fontweight="bold", color=th["roles"]["MICRO"])

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.03, 0.96)
    ax.grid(True, color=th["grid"], ls="--", alpha=0.85, zorder=0)
    ax.tick_params(colors=th["txt_sub"], labelsize=11.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(th["spine"])
    ax.spines["bottom"].set_color(th["spine"])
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
    ("Part1_SwarmWorld_Interactions", 14.5, render_part1_interactions),
    ("Part2_Dual_LoRA_Evolution",     15.0, render_part2_dual_lora),
    ("Part3_Crystal_LoRA_Matrix",     13.5, render_part3_crystal_and_matrix),
    ("Part4_Growing_LoRA_Phylogeny",  15.5, render_part4_phylogeny),
    ("Part5_Swarm_Discovery_Law",     13.5, render_part5_swarm_law),
]


def open_ffmpeg_pipe(out_mp4: str, width: int, height: int, fps: int = 30) -> subprocess.Popen:
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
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
) -> None:
    th = get_theme(theme_mode)
    suffix = "_White" if theme_mode == "white" else ""
    width, height = (1920, 1080) if aspect == "16x9" else (1080, 1920)
    figsize = (16.0, 9.0) if aspect == "16x9" else (9.0, 16.0)
    fig = plt.figure(figsize=figsize, dpi=120)

    if preview_only:
        os.makedirs(out_dir, exist_ok=True)
        for idx, (slug, _, fn_part) in enumerate(PARTS):
            p_hero = 0.86
            fn_part(fig, aspect, p_hero, (idx + 0.85) / len(PARTS), data, th)
            out_png = os.path.join(out_dir, f"Preview_{slug}{suffix}_{aspect}.png")
            fig.savefig(out_png, dpi=120, facecolor=th["bg"])
            print(f"Saved preview keyframe -> {out_png}", flush=True)
        plt.close(fig)
        return

    master_mp4 = os.path.join(out_dir, f"Swarm_Dynamics{suffix}_Full_Film_{aspect}.mp4")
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
    ap.add_argument("--aspect", choices=["16x9", "9x16", "both"], default="both")
    ap.add_argument("--theme", choices=["white", "dark", "both"], default="white")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--preview-keyframes", action="store_true")
    args = ap.parse_args()

    if not shutil.which("ffmpeg") and not args.preview_keyframes:
        raise RuntimeError("ffmpeg is required for MP4 encoding")

    data = load_all_movie_data()
    themes = ["white", "dark"] if args.theme == "both" else [args.theme]
    aspects = ["16x9", "9x16"] if args.aspect == "both" else [args.aspect]
    for tm in themes:
        for asp in aspects:
            render_aspect_suite(asp, data, args.out_dir, theme_mode=tm, fps=args.fps, preview_only=args.preview_keyframes)


if __name__ == "__main__":
    main()
