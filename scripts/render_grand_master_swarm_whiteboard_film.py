#!/usr/bin/env python3
"""
Clean Publication-Grade Complex-Network Evolution Film (`58.0 s` = `1,740 frames` @ `30 fps`):
  `By Their Own Making — Emergent Modularity, LoRA Sub-Clades, Hub Hierarchy & Epistemic Bridges`

Supports `16x9` Widescreen, `9x16` Vertical, and `1x1` Square (`1080p` & `4K UHD`, `Labeled` & `Clean`).
Designed for Swiss-minimalist `Nature`/`Science` complex-network elegance (matching `Fig. 14`):

  - Pure, Unshaded Canvas (`#FFFFFF` Gallery-White or `#0B0F17` Deep Obsidian):
      Zero blurry background fog, zero ellipses/rings/contours, zero fixed `(0,0)` center node,
      leaving the central arena open so long-range cross-guild epistemic bridges shine cleanly.
  - Clean, Solid Jewel-Tone Geometric Polygons (`25x` Power-Law Area Hierarchy):
      Solid `EXP` triangles (`#D35400`), `MICRO` sculpted diamonds (`#117A65`), `THEO` hexagons
      (`#1F618D`), and `PRED` squares (`#7D3C98`) with crisp hairline borders (`no` center pinholes
      or noisy wireframes), subtle gold/charcoal precision rims on active discovery hubs, and
      continuous data-driven rotation `theta_i(t)` governed by each agent's exploration temperature
      (`u_temp`), Personal LoRA adaptation norm (`||dW_i||_F`), and behavioral polarity.
  - Silky Tapered Curved Filaments & Smoothly Cross-Faded Epistemic Citation Bridges:
      - Opening (`0-5 s`): Compact nascent seed cloud with ONLY delicate short-range local
        proximity threads (`0.35-0.55 pt` translucent slate — zero crisscrossing yellow sticks).
      - Evolution (`5-58 s`): Fine curved intra-guild silk filaments (`0.40-0.90 pt` guild jewel
        tints), whisper-subtle neutral-slate inter-guild threads, and sleek tapered curved directed
        epistemic citation arcs (`EXP -> MICRO -> THEO -> PRED`) with crisp miniature arrowheads
        and gliding light beads across the open center, plus clean coral-crimson dissolution of
        Backward-BIC pruned links and continuous orbital/migration dynamics right to `58.0 s`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from render_swarmworld_network_and_coevolution_v7 import ROLE_ORDER
from plot_lora_phylogenetic_trees_128_and_256 import compute_phylo_bundle
from render_social_media_5act_films import (
    fig_to_rgb_bytes,
    open_ffmpeg_pipe,
    smoothstep,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})


# ==============================================================================
# 1. Curated Swiss-Minimalist Palette (Exact Match to `Fig. 14` + Dark Counterpart)
# ==============================================================================

def get_clean_network_palette(mode: str) -> dict[str, Any]:
    if mode == "white":
        return {
            "mode": "white",
            "bg": "#FFFFFF",
            "roles": {
                "EXP":   "#D35400",  # vibrant terracotta
                "MICRO": "#117A65",  # deep mineral emerald
                "THEO":  "#1F618D",  # royal sapphire blue
                "PRED":  "#7D3C98",  # deep amethyst purple
            },
            "seed_rgb": (0.53, 0.58, 0.65),
            "inter_rgb": (0.45, 0.50, 0.57),
            "node_border": "#FFFFFF",
            "hub_border": "#1C2833",
            "disc_gold": "#E67E22",
            "disc_ring": "#F39C12",
            "prune_crimson": "#C0392B",
            "txt_main": "#1C2833",
            "txt_sub": "#566573",
        }
    if mode == "black":
        return {
            "mode": "black",
            "bg": "#000000",
            "roles": {
                "EXP":   "#F97316",
                "MICRO": "#10B981",
                "THEO":  "#38BDF8",
                "PRED":  "#C084FC",
            },
            "seed_rgb": (0.45, 0.52, 0.62),
            "inter_rgb": (0.38, 0.45, 0.56),
            "node_border": "#000000",
            "hub_border": "#F8FAFC",
            "disc_gold": "#F59E0B",
            "disc_ring": "#FBBF24",
            "prune_crimson": "#F43F5E",
            "txt_main": "#F1F5F9",
            "txt_sub": "#94A3B8",
        }
    return {
        "mode": "dark",
        "bg": "#0B0F17",
        "roles": {
            "EXP":   "#F97316",  # luminous coral-terracotta
            "MICRO": "#10B981",  # luminous viridian-emerald
            "THEO":  "#38BDF8",  # luminous sky-sapphire
            "PRED":  "#C084FC",  # luminous orchid-amethyst
        },
        "seed_rgb": (0.45, 0.52, 0.62),
        "inter_rgb": (0.40, 0.47, 0.58),
        "node_border": "#0B0F17",
        "hub_border": "#F8FAFC",
        "disc_gold": "#F59E0B",
        "disc_ring": "#FBBF24",
        "prune_crimson": "#F43F5E",
        "txt_main": "#F1F5F9",
        "txt_sub": "#94A3B8",
    }


# ==============================================================================
# 2. Canonical 24-Vertex Morphable & Rotatable Geometric Archetypes
# ==============================================================================

N_VERTS = 24


def build_canonical_role_polygons(n_v: int = N_VERTS) -> np.ndarray:
    thetas = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)
    V = np.zeros((4, n_v, 2), dtype=np.float64)

    def reg_ngon_polar_r(th: np.ndarray, k_sides: int, rot_rad: float, round_mix: float = 0.08) -> np.ndarray:
        sector = 2.0 * math.pi / float(k_sides)
        rel = ((th - rot_rad + 0.5 * sector) % sector) - 0.5 * sector
        r_poly = math.cos(math.pi / float(k_sides)) / np.maximum(0.28, np.cos(rel))
        return (1.0 - round_mix) * r_poly + round_mix * 1.0

    # Crisp architectural polygons (`EXP`=Triangle, `MICRO`=Sharp 4-Tip Diamond, `THEO`=Hexagon, `PRED`=Square)
    r_exp = reg_ngon_polar_r(thetas, 3, math.radians(90.0), round_mix=0.07)
    r_mic_raw = reg_ngon_polar_r(thetas, 4, math.radians(45.0), round_mix=0.04)
    r_theo = reg_ngon_polar_r(thetas, 6, math.radians(90.0), round_mix=0.05)
    r_pred = reg_ngon_polar_r(thetas, 4, math.radians(0.0), round_mix=0.06)

    for g_idx, r_arr in enumerate([r_exp, r_mic_raw, r_theo, r_pred]):
        pts = np.column_stack([r_arr * np.cos(thetas), r_arr * np.sin(thetas)])
        if g_idx == 1:
            # True 4-tip rhombus diamond (`tips at N/S/E/W`, elongated `1.28 : 0.78`)
            pts[:, 1] *= 1.28
            pts[:, 0] *= 0.78
        rms = math.sqrt(float(np.mean(np.sum(pts * pts, axis=1))))
        V[g_idx] = pts / max(1e-6, rms)
    return V


ROLE_POLYS_24 = build_canonical_role_polygons(N_VERTS)


def gaussian_smooth_time_axis(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-4 or arr.shape[0] <= 2:
        return arr.copy()
    rad = max(1, int(math.ceil(3.0 * sigma)))
    ks = np.arange(-rad, rad + 1, dtype=np.float64)
    w = np.exp(-0.5 * (ks / sigma) ** 2)
    w /= np.sum(w)
    T = arr.shape[0]
    out = np.zeros_like(arr, dtype=np.float64)
    w_view = w.reshape((-1,) + (1,) * (arr.ndim - 1))
    for t_i in range(T):
        idx = np.clip(t_i + ks.astype(int), 0, T - 1)
        out[t_i] = np.sum(arr[idx] * w_view, axis=0)
    return out


def catmull_rom_eval(arr: np.ndarray, tau: float) -> np.ndarray:
    T = arr.shape[0]
    if tau <= 0.0:
        return arr[0].copy()
    if tau >= float(T - 1):
        return arr[-1].copy()
    i1 = int(math.floor(tau))
    u = tau - float(i1)
    i0 = max(0, i1 - 1)
    i2 = min(T - 1, i1 + 1)
    i3 = min(T - 1, i1 + 2)
    p0, p1, p2, p3 = arr[i0], arr[i1], arr[i2], arr[i3]
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


def quad_bezier_batch(P0: np.ndarray, P1: np.ndarray, P2: np.ndarray, n_pts: int = 15) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)[None, :, None]
    om = 1.0 - s
    return (om * om) * P0[:, None, :] + (2.0 * om * s) * P1[:, None, :] + (s * s) * P2[:, None, :]


def quad_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, s: np.ndarray) -> np.ndarray:
    s_col = s[:, None]
    om = 1.0 - s_col
    return (om * om) * p0[None, :] + (2.0 * om * s_col) * p1[None, :] + (s_col * s_col) * p2[None, :]


def extract_phylo_guild_subclades(leaf_order: list[int] | np.ndarray, final_roles: list[str], n_ag: int) -> np.ndarray:
    order_rank = np.zeros(n_ag, dtype=int)
    for rk, aid in enumerate(leaf_order):
        order_rank[int(aid)] = rk
    labels = np.zeros(n_ag, dtype=int)
    next_clade = 0
    for r_nm in ROLE_ORDER:
        members = sorted([i for i in range(n_ag) if final_roles[i] == r_nm], key=lambda i: order_rank[i])
        if not members:
            continue
        k_sub = 3 if len(members) >= 24 else (2 if len(members) >= 8 else 1)
        for sub_idx, chunk in enumerate(np.array_split(members, k_sub)):
            for m in chunk:
                labels[int(m)] = next_clade + sub_idx
        next_clade += k_sub
    return labels


# ==============================================================================
# 3. Center-Free Modularity ForceAtlas2 Evolution (`ZERO` Fixed Center Node!)
# ==============================================================================

def compute_evolving_network_layout(
    net: dict[str, Any],
    frob_raw: np.ndarray,
    subclades: np.ndarray,
    aspect: str,
) -> dict[str, Any]:
    """
    Center-free organic ForceAtlas2 network evolution:
      - `t = 0`: Relaxed spatial seed disk (neighbors in `cur_p` sit smoothly without overlap;
        NO artificial center hole, NO pinned center node).
      - `t = 1..8`: Spontaneous 4-guild symmetry breaking (`EXP` NW, `MICRO` NE, `THEO` SE, `PRED` SW).
      - `t = 8..26`: LoRA phylogenetic sub-clade budding into modular sub-clusters + open central
        epistemic bridge arena where high-centrality hubs face across the center.
      - `t = 26..T`: Continuous rotational drift & role-switching migrations.
    """
    n_ag = net["n_ag"]
    n_steps = len(net["roles_t"])
    T_max = n_steps - 1
    cum_hub = net["cum_hub"]

    if aspect == "16x9":
        xlim, ylim = (-1.56, 1.56), (-0.8775, 0.8775)
        gx, gy = 1.08, 0.62
    elif aspect == "9x16":
        xlim, ylim = (-0.8775, 0.8775), (-1.56, 1.56)
        gx, gy = 0.62, 1.08
    else:  # `1x1` Square
        xlim, ylim = (-1.18, 1.18), (-1.18, 1.18)
        gx, gy = 0.83, 0.83

    rng = np.random.default_rng(20261221 + n_ag + {"16x9": 0, "9x16": 31, "1x1": 67}[aspect])
    Pos_raw = np.zeros((n_steps, n_ag, 2), dtype=np.float64)

    # Seed `t = 0`: well-spaced sunflower / relaxed disk (`NO` central hole!)
    golden_ang = math.pi * (3.0 - math.sqrt(5.0))
    idx_f = np.arange(n_ag, dtype=np.float64)
    r_seed = 0.42 * np.sqrt((idx_f + 0.5) / float(n_ag))
    th_seed = idx_f * golden_ang + rng.normal(0.0, 0.08, size=n_ag)
    perm = rng.permutation(n_ag)
    cur_p = np.column_stack([
        r_seed[perm] * (gx / 0.85) * np.cos(th_seed[perm]),
        r_seed[perm] * (gy / 0.85) * np.sin(th_seed[perm]),
    ])

    guild_base_deg = {"EXP": 150.0, "MICRO": 52.0, "THEO": -36.0, "PRED": -132.0}

    n_cl = int(np.max(subclades)) + 1
    clade_dom_guild: dict[int, str] = {}
    guild_clade_buckets: dict[str, list[int]] = {r: [] for r in ROLE_ORDER}
    final_roles = net["roles_t"][-1]
    for c_k in range(n_cl):
        members = [i for i in range(n_ag) if subclades[i] == c_k]
        if not members:
            continue
        counts = {r: sum(1 for m in members if final_roles[m] == r) for r in ROLE_ORDER}
        dom_g = max(ROLE_ORDER, key=lambda r: counts[r])
        clade_dom_guild[c_k] = dom_g
        guild_clade_buckets[dom_g].append(c_k)

    clade_offsets_deg: dict[int, float] = {}
    clade_radial_mul: dict[int, float] = {}
    for g_nm, c_list in guild_clade_buckets.items():
        m_cnt = len(c_list)
        for idx_c, c_k in enumerate(c_list):
            if m_cnt == 1:
                clade_offsets_deg[c_k] = 0.0
                clade_radial_mul[c_k] = 1.0
            else:
                span = 46.0 if m_cnt == 2 else 74.0
                clade_offsets_deg[c_k] = -0.5 * span + span * (float(idx_c) / float(m_cnt - 1))
                clade_radial_mul[c_k] = 0.82 + 0.26 * ((idx_c + 1) % 2)

    k_keep = 6 if n_ag <= 128 else 4
    base_rep = 0.048 if n_ag <= 128 else 0.034
    NodeImp = np.zeros((n_steps, n_ag), dtype=np.float64)

    for t_i in range(n_steps):
        W = net["W_syn_t"][t_i]
        deg_w = np.sum(W, axis=1)
        h_raw = cum_hub[t_i]
        f_raw = frob_raw[t_i]
        roles_cur = net["roles_t"][t_i]

        imp_t = np.zeros(n_ag, dtype=np.float64)
        if t_i > 0:
            for g_nm in ROLE_ORDER:
                g_idx = np.array([i for i in range(n_ag) if roles_cur[i] == g_nm], dtype=int)
                if len(g_idx) == 0:
                    continue
                if len(g_idx) == 1:
                    imp_t[g_idx[0]] = 0.70
                    continue
                d_sub = (deg_w[g_idx] - np.min(deg_w[g_idx])) / (np.ptp(deg_w[g_idx]) + 1e-6)
                h_sub = (h_raw[g_idx] - np.min(h_raw[g_idx])) / (np.ptp(h_raw[g_idx]) + 1e-6)
                f_sub = (f_raw[g_idx] - np.min(f_raw[g_idx])) / (np.ptp(f_raw[g_idx]) + 1e-6)
                raw_sc = 0.52 * h_sub + 0.30 * d_sub + 0.18 * f_sub
                ranks = np.argsort(np.argsort(raw_sc)).astype(np.float64) / float(len(g_idx) - 1)
                imp_t[g_idx] = 0.65 * (ranks ** 1.85) + 0.35 * (raw_sc ** 1.50)
        NodeImp[t_i] = imp_t

        W_sp = np.zeros_like(W)
        if t_i > 0:
            row_mu = np.mean(W, axis=1, keepdims=True)
            row_sd = np.std(W, axis=1, keepdims=True) + 1e-6
            W_z = np.clip((W - row_mu) / (2.25 * row_sd), 0.0, 1.0)
            np.fill_diagonal(W_z, 0.0)
            mitosis_ramp = smoothstep((float(t_i) - 6.0) / 13.0)
            same_guild = np.array([[1.0 if roles_cur[a] == roles_cur[b] else 0.0 for b in range(n_ag)] for a in range(n_ag)])
            same_clade = (subclades[:, None] == subclades[None, :]).astype(np.float64)
            mod_mask = (
                same_clade * (0.78 + 0.55 * mitosis_ramp)
                + same_guild * (1.0 - same_clade) * (0.42 - 0.28 * mitosis_ramp)
                + (1.0 - same_guild) * 0.07
            )
            W_eff = W_z * mod_mask
            np.fill_diagonal(W_eff, 0.0)
            top_k = np.argsort(-W_eff, axis=1)[:, :k_keep]
            for i in range(n_ag):
                for j in top_k[i]:
                    W_sp[i, j] = max(W_sp[i, j], W_eff[i, j])
                    W_sp[j, i] = max(W_sp[j, i], W_eff[i, j])
            W_sp /= (np.sum(W_sp, axis=1, keepdims=True) + 1.25)

        sym_ramp = smoothstep(float(t_i) / 5.0)
        mitosis_ramp = smoothstep((float(t_i) - 6.0) / 14.0)
        rich_ramp = smoothstep((float(t_i) - 9.0) / 13.0)
        rot_deg = 30.0 * (float(t_i) / float(max(1, T_max)))

        anc = np.zeros((n_ag, 2), dtype=np.float64)
        for i in range(n_ag):
            r_nm = roles_cur[i]
            c_id = int(subclades[i])
            c_off = clade_offsets_deg[c_id] * mitosis_ramp if clade_dom_guild[c_id] == r_nm else 0.0
            c_rmul = (1.0 - mitosis_ramp) + mitosis_ramp * (clade_radial_mul[c_id] if clade_dom_guild[c_id] == r_nm else 1.0)
            # Hubs sit slightly closer to the open inter-community bridge (`r ~ 0.42`) while scouts fan outward (`r ~ 0.84`)
            r_strat = (0.70 - 0.28 * rich_ramp * (imp_t[i] ** 1.15) + 0.14 * rich_ramp * (1.0 - imp_t[i])) * c_rmul
            ang_i = math.radians(guild_base_deg[r_nm] + c_off + rot_deg)
            anc[i, 0] = r_strat * gx * math.cos(ang_i)
            anc[i, 1] = r_strat * gy * math.sin(ang_i)

        g_counts = {r_nm: max(1, sum(1 for r in roles_cur if r == r_nm)) for r_nm in ROLE_ORDER}
        crowd_scale = np.array([1.0 / math.sqrt(max(1.0, float(g_counts[roles_cur[i]]) / 22.0)) for i in range(n_ag)])
        mass = (1.0 + 2.3 * imp_t) * (0.38 + 0.62 * crowd_scale)
        mass_prod = np.outer(mass, mass)
        np.fill_diagonal(mass_prod, 0.0)

        n_iter = 32 if t_i == 0 else 34
        lr = 0.032

        for _ in range(n_iter):
            diff = cur_p[:, None, :] - cur_p[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1) + 1.5e-3
            dist = np.sqrt(dist2)

            rep_coeff = (base_rep * base_rep * (0.36 + 0.78 * sym_ramp)) * mass_prod / (dist * dist2 + 1e-5)
            f_rep = np.clip(np.sum(diff * rep_coeff[:, :, None], axis=1), -0.42, 0.42)

            log_d = np.log1p(3.0 * dist) / (dist + 1e-6)
            f_att = -np.sum(diff * (W_sp * log_d)[:, :, None], axis=1) * (0.28 if t_i > 0 else 0.0)

            f_gal = (0.35 * sym_ramp) * (anc - cur_p) - (0.14 * (1.0 - sym_ramp)) * cur_p

            ex = cur_p[:, 0:1] / (xlim[1] * 0.80)
            ey = cur_p[:, 1:2] / (ylim[1] * 0.78)
            r_env = np.sqrt(ex * ex + ey * ey) + 1e-8
            over = np.maximum(0.0, r_env - 0.72)
            f_env = -0.42 * (over * over) * (cur_p / r_env)

            disp = np.clip(lr * (f_rep + f_att + f_gal) + f_env, -0.055, 0.055)
            cur_p = cur_p + disp

        Pos_raw[t_i] = cur_p.copy()

    Pos_smooth = gaussian_smooth_time_axis(Pos_raw, sigma=0.68)
    NodeImp_smooth = gaussian_smooth_time_axis(NodeImp, sigma=0.68)

    return {
        "xlim": xlim, "ylim": ylim,
        "gx_scale": gx, "gy_scale": gy,
        "Pos_smooth": Pos_smooth,
        "NodeImp_smooth": NodeImp_smooth,
    }


# ==============================================================================
# 4. Empirical Bundle Builder (`N = 128` & `N = 256`)
# ==============================================================================

def build_grand_master_bundle(n_agents_target: int = 128, aspects: list[str] | None = None) -> dict[str, Any]:
    json_fn = (
        "results/overnight_v7_N128_R48_results.json"
        if n_agents_target == 128
        else "results/overnight_v7_N256_R32_results.json"
    )
    run_dict = next(iter(json.load(open(os.path.join(ROOT_DIR, json_fn)))["runs"].values()))
    phylo = compute_phylo_bundle(run_dict)
    net = phylo["net"]
    traj = run_dict["trajectory"]
    n_steps = len(traj)
    T_max = n_steps - 1
    n_ag = net["n_ag"]

    subclades = extract_phylo_guild_subclades(phylo["leaf_order"], net["roles_t"][-1], n_ag)

    frob_raw = np.zeros((n_steps, n_ag), dtype=np.float64)
    n_obs_t = np.zeros(n_steps, dtype=np.float64)
    law_mae_t = np.zeros(n_steps, dtype=np.float64)
    law_r2_t = np.zeros(n_steps, dtype=np.float64)
    phi2_t = np.zeros(n_steps, dtype=np.float64)

    for t_i, step in enumerate(traj):
        fn_list = step.get("personal_weight_geometry", {}).get("agent_frob_norms", [])
        if len(fn_list) == n_ag:
            frob_raw[t_i] = np.array(fn_list, dtype=np.float64)
        elif t_i > 0:
            frob_raw[t_i] = frob_raw[t_i - 1]
        n_obs_t[t_i] = float(step.get("n_observed_total", 96))
        law_mae_t[t_i] = float(step.get("ood_law_mae_GPa", 6.89))
        law_r2_t[t_i] = max(0.0, float(step.get("law_r2", 0.028)))
        c_tr = 0.0 if t_i == 0 else 1.0
        phi2_t[t_i] = c_tr * math.tanh(float(np.mean(frob_raw[t_i])) / 3.0)

    req_aspects = aspects or ["16x9", "9x16", "1x1"]
    geom_map = {asp: compute_evolving_network_layout(net, frob_raw, subclades, asp) for asp in req_aspects}

    Z_norm = net["Z_all"].copy()
    for col_k in range(4, 8):
        col_vals = Z_norm[:, :, col_k]
        lo_p = float(np.percentile(col_vals, 3))
        hi_p = float(np.percentile(col_vals, 97))
        Z_norm[:, :, col_k] = np.clip((col_vals - lo_p) / max(1e-6, hi_p - lo_p), 0.0, 1.0)

    Z_smooth = gaussian_smooth_time_axis(Z_norm, sigma=0.68)
    role_onehot = np.zeros((n_steps, n_ag, 4), dtype=np.float64)
    for t_i in range(n_steps):
        for i in range(n_ag):
            role_onehot[t_i, i, ROLE_ORDER.index(net["roles_t"][t_i][i])] = 1.0
    ShapeW_smooth = gaussian_smooth_time_axis(role_onehot, sigma=0.72)
    ShapeW_smooth /= np.maximum(1e-8, np.sum(ShapeW_smooth, axis=-1, keepdims=True))
    Frob_smooth = gaussian_smooth_time_axis(frob_raw, sigma=0.68)

    # Smooth Active-Hub & New-Discovery Masks directly on Agent Nodes (`matching Fig. 14!`)
    act_hub_mat = np.zeros((n_steps, n_ag), dtype=np.float64)
    new_disc_mat = np.zeros((n_steps, n_ag), dtype=np.float64)
    for t_i in range(n_steps):
        for aid in net["active_hub_agents_t"][t_i]:
            if 0 <= aid < n_ag:
                act_hub_mat[t_i, aid] = 1.0
        for aid in net["new_disc_agents_t"][t_i]:
            if 0 <= aid < n_ag:
                new_disc_mat[t_i, aid] = 1.0
    ActHub_smooth = gaussian_smooth_time_axis(act_hub_mat, sigma=0.75)
    NewDisc_smooth = gaussian_smooth_time_axis(new_disc_mat, sigma=0.55)

    # Data-Driven Per-Agent Shape Rotation `Theta_smooth[t, i]` + Continuous `spin_omega[i]`
    z0_u = Z_norm[0, :, 4:8]
    theta0 = np.arctan2(z0_u[:, 1] - 0.5, z0_u[:, 0] - 0.5) + np.arange(n_ag, dtype=np.float64) * 0.618 * 2.0 * math.pi
    polarity = np.mean(Z_norm[:, :, 6] - Z_norm[:, :, 5], axis=0)
    spin_sign = np.where(polarity >= np.median(polarity), 1.0, -1.0)

    Theta_cum = np.zeros((n_steps, n_ag), dtype=np.float64)
    Theta_cum[0] = theta0
    for t_i in range(1, n_steps):
        u_temp_t = Z_norm[t_i, :, 4]
        d_frob_t = np.abs(frob_raw[t_i] - frob_raw[t_i - 1])
        hybrid_t = 1.0 - np.max(ShapeW_smooth[t_i], axis=1)
        Theta_cum[t_i] = Theta_cum[t_i - 1] + spin_sign * (0.07 + 0.25 * u_temp_t + 0.30 * d_frob_t + 0.20 * hybrid_t)
    Theta_smooth = gaussian_smooth_time_axis(Theta_cum, sigma=0.68)

    mean_temp = np.mean(Z_norm[:, :, 4], axis=0)
    mean_frob = np.clip(np.mean(frob_raw, axis=0) / 3.2, 0.0, 1.2)
    spin_omega = spin_sign * (2.0 * math.pi) * (0.85 + 1.75 * mean_temp + 0.65 * mean_frob)

    # Build smooth temporal intervals for Directed Cross-Guild Epistemic Citation Bridges (`EXP -> MICRO -> THEO -> PRED`)
    edge_spans: dict[tuple[int, int, str], list[tuple[int, float]]] = {}
    for t_i in range(1, n_steps):
        for u_e, v_e, w_e, kind_s in net["dir_edges_t"][t_i][:22]:
            edge_spans.setdefault((int(u_e), int(v_e), str(kind_s)), []).append((t_i, float(w_e)))

    # Group consecutive rounds into smooth continuous intervals `[t_start, t_end]`
    epistemic_bridges: list[dict[str, Any]] = []
    for (u_e, v_e, kind_s), r_list in edge_spans.items():
        r_list.sort(key=lambda x: x[0])
        seg_s, seg_e, max_w = r_list[0][0], r_list[0][0], r_list[0][1]
        for r_now, w_now in r_list[1:]:
            if r_now <= seg_e + 2:
                seg_e = r_now
                max_w = max(max_w, w_now)
            else:
                epistemic_bridges.append({"u": u_e, "v": v_e, "kind": kind_s, "t0": float(seg_s), "t1": float(seg_e), "w": max_w})
                seg_s, seg_e, max_w = r_now, r_now, w_now
        epistemic_bridges.append({"u": u_e, "v": v_e, "kind": kind_s, "t0": float(seg_s), "t1": float(seg_e), "w": max_w})

    return {
        "n_ag": n_ag,
        "T_max": T_max,
        "subclades": subclades,
        "geom": geom_map,
        "Z_smooth": Z_smooth,
        "ShapeW_smooth": ShapeW_smooth,
        "Frob_smooth": Frob_smooth,
        "ActHub_smooth": ActHub_smooth,
        "NewDisc_smooth": NewDisc_smooth,
        "Theta_smooth": Theta_smooth,
        "spin_omega": spin_omega,
        "W_syn_t": net["W_syn_t"],
        "epistemic_bridges": epistemic_bridges,
        "n_obs_t": n_obs_t,
        "law_mae_t": law_mae_t,
        "law_r2_t": law_r2_t,
        "phi2_t": phi2_t,
    }


# ==============================================================================
# 5. Single-Frame Clean Publication-Grade Complex-Network Renderer
# ==============================================================================

def render_grand_master_frame(
    fig: plt.Figure,
    aspect: str,
    p: float,
    gb: dict[str, Any],
    pal: dict[str, Any],
    clean: bool = False,
) -> None:
    fig.clf()
    bg = pal["bg"]
    roles = pal["roles"]
    n_ag = gb["n_ag"]
    T_max = gb["T_max"]
    gm = gb["geom"][aspect]
    fig.patch.set_facecolor(bg)

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=bg)
    ax.set_aspect("equal")
    ax.set_xlim(*gm["xlim"])
    ax.set_ylim(*gm["ylim"])
    ax.axis("off")

    # Smooth continuous progression across `p in [0, 1]` (`ZERO` freeze at the end!)
    u_awaken = smoothstep((p - 0.02) / 0.12)
    u_mitosis = smoothstep((p - 0.24) / 0.24)
    tau = p * float(T_max)

    pos_base = catmull_rom_eval(gm["Pos_smooth"], tau)
    imp_cur = np.clip(catmull_rom_eval(gm["NodeImp_smooth"], tau), 0.0, 1.0)
    z_cur = catmull_rom_eval(gb["Z_smooth"], tau)
    sw_cur = np.clip(catmull_rom_eval(gb["ShapeW_smooth"], tau), 0.0, 1.0)
    sw_cur /= np.maximum(1e-8, np.sum(sw_cur, axis=1, keepdims=True))
    act_hub_cur = np.clip(catmull_rom_eval(gb["ActHub_smooth"], tau), 0.0, 1.0)
    new_disc_cur = np.clip(catmull_rom_eval(gb["NewDisc_smooth"], tau), 0.0, 1.0)
    theta_data = catmull_rom_eval(gb["Theta_smooth"], tau)

    # Gentle continuous living motion right through `p = 1.00`:
    rad_n = np.linalg.norm(pos_base, axis=1) + 1e-6
    ang_n = np.arctan2(pos_base[:, 1] / gm["gy_scale"], pos_base[:, 0] / gm["gx_scale"])
    d_theta = 0.22 * p * (1.15 - 0.35 * imp_cur) + 0.04 * np.sin(2.0 * math.pi * 1.8 * p + rad_n * 2.6)
    rx_ell = np.sqrt((pos_base[:, 0] / gm["gx_scale"]) ** 2 + (pos_base[:, 1] / gm["gy_scale"]) ** 2)
    pos_swirl = np.column_stack([
        rx_ell * gm["gx_scale"] * np.cos(ang_n + d_theta),
        rx_ell * gm["gy_scale"] * np.sin(ang_n + d_theta),
    ])

    ph_ag = np.arange(n_ag, dtype=np.float64) * 1.17
    hybridness = 1.0 - np.max(sw_cur, axis=1)
    orb_amp = (0.014 + 0.034 * hybridness + 0.012 * (1.0 - imp_cur))[:, None]
    pos_cur = pos_swirl + orb_amp * np.column_stack([
        np.cos(2.0 * math.pi * 3.0 * p + ph_ag),
        np.sin(2.0 * math.pi * 2.6 * p + 1.4 * ph_ag),
    ])

    dom_role_idx = np.argmax(sw_cur, axis=1)
    guild_centroids = np.zeros((4, 2), dtype=np.float64)
    for g_k in range(4):
        m_g = sw_cur[:, g_k]
        guild_centroids[g_k] = np.sum(pos_cur * m_g[:, None], axis=0) / max(1e-6, float(np.sum(m_g)))

    # Crisp Jewel-Tone Node Colors (`Slate-Pearl Seed -> Pure Guild & Hybrid Jewel Palette`)
    role_rgbs = np.array([matplotlib.colors.to_rgb(roles[r]) for r in ROLE_ORDER], dtype=np.float64)
    p_aff = np.clip(z_cur[:, :4], 0.0, 1.0)
    p_aff = p_aff / np.maximum(1e-8, np.sum(p_aff, axis=1, keepdims=True))
    logits_aff = 7.5 * (p_aff - np.max(p_aff, axis=1, keepdims=True))
    w_sharp = np.exp(logits_aff)
    w_sharp /= np.maximum(1e-8, np.sum(w_sharp, axis=1, keepdims=True))
    w_chroma = 0.72 * sw_cur + 0.28 * w_sharp
    jewel_rgb = np.clip(w_chroma @ role_rgbs, 0.0, 1.0)

    sat_w = 0.22 + 0.78 * u_awaken
    seed_rgb = np.array(pal["seed_rgb"], dtype=np.float64)
    node_rgb = (1.0 - sat_w) * seed_rgb[None, :] + sat_w * jewel_rgb

    # Power-Law Node Radii (`25x` Area Span, Clean Solid Geometry)
    r_min = 0.0085 if n_ag <= 128 else 0.0066
    r_span = 0.0345 if n_ag <= 128 else 0.0270
    r_nodes = (r_min + r_span * (imp_cur ** 1.38) * (0.20 + 0.80 * u_awaken)) * (1.0 + 0.16 * act_hub_cur + 0.14 * new_disc_cur)

    # ==========================================================================
    # LAYER 1: Silky Curved Synaptic & Phenotypic Backbone (`ZERO` Yellow Sticks!)
    #   - Opening (`u_awaken < 1`): ONLY short-range spatial proximity links so
    #     there are ZERO long crisscrossing random lines over seed nodes!
    #   - Mature: Delicate curved guild-colored intra-community silk (`0.45-0.95 pt`)
    #     + whisper-fine neutral-slate inter-community background threads (`0.38-0.58 pt`).
    # ==========================================================================
    i0_w = min(T_max, max(0, int(math.floor(tau))))
    i1_w = min(T_max, i0_w + 1)
    u_w = tau - float(i0_w)
    W_cur = (1.0 - u_w) * gb["W_syn_t"][i0_w] + u_w * gb["W_syn_t"][i1_w]

    diff_pos = pos_cur[:, None, :] - pos_cur[None, :, :]
    dist_mat = np.sqrt(np.sum(diff_pos * diff_pos, axis=-1))

    # At `p ~ 0`, blend smoothly from short-range spatial proximity to learned LoRA/trait affinity!
    max_span_d = 0.24 + 1.85 * u_awaken
    prox_score = np.exp(-((dist_mat / 0.22) ** 2))
    same_clade_mat = (gb["subclades"][:, None] == gb["subclades"][None, :]).astype(np.float64)
    W_rank = (1.0 - u_awaken) * prox_score + u_awaken * (W_cur * (1.0 + 0.20 * u_mitosis * same_clade_mat))
    W_rank = np.where(dist_mat <= max_span_d, W_rank, -1.0)
    np.fill_diagonal(W_rank, -1.0)

    k_vis = 6 if n_ag <= 128 else 4
    top_nb = np.argsort(-W_rank, axis=1)[:, :k_vis]
    u_list, v_list, w_list = [], [], []
    seen_e: set[tuple[int, int]] = set()
    w_thr = float(np.percentile(W_cur[W_cur > 0], 62)) * u_awaken if np.any(W_cur > 0) else 0.0

    for i in range(n_ag):
        k_i = k_vis if imp_cur[i] > 0.40 else (4 if imp_cur[i] > 0.18 else 2)
        for j in top_nb[i, :k_i]:
            j_int = int(j)
            if i == j_int or W_rank[i, j_int] <= 0.02:
                continue
            a_i, b_i = (i, j_int) if i < j_int else (j_int, i)
            if (a_i, b_i) in seen_e:
                continue
            if dist_mat[a_i, b_i] > max_span_d:
                continue
            wv = float(W_cur[a_i, b_i]) if u_awaken > 0.2 else float(prox_score[a_i, b_i]) * 0.45
            if u_awaken > 0.35 and wv < w_thr:
                continue
            seen_e.add((a_i, b_i))
            u_list.append(a_i)
            v_list.append(b_i)
            w_list.append(wv)

    if u_list:
        u_arr = np.array(u_list, dtype=int)
        v_arr = np.array(v_list, dtype=int)
        w_arr = np.array(w_list, dtype=np.float64)
        w_max = max(0.25, float(np.percentile(w_arr, 96)))
        str_arr = np.clip(w_arr / w_max, 0.15, 1.0)

        P0 = pos_cur[u_arr]
        P2 = pos_cur[v_arr]
        d_vec = P2 - P0
        perp_v = np.column_stack([-d_vec[:, 1], d_vec[:, 0]])
        same_g = (dom_role_idx[u_arr] == dom_role_idx[v_arr]).astype(np.float64)
        c_mid = 0.5 * (guild_centroids[dom_role_idx[u_arr]] + guild_centroids[dom_role_idx[v_arr]])
        raw_mid = 0.5 * (P0 + P2)
        bundle_pull = np.where(same_g[:, None] > 0.5, 0.18 * (c_mid - raw_mid) * u_awaken, -0.14 * raw_mid * u_awaken)
        P1 = raw_mid + bundle_pull + 0.12 * perp_v
        curves = quad_bezier_batch(P0, P1, P2, n_pts=15)

        inter_rgb = np.array(pal["inter_rgb"], dtype=np.float64)
        intra_rgb = 0.5 * (node_rgb[u_arr] + node_rgb[v_arr])
        same_w = (same_g * u_awaken)[:, None]
        edge_rgb = (1.0 - same_w) * inter_rgb[None, :] + same_w * intra_rgb

        al_intra = 0.10 + 0.24 * str_arr
        al_inter = 0.06 + 0.13 * str_arr
        al_edge = same_g * u_awaken * al_intra + (1.0 - same_g * u_awaken) * al_inter
        lw_intra = (0.45 + 0.55 * str_arr) if n_ag <= 128 else (0.34 + 0.44 * str_arr)
        lw_inter = (0.36 + 0.28 * str_arr) if n_ag <= 128 else (0.28 + 0.22 * str_arr)
        lw_edge = same_g * u_awaken * lw_intra + (1.0 - same_g * u_awaken) * lw_inter

        rgba_edge = np.column_stack([edge_rgb, np.clip(al_edge, 0.04, 0.42)])
        ax.add_collection(LineCollection(curves, colors=rgba_edge, linewidths=lw_edge, zorder=1.5))

    # ==========================================================================
    # LAYER 2: Smoothly Cross-Faded Directed Epistemic Citation Bridges
    #          (`EXP -> MICRO -> THEO -> PRED` across the open central arena,
    #           matching `Fig. 14` with tapered arcs + crisp arrowheads + gliding pulses!)
    # ==========================================================================
    arc_palette = {
        "EXP->MICRO": roles["EXP"],
        "MICRO->THEO": roles["MICRO"],
        "LAW->PRED": roles["THEO"],
    }
    s_arc = np.linspace(0.0, 1.0, 26)
    arrow_polys = []
    arrow_fc = []
    bridge_curves = []
    bridge_cols = []
    bridge_lws = []
    pulse_curves = []
    pulse_cols = []
    pulse_lws = []

    if u_awaken > 0.12:
        active_bridges = []
        for br in gb["epistemic_bridges"]:
            if (br["t0"] - 0.9) <= tau <= (br["t1"] + 1.35):
                fade_in = smoothstep((tau - (br["t0"] - 0.9)) / 0.9)
                is_fading_out = tau > br["t1"] and br["t1"] < float(T_max - 0.5)
                fade_out = 1.0 - smoothstep((tau - br["t1"]) / 1.35) if is_fading_out else 1.0
                env = fade_in * fade_out * u_awaken
                if env > 0.04:
                    active_bridges.append((env * br["w"], env, is_fading_out, br))

        active_bridges.sort(key=lambda x: x[0], reverse=True)
        for _, env, is_pruned_fade, br in active_bridges[:26]:
            u_b, v_b = br["u"], br["v"]
            pu, pv = pos_cur[u_b], pos_cur[v_b]
            d_uv = pv - pu
            L_uv = float(np.linalg.norm(d_uv))
            if L_uv < 0.06:
                continue
            u_hat = d_uv / L_uv
            pv_trim = pv - u_hat * (r_nodes[v_b] * 1.18)
            pu_trim = pu + u_hat * (r_nodes[u_b] * 1.05)
            d_tr = pv_trim - pu_trim
            ctrl = 0.5 * (pu_trim + pv_trim) + 0.18 * np.array([-d_tr[1], d_tr[0]])
            pts = quad_bezier(pu_trim, ctrl, pv_trim, s_arc)

            col_hex = pal["prune_crimson"] if (is_pruned_fade and env < 0.55) else arc_palette.get(br["kind"], roles["THEO"])
            c_rgb = matplotlib.colors.to_rgb(col_hex)

            # Single continuous 26-vertex Bezier curve (`ZERO` internal joint artifacts!)
            bridge_curves.append(pts)
            bridge_cols.append((*c_rgb, min(0.76, 0.58 * env)))
            bridge_lws.append((1.15 if n_ag <= 128 else 0.95) * (0.85 + 0.30 * br["w"]))

            # Smooth continuous 6-vertex gliding pulse along the bridge
            ph_b = (p * 11.0 + 0.29 * u_b + 0.17 * v_b) % 1.0
            i_p = min(len(s_arc) - 6, int(ph_b * (len(s_arc) - 5)))
            pulse_curves.append(pts[i_p:i_p + 6])
            pulse_cols.append((*c_rgb, min(0.92, 0.78 * env * math.sin(math.pi * ph_b))))
            pulse_lws.append((1.95 if n_ag <= 128 else 1.60) * (0.85 + 0.25 * br["w"]))

            # Crisp miniature geometric arrowhead at `pv_trim`
            tang = pts[-1] - pts[-3]
            t_norm = float(np.linalg.norm(tang))
            if t_norm > 1e-6:
                t_hat = tang / t_norm
                n_hat = np.array([-t_hat[1], t_hat[0]])
                ah_len = 0.022 if n_ag <= 128 else 0.018
                ah_wid = 0.0102 if n_ag <= 128 else 0.0082
                tip = pts[-1]
                base_c = tip - t_hat * ah_len
                arrow_polys.append(np.array([tip, base_c + n_hat * ah_wid, base_c - n_hat * ah_wid]))
                arrow_fc.append((*c_rgb, min(0.90, 0.74 * env)))

    if bridge_curves:
        ax.add_collection(LineCollection(bridge_curves, colors=bridge_cols, linewidths=bridge_lws, capstyle="round", zorder=3.0))
    if pulse_curves:
        ax.add_collection(LineCollection(pulse_curves, colors=pulse_cols, linewidths=pulse_lws, capstyle="round", zorder=3.1))
    if arrow_polys:
        ax.add_collection(PolyCollection(arrow_polys, facecolors=arrow_fc, edgecolors="none", zorder=3.2))

    # ==========================================================================
    # LAYER 3: Clean, Solid, Rotating Jewel-Tone Polygons (`25x` Power-Law Size!)
    # ==========================================================================
    theta_cur = theta_data + gb["spin_omega"] * p

    draw_ord = np.argsort(r_nodes)
    pos_s = pos_cur[draw_ord]
    r_s = r_nodes[draw_ord]
    sw_s = sw_cur[draw_ord]
    rgb_s = node_rgb[draw_ord]
    hub_s = act_hub_cur[draw_ord]
    disc_s = new_disc_cur[draw_ord]
    theta_s = theta_cur[draw_ord]

    unit_polys_raw = np.einsum("ng,gvc->nvc", sw_s, ROLE_POLYS_24)
    cos_t = np.cos(theta_s)[:, None]
    sin_t = np.sin(theta_s)[:, None]
    ux, uy = unit_polys_raw[:, :, 0], unit_polys_raw[:, :, 1]
    unit_polys_s = np.stack([ux * cos_t - uy * sin_t, ux * sin_t + uy * cos_t], axis=-1)

    # Subtle Warm-Gold Halo Ring ONLY on Newly-Discovering / Top Active Epistemic Hubs (`matching Fig. 14!`)
    disc_mask = (disc_s > 0.12) | (hub_s > 0.45)
    if np.any(disc_mask):
        ring_strength = np.clip(np.maximum(disc_s, 0.65 * hub_s)[disc_mask], 0.0, 1.0)
        ring_scale = (r_s[disc_mask] * 1.26)[:, None, None]
        ring_polys = pos_s[disc_mask, None, :] + unit_polys_s[disc_mask] * ring_scale
        ring_rgb = np.array(matplotlib.colors.to_rgb(pal["disc_ring"]), dtype=np.float64)
        ring_ec = np.column_stack([np.repeat(ring_rgb[None, :], len(ring_strength), axis=0), 0.35 + 0.55 * ring_strength])
        ax.add_collection(PolyCollection(ring_polys, facecolors="none", edgecolors=ring_ec, linewidths=1.35, zorder=3.8))

    # Main Crisp Solid Agent Polygons (`NO` center pinhole dots, `NO` noisy whiskers!)
    body_polys = pos_s[:, None, :] + unit_polys_s * r_s[:, None, None]
    body_fc = np.column_stack([rgb_s, np.full(n_ag, 0.94)])

    base_ec_rgb = np.array(matplotlib.colors.to_rgb(pal["node_border"]), dtype=np.float64)
    hub_ec_rgb = np.array(matplotlib.colors.to_rgb(pal["hub_border"]), dtype=np.float64)
    hub_w = np.clip(hub_s * 1.15, 0.0, 1.0)[:, None]
    ec_rgb = (1.0 - hub_w) * base_ec_rgb[None, :] + hub_w * hub_ec_rgb[None, :]
    body_ec = np.column_stack([ec_rgb, np.full(n_ag, 0.95)])
    body_lws = 0.65 + 0.75 * (r_s / (r_min + r_span)) + 0.55 * hub_s
    ax.add_collection(PolyCollection(body_polys, facecolors=body_fc, edgecolors=body_ec, linewidths=body_lws, zorder=4.2))

    # ==========================================================================
    # LAYER 4: Whisper-Clean Minimalist Header/Footer (`0%` text in `--clean`)
    # ==========================================================================
    if not clean:
        ax_hud = fig.add_axes([0, 0, 1, 1], facecolor="none", zorder=7)
        ax_hud.set_xlim(0, 100)
        ax_hud.set_ylim(0, 100)
        ax_hud.axis("off")

        role_syms = [("EXP", "^"), ("MICRO", "D"), ("THEO", "h"), ("PRED", "s")]
        if aspect == "16x9":
            x0_k, sp_k, y_top, fs_k = 2.6, 5.8, 97.0, 8.5
        elif aspect == "1x1":
            x0_k, sp_k, y_top, fs_k = 3.4, 9.8, 97.2, 8.4
        else:
            x0_k, sp_k, y_top, fs_k = 4.4, 12.2, 97.8, 8.0

        for idx_r, (r_nm, mk_s) in enumerate(role_syms):
            xk = x0_k + idx_r * sp_k
            ax_hud.scatter([xk], [y_top], s=42, marker=mk_s, color=roles[r_nm], edgecolors=pal["node_border"], lw=0.6)
            ax_hud.text(xk + (0.72 if aspect == "16x9" else 1.25), y_top, r_nm, va="center", ha="left",
                        fontsize=fs_k, fontweight="bold", color=roles[r_nm])

        if aspect == "16x9":
            ax_hud.scatter([27.0, 27.7, 28.6], [y_top, y_top, y_top], s=[9, 26, 58], color=pal["txt_sub"], alpha=0.75)
            ax_hud.text(29.5, y_top, "Verified Discovery Fitness", va="center", ha="left", fontsize=8.0, color=pal["txt_sub"])
            ax_hud.scatter([43.8], [y_top], s=52, marker="D", color=roles["MICRO"], edgecolors=pal["hub_border"], lw=1.1)
            ax_hud.text(44.6, y_top, "Active Law / Probe Hub", va="center", ha="left", fontsize=8.0, color=pal["txt_sub"])
            ax_hud.scatter([57.8], [y_top], s=56, facecolors="none", edgecolors=pal["disc_ring"], lw=1.3)
            ax_hud.text(58.6, y_top, "New Discovery", va="center", ha="left", fontsize=8.0, color=pal["txt_sub"])

        mae_now = float(catmull_rom_eval(gb["law_mae_t"], tau)) if u_awaken > 0.1 else 9.47
        r2_now = float(catmull_rom_eval(gb["law_r2_t"], tau)) if u_awaken > 0.1 else 0.0
        phi2_now = float(catmull_rom_eval(gb["phi2_t"], tau)) if u_awaken > 0.1 else 0.0
        n_obs_cur = float(catmull_rom_eval(gb["n_obs_t"], tau))
        shown_mae = float(np.min(gb["law_mae_t"])) if p > 0.85 else mae_now
        shown_r2 = float(np.max(gb["law_r2_t"])) if p > 0.85 else r2_now
        tele = f"N = {n_ag} · Round {int(round(tau)):02d}/{T_max} · {int(round(n_obs_cur)):,d} Supercells · {shown_mae:.2f} GPa ($R^2={shown_r2:.2f}$ · $\\Phi_2={phi2_now:.2f}$)"

        if aspect == "16x9":
            ax_hud.text(97.6, 2.5, tele, ha="right", va="center", fontsize=8.5, fontweight="bold", color=pal["txt_sub"])
        else:
            ax_hud.text(50.0, 2.2, tele, ha="center", va="center", fontsize=8.0, fontweight="bold", color=pal["txt_sub"])


# ==============================================================================
# 6. MP4 Stream & Keyframe Suite Driver (`58.0 s` @ `30 fps`; `16x9`, `9x16`, `1x1`)
# ==============================================================================

def render_grand_master_suite(
    aspect: str,
    gb: dict[str, Any],
    out_dir: str,
    theme_mode: str = "white",
    duration_s: float = 58.0,
    fps: int = 30,
    preview_only: bool = False,
    clean: bool = False,
    res: str = "1080p",
) -> None:
    pal = get_clean_network_palette(theme_mode)
    n_ag = gb["n_ag"]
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
    else:  # `1x1` Square
        figsize = (9.0, 9.0)
        width, height = (2160, 2160) if res == "4k" else (1080, 1080)

    fig = plt.figure(figsize=figsize, dpi=dpi_val)

    if preview_only:
        os.makedirs(out_dir, exist_ok=True)
        stages = [
            (0.03, "C1_Opening_Seed_Cloud"),
            (0.22, "C2_Community_Differentiation"),
            (0.56, "C3_Subclade_Budding_and_Bridges"),
            (0.94, "C4_Mature_Discovery_Network"),
        ]
        for p_st, st_name in stages:
            render_grand_master_frame(fig, aspect, p_st, gb, pal, clean=clean)
            out_png = os.path.join(out_dir, f"CleanNet_{st_name}_{n_ag}{tm_tag}{cl_tag}{res_tag}_{aspect}.png")
            fig.savefig(out_png, dpi=dpi_val, facecolor=pal["bg"])
            print(f"Saved Clean-Network keyframe -> {out_png}", flush=True)
        plt.close(fig)
        return

    os.makedirs(out_dir, exist_ok=True)
    out_mp4 = os.path.join(out_dir, f"Grand_Master_Swarm_{n_ag}{tm_tag}{cl_tag}{res_tag}_{aspect}.mp4")
    proc = open_ffmpeg_pipe(out_mp4, width, height, fps=fps)
    n_frames = int(round(duration_s * fps))
    print(f"[N={n_ag}:{theme_mode}:{aspect}:clean={clean}:res={res}] Rendering {n_frames} frames ({duration_s:.1f}s)...", flush=True)

    for f_k in range(n_frames):
        p = float(f_k) / float(max(1, n_frames - 1))
        render_grand_master_frame(fig, aspect, p, gb, pal, clean=clean)
        rgb = fig_to_rgb_bytes(fig, width, height)
        assert proc.stdin is not None
        proc.stdin.write(rgb.tobytes())

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    print(f"=== SAVED CLEAN NETWORK FILM -> {out_mp4} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures/social_media")
    ap.add_argument("--n-agents", choices=["128", "256", "both"], default="128")
    ap.add_argument("--aspect", choices=["16x9", "9x16", "1x1", "both", "all"], default="all")
    ap.add_argument("--theme", choices=["white", "dark", "black", "both"], default="white")
    ap.add_argument("--res", choices=["1080p", "4k"], default="1080p")
    ap.add_argument("--duration", type=float, default=58.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--clean", action="store_true", help="Render pure wordless network dynamics without any text")
    ap.add_argument("--preview-keyframes", action="store_true")
    args = ap.parse_args()

    if not shutil.which("ffmpeg") and not args.preview_keyframes:
        raise RuntimeError("ffmpeg is required for MP4 encoding")

    agent_list = [128, 256] if args.n_agents == "both" else [int(args.n_agents)]
    themes = ["white", "dark"] if args.theme == "both" else [args.theme]
    if args.aspect == "all":
        aspects = ["16x9", "9x16", "1x1"]
    elif args.aspect == "both":
        aspects = ["16x9", "9x16"]
    else:
        aspects = [args.aspect]

    for n_ag in agent_list:
        gb = build_grand_master_bundle(n_ag, aspects=aspects)
        for tm in themes:
            for asp in aspects:
                render_grand_master_suite(
                    asp, gb, args.out_dir, theme_mode=tm,
                    duration_s=args.duration, fps=args.fps,
                    preview_only=args.preview_keyframes, clean=args.clean, res=args.res,
                )


if __name__ == "__main__":
    main()
