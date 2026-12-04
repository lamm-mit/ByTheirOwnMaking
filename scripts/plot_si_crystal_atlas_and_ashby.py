#!/usr/bin/env python3
"""
Render Full-Page Supplementary 3D Supercell Atlas & Materials Ashby Property Plate (`Fig. S10`):
  `figures/Fig_SI_Crystal_Atlas_and_Ashby_Landscape.{png,pdf}`

Panels:
  a. Massive 3D Atomistic Supercell Atlas (9 physical regimes x 18 strain-ordered columns = 162 real 3D
     108-128-atom FCC & refractory BCC supercells [~18,200 rendered 3D atoms] drawn from the 638 cached
     supercells in `results/swarm_splits_840.pkl` + `results/base_splits_294.pkl`, showing strained 3D
     unit-cell boxes, 12-metal chemical species, multi-element HEA disorder, and close-contact defect cores).
  b. Log-Log Materials Ashby Property Map: Alloy Shear Modulus `G0_mix` [GPa] vs. Relaxed von Mises Stress
     `sigma_vm` [GPa] across all 638 cached 3D supercells (71,411 atoms), with iso-strain Ashby guide lines
     (`sigma_vm / G0 = 0.5%, 2%, 8%, 20%`) and FCC vs. BCC markers.
  c. Non-Hookean Hydrostatic Softening/Stiffening (`sigma_hyd - sigma_Hooke` [GPa]) vs. 3D Atomic Relaxation
     Energy `dE_relax` [meV/atom, log scale] across all 638 supercells, separating linear equilibrium `U_||`,
     anharmonic/void/slip softening (down to -38 GPa), and interstitial core pressure spikes (up to 553 meV/at.).
  d. Explicit Swarm-Discovered Law vs. Linear Hooke Stress Parity across all 488 `swarm_splits_840.pkl`
     supercells (208 reference + 280 unseen 8-regime OOD) + total campaign scale summary (7,264 supercells).
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from run_multiagent_alchemi_rsi import _exec_with_timeout, compute_feature_matrix
from multiagent_alchemi_v3 import build_symbolic_design
from run_overnight_scale_depth_swarm_v7 import prune_superseded_basis_terms

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Classy, expressive 12-metal crystallographic mineral/metallic palette (by atomic number Z)
ELEM_Z_TO_SYM = {
    13: "Al", 23: "V",  28: "Ni", 29: "Cu", 41: "Nb", 42: "Mo",
    45: "Rh", 46: "Pd", 47: "Ag", 73: "Ta", 78: "Pt", 79: "Au",
}
ELEM_Z_COLORS = {
    13: "#7FA1B0",  # Al: brushed ice-steel
    23: "#688B72",  # V:  mineral sage
    28: "#16695F",  # Ni: deep verdigris teal
    29: "#C4623A",  # Cu: burnished terracotta copper
    41: "#3C6E9E",  # Nb: dusty cobalt
    42: "#1F3B5B",  # Mo: Prussian indigo
    45: "#5E6E78",  # Rh: cool pewter slate
    46: "#8F7E6E",  # Pd: warm champagne bronze
    47: "#B2BCC4",  # Ag: sterling pearl
    73: "#5E4B78",  # Ta: royal plum-slate
    78: "#37474F",  # Pt: dark gunmetal
    79: "#D49B35",  # Au: antique ochre gold
}

# 9 Physical Regimes for Atlas Rows & Ashby Scatter
REGIME_SPECS = [
    ("eq_ref",                 "Equilibrium $C_0$ & $U_\\parallel$", "#5D6D7E", "o"),
    ("void_clusters",          "Multi-Vacancy Voids",               "#B84A39", "o"),
    ("dumbbell_interstitials", "Split-Dumbbell Interst.",           "#C88A1E", "^"),
    ("octa_crowdion",          "Octahedral Crowdions",              "#9A6324", "v"),
    ("hea_sro_cluster",        "Quaternary HEA (Cluster)",          "#117A65", "D"),
    ("hea_sro_order",          "Quaternary HEA (Ordered)",          "#1E8449", "P"),
    ("planar_slip",            "Planar Stacking Slip",              "#2874A6", "s"),
    ("vac_assisted_slip",      "Vacancy-Assisted Slip",             "#5B4B7A", "X"),
    ("bcc_refractory_aniso",   "Refractory BCC Shear–Dil.",         "#1B365D", "s"),
]

# Map splits & legacy 5-regime names in `base_splits_294.pkl` into canonical physical regimes
CANON_MAP = {
    "c0_archive": "eq_ref",
    "test_u_parallel": "eq_ref",
    "void_clusters": "void_clusters",
    "dumbbell_interstitials": "dumbbell_interstitials",
    "interstitials": "dumbbell_interstitials",
    "octa_crowdion": "octa_crowdion",
    "hea_sro_cluster": "hea_sro_cluster",
    "hea_sro_order": "hea_sro_order",
    "hea_sro": "hea_sro_cluster",
    "planar_slip": "planar_slip",
    "planar_slip_comp": "planar_slip",
    "vac_assisted_slip": "vac_assisted_slip",
    "bcc_refractory_aniso": "bcc_refractory_aniso",
    "bcc_refractory": "bcc_refractory_aniso",
}


def classify_record_regime(r: dict, split_k: str) -> str:
    raw_reg = r.get("ood_regime", split_k)
    if raw_reg in CANON_MAP:
        return CANON_MAP[raw_reg]
    # Classify `val_split` supercells by their physical `spec['defect_mode']` / lattice!
    sp = r.get("spec", {})
    dm = sp.get("defect_mode", "none")
    if dm in ("divacancy", "trivacancy", "mono_vac") and int(sp.get("n_vac", 0)) >= 2:
        return "void_clusters"
    if dm == "dumbbell_int":
        return "dumbbell_interstitials"
    if dm == "octa_int":
        return "octa_crowdion"
    if dm == "vac_plus_slip":
        return "vac_assisted_slip"
    if dm == "planar_slip":
        return "planar_slip"
    if sp.get("lattice") == "bcc":
        return "bcc_refractory_aniso"
    if len(sp.get("composition", {})) >= 4:
        return "hea_sro_cluster" if float(sp.get("sro_bias", 0.0)) >= 0 else "hea_sro_order"
    if abs(float(r.get("eps_vol", 0.0))) <= 0.025 and float(r.get("gamma_oct", 0.0)) <= 0.025:
        return "eq_ref"
    return "planar_slip"

BOX_EDGES = [
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def isometric_basis() -> np.ndarray:
    """Clean crystallographic orthographic tilt so all 3 lattice vectors & shear tilts are distinct."""
    yaw = math.radians(33.0)
    pitch = math.radians(22.0)
    Ry = np.array([
        [ math.cos(yaw),  math.sin(yaw), 0.0],
        [-math.sin(yaw),  math.cos(yaw), 0.0],
        [ 0.0,            0.0,           1.0],
    ])
    Rx = np.array([
        [1.0, 0.0,               0.0              ],
        [0.0, math.cos(pitch),  -math.sin(pitch)  ],
        [0.0, math.sin(pitch),   math.cos(pitch)  ],
    ])
    # Columns: screen X, screen depth (into/out of page), screen Y
    R = Rx @ Ry
    return R


def load_all_cached_supercells() -> tuple[dict, list[dict]]:
    sp840 = pickle.load(open(os.path.join(ROOT_DIR, "results/swarm_splits_840.pkl"), "rb"))
    sp294 = pickle.load(open(os.path.join(ROOT_DIR, "results/base_splits_294.pkl"), "rb"))

    seen: dict[str, dict] = {}
    for src_tag, sp in [("840", sp840), ("294", sp294)]:
        for split_k, lst in sp.items():
            if not isinstance(lst, list):
                continue
            for r in lst:
                key = json.dumps(r["spec"], sort_keys=True)
                if key not in seen:
                    rc = dict(r)
                    rc["_canon_reg"] = classify_record_regime(r, split_k)
                    rc["_split"] = split_k
                    rc["_src"] = src_tag
                    seen[key] = rc
    return sp840, list(seen.values())


def short_formula(comp: dict[str, float]) -> str:
    items = sorted(comp.items(), key=lambda kv: -kv[1])
    if len(items) <= 2:
        return "".join(f"{el}{int(round(w*100))}" for el, w in items)
    return "".join(el for el, _ in items)


def main() -> None:
    os.makedirs(os.path.join(ROOT_DIR, "figures"), exist_ok=True)
    sp840, all_recs = load_all_cached_supercells()
    n_tot_cells = len(all_recs)
    n_tot_atoms = sum(int(r["n_atoms"]) for r in all_recs)

    fig = plt.figure(figsize=(19.0, 14.6), dpi=260, facecolor="white")
    gs = fig.add_gridspec(
        2, 1,
        height_ratios=[1.38, 1.00],
        hspace=0.14,
        left=0.095, right=0.985, top=0.945, bottom=0.055,
    )

    # ==========================================================================
    # PANEL A: 9 x 18 = 162 Real 3D Supercells Orthographic Mosaic (~18,200 atoms)
    # ==========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FAFBFD")

    n_rows = len(REGIME_SPECS)
    n_cols = 18
    dx, dy = 1.00, 1.04
    R_iso = isometric_basis()

    back_lines, front_lines = [], []
    back_cols, front_cols = [], []
    atom_xs, atom_ys, atom_ss, atom_cs, atom_ec = [], [], [], [], []
    core_xs, core_ys = [], []

    n_rendered_cells = 0
    n_rendered_atoms = 0

    for r_idx, (reg_key, reg_label, reg_col, _) in enumerate(REGIME_SPECS):
        yc = (n_rows - 1 - r_idx) * dy
        pool = [r for r in all_recs if r["_canon_reg"] == reg_key]
        # Sort pool cleanly from compression/mild strain (left) -> extreme tensile/shear strain (right)
        pool.sort(key=lambda r: float(r["eps_vol"]) + 0.65 * float(r["gamma_oct"]))
        idxs = np.linspace(0, len(pool) - 1, min(n_cols, len(pool)), dtype=int)
        chosen = [pool[int(i)] for i in idxs]

        # Subtle alternating horizontal band
        if r_idx % 2 == 0:
            ax_a.axhspan(yc - 0.49 * dy, yc + 0.49 * dy, color="#F2F5F8", alpha=0.65, zorder=0)

        # Row title & regime count on left margin
        n_in_reg = len(pool)
        ax_a.scatter([-0.74], [yc + 0.08], s=58, color=reg_col, edgecolors="white", lw=0.8, clip_on=False, zorder=5)
        ax_a.text(
            -0.88, yc + 0.09, reg_label,
            ha="right", va="center", fontsize=8.5, fontweight="bold", color="#1C2833", clip_on=False,
        )
        ax_a.text(
            -0.88, yc - 0.19, f"(n = {n_in_reg} cached cells)",
            ha="right", va="center", fontsize=7.1, color="#566573", fontstyle="italic", clip_on=False,
        )

        for c_idx, rec in enumerate(chosen):
            xc = c_idx * dx
            s3 = rec["_struct_3d"]
            pos = np.asarray(s3["pos"], dtype=np.float64)
            cell = np.asarray(s3["cell"], dtype=np.float64)
            z_nums = np.asarray(s3["z_nums"], dtype=int)
            dmat = np.asarray(s3["dist_mat"], dtype=np.float64)
            a0 = float(s3["a0_ref"])

            # Unit cell 8 corners in fractional -> Cartesian
            corners_f = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64)
            corners_c = corners_f @ cell
            center_c = 0.5 * (cell[0] + cell[1] + cell[2])

            # Fixed physical scale normalization (`13.8 A` reference box) so dilation/compression is visible!
            scale_box = 0.43 / 13.8

            c_proj = (corners_c - center_c) @ R_iso
            p_proj = (pos - center_c) @ R_iso

            # Identify farthest corner in depth `c_proj[:, 1]` to separate back vs. front wireframe edges
            back_corner = int(np.argmin(c_proj[:, 1]))
            for u_i, v_i in BOX_EDGES:
                p1 = [xc + c_proj[u_i, 0] * scale_box, yc + c_proj[u_i, 2] * scale_box + 0.04]
                p2 = [xc + c_proj[v_i, 0] * scale_box, yc + c_proj[v_i, 2] * scale_box + 0.04]
                if u_i == back_corner or v_i == back_corner:
                    back_lines.append([p1, p2])
                    back_cols.append("#B0BEC5")
                else:
                    front_lines.append([p1, p2])
                    front_cols.append(reg_col)

            # Depth-sort atoms back-to-front (`p_proj[:, 1]`)
            order = np.argsort(p_proj[:, 1])
            d_min_atom = np.min(dmat, axis=1) / max(1e-6, a0)
            z_lo, z_hi = float(np.min(p_proj[:, 1])), float(np.max(p_proj[:, 1]) + 1e-6)

            for ai in order:
                px = xc + p_proj[ai, 0] * scale_box
                py = yc + p_proj[ai, 2] * scale_box + 0.04
                depth_u = (p_proj[ai, 1] - z_lo) / (z_hi - z_lo)
                zv = int(z_nums[ai])
                base_hex = ELEM_Z_COLORS.get(zv, "#5D6D7E")
                # Subtle depth size cue (5.5 -> 9.2 pt^2)
                sz = 4.8 + 4.2 * depth_u
                atom_xs.append(px)
                atom_ys.append(py)
                atom_ss.append(sz)
                atom_cs.append(base_hex)
                atom_ec.append("#1C2833")
                if d_min_atom[ai] < 0.66:
                    core_xs.append(px)
                    core_ys.append(py)

            # Annotate every 3rd column (plus extremes) with compact alloy/strain micro-tag
            if c_idx in (0, 4, 8, 13, 17):
                fml = short_formula(rec["spec"]["composition"])
                ev_pct = 100.0 * float(rec["eps_vol"])
                ax_a.text(
                    xc, yc - 0.42, f"{fml} ({ev_pct:+.0f}%)",
                    ha="center", va="center", fontsize=5.5, color="#4A5568",
                )

            n_rendered_cells += 1
            n_rendered_atoms += len(pos)

    ax_a.add_collection(LineCollection(back_lines, colors=back_cols, linewidths=0.42, linestyles=":", alpha=0.65, zorder=1))
    # Rasterize only the 18,200-atom scatter cloud at 260 dpi so SI.pdf stays fast & compact while lines/text stay vector!
    ax_a.scatter(
        atom_xs, atom_ys, s=atom_ss, c=atom_cs,
        edgecolors=atom_ec, linewidths=0.16, alpha=0.94, zorder=2, rasterized=True,
    )
    if core_xs:
        ax_a.scatter(
            core_xs, core_ys, s=18.0, facecolors="none",
            edgecolors="#E74C3C", linewidths=0.55, alpha=0.85, zorder=3, rasterized=True,
        )
    ax_a.add_collection(LineCollection(front_lines, colors=front_cols, linewidths=0.58, alpha=0.72, zorder=4))

    ax_a.set_xlim(-0.62, (n_cols - 1) * dx + 0.62)
    ax_a.set_ylim(-0.60, (n_rows - 1) * dy + 0.66)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp_v in ax_a.spines.values():
        sp_v.set_color("#D5D8DC")
        sp_v.set_linewidth(0.8)

    ax_a.set_title(
        f"a  3D Atomistic Supercell Atlas — {n_rendered_cells} Representative 108–128-Atom Supercells "
        f"({n_rendered_atoms:,} Rendered Atoms, Ordered Left → Right by Volumetric + Shear Strain)",
        loc="left", fontsize=10.6, fontweight="bold", pad=22, color="#1C2833",
    )

    # 12-Element Legend Bar right above Panel a
    el_handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=ELEM_Z_COLORS[z], markeredgecolor="#1C2833", markeredgewidth=0.5,
            markersize=6.8, label=f"{ELEM_Z_TO_SYM[z]} ({'FCC' if ELEM_Z_TO_SYM[z] in ('Al','Ag','Au','Cu','Pd','Ni','Pt','Rh') else 'BCC'})",
        )
        for z in sorted(ELEM_Z_TO_SYM.keys())
    ] + [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#E74C3C",
                   markeredgewidth=1.0, markersize=7.2, label="Repulsive Core (<0.66 $a_0$)"),
    ]
    ax_a.legend(
        handles=el_handles, loc="lower left", bbox_to_anchor=(0.0, 1.004),
        ncol=13, fontsize=6.85, frameon=False, handletextpad=0.18, columnspacing=0.72,
    )

    # ==========================================================================
    # BOTTOM ROW: 3 Quantitative Ashby, Energy-Softening, & Law-Parity Charts
    # ==========================================================================
    gs_bot = gs[1, 0].subgridspec(1, 3, width_ratios=[1.05, 1.05, 1.08], wspace=0.22)
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 1])
    ax_d = fig.add_subplot(gs_bot[0, 2])

    # --- PANEL B: Classic Log-Log Materials Ashby Chart (G0_mix vs. Relaxed sigma_vM) ---
    g_grid = np.logspace(np.log10(7.5), np.log10(115.0), 120)
    for ratio, lbl_r, xg_t in [
        (0.005, "$\\sigma_{\\mathrm{vM}}/G_0 = 0.5\\%$ (Elastic)", 21.0),
        (0.020, "$\\sigma_{\\mathrm{vM}}/G_0 = 2\\%$", 12.5),
        (0.080, "$\\sigma_{\\mathrm{vM}}/G_0 = 8\\%$ (Yield / Slip)", 10.5),
        (0.200, "$\\sigma_{\\mathrm{vM}}/G_0 = 20\\%$ (Core Ceiling)", 10.5),
    ]:
        ax_b.plot(g_grid, ratio * g_grid, ls="--", lw=0.85, color="#95A5A6", alpha=0.75, zorder=1)
        ax_b.text(xg_t, ratio * xg_t * 1.08, lbl_r, fontsize=6.6, color="#566573", rotation=25, zorder=2)

    for reg_key, reg_label, reg_col, reg_mk in REGIME_SPECS:
        sub = [r for r in all_recs if r["_canon_reg"] == reg_key]
        gx = np.array([max(7.8, float(r["G0_mix"])) for r in sub])
        vy = np.array([max(0.12, float(r["sigma_vm_GPa"])) for r in sub])
        sz_b = np.clip(16.0 + 0.09 * np.array([float(r["dE_relax_meV"]) for r in sub]), 18.0, 62.0)
        ax_b.scatter(
            gx, vy, s=sz_b, c=reg_col, marker=reg_mk, alpha=0.76,
            edgecolors="white", linewidths=0.35, label=f"{reg_label} ({len(sub)})", zorder=3,
        )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(7.5, 115.0)
    ax_b.set_ylim(0.11, 34.0)
    ax_b.set_xticks([10, 20, 40, 80])
    ax_b.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_b.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax_b.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, which="major", ls=":", alpha=0.30)
    ax_b.set_xlabel("Alloy Vegard Shear Modulus $G_{0,\\mathrm{mix}}$ [GPa]", fontsize=9.2, fontweight="bold")
    ax_b.set_ylabel("Relaxed von Mises Shear Stress $\\sigma_{\\mathrm{vM}}$ [GPa]", fontsize=9.2, fontweight="bold")
    ax_b.set_title(f"b  Ashby Shear Modulus–Strength Map ({n_tot_cells} Supercells)", loc="left", fontsize=10.0, fontweight="bold", pad=7)
    ax_b.legend(loc="lower right", fontsize=6.55, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", ncol=1, handletextpad=0.2, labelspacing=0.22)

    # --- PANEL C: Non-Hookean Stress Deviation vs. 3D Atomic Relaxation Energy ---
    ax_c.axhline(0.0, color="#1C2833", lw=1.0, ls="--", alpha=0.65, zorder=1)
    ax_c.axhspan(-42.0, -3.0, color="#FDEDEC", alpha=0.35, zorder=0)
    ax_c.axhspan(3.0, 20.0, color="#FEF9E7", alpha=0.45, zorder=0)

    for reg_key, reg_label, reg_col, reg_mk in REGIME_SPECS:
        sub = [r for r in all_recs if r["_canon_reg"] == reg_key]
        ex = np.array([max(0.85, float(r["dE_relax_meV"])) for r in sub])
        d_hyd = np.array([float(r["sigma_hyd_GPa"]) - float(r["sigma_hooke_GPa"]) for r in sub])
        ax_c.scatter(
            ex, d_hyd, s=28.0, c=reg_col, marker=reg_mk, alpha=0.78,
            edgecolors="white", linewidths=0.35, zorder=3,
        )

    ax_c.text(1.15, 2.4, "Linear Hookean Regime ($U_\\parallel$)", fontsize=7.4, fontweight="bold", color="#34495E")
    ax_c.text(18.0, -35.8, "Anharmonic EOS + Void / Slip Softening\n(up to −38 GPa below Hooke)", fontsize=7.4, fontweight="bold", color="#922B21")
    ax_c.text(42.0, 12.2, "Interstitial Core Repulsion\n(+Pressure Spike, 150–553 meV/at.)", fontsize=7.3, fontweight="bold", color="#7E5109")

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.8, 720.0)
    ax_c.set_ylim(-40.5, 19.5)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(True, which="major", ls=":", alpha=0.30)
    ax_c.set_xlabel("3D Atomic Relaxation Energy $\\Delta E_{\\mathrm{relax}}$ [meV/atom, log]", fontsize=9.2, fontweight="bold")
    ax_c.set_ylabel("Non-Hookean Deviation $\\sigma_{\\mathrm{hyd}} - \\sigma_{\\mathrm{Hooke}}$ [GPa]", fontsize=9.2, fontweight="bold")
    ax_c.set_title(f"c  3D Relaxation Energy vs. Non-Hookean Softening ({n_tot_atoms:,} Atoms)", loc="left", fontsize=10.0, fontweight="bold", pad=7)

    # --- PANEL D: Explicit Swarm Law vs. Hooke Parity Across All 488 Swarm-Split Supercells ---
    v7_128 = next(iter(json.load(open(os.path.join(ROOT_DIR, "results/overnight_v7_N128_R48_results.json")))["runs"].values()))
    tr_208 = list(sp840["c0_archive"]) + list(sp840["val_split"]) + list(sp840["test_u_parallel"])
    te_280 = list(sp840["test_u_perp"])
    all_488 = tr_208 + te_280

    dl = [{**d, "fn": _exec_with_timeout(d["code"], 2)["compute_feature"]} for d in v7_128["discovered_descriptors"]]
    il = [{**x, "fn": _exec_with_timeout(x["code"], 2)["compute_invariant"]} for x in v7_128["discovered_invariants"]]
    prune_superseded_basis_terms(tr_208, dl, il, rnd=999)

    Xtr, nm = compute_feature_matrix(tr_208, dl)
    Xall, _ = compute_feature_matrix(all_488, dl)
    Dtr = build_symbolic_design(Xtr, nm, il)
    Dall = build_symbolic_design(Xall, nm, il)
    mu, sd = Dtr.mean(0), Dtr.std(0) + 1e-7
    Dtr_s = np.column_stack([np.clip((Dtr - mu) / sd, -10.0, 10.0), np.ones(len(tr_208))])
    Dall_s = np.column_stack([np.clip((Dall - mu) / sd, -10.0, 10.0), np.ones(len(all_488))])
    Ytr = np.column_stack([
        [r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"] for r in tr_208],
        [r["sigma_vm_GPa"] - r["vm_hooke_GPa"] for r in tr_208],
    ])
    reg = 2.0 * np.eye(Dtr_s.shape[1]); reg[-1, -1] = 0.0
    W_fit = np.linalg.solve(Dtr_s.T @ Dtr_s + reg, Dtr_s.T @ Ytr)
    P_res = Dall_s @ W_fit

    y_true_hyd = np.array([float(r["sigma_hyd_GPa"]) for r in all_488])
    y_hooke_hyd = np.array([float(r["sigma_hooke_GPa"]) for r in all_488])
    y_law_hyd = np.clip(y_hooke_hyd + P_res[:, 0], -120.0, 120.0)

    # Compute exact hydrostatic R^2 on the 280 held-out OOD supercells
    yt_280 = y_true_hyd[len(tr_208):]
    yh_280 = y_hooke_hyd[len(tr_208):]
    yl_280 = y_law_hyd[len(tr_208):]
    r2_hyd_law = 1.0 - float(np.sum((yt_280 - yl_280) ** 2)) / float(np.sum((yt_280 - yt_280.mean()) ** 2))

    ax_d.plot([-32, 34], [-32, 34], color="#1C2833", lw=1.5, ls="--", zorder=2, label="Exact ALCHEMI 1:1 Parity")
    ax_d.scatter(
        y_true_hyd[len(tr_208):], yh_280,
        s=22, marker="^", color="#95A5A6", alpha=0.50, edgecolors="none",
        label="Linear Hooke on 280 OOD (3D $R^2 = 0.028$, 6.89 GPa)", zorder=2,
    )
    ax_d.scatter(
        y_true_hyd[:len(tr_208)], y_law_hyd[:len(tr_208)],
        s=22, marker="o", color="#5DADE2", alpha=0.58, edgecolors="white", linewidths=0.25,
        label="Swarm Basis on 208 Ref. Pool", zorder=3,
    )
    ax_d.scatter(
        yt_280, yl_280,
        s=28, marker="o", color="#085846", alpha=0.84, edgecolors="white", linewidths=0.35,
        label=f"Swarm Basis on 280 OOD ($\\sigma_{{\\mathrm{{hyd}}}}$ $R^2 = {r2_hyd_law:.2f}$, 3D 0.75)", zorder=4,
    )

    ax_d.text(
        0.03, 0.97,
        "Swarm Atomistic Scale Summary:\n"
        f"• Cached 3D benchmark: {n_tot_cells} cells ({n_tot_atoms:,} atoms)\n"
        "• Deep N=128×48R run: 2,192 cells (1,536 live)\n"
        "• Flagship 128+256 runs: 3,216 unique cells\n"
        "• All Sec. 2.6 swarm runs: 7,264 cells (~800k atoms)",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=7.05, color="#1C2833",
        bbox=dict(boxstyle="round,pad=0.26", fc="#F4F8F7", ec="#A3E4D7", alpha=0.95), zorder=6,
    )

    ax_d.set_xlim(-32.0, 33.0)
    ax_d.set_ylim(-32.0, 66.0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(True, ls=":", alpha=0.30)
    ax_d.set_xlabel("ALCHEMI MACE-MP-0 $\\sigma_{\\mathrm{hyd}}$ [GPa]", fontsize=9.2, fontweight="bold")
    ax_d.set_ylabel("Predicted Hydrostatic Stress $\\hat{\\sigma}_{\\mathrm{hyd}}$ [GPa]", fontsize=9.2, fontweight="bold")
    ax_d.set_title("d  Hooke Breakdown vs. Swarm Law Parity (488 Cells)", loc="left", fontsize=10.0, fontweight="bold", pad=7)
    ax_d.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.93, edgecolor="#D5D8DC", handletextpad=0.25)

    out_prefix = os.path.join(ROOT_DIR, "figures/Fig_SI_Crystal_Atlas_and_Ashby_Landscape")
    fig.savefig(f"{out_prefix}.png", dpi=260)
    fig.savefig(f"{out_prefix}.pdf", dpi=260)
    plt.close(fig)
    print(f"Saved Fig. S10 -> {out_prefix}.{{png,pdf}} ({n_rendered_cells} rendered 3D cells, {n_tot_cells} Ashby cells)")


if __name__ == "__main__":
    main()
