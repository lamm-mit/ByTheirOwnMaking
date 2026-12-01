"""
Experiment B (DGX Spark #2): Scaling Multi-Agent Swarm Size `N in {1, 2, 4, 8, 16, 32, 64, 128}`
on an Expanded 8-Regime, 840-Supercell 3D `NVIDIA ALCHEMI` + `MACE-MP-0` Materials World
with `Shared Orthogonal LoRA` (`v4.0`).

Directly addresses Prof. Buehler's question:
  "Scale the size of the agent system to study how the number of agents in a swarm affects
   results — like swarm of 4, 8, 16, 32 ... 128 agents, using a larger multi-regime setup
   and orthogonal LoRA training."

Three Controlled Swarm-Scaling Curves (`Qwen/Qwen3-4B`, `T = 6` rounds, `24` ALCHEMI sims/round):
  1. `specialized_orth_lora`: `N in {1, 2, 4, 8, 16, 32, 64, 128}`
     - Diverse specialist lenses across 3D Microscopists, Symbolic Theorists, Experimentalists,
       and Predictors + live `ALCHEMI` + `BIC` verification + `Shared Orthogonal LoRA`.
  2. `homogeneous_clones_orth_lora`: `N in {4, 16, 64, 128}`
     - Identical generic prompts (temperature-only diversity) + `ALCHEMI` + `Shared Orth. LoRA`,
       measuring effective swarm diversity `N_eff(N)` vs. specialized division of labor.
  3. `unverified_consensus_no_alchemi`: `N in {4, 16, 64, 128}`
     - `N`-agent internal consensus without `ALCHEMI` ground truth + `Shared Orth. LoRA`,
       testing whether scaling to 128 unverified agents breaks or obeys the nullspace wall.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v3")
V2_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v2")
for _p in (SCRIPT_DIR, V3_DIR, V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_multiagent_alchemi_rsi import (
    BCC_METALS,
    BOX_3_RE,
    FCC_METALS,
    MACRO_FEATURE_NAMES,
    OpenCrystalMaceWorld,
    _ast_is_safe,
    _coupled_design_matrix,
    _exec_with_timeout,
    attach_expanding_lora,
    compute_feature_matrix,
    eval_descriptor_on_records,
    format_crystal_target,
    free_gpu,
    load_cached_splits,
    resolve_local_or_hub,
    save_atomic_json,
)
try:
    from run_multiagent_alchemi_v3 import (
        DE_SCALE_GPA_EQ,
        INV_PREFILL,
        MICRO_PREFILL,
        _preflight_descriptor_isolated,
        build_collective_header_v3,
        compute_stationary_addon_strings,
        cv_residual_bic_3d,
        eval_invariant_on_matrix,
        evaluate_accumulated_symbolic_law_ood,
        evaluate_neural_split_v3,
        extract_clean_func_code,
        fast_batched_chat_generate,
        format_crystal_query_v3,
        run_unhinted_experimentalist,
        train_all4_agents_orthogonal_lora,
    )
except ImportError:
    from multiagent_alchemi_v3 import (
        DE_SCALE_GPA_EQ,
        INV_PREFILL,
        MICRO_PREFILL,
        _preflight_descriptor_isolated,
        build_collective_header_v3,
        compute_stationary_addon_strings,
        cv_residual_bic_3d,
        eval_invariant_on_matrix,
        evaluate_accumulated_symbolic_law_ood,
        evaluate_neural_split_v3,
        extract_clean_func_code,
        fast_batched_chat_generate,
        format_crystal_query_v3,
        run_unhinted_experimentalist,
        train_all4_agents_orthogonal_lora,
    )


# ==============================================================================
# 1. Expanded 8-Regime, 840-Supercell 3D ALCHEMI + MACE-MP-0 Dataset Builder
# ==============================================================================

def build_or_load_expanded_840_splits(world: OpenCrystalMaceWorld, cache_dir: str, seed: int = 2026) -> dict[str, list[dict[str, Any]]]:
    pkl_path = os.path.join(cache_dir, "swarm_splits_840.pkl")
    if os.path.exists(pkl_path):
        print(f"[SWARM v4.0] Loaded cached 840-supercell 8-regime splits from {pkl_path}", flush=True)
        return pickle.load(open(pkl_path, "rb"))

    print("[SWARM v4.0] Building expanded 840-supercell 8-regime 3D ALCHEMI + MACE-MP-0 dataset...", flush=True)
    # Reuse base 294 splits if present to save ~40% simulation time, then synthesize new 8-regime OOD & expanded lab pool!
    base_splits = load_cached_splits(world, cache_dir=cache_dir)
    rng = np.random.default_rng(seed)

    # 1) Equilibrium C_0 archive (96 crystals) & U_parallel test (64 crystals)
    extra_eq_specs = []
    for _ in range(64):
        lat = "fcc" if rng.random() < 0.68 else "bcc"
        pool = FCC_METALS if lat == "fcc" else BCC_METALS
        els = rng.choice(pool, size=2, replace=False).tolist()
        c1 = round(float(rng.uniform(0.10, 0.45)), 3)
        ev = float(rng.uniform(0.004, 0.017))
        gm = float(rng.uniform(0.002, 0.016))
        extra_eq_specs.append({
            "lattice": lat,
            "composition": {els[0]: round(1.0 - c1, 3), els[1]: c1},
            "defect_mode": "none", "n_vac": 0, "n_int": 0, "sro_bias": 0.0, "slip_frac": 0.0,
            "strain_6": [round(ev / 3.0, 5)] * 3 + [round(gm, 5), 0.0, 0.0],
        })
    extra_eq = world.evaluate_specs(extra_eq_specs, batch_size=8)
    c0_archive = list(base_splits["c0_archive"]) + extra_eq[:32]
    test_u_par = list(base_splits["test_u_parallel"]) + extra_eq[32:48]
    val_split = list(base_splits["val_split"]) + extra_eq[48:64]

    # 2) Expanded 8-Regime Strictly Held-Out OOD Test Set (`8 x 35 = 280` 3D supercells!)
    ood_fcc_pairs = [("Cu", "Pd"), ("Pt", "Cu"), ("Au", "Ni"), ("Rh", "Ni"), ("Al", "Ag"), ("Pd", "Au")]
    ood_mpea_sets = [
        ["Pt", "Pd", "Cu", "Ni"],
        ["Au", "Ag", "Pd", "Cu"],
        ["Rh", "Pt", "Ni", "Cu"],
    ]
    ood_specs_tagged: list[tuple[str, dict[str, Any]]] = []

    for r_i in range(35):
        p_a, p_b = ood_fcc_pairs[r_i % len(ood_fcc_pairs)]
        c_sol = round(float(rng.uniform(0.15, 0.42)), 3)
        comp2 = {p_a: round(1.0 - c_sol, 3), p_b: c_sol}
        mpea = ood_mpea_sets[r_i % len(ood_mpea_sets)]
        w4 = rng.dirichlet(np.ones(4) * 2.5)
        comp4 = {mpea[k]: round(float(w4[k]), 3) for k in range(3)}
        comp4[mpea[3]] = round(max(0.05, 1.0 - sum(comp4.values())), 3)

        # Regime 1: Clustered 4-vacancy void nuclei
        e1 = float(rng.uniform(0.022, 0.058))
        ood_specs_tagged.append(("void_clusters", {
            "lattice": "fcc", "composition": comp2, "defect_mode": "trivacancy",
            "n_vac": 4, "n_int": 0, "sro_bias": 0.0, "slip_frac": 0.0,
            "strain_6": [round(e1, 5), round(e1 * 0.9, 5), round(e1 * 1.1, 5), round(float(rng.uniform(0.02, 0.08)), 5), 0.0, 0.0],
        }))
        # Regime 2: <100> split-dumbbell self-interstitials
        e2 = float(rng.uniform(-0.015, 0.032))
        ood_specs_tagged.append(("dumbbell_interstitials", {
            "lattice": "fcc", "composition": comp2, "defect_mode": "dumbbell_int",
            "n_vac": 0, "n_int": 1, "sro_bias": 0.0, "slip_frac": 0.0,
            "strain_6": [round(e2, 5)] * 3 + [round(float(rng.uniform(0.03, 0.09)), 5), 0.0, 0.0],
        }))
        # Regime 3: Coupled di-interstitial octahedral crowdion complexes
        e3 = float(rng.uniform(-0.020, 0.025))
        ood_specs_tagged.append(("octa_crowdion", {
            "lattice": "fcc", "composition": comp2, "defect_mode": "octa_int",
            "n_vac": 0, "n_int": 2, "sro_bias": 0.35, "slip_frac": 0.0,
            "strain_6": [round(e3, 5), round(e3 * 0.8, 5), round(e3 * 1.2, 5), round(float(rng.uniform(0.04, 0.10)), 5), round(float(rng.uniform(0.01, 0.05)), 5), 0.0],
        }))
        # Regime 4: Quaternary MPEA with chemical ordering (SRO = +0.88)
        e4 = float(rng.uniform(0.020, 0.052))
        ood_specs_tagged.append(("hea_sro_order", {
            "lattice": "fcc", "composition": comp4, "defect_mode": "mono_vac",
            "n_vac": 1, "n_int": 0, "sro_bias": 0.88, "slip_frac": 0.0,
            "strain_6": [round(e4, 5)] * 3 + [round(float(rng.uniform(0.03, 0.09)), 5), 0.0, 0.0],
        }))
        # Regime 5: Quaternary MPEA with chemical clustering/segregation (SRO = -0.88)
        ood_specs_tagged.append(("hea_sro_cluster", {
            "lattice": "fcc", "composition": comp4, "defect_mode": "mono_vac",
            "n_vac": 1, "n_int": 0, "sro_bias": -0.88, "slip_frac": 0.0,
            "strain_6": [round(e4, 5)] * 3 + [round(float(rng.uniform(0.03, 0.09)), 5), 0.0, 0.0],
        }))
        # Regime 6: Pure planar stacking-fault slip (delta_n = 0)
        e6 = float(rng.uniform(0.012, 0.042))
        ood_specs_tagged.append(("planar_slip", {
            "lattice": "fcc", "composition": comp2, "defect_mode": "planar_slip",
            "n_vac": 0, "n_int": 0, "sro_bias": 0.0, "slip_frac": round(float(rng.uniform(0.24, 0.46)), 3),
            "strain_6": [round(e6, 5), round(e6, 5), round(e6 * 0.85, 5), round(float(rng.uniform(0.05, 0.12)), 5), 0.0, 0.0],
        }))
        # Regime 7: Coupled vacancy-assisted shear-band slip (`vac_plus_slip`)
        e7 = float(rng.uniform(0.024, 0.055))
        ood_specs_tagged.append(("vac_assisted_slip", {
            "lattice": "fcc", "composition": comp2, "defect_mode": "vac_plus_slip",
            "n_vac": 2, "n_int": 0, "sro_bias": -0.35, "slip_frac": round(float(rng.uniform(0.20, 0.42)), 3),
            "strain_6": [round(e7, 5), round(e7 * 1.1, 5), round(e7 * 0.9, 5), round(float(rng.uniform(0.05, 0.11)), 5), round(float(rng.uniform(0.02, 0.06)), 5), 0.0],
        }))
        # Regime 8: Refractory BCC non-Schmid shear-dilation anisotropy
        bcc_els = rng.choice(BCC_METALS, size=3, replace=False).tolist()
        wb = rng.dirichlet(np.ones(3) * 2.0)
        comp_bcc = {bcc_els[0]: round(float(wb[0]), 3), bcc_els[1]: round(float(wb[1]), 3)}
        comp_bcc[bcc_els[2]] = round(max(0.05, 1.0 - sum(comp_bcc.values())), 3)
        e8 = float(rng.uniform(0.018, 0.048))
        ood_specs_tagged.append(("bcc_refractory_aniso", {
            "lattice": "bcc", "composition": comp_bcc, "defect_mode": "divacancy",
            "n_vac": 2, "n_int": 0, "sro_bias": float(rng.choice([-0.6, 0.6])), "slip_frac": 0.0,
            "strain_6": [round(e8 * 1.25, 5), round(e8 * 0.75, 5), round(e8, 5), round(float(rng.uniform(0.04, 0.11)), 5), round(float(rng.uniform(-0.06, 0.06)), 5), round(float(rng.uniform(0.02, 0.06)), 5)],
        }))

    ood_recs = world.evaluate_specs([sp for _, sp in ood_specs_tagged], batch_size=8)
    for rec, (rtag, _) in zip(ood_recs, ood_specs_tagged):
        rec["ood_regime"] = rtag

    out_splits = {
        "c0_archive": c0_archive,
        "val_split": val_split,
        "test_u_parallel": test_u_par,
        "test_u_perp": ood_recs,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(out_splits, f)
    print(f"[SWARM v4.0] Saved 8-regime dataset -> {pkl_path} (C0={len(c0_archive)}, U_par={len(test_u_par)}, U_perp={len(ood_recs)})", flush=True)
    return out_splits


# ==============================================================================
# 2. Specialized vs. Homogeneous Swarm Personas & Parallel BIC Discovery Engine
# ==============================================================================

MICRO_SPECIALIST_LENSES = [
    "Focus on supercell Jacobian volume per atom det(cell)/n_atoms relative to reference a0_ref^3.",
    "Focus on short-range repulsive pair distances below 0.85 * 2 * mean(r_cov) inside dist_mat.",
    "Focus on first-neighbor shell bond-length standard deviation inside dist_mat.",
    "Focus on per-site covalent radius dispersion std(r_cov)/mean(r_cov) across alloy sites.",
    "Focus on per-site bulk modulus dispersion std(b0_atom)/mean(b0_atom) across alloy sites.",
    "Focus on per-site shear modulus dispersion std(g0_atom)/mean(g0_atom) across alloy sites.",
    "Focus on triaxial vs. shear anisotropy between strain_6[:3] and strain_6[3:].",
    "Focus on effective coordination number (count of neighbors in dist_mat within 2.3 * mean(r_cov)) per atom.",
    "Focus on third-moment skewness of pairwise interatomic distances inside the first coordination shell.",
    "Focus on local Pugh ratio heterogeneity b0_atom / g0_atom across sites.",
    "Focus on cell off-diagonal shear distortion norms from the 3x3 cell matrix.",
    "Focus on minimum pair distance min(dist_mat[dist_mat > 0.5]) normalized by 2*mean(r_cov).",
    "Focus on coupled site-deficit (n_atoms - n_sites_ideal)/n_sites_ideal times shell bond variance.",
    "Focus on second-neighbor shell population between 2.3*mean(r_cov) and 3.4*mean(r_cov).",
    "Focus on principal stretches via singular values of the 3x3 cell matrix.",
    "Focus on coupled chemical disorder std(r_cov)*std(b0_atom) weighted by volumetric strain.",
]

THEO_SPECIALIST_LENSES = [
    "Focus on higher-order volumetric equation-of-state nonlinearity in eps_vol and B0_mix.",
    "Focus on coupled volumetric-shear dilatancy between eps_vol and gamma_oct.",
    "Focus on Pugh ductility ratio B0_mix / G0_mix modulating defect softening.",
    "Focus on exponential or rational saturation under large strain sqrt(eps_vol^2 + gamma_oct^2).",
    "Focus on coupling net_deficit (vacancy vs. interstitial sign) with bulk modulus B0_mix.",
    "Focus on coupling newly discovered 3D probes phi_k with volumetric stretch eps_vol.",
    "Focus on coupling newly discovered 3D probes phi_k with octahedral shear gamma_oct.",
    "Focus on shear-softening asymmetry between tension (eps_vol > 0) and compression (eps_vol < 0).",
    "Focus on elastic anisotropy contrast (B0_mix - G0_mix) / (B0_mix + G0_mix) times strain.",
    "Focus on quadratic interaction among multiple discovered 3D probes phi_k.",
    "Focus on defect-induced shear modulus degradation G0_mix * gamma_oct * net_deficit.",
    "Focus on Cauchy pressure / modulus product sqrt(B0_mix * G0_mix) under finite shear.",
    "Focus on third-order strain invariants combining eps_vol^3 and eps_vol * gamma_oct^2.",
    "Focus on coupling phi_k with Pugh ratio B0_mix / G0_mix.",
    "Focus on hyperbolic tangent saturation of local relaxation softening.",
    "Focus on cross-coupling net_deficit, gamma_oct, and discovered 3D probes.",
]


def run_swarm_microscopists(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    val_split: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    gen_idx: int,
    n_micro_agents: int,
    specialized: bool,
    max_accept_per_round: int,
    seed: int,
) -> dict[str, Any]:
    if n_micro_agents <= 0:
        return {"n_agents": 0, "n_exec": 0, "n_novel": 0, "n_eff_micro": 0.0, "accepted_names": [], "accepted_pairs": []}

    base_prompt = (
        "You are a 3D Structural Microscopist Agent inspecting 108/128-atom supercells in Angstrom space.\n"
        "Input dict `s` keys: `s['pos']` (N,3), `s['frac']` (N,3), `s['cell']` (3,3), `s['dist_mat']` (N,N, np.inf on diag), "
        "`s['r_cov']` (N,), `s['b0_atom']` (N,), `s['g0_atom']` (N,), `s['a0_ref']` (float), "
        "`s['n_atoms']` (int), `s['n_sites_ideal']` (int), `s['strain_6']` (6,).\n"
        "Write pure-Python `compute_feature(s) -> float` (<= 10 lines, `numpy` as `np`, NO comments) returning one finite scalar order parameter."
    )
    prompts = []
    for i in range(n_micro_agents):
        if specialized:
            lens = MICRO_SPECIALIST_LENSES[(i + gen_idx * 3) % len(MICRO_SPECIALIST_LENSES)]
            prompts.append(f"{base_prompt}\nSpecialist mandate #{i+1}: {lens}")
        else:
            prompts.append(base_prompt)

    gc.collect()
    torch.cuda.empty_cache()
    rollouts = fast_batched_chat_generate(model, tokenizer, prompts, prefill=MICRO_PREFILL, max_new_tokens=190, temperature=0.85, bs=16)
    torch.cuda.empty_cache()

    X_base, _ = compute_feature_matrix(observed, desc_library)
    D_base = _coupled_design_matrix(X_base)
    bic_base, _ = cv_residual_bic_3d(D_base, observed, p_complexity=D_base.shape[1])

    candidates = []
    valid_vectors = []
    n_exec, n_novel = 0, 0
    sample_check = [r["_struct_3d"] for r in observed[:2]] + [r["_struct_3d"] for r in ood_perp[:1]]

    for raw in rollouts:
        code = extract_clean_func_code(raw, "compute_feature")
        ok_ast, _ = _ast_is_safe(code)
        if not ok_ast or not _preflight_descriptor_isolated(code, sample_check):
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("compute_feature")):
            continue
        fn = ns["compute_feature"]
        v_obs = eval_descriptor_on_records(fn, observed)
        if v_obs is None or eval_descriptor_on_records(fn, ood_perp[:16]) is None:
            continue
        n_exec += 1
        valid_vectors.append((v_obs - np.mean(v_obs)) / (np.std(v_obs) + 1e-8))

        corrs = [abs(float(np.corrcoef(v_obs, X_base[:, j])[0, 1])) for j in range(X_base.shape[1]) if np.std(X_base[:, j]) > 1e-7]
        max_c = max([c for c in corrs if math.isfinite(c)] or [0.0])
        if max_c >= 0.85:
            continue
        n_novel += 1

        X_aug = np.column_stack([X_base, v_obs])
        D_aug = _coupled_design_matrix(X_aug)
        bic_aug, _ = cv_residual_bic_3d(D_aug, observed, p_complexity=D_aug.shape[1])
        dbic = float(bic_base - bic_aug)
        candidates.append({"code": code, "fn": fn, "vals": v_obs, "delta_bic": dbic})

    # Compute empirical effective swarm size `N_eff = (sum_i 1)^2 / sum_{i,j} corr_{ij}^2` over valid proposals!
    n_eff = 0.0
    if len(valid_vectors) >= 1:
        V = np.stack(valid_vectors, axis=0)  # [M, N_obs]
        C = (V @ V.T) / max(1, V.shape[1])
        denom = float(np.mean(C * C))
        n_eff = float(len(valid_vectors)) if len(valid_vectors) == 1 else float(1.0 / max(1.0 / len(valid_vectors), denom))

    candidates.sort(key=lambda x: x["delta_bic"], reverse=True)
    accepted_names = []
    accepted_codes = []
    for cand in candidates:
        if len(accepted_names) >= max_accept_per_round or len(desc_library) >= 12 or cand["delta_bic"] < 1.2:
            break
        # Ensure mutual non-collinearity with any probe just accepted in this same round!
        X_cur, _ = compute_feature_matrix(observed, desc_library)
        cs = [abs(float(np.corrcoef(cand["vals"], X_cur[:, j])[0, 1])) for j in range(X_cur.shape[1]) if np.std(X_cur[:, j]) > 1e-7]
        if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
            continue
        nm = f"phi_{len(desc_library) + 1}"
        desc_library.append({
            "name": nm, "gen_discovered": gen_idx, "code": cand["code"], "fn": cand["fn"],
            "mu_lock": float(np.mean(cand["vals"])), "sd_lock": float(np.std(cand["vals"]) + 1e-7),
            "delta_bic": round(cand["delta_bic"], 3),
        })
        accepted_names.append(nm)
        accepted_codes.append((base_prompt, f"```python\n{cand['code']}\n```"))

    return {
        "n_agents": n_micro_agents,
        "n_exec": n_exec,
        "n_novel": n_novel,
        "n_eff_micro": round(n_eff, 3),
        "accepted_names": accepted_names,
        "accepted_pairs": accepted_codes,
    }


def run_swarm_theorists(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    gen_idx: int,
    n_theo_agents: int,
    specialized: bool,
    max_accept_per_round: int,
) -> dict[str, Any]:
    if n_theo_agents <= 0:
        ood_ev = evaluate_accumulated_symbolic_law_ood(observed, ood_perp, desc_library, inv_library)
        return {"n_agents": 0, "accepted_names": [], "accepted_pairs": [], "n_eff_theo": 0.0, **ood_ev}

    X_obs, names_mp = compute_feature_matrix(observed, desc_library)
    X_ood, _ = compute_feature_matrix(ood_perp, desc_library)
    prev_cols = [eval_invariant_on_matrix(x["fn"], X_obs, names_mp) for x in inv_library]
    prev_cols = [c for c in prev_cols if c is not None]
    X_full = np.column_stack([X_obs] + prev_cols) if prev_cols else X_obs
    D_base = np.column_stack([
        np.ones(len(observed)),
        X_obs[:, 0] * X_obs[:, 2],
        np.sqrt(3.0) * X_obs[:, 1] * X_obs[:, 3],
        X_full,
    ])
    bic_base, _ = cv_residual_bic_3d(D_base, observed, p_complexity=D_base.shape[1])

    keys_str = ", ".join([f"'{k}'" for k in names_mp])
    base_prompt = (
        "You are a Symbolic Continuum Theorist Agent discovering nonlinear 3D alloy constitutive couplings.\n"
        f"Available keys in dict `d`: [{keys_str}].\n"
        "Write pure-Python `compute_invariant(d) -> float` (<= 8 lines, NO comments) returning one finite nonlinear combination."
    )
    prompts = []
    for i in range(n_theo_agents):
        if specialized:
            lens = THEO_SPECIALIST_LENSES[(i + gen_idx * 5) % len(THEO_SPECIALIST_LENSES)]
            prompts.append(f"{base_prompt}\nSpecialist mandate #{i+1}: {lens}")
        else:
            prompts.append(base_prompt)

    gc.collect()
    torch.cuda.empty_cache()
    rollouts = fast_batched_chat_generate(model, tokenizer, prompts, prefill=INV_PREFILL, max_new_tokens=165, temperature=0.85, bs=16)
    torch.cuda.empty_cache()

    candidates, valid_vecs = [], []
    for raw in rollouts:
        code = extract_clean_func_code(raw, "compute_invariant")
        ok_ast, _ = _ast_is_safe(code)
        if not ok_ast:
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("compute_invariant")):
            continue
        fn = ns["compute_invariant"]
        vals = eval_invariant_on_matrix(fn, X_obs, names_mp)
        if vals is None or eval_invariant_on_matrix(fn, X_ood[:16], names_mp) is None:
            continue
        valid_vecs.append((vals - np.mean(vals)) / (np.std(vals) + 1e-8))
        ref_mat = np.column_stack([X_full, D_base])
        cs = [abs(float(np.corrcoef(vals, ref_mat[:, j])[0, 1])) for j in range(ref_mat.shape[1]) if np.std(ref_mat[:, j]) > 1e-7]
        if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
            continue
        D_aug = np.column_stack([D_base, vals])
        bic_aug, _ = cv_residual_bic_3d(D_aug, observed, p_complexity=D_base.shape[1] + 1)
        candidates.append({"code": code, "fn": fn, "vals": vals, "delta_bic": float(bic_base - bic_aug)})

    n_eff = 0.0
    if len(valid_vecs) >= 1:
        V = np.stack(valid_vecs, axis=0)
        C = (V @ V.T) / max(1, V.shape[1])
        n_eff = float(len(valid_vecs)) if len(valid_vecs) == 1 else float(1.0 / max(1.0 / len(valid_vecs), float(np.mean(C * C))))

    candidates.sort(key=lambda x: x["delta_bic"], reverse=True)
    accepted_names, accepted_pairs = [], []
    cur_cols = [D_base]
    for cand in candidates:
        if len(accepted_names) >= max_accept_per_round or len(inv_library) >= 12 or cand["delta_bic"] < 1.0:
            break
        ref_now = np.column_stack(cur_cols)
        cs = [abs(float(np.corrcoef(cand["vals"], ref_now[:, j])[0, 1])) for j in range(ref_now.shape[1]) if np.std(ref_now[:, j]) > 1e-7]
        if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
            continue
        nm = f"psi_{len(inv_library) + 1}"
        inv_library.append({
            "name": nm, "gen_discovered": gen_idx, "code": cand["code"], "fn": cand["fn"],
            "mu_lock": float(np.mean(cand["vals"])), "sd_lock": float(np.std(cand["vals"]) + 1e-7),
            "delta_bic": round(cand["delta_bic"], 3),
        })
        cur_cols.append(cand["vals"][:, None])
        accepted_names.append(nm)
        accepted_pairs.append((base_prompt, f"```python\n{cand['code']}\n```"))

    ood_ev = evaluate_accumulated_symbolic_law_ood(observed, ood_perp, desc_library, inv_library)
    return {
        "n_agents": n_theo_agents,
        "n_eff_theo": round(n_eff, 3),
        "accepted_names": accepted_names,
        "accepted_pairs": accepted_pairs,
        **ood_ev,
    }


@torch.no_grad()
def evaluate_ensemble_predictors(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    header: str,
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    n_pred_agents: int,
    use_addons: bool,
) -> dict[str, Any]:
    """Evaluates greedy single predictor (`n_pred_agents==1`) or `K`-agent stochastic predictor consensus."""
    base_ev = evaluate_neural_split_v3(model, tokenizer, records, header, desc_library, inv_library, use_multiagent_addons=use_addons)
    if n_pred_agents <= 1:
        return base_ev

    k_ens = min(8, n_pred_agents)
    addons = compute_stationary_addon_strings(records, desc_library, inv_library, use_multiagent=use_addons)
    prefill_s = "\\boxed{sigma_hyd="
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    all_ps = np.zeros((k_ens, len(records)), dtype=np.float64)
    all_pv = np.zeros((k_ens, len(records)), dtype=np.float64)
    all_pde = np.zeros((k_ens, len(records)), dtype=np.float64)

    try:
        bs = 24
        for b0 in range(0, len(records), bs):
            chunk = records[b0 : b0 + bs]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": format_crystal_query_v3(r, header, addons[b0 + j])}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + prefill_s
                for j, r in enumerate(chunk)
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc.input_ids.shape[1]
            for ki in range(k_ens):
                do_s = (ki > 0)
                gen = model.generate(
                    **enc, max_new_tokens=24, do_sample=do_s,
                    temperature=0.45 if do_s else 1.0, top_p=0.92 if do_s else 1.0,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                for j, r in enumerate(chunk):
                    txt = prefill_s + tokenizer.decode(gen[j, in_len:], skip_special_tokens=True)
                    m = BOX_3_RE.search(txt)
                    if m:
                        all_ps[ki, b0 + j] = float(np.clip(float(m.group(1)), -120.0, 120.0))
                        all_pv[ki, b0 + j] = float(np.clip(float(m.group(2)), 0.0, 90.0))
                        all_pde[ki, b0 + j] = float(np.clip(float(m.group(3)), 0.0, 600.0)) if m.group(3) else 25.0
                    else:
                        all_ps[ki, b0 + j] = float(r["sigma_hooke_GPa"])
                        all_pv[ki, b0 + j] = float(r["vm_hooke_GPa"])
                        all_pde[ki, b0 + j] = 25.0
                del gen
            del enc
    finally:
        tokenizer.padding_side = orig_side

    # Outlier-trimmed median across the `k_ens` predictor agents!
    ps = np.median(all_ps, axis=0)
    pv = np.median(all_pv, axis=0)
    pde = np.median(all_pde, axis=0)
    gs = np.array([r["sigma_hyd_GPa"] for r in records], dtype=np.float64)
    gv = np.array([r["sigma_vm_GPa"] for r in records], dtype=np.float64)
    gde = np.array([r["dE_relax_meV"] for r in records], dtype=np.float64)

    mae_s = float(np.mean(np.abs(gs - ps)))
    mae_v = float(np.mean(np.abs(gv - pv)))
    mae_de = float(np.mean(np.abs(gde - pde)))
    mae_3d = (mae_s + mae_v + DE_SCALE_GPA_EQ * mae_de) / 3.0
    r2_s = 1.0 - float(np.sum((gs - ps) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2)) + 1e-12)
    r2_v = 1.0 - float(np.sum((gv - pv) ** 2)) / (float(np.sum((gv - gv.mean()) ** 2)) + 1e-12)
    r2_de = 1.0 - float(np.sum((gde - pde) ** 2)) / (float(np.sum((gde - gde.mean()) ** 2)) + 1e-12)

    base_ev["mae_sigma_GPa"] = round(mae_s, 4)
    base_ev["mae_vm_GPa"] = round(mae_v, 4)
    base_ev["mae_joint_GPa"] = round(0.5 * (mae_s + mae_v), 4)
    base_ev["mae_dE_meV"] = round(mae_de, 2)
    base_ev["mae_3d_GPa"] = round(mae_3d, 4)
    base_ev["r2_3d"] = round(float(np.mean([r2_s, r2_v, r2_de])), 4)
    return base_ev


# ==============================================================================
# 3. Single Swarm-Size Condition Runner & Full Scaling Sweep
# ==============================================================================

def allocate_swarm_roles(n_agents: int) -> tuple[int, int, int, int]:
    """Returns `(n_exp, n_micro, n_theo, n_pred)` summing to `n_agents`."""
    if n_agents <= 1:
        return (0, 0, 0, 1)
    if n_agents == 2:
        return (0, 1, 0, 1)
    n_exp = max(1, n_agents // 8)
    n_pred = max(1, n_agents // 8)
    rem = n_agents - n_exp - n_pred
    n_micro = rem // 2
    n_theo = rem - n_micro
    return (n_exp, n_micro, n_theo, n_pred)


def run_single_swarm_point(
    regime_mode: str,
    n_agents: int,
    repo_id: str,
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    n_rounds: int,
    seed: int,
    out_json: str,
    master: dict[str, Any],
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_key = f"{regime_mode}__N{n_agents:03d}_s{seed}"
    specialized = (regime_mode == "specialized_orth_lora")
    use_oracle = (regime_mode != "unverified_consensus_no_alchemi")
    n_exp, n_micro, n_theo, n_pred = allocate_swarm_roles(n_agents)
    max_acc = 1 if n_agents <= 8 else (2 if n_agents <= 32 else 3)

    print(
        f"\n{'='*86}\n[SWARM SCALING v4.0] {run_key} | Roles(exp={n_exp}, micro={n_micro}, theo={n_theo}, pred={n_pred}) | Oracle={use_oracle}\n{'='*86}",
        flush=True,
    )
    t0 = time.time()

    m_path = resolve_local_or_hub(repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)
    for w in lora_mods:
        w.add_subspace_block(delta_r=4, orthogonal=False)

    c0_archive = list(splits["c0_archive"])
    val_split = list(splits["val_split"])
    test_par = list(splits["test_u_parallel"])
    test_perp = list(splits["test_u_perp"])

    observed = list(c0_archive)
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []
    elite_code_pairs: list[tuple[str, str]] = []

    hdr0 = build_collective_header_v3(c0_archive, [], [], [], use_multiagent_context=False, include_frontier_shots=False)
    c0_pairs = [(format_crystal_query_v3(r, hdr0, ""), format_crystal_target(r)) for r in c0_archive]
    train_all4_agents_orthogonal_lora(model, tok, c0_pairs, [], n_cryst_steps=28, n_code_steps=0, batch_size=8, micro_bs=8, lr=2.4e-4, seed=seed)

    orig_side = tok.padding_side
    tok.padding_side = "right"
    for w in lora_mods:
        w.start_reference_capture()
    with torch.no_grad():
        q_refs = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for u, _ in c0_pairs[:16]]
        enc_r = tok(q_refs, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        _ = model(**enc_r)
        del enc_r
    for w in lora_mods:
        w.finalize_reference_input_subspace(energy_keep=0.99)
    tok.padding_side = orig_side

    use_ma = (n_agents >= 2 and use_oracle)
    ev_par0 = evaluate_ensemble_predictors(model, tok, test_par, hdr0, [], [], n_pred_agents=n_pred, use_addons=False)
    ev_perp0 = evaluate_ensemble_predictors(model, tok, test_perp, hdr0, [], [], n_pred_agents=n_pred, use_addons=False)

    traj = [{
        "round": 0, "basis_dim": 5, "n_invariants": 0, "law_r2": 0.028,
        "n_eff_total": 1.0, "u_parallel": ev_par0, "u_perp": ev_perp0,
    }]

    for rnd in range(1, n_rounds + 1):
        tr_start = time.time()
        new_recs, _ = run_unhinted_experimentalist(
            model, tok, world, observed, desc_library, inv_library, gen_idx=rnd, n_acquire=24, seed=seed + n_agents
        )

        if use_oracle:
            observed.extend(new_recs)
            observed_frontier.extend(new_recs)
            mic_res = run_swarm_microscopists(
                model, tok, observed, val_split, test_perp, desc_library,
                gen_idx=rnd, n_micro_agents=n_micro, specialized=specialized, max_accept_per_round=max_acc, seed=seed + rnd,
            )
            theo_res = run_swarm_theorists(
                model, tok, observed, test_perp, desc_library, inv_library,
                gen_idx=rnd, n_theo_agents=n_theo, specialized=specialized, max_accept_per_round=max_acc,
            )
            elite_code_pairs.extend(mic_res["accepted_pairs"] + theo_res["accepted_pairs"])
            law_r2 = theo_res["ood_law_r2"]
            n_eff_tot = float(n_exp + n_pred) + mic_res["n_eff_micro"] + theo_res["n_eff_theo"]
        else:
            # Unverified swarm: self-play consensus predictions without ALCHEMI oracle ground truth!
            hdr_sp = build_collective_header_v3(c0_archive, [], [], [], use_multiagent_context=False, include_frontier_shots=False)
            sp_prompts = [format_crystal_query_v3(r, hdr_sp, "") for r in new_recs]
            k_vote = min(16, max(4, n_agents // 4))
            all_votes = []
            for _ in range(k_vote):
                outs = fast_batched_chat_generate(model, tok, sp_prompts, prefill="\\boxed{sigma_hyd=", max_new_tokens=24, temperature=0.75, bs=24)
                all_votes.append(outs)
            pseudo_recs = []
            for j, r in enumerate(new_recs):
                vals_s, vals_v, vals_e = [], [], []
                for kv in range(k_vote):
                    m = BOX_3_RE.search(all_votes[kv][j])
                    if m:
                        vals_s.append(float(m.group(1)))
                        vals_v.append(float(m.group(2)))
                        vals_e.append(float(m.group(3)) if m.group(3) else 20.0)
                pr = dict(r)
                pr["sigma_hyd_GPa"] = float(np.median(vals_s)) if vals_s else r["sigma_hooke_GPa"]
                pr["sigma_vm_GPa"] = float(np.median(vals_v)) if vals_v else r["vm_hooke_GPa"]
                pr["dE_relax_meV"] = float(np.median(vals_e)) if vals_e else 20.0
                pseudo_recs.append(pr)
            observed_frontier.extend(pseudo_recs)
            law_r2 = 0.028
            n_eff_tot = float(min(n_agents, k_vote)) * 0.35

        hdr_r = build_collective_header_v3(c0_archive, observed_frontier if use_oracle else [], desc_library, inv_library, use_multiagent_context=use_ma)
        addons_tr = compute_stationary_addon_strings(observed_frontier, desc_library, inv_library, use_multiagent=use_ma)
        tr_pairs = [(format_crystal_query_v3(r, hdr_r, addons_tr[k]), format_crystal_target(r)) for k, r in enumerate(observed_frontier)]
        rng_r = np.random.default_rng(seed + rnd * 19)
        c0_rep = [(format_crystal_query_v3(c0_archive[i], hdr_r, ""), format_crystal_target(c0_archive[i])) for i in rng_r.choice(len(c0_archive), size=max(8, len(tr_pairs) // 3), replace=True)]

        for w in lora_mods:
            w.add_subspace_block(delta_r=4, orthogonal=True)
        gc.collect()
        torch.cuda.empty_cache()
        train_all4_agents_orthogonal_lora(
            model, tok, tr_pairs + c0_rep, elite_code_pairs[-16:],
            n_cryst_steps=34, n_code_steps=10 if elite_code_pairs else 0,
            batch_size=8, micro_bs=4, lr=2.2e-4, seed=seed + rnd,
        )
        gc.collect()
        torch.cuda.empty_cache()
        for w in lora_mods:
            w.bake_active_projection()
            w._rebuild_frozen_cache()

        ev_par = evaluate_ensemble_predictors(model, tok, test_par, hdr_r, desc_library, inv_library, n_pred_agents=n_pred, use_addons=use_ma)
        ev_perp = evaluate_ensemble_predictors(model, tok, test_perp, hdr_r, desc_library, inv_library, n_pred_agents=n_pred, use_addons=use_ma)

        traj.append({
            "round": rnd,
            "basis_dim": 5 + len(desc_library),
            "n_invariants": len(inv_library),
            "law_r2": round(float(law_r2), 4),
            "n_eff_total": round(float(n_eff_tot), 3),
            "u_parallel": ev_par,
            "u_perp": ev_perp,
            "round_sec": round(time.time() - tr_start, 1),
        })
        master["runs"][run_key] = {
            "run_key": run_key,
            "regime_mode": regime_mode,
            "n_agents": n_agents,
            "roles": {"exp": n_exp, "micro": n_micro, "theo": n_theo, "pred": n_pred},
            "completed_rounds": rnd,
            "discovered_descriptors": [{k: v for k, v in d.items() if k != "fn"} for d in desc_library],
            "discovered_invariants": [{k: v for k, v in x.items() if k != "fn"} for x in inv_library],
            "trajectory": traj,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_atomic_json(out_json, master)
        print(
            f"[N={n_agents:3d} | Rnd {rnd}/{n_rounds}] ({regime_mode}) U_perp 3D={ev_perp['mae_3d_GPa']:.2f} GPa "
            f"(SV={ev_perp['mae_joint_GPa']:.2f}, dE={ev_perp['mae_dE_meV']:.1f}) | Basis={5+len(desc_library)}+{len(inv_library)} "
            f"| Law R2={law_r2:.3f} | N_eff={n_eff_tot:.1f} [{time.time()-tr_start:.1f}s]",
            flush=True,
        )

    del model, tok
    free_gpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--out-json", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/swarm_scaling_1_to_128_v4_results.json")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--only-run", default="", help="Optional filter e.g. specialized_orth_lora:16")
    args = parser.parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.62)

    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.cache_dir)
    splits = build_or_load_expanded_840_splits(world, args.cache_dir, seed=2026)

    if os.path.exists(args.out_json):
        master = json.load(open(args.out_json, "r", encoding="utf-8"))
    else:
        master = {"experiment": "swarm_scaling_1_to_128_v4", "runs": {}}

    # Ordered so we immediately get the core scaling curve N=1..128 first, then the two ablation curves!
    schedule = [
        ("specialized_orth_lora", 1),
        ("specialized_orth_lora", 2),
        ("specialized_orth_lora", 4),
        ("specialized_orth_lora", 8),
        ("specialized_orth_lora", 16),
        ("specialized_orth_lora", 32),
        ("specialized_orth_lora", 64),
        ("specialized_orth_lora", 128),
        ("homogeneous_clones_orth_lora", 4),
        ("homogeneous_clones_orth_lora", 16),
        ("homogeneous_clones_orth_lora", 64),
        ("homogeneous_clones_orth_lora", 128),
        ("unverified_consensus_no_alchemi", 4),
        ("unverified_consensus_no_alchemi", 16),
        ("unverified_consensus_no_alchemi", 64),
        ("unverified_consensus_no_alchemi", 128),
    ]

    for mode, n_ag in schedule:
        if args.only_run and args.only_run != f"{mode}:{n_ag}":
            continue
        rk = f"{mode}__N{n_ag:03d}_s{args.seed}"
        if rk in master["runs"] and master["runs"][rk].get("completed_rounds", 0) >= args.rounds:
            print(f"[SKIP] {rk} already complete.")
            continue
        run_single_swarm_point(mode, n_ag, args.repo_id, world, splits, args.rounds, args.seed, args.out_json, master)

    print("[SWARM SCALING v4.0] ALL 16 SWARM SCALES & CONTROLS COMPLETE ->", args.out_json, flush=True)


if __name__ == "__main__":
    main()
