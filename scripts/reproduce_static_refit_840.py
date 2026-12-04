#!/usr/bin/env python3
"""
Reproducible Post-Hoc 208-Supercell Static-Refit Evaluation on Locked 280-Supercell OOD Test Set
(`results/swarm_splits_840.pkl` -> `results/static_refit_840_metrics.json`).

Protocol (answering Review Items B1, B2, B5, and F1):
  - `swarm_splits_840.pkl` stores 488 cached 3D ALCHEMI + MACE-MP-0 supercells:
      * `tr_set` (208 equilibrium/near-equilibrium supercells):
        `96 c0_archive + 64 val_split + 48 test_u_parallel`
      * `te_set` (280 strictly held-out OOD defect/strain supercells across 8 regimes):
        `test_u_perp` (`8 x 35 = 280` supercells)
    (During live swarm campaigns, agents actively simulate ~144-1,632 additional 3D supercells;
     post-hoc static refit re-evaluates each run's final saved `discovered_descriptors` and
     `discovered_invariants` on the common 208-supercell cached reference pool via Ridge `lambda=2.0`,
     after applying `prune_superseded_basis_terms` on `tr_set`.)
  - Stores exact per-target MAEs (`mae_hyd_GPa`, `mae_vm_GPa`, `mae_dE_meV`), joint stress MAE,
    variance-balanced 3D NMAE (`MAD = [6.382 GPa, 1.931 GPa, 87.21 meV/atom]`), and 3-property R^2.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from typing import Any
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from run_multiagent_alchemi_rsi import _exec_with_timeout, compute_feature_matrix
from multiagent_alchemi_v3 import build_symbolic_design, DE_SCALE_GPA_EQ
from run_overnight_scale_depth_swarm_v7 import prune_superseded_basis_terms

MAD_840 = np.array([6.382, 1.931, 87.21], dtype=np.float64)


def evaluate_run_static_refit(run_obj: dict[str, Any], tr_set: list[dict], te_set: list[dict]) -> dict[str, Any]:
    descs = run_obj.get("discovered_descriptors", [])
    invs = run_obj.get("discovered_invariants", [])
    dl = [{**d, "fn": _exec_with_timeout(d["code"], 2)["compute_feature"]} for d in descs]
    il = [{**x, "fn": _exec_with_timeout(x["code"], 2)["compute_invariant"]} for x in invs]

    prune_superseded_basis_terms(tr_set, dl, il, rnd=999)

    Xtr, nm = compute_feature_matrix(tr_set, dl)
    Xte, _ = compute_feature_matrix(te_set, dl)
    Dtr = build_symbolic_design(Xtr, nm, il)
    Dte = build_symbolic_design(Xte, nm, il)

    Ytr = np.column_stack([
        [c["sigma_hyd_GPa"] for c in tr_set],
        [c["sigma_vm_GPa"] for c in tr_set],
        [DE_SCALE_GPA_EQ * c["dE_relax_meV"] for c in tr_set],
    ])
    Yte = np.column_stack([
        [c["sigma_hyd_GPa"] for c in te_set],
        [c["sigma_vm_GPa"] for c in te_set],
        [DE_SCALE_GPA_EQ * c["dE_relax_meV"] for c in te_set],
    ])

    mu = Dtr.mean(axis=0, keepdims=True)
    sd = Dtr.std(axis=0, keepdims=True) + 1e-7
    Ptr = np.column_stack([np.clip((Dtr - mu) / sd, -6.0, 6.0), np.ones(len(tr_set))])
    Pte = np.column_stack([np.clip((Dte - mu) / sd, -6.0, 6.0), np.ones(len(te_set))])

    reg = 2.0 * np.eye(Ptr.shape[1])
    reg[-1, -1] = 1e-6
    pr = Pte @ np.linalg.solve(Ptr.T @ Ptr + reg, Ptr.T @ Ytr)
    pr[:, 0] = np.clip(pr[:, 0], -120.0, 120.0)
    pr[:, 1] = np.clip(pr[:, 1], 0.0, 90.0)
    pr[:, 2] = np.clip(pr[:, 2], 0.0, 60.0)

    r2_targets = [
        float(1.0 - np.sum((Yte[:, j] - pr[:, j]) ** 2) / (np.sum((Yte[:, j] - Yte[:, j].mean()) ** 2) + 1e-12))
        for j in range(3)
    ]
    r2_3d = float(np.mean(r2_targets))
    mh = float(np.mean(np.abs(Yte[:, 0] - pr[:, 0])))
    mv = float(np.mean(np.abs(Yte[:, 1] - pr[:, 1])))
    md = float(np.mean(np.abs(Yte[:, 2] - pr[:, 2]))) / DE_SCALE_GPA_EQ
    msv = 0.5 * (mh + mv)
    nmae_3d = float(np.mean(np.array([mh, mv, md]) / MAD_840))

    return {
        "refit_r2_3d": round(r2_3d, 4),
        "refit_r2_hyd": round(r2_targets[0], 4),
        "refit_r2_vm": round(r2_targets[1], 4),
        "refit_r2_dE": round(r2_targets[2], 4),
        "refit_mae_hyd_GPa": round(mh, 4),
        "refit_mae_vm_GPa": round(mv, 4),
        "refit_mae_stress_GPa": round(msv, 4),
        "refit_mae_dE_meV": round(md, 3),
        "refit_nmae_3d": round(nmae_3d, 4),
        "n_retained_probes": len(dl),
        "n_retained_laws": len(il),
    }


def main() -> None:
    pkl_path = os.path.join(ROOT_DIR, "results", "swarm_splits_840.pkl")
    sp = pickle.load(open(pkl_path, "rb"))
    tr_set = [c for k, v in sp.items() if k != "test_u_perp" for c in v]
    te_set = sp["test_u_perp"]

    sources = [
        ("results/overnight_v7_N128_R48_results.json", "overnight_v7_trunk_persr8_prune1__N128_R48_s101"),
        ("results/overnight_v7_N256_R32_results.json", "overnight_v7_trunk_persr8_prune1__N256_R32_s101"),
        ("results/individual_128lora_trunk_10rnd_v6_results.json", "indiv64_trunk_and_64lora_64traits__N128_s101"),
        ("results/individual_128lora_notrunk_10rnd_v6_results.json", "indiv64_pure_64lora_no_trunk_64traits__N128_s101"),
        ("results/individual_64lora_64traits_v6_results.json", "indiv64_trunk_and_64lora_64traits__N064_s101"),
        ("results/individual_64lora_notrunk_v6_results.json", "indiv64_pure_64lora_no_trunk_64traits__N064_s101"),
        ("results/emergent_scarcity_branched_64_results.json", "emergent_scarcity_branched_orth_lora__N064_s101"),
        ("results/emergent_role_differentiation_v5_complete.json", "emergent_stigmergic_orth_lora__N128_s101"),
        ("results/emergent_role_differentiation_v5_complete.json", "emergent_stigmergic_orth_lora__N064_s101"),
        ("results/emergent_role_differentiation_v5_complete.json", "emergent_specialized_weights_lora__N064_s101"),
        ("results/emergent_role_differentiation_v5_complete.json", "emergent_no_board_orth_lora__N064_s101"),
        ("results/swarm_scaling_1_to_128_v4_complete.json", "specialized_orth_lora__N128_s101"),
        ("results/swarm_scaling_1_to_128_v4_complete.json", "specialized_orth_lora__N064_s101"),
        ("results/swarm_scaling_1_to_128_v4_complete.json", "homogeneous_clones_orth_lora__N128_s101"),
        ("results/swarm_scaling_1_to_128_v4_complete.json", "homogeneous_clones_orth_lora__N064_s101"),
    ]

    out_metrics: dict[str, Any] = {
        "protocol": {
            "split_file": "results/swarm_splits_840.pkl",
            "n_refit_train_supercells": len(tr_set),
            "refit_train_partitions": {k: len(v) for k, v in sp.items() if k != "test_u_perp"},
            "n_ood_test_supercells": len(te_set),
            "ridge_lambda": 2.0,
            "mad_840": MAD_840.tolist(),
        },
        "runs": {},
    }

    for rel_json, run_key in sources:
        d = json.load(open(os.path.join(ROOT_DIR, rel_json)))["runs"][run_key]
        res = evaluate_run_static_refit(d, tr_set, te_set)
        out_metrics["runs"][run_key] = res
        print(f"{run_key:52s} -> R2={res['refit_r2_3d']:.3f} | Stress={res['refit_mae_stress_GPa']:.2f} GPa | dE={res['refit_mae_dE_meV']:.1f} meV | NMAE={res['refit_nmae_3d']:.3f}")

    out_json = os.path.join(ROOT_DIR, "results", "static_refit_840_metrics.json")
    with open(out_json, "w") as f:
        json.dump(out_metrics, f, indent=2)
    print(f"Saved reproducible static-refit metrics -> {out_json}")


if __name__ == "__main__":
    main()
