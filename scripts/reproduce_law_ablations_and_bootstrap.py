"""
Zero-Training CPU Verification, Feature Ablations, Paired Bootstrap CIs,
Baseline Controls, and SRO-Sign Diagnostics for Section 2.5.5 (`v3.2`).

Reproduces directly from `results/multiagent_alchemi_v3_complete_6arms.json`
and `base_splits_294.pkl` (150 held-out 3D test supercells across 5 hidden
defect regimes):
  1. Saved Generation-10 & Rounds 7-10 Symbolic Law vs. Neural Predictor
     Joint Stress MAE (`0.5*(|dsigma_hyd| + |dsigma_vm|)`) and 3D MAE (`GPa`),
     plus Rounds 3-10 vs. Generation-10 Symbolic Law R^2 across all 6 arms.
  2. `Z_0`-only Ridge baseline (`desc_library=[]`, `inv_library=[]`) and
     per-supercell paired 10,000-resample bootstrap 95% CIs across the 150
     held-out `test_u_perp` supercells comparing discovered symbolic laws
     (`Shared Orth. LoRA` vs. `Isolated 4-Adapter`, `Frozen MA`, `Unconstrained`,
     and `Z_0`-only Ridge).
  3. Drop-one feature ablation of all 6 discovered coordinates (`phi_1..3`,
     `psi_1..3`) in `Shared Orth. LoRA`.
  4. Constant/median baselines for 3D relaxation energy `dE_relax` (`meV/atom`)
     and neural vs. symbolic-law `R^2_dE`.
  5. Per-regime Generation-10 and Rounds 7-10 tail means for both Joint Stress
     MAE (`GPa`) and Combined 3D MAE (`GPa`).
  6. Chemical short-range-order (`SRO`) sign split (`15` clustered `SRO = +0.9`
     vs. `15` ordered `SRO = -0.9` 4-element MPEA test supercells), exact site-
     permutation invariance check of `phi_1..3`, and FCC (`N=108`) vs. BCC
     (`N=128`) cell-volume coupling of `phi_1`.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from typing import Any

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from multiagent_alchemi_v3 import (
    DE_SCALE_GPA_EQ,
    _exec_with_timeout,
    build_symbolic_design,
    compute_feature_matrix,
    cv_residual_bic_3d,
    eval_descriptor_on_records,
)


def rehydrate_arm_libraries(arm_obj: dict[str, Any], fit_records: list[dict[str, Any]]):
    desc_lib = []
    for d in arm_obj.get("discovered_descriptors", []):
        ns = _exec_with_timeout(d["code"], sec=2)
        fn = ns["compute_feature"]
        vals = eval_descriptor_on_records(fn, fit_records)
        desc_lib.append({
            "name": d["name"],
            "gen_discovered": d["gen"],
            "code": d["code"],
            "fn": fn,
            "mu_lock": float(np.mean(vals)),
            "sd_lock": float(np.std(vals) + 1e-7),
            "delta_bic": d["delta_bic"],
            "max_corr_prev": d["max_corr_prev"],
        })
    inv_lib = []
    for x in arm_obj.get("discovered_invariants", []):
        ns = _exec_with_timeout(x["code"], sec=2)
        fn = ns["compute_invariant"]
        inv_lib.append({
            "name": x["name"],
            "gen_discovered": x["gen"],
            "code": x["code"],
            "fn": fn,
            "mu_lock": 0.0,
            "sd_lock": 1.0,
            "delta_bic": x["delta_bic"],
            "max_corr_prev": x["max_corr_prev"],
        })
    return desc_lib, inv_lib


def fit_predict_symbolic_law_per_crystal(
    observed: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exact Ridge evaluation from `evaluate_accumulated_symbolic_law_ood`, also returning per-crystal errors."""
    X_obs, names_mp = compute_feature_matrix(observed, desc_library)
    X_ood, _ = compute_feature_matrix(ood_perp, desc_library)
    D_obs = build_symbolic_design(X_obs, names_mp, inv_library)
    D_ood = build_symbolic_design(X_ood, names_mp, inv_library)

    _, cv_r2 = cv_residual_bic_3d(D_obs, observed, p_complexity=D_obs.shape[1])

    Y_obs = np.column_stack([
        [r["sigma_hyd_GPa"] for r in observed],
        [r["sigma_vm_GPa"] for r in observed],
        [DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in observed],
    ])
    mu = D_obs.mean(axis=0, keepdims=True)
    sd = D_obs.std(axis=0, keepdims=True) + 1e-7
    Ps_tr = np.column_stack([np.clip((D_obs - mu) / sd, -6.0, 6.0), np.ones(len(observed))])
    Ps_te = np.column_stack([np.clip((D_ood - mu) / sd, -6.0, 6.0), np.ones(len(ood_perp))])

    reg = 2.0 * np.eye(Ps_tr.shape[1])
    reg[-1, -1] = 1e-6
    W = np.linalg.solve(Ps_tr.T @ Ps_tr + reg, Ps_tr.T @ Y_obs)
    pred = Ps_te @ W
    pred[:, 0] = np.clip(pred[:, 0], -120.0, 120.0)
    pred[:, 1] = np.clip(pred[:, 1], 0.0, 90.0)
    pred[:, 2] = np.clip(pred[:, 2], 0.0, 60.0)

    Y_ood = np.column_stack([
        [r["sigma_hyd_GPa"] for r in ood_perp],
        [r["sigma_vm_GPa"] for r in ood_perp],
        [DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in ood_perp],
    ])
    r2_cols = [
        1.0 - float(np.sum((Y_ood[:, j] - pred[:, j]) ** 2)) / (float(np.sum((Y_ood[:, j] - Y_ood[:, j].mean()) ** 2)) + 1e-12)
        for j in range(3)
    ]
    abs_err = np.abs(Y_ood - pred)
    per_sv = 0.5 * (abs_err[:, 0] + abs_err[:, 1])
    per_3d = np.mean(abs_err, axis=1)
    per_de_mev = abs_err[:, 2] / DE_SCALE_GPA_EQ

    return {
        "cv_r2": round(float(cv_r2), 4),
        "ood_law_r2": round(float(np.mean(r2_cols)), 4),
        "ood_law_r2_stress": round(float(0.5 * (r2_cols[0] + r2_cols[1])), 4),
        "ood_law_r2_dE": round(float(r2_cols[2]), 4),
        "ood_law_mae_GPa": round(float(np.mean(per_sv)), 4),
        "ood_law_mae_3d_GPa": round(float(np.mean(per_3d)), 4),
        "ood_law_mae_dE_meV": round(float(np.mean(per_de_mev)), 2),
        "per_sv": per_sv,
        "per_3d": per_3d,
        "per_de_mev": per_de_mev,
        "pred": pred,
    }


def paired_bootstrap_ci(err_a: np.ndarray, err_b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> dict[str, float]:
    """Paired bootstrap over the 150 test supercells for `err_b - err_a` (positive means `a` has lower error)."""
    rng = np.random.default_rng(seed)
    diff = err_b - err_a
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    p_two = 2.0 * min(float(np.mean(means <= 0.0)), float(np.mean(means >= 0.0)))
    return {
        "mean_gain_b_minus_a": round(float(np.mean(diff)), 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
        "p_two_sided_boot": round(float(p_two), 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-json", default=os.path.join(REPO_ROOT, "results", "multiagent_alchemi_v3_complete_6arms.json"))
    ap.add_argument("--splits-pkl", default="")
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "results", "multiagent_v3_law_ablations_and_controls.json"))
    args = ap.parse_args()

    data = json.load(open(args.results_json, "r", encoding="utf-8"))
    arms = data["arms"]

    # 1. Extract exact saved trajectory summaries across all 6 arms
    arm_summary = {}
    for k, a in arms.items():
        tr = a["trajectory"]
        tail = tr[7:11]
        r3_10 = tr[3:11]
        g10 = tr[10]
        arm_summary[k] = {
            "neural_tail_stress_mean_GPa": round(float(np.mean([t["u_perp"]["mae_joint_GPa"] for t in tail])), 3),
            "neural_tail_stress_sd_GPa": round(float(np.std([t["u_perp"]["mae_joint_GPa"] for t in tail])), 3),
            "neural_gen10_stress_GPa": round(float(g10["u_perp"]["mae_joint_GPa"]), 3),
            "neural_best_stress_GPa": round(float(min(t["u_perp"]["mae_joint_GPa"] for t in tr)), 3),
            "neural_tail_3d_mean_GPa": round(float(np.mean([t["u_perp"]["mae_3d_GPa"] for t in tail])), 3),
            "neural_tail_3d_sd_GPa": round(float(np.std([t["u_perp"]["mae_3d_GPa"] for t in tail])), 3),
            "neural_gen10_3d_GPa": round(float(g10["u_perp"]["mae_3d_GPa"]), 3),
            "neural_best_3d_GPa": round(float(min(t["u_perp"]["mae_3d_GPa"] for t in tr)), 3),
            "neural_tail_dE_mean_meV": round(float(np.mean([t["u_perp"]["mae_dE_meV"] for t in tail])), 2),
            "neural_tail_dE_sd_meV": round(float(np.std([t["u_perp"]["mae_dE_meV"] for t in tail])), 2),
            "neural_gen10_dE_meV": round(float(g10["u_perp"]["mae_dE_meV"]), 2),
            "neural_best_r2_dE": round(float(max(t["u_perp"]["r2_dE"] for t in tr)), 4),
            "neural_gen10_r2_dE": round(float(g10["u_perp"]["r2_dE"]), 4),
            "nll_gen0": round(float(tr[0]["u_perp"]["nll"]), 4),
            "nll_best": round(float(min(t["u_perp"]["nll"] for t in tr)), 4),
            "nll_best_gen": int(np.argmin([t["u_perp"]["nll"] for t in tr])),
            "nll_gen10": round(float(g10["u_perp"]["nll"]), 4),
            "u_par_gen10_3d_GPa": round(float(g10["u_parallel"]["mae_3d_GPa"]), 3),
            "u_par_tail_3d_mean_GPa": round(float(np.mean([t["u_parallel"]["mae_3d_GPa"] for t in tail])), 3),
            "saved_law_gen10_stress_GPa": round(float(g10["theorist_agent"]["ood_law_mae_GPa"]), 3),
            "saved_law_gen10_3d_GPa": round(float(g10["theorist_agent"]["ood_law_mae_3d_GPa"]), 3),
            "saved_law_gen10_r2": round(float(g10["theorist_agent"]["ood_law_r2"]), 4),
            "saved_law_gen10_r2_stress": round(float(g10["theorist_agent"]["ood_law_r2_stress"]), 4),
            "saved_law_gen10_r2_dE": round(float(g10["theorist_agent"]["ood_law_r2_dE"]), 4),
            "saved_law_rounds3_10_r2_mean": round(float(np.mean([t["theorist_agent"]["ood_law_r2"] for t in r3_10])), 4),
            "saved_law_rounds3_10_r2_sd": round(float(np.std([t["theorist_agent"]["ood_law_r2"] for t in r3_10])), 4),
            "saved_law_tail_stress_mean_GPa": round(float(np.mean([t["theorist_agent"]["ood_law_mae_GPa"] for t in tail])), 3),
            "saved_law_tail_3d_mean_GPa": round(float(np.mean([t["theorist_agent"]["ood_law_mae_3d_GPa"] for t in tail])), 3),
            "regime_gen10_stress_GPa": g10["u_perp"]["regime_mae_GPa"],
            "regime_gen10_3d_GPa": g10["u_perp"]["regime_mae_3d_GPa"],
            "regime_tail_stress_mean_GPa": {
                reg: round(float(np.mean([t["u_perp"]["regime_mae_GPa"][reg] for t in tail])), 3)
                for reg in sorted(g10["u_perp"]["regime_mae_GPa"])
            },
            "regime_tail_3d_mean_GPa": {
                reg: round(float(np.mean([t["u_perp"]["regime_mae_3d_GPa"][reg] for t in tail])), 3)
                for reg in sorted(g10["u_perp"]["regime_mae_3d_GPa"])
            },
        }

    out: dict[str, Any] = {"arm_trajectory_summary": arm_summary}

    # 2. If `base_splits_294.pkl` is provided, run exact per-supercell CPU controls
    splits_path = args.splits_pkl
    if not splits_path:
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        default_cand = os.path.join(root_dir, "results", "base_splits_294.pkl")
        if os.path.exists(default_cand):
            splits_path = default_cand

    if splits_path and os.path.exists(splits_path):
        splits = pickle.load(open(splits_path, "rb"))
        c0 = splits["c0_archive"]
        val = splits["val_split"]
        par = splits["test_u_parallel"]
        ood = splits["test_u_perp"]
        obs_static = c0 + val

        out["split_counts"] = {
            "c0_archive": len(c0),
            "val_split": len(val),
            "test_u_parallel": len(par),
            "test_u_perp": len(ood),
            "static_total": len(c0) + len(val) + len(par) + len(ood),
            "active_alchemi_queries_per_arm": 160,
            "grand_total_with_active_pool": len(c0) + len(val) + len(par) + len(ood) + 160,
        }

        # Constant/median dE_relax baselines and Hooke stress baseline
        gde = np.array([r["dE_relax_meV"] for r in ood], dtype=np.float64)
        c0_med = float(np.median([r["dE_relax_meV"] for r in c0]))
        val_med = float(np.median([r["dE_relax_meV"] for r in val]))
        obs_med = float(np.median([r["dE_relax_meV"] for r in obs_static]))
        ood_med = float(np.median(gde))
        ood_mean = float(np.mean(gde))

        gs = np.array([r["sigma_hyd_GPa"] for r in ood])
        gv = np.array([r["sigma_vm_GPa"] for r in ood])
        hs = np.array([r["sigma_hooke_GPa"] for r in ood])
        hv = np.array([r["vm_hooke_GPa"] for r in ood])
        hooke_per_sv = 0.5 * (np.abs(gs - hs) + np.abs(gv - hv))
        hooke_per_3d = (np.abs(gs - hs) + np.abs(gv - hv) + DE_SCALE_GPA_EQ * np.abs(gde - 0.0)) / 3.0

        out["baselines_on_150_ood_crystals"] = {
            "hooke_joint_stress_MAE_GPa": round(float(np.mean(hooke_per_sv)), 4),
            "hooke_3d_MAE_GPa_zero_dE": round(float(np.mean(hooke_per_3d)), 4),
            "dE_test_mean_meV": round(ood_mean, 2),
            "dE_test_median_meV": round(ood_med, 2),
            "dE_MAE_predicting_c0_median_meV": round(float(np.mean(np.abs(gde - c0_med))), 2),
            "dE_MAE_predicting_val_median_meV": round(float(np.mean(np.abs(gde - val_med))), 2),
            "dE_MAE_predicting_c0_plus_val_median_meV": round(float(np.mean(np.abs(gde - obs_med))), 2),
            "dE_MAE_predicting_oracle_test_median_meV": round(float(np.mean(np.abs(gde - ood_med))), 2),
            "dE_MAE_predicting_oracle_test_mean_meV": round(float(np.mean(np.abs(gde - ood_mean))), 2),
        }

        # Evaluate Z_0-only Ridge and each multi-agent arm's discovered symbolic law on static `c0 + val` (112 crystals)
        z0_res = fit_predict_symbolic_law_per_crystal(obs_static, ood, [], [])
        law_static_eval = {
            "z0_only_ridge": {k: v for k, v in z0_res.items() if not isinstance(v, np.ndarray)}
        }
        per_arm_arrays = {"z0_only_ridge": z0_res}

        for k in [
            "full_multiagent_alchemi_rsi_s101",
            "isolated_4adapters_multiagent_alchemi_s101",
            "frozen_multiagent_alchemi_s101",
            "unconstrained_lora_multiagent_alchemi_s101",
        ]:
            dl, il = rehydrate_arm_libraries(arms[k], obs_static)
            ev = fit_predict_symbolic_law_per_crystal(obs_static, ood, dl, il)
            per_arm_arrays[k] = ev
            law_static_eval[k] = {kk: vv for kk, vv in ev.items() if not isinstance(vv, np.ndarray)}
        out["static_112crystal_symbolic_law_eval"] = law_static_eval

        # Paired 150-supercell bootstrap CIs on the discovered symbolic laws
        sh = per_arm_arrays["full_multiagent_alchemi_rsi_s101"]
        iso = per_arm_arrays["isolated_4adapters_multiagent_alchemi_s101"]
        frz = per_arm_arrays["frozen_multiagent_alchemi_s101"]
        unc = per_arm_arrays["unconstrained_lora_multiagent_alchemi_s101"]
        out["paired_150crystal_law_bootstrap"] = {
            "shared_vs_z0_ridge_stress_GPa": paired_bootstrap_ci(sh["per_sv"], z0_res["per_sv"]),
            "shared_vs_z0_ridge_3d_GPa": paired_bootstrap_ci(sh["per_3d"], z0_res["per_3d"]),
            "shared_vs_isolated_stress_GPa": paired_bootstrap_ci(sh["per_sv"], iso["per_sv"]),
            "shared_vs_isolated_3d_GPa": paired_bootstrap_ci(sh["per_3d"], iso["per_3d"]),
            "shared_vs_unconstrained_stress_GPa": paired_bootstrap_ci(sh["per_sv"], unc["per_sv"]),
            "shared_vs_unconstrained_3d_GPa": paired_bootstrap_ci(sh["per_3d"], unc["per_3d"]),
            "shared_vs_frozen_stress_GPa": paired_bootstrap_ci(sh["per_sv"], frz["per_sv"]),
            "shared_vs_frozen_3d_GPa": paired_bootstrap_ci(sh["per_3d"], frz["per_3d"]),
        }

        # Drop-one feature ablation of Shared Orth. LoRA's 6 discovered coordinates (`phi_1..3`, `psi_1..3`)
        dl_sh, il_sh = rehydrate_arm_libraries(arms["full_multiagent_alchemi_rsi_s101"], obs_static)
        ablation = {
            "full_6feature_law": {k: v for k, v in sh.items() if not isinstance(v, np.ndarray)},
            "z0_only_no_features": {k: v for k, v in z0_res.items() if not isinstance(v, np.ndarray)},
        }
        for i, d in enumerate(dl_sh):
            sub_d = [x for j, x in enumerate(dl_sh) if j != i]
            ev = fit_predict_symbolic_law_per_crystal(obs_static, ood, sub_d, il_sh)
            ablation[f"drop_{d['name']}"] = {
                **{k: v for k, v in ev.items() if not isinstance(v, np.ndarray)},
                "delta_r2": round(ev["ood_law_r2"] - sh["ood_law_r2"], 4),
                "delta_stress_MAE_GPa": round(ev["ood_law_mae_GPa"] - sh["ood_law_mae_GPa"], 4),
                "delta_3d_MAE_GPa": round(ev["ood_law_mae_3d_GPa"] - sh["ood_law_mae_3d_GPa"], 4),
            }
        for i, inv in enumerate(il_sh):
            sub_i = [x for j, x in enumerate(il_sh) if j != i]
            ev = fit_predict_symbolic_law_per_crystal(obs_static, ood, dl_sh, sub_i)
            ablation[f"drop_{inv['name']}"] = {
                **{k: v for k, v in ev.items() if not isinstance(v, np.ndarray)},
                "delta_r2": round(ev["ood_law_r2"] - sh["ood_law_r2"], 4),
                "delta_stress_MAE_GPa": round(ev["ood_law_mae_GPa"] - sh["ood_law_mae_GPa"], 4),
                "delta_3d_MAE_GPa": round(ev["ood_law_mae_3d_GPa"] - sh["ood_law_mae_3d_GPa"], 4),
            }
        out["shared_law_drop_one_ablation"] = ablation

        # Chemical SRO-sign check on the 30 MPEA test cells + site-permutation invariance + FCC/BCC volume correlation
        sro_mask = np.array([r["ood_regime"] == "hea_sro" for r in ood])
        pos_mask = np.array([r["ood_regime"] == "hea_sro" and r["spec"]["sro_bias"] > 0 for r in ood])
        neg_mask = np.array([r["ood_regime"] == "hea_sro" and r["spec"]["sro_bias"] < 0 for r in ood])

        X_ood_sh, names_sh = compute_feature_matrix(ood, dl_sh)
        phi_indices = {d["name"]: names_sh.index(d["name"]) for d in dl_sh}

        # Exact site-permutation invariance test on `hea_sro[0]`
        s0 = dict(ood[int(np.where(sro_mask)[0][0])]["_struct_3d"])
        rng_p = np.random.default_rng(42)
        perm = rng_p.permutation(int(s0["n_atoms"]))
        s_perm = dict(s0)
        for key_arr, val_arr in s0.items():
            if isinstance(val_arr, np.ndarray) and val_arr.ndim == 1 and len(val_arr) == len(perm):
                s_perm[key_arr] = val_arr[perm]
        perm_diffs = {
            d["name"]: float(abs(float(d["fn"](s0)) - float(d["fn"](s_perm))))
            for d in dl_sh
        }

        is_bcc = np.array([1.0 if r["spec"]["lattice"] == "bcc" else 0.0 for r in ood])
        phi1_vals = X_ood_sh[:, phi_indices["phi_1"]]
        phi3_vals = X_ood_sh[:, phi_indices["phi_3"]]
        is_4elem = np.array([1.0 if len(r["spec"]["composition"]) >= 4 else 0.0 for r in ood])

        out["sro_and_descriptor_physics_audit"] = {
            "n_sro_positive_clustered": int(pos_mask.sum()),
            "n_sro_negative_ordered": int(neg_mask.sum()),
            "hooke_stress_MAE_sro_pos_GPa": round(float(np.mean(hooke_per_sv[pos_mask])), 3),
            "hooke_stress_MAE_sro_neg_GPa": round(float(np.mean(hooke_per_sv[neg_mask])), 3),
            "z0_ridge_stress_MAE_sro_pos_GPa": round(float(np.mean(z0_res["per_sv"][pos_mask])), 3),
            "z0_ridge_stress_MAE_sro_neg_GPa": round(float(np.mean(z0_res["per_sv"][neg_mask])), 3),
            "shared_law_stress_MAE_sro_pos_GPa": round(float(np.mean(sh["per_sv"][pos_mask])), 3),
            "shared_law_stress_MAE_sro_neg_GPa": round(float(np.mean(sh["per_sv"][neg_mask])), 3),
            "shared_law_3d_MAE_sro_pos_GPa": round(float(np.mean(sh["per_3d"][pos_mask])), 3),
            "shared_law_3d_MAE_sro_neg_GPa": round(float(np.mean(sh["per_3d"][neg_mask])), 3),
            "isolated_law_stress_MAE_sro_pos_GPa": round(float(np.mean(iso["per_sv"][pos_mask])), 3),
            "isolated_law_stress_MAE_sro_neg_GPa": round(float(np.mean(iso["per_sv"][neg_mask])), 3),
            "phi_means_sro_pos": {nm: round(float(np.mean(X_ood_sh[pos_mask, idx])), 4) for nm, idx in phi_indices.items()},
            "phi_means_sro_neg": {nm: round(float(np.mean(X_ood_sh[neg_mask, idx])), 4) for nm, idx in phi_indices.items()},
            "site_permutation_abs_diff_fixed_lattice": perm_diffs,
            "corr_phi1_with_bcc_vs_fcc_cell_size": round(float(np.corrcoef(phi1_vals, is_bcc)[0, 1]), 4),
            "corr_phi3_with_4element_mpea_indicator": round(float(np.corrcoef(phi3_vals, is_4elem)[0, 1]), 4),
        }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote verified CPU controls & ablations to {args.out_json}")


if __name__ == "__main__":
    main()
