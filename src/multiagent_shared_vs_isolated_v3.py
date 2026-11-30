"""
Complementary `DGX Spark #2` Experiment (`v3.2`):
Tests the Core Thesis of *"By Their Own Making: Shared Representations, Emergent Capabilities,
and the Discovery Regime in Science"* on the Exact Same 3D NVIDIA ALCHEMI Benchmark (`seed=101`):

  1) `isolated_4adapters_multiagent_alchemi_s101` (`4 Separate Per-Role LoRA Adapters`):
     Each specialist role (`Experimentalist`, `3D Microscopist`, `Symbolic Theorist`, `Predictor`)
     maintains its OWN isolated Orthogonal Expanding LoRA adapter (`W_0 + dW^{(role)}_t`).
     Agents communicate externally through the exact same shared ledger, `phi_k` 3D probes, and
     `psi_m` symbolic invariants, with the exact same total gradient budget (`40` crystal steps +
     `10` code RFT steps = `50` steps/round), but NEVER share internal weight updates across roles.
     Directly tests `Shared Internal Representation` (`Spark #1`) vs. `Text-Only Siloed Specialists`.

  2) `unconstrained_lora_multiagent_alchemi_s101` (`Shared Continual LoRA WITHOUT Orthogonality`):
     All 4 roles share a single continual rank-8 LoRA adapter (`dW_t`, NO `Z_t (+) dZ_{t+1}`
     orthogonal subspace projection and NO `V_{in,ref}` input nullspace protection).
     Directly tests Equation 6 (orthogonal subspace expansion vs. unconstrained continual LoRA
     interference and `U_||` prior drift).

  3) Also runs `single_agent_alchemi_s101` and `multiagent_no_alchemi_selfplay_s101` afterward
     as parallel completion backup for the 4-arm core benchmark.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from run_multiagent_alchemi_v3 import (
    BOX_3_RE,
    MACRO_FEATURE_NAMES,
    OpenCrystalMaceWorld,
    OrthogonalExpandingLoRALinear,
    attach_expanding_lora,
    build_collective_header_v3,
    compute_stationary_addon_strings,
    evaluate_accumulated_symbolic_law_ood,
    evaluate_neural_split_v3,
    fast_batched_chat_generate,
    format_crystal_query_v3,
    format_crystal_target,
    free_gpu,
    load_cached_splits,
    random_open_crystal_specs,
    reset_lora_modules,
    resolve_local_or_hub,
    run_unhinted_experimentalist,
    run_unhinted_microscopist,
    run_unhinted_theorist,
    run_v3_arm,
    save_atomic_json,
    total_lora_frobenius_norm,
    train_all4_agents_orthogonal_lora,
)


# ==============================================================================
# Lightweight Per-Role Adapter State Snapshot & Swap Utilities
# ==============================================================================

def snapshot_lora_bank(lora_mods: list[OrthogonalExpandingLoRALinear]) -> list[dict[str, Any]]:
    """Save full orthogonal LoRA bank state to CPU tensors (~35 MB total across 108 modules)."""
    snap = []
    for w in lora_mods:
        snap.append({
            "A_list": [p.detach().cpu().clone() for p in w.A_list],
            "B_list": [p.detach().cpu().clone() for p in w.B_list],
            "V_in_ref": w.V_in_ref.detach().cpu().clone(),
            "Q_frozen": w.Q_frozen.detach().cpu().clone(),
            "A_frozen_cat": w.A_frozen_cat.detach().cpu().clone(),
            "B_frozen_cat": w.B_frozen_cat.detach().cpu().clone(),
            "_active_baked": bool(w._active_baked),
            "orthogonal_mode": bool(w.orthogonal_mode),
            "lora_enabled": bool(w.lora_enabled),
        })
    return snap


def mount_lora_bank(lora_mods: list[OrthogonalExpandingLoRALinear], snap: list[dict[str, Any]]):
    """Mount a saved role's LoRA bank onto `lora_mods` on GPU in ~3ms."""
    for w, st in zip(lora_mods, snap):
        dev = w.base_layer.weight.device
        n_b = len(st["A_list"])
        w.A_list = nn.ParameterList([
            nn.Parameter(t.to(device=dev, dtype=torch.float32), requires_grad=(i == n_b - 1 and not st["_active_baked"]))
            for i, t in enumerate(st["A_list"])
        ])
        w.B_list = nn.ParameterList([
            nn.Parameter(t.to(device=dev, dtype=torch.float32), requires_grad=(i == n_b - 1 and not st["_active_baked"]))
            for i, t in enumerate(st["B_list"])
        ])
        w.V_in_ref = st["V_in_ref"].to(device=dev, dtype=torch.float32)
        w.Q_frozen = st["Q_frozen"].to(device=dev, dtype=torch.float32)
        w.A_frozen_cat = st["A_frozen_cat"].to(device=dev, dtype=torch.float32)
        w.B_frozen_cat = st["B_frozen_cat"].to(device=dev, dtype=torch.float32)
        w._active_baked = st["_active_baked"]
        w.orthogonal_mode = st["orthogonal_mode"]
        w.lora_enabled = st["lora_enabled"]


# ==============================================================================
# Arm 1: Isolated 4-Adapter Multi-Agent Society (Text-Only Sharing, Siloed LoRAs)
# ==============================================================================

def run_isolated_4adapters_arm(
    arm_key: str,
    repo_id: str,
    model,
    tok,
    lora_mods: list[OrthogonalExpandingLoRALinear],
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    n_generations: int,
    n_acquire: int,
    seed: int,
    out_json_path: str,
):
    print(f"\n==================== SPARK2 ARM: {arm_key} (4 Siloed Role Adapters, seed={seed}) ====================", flush=True)
    t_arm = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    observed_all: list[dict[str, Any]] = list(splits["c0_archive"])
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []
    elite_theorist_archive: list[tuple[str, str]] = []
    elite_micro_archive: list[tuple[str, str]] = []
    elite_exp_archive: list[tuple[str, str]] = []
    trajectory: list[dict[str, Any]] = []

    # Initialize empty base banks for the 3 Scientist roles (no crystal world-model training!)
    reset_lora_modules(lora_mods, enabled=True)
    role_banks: dict[str, list[dict[str, Any]]] = {
        "exp": snapshot_lora_bank(lora_mods),
        "micro": snapshot_lora_bank(lora_mods),
        "theo": snapshot_lora_bank(lora_mods),
    }

    # Initialize Predictor's isolated adapter on `c0_archive` (identical to Spark #1 Gen 0!)
    reset_lora_modules(lora_mods, enabled=True)
    for w in lora_mods:
        w.add_subspace_block(delta_r=4, orthogonal=True)
    hdr0 = build_collective_header_v3(splits["c0_archive"], [], [], [], use_multiagent_context=True, include_frontier_shots=False)
    c0_pairs = [(format_crystal_query_v3(r, hdr0, ""), format_crystal_target(r)) for r in splits["c0_archive"]]
    train_all4_agents_orthogonal_lora(model, tok, c0_pairs, [], n_cryst_steps=44, n_code_steps=0, batch_size=8, micro_bs=8, lr=2.4e-4, seed=seed)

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
    role_banks["pred"] = snapshot_lora_bank(lora_mods)
    torch.cuda.empty_cache()

    rng = np.random.default_rng(seed)

    for gen in range(0, n_generations + 1):
        t_g = time.time()
        desc_info: dict[str, Any] = {"accepted": False, "n_exec_valid": 0, "n_novel_valid": 0, "delta_bic": 0.0, "total_basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library)}
        exp_info: dict[str, Any] = {"n_valid_scripts": 0, "falsification_surprise_GPa": 0.0}

        if gen > 0:
            # 1. Experimentalist runs ONLY with `role_banks["exp"]`
            mount_lora_bank(lora_mods, role_banks["exp"])
            new_recs, exp_info = run_unhinted_experimentalist(
                model, tok, world, observed_all, desc_library, inv_library, gen_idx=gen, n_acquire=n_acquire, seed=seed
            )
            if exp_info.get("winning_script") and exp_info["falsification_surprise_GPa"] >= 1.2:
                elite_exp_archive.append((exp_info["prompt"], f"```python\n{exp_info['winning_script']}\n```"))
            observed_frontier.extend(new_recs)
            observed_all.extend(new_recs)

            # 2. Microscopist runs ONLY with `role_banks["micro"]`
            mount_lora_bank(lora_mods, role_banks["micro"])
            desc_info = run_unhinted_microscopist(
                model, tok, observed_all, splits["test_u_perp"][:12], desc_library, inv_library, gen_idx=gen, n_rollouts=12
            )
            for cd in desc_info.get("top_codes", []):
                elite_micro_archive.append((desc_info["prompt"], f"```python\n{cd}\n```"))

            # 3. Symbolic Theorist runs ONLY with `role_banks["theo"]`
            mount_lora_bank(lora_mods, role_banks["theo"])
            law_info = run_unhinted_theorist(
                model, tok, observed_all, splits["test_u_perp"], desc_library, inv_library, gen_idx=gen, allow_append=True, n_rollouts=12
            )
            for cd in law_info.get("top_codes", []):
                elite_theorist_archive.append((law_info["prompt"], f"```python\n{cd}\n```"))

            # 4. Siloed Weight Updates: each role adapter updates ONLY on its own role's data!
            #    Total gradient steps = 40 (pred) + 5 (theo) + 3 (micro) + 2 (exp) = 50 steps (identical to Spark #1!)
            for r_name, archive, n_st in [
                ("theo", elite_theorist_archive[-6:], 5),
                ("micro", elite_micro_archive[-4:], 3),
                ("exp", elite_exp_archive[-2:], 2),
            ]:
                if archive:
                    mount_lora_bank(lora_mods, role_banks[r_name])
                    for w in lora_mods:
                        w.add_subspace_block(delta_r=4, orthogonal=True)
                    train_all4_agents_orthogonal_lora(
                        model, tok, archive, [], n_cryst_steps=n_st, n_code_steps=0, batch_size=4, micro_bs=4, lr=2.4e-4, seed=seed + gen
                    )
                    for w in lora_mods:
                        w.bake_active_projection()
                        w._rebuild_frozen_cache()
                    role_banks[r_name] = snapshot_lora_bank(lora_mods)

            # Update Predictor adapter ONLY on `cryst_pairs` (zero exposure to scientist code abstractions!)
            mount_lora_bank(lora_mods, role_banks["pred"])
            for w in lora_mods:
                w.add_subspace_block(delta_r=4, orthogonal=True)

            shot_pool = observed_frontier[:-n_acquire] if len(observed_frontier) > n_acquire else observed_frontier[:3]
            hdr_tr = build_collective_header_v3(splits["c0_archive"], shot_pool, desc_library, inv_library, use_multiagent_context=True)
            if len(observed_frontier) <= 36:
                front_sub = list(observed_frontier) * 2
            elif len(observed_frontier) <= 72:
                front_sub = list(observed_frontier)
            else:
                hist_pool = observed_frontier[:-n_acquire]
                hist_pick = [hist_pool[i] for i in rng.choice(len(hist_pool), size=48, replace=False)]
                front_sub = list(new_recs) + hist_pick
            c0_sub = [splits["c0_archive"][i] for i in rng.choice(len(splits["c0_archive"]), size=16, replace=False)]
            tr_recs = front_sub + c0_sub
            ad_tr = compute_stationary_addon_strings(tr_recs, desc_library, inv_library, use_multiagent=True)
            cryst_pairs = [(format_crystal_query_v3(r, hdr_tr, ad_tr[i]), format_crystal_target(r)) for i, r in enumerate(tr_recs)]

            train_all4_agents_orthogonal_lora(
                model, tok, cryst_pairs, [], n_cryst_steps=40, n_code_steps=0, batch_size=8, micro_bs=8, lr=2.4e-4, seed=seed + gen
            )
            for w in lora_mods:
                w.bake_active_projection()
                w._rebuild_frozen_cache()
            role_banks["pred"] = snapshot_lora_bank(lora_mods)
            torch.cuda.empty_cache()
        else:
            law_info = evaluate_accumulated_symbolic_law_ood(observed_all, splits["test_u_perp"], desc_library, inv_library)
            law_info.update({
                "n_exec_valid": 0, "n_novel_nonlinear": 0, "exec_valid_rate": 0.0, "novel_rate": 0.0,
                "accepted_invariant": False, "accepted_name": "", "delta_bic": 0.0, "n_invariants_active": 0, "mean_novel_dbic": 0.0,
            })

        # Evaluate Predictor adapter on locked OOD splits
        mount_lora_bank(lora_mods, role_banks["pred"])
        hdr_eval = build_collective_header_v3(splits["c0_archive"], observed_frontier, desc_library, inv_library, use_multiagent_context=True)
        ev_par = evaluate_neural_split_v3(model, tok, splits["test_u_parallel"], hdr_eval, desc_library, inv_library, use_multiagent_addons=True, batch_size=24)
        ev_perp = evaluate_neural_split_v3(model, tok, splits["test_u_perp"], hdr_eval, desc_library, inv_library, use_multiagent_addons=True, batch_size=24)
        w_frob_pred = total_lora_frobenius_norm(lora_mods)

        step_log = {
            "generation": gen,
            "n_alchemi_queries": gen * n_acquire,
            "basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library),
            "n_symbolic_invariants": len(inv_library),
            "lora_frob_norm": round(w_frob_pred, 4),
            "u_perp": ev_perp,
            "u_parallel": ev_par,
            "microscopist_agent": {k: v for k, v in desc_info.items() if k not in ("prompt", "top_codes")},
            "theorist_agent": {k: v for k, v in law_info.items() if k not in ("prompt", "top_codes")},
            "experimentalist_agent": {k: v for k, v in exp_info.items() if k not in ("prompt", "winning_script")},
            "gen_wall_sec": round(time.time() - t_g, 1),
        }
        trajectory.append(step_log)
        print(
            f"  [Gen {gen:02d}/{n_generations}] U_|_ SV={ev_perp['mae_joint_GPa']:.2f} GPa | 3D={ev_perp['mae_3d_GPa']:.2f} GPa (dE={ev_perp['mae_dE_meV']:.1f} meV, NLL={ev_perp['nll']:.3f}) | "
            f"Basis={step_log['basis_dim']}+{len(inv_library)}psi (acc_phi={desc_info['accepted']}, acc_psi={law_info['accepted_invariant']}) | "
            f"Law3D_R2={law_info['ood_law_r2']:.3f} | ||dW_pred||={w_frob_pred:.2f} | ({step_log['gen_wall_sec']:.0f}s)",
            flush=True,
        )

        master_state = json.load(open(out_json_path, "r", encoding="utf-8")) if os.path.exists(out_json_path) else {"arms": {}}
        master_state.setdefault("arms", {})[arm_key] = {
            "arm_key": arm_key,
            "arm_mode": "isolated_4adapters_multiagent_alchemi",
            "repo_id": repo_id,
            "seed": seed,
            "n_generations_target": n_generations,
            "completed_generations": gen,
            "discovered_descriptors": [
                {"name": d["name"], "gen": d["gen_discovered"], "delta_bic": d["delta_bic"], "max_corr_prev": d["max_corr_prev"], "code": d["code"]}
                for d in desc_library
            ],
            "discovered_invariants": [
                {"name": x["name"], "gen": x["gen_discovered"], "delta_bic": x["delta_bic"], "max_corr_prev": x["max_corr_prev"], "code": x["code"]}
                for x in inv_library
            ],
            "trajectory": trajectory,
            "elapsed_sec": round(time.time() - t_arm, 1),
        }
        save_atomic_json(out_json_path, master_state)

    free_gpu()


# ==============================================================================
# Arm 2: Shared Continual Unconstrained LoRA (NO Orthogonal Subspace Projection!)
# ==============================================================================

def run_unconstrained_lora_arm(
    arm_key: str,
    repo_id: str,
    model,
    tok,
    lora_mods: list[OrthogonalExpandingLoRALinear],
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    n_generations: int,
    n_acquire: int,
    seed: int,
    out_json_path: str,
):
    print(f"\n==================== SPARK2 ARM: {arm_key} (Unconstrained Continual Rank-8 LoRA, seed={seed}) ====================", flush=True)
    t_arm = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    observed_all: list[dict[str, Any]] = list(splits["c0_archive"])
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []
    elite_theorist_archive: list[tuple[str, str]] = []
    elite_micro_archive: list[tuple[str, str]] = []
    elite_exp_archive: list[tuple[str, str]] = []
    trajectory: list[dict[str, Any]] = []

    # Single continual rank-8 LoRA block updated IN-PLACE every round WITHOUT orthogonal projection!
    reset_lora_modules(lora_mods, enabled=True)
    for w in lora_mods:
        w.add_subspace_block(delta_r=8, orthogonal=False)

    hdr0 = build_collective_header_v3(splits["c0_archive"], [], [], [], use_multiagent_context=True, include_frontier_shots=False)
    c0_pairs = [(format_crystal_query_v3(r, hdr0, ""), format_crystal_target(r)) for r in splits["c0_archive"]]
    train_all4_agents_orthogonal_lora(model, tok, c0_pairs, [], n_cryst_steps=44, n_code_steps=0, batch_size=8, micro_bs=8, lr=2.4e-4, seed=seed)

    for gen in range(0, n_generations + 1):
        t_g = time.time()
        desc_info: dict[str, Any] = {"accepted": False, "n_exec_valid": 0, "n_novel_valid": 0, "delta_bic": 0.0, "total_basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library)}
        exp_info: dict[str, Any] = {"n_valid_scripts": 0, "falsification_surprise_GPa": 0.0}

        if gen > 0:
            new_recs, exp_info = run_unhinted_experimentalist(
                model, tok, world, observed_all, desc_library, inv_library, gen_idx=gen, n_acquire=n_acquire, seed=seed
            )
            if exp_info.get("winning_script") and exp_info["falsification_surprise_GPa"] >= 1.2:
                elite_exp_archive.append((exp_info["prompt"], f"```python\n{exp_info['winning_script']}\n```"))
            observed_frontier.extend(new_recs)
            observed_all.extend(new_recs)

            desc_info = run_unhinted_microscopist(
                model, tok, observed_all, splits["test_u_perp"][:12], desc_library, inv_library, gen_idx=gen, n_rollouts=12
            )
            for cd in desc_info.get("top_codes", []):
                elite_micro_archive.append((desc_info["prompt"], f"```python\n{cd}\n```"))

            law_info = run_unhinted_theorist(
                model, tok, observed_all, splits["test_u_perp"], desc_library, inv_library, gen_idx=gen, allow_append=True, n_rollouts=12
            )
            for cd in law_info.get("top_codes", []):
                elite_theorist_archive.append((law_info["prompt"], f"```python\n{cd}\n```"))

            # Unconstrained continual update: train on NEW frontier batch WITHOUT orthogonal subspace protection!
            elite_code_pairs = elite_theorist_archive[-6:] + elite_micro_archive[-4:] + elite_exp_archive[-2:]
            shot_pool = observed_frontier[:-n_acquire] if len(observed_frontier) > n_acquire else observed_frontier[:3]
            hdr_tr = build_collective_header_v3(splits["c0_archive"], shot_pool, desc_library, inv_library, use_multiagent_context=True)
            # Continual frontier stream (without orthogonal V_in_ref protection!)
            tr_recs = list(new_recs) * 2
            ad_tr = compute_stationary_addon_strings(tr_recs, desc_library, inv_library, use_multiagent=True)
            cryst_pairs = [(format_crystal_query_v3(r, hdr_tr, ad_tr[i]), format_crystal_target(r)) for i, r in enumerate(tr_recs)]

            train_all4_agents_orthogonal_lora(
                model, tok, cryst_pairs, elite_code_pairs,
                n_cryst_steps=40, n_code_steps=10 if elite_code_pairs else 0,
                batch_size=8, micro_bs=8, lr=2.8e-4, seed=seed + gen,
            )
            torch.cuda.empty_cache()
        else:
            law_info = evaluate_accumulated_symbolic_law_ood(observed_all, splits["test_u_perp"], desc_library, inv_library)
            law_info.update({
                "n_exec_valid": 0, "n_novel_nonlinear": 0, "exec_valid_rate": 0.0, "novel_rate": 0.0,
                "accepted_invariant": False, "accepted_name": "", "delta_bic": 0.0, "n_invariants_active": 0, "mean_novel_dbic": 0.0,
            })

        hdr_eval = build_collective_header_v3(splits["c0_archive"], observed_frontier, desc_library, inv_library, use_multiagent_context=True)
        ev_par = evaluate_neural_split_v3(model, tok, splits["test_u_parallel"], hdr_eval, desc_library, inv_library, use_multiagent_addons=True, batch_size=24)
        ev_perp = evaluate_neural_split_v3(model, tok, splits["test_u_perp"], hdr_eval, desc_library, inv_library, use_multiagent_addons=True, batch_size=24)
        w_frob = total_lora_frobenius_norm(lora_mods)

        step_log = {
            "generation": gen,
            "n_alchemi_queries": gen * n_acquire,
            "basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library),
            "n_symbolic_invariants": len(inv_library),
            "lora_frob_norm": round(w_frob, 4),
            "u_perp": ev_perp,
            "u_parallel": ev_par,
            "microscopist_agent": {k: v for k, v in desc_info.items() if k not in ("prompt", "top_codes")},
            "theorist_agent": {k: v for k, v in law_info.items() if k not in ("prompt", "top_codes")},
            "experimentalist_agent": {k: v for k, v in exp_info.items() if k not in ("prompt", "winning_script")},
            "gen_wall_sec": round(time.time() - t_g, 1),
        }
        trajectory.append(step_log)
        print(
            f"  [Gen {gen:02d}/{n_generations}] U_|_ SV={ev_perp['mae_joint_GPa']:.2f} GPa | 3D={ev_perp['mae_3d_GPa']:.2f} GPa (U_|| SV={ev_par['mae_joint_GPa']:.2f} GPa, NLL_par={ev_par['nll']:.3f}) | "
            f"Basis={step_log['basis_dim']}+{len(inv_library)}psi | Law3D_R2={law_info['ood_law_r2']:.3f} | ||dW||={w_frob:.2f} | ({step_log['gen_wall_sec']:.0f}s)",
            flush=True,
        )

        master_state = json.load(open(out_json_path, "r", encoding="utf-8")) if os.path.exists(out_json_path) else {"arms": {}}
        master_state.setdefault("arms", {})[arm_key] = {
            "arm_key": arm_key,
            "arm_mode": "unconstrained_lora_multiagent_alchemi",
            "repo_id": repo_id,
            "seed": seed,
            "n_generations_target": n_generations,
            "completed_generations": gen,
            "discovered_descriptors": [
                {"name": d["name"], "gen": d["gen_discovered"], "delta_bic": d["delta_bic"], "max_corr_prev": d["max_corr_prev"], "code": d["code"]}
                for d in desc_library
            ],
            "discovered_invariants": [
                {"name": x["name"], "gen": x["gen_discovered"], "delta_bic": x["delta_bic"], "max_corr_prev": x["max_corr_prev"], "code": x["code"]}
                for x in inv_library
            ],
            "trajectory": trajectory,
            "elapsed_sec": round(time.time() - t_arm, 1),
        }
        save_atomic_json(out_json_path, master_state)

    free_gpu()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--out-json", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/spark2_shared_vs_isolated_v3_results.json")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--n-generations", type=int, default=10)
    parser.add_argument("--n-acquire", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.cache_dir)
    splits = load_cached_splits(world, cache_dir=args.cache_dir)

    if not os.path.exists(args.out_json):
        save_atomic_json(args.out_json, {"element_constants_12metals": world.elem_props, "arms": {}})

    m_path = resolve_local_or_hub(args.repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)

    cur = json.load(open(args.out_json, "r", encoding="utf-8")) if os.path.exists(args.out_json) else {"arms": {}}
    if cur.get("arms", {}).get("isolated_4adapters_multiagent_alchemi_s101", {}).get("completed_generations", -1) < args.n_generations:
        run_isolated_4adapters_arm(
            "isolated_4adapters_multiagent_alchemi_s101", args.repo_id, model, tok, lora_mods,
            world, splits, args.n_generations, args.n_acquire, 101, args.out_json,
        )

    cur = json.load(open(args.out_json, "r", encoding="utf-8"))
    if cur.get("arms", {}).get("unconstrained_lora_multiagent_alchemi_s101", {}).get("completed_generations", -1) < args.n_generations:
        run_unconstrained_lora_arm(
            "unconstrained_lora_multiagent_alchemi_s101", args.repo_id, model, tok, lora_mods,
            world, splits, args.n_generations, args.n_acquire, 101, args.out_json,
        )

    # Bonus parallel completion of `single_agent_alchemi_s101` & `multiagent_no_alchemi_selfplay_s101`
    for arm_key, arm_mode in [
        ("single_agent_alchemi_s101", "single_agent_alchemi"),
        ("multiagent_no_alchemi_selfplay_s101", "multiagent_no_alchemi_selfplay"),
    ]:
        cur = json.load(open(args.out_json, "r", encoding="utf-8"))
        if cur.get("arms", {}).get(arm_key, {}).get("completed_generations", -1) < args.n_generations:
            run_v3_arm(
                arm_key=arm_key, arm_mode=arm_mode, repo_id=args.repo_id,
                model=model, tok=tok, lora_mods=lora_mods, world=world, splits=splits,
                n_generations=args.n_generations, n_acquire=args.n_acquire, seed=101, out_json_path=args.out_json,
            )


if __name__ == "__main__":
    main()
