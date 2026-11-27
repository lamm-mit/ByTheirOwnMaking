"""
Round-2 Surgical Reviewer Controls (Phase 6) on NVIDIA DGX Spark:
  - 6A. FIRE2 25 / 35 / 50-step partial-relaxation & vacancy-share sensitivity check
        across all 64 unseen-alloy U_perp supercells and 64 n_vac=0 strain-matched twins.
  - 6B. Truncation-free passive Qwen3 ladder (0.6B, 1.7B, 4B, 8B, 14B, 32B) on U_|| and U_|_
        evaluating both (i) structured assistant box-prefill (`\\boxed{sigma_hyd=`, 100% parse)
        and (ii) untruncated free generation (`max_new_tokens=160`).
  - 6C. Apples-to-apples FROZEN-BASE Qwen3-4B continual LoRA ablation isolating the exact effect
        of OrthogonalExpandingLoRALinear (C_0 input-nullspace + QR output orthogonalization)
        from base-backbone freezing and C_0 replay:
          1) frozen_base_unconstrained_continual_seed101     (single rank-4 LoRA, no replay, lr=2.0e-4, 44 steps)
          2) frozen_base_unconstrained_lr4e4_seed101         (single rank-4 LoRA, no replay, lr=4.2e-4, 55 steps; exact match to original naive arm except frozen base)
          3) frozen_base_orthogonal_no_replay_seed101        (OrthogonalExpandingLoRALinear, ZERO C_0 replay, lr=2.0e-4, 44 steps)
          4) frozen_base_unconstrained_with_replay_seed101   (single rank-4 LoRA, WITH C_0 replay, lr=2.0e-4, 44 steps)

Appends `"phase6_round2_critical_controls"` incrementally to `results/reviewer_controls_results.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.foundation_scaling_experiment import QWEN3_LADDER, free_gpu, resolve_local_or_hub
from src.alchemi_rsi_experiment import (
    AlchemiMaceAlloyWorld,
    EVA3_TO_GPA,
    attach_expanding_lora,
    build_benchmark_splits,
    build_calibration_header,
    compute_hidden_basis_diagnostics,
    evaluate_frontier_nll,
    evaluate_generative_stress_and_hidden,
    format_ground_truth_target,
    format_state_prompt,
    parse_stress_prediction,
    select_active_protocols_and_query_alchemi,
    train_lora_generation,
)


def _save_ckpt(path: str, payload: dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


# ==============================================================================
# 6A. FIRE2 25 / 35 / 50-Step Mechanics & Vacancy-Share Sensitivity Check
# ==============================================================================

def run_6a_fire2_step_sensitivity(data_dir: str, al_json_path: str) -> dict[str, Any]:
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics.optimizers import FIRE2

    t0 = time.time()
    print("\n=== [6A] FIRE2 25 / 35 / 50-Step Partial-Relaxation Sensitivity Check ===", flush=True)

    al_res = json.load(open(al_json_path, "r", encoding="utf-8"))
    world = AlchemiMaceAlloyWorld(device="cuda", fmax_steps=35, cached_elem_props=al_res["element_mace_constants"])
    world_rows = [json.loads(line) for line in open(os.path.join(data_dir, "alchemi_mace_alloy_world.jsonl")) if line.strip()]
    test_perp = [r for r in world_rows if r["split"] == "test_u_perp"]
    twin_novac = [
        {
            "host": r["host"],
            "solute": r["solute"],
            "n_sol": int(r["n_sol"]),
            "n_vac": 0,
            "eps_v": float(r["eps_v"]),
            "gamma": float(r["gamma"]),
        }
        for r in test_perp
    ]
    sig_hooke = np.array([r["sigma_hooke_GPa"] for r in test_perp], dtype=np.float64)
    nvac_arr = np.array([int(r["n_vac"]) for r in test_perp], dtype=np.int32)

    def _run_steps(specs_list: list[dict[str, Any]], n_steps: int, dt: float = 0.045):
        fmax_l, frms_l, sig_l, tau_l = [], [], [], []
        for b0 in range(0, len(specs_list), 16):
            chunk = specs_list[b0 : b0 + 16]
            d_list, counts = [], []
            for sp in chunk:
                at = world._build_alloy_supercell(sp)
                counts.append(len(at))
                d = AtomicData.from_atoms(at, device=world.device, dtype=torch.float32)
                d.forces = torch.zeros((len(at), 3), device=world.device, dtype=torch.float32)
                d.energy = torch.zeros((1, 1), device=world.device, dtype=torch.float32)
                d.stress = torch.zeros((1, 3, 3), device=world.device, dtype=torch.float32)
                d_list.append(d)
            batch = Batch.from_data_list(d_list).to(world.device)
            opt = FIRE2(model=world.model, dt=dt, n_steps=n_steps, hooks=world.hooks)
            opt.run(batch, n_steps=n_steps)
            forces = batch.forces.detach().cpu().numpy()
            stresses = batch.stress.detach().cpu().numpy() * EVA3_TO_GPA * world.stress_sign
            cur = 0
            for idx_c, nat in enumerate(counts):
                f_sub = forces[cur : cur + nat]
                cur += nat
                fn = np.linalg.norm(f_sub, axis=1)
                fmax_l.append(float(np.max(fn)))
                frms_l.append(float(np.sqrt(np.mean(fn ** 2))))
                sig_l.append(float(np.trace(stresses[idx_c]) / 3.0))
                tau_l.append(float(0.5 * (stresses[idx_c][0, 1] + stresses[idx_c][1, 0])))
        return np.array(fmax_l), np.array(frms_l), np.array(sig_l), np.array(tau_l)

    by_step = {}
    sigs_vac = {}
    for st in (25, 35, 50):
        fmax_v, frms_v, sig_v, tau_v = _run_steps(test_perp, n_steps=st, dt=0.045)
        _, _, sig_nv, _ = _run_steps(twin_novac, n_steps=st, dt=0.045)
        sigs_vac[st] = sig_v
        tot_drop = sig_hooke - sig_v
        eos_drop = sig_hooke - sig_nv
        vac_drop = sig_nv - sig_v
        by_step[f"steps_{st}"] = {
            "n_steps": st,
            "mean_fmax_eV_A": round(float(np.mean(fmax_v)), 4),
            "median_fmax_eV_A": round(float(np.median(fmax_v)), 4),
            "mean_frms_eV_A": round(float(np.mean(frms_v)), 4),
            "mean_sigma_with_vac_GPa": round(float(np.mean(sig_v)), 3),
            "mean_sigma_nvac0_GPa": round(float(np.mean(sig_nv)), 3),
            "mean_tau_with_vac_GPa": round(float(np.mean(tau_v)), 3),
            "mean_total_drop_GPa": round(float(np.mean(tot_drop)), 3),
            "mean_eos_plus_solute_drop_GPa": round(float(np.mean(eos_drop)), 3),
            "mean_vacancy_only_drop_GPa": round(float(np.mean(vac_drop)), 3),
            "mean_vacancy_drop_V1_GPa": round(float(np.mean(vac_drop[nvac_arr == 1])), 3),
            "mean_vacancy_drop_V2_GPa": round(float(np.mean(vac_drop[nvac_arr == 2])), 3),
            "eos_share_pct": round(100.0 * float(np.mean(eos_drop) / np.mean(tot_drop)), 2),
            "vacancy_share_pct": round(100.0 * float(np.mean(vac_drop) / np.mean(tot_drop)), 2),
        }
        print(f"  [FIRE2 {st:2d} steps] sig_vac={by_step[f'steps_{st}']['mean_sigma_with_vac_GPa']:.2f} GPa | "
              f"vac_drop={by_step[f'steps_{st}']['mean_vacancy_only_drop_GPa']:.2f} GPa "
              f"({by_step[f'steps_{st}']['vacancy_share_pct']:.1f}%) | Fmax={by_step[f'steps_{st}']['mean_fmax_eV_A']:.3f}",
              flush=True)

    del world
    free_gpu()

    return {
        "by_steps": by_step,
        "pairwise_consistency": {
            "mae_25_vs_35_GPa": round(float(np.mean(np.abs(sigs_vac[25] - sigs_vac[35]))), 4),
            "corr_25_vs_35": round(float(np.corrcoef(sigs_vac[25], sigs_vac[35])[0, 1]), 5),
            "mae_35_vs_50_GPa": round(float(np.mean(np.abs(sigs_vac[35] - sigs_vac[50]))), 4),
            "corr_35_vs_50": round(float(np.corrcoef(sigs_vac[35], sigs_vac[50])[0, 1]), 5),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ==============================================================================
# 6B. 100%-Parsed Truncation-Free Passive Qwen3 Ladder (0.6B-32B)
# ==============================================================================

@torch.no_grad()
def _eval_passive_mode(model, tokenizer, records: list[dict[str, Any]], header: str, batch_size: int, prefill_box: bool, max_new_tokens: int) -> dict[str, Any]:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prefill_str = "\\boxed{sigma_hyd=" if prefill_box else ""
    preds_s, preds_t, parsed_ok = [], [], []
    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": format_state_prompt(r, header)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) + prefill_str
            for r in chunk
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = enc.input_ids.shape[1]
        for i, r in enumerate(chunk):
            raw = tokenizer.decode(gen[i, in_len:], skip_special_tokens=True)
            ps, pt, ok = parse_stress_prediction(prefill_str + raw, r)
            preds_s.append(ps)
            preds_t.append(pt)
            parsed_ok.append(ok)

    tokenizer.padding_side = orig_side
    gold_s = np.array([r["sigma_hyd_GPa"] for r in records], dtype=np.float64)
    gold_t = np.array([r["tau_xy_GPa"] for r in records], dtype=np.float64)
    pred_s = np.array(preds_s, dtype=np.float64)
    pred_t = np.array(preds_t, dtype=np.float64)

    def _r2(yt, yp):
        return 1.0 - float(np.sum((yt - yp) ** 2)) / (float(np.sum((yt - np.mean(yt)) ** 2)) + 1e-12)

    ss_res_v = float(np.sum((gold_s - pred_s) ** 2 + (gold_t - pred_t) ** 2))
    ss_tot_v = float(np.sum((gold_s - np.mean(gold_s)) ** 2 + (gold_t - np.mean(gold_t)) ** 2)) + 1e-12
    mae_s = float(np.mean(np.abs(gold_s - pred_s)))
    mae_t = float(np.mean(np.abs(gold_t - pred_t)))
    return {
        "r2_sigma_hyd": round(_r2(gold_s, pred_s), 4),
        "r2_tau_xy": round(_r2(gold_t, pred_t), 4),
        "r2_joint": round(1.0 - ss_res_v / ss_tot_v, 4),
        "mae_sigma_GPa": round(mae_s, 4),
        "mae_tau_GPa": round(mae_t, 4),
        "mae_joint_GPa": round(0.5 * (mae_s + mae_t), 4),
        "parse_rate": round(float(np.mean(parsed_ok)), 4),
    }


def run_6b_truncation_free_passive_ladder(data_dir: str, al_json_path: str) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print("\n=== [6B] Truncation-Free Passive Qwen3 Ladder (0.6B-32B: Box-Prefill & Gen160) ===", flush=True)

    al_res = json.load(open(al_json_path, "r", encoding="utf-8"))
    world = AlchemiMaceAlloyWorld(device="cuda", fmax_steps=35, cached_elem_props=al_res["element_mace_constants"])
    splits = build_benchmark_splits(world, os.path.join(data_dir, "alchemi_mace_alloy_world.jsonl"))
    header = build_calibration_header(splits["c0_archive"])
    del world
    free_gpu()

    ladder_out = []
    for spec in QWEN3_LADDER:
        m_path = resolve_local_or_hub(spec["repo"])
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
        ).eval()
        bs = 12 if spec["params_m"] >= 14000 else 32
        nll_par = evaluate_frontier_nll(model, tok, splits["test_u_parallel"], header, batch_size=bs)
        nll_perp = evaluate_frontier_nll(model, tok, splits["test_u_perp"], header, batch_size=bs)

        pref_par = _eval_passive_mode(model, tok, splits["test_u_parallel"], header, batch_size=bs, prefill_box=True, max_new_tokens=28)
        pref_perp = _eval_passive_mode(model, tok, splits["test_u_perp"], header, batch_size=bs, prefill_box=True, max_new_tokens=28)

        gen160_par = _eval_passive_mode(model, tok, splits["test_u_parallel"], header, batch_size=bs, prefill_box=False, max_new_tokens=160)
        gen160_perp = _eval_passive_mode(model, tok, splits["test_u_perp"], header, batch_size=bs, prefill_box=False, max_new_tokens=160)

        rec = {
            "tag": spec["tag"],
            "label": spec["label"],
            "params_b": round(spec["params_m"] / 1000.0, 2),
            "nll_u_parallel": round(nll_par, 4),
            "nll_u_perp": round(nll_perp, 4),
            "prefill_boxed": {"u_parallel": pref_par, "u_perp": pref_perp},
            "untruncated_gen160": {"u_parallel": gen160_par, "u_perp": gen160_perp},
        }
        ladder_out.append(rec)
        print(
            f"  [{spec['label']:>4s}] Prefill(parse={pref_perp['parse_rate']*100:.0f}%/{pref_par['parse_rate']*100:.0f}%): "
            f"U_perp MAE={pref_perp['mae_joint_GPa']:.2f} GPa, U_par MAE={pref_par['mae_joint_GPa']:.2f} (R2={pref_par['r2_joint']:.3f}) | "
            f"Gen160(parse={gen160_perp['parse_rate']*100:.0f}%/{gen160_par['parse_rate']*100:.0f}%): "
            f"U_perp MAE={gen160_perp['mae_joint_GPa']:.2f} GPa, U_par MAE={gen160_par['mae_joint_GPa']:.2f} (R2={gen160_par['r2_joint']:.3f})",
            flush=True,
        )
        del model
        free_gpu()

    return {
        "ladder": ladder_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ==============================================================================
# 6C. Apples-to-Apples FROZEN-BASE Qwen3-4B Unconstrained vs Orthogonal LoRA
# ==============================================================================

def _run_frozen_base_4b_ablation_arm(
    arm_label: str,
    orthogonal_lora: bool,
    include_c0_replay: bool,
    lr_gen: float,
    steps_gen: int,
    acq_mode: str,  # "random" | "active"
    master_seed: int,
    model,
    tok,
    lora_modules,
    world,
    splits: dict[str, list[dict[str, Any]]],
    header: str,
    disjoint_qa_anchors: list[tuple[str, str]],
    n_generations: int = 5,
    n_acquire: int = 20,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(master_seed)
    np.random.seed(master_seed)
    rng = np.random.default_rng(master_seed)

    # Strictly freeze ALL base backbone parameters!
    for p in model.parameters():
        p.requires_grad = False
    for w in lora_modules:
        w.reset_all_blocks()

    unqueried = copy.deepcopy(splits["candidate_pool"])
    accum = [(r, format_ground_truth_target(r)) for r in splits["c0_archive"]]

    # Identical deterministic Gen-0 C_0 calibration across all seed=101 arms!
    torch.manual_seed(master_seed + 10)
    for w in lora_modules:
        w.add_subspace_block(delta_r=4, orthogonal=True)
    train_lora_generation(
        model, tok, lora_modules, accum, header,
        n_steps=28, batch_size=8, lr=1.2e-4, seed=master_seed + 100, extra_qa_anchors=disjoint_qa_anchors,
    )

    if orthogonal_lora:
        orig_side = tok.padding_side
        tok.padding_side = "left"
        for w in lora_modules:
            w.start_reference_capture()
        with torch.no_grad():
            ref_texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": format_state_prompt(r, header)}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + format_ground_truth_target(r)
                for r in splits["c0_archive"]
            ] + [
                tok.apply_chat_template([{"role": "user", "content": qp}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + qa
                for qp, qa in disjoint_qa_anchors
            ]
            for b0 in range(0, len(ref_texts), 16):
                enc_ref = tok(ref_texts[b0 : b0 + 16], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                model(input_ids=enc_ref.input_ids, attention_mask=enc_ref.attention_mask)
        for w in lora_modules:
            w.finalize_reference_capture(energy_keep=0.990, max_k=640)
        tok.padding_side = orig_side

    H_perp_0, H_par_0 = None, None
    H_perp_seq = []
    traj = []

    for gen in range(0, n_generations + 1):
        if gen > 0:
            torch.manual_seed(master_seed + 1000 * gen)
            if acq_mode == "active":
                newly = select_active_protocols_and_query_alchemi(model, tok, world, unqueried, header, n_acquire=n_acquire)
            else:
                take = sorted(rng.choice(len(unqueried), size=n_acquire, replace=False).tolist(), reverse=True)
                chosen_specs = [unqueried.pop(i) for i in take]
                newly = world.evaluate_batch(chosen_specs, batch_size=16)

            new_pairs = [(r, format_ground_truth_target(r)) for r in newly]
            accum.extend(new_pairs)

            if orthogonal_lora:
                for w in lora_modules:
                    w.add_subspace_block(delta_r=4, orthogonal=True)
            else:
                # Single unconstrained LoRA adapter continually updated without C_0 nullspace or QR orthogonalization
                for w in lora_modules:
                    w.orthogonal_mode = False
                    w._active_baked = True
                    for p in w.A_list:
                        p.requires_grad = True
                    for p in w.B_list:
                        p.requires_grad = True

            if include_c0_replay:
                anchor_sample = [(splits["c0_archive"][i], format_ground_truth_target(splits["c0_archive"][i])) for i in range(0, len(splits["c0_archive"]), 2)]
                step_train = new_pairs * 2 + accum[-36:] + anchor_sample
                qa_anc = disjoint_qa_anchors[:6]
            else:
                step_train = new_pairs
                qa_anc = None

            train_lora_generation(
                model, tok, lora_modules, step_train, header,
                n_steps=steps_gen, batch_size=8, lr=lr_gen, seed=master_seed + 200 + gen,
                extra_qa_anchors=qa_anc,
            )
            if orthogonal_lora:
                for w in lora_modules:
                    w.bake_active_projection()

        nll_perp = evaluate_frontier_nll(model, tok, splits["test_u_perp"], header, batch_size=32)
        nll_par = evaluate_frontier_nll(model, tok, splits["test_u_parallel"], header, batch_size=32)
        gen_perp = evaluate_generative_stress_and_hidden(model, tok, splits["test_u_perp"], header, batch_size=32, extract_hidden=True)
        gen_par = evaluate_generative_stress_and_hidden(model, tok, splits["test_u_parallel"], header, batch_size=32, extract_hidden=True)
        Hp_t = gen_perp.pop("hidden")
        Hq_t = gen_par.pop("hidden")
        H_perp_seq.append(Hp_t.copy())
        if H_perp_0 is None:
            H_perp_0 = Hp_t.copy()
            H_par_0 = Hq_t.copy()
        h_diag = compute_hidden_basis_diagnostics(Hp_t, Hq_t, H_perp_0, H_par_0, splits["test_u_perp"])
        rec = {
            "generation": gen,
            "n_queries": gen * n_acquire,
            "nll_u_perp": round(nll_perp, 4),
            "nll_u_parallel": round(nll_par, 4),
            "u_perp": gen_perp,
            "u_parallel": gen_par,
            "d_eff": h_diag["participation_ratio"],
            "orth_shift_frac": h_diag["orthogonal_shift_fraction"],
            "cv_probe_r2_anharm": h_diag["probe_r2_anharmonic_u_perp"],
        }
        traj.append(rec)
        print(
            f"  [{arm_label} | t={gen}] NLL_perp={nll_perp:.3f} (NLL_par={nll_par:.3f}) | "
            f"U_perp MAE={gen_perp['mae_joint_GPa']:.2f} (R2_s={gen_perp['r2_sigma_hyd']:.3f}) | "
            f"U_par MAE={gen_par['mae_joint_GPa']:.2f} (R2_j={gen_par['r2_joint']:.3f}) | d_eff={h_diag['participation_ratio']:.2f}",
            flush=True,
        )

    # Also compute off-diagonal representation-shift overlap across generations
    qs_h = []
    for g in range(len(H_perp_seq)):
        mat_g = (H_perp_seq[g] - H_perp_seq[g].mean(axis=0, keepdims=True)) if g == 0 else (H_perp_seq[g] - H_perp_seq[0])
        _, _, vt_g = np.linalg.svd(mat_g.astype(np.float64), full_matrices=False)
        qs_h.append(vt_g[:4, :].T)
    ov_mat = np.zeros((len(qs_h), len(qs_h)), dtype=np.float64)
    for i in range(len(qs_h)):
        for j in range(len(qs_h)):
            ov_mat[i, j] = round(float(np.sum((qs_h[i].T @ qs_h[j]) ** 2)) / 4.0, 4)

    return {
        "arm_label": arm_label,
        "base_frozen": True,
        "orthogonal_lora": orthogonal_lora,
        "include_c0_replay": include_c0_replay,
        "lr": lr_gen,
        "steps_per_gen": steps_gen,
        "acq_mode": acq_mode,
        "seed": master_seed,
        "wall_sec": round(time.time() - t0, 1),
        "hidden_shift_overlap_matrix": ov_mat.tolist(),
        "trajectory": traj,
    }


def run_6c_frozen_base_lora_ablations(data_dir: str, al_json_path: str, out_json: str, master_payload: dict[str, Any]):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n=== [6C] Frozen-Base Qwen3-4B Unconstrained vs Orthogonal 2x2 Ablations ===", flush=True)
    al_res = json.load(open(al_json_path, "r", encoding="utf-8"))
    world = AlchemiMaceAlloyWorld(device="cuda", fmax_steps=35, cached_elem_props=al_res["element_mace_constants"])
    splits = build_benchmark_splits(world, os.path.join(data_dir, "alchemi_mace_alloy_world.jsonl"))
    header = build_calibration_header(splits["c0_archive"])

    all_phys = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_constitutive_physics.jsonl")) if line.strip()]
    direct_phys = [r for r in all_phys if r.get("relation") == "direct"]
    disjoint_qa_anchors = [(r["prompt"], r.get("expected_answer", "lower").strip().lower()) for r in direct_phys[3::32][:12]]

    p6 = master_payload.setdefault("phase6_round2_critical_controls", {})
    abl = p6.setdefault("frozen_base_4b_lora_ablations", {})

    configs = [
        # (key, orthogonal_lora, include_c0_replay, lr_gen, steps_gen, acq_mode, seed)
        ("frozen_base_unconstrained_no_replay_lr2e4", False, False, 2.0e-4, 44, "active", 101),
        ("frozen_base_orthogonal_no_replay_lr2e4", True, False, 2.0e-4, 44, "active", 101),
        ("frozen_base_unconstrained_no_replay_lr4e4", False, False, 4.2e-4, 55, "random", 101),
        ("frozen_base_unconstrained_with_replay_lr2e4", False, True, 2.0e-4, 44, "active", 101),
    ]

    need_any = any(c[0] not in abl for c in configs)
    model, tok, lora_modules = None, None, None
    if need_any:
        m_path = resolve_local_or_hub("Qwen/Qwen3-4B")
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
        )
        lora_modules = attach_expanding_lora(model, target_layer_frac=0.5)

    for key, orth, rep, lr_v, st_v, acq_m, sd in configs:
        if key in abl:
            print(f"  [SKIP] {key} already saved.", flush=True)
            continue
        abl[key] = _run_frozen_base_4b_ablation_arm(
            key, orth, rep, lr_v, st_v, acq_m, sd,
            model, tok, lora_modules, world, splits, header, disjoint_qa_anchors
        )
        _save_ckpt(out_json, master_payload)

    if model is not None:
        del model
        free_gpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    args = parser.parse_args()

    out_json = os.path.join(args.results_dir, "reviewer_controls_results.json")
    al_json = os.path.join(args.results_dir, "alchemi_rsi_results.json")
    payload = json.load(open(out_json, "r", encoding="utf-8")) if os.path.exists(out_json) else {}
    p6 = payload.setdefault("phase6_round2_critical_controls", {})

    t_start = time.time()
    if "fire2_25_35_50_sensitivity" not in p6:
        p6["fire2_25_35_50_sensitivity"] = run_6a_fire2_step_sensitivity(args.data_dir, al_json)
        _save_ckpt(out_json, payload)

    if "truncation_free_passive_ladder" not in p6:
        p6["truncation_free_passive_ladder"] = run_6b_truncation_free_passive_ladder(args.data_dir, al_json)
        _save_ckpt(out_json, payload)

    run_6c_frozen_base_lora_ablations(args.data_dir, al_json, out_json, payload)
    p6["phase6_wall_sec"] = round(time.time() - t_start, 1)
    _save_ckpt(out_json, payload)
    print(f"\nALL PHASE-6 ROUND-2 CONTROLS COMPLETED in {p6['phase6_wall_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
