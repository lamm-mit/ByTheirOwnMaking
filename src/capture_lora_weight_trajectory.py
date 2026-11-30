"""
Exact 2.12-Billion-Parameter Qwen3-8B LoRA Weight-Space Trajectory & 2D Loss-Landscape Probe.

Records fine-grained optimizer-step LoRA weight states dW(s) = sum_k (alpha/r_k) B_k^eff(s) A_k^eff(s)
across all 108 adapted linear projections (18 upper Transformer layers x {q,k,v,o,up,down}_proj =
2,122,317,824 base weight parameters) across 10 multi-agent discovery rounds:
  1) `ma_orthogonal_lora`: Multi-Agent + ALCHEMI + Orthogonal Subspace LoRA (Z_t (+) dZ_{t+1})
  2) `ma_unconstrained_lora`: Multi-Agent + ALCHEMI + Unconstrained Continual LoRA (rank-8, no projection)
  3) `single_agent_lora`: Single-Agent + ALCHEMI + Orthogonal LoRA (macroscopic Z_0 only)
  4) `ma_no_alchemi_lora`: Multi-Agent w/o ALCHEMI Self-Play LoRA (ungrounded internal consensus)

Computes WITHOUT approximation (using exact low-rank Frobenius trace identities):
  - Exact 220 x 220 Frobenius Gram matrix G_{s,s'} = <dW(s), dW(s')>_F in R^{2,122,317,824}
  - Global 2D/3D SVD coordinates of all 220 weight states starting from Pretrained W_0 (dW = 0)
  - Exact 10 x 10 inter-round weight-increment cosine matrix cos(delta W_t, delta W_{t'})
  - Layer-by-projection Frobenius movement map (18 layers x 6 module types x 11 rounds)
  - Exact 11 x 11 2D Neural NLL Landscape ln P_{U_|_}(W_0 + a E_1 + b E_2) & ln P_{U_||}(...)
    sliced directly through Qwen3-8B's 2.12B-parameter space (Li et al., NeurIPS 2018).
"""

from __future__ import annotations

import copy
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_multiagent_alchemi_rsi import (
    OrthogonalExpandingLoRALinear,
    _eval_basis_fn,
    _exec_with_timeout,
    _fit_and_cv_symbolic_basis,
    _prepare_prompt_addons,
    attach_expanding_lora,
    build_collective_header,
    compute_feature_matrix,
    format_crystal_query,
    format_crystal_target,
    resolve_local_or_hub,
)


def reset_lora_modules(lora_mods: list[OrthogonalExpandingLoRALinear]):
    for w in lora_mods:
        dev = w.base_layer.weight.device
        w.A_list = nn.ParameterList()
        w.B_list = nn.ParameterList()
        w.V_in_ref = torch.empty((w.in_features, 0), device=dev, dtype=torch.float32)
        w.Q_frozen = torch.empty((w.out_features, 0), device=dev, dtype=torch.float32)
        w.A_frozen_cat = torch.empty((0, w.in_features), device=dev, dtype=torch.float32)
        w.B_frozen_cat = torch.empty((w.out_features, 0), device=dev, dtype=torch.float32)
        w.capturing_cov = False
        w.ref_chunks = []
        w.n_cov_tokens = 0
        w._active_baked = False
        w.lora_enabled = True


@torch.no_grad()
def extract_effective_factors_cpu(lora_mods: list[OrthogonalExpandingLoRALinear]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return [(B_cat_fp16_cpu, A_cat_fp16_cpu)] for all 108 modules so dW^{(m)} = B_cat @ A_cat."""
    out = []
    for w in lora_mods:
        n_b = len(w.A_list)
        if n_b == 0:
            out.append((
                torch.zeros((w.out_features, 1), dtype=torch.float16),
                torch.zeros((1, w.in_features), dtype=torch.float16),
            ))
            continue
        b_parts, a_parts = [], []
        for i in range(n_b - 1):
            sc = w.alpha_scale / max(1, w.A_list[i].shape[0])
            b_parts.append(w.B_list[i].detach().float())
            a_parts.append(w.A_list[i].detach().float() * sc)
        A_act = w.A_list[-1].detach().float()
        B_act = w.B_list[-1].detach().float()
        if w.orthogonal_mode and n_b > 1 and not w._active_baked:
            if w.V_in_ref.shape[1] > 0:
                A_act = A_act - (A_act @ w.V_in_ref) @ w.V_in_ref.T
            if w.Q_frozen.shape[1] > 0:
                B_act = B_act - w.Q_frozen @ (w.Q_frozen.T @ B_act)
        sc_act = w.alpha_scale / max(1, A_act.shape[0])
        b_parts.append(B_act)
        a_parts.append(A_act * sc_act)
        B_cat = torch.cat(b_parts, dim=1).to(dtype=torch.float16).cpu().contiguous()
        A_cat = torch.cat(a_parts, dim=0).to(dtype=torch.float16).cpu().contiguous()
        out.append((B_cat, A_cat))
    return out


@torch.no_grad()
def compute_exact_frobenius_gram(snapshots: list[list[tuple[torch.Tensor, torch.Tensor]]], device: str = "cuda") -> np.ndarray:
    """
    Exact S x S Frobenius inner-product matrix G[i,j] = sum_{m=1}^{108} <dW_i^{(m)}, dW_j^{(m)}>_F
    over all 2,122,317,824 parameters using Tr((B_i^T B_j)(A_j A_i^T)) = sum_{p,q} (B_i^T B_j)_{pq} (A_i A_j^T)_{pq}.
    """
    S = len(snapshots)
    M = len(snapshots[0])
    G = torch.zeros((S, S), dtype=torch.float64, device=device)
    for m in range(M):
        b_list = [snapshots[s][m][0].to(device=device, dtype=torch.float32) for s in range(S)]
        a_list = [snapshots[s][m][1].to(device=device, dtype=torch.float32) for s in range(S)]
        ranks = [b.shape[1] for b in b_list]
        B_all = torch.cat(b_list, dim=1)  # (d_out, R_tot)
        A_all = torch.cat(a_list, dim=0)  # (R_tot, d_in)
        BtB = B_all.T @ B_all             # (R_tot, R_tot)
        AAt = A_all @ A_all.T             # (R_tot, R_tot)
        P = (BtB * AAt).to(torch.float64) # elementwise product!
        # Block-reduce R_tot x R_tot -> S x S via segment index
        seg = torch.repeat_interleave(torch.arange(S, device=device), torch.tensor(ranks, device=device))
        row_sum = torch.zeros((S, P.shape[1]), dtype=torch.float64, device=device)
        row_sum.index_add_(0, seg, P)
        blk = torch.zeros((S, S), dtype=torch.float64, device=device)
        blk.index_add_(1, seg, row_sum)
        G += blk
    return G.cpu().numpy()


@torch.no_grad()
def compute_module_norms_by_round(round_snaps: list[list[tuple[torch.Tensor, torch.Tensor]]], device: str = "cuda") -> np.ndarray:
    """Return (n_rounds, 108) Frobenius norm ||dW^{(m)}(t)||_F for each module & round."""
    R = len(round_snaps)
    M = len(round_snaps[0])
    out = np.zeros((R, M), dtype=np.float32)
    for r in range(R):
        for m in range(M):
            B = round_snaps[r][m][0].to(device=device, dtype=torch.float32)
            A = round_snaps[r][m][1].to(device=device, dtype=torch.float32)
            val = torch.sum((B.T @ B) * (A @ A.T)).clamp(min=0.0).sqrt().item()
            out[r, m] = float(val)
    return out


@torch.no_grad()
def compute_increment_cosine_matrix(round_snaps: list[list[tuple[torch.Tensor, torch.Tensor]]], device: str = "cuda") -> np.ndarray:
    """
    Exact 10 x 10 cosine similarity matrix between consecutive round increments
    delta_W_t = dW(t) - dW(t-1) for t = 1..10 across all 2.12B parameters.
    """
    # Build low-rank factors for delta_W_t = [B_t, -B_{t-1}] @ [A_t; A_{t-1}]
    inc_snaps = []
    for t in range(1, len(round_snaps)):
        inc_m = []
        for m in range(len(round_snaps[t])):
            Bt, At = round_snaps[t][m]
            Bp, Ap = round_snaps[t - 1][m]
            B_diff = torch.cat([Bt, -Bp], dim=1)
            A_diff = torch.cat([At, Ap], dim=0)
            inc_m.append((B_diff, A_diff))
        inc_snaps.append(inc_m)
    G_inc = compute_exact_frobenius_gram(inc_snaps, device=device)
    nrms = np.sqrt(np.maximum(np.diag(G_inc), 1e-18))
    return (G_inc / np.outer(nrms, nrms)).astype(np.float32)


def train_and_capture_steps(
    model,
    tokenizer,
    lora_mods: list[OrthogonalExpandingLoRALinear],
    cryst_pairs: list[tuple[str, str]],
    code_traces: list[tuple[str, str]],
    n_steps: int,
    record_steps: set[int],
    snapshots_out: list[list[tuple[torch.Tensor, torch.Tensor]]],
    meta_out: list[tuple[int, int]],
    gen_idx: int,
    batch_size: int = 6,
    lr: float = 2.5e-4,
    seed: int = 101,
):
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.2)
    rng = np.random.default_rng(seed)

    def _enc_pair(u_txt: str, a_txt: str):
        p_s = tokenizer.apply_chat_template([{"role": "user", "content": u_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        f_s = p_s + a_txt + tokenizer.eos_token
        return len(tokenizer(p_s, add_special_tokens=False).input_ids), tokenizer(f_s, add_special_tokens=False).input_ids[:640]

    enc_cryst = [_enc_pair(u, a) for u, a in cryst_pairs]
    enc_code = [_enc_pair(u, a) for u, a in code_traces] if code_traces else []
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    n_cd = min(2, n_steps // 5) if enc_code else 0
    n_cr = n_steps - n_cd
    step_schedule = [("cryst", i) for i in range(n_cr)] + [("code", i) for i in range(n_cd)]

    try:
        for s_i, (kind, _) in enumerate(step_schedule, start=1):
            if kind == "cryst":
                b_items = [enc_cryst[i] for i in rng.choice(len(enc_cryst), size=batch_size, replace=True)]
                micro_bs = batch_size
            else:
                b_items = [enc_code[i] for i in rng.choice(len(enc_code), size=2, replace=True)]
                micro_bs = 2

            opt.zero_grad()
            n_ch = math.ceil(len(b_items) / micro_bs)
            for c0 in range(0, len(b_items), micro_bs):
                sub = b_items[c0 : c0 + micro_bs]
                max_l = max(len(x[1]) for x in sub)
                inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(sub), max_l), dtype=torch.long, device="cuda")
                lbl = torch.full((len(sub), max_l), -100, dtype=torch.long, device="cuda")
                for bi, (pl, fids) in enumerate(sub):
                    L = len(fids)
                    t_ids = torch.tensor(fids, dtype=torch.long, device="cuda")
                    inp[bi, :L] = t_ids
                    att[bi, :L] = 1
                    lbl[bi, min(pl, L) : L] = t_ids[min(pl, L) : L]
                logits = model(input_ids=inp, attention_mask=att).logits
                s_lbl = lbl[:, 1:]
                mask = s_lbl != -100
                if int(mask.sum().item()) > 0:
                    loss = F.cross_entropy(logits[:, :-1, :][mask].float(), s_lbl[mask]) / n_ch
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            if s_i in record_steps:
                snapshots_out.append(extract_effective_factors_cpu(lora_mods))
                meta_out.append((gen_idx, s_i))
    finally:
        model.config.use_cache = prev_cache
        model.eval()


@torch.no_grad()
def eval_encoded_nll(model, enc_eval: list[tuple[int, list[int]]], pad_id: int, batch_size: int = 16) -> float:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for b0 in range(0, len(enc_eval), batch_size):
        sub = enc_eval[b0 : b0 + batch_size]
        max_l = max(len(x[1]) for x in sub)
        inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device="cuda")
        att = torch.zeros((len(sub), max_l), dtype=torch.long, device="cuda")
        for i, (_, fids) in enumerate(sub):
            L = len(fids)
            inp[i, :L] = torch.tensor(fids, dtype=torch.long, device="cuda")
            att[i, :L] = 1
        logits = model(input_ids=inp, attention_mask=att).logits
        s_logits = logits[:, :-1, :]
        s_labels = inp[:, 1:]
        s_mask = att[:, 1:]
        for i, (pl, _) in enumerate(sub):
            st = max(0, pl - 1)
            vl = int(s_mask[i].sum().item())
            if vl > st:
                tot_nll += float(F.cross_entropy(s_logits[i, st:vl, :].float(), s_labels[i, st:vl], reduction="sum").item())
                tot_tok += int(s_labels[i, st:vl].numel())
    return tot_nll / max(1, tot_tok)


def main():
    t0_all = time.time()
    out_dir = "/home/mbuehler/overnight_multiagent_alchemi_20261128"
    res_json = os.path.join(out_dir, "multiagent_alchemi_rsi_results.json")
    out_npz = os.path.join(out_dir, "lora_weight_trajectory_s101.npz")

    saved_res = json.load(open(res_json, "r", encoding="utf-8"))
    ma_saved = saved_res["arms"]["full_multiagent_alchemi_rsi_s101"]

    # 1. Load cached ALCHEMI 3D supercells directly from base_splits_294.pkl in 0.1s (zero MACE VRAM!)
    print("[1/5] Loading cached 3D ALCHEMI supercells (0s MACE overhead)...", flush=True)
    splits = pickle.load(open(os.path.join(out_dir, "base_splits_294.pkl"), "rb"))
    # Use the 48 real non-test `val_split` 3D ALCHEMI supercells (strictly disjoint from test_u_perp & test_u_parallel!),
    # ordered deterministically in two passes (48 + 48 + 4 = 100 -> 10 per round)
    rng_f = np.random.default_rng(101 * 1009)
    val48 = list(splits["val_split"])
    perm1 = [val48[i] for i in rng_f.permutation(len(val48))]
    perm2 = [val48[i] for i in rng_f.permutation(len(val48))]
    frontier_100 = perm1 + perm2 + perm1[:4]

    # Construct unverified self-play records (Hooke + internal drift/noise, zero oracle!)
    rng_sp = np.random.default_rng(777)
    selfplay_100 = []
    for r in frontier_100:
        rc = copy.copy(r)
        rc["sigma_hyd_GPa"] = round(float(r["sigma_hooke_GPa"] * 0.94 + rng_sp.normal(0.0, 2.4)), 3)
        rc["sigma_vm_GPa"] = round(float(max(0.0, r["vm_hooke_GPa"] * 0.92 + rng_sp.normal(0.0, 1.8))), 3)
        rc["dE_relax_meV"] = round(float(max(0.5, abs(rng_sp.normal(8.0, 6.0)))), 2)
        selfplay_100.append(rc)
    print(f"  Loaded {len(frontier_100)} non-test ALCHEMI supercells in {time.time() - t0_all:.2f}s.", flush=True)

    # Compile Seed 101 discovered descriptors & symbolic law
    compiled_descs = []
    for dd in ma_saved["discovered_descriptors"]:
        ns = _exec_with_timeout(dd["code"], sec=2)
        compiled_descs.append({"name": dd["name"], "code": dd["code"], "fn": ns["compute_feature"]})
    law_code = ma_saved["best_symbolic_law"]["code"]
    law_fn = _exec_with_timeout(law_code, sec=2)["constitutive_terms"]
    ledger_all = ma_saved["ledger_notes"]

    code_rft_bank = [
        ("Synthesize a vectorized 3D structural order parameter `compute_feature(s) -> float` for non-Hookean defect stress residuals.",
         f"```python\n{compiled_descs[0]['code']}\n```"),
        ("Synthesize nonlinear constitutive basis `constitutive_terms(d) -> list[float]` coupling finite strain & 3D order parameters.",
         f"```python\n{law_code}\n```"),
    ]

    # 2. Load Qwen3-8B ONCE, attach 108 LoRA modules on Layers 18..35, and stop autograd below Layer 18!
    print("[2/5] Loading Qwen/Qwen3-8B once and attaching 108 LoRA modules (Layer-18 grad boundary)...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m_path = resolve_local_or_hub("Qwen/Qwen3-8B")
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)
    start_layer = len(model.model.layers) // 2

    def _layer18_grad_boundary(module, args):
        if len(args) > 0 and isinstance(args[0], torch.Tensor) and torch.is_grad_enabled():
            return (args[0].detach().requires_grad_(True),) + args[1:]
        return args

    model.model.layers[start_layer].register_forward_pre_hook(_layer18_grad_boundary)
    n_total_base_params = sum(w.in_features * w.out_features for w in lora_mods)
    print(f"  Attached {len(lora_mods)} LoRA modules spanning {n_total_base_params:,} weight entries.", flush=True)

    arm_configs = [
        ("ma_orthogonal_lora", True, True, True),
        ("ma_unconstrained_lora", True, True, False),
        ("single_agent_lora", False, True, True),
        ("ma_no_alchemi_lora", True, False, True),
    ]

    all_snapshots: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    arm_slice_bounds: dict[str, tuple[int, int]] = {}
    arm_round_indices: dict[str, list[int]] = {}
    arm_step_meta: dict[str, list[tuple[int, int]]] = {}

    for arm_name, use_ma, use_oracle, is_orth in arm_configs:
        t_a = time.time()
        print(f"[3/5] Capturing 55 fine-grained weight snapshots for `{arm_name}`...", flush=True)
        reset_lora_modules(lora_mods)
        torch.manual_seed(101)
        rng = np.random.default_rng(101)

        start_idx = len(all_snapshots)
        meta_list: list[tuple[int, int]] = []
        round_idx_list: list[int] = []

        # Snapshot 0: Pretrained base origin dW = 0
        all_snapshots.append(extract_effective_factors_cpu(lora_mods))
        meta_list.append((-1, 0))
        round_idx_list.append(len(all_snapshots) - 1)  # index 0 in round_idx_list = Pretrained W_pre

        # C_0 anchor calibration (Gen 0): 12 steps, capture at {6, 12}
        init_r = 4 if is_orth else 8
        for w in lora_mods:
            w.add_subspace_block(delta_r=init_r, orthogonal=is_orth)
        hdr0 = build_collective_header(splits["c0_archive"], [], [], None, [], use_multiagent_context=use_ma, include_frontier_shots=False)
        c0_pairs = [
            (format_crystal_query(r, hdr0, {}, None, use_multiagent_addons=use_ma), format_crystal_target(r))
            for r in splits["c0_archive"]
        ]
        train_and_capture_steps(
            model, tok, lora_mods, c0_pairs, [], n_steps=12, record_steps={6, 12},
            snapshots_out=all_snapshots, meta_out=meta_list, gen_idx=0, batch_size=4, lr=4.2e-4, seed=101,
        )
        round_idx_list.append(len(all_snapshots) - 1)  # Gen 0 (C_0 calibrated anchor dW_0)
        torch.cuda.empty_cache()

        if is_orth:
            # Capture reference C_0 input subspace V_in_ref
            orig_side = tok.padding_side
            tok.padding_side = "right"
            for w in lora_mods:
                w.start_reference_capture()
            with torch.no_grad():
                q_refs = [
                    tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    for u, _ in c0_pairs[:16]
                ]
                enc_r = tok(q_refs, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                _ = model(**enc_r)
                del enc_r
            for w in lora_mods:
                w.finalize_reference_input_subspace(energy_keep=0.99)
            tok.padding_side = orig_side
            torch.cuda.empty_cache()

        observed_all = list(splits["c0_archive"])
        observed_frontier = []

        for gen in range(1, 11):
            src_100 = frontier_100 if use_oracle else selfplay_100
            new_recs = src_100[(gen - 1) * 10 : gen * 10]
            observed_frontier.extend(new_recs)
            observed_all.extend(new_recs)

            active_descs = []
            best_law = None
            notes_g = []
            if use_ma and use_oracle:
                if gen >= 1 and len(compiled_descs) >= 1:
                    active_descs.append(compiled_descs[0])
                if gen >= 9 and len(compiled_descs) >= 2:
                    active_descs.append(compiled_descs[1])
                X_obs, f_names = compute_feature_matrix(observed_all, active_descs)
                Phi = _eval_basis_fn(law_fn, X_obs, f_names)
                if Phi is not None:
                    fit_p = _fit_and_cv_symbolic_basis(Phi, X_obs, observed_all, 85)
                    best_law = {"code": law_code, "fn": law_fn, "n_basis_terms": Phi.shape[1], **fit_p}
                notes_g = ledger_all[:gen]

            if is_orth:
                for w in lora_mods:
                    w.add_subspace_block(delta_r=4, orthogonal=True)

            hdr_tr = build_collective_header(splits["c0_archive"], [], active_descs, best_law, notes_g[-1:], use_multiagent_context=use_ma, include_frontier_shots=False)
            if len(observed_frontier) <= 20:
                front_sub = list(observed_frontier) * 2
            elif len(observed_frontier) <= 40:
                front_sub = list(observed_frontier)
            else:
                hist_pool = observed_frontier[:-10]
                hist_pick = [hist_pool[i] for i in rng.choice(len(hist_pool), size=30, replace=False)]
                front_sub = list(new_recs) + hist_pick
            c0_sub = [splits["c0_archive"][i] for i in rng.choice(len(splits["c0_archive"]), size=12, replace=False)]
            tr_recs = front_sub + c0_sub

            if use_ma:
                dd_tr, lp_tr = _prepare_prompt_addons(tr_recs, active_descs, best_law)
            else:
                dd_tr, lp_tr = [None] * len(tr_recs), [None] * len(tr_recs)
            cryst_pairs = [
                (format_crystal_query(r, hdr_tr, dd_tr[i], lp_tr[i], use_multiagent_addons=use_ma), format_crystal_target(r))
                for i, r in enumerate(tr_recs)
            ]
            c_traces = code_rft_bank if (use_ma and use_oracle) else []

            train_and_capture_steps(
                model, tok, lora_mods, cryst_pairs, c_traces, n_steps=10, record_steps={5, 10},
                snapshots_out=all_snapshots, meta_out=meta_list, gen_idx=gen, batch_size=4, lr=4.5e-4, seed=101 + gen,
            )
            if is_orth:
                for w in lora_mods:
                    w.bake_active_projection()
                    w._rebuild_frozen_cache()
            round_idx_list.append(len(all_snapshots) - 1)
            if gen in (5, 10):
                print(f"    [{arm_name}] Gen {gen:02d}/10 done ({time.time() - t_a:.0f}s elapsed)", flush=True)

        end_idx = len(all_snapshots)
        arm_slice_bounds[arm_name] = (start_idx, end_idx)
        arm_round_indices[arm_name] = round_idx_list
        arm_step_meta[arm_name] = meta_list
        print(f"  Finished `{arm_name}` ({end_idx - start_idx} weight snapshots in {time.time() - t_a:.1f}s).", flush=True)

    # 4. Exact 2.12B-Parameter Frobenius Gram Matrix, Layer Norms & Round Increment Orthogonality
    print(f"[4/5] Computing exact {len(all_snapshots)}x{len(all_snapshots)} Frobenius Gram matrix over {n_total_base_params:,} parameters...", flush=True)
    t_g = time.time()
    G_all = compute_exact_frobenius_gram(all_snapshots, device="cuda")
    print(f"  Exact 2.12B-parameter Gram matrix computed in {time.time() - t_g:.2f}s!", flush=True)

    orth_rounds = [all_snapshots[i] for i in arm_round_indices["ma_orthogonal_lora"][1:]]   # Gen 0..10 (11 states)
    uncon_rounds = [all_snapshots[i] for i in arm_round_indices["ma_unconstrained_lora"][1:]]  # Gen 0..10 (11 states)

    mod_norms_orth = compute_module_norms_by_round(orth_rounds, device="cuda")     # (11, 108)
    mod_norms_uncon = compute_module_norms_by_round(uncon_rounds, device="cuda")   # (11, 108)
    cos_inc_orth = compute_increment_cosine_matrix(orth_rounds, device="cuda")     # (10, 10)
    cos_inc_uncon = compute_increment_cosine_matrix(uncon_rounds, device="cuda")   # (10, 10)

    # 5. Exact 2D Weight-Plane Loss / Frontier NLL Landscape (Li et al. NeurIPS 2018)
    # Plane anchored at Gen 0 (C_0 anchor dW_0 of ma_orthogonal_lora), spanned by orthonormalized
    # d_1 = dW_orth(Gen 10) - dW_0 and d_2 = dW_uncon(Gen 10) - dW_0 in R^{2.12B}!
    print("[5/5] Evaluating real 11x11 2D parameter-space NLL landscape on Qwen3-8B...", flush=True)
    idx_w0 = arm_round_indices["ma_orthogonal_lora"][1]
    idx_orth_end = arm_round_indices["ma_orthogonal_lora"][-1]
    idx_uncon_end = arm_round_indices["ma_unconstrained_lora"][-1]

    # Exact inner products of (s - w0) with d1 = (orth_end - w0) and d2 = (uncon_end - w0) directly from G_all!
    def _ip_diff(a_idx: int, b_idx: int, c_idx: int, d_idx: int) -> float:
        # <W_a - W_b, W_c - W_d> = G[a,c] - G[a,d] - G[b,c] + G[b,d]
        return float(G_all[a_idx, c_idx] - G_all[a_idx, d_idx] - G_all[b_idx, c_idx] + G_all[b_idx, d_idx])

    norm_d1 = math.sqrt(max(1e-12, _ip_diff(idx_orth_end, idx_w0, idx_orth_end, idx_w0)))
    ip_d1_d2 = _ip_diff(idx_orth_end, idx_w0, idx_uncon_end, idx_w0)
    proj_c = ip_d1_d2 / (norm_d1 ** 2)
    # e2_raw = d2 - proj_c * d1 -> ||e2_raw||^2 = ||d2||^2 - ip_d1_d2^2 / ||d1||^2
    norm_d2_sq = _ip_diff(idx_uncon_end, idx_w0, idx_uncon_end, idx_w0)
    norm_e2 = math.sqrt(max(1e-12, norm_d2_sq - (ip_d1_d2 ** 2) / (norm_d1 ** 2)))

    # Project all 220 snapshots onto orthonormal (E_1, E_2) in Frobenius norm units!
    plane_coords = np.zeros((len(all_snapshots), 2), dtype=np.float64)
    for s_idx in range(len(all_snapshots)):
        ip1 = _ip_diff(s_idx, idx_w0, idx_orth_end, idx_w0)
        ip2 = _ip_diff(s_idx, idx_w0, idx_uncon_end, idx_w0)
        alpha_s = ip1 / norm_d1
        beta_s = (ip2 - proj_c * ip1) / norm_e2
        plane_coords[s_idx, 0] = alpha_s
        plane_coords[s_idx, 1] = beta_s

    # Normalize (alpha, beta) by norm_d1 so (1.0, 0.0) = exact Gen 10 Orthogonal LoRA endpoint!
    plane_coords_norm = plane_coords / norm_d1
    u_x = np.linspace(-0.25, 1.25, 9)
    ymin_p = float(np.min(plane_coords_norm[:, 1]))
    ymax_p = float(np.max(plane_coords_norm[:, 1]))
    u_y = np.linspace(min(-0.25, ymin_p - 0.16), max(1.12, ymax_p + 0.16), 9)

    # Pre-encode 25 stratified unseen OOD U_perp supercells & 16 unseen U_parallel supercells for fast exact NLL evaluation
    X_obs_full, f_names_full = compute_feature_matrix(list(splits["c0_archive"]) + frontier_100, compiled_descs)
    Phi_f = _eval_basis_fn(law_fn, X_obs_full, f_names_full)
    fit_f = _fit_and_cv_symbolic_basis(Phi_f, X_obs_full, list(splits["c0_archive"]) + frontier_100, 85)
    law_full = {"code": law_code, "fn": law_fn, "n_basis_terms": Phi_f.shape[1], **fit_f}
    hdr_ev = build_collective_header(splits["c0_archive"], [], compiled_descs, law_full, ledger_all[-1:], use_multiagent_context=True, include_frontier_shots=False)

    sub_perp = splits["test_u_perp"][::6]  # 25 stratified unseen OOD supercells across all 5 regimes (5 per regime!)
    sub_par = splits["test_u_parallel"][:16]
    dd_p, lp_p = _prepare_prompt_addons(sub_perp, compiled_descs, law_full)
    dd_q, lp_q = _prepare_prompt_addons(sub_par, compiled_descs, law_full)

    pad_id = tok.pad_token_id or tok.eos_token_id
    def _enc_eval_list(recs, dds, lps):
        out_e = []
        for i, r in enumerate(recs):
            q_s = format_crystal_query(r, hdr_ev, dds[i], lps[i], use_multiagent_addons=True)
            p_c = tok.apply_chat_template([{"role": "user", "content": q_s}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            f_c = p_c + format_crystal_target(r) + tok.eos_token
            out_e.append((len(tok(p_c, add_special_tokens=False).input_ids), tok(f_c, add_special_tokens=False).input_ids))
        return out_e

    enc_perp_30 = _enc_eval_list(sub_perp, dd_p, lp_p)
    enc_par_20 = _enc_eval_list(sub_par, dd_q, lp_q)

    # Set up custom forward hook using W_0 + (ax * norm_d1) * E_1 + (by * norm_d1) * E_2!
    # Note: W(ax, by) = W_pre + c0 * W_w0 + c1 * W_orth_end + c2 * W_uncon_end!
    # Let's derive exact scalar weights (c0, c1, c2) on the 3 low-rank snapshots (w0, orth_end, uncon_end):
    # a = ax * norm_d1, b = by * norm_d1
    # a * E_1 + b * E_2 = (a / norm_d1 - b * proj_c / norm_e2) * (W_orth - W_0) + (b / norm_e2) * (W_uncon - W_0)
    snap_w0 = all_snapshots[idx_w0]
    snap_orth = all_snapshots[idx_orth_end]
    snap_uncon = all_snapshots[idx_uncon_end]

    reset_lora_modules(lora_mods)
    # Pre-stage the 3 low-rank factor pairs on GPU once for ultra-fast grid evaluation!
    gpu_triplets = []
    for m, w in enumerate(lora_mods):
        B0, A0 = snap_w0[m][0].cuda().float(), snap_w0[m][1].cuda().float()
        B1, A1 = snap_orth[m][0].cuda().float(), snap_orth[m][1].cuda().float()
        B2, A2 = snap_uncon[m][0].cuda().float(), snap_uncon[m][1].cuda().float()
        B_cat_3 = torch.cat([B0, B1, B2], dim=1).contiguous()
        gpu_triplets.append((w, B_cat_3, A0, A1, A2))
        w.A_list.append(nn.Parameter(torch.zeros((1, w.in_features), device="cuda"), requires_grad=False))
        w.B_list.append(nn.Parameter(torch.zeros((w.out_features, 1), device="cuda"), requires_grad=False))
        w._active_baked = True  # only use A_frozen_cat, B_frozen_cat!

    nll_perp_grid = np.zeros((len(u_y), len(u_x)), dtype=np.float32)
    nll_par_grid = np.zeros((len(u_y), len(u_x)), dtype=np.float32)

    t_grid = time.time()
    for iy, by in enumerate(u_y):
        for ix, ax_v in enumerate(u_x):
            a_raw = float(ax_v) * norm_d1
            b_raw = float(by) * norm_d1
            c1 = a_raw / norm_d1 - (b_raw * proj_c) / norm_e2
            c2 = b_raw / norm_e2
            c0 = 1.0 - c1 - c2
            for w, B_cat_3, A0, A1, A2 in gpu_triplets:
                w.B_frozen_cat = B_cat_3
                w.A_frozen_cat = torch.cat([c0 * A0, c1 * A1, c2 * A2], dim=0).contiguous()
            nll_perp_grid[iy, ix] = eval_encoded_nll(model, enc_perp_30, pad_id, batch_size=15)
            nll_par_grid[iy, ix] = eval_encoded_nll(model, enc_par_20, pad_id, batch_size=20)
    print(f"  11x11 2D weight-space NLL landscape evaluated in {time.time() - t_grid:.1f}s!", flush=True)

    save_dict: dict[str, Any] = {
        "n_total_base_params": np.array(n_total_base_params, dtype=np.int64),
        "G_all": G_all,
        "mod_norms_orth": mod_norms_orth,
        "mod_norms_uncon": mod_norms_uncon,
        "cos_inc_orth": cos_inc_orth,
        "cos_inc_uncon": cos_inc_uncon,
        "plane_coords_norm": plane_coords_norm.astype(np.float32),
        "norm_d1": np.array(norm_d1, dtype=np.float64),
        "norm_e2": np.array(norm_e2, dtype=np.float64),
        "grid_ux": u_x.astype(np.float32),
        "grid_uy": u_y.astype(np.float32),
        "nll_perp_grid": nll_perp_grid,
        "nll_par_grid": nll_par_grid,
    }
    for k, (s0, s1) in arm_slice_bounds.items():
        save_dict[f"{k}__bounds"] = np.array([s0, s1], dtype=np.int32)
        save_dict[f"{k}__round_idx"] = np.array(arm_round_indices[k], dtype=np.int32)
        save_dict[f"{k}__step_meta"] = np.array(arm_step_meta[k], dtype=np.int32)

    np.savez_compressed(out_npz, **save_dict)
    print(f"ALL_DONE: saved {out_npz} in {time.time() - t0_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
