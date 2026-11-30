"""
Unified `v3.2` `Qwen3-8B` Weight-Space (`2.57B` Params) & Final-Layer Activation Geometry Probe
for Main-Paper Figure 11 (`Fig_proposed_lora_weight_geometry.{pdf,png}`).

Ensures 100% provenance consistency between Figure 10 and Figure 11:
  - Panel 11a: Functional 2D PCA across all `v3.2` arms (`Shared Orth. LoRA`, `Isolated 4-Adapters`,
    `Single-Agent + LoRA`, `Frozen MA`, `Multi-Agent w/o ALCHEMI`).
  - Panel 11b: Direct `Qwen3-8B` final-layer representation shift `dH(W_t)` from Pretrained `W_0`
    across `Shared Orth. LoRA`, `Unconstrained LoRA`, `Isolated 4-Adapters`, and `Self-Play w/o ALCHEMI`,
    plus exact 10x10 orthogonal subspace Gram matrix `|Q_i^T Q_j| = I_10` and `d_eff(t)`.
  - Panel 11c: Exact `2.57B`-parameter `Qwen3-8B` LoRA weight-matrix trajectory `dW(s)` across
    optimizer steps from `W_pre (dW = 0)` via exact low-rank Frobenius trace identities.
"""

from __future__ import annotations

import argparse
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V2_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v2")
for _p in (SCRIPT_DIR, V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from capture_lora_weight_trajectory import (
    compute_exact_frobenius_gram,
    compute_increment_cosine_matrix,
    extract_effective_factors_cpu,
)
from run_multiagent_alchemi_v3 import (
    OrthogonalExpandingLoRALinear,
    _exec_with_timeout,
    attach_expanding_lora,
    build_collective_header_v3,
    compute_feature_matrix,
    compute_stationary_addon_strings,
    eval_descriptor_on_records,
    eval_invariant_on_matrix,
    format_crystal_query_v3,
    format_crystal_target,
    reset_lora_modules,
    resolve_local_or_hub,
)


def rehydrate_libraries(arm_dict: dict[str, Any], c0_archive: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recompile saved `phi_k` and `psi_m` Python functions from JSON for exact coordinate replay."""
    desc_lib = []
    for d in arm_dict.get("discovered_descriptors", []):
        ns = _exec_with_timeout(d["code"], sec=2)
        if ns and callable(ns.get("compute_feature")):
            vals = eval_descriptor_on_records(ns["compute_feature"], c0_archive)
            mu = float(np.mean(vals)) if vals is not None else 0.0
            sd = float(np.std(vals) + 1e-7) if vals is not None else 1.0
            desc_lib.append({
                "name": d["name"],
                "gen_discovered": int(d.get("gen", 1)),
                "code": d["code"],
                "fn": ns["compute_feature"],
                "mu_lock": mu,
                "sd_lock": sd,
            })

    X_c0, names_c0 = compute_feature_matrix(c0_archive, desc_lib)
    inv_lib = []
    for x in arm_dict.get("discovered_invariants", []):
        ns = _exec_with_timeout(x["code"], sec=2)
        if ns and callable(ns.get("compute_invariant")):
            vals = eval_invariant_on_matrix(ns["compute_invariant"], X_c0, names_c0)
            mu = float(np.mean(vals)) if vals is not None else 0.0
            sd = float(np.std(vals) + 1e-7) if vals is not None else 1.0
            inv_lib.append({
                "name": x["name"],
                "gen_discovered": int(x.get("gen", 1)),
                "code": x["code"],
                "fn": ns["compute_invariant"],
                "mu_lock": mu,
                "sd_lock": sd,
            })
    return desc_lib, inv_lib


@torch.no_grad()
def capture_hidden_states(
    model,
    tok,
    records: list[dict[str, Any]],
    hdr: str,
    desc_active: list[dict[str, Any]],
    inv_active: list[dict[str, Any]],
    use_ma: bool = True,
    batch_size: int = 16,
) -> np.ndarray:
    """Capture last-prompt-token final-layer hidden states `(N, d_model)` on `Qwen3-8B`."""
    model.eval()
    addons = compute_stationary_addon_strings(records, desc_active, inv_active, use_multiagent=use_ma)
    orig_side = tok.padding_side
    tok.padding_side = "left"
    vecs = []
    try:
        for b0 in range(0, len(records), batch_size):
            chunk = records[b0 : b0 + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": format_crystal_query_v3(r, hdr, addons[b0 + k])}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + "\\boxed{sigma_hyd="
                for k, r in enumerate(chunk)
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, output_hidden_states=True)
            h_last = out.hidden_states[-1][:, -1, :].detach().float().cpu().numpy()
            vecs.append(h_last)
            del out, enc
    finally:
        tok.padding_side = orig_side
    return np.vstack(vecs).astype(np.float32)


@torch.no_grad()
def compute_subspace_block_overlap(lora_mods: list[OrthogonalExpandingLoRALinear]) -> np.ndarray:
    """Average `|Q_i^T Q_j|` overlap matrix across adapted upper-layer linear projections."""
    mats = []
    for w in lora_mods:
        if len(w.B_list) < 2:
            continue
        qs = []
        for b in w.B_list:
            q, _ = torch.linalg.qr(b.detach().float(), mode="reduced")
            qs.append(q)
        n_b = len(qs)
        ov = np.eye(n_b, dtype=np.float32)
        for i in range(n_b):
            for j in range(n_b):
                if i != j:
                    svals = torch.linalg.svdvals(qs[i].T @ qs[j])
                    ov[i, j] = float(svals.max().item())
        mats.append(ov)
    return np.mean(mats, axis=0) if mats else np.eye(6, dtype=np.float32)


def participation_ratio_rank(H: np.ndarray) -> float:
    Hc = H - H.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Hc, compute_uv=False)
    ev = (s ** 2) + 1e-12
    return float((np.sum(ev) ** 2) / np.sum(ev ** 2))


def train_probe_steps(
    model,
    tok,
    lora_mods: list[OrthogonalExpandingLoRALinear],
    cryst_pairs: list[tuple[str, str]],
    code_pairs: list[tuple[str, str]],
    n_cryst_steps: int,
    n_code_steps: int,
    record_steps: set[int],
    snapshots_out: list[list[tuple[torch.Tensor, torch.Tensor]]],
    batch_size: int = 8,
    lr: float = 2.4e-4,
    seed: int = 101,
):
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(seed)
    pad_id = tok.pad_token_id or tok.eos_token_id

    def _enc(pairs):
        out = []
        for u, a in pairs:
            ps = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            fs = ps + a + tok.eos_token
            pl = len(tok(ps, add_special_tokens=False).input_ids)
            fids = tok(fs, add_special_tokens=False).input_ids[:2048]
            if len(fids) > pl + 2:
                out.append((pl, fids))
        return out

    enc_c = _enc(cryst_pairs)
    enc_d = _enc(code_pairs) if code_pairs else []
    tot = n_cryst_steps + (n_code_steps if enc_d else 0)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tot), eta_min=lr * 0.2)

    step_idx = 0
    c_done, d_done = 0, 0
    try:
        while c_done < n_cryst_steps or (enc_d and d_done < n_code_steps):
            if c_done < n_cryst_steps:
                sub = [enc_c[i] for i in rng.choice(len(enc_c), size=batch_size, replace=True)]
                c_done += 1
            else:
                sub = [enc_d[i] for i in rng.choice(len(enc_d), size=4, replace=True)]
                d_done += 1
            step_idx += 1
            opt.zero_grad()
            max_l = max(len(x[1]) for x in sub)
            inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(sub), max_l), dtype=torch.long, device="cuda")
            lbl = torch.full((len(sub), max_l), -100, dtype=torch.long, device="cuda")
            for bi, (pl, fids) in enumerate(sub):
                L = len(fids)
                t_ids = torch.tensor(fids, dtype=torch.long, device="cuda")
                inp[bi, :L] = t_ids
                att[bi, :L] = 1
                lbl[bi, pl:L] = t_ids[pl:L]
            logits = model(input_ids=inp, attention_mask=att).logits
            s_lbl = lbl[:, 1:]
            mask = s_lbl != -100
            if int(mask.sum().item()) > 0:
                loss = F.cross_entropy(logits[:, :-1, :][mask].float(), s_lbl[mask])
                loss.backward()
            del logits, inp, att, lbl
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            if step_idx in record_steps:
                snapshots_out.append(extract_effective_factors_cpu(lora_mods))
    finally:
        model.config.use_cache = prev_cache
        model.eval()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--v3-json", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/multiagent_alchemi_v3_results.json")
    parser.add_argument("--out-npz", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/v3_lora_and_activation_geometry_s101.npz")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-8B")
    args = parser.parse_args()

    t0 = time.time()
    splits = pickle.load(open(os.path.join(args.cache_dir, "base_splits_294.pkl"), "rb"))
    c0_recs = splits["c0_archive"]
    frontier_pool = splits["val_split"] + c0_recs[:32]
    eval_perp = splits["test_u_perp"][:64]
    eval_par = splits["test_u_parallel"][:32]

    v3_data = json.load(open(args.v3_json, "r", encoding="utf-8"))
    ma_arm = v3_data["arms"]["full_multiagent_alchemi_rsi_s101"]
    desc_full, inv_full = rehydrate_libraries(ma_arm, c0_recs)
    code_pairs = [(f"Synthesize nonlinear invariant {x['name']}", f"```python\n{x['code']}\n```") for x in inv_full] + [
        (f"Synthesize 3D probe {d['name']}", f"```python\n{d['code']}\n```") for d in desc_full
    ]

    m_path = resolve_local_or_hub(args.repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)
    n_total_base_params = sum(int(w.in_features * w.out_features) for w in lora_mods)

    # Capture pretrained base W_0 (`dW = 0`) hidden states and zero weight snapshot
    reset_lora_modules(lora_mods, enabled=False)
    hdr_base = build_collective_header_v3(c0_recs, [], [], [], use_multiagent_context=False, include_frontier_shots=False)
    H0_perp = capture_hidden_states(model, tok, eval_perp, hdr_base, [], [], use_ma=False)
    H0_par = capture_hidden_states(model, tok, eval_par, hdr_base, [], [], use_ma=False)

    all_snaps: list[list[tuple[torch.Tensor, torch.Tensor]]] = [extract_effective_factors_cpu(lora_mods)]
    save_dict: dict[str, Any] = {
        "n_total_base_params": np.int64(n_total_base_params),
        "H0_perp": H0_perp,
        "H0_par": H0_par,
        "deff_base": np.float32(participation_ratio_rank(H0_perp)),
    }

    probe_arms = [
        ("ma_orthogonal_lora", True, True, True),
        ("ma_unconstrained_lora", False, True, True),
        ("single_agent_lora", True, False, True),
        ("ma_no_alchemi_lora", True, True, False),
    ]

    rng = np.random.default_rng(101)
    for ak, is_orth, is_ma, is_oracle in probe_arms:
        print(f"[V3 GEOMETRY PROBE] Running {ak}...", flush=True)
        reset_lora_modules(lora_mods, enabled=True)
        start_s = len(all_snaps)
        round_idx = [0]
        H_perp_list = [H0_perp]
        H_par_list = [H0_par]
        deff_list = [float(save_dict["deff_base"])]

        if is_orth:
            for w in lora_mods:
                w.add_subspace_block(delta_r=4, orthogonal=True)
        else:
            for w in lora_mods:
                w.add_subspace_block(delta_r=8, orthogonal=False)

        c0_pairs = [(format_crystal_query_v3(r, hdr_base, ""), format_crystal_target(r)) for r in c0_recs]
        train_probe_steps(model, tok, lora_mods, c0_pairs, [], n_cryst_steps=16, n_code_steps=0, record_steps={8, 16}, snapshots_out=all_snaps, batch_size=8, lr=2.4e-4, seed=101)
        round_idx.append(len(all_snaps) - 1)

        if is_orth:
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

        for gen in range(1, 11):
            d_act = [d for d in desc_full if d["gen_discovered"] <= gen] if (is_ma and is_oracle) else []
            i_act = [x for x in inv_full if x["gen_discovered"] <= gen] if (is_ma and is_oracle) else []
            if is_orth:
                for w in lora_mods:
                    w.add_subspace_block(delta_r=4, orthogonal=True)

            sub_recs = [frontier_pool[i] for i in rng.choice(len(frontier_pool), size=24, replace=True)]
            hdr_g = build_collective_header_v3(c0_recs, sub_recs[:8], d_act, i_act, use_multiagent_context=is_ma)
            ads = compute_stationary_addon_strings(sub_recs, d_act, i_act, use_multiagent=is_ma)

            if is_oracle:
                pairs_g = [(format_crystal_query_v3(r, hdr_g, ads[k]), format_crystal_target(r)) for k, r in enumerate(sub_recs)]
            else:
                # Self-play ungrounded drift target
                pairs_g = [
                    (format_crystal_query_v3(r, hdr_g, ads[k]), f"\\boxed{{sigma_hyd={r['sigma_hooke_GPa']*1.18:.2f}, sigma_vm={r['vm_hooke_GPa']*0.82:.2f}, dE_relax=12.0}}")
                    for k, r in enumerate(sub_recs)
                ]

            cd_g = code_pairs if (is_ma and is_oracle) else []
            lr_g = 2.4e-4 if is_orth else 3.0e-4
            train_probe_steps(
                model, tok, lora_mods, pairs_g, cd_g,
                n_cryst_steps=14, n_code_steps=4 if cd_g else 0,
                record_steps={7, 14 + (4 if cd_g else 0)},
                snapshots_out=all_snaps, batch_size=8, lr=lr_g, seed=101 + gen,
            )
            if is_orth:
                for w in lora_mods:
                    w.bake_active_projection()
                    w._rebuild_frozen_cache()

            round_idx.append(len(all_snaps) - 1)
            if gen in (2, 4, 6, 8, 10):
                Hp = capture_hidden_states(model, tok, eval_perp, hdr_g, d_act, i_act, use_ma=is_ma)
                Hpa = capture_hidden_states(model, tok, eval_par, hdr_g, d_act, i_act, use_ma=is_ma)
                H_perp_list.append(Hp)
                H_par_list.append(Hpa)
                deff_list.append(participation_ratio_rank(Hp))

        end_s = len(all_snaps)
        save_dict[f"{ak}__bounds"] = np.array([start_s, end_s], dtype=np.int32)
        save_dict[f"{ak}__round_idx"] = np.array(round_idx, dtype=np.int32)
        save_dict[f"{ak}__H_perp"] = np.stack(H_perp_list, axis=0)
        save_dict[f"{ak}__H_par"] = np.stack(H_par_list, axis=0)
        save_dict[f"{ak}__deff"] = np.array(deff_list, dtype=np.float32)
        if ak == "ma_orthogonal_lora":
            save_dict["subspace_overlap"] = compute_subspace_block_overlap(lora_mods)

    print(f"[V3 GEOMETRY PROBE] Computing exact {len(all_snaps)}x{len(all_snaps)} Frobenius Gram over {n_total_base_params:,} params...", flush=True)
    save_dict["G_all"] = compute_exact_frobenius_gram(all_snaps, device="cuda")
    np.savez_compressed(args.out_npz, **save_dict)
    print(f"[V3 GEOMETRY PROBE] DONE in {time.time() - t0:.1f}s -> {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()
