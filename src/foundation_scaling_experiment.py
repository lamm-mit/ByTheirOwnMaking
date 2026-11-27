"""
Unified Multi-Billion-Parameter Foundation-Model Scaling Experiment for:
"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science"

Sweeps two controlled foundation-model families across nearly four orders of magnitude:
  1. Language / Math / Science Ladder (Qwen3, identical 151,936-token vocabulary, 54.7x span):
     Qwen3-0.6B -> Qwen3-1.7B -> Qwen3-4B -> Qwen3-8B -> Qwen3-14B -> Qwen3-32B
  2. Structural Biology Ladder (ESM-2 & ESM-C, 20-AA normalized entropy, 750x span):
     ESM2-8M -> ESM2-35M -> ESM2-150M -> ESMC-300M -> ESMC-600M -> ESM2-650M -> ESM2-3B -> ESMC-6B

Four Non-Toy Empirical Measurements with Full Statistical Controls:
  - Part A: Syntactic H(X|U) vs. Semantic/Symbolic I(X;U) token log-perplexity decomposition
            on 250 real peer-reviewed scientific & MATH-500 derivation documents.
  - Part B: Multi-step symbolic reasoning (stratified MATH-500, B=1 greedy vs. B=8 maj@8
            unverified consensus vs. B=8 verified@8 symbolic verifier + empirical B_eff)
            and balanced two-stage constitutive physical reasoning (240 strata, chance = 33.3%).
  - Part C: Out-of-distribution (<30% sequence identity) crystallographic structural invariant
            probes (RCSB PDB splits30_dedup, N_train=600, N_test=260) and genus-grouped wet-lab
            spider-silk mechanics/WAXS probes (SilkomeDB, N=155) vs. AA-composition baselines.
  - Part D: Full 8 x 6 = 48 cross-modal alignment matrix (Unbiased CKA + Mutual-kNN with
            1,000-permutation nulls) between frozen sequence and scrubbed RCSB biological
            function representations, compared against <30%-identity multimodal alignment,
            AA-composition, length, and crystallographic scalar-(f_alpha, f_beta) baselines.
"""

from __future__ import annotations

import argparse
import collections
import gc
import glob
import json
import math
import os
import sys
import time
import zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.scaling_utils import (
    bootstrap_mean_ci,
    classify_token_str,
    extract_boxed_answer,
    mutual_knn,
    normalize_math_latex,
    permutation_alignment_test,
    unbiased_linear_cka,
    verify_math_answer,
)

QWEN3_LADDER = [
    {"tag": "qwen3_0.6b", "repo": "Qwen/Qwen3-0.6B", "params_m": 596.0,   "label": "0.6B", "gen_bs": 60},
    {"tag": "qwen3_1.7b", "repo": "Qwen/Qwen3-1.7B", "params_m": 1720.0,  "label": "1.7B", "gen_bs": 60},
    {"tag": "qwen3_4b",   "repo": "Qwen/Qwen3-4B",   "params_m": 4020.0,  "label": "4B",   "gen_bs": 60},
    {"tag": "qwen3_8b",   "repo": "Qwen/Qwen3-8B",   "params_m": 8190.0,  "label": "8B",   "gen_bs": 48},
    {"tag": "qwen3_14b",  "repo": "Qwen/Qwen3-14B",  "params_m": 14770.0, "label": "14B",  "gen_bs": 36},
    {"tag": "qwen3_32b",  "repo": "Qwen/Qwen3-32B",  "params_m": 32760.0, "label": "32B",  "gen_bs": 24},
]

PLM_LADDER = [
    {"tag": "esm2_8m",   "repo": "facebook/esm2_t6_8M_UR50D",     "family": "ESM-2", "params_m": 7.5,    "label": "8M",   "bs": 32},
    {"tag": "esm2_35m",  "repo": "facebook/esm2_t12_35M_UR50D",   "family": "ESM-2", "params_m": 34.0,   "label": "35M",  "bs": 32},
    {"tag": "esm2_150m", "repo": "facebook/esm2_t30_150M_UR50D",  "family": "ESM-2", "params_m": 148.0,  "label": "150M", "bs": 24},
    {"tag": "esmc_300m", "repo": "biohub/ESMC-300M",              "family": "ESM-C", "params_m": 333.0,  "label": "300M", "bs": 24},
    {"tag": "esmc_600m", "repo": "biohub/ESMC-600M",              "family": "ESM-C", "params_m": 575.0,  "label": "600M", "bs": 16},
    {"tag": "esm2_650m", "repo": "facebook/esm2_t33_650M_UR50D",  "family": "ESM-2", "params_m": 652.0,  "label": "650M", "bs": 16},
    {"tag": "esm2_3b",   "repo": "facebook/esm2_t36_3B_UR50D",    "family": "ESM-2", "params_m": 2840.0, "label": "3B",   "bs": 8},
    {"tag": "esmc_6b",   "repo": "biohub/ESMC-6B",                "family": "ESM-C", "params_m": 6000.0, "label": "6B",   "bs": 4},
]

CANONICAL_AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(CANONICAL_AAS)}
DSSP8_STATES = ["H", "E", "T", "S", "G", "B", "I", "~"]
DSSP8_TO_IDX = {ch: i for i, ch in enumerate(DSSP8_STATES)}
DSSP8_TO_Q3 = {"H": 0, "G": 0, "I": 0, "E": 1, "B": 1, "T": 2, "S": 2, "~": 2}


def resolve_local_or_hub(repo_id: str) -> str:
    from huggingface_hub import snapshot_download
    try:
        p = snapshot_download(repo_id, local_files_only=True)
        has_tok = os.path.exists(os.path.join(p, "tokenizer.json")) or os.path.exists(os.path.join(p, "vocab.txt"))
        idx_file = os.path.join(p, "model.safetensors.index.json")
        if os.path.exists(idx_file):
            wmap = json.load(open(idx_file, "r", encoding="utf-8"))["weight_map"]
            has_weights = all(os.path.exists(os.path.join(p, wf)) for wf in set(wmap.values()))
        else:
            has_weights = bool(glob.glob(os.path.join(p, "*.safetensors")) or glob.glob(os.path.join(p, "*.bin")))
        if has_tok and has_weights:
            return p
    except Exception:
        pass
    return snapshot_download(repo_id, max_workers=8)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ===========================================================================
# PART 1: Qwen3 Foundation-Model Scaling (0.6B -> 32B)
# ===========================================================================

def prepare_qwen_token_masks(tokenizer, corpus_rows: list[dict], max_len: int = 1024) -> list[dict]:
    """Pre-tokenize all 250 math & science documents once and classify every target token."""
    prepared = []
    for row in corpus_rows:
        text = row["text"]
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len, add_special_tokens=True)
        ids = enc["input_ids"][0].tolist()
        if len(ids) < 8:
            continue
        # Target tokens are positions 1..L-1
        target_ids = ids[1:]
        tok_strs = [tokenizer.decode([tid], clean_up_tokenization_spaces=False) for tid in target_ids]
        cats = [classify_token_str(ts) for ts in tok_strs]

        # Identify tokens inside \boxed{...} for mathematical derivations
        boxed_mask = [False] * len(target_ids)
        if row["domain"] == "mathematics" and "\\boxed{" in text:
            # Locate character span of last \boxed{...} using offsets if fast tokenizer available
            enc_off = tokenizer(text, truncation=True, max_length=max_len, return_offsets_mapping=True)
            offsets = enc_off["offset_mapping"][1:]
            b_idx = text.rfind("\\boxed{")
            if b_idx != -1:
                depth = 0
                start_c = b_idx + 7
                end_c = len(text)
                for j in range(b_idx + 6, len(text)):
                    if text[j] == "{":
                        depth += 1
                    elif text[j] == "}":
                        depth -= 1
                        if depth == 0:
                            end_c = j
                            break
                for t_i, (cs, ce) in enumerate(offsets):
                    if ce > start_c and cs < end_c and ce > cs:
                        boxed_mask[t_i] = True

        prepared.append({
            "doc_id": row["doc_id"],
            "domain": row["domain"],
            "level": row.get("level", 0),
            "input_ids": ids,
            "categories": cats,
            "boxed_mask": boxed_mask,
        })
    return prepared


def evaluate_qwen_model(
    spec: dict,
    data_dir: str,
    ckpt_dir: str,
    n_math_eval: int = 100,
    n_rollouts: int = 8,
) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tag = spec["tag"]
    out_json = os.path.join(ckpt_dir, f"llm_{tag}.json")
    out_emb = os.path.join(ckpt_dir, f"llm_emb_{tag}.npz")
    if os.path.exists(out_json) and os.path.exists(out_emb):
        print(f"[LLM {spec['label']}] Loading cached results from {out_json}", flush=True)
        return json.load(open(out_json, "r", encoding="utf-8"))

    t_start = time.time()
    model_path = resolve_local_or_hub(spec["repo"])
    print(f"\n=== [LLM {spec['label']}] Loading {spec['repo']} from {model_path} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).eval()

    exact_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # ------------------------------------------------------------------
    # 1A. Syntactic vs. Semantic/Symbolic Token Log-Perplexity
    # ------------------------------------------------------------------
    corpus_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_nll_corpus.jsonl"))]
    prep_docs = prepare_qwen_token_masks(tokenizer, corpus_rows, max_len=1024)

    doc_stats = []
    tot_nll = {"total": 0.0, "syntactic": 0.0, "semantic": 0.0, "symbolic": 0.0, "scientific": 0.0, "boxed": 0.0}
    tot_cnt = {"total": 0, "syntactic": 0, "semantic": 0, "symbolic": 0, "scientific": 0, "boxed": 0}

    with torch.inference_mode():
        for doc in prep_docs:
            inp = torch.tensor([doc["input_ids"]], dtype=torch.long, device="cuda")
            logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            targets = inp[0, 1:]
            token_nlls = F.cross_entropy(logits, targets, reduction="none").cpu().numpy()

            cats = doc["categories"]
            bmask = doc["boxed_mask"]
            d_rec = {"domain": doc["domain"], "level": doc["level"]}

            syn_vals = [token_nlls[i] for i, c in enumerate(cats) if c == "syntactic"]
            sym_vals = [token_nlls[i] for i, c in enumerate(cats) if c == "symbolic"]
            sci_vals = [token_nlls[i] for i, c in enumerate(cats) if c == "scientific"]
            sem_vals = [token_nlls[i] for i, c in enumerate(cats) if c in ("symbolic", "scientific")]
            box_vals = [token_nlls[i] for i, bm in enumerate(bmask) if bm]

            d_rec["nll_total"] = float(np.mean(token_nlls))
            d_rec["nll_syntactic"] = float(np.mean(syn_vals)) if syn_vals else np.nan
            d_rec["nll_semantic"] = float(np.mean(sem_vals)) if sem_vals else np.nan
            d_rec["nll_symbolic"] = float(np.mean(sym_vals)) if sym_vals else np.nan
            d_rec["nll_scientific"] = float(np.mean(sci_vals)) if sci_vals else np.nan
            d_rec["nll_boxed"] = float(np.mean(box_vals)) if box_vals else np.nan
            doc_stats.append(d_rec)

            tot_nll["total"] += float(np.sum(token_nlls))
            tot_cnt["total"] += len(token_nlls)
            for k_name, vals in [
                ("syntactic", syn_vals),
                ("semantic", sem_vals),
                ("symbolic", sym_vals),
                ("scientific", sci_vals),
                ("boxed", box_vals),
            ]:
                tot_nll[k_name] += float(np.sum(vals))
                tot_cnt[k_name] += len(vals)

    nll_summary = {}
    for k_name in ["total", "syntactic", "semantic", "symbolic", "scientific", "boxed"]:
        valid_docs = [d[f"nll_{k_name}"] for d in doc_stats if not np.isnan(d[f"nll_{k_name}"])]
        doc_mean, ci_lo, ci_hi = bootstrap_mean_ci(valid_docs, n_boot=1000, seed=42)
        tok_mean = tot_nll[k_name] / max(tot_cnt[k_name], 1)
        nll_summary[k_name] = {
            "token_weighted_nll": float(tok_mean),
            "doc_mean_nll": doc_mean,
            "doc_ci95": [ci_lo, ci_hi],
            "token_count": int(tot_cnt[k_name]),
        }
    print(
        f"  [NLL] total={nll_summary['total']['token_weighted_nll']:.4f} | "
        f"syn={nll_summary['syntactic']['token_weighted_nll']:.4f} | "
        f"sem={nll_summary['semantic']['token_weighted_nll']:.4f} | "
        f"sym={nll_summary['symbolic']['token_weighted_nll']:.4f} | "
        f"boxed={nll_summary['boxed']['token_weighted_nll']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1B. Stratified MATH-500: B=1 Greedy vs. B=8 maj@8 vs. B=8 verified@8
    # ------------------------------------------------------------------
    math_all = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_math500_stratified.jsonl"))]
    # Stratified 20 per level = 100 problems
    per_lvl = n_math_eval // 5
    by_lvl = {lvl: [r for r in math_all if r["level"] == lvl][:per_lvl] for lvl in range(1, 6)}
    math_items = [r for lvl in range(1, 6) for r in by_lvl[lvl]]

    prompts_chat = []
    for item in math_items:
        user_msg = (
            "Solve the following mathematics problem concisely step by step. "
            "State your final answer inside \\boxed{}.\n\n"
            f"{item['problem']}"
        )
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompts_chat.append(rendered)

    gen_bs = spec["gen_bs"]
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    def _batched_generate(prompt_list: list[str], do_sample: bool, temp: float = 0.7, max_new: int = 512) -> list[str]:
        outputs_txt = []
        with torch.inference_mode():
            for i in range(0, len(prompt_list), gen_bs):
                batch_p = prompt_list[i : i + gen_bs]
                enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
                in_len = enc["input_ids"].shape[1]
                gen_kwargs = {
                    "max_new_tokens": max_new,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": eos_ids,
                    "do_sample": do_sample,
                    "use_cache": True,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temp
                    gen_kwargs["top_p"] = 0.95
                out_ids = model.generate(**enc, **gen_kwargs)
                gen_part = out_ids[:, in_len:]
                outputs_txt.extend(tokenizer.batch_decode(gen_part, skip_special_tokens=True))
        return outputs_txt

    # B = 1 greedy
    t_m0 = time.time()
    greedy_outs = _batched_generate(prompts_chat, do_sample=False, max_new=448)
    greedy_correct = []
    for item, out_txt in zip(math_items, greedy_outs):
        ans_pred = extract_boxed_answer(out_txt)
        greedy_correct.append(1.0 if verify_math_answer(ans_pred, item["answer"]) else 0.0)

    # B = 8 stochastic rollouts (expand prompt list -> run efficiently in roofline batches!)
    torch.manual_seed(1000)
    expanded_prompts = [p for p in prompts_chat for _ in range(n_rollouts)]
    sample_outs = _batched_generate(expanded_prompts, do_sample=True, temp=0.7, max_new=448)

    rollout_records = []
    for idx, item in enumerate(math_items):
        sub_outs = sample_outs[idx * n_rollouts : (idx + 1) * n_rollouts]
        extracted = [extract_boxed_answer(t) for t in sub_outs]
        normed = [normalize_math_latex(a) for a in extracted]
        verdicts = [1.0 if verify_math_answer(a, item["answer"]) else 0.0 for a in extracted]

        # Majority vote over non-empty normalized answers (unverified self-consistency)
        non_empty = [ (normed[j], extracted[j]) for j in range(n_rollouts) if normed[j] ]
        if non_empty:
            counts = collections.Counter(ne[0] for ne in non_empty)
            top_norm = counts.most_common(1)[0][0]
            rep_raw = next(ne[1] for ne in non_empty if ne[0] == top_norm)
            maj_ok = 1.0 if verify_math_answer(rep_raw, item["answer"]) else 0.0
        else:
            maj_ok = 0.0

        pass_k = {}
        for k_val in [1, 2, 4, 8]:
            if k_val <= n_rollouts:
                pass_k[str(k_val)] = 1.0 if any(verdicts[:k_val]) else 0.0

        rollout_records.append({
            "level": item["level"],
            "greedy": greedy_correct[idx],
            "sample_p1": float(np.mean(verdicts)),
            "maj8": maj_ok,
            "pass2": pass_k.get("2", 0.0),
            "pass4": pass_k.get("4", 0.0),
            "pass8": pass_k.get("8", 0.0),
        })

    def _summarize_subset(recs: list[dict]) -> dict:
        g_m, g_lo, g_hi = bootstrap_mean_ci([r["greedy"] for r in recs], seed=42)
        p1_m, p1_lo, p1_hi = bootstrap_mean_ci([r["sample_p1"] for r in recs], seed=43)
        m8_m, m8_lo, m8_hi = bootstrap_mean_ci([r["maj8"] for r in recs], seed=44)
        v8_m, v8_lo, v8_hi = bootstrap_mean_ci([r["pass8"] for r in recs], seed=45)
        v4_m, _, _ = bootstrap_mean_ci([r["pass4"] for r in recs], seed=46)
        v2_m, _, _ = bootstrap_mean_ci([r["pass2"] for r in recs], seed=47)
        # Theoretical independent B=8 prediction from sample_p1 vs. observed verified@8
        indep_p8 = 1.0 - (1.0 - p1_m) ** n_rollouts
        if 0.001 < p1_m < 0.995 and v8_m < 0.999:
            b_eff = math.log(max(1.0 - v8_m, 1e-6)) / math.log(max(1.0 - p1_m, 1e-6))
        else:
            b_eff = float("nan")
        return {
            "n": len(recs),
            "greedy_acc": g_m,
            "greedy_ci95": [g_lo, g_hi],
            "sample_pass1": p1_m,
            "sample_pass1_ci95": [p1_lo, p1_hi],
            "maj8_acc": m8_m,
            "maj8_ci95": [m8_lo, m8_hi],
            "verified_pass2": v2_m,
            "verified_pass4": v4_m,
            "verified_pass8": v8_m,
            "verified_pass8_ci95": [v8_lo, v8_hi],
            "indep_pred_pass8": float(indep_p8),
            "b_eff_8": float(b_eff) if not math.isnan(b_eff) else None,
        }

    math_summary = {
        "overall": _summarize_subset(rollout_records),
        "shallow_L1_L2": _summarize_subset([r for r in rollout_records if r["level"] in (1, 2)]),
        "medium_L3": _summarize_subset([r for r in rollout_records if r["level"] == 3]),
        "deep_L4_L5": _summarize_subset([r for r in rollout_records if r["level"] in (4, 5)]),
        "by_level": {str(lvl): _summarize_subset([r for r in rollout_records if r["level"] == lvl]) for lvl in range(1, 6)},
        "elapsed_sec": round(time.time() - t_m0, 2),
    }
    ov = math_summary["overall"]
    print(
        f"  [MATH-500] greedy={ov['greedy_acc']*100:.1f}% | p@1={ov['sample_pass1']*100:.1f}% | "
        f"maj@8={ov['maj8_acc']*100:.1f}% | verified@8={ov['verified_pass8']*100:.1f}% | "
        f"B_eff={ov['b_eff_8']} ({math_summary['elapsed_sec']:.1f}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1C. Balanced Two-Stage Constitutive Physical Reasoning (240 strata)
    # ------------------------------------------------------------------
    rel_all = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_constitutive_physics.jsonl"))]
    seen_strata = set()
    rel_240 = []
    for r in rel_all:
        st_key = (r["law_id"], r["numeric_direction"], r["answer_order"])
        if st_key not in seen_strata:
            seen_strata.add(st_key)
            rel_240.append(r)

    rel_prompts = []
    for r in rel_240:
        try:
            rp = tokenizer.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rp = tokenizer.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        rel_prompts.append(rp)

    rel_outs = _batched_generate(rel_prompts, do_sample=False, max_new=6)
    rel_hits = []
    rel_direct_hits = []
    rel_inverse_hits = []
    by_case_order = {}
    for r, out_txt in zip(rel_240, rel_outs):
        clean_w = out_txt.strip().lower()
        pred_opt = None
        for opt in ["unchanged", "higher", "lower"]:
            if clean_w.startswith(opt) or f" {opt}" in f" {clean_w}":
                pred_opt = opt
                break
        ok = 1.0 if pred_opt == r["expected_answer"] else 0.0
        rel_hits.append(ok)
        if r["relation"] == "direct":
            rel_direct_hits.append(ok)
        else:
            rel_inverse_hits.append(ok)
        by_case_order.setdefault((r["law_id"], r["numeric_direction"]), {})[r["answer_order"]] = pred_opt

    order_consistent = [
        1.0 if len(v) == 2 and len(set(v.values())) == 1 and None not in v.values() else 0.0
        for v in by_case_order.values()
    ]
    rc_m, rc_lo, rc_hi = bootstrap_mean_ci(rel_hits, seed=42)
    constitutive_summary = {
        "n": len(rel_240),
        "chance": 1.0 / 3.0,
        "accuracy": rc_m,
        "ci95": [rc_lo, rc_hi],
        "direct_acc": float(np.mean(rel_direct_hits)) if rel_direct_hits else 0.0,
        "inverse_acc": float(np.mean(rel_inverse_hits)) if rel_inverse_hits else 0.0,
        "order_consistency": float(np.mean(order_consistent)),
    }
    print(
        f"  [Physics Constitutive] acc={rc_m*100:.1f}% (chance=33.3%) | "
        f"direct={constitutive_summary['direct_acc']*100:.1f}% | "
        f"inverse={constitutive_summary['inverse_acc']*100:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1D. Extract Frozen Biological Function Prose Embeddings (860 PDB proteins)
    # ------------------------------------------------------------------
    pdb_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_pdb_30dedup_rcsb.jsonl"))]
    n_layers = model.config.num_hidden_layers
    layer_indices = sorted({
        max(1, int(round(frac * n_layers))) for frac in [0.25, 0.50, 0.75, 1.00]
    })
    emb_by_layer = {li: [] for li in layer_indices}

    tokenizer.padding_side = "right"
    emb_bs = 32
    with torch.inference_mode():
        for i in range(0, len(pdb_rows), emb_bs):
            texts = [r["bio_text"] for r in pdb_rows[i : i + emb_bs]]
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
            mask = enc["attention_mask"].unsqueeze(-1).float()
            out = model(**enc, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            for li in layer_indices:
                h = F.layer_norm(hs[li].float(), (hs[li].shape[-1],))
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                emb_by_layer[li].append(pooled.cpu().numpy().astype(np.float32))

    np.savez_compressed(
        out_emb,
        pdb_ids=np.array([r["pdb_id"] for r in pdb_rows]),
        splits=np.array([r["split"] for r in pdb_rows]),
        layer_indices=np.array(layer_indices, dtype=np.int32),
        **{f"layer_{li}": np.concatenate(emb_by_layer[li], axis=0) for li in layer_indices},
    )

    result = {
        "tag": tag,
        "repo": spec["repo"],
        "label": spec["label"],
        "params_m": round(exact_params_m, 2),
        "n_layers": int(n_layers),
        "hidden_size": int(model.config.hidden_size),
        "nll": nll_summary,
        "math500": math_summary,
        "constitutive_physics": constitutive_summary,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    del model
    free_gpu()
    return result


# ===========================================================================
# PART 2: Protein Foundation-Model Scaling (8M -> 6B)
# ===========================================================================

def _aa_composition_features(sequences: list[str]) -> np.ndarray:
    """20-dim canonical amino-acid frequencies + log-length control."""
    feats = np.zeros((len(sequences), 21), dtype=np.float32)
    for i, seq in enumerate(sequences):
        L = max(len(seq), 1)
        for ch in seq:
            idx = AA_TO_IDX.get(ch)
            if idx is not None:
                feats[i, idx] += 1.0 / L
        feats[i, 20] = math.log(L / 100.0)
    return feats


def evaluate_plm_model(spec: dict, data_dir: str, ckpt_dir: str) -> dict:
    from sklearn.linear_model import LogisticRegression, RidgeClassifierCV, RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tag = spec["tag"]
    out_json = os.path.join(ckpt_dir, f"plm_{tag}.json")
    out_emb = os.path.join(ckpt_dir, f"plm_emb_{tag}.npz")
    if os.path.exists(out_json) and os.path.exists(out_emb):
        print(f"[PLM {spec['label']}] Loading cached results from {out_json}", flush=True)
        return json.load(open(out_json, "r", encoding="utf-8"))

    t_start = time.time()
    model_path = resolve_local_or_hub(spec["repo"])
    print(f"\n=== [PLM {spec['label']} ({spec['family']})] Loading {spec['repo']} from {model_path} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda").eval()

    exact_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    n_layers = getattr(model.config, "num_hidden_layers", None) or getattr(model.config, "n_layers", 30)

    # Exact token IDs of the 20 canonical amino acids for strictly commensurate 20-AA entropy
    aa20_token_ids = []
    for aa in CANONICAL_AAS:
        tid = tokenizer.convert_tokens_to_ids(aa)
        assert tid is not None and tid != tokenizer.unk_token_id, f"Missing AA token {aa} in {spec['repo']}"
        aa20_token_ids.append(int(tid))
    aa20_tensor = torch.tensor(aa20_token_ids, dtype=torch.long, device="cuda")
    mask_id = int(tokenizer.mask_token_id)

    pdb_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_pdb_30dedup_rcsb.jsonl"))]
    train_idx = [i for i, r in enumerate(pdb_rows) if r["split"] == "train"]
    test_idx = [i for i, r in enumerate(pdb_rows) if r["split"] == "test"]

    # ------------------------------------------------------------------
    # 2A. Held-Out Masked Sequence Pseudo-Log-Perplexity (20-AA normalized)
    # ------------------------------------------------------------------
    test_nlls = []
    tot_masked_nll = 0.0
    tot_masked_cnt = 0

    with torch.inference_mode():
        for i in test_idx:
            row = pdb_rows[i]
            seq = row["sequence"]
            enc = tokenizer(seq, return_tensors="pt", add_special_tokens=True).to("cuda")
            ids = enc["input_ids"][0]
            # Locate residue positions (exclude BOS/EOS)
            L = len(seq)
            res_pos = torch.arange(1, 1 + L, device="cuda")
            # Cross-process deterministic 15% residue mask seeded by CRC32 of PDB ID
            rng_p = np.random.default_rng(zlib.crc32(row["pdb_id"].encode("utf-8")))
            n_mask = max(4, int(round(0.15 * L)))
            chosen_rel = np.sort(rng_p.choice(L, size=n_mask, replace=False))
            masked_inp = ids.clone().unsqueeze(0)
            chosen_pos = res_pos[chosen_rel]
            masked_inp[0, chosen_pos] = mask_id

            logits = model(input_ids=masked_inp).logits[0, chosen_pos, :].float()
            logits_aa20 = logits[:, aa20_tensor]
            log_probs_aa20 = F.log_softmax(logits_aa20, dim=-1)
            gold_aa20 = torch.tensor([AA_TO_IDX[seq[p]] for p in chosen_rel], dtype=torch.long, device="cuda")
            nll_vec = -log_probs_aa20[torch.arange(len(chosen_rel), device="cuda"), gold_aa20]
            p_nll = float(nll_vec.mean().item())
            test_nlls.append(p_nll)
            tot_masked_nll += float(nll_vec.sum().item())
            tot_masked_cnt += len(chosen_rel)

    seq_nll_mean, seq_ci_lo, seq_ci_hi = bootstrap_mean_ci(test_nlls, seed=42)
    seq_nll_tok = tot_masked_nll / max(tot_masked_cnt, 1)

    # ------------------------------------------------------------------
    # 2B. Extract Frozen Protein Representations & Per-Residue Probes
    # ------------------------------------------------------------------
    layer_indices = sorted({
        max(1, int(round(frac * n_layers))) for frac in [0.25, 0.50, 0.75, 1.00]
    })
    emb_by_layer = {li: [] for li in layer_indices}
    final_res_train_X, final_res_train_y8, final_res_train_y3 = [], [], []
    final_res_test_X, final_res_test_y8, final_res_test_y3 = [], [], []

    bs = spec["bs"]
    rng_res = np.random.default_rng(42)
    with torch.inference_mode():
        for start in range(0, len(pdb_rows), bs):
            batch_rows = pdb_rows[start : start + bs]
            seqs = [r["sequence"] for r in batch_rows]
            enc = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
            out = model(**enc, output_hidden_states=True)
            hs = out.hidden_states
            for b_i, r in enumerate(batch_rows):
                L = len(r["sequence"])
                for li in layer_indices:
                    res_raw = hs[li][b_i, 1 : 1 + L, :].float()
                    res_h = F.layer_norm(res_raw, (res_raw.shape[-1],))
                    emb_by_layer[li].append(res_h.mean(dim=0).cpu().numpy().astype(np.float32))
                # Subsample up to 40 residues per train protein & all residues for test proteins for Q8/Q3 linear probe
                res_last_raw = hs[layer_indices[-1]][b_i, 1 : 1 + L, :].float()
                res_last = F.layer_norm(res_last_raw, (res_last_raw.shape[-1],)).cpu().numpy().astype(np.float32)
                ss_str = r["dssp8"][:L]
                y8 = np.array([DSSP8_TO_IDX.get(c, 7) for c in ss_str], dtype=np.int64)
                y3 = np.array([DSSP8_TO_Q3.get(c, 2) for c in ss_str], dtype=np.int64)
                if r["split"] == "train":
                    take = rng_res.choice(L, size=min(40, L), replace=False)
                    final_res_train_X.append(res_last[take])
                    final_res_train_y8.append(y8[take])
                    final_res_train_y3.append(y3[take])
                else:
                    final_res_test_X.append(res_last)
                    final_res_test_y8.append(y8)
                    final_res_test_y3.append(y3)

    layer_arrays = {li: np.stack(emb_by_layer[li], axis=0) for li in layer_indices}
    np.savez_compressed(
        out_emb,
        pdb_ids=np.array([r["pdb_id"] for r in pdb_rows]),
        splits=np.array([r["split"] for r in pdb_rows]),
        layer_indices=np.array(layer_indices, dtype=np.int32),
        **{f"layer_{li}": layer_arrays[li] for li in layer_indices},
    )

    # Select best normalized layer strictly via internal CV on TRAIN split (zero test peeking!)
    alphas = np.logspace(-2, 5, 25)
    y_ah_tr = np.array([pdb_rows[i]["AH"] for i in train_idx])
    y_bs_tr = np.array([pdb_rows[i]["BS"] for i in train_idx])
    best_li = layer_indices[-1]
    best_cv = -1e9
    for li in layer_indices:
        X_tr_l = StandardScaler().fit_transform(layer_arrays[li][train_idx])
        rcv_a = RidgeCV(alphas=alphas, store_cv_results=True).fit(X_tr_l, y_ah_tr)
        rcv_b = RidgeCV(alphas=alphas, store_cv_results=True).fit(X_tr_l, y_bs_tr)
        score_l = -0.5 * (float(np.min(np.mean(rcv_a.cv_results_, axis=0))) + float(np.min(np.mean(rcv_b.cv_results_, axis=0))))
        if score_l > best_cv:
            best_cv = score_l
            best_li = li

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(layer_arrays[best_li][train_idx])
    X_te = scaler.transform(layer_arrays[best_li][test_idx])

    pdb_probes = {}
    rng_boot = np.random.default_rng(42)
    for target in ["AH", "BS", "T", "UNSTRUCTURED"]:
        y_tr = np.array([pdb_rows[i][target] for i in train_idx], dtype=np.float64)
        y_te = np.array([pdb_rows[i][target] for i in test_idx], dtype=np.float64)
        reg = RidgeCV(alphas=alphas).fit(X_tr, y_tr)
        pred_te = reg.predict(X_te)
        r2_obs = float(r2_score(y_te, pred_te))
        boot_r2 = []
        for _ in range(1000):
            b_idx = rng_boot.integers(0, len(y_te), size=len(y_te))
            boot_r2.append(float(r2_score(y_te[b_idx], pred_te[b_idx])))
        pdb_probes[target] = {
            "r2": r2_obs,
            "ci95": [float(np.percentile(boot_r2, 2.5)), float(np.percentile(boot_r2, 97.5))],
        }

    # Nuisance length probe (normalized log-length)
    len_tr = np.log(np.array([pdb_rows[i]["length"] for i in train_idx], dtype=np.float64))
    len_te = np.log(np.array([pdb_rows[i]["length"] for i in test_idx], dtype=np.float64))
    len_pred = RidgeCV(alphas=alphas).fit(X_tr, len_tr).predict(X_te)
    pdb_probes["log_length_nuisance_r2"] = float(r2_score(len_te, len_pred))

    # 4-way crystallographic fold classification (exact chance = 25.0%)
    fc_map = {"all_alpha": 0, "all_beta": 1, "alpha_beta": 2, "coil_mixed": 3}
    y_fc_tr = np.array([fc_map[pdb_rows[i]["fold_class"]] for i in train_idx])
    y_fc_te = np.array([fc_map[pdb_rows[i]["fold_class"]] for i in test_idx])
    clf_fc = RidgeClassifierCV(alphas=alphas).fit(X_tr, y_fc_tr)
    fc_hits = (clf_fc.predict(X_te) == y_fc_te).astype(np.float64)
    fc_acc, fc_lo, fc_hi = bootstrap_mean_ci(fc_hits, seed=42)
    pdb_probes["fold_4way_acc"] = {"acc": fc_acc, "ci95": [fc_lo, fc_hi], "chance": 0.25}

    # Per-residue crystallographic Q3 and Q8 linear probes (<30% identity test residues)
    X_res_tr = np.concatenate(final_res_train_X, axis=0)
    y8_tr = np.concatenate(final_res_train_y8, axis=0)
    y3_tr = np.concatenate(final_res_train_y3, axis=0)
    X_res_te = np.concatenate(final_res_test_X, axis=0)
    y8_te = np.concatenate(final_res_test_y8, axis=0)
    y3_te = np.concatenate(final_res_test_y3, axis=0)

    res_scaler = StandardScaler()
    X_res_tr_s = res_scaler.fit_transform(X_res_tr)
    X_res_te_s = res_scaler.transform(X_res_te)

    clf_q3 = RidgeClassifierCV(alphas=[1.0, 10.0, 100.0, 1000.0]).fit(X_res_tr_s, y3_tr)
    clf_q8 = RidgeClassifierCV(alphas=[1.0, 10.0, 100.0, 1000.0]).fit(X_res_tr_s, y8_tr)
    q3_acc = float(np.mean(clf_q3.predict(X_res_te_s) == y3_te))
    q8_acc = float(np.mean(clf_q8.predict(X_res_te_s) == y8_te))
    q3_maj = float(np.max(np.bincount(y3_te)) / len(y3_te))
    q8_maj = float(np.max(np.bincount(y8_te)) / len(y8_te))
    pdb_probes["residue_q3"] = {"acc": q3_acc, "majority_chance": q3_maj, "n_test_residues": int(len(y3_te))}
    pdb_probes["residue_q8"] = {"acc": q8_acc, "majority_chance": q8_maj, "n_test_residues": int(len(y8_te))}

    # ------------------------------------------------------------------
    # 2C. Experimental SilkomeDB Wet-Lab Biomaterials (Genus-Grouped 5-Fold CV)
    # ------------------------------------------------------------------
    silk_rows = [json.loads(line) for line in open(os.path.join(data_dir, "silkome_multimodal.jsonl"))]
    silk_embs = []
    with torch.inference_mode():
        for i in range(0, len(silk_rows), bs):
            seqs = [r["sequence"][:1022] for r in silk_rows[i : i + bs]]
            enc = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            out = model(**enc, output_hidden_states=True)
            hs = out.hidden_states[best_li].float()
            for b_i, s_str in enumerate(seqs):
                L = min(len(s_str), 1022)
                s_raw = hs[b_i, 1 : 1 + L, :]
                s_norm = F.layer_norm(s_raw, (s_raw.shape[-1],))
                silk_embs.append(s_norm.mean(dim=0).cpu().numpy().astype(np.float32))
    X_silk = np.stack(silk_embs, axis=0)
    genera = np.array([r["genus"] for r in silk_rows])
    gkf = GroupKFold(n_splits=5)

    silk_probes = {}
    for prop in ["cryst", "birefri", "youngs_modulus", "strain_at_break", "toughness"]:
        y_s = np.array([float(r[prop]) for r in silk_rows], dtype=np.float64)
        oof_pred = np.zeros_like(y_s)
        for tr_i, te_i in gkf.split(X_silk, y_s, groups=genera):
            sc = StandardScaler()
            X_s_tr = sc.fit_transform(X_silk[tr_i])
            X_s_te = sc.transform(X_silk[te_i])
            oof_pred[te_i] = RidgeCV(alphas=np.logspace(-1, 6, 25)).fit(X_s_tr, y_s[tr_i]).predict(X_s_te)
        silk_probes[prop] = float(r2_score(y_s, oof_pred))

    mean_pdb_r2 = float(np.mean([pdb_probes[k]["r2"] for k in ["AH", "BS", "T", "UNSTRUCTURED"]]))
    print(
        f"  [PLM {spec['label']}] seq_NLL={seq_nll_tok:.4f} | PDB mean R2={mean_pdb_r2:.3f} "
        f"(AH={pdb_probes['AH']['r2']:.3f}, BS={pdb_probes['BS']['r2']:.3f}) | "
        f"Q3={q3_acc*100:.1f}% Q8={q8_acc*100:.1f}% | Fold4={fc_acc*100:.1f}%",
        flush=True,
    )

    result = {
        "tag": tag,
        "repo": spec["repo"],
        "family": spec["family"],
        "label": spec["label"],
        "params_m": round(exact_params_m, 2),
        "n_layers": int(n_layers),
        "best_train_layer": int(best_li),
        "masked_seq_nll": {
            "token_weighted_nll": float(seq_nll_tok),
            "protein_mean_nll": seq_nll_mean,
            "protein_ci95": [seq_ci_lo, seq_ci_hi],
        },
        "pdb_probes": pdb_probes,
        "silkome_genus_cv_r2": silk_probes,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    del model
    free_gpu()
    return result


# ===========================================================================
# PART 3: Baselines & Full 8 x 6 Cross-Modal Scale Matrix + Multimodal Bridge
# ===========================================================================

def compute_non_neural_baselines(data_dir: str) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import RidgeClassifierCV, RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    pdb_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_pdb_30dedup_rcsb.jsonl"))]
    train_idx = [i for i, r in enumerate(pdb_rows) if r["split"] == "train"]
    test_idx = [i for i, r in enumerate(pdb_rows) if r["split"] == "test"]

    seqs = [r["sequence"] for r in pdb_rows]
    X_aac = _aa_composition_features(seqs)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_aac[train_idx])
    X_te = sc.transform(X_aac[test_idx])

    alphas = np.logspace(-2, 5, 25)
    aac_pdb = {}
    for target in ["AH", "BS", "T", "UNSTRUCTURED"]:
        y_tr = np.array([pdb_rows[i][target] for i in train_idx])
        y_te = np.array([pdb_rows[i][target] for i in test_idx])
        aac_pdb[target] = float(r2_score(y_te, RidgeCV(alphas=alphas).fit(X_tr, y_tr).predict(X_te)))

    fc_map = {"all_alpha": 0, "all_beta": 1, "alpha_beta": 2, "coil_mixed": 3}
    y_fc_tr = np.array([fc_map[pdb_rows[i]["fold_class"]] for i in train_idx])
    y_fc_te = np.array([fc_map[pdb_rows[i]["fold_class"]] for i in test_idx])
    aac_pdb["fold_4way_acc"] = float(np.mean(RidgeClassifierCV(alphas=alphas).fit(X_tr, y_fc_tr).predict(X_te) == y_fc_te))

    # Empirical unigram 20-AA Shannon entropy H_unigram on train -> evaluated on test
    aa_counts = np.zeros(20, dtype=np.float64)
    for i in train_idx:
        for ch in pdb_rows[i]["sequence"]:
            aa_counts[AA_TO_IDX[ch]] += 1.0
    aa_probs = aa_counts / np.sum(aa_counts)
    unigram_nll = 0.0
    unigram_cnt = 0
    for i in test_idx:
        for ch in pdb_rows[i]["sequence"]:
            unigram_nll -= math.log(aa_probs[AA_TO_IDX[ch]])
            unigram_cnt += 1
    aac_pdb["unigram_20aa_nll"] = float(unigram_nll / unigram_cnt)

    # Single-residue 20-AA identity baseline for Q3 / Q8
    X_1aa_tr, y3_tr, y8_tr = [], [], []
    X_1aa_te, y3_te, y8_te = [], [], []
    eye20 = np.eye(20, dtype=np.float32)
    for i in train_idx:
        s = pdb_rows[i]["sequence"]
        ss = pdb_rows[i]["dssp8"][:len(s)]
        X_1aa_tr.append(eye20[[AA_TO_IDX[c] for c in s]])
        y3_tr.append([DSSP8_TO_Q3.get(c, 2) for c in ss])
        y8_tr.append([DSSP8_TO_IDX.get(c, 7) for c in ss])
    for i in test_idx:
        s = pdb_rows[i]["sequence"]
        ss = pdb_rows[i]["dssp8"][:len(s)]
        X_1aa_te.append(eye20[[AA_TO_IDX[c] for c in s]])
        y3_te.append([DSSP8_TO_Q3.get(c, 2) for c in ss])
        y8_te.append([DSSP8_TO_IDX.get(c, 7) for c in ss])
    X1_tr = np.concatenate(X_1aa_tr, axis=0)
    X1_te = np.concatenate(X_1aa_te, axis=0)
    aac_pdb["single_aa_q3"] = float(np.mean(RidgeClassifierCV(alphas=[1.0, 10.0]).fit(X1_tr, np.concatenate(y3_tr)).predict(X1_te) == np.concatenate(y3_te)))
    aac_pdb["single_aa_q8"] = float(np.mean(RidgeClassifierCV(alphas=[1.0, 10.0]).fit(X1_tr, np.concatenate(y8_tr)).predict(X1_te) == np.concatenate(y8_te)))

    # Scrubbed RCSB text TF-IDF probe -> quantifies intrinsic biological-function/fold correlation
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X_txt_tr = vec.fit_transform([pdb_rows[i]["bio_text"] for i in train_idx]).toarray()
    X_txt_te = vec.transform([pdb_rows[i]["bio_text"] for i in test_idx]).toarray()
    tfidf_pdb = {}
    for target in ["AH", "BS", "T", "UNSTRUCTURED"]:
        y_tr = np.array([pdb_rows[i][target] for i in train_idx])
        y_te = np.array([pdb_rows[i][target] for i in test_idx])
        tfidf_pdb[target] = float(r2_score(y_te, RidgeCV(alphas=alphas).fit(X_txt_tr, y_tr).predict(X_txt_te)))
    tfidf_pdb["fold_4way_acc"] = float(np.mean(RidgeClassifierCV(alphas=alphas).fit(X_txt_tr, y_fc_tr).predict(X_txt_te) == y_fc_te))

    # SilkomeDB AAC baseline
    silk_rows = [json.loads(line) for line in open(os.path.join(data_dir, "silkome_multimodal.jsonl"))]
    X_s_aac = _aa_composition_features([r["sequence"] for r in silk_rows])
    genera = np.array([r["genus"] for r in silk_rows])
    gkf = GroupKFold(n_splits=5)
    aac_silk = {}
    for prop in ["cryst", "birefri", "youngs_modulus", "strain_at_break", "toughness"]:
        y_s = np.array([float(r[prop]) for r in silk_rows])
        oof = np.zeros_like(y_s)
        for tr_i, te_i in gkf.split(X_s_aac, y_s, groups=genera):
            s_sc = StandardScaler()
            oof[te_i] = RidgeCV(alphas=np.logspace(-1, 5, 20)).fit(s_sc.fit_transform(X_s_aac[tr_i]), y_s[tr_i]).predict(s_sc.transform(X_s_aac[te_i]))
        aac_silk[prop] = float(r2_score(y_s, oof))

    return {
        "aac_pdb": aac_pdb,
        "tfidf_scrubbed_text_pdb": tfidf_pdb,
        "aac_silkome": aac_silk,
    }


def _fit_contrastive_bridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    proj_dim: int = 128,
    epochs: int = 250,
    seed: int = 42,
) -> dict:
    """
    Lightweight symmetric InfoNCE linear projection fit strictly on <30%-identity TRAIN split
    using ONLY paired (sequence, biological-prose) embeddings (zero structural labels!).
    """
    torch.manual_seed(seed)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device="cuda")
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32, device="cuda")
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device="cuda")
    Y_te_t = torch.tensor(Y_te, dtype=torch.float32, device="cuda")

    # Standardize using train statistics only
    xm, xs = X_tr_t.mean(0, keepdim=True), X_tr_t.std(0, keepdim=True).clamp(min=1e-6)
    ym, ys = Y_tr_t.mean(0, keepdim=True), Y_tr_t.std(0, keepdim=True).clamp(min=1e-6)
    X_tr_n = (X_tr_t - xm) / xs
    Y_tr_n = (Y_tr_t - ym) / ys
    X_te_n = (X_te_t - xm) / xs
    Y_te_n = (Y_te_t - ym) / ys

    px = nn.Linear(X_tr.shape[1], proj_dim, bias=False).to("cuda")
    py = nn.Linear(Y_tr.shape[1], proj_dim, bias=False).to("cuda")
    log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device="cuda"))
    opt = torch.optim.AdamW([
        {"params": list(px.parameters()) + list(py.parameters()), "weight_decay": 0.05},
        {"params": [log_temp], "weight_decay": 0.0},
    ], lr=1.5e-3)

    labels = torch.arange(X_tr.shape[0], device="cuda")
    for _ in range(epochs):
        opt.zero_grad()
        zx = F.normalize(px(X_tr_n), dim=-1)
        zy = F.normalize(py(Y_tr_n), dim=-1)
        scale = log_temp.exp().clamp(max=50.0)
        logits = scale * (zx @ zy.T)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss.backward()
        opt.step()

    with torch.inference_mode():
        zx_te = F.normalize(px(X_te_n), dim=-1).cpu().numpy()
        zy_te = F.normalize(py(Y_te_n), dim=-1).cpu().numpy()

    sim = zx_te @ zy_te.T
    n_te = sim.shape[0]

    def _recall_at_k(S: np.ndarray, k: int) -> float:
        ranks = np.argsort(-S, axis=1)[:, :k]
        hits = [1.0 if i in ranks[i] else 0.0 for i in range(S.shape[0])]
        return float(np.mean(hits))

    r1_s2t = _recall_at_k(sim, 1)
    r1_t2s = _recall_at_k(sim.T, 1)
    r10_s2t = _recall_at_k(sim, 10)
    r10_t2s = _recall_at_k(sim.T, 10)
    perm_stats = permutation_alignment_test(zx_te, zy_te, k=10, n_perm=1000, seed=seed)
    return {
        "recall_at_1": 0.5 * (r1_s2t + r1_t2s),
        "recall_at_10": 0.5 * (r10_s2t + r10_t2s),
        "recall_at_10_chance": 10.0 / n_te,
        "aligned_alignment": perm_stats,
    }


def evaluate_cross_modal_scale_matrix(data_dir: str, ckpt_dir: str) -> dict:
    pdb_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_pdb_30dedup_rcsb.jsonl"))]
    splits = np.array([r["split"] for r in pdb_rows])
    tr_mask = splits == "train"
    te_mask = splits == "test"
    n_te = int(np.sum(te_mask))

    plm_embs = {}
    for p in PLM_LADDER:
        npz = np.load(os.path.join(ckpt_dir, f"plm_emb_{p['tag']}.npz"))
        l_ids = [int(x) for x in npz["layer_indices"]]
        plm_embs[p["tag"]] = {li: npz[f"layer_{li}"] for li in l_ids}

    llm_embs = {}
    for q in QWEN3_LADDER:
        npz = np.load(os.path.join(ckpt_dir, f"llm_emb_{q['tag']}.npz"))
        l_ids = [int(x) for x in npz["layer_indices"]]
        llm_embs[q["tag"]] = {li: npz[f"layer_{li}"] for li in l_ids}

    grid = {}
    print("\n=== Computing 8 x 6 Cross-Modal Alignment Matrix (1,000-perm nulls, <30% seq-id test) ===", flush=True)
    for p in PLM_LADDER:
        p_tag = p["tag"]
        grid[p_tag] = {}
        for q in QWEN3_LADDER:
            q_tag = q["tag"]
            # Select optimal layer pair strictly on TRAIN split using Unbiased CKA (zero test peeking!)
            best_pair = None
            best_tr_cka = -1e9
            for pli, Xp_all in plm_embs[p_tag].items():
                for qli, Yq_all in llm_embs[q_tag].items():
                    tr_c = unbiased_linear_cka(Xp_all[tr_mask], Yq_all[tr_mask])
                    if tr_c > best_tr_cka:
                        best_tr_cka = tr_c
                        best_pair = (pli, qli)

            pli, qli = best_pair
            Xp_tr, Xp_te = plm_embs[p_tag][pli][tr_mask], plm_embs[p_tag][pli][te_mask]
            Yq_tr, Yq_te = llm_embs[q_tag][qli][tr_mask], llm_embs[q_tag][qli][te_mask]

            raw_stats = permutation_alignment_test(Xp_te, Yq_te, k=10, n_perm=1000, seed=42)
            bridge_stats = _fit_contrastive_bridge(Xp_tr, Yq_tr, Xp_te, Yq_te, proj_dim=128, epochs=250, seed=42)

            grid[p_tag][q_tag] = {
                "plm_label": p["label"],
                "plm_params_m": p["params_m"],
                "llm_label": q["label"],
                "llm_params_m": q["params_m"],
                "selected_train_layers": {"plm_layer": int(pli), "llm_layer": int(qli), "train_cka": float(best_tr_cka)},
                "unaligned_zero_shot": raw_stats,
                "multimodal_bridge": bridge_stats,
            }
            print(
                f"  [{p['label']:>4s} x {q['label']:>4s}] "
                f"Unaligned CKA={raw_stats['unbiased_cka']:.4f} (null95={raw_stats['cka_null_p95']:.4f}, p={raw_stats['cka_p_value']:.4f}) | "
                f"mKNN={raw_stats['mutual_knn']*100:.2f}% (chance={raw_stats['mknn_chance']*100:.2f}%) | "
                f"Aligned CKA={bridge_stats['aligned_alignment']['unbiased_cka']:.4f}, R@10={bridge_stats['recall_at_10']*100:.1f}%",
                flush=True,
            )

    # Control baselines against largest LLM (Qwen3-32B) on the exact same <30%-identity split:
    q_top = QWEN3_LADDER[-1]["tag"]
    best_q_layer = grid[PLM_LADDER[-1]["tag"]][q_top]["selected_train_layers"]["llm_layer"]
    Y_top_tr = llm_embs[q_top][best_q_layer][tr_mask]
    Y_top_te = llm_embs[q_top][best_q_layer][te_mask]

    # 1. Sequence-length nuisance baseline
    X_len = np.array([[math.log(r["length"])] for r in pdb_rows], dtype=np.float32)
    len_raw = permutation_alignment_test(X_len[te_mask], Y_top_te, k=10, n_perm=1000, seed=42)
    # 1D nearest-neighbor retrieval on predicted length
    from sklearn.linear_model import RidgeCV
    len_pred_from_txt = RidgeCV(alphas=np.logspace(-2, 4, 20)).fit(Y_top_tr, X_len[tr_mask, 0]).predict(Y_top_te)
    dist_len = np.abs(X_len[te_mask, 0][:, None] - len_pred_from_txt[None, :])
    len_r10 = float(np.mean([1.0 if i in np.argsort(dist_len[i])[:10] else 0.0 for i in range(n_te)]))

    # 2. 20-dim Amino-Acid Composition (AAC) baseline
    X_aac = _aa_composition_features([r["sequence"] for r in pdb_rows])
    aac_raw = permutation_alignment_test(X_aac[te_mask], Y_top_te, k=10, n_perm=1000, seed=42)
    aac_bridge = _fit_contrastive_bridge(X_aac[tr_mask], Y_top_tr, X_aac[te_mask], Y_top_te, proj_dim=32, epochs=250, seed=42)

    # 3. Crystallographic Scalar Secondary-Structure Oracle (AH, BS, T, UNSTRUCTURED)
    X_ss4 = np.array([[r["AH"], r["BS"], r["T"], r["UNSTRUCTURED"]] for r in pdb_rows], dtype=np.float32)
    ss4_raw = permutation_alignment_test(X_ss4[te_mask], Y_top_te, k=10, n_perm=1000, seed=42)
    ss4_bridge = _fit_contrastive_bridge(X_ss4[tr_mask], Y_top_tr, X_ss4[te_mask], Y_top_te, proj_dim=16, epochs=250, seed=42)

    return {
        "n_train": int(np.sum(tr_mask)),
        "n_test": n_te,
        "grid": grid,
        "controls_vs_qwen3_32b": {
            "random_chance_recall_at_10": 10.0 / n_te,
            "sequence_length_1d": {"unaligned": len_raw, "recall_at_10": len_r10},
            "amino_acid_composition_21d": {"unaligned": aac_raw, "bridge": aac_bridge},
            "crystallographic_ss_scalars_oracle_4d": {"unaligned": ss4_raw, "bridge": ss4_bridge},
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--n-math", type=int, default=60)
    parser.add_argument("--n-rollouts", type=int, default=8)
    args = parser.parse_args()

    ckpt_dir = os.path.join(args.results_dir, "scaling_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    t0 = time.time()
    baselines = compute_non_neural_baselines(args.data_dir)

    plm_results = []
    for p_spec in PLM_LADDER:
        plm_results.append(evaluate_plm_model(p_spec, args.data_dir, ckpt_dir))

    llm_results = []
    for q_spec in QWEN3_LADDER:
        llm_results.append(
            evaluate_qwen_model(
                q_spec,
                args.data_dir,
                ckpt_dir,
                n_math_eval=args.n_math,
                n_rollouts=args.n_rollouts,
            )
        )

    cross_modal = evaluate_cross_modal_scale_matrix(args.data_dir, ckpt_dir)

    summary = {
        "metadata": {
            "experiment": "Foundation-Model Scaling Across Language, Mathematics, Physics, and Structural Biology",
            "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "total_wall_time_sec": round(time.time() - t0, 2),
        },
        "baselines": baselines,
        "llm_ladder": llm_results,
        "plm_ladder": plm_results,
        "cross_modal_matrix": cross_modal,
    }
    out_file = os.path.join(args.results_dir, "foundation_scaling_results.json")
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nALL DONE! Saved complete results to {out_file} in {summary['metadata']['total_wall_time_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
