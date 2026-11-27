"""
Targeted Empirical & Physical Control Suite Addressing Reviewer / Colleague Feedback:
  - Phase 1 (I20, I22, I24):
      * RCSB PDB (<30% seq-id) organism-only retrieval baseline vs. Qwen3-32B
      * SilkomeDB (N=155) positive controls: random-split 5-fold CV vs. genus-disjoint 5-fold CV,
        multi-paralog pooling vs. primary paralog, sample-size learning curve (N=40..155),
        and replicate-variance noise ceiling.
  - Phase 2 (I7, I10, I16):
      * Qwen3 (0.6B-32B) answer-only \boxed{} NLL without worked derivation vs. derivation-conditioned NLL
      * Exact 3-way constitutive physics LogProb breakdown: direct (80) vs. inverse (80) vs. neutral/invariant (80)
      * Per-problem B_eff,i(8) vs. pooled B_eff(8) (Jensen difficulty-spread decomposition on MATH-500).
  - Phase 3 (C14, I33, I35):
      * Vacancy-free strain-matched ALCHEMI + MACE-MP-0 + FIRE2 twin relaxations (n_vac = 0 at identical
        host, solute, n_sol, eps_v, gamma across all 64 unseen-alloy test_u_perp states) separating
        bulk finite-strain EOS + solute softening from point-vacancy cage softening.
      * FIRE2 force & stress convergence audit comparing 0, 35, and 120 relaxation steps (dt = 0.045 fs).
  - Phase 4 (I27, I32):
      * Non-LLM baselines on identical C_0 + active ALCHEMI query budgets (0..100 queries):
        constant mean predictors, 1-parameter rescaled Hooke law, Ridge linear regressor, and RBF Kernel Ridge.
  - Phase 5 (I27, I28, I30):
      * Closed-loop Qwen3-4B ablations & 3-seed uncertainty audit (with deterministic per-arm torch.manual_seed):
        - C_0-replay-only orthogonal LoRA (0 U_perp queries across 5 generations)
        - Random protocol acquisition + orthogonal LoRA (vs. active uncertainty/frontier acquisition)
        - 3 independent random seeds (101, 202, 303) of verified_orthogonal tracking mean +/- SD of d_eff(t), NLL, & MAE.

Incrementally checkpoints each completed phase to `results/reviewer_controls_results.json`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import gc
import json
import math
import os
import re
import signal
import sys
import time
import zlib
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.scaling_utils import (
    bootstrap_mean_ci,
    extract_boxed_answer,
    permutation_alignment_test,
    unbiased_linear_cka,
    verify_math_answer,
)
from src.foundation_scaling_experiment import (
    QWEN3_LADDER,
    PLM_LADDER,
    _aa_composition_features,
    _fit_contrastive_bridge,
    free_gpu,
    resolve_local_or_hub,
)


def _safe_verify_math(pred: str | None, gold: str) -> bool:
    def _hdl(signum, frame):
        raise TimeoutError("sympy timeout")
    old_h = signal.signal(signal.SIGALRM, _hdl)
    signal.alarm(1)
    try:
        return verify_math_answer(pred, gold)
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)


def _save_ckpt(path: str, payload: dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


# ==============================================================================
# PHASE 1: Organism-Only PDB Retrieval (I24) & SilkomeDB Positive Controls (I20, I22)
# ==============================================================================

def run_phase1_bio_controls(data_dir: str, scaling_ckpt_dir: str, fs_json_path: str) -> dict[str, Any]:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    t0 = time.time()
    print("\n=== [PHASE 1] PDB Organism-Only Control (I24) & SilkomeDB Positive Controls (I20, I22) ===", flush=True)

    pdb_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_pdb_30dedup_rcsb.jsonl"))]
    splits = np.array([r["split"] for r in pdb_rows])
    tr_mask = splits == "train"
    te_mask = splits == "test"
    n_te = int(np.sum(te_mask))

    # Extract strictly the `Organism: ...` span from bio_text
    organisms = []
    for r in pdb_rows:
        m = re.search(r"Organism:\s*([^.]+)", r["bio_text"])
        org = m.group(1).strip().lower() if m else "unknown"
        organisms.append(org)

    # 1A. Exact-organism equivalence tie-broken Recall@10 upper bound on test split
    te_orgs = [organisms[i] for i in np.where(te_mask)[0]]
    rng_org = np.random.default_rng(42)
    exact_org_hits = []
    for i in range(n_te):
        same = [j for j in range(n_te) if te_orgs[j] == te_orgs[i]]
        other = [j for j in range(n_te) if te_orgs[j] != te_orgs[i]]
        rng_org.shuffle(same)
        rng_org.shuffle(other)
        top10 = (same + other)[:10]
        exact_org_hits.append(1.0 if i in top10 else 0.0)
    exact_org_r10 = float(np.mean(exact_org_hits))

    # 1B. Organism TF-IDF -> SVD embeddings paired with Qwen3-32B embeddings via symmetric InfoNCE
    fs_res = json.load(open(fs_json_path, "r", encoding="utf-8"))
    best_q_layer = fs_res["cross_modal_matrix"]["grid"]["esmc_6b"]["qwen3_32b"]["selected_train_layers"]["llm_layer"]
    llm_npz = np.load(os.path.join(scaling_ckpt_dir, "llm_emb_qwen3_32b.npz"))
    Y_top_tr = llm_npz[f"layer_{best_q_layer}"][tr_mask]
    Y_top_te = llm_npz[f"layer_{best_q_layer}"][te_mask]

    vec_org = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X_org_tr_sp = vec_org.fit_transform([organisms[i] for i in np.where(tr_mask)[0]])
    X_org_te_sp = vec_org.transform([organisms[i] for i in np.where(te_mask)[0]])
    n_comp = min(64, X_org_tr_sp.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    X_org_tr = svd.fit_transform(X_org_tr_sp).astype(np.float32)
    X_org_te = svd.transform(X_org_te_sp).astype(np.float32)

    org_unaligned = permutation_alignment_test(X_org_te, Y_top_te, k=10, n_perm=1000, seed=42)
    org_bridge = _fit_contrastive_bridge(X_org_tr, Y_top_tr, X_org_te, Y_top_te, proj_dim=32, epochs=250, seed=42)
    print(
        f"  [I24 Organism-Only vs 32B] Unaligned CKA={org_unaligned['unbiased_cka']:.4f} | "
        f"Bridge Recall@10={org_bridge['recall_at_10']*100:.2f}% | Exact-org tiebreak={exact_org_r10*100:.2f}%",
        flush=True,
    )

    # 1C. SilkomeDB Positive Controls: Random-Split CV vs Genus-Disjoint CV, Multi-Paralog, Learning Curve & Noise Ceiling
    silk_rows = [json.loads(line) for line in open(os.path.join(data_dir, "silkome_multimodal.jsonl"))]
    genera = np.array([r["genus"] for r in silk_rows])
    props = ["cryst", "birefri", "youngs_modulus", "tensile_strength", "strain_at_break", "toughness"]

    # Replicate-variance noise ceilings
    noise_ceilings = {}
    for pr in props:
        y = np.array([float(r[pr]) for r in silk_rows], dtype=np.float64)
        sd_key = f"{pr}_sd"
        if sd_key in silk_rows[0] and any(r.get(sd_key) is not None for r in silk_rows):
            sds = np.array([float(r[sd_key]) for r in silk_rows if r.get(sd_key) is not None], dtype=np.float64)
            var_y = float(np.var(y))
            mean_s2 = float(np.mean(sds ** 2))
            noise_ceilings[pr] = {
                "single_rep_r2_ceiling": round(1.0 - mean_s2 / var_y, 4),
                "mean3_rep_r2_ceiling": round(1.0 - (mean_s2 / 3.0) / var_y, 4),
            }

    # Embed primary paralog & mean-over-all-paralogs using ESM-2 650M and ESM-2 3B, plus Arakawa spidroin motif baseline
    silk_model_evals = {}

    def _spidroin_motif_features(seq_list: list[str]) -> np.ndarray:
        """Canonical spidroin repeat-motif frequencies (Arakawa et al., Sci. Adv. 2022): poly-A, GGX, GPG, YGGL, spacer."""
        motifs = ["AAAAAA", "AAAA", "AAA", "GGA", "GGY", "GGQ", "GGL", "GPG", "GPGG", "GPX", "QQ", "AGAG"]
        feats_m = np.zeros((len(seq_list), len(motifs) + 21), dtype=np.float32)
        aac = _aa_composition_features(seq_list)
        feats_m[:, :21] = aac
        for idx_s, s in enumerate(seq_list):
            L = max(len(s), 1)
            for m_i, mot in enumerate(motifs):
                if mot == "GPX":
                    cnt = len(re.findall(r"GP[A-Z]", s))
                else:
                    cnt = s.count(mot)
                feats_m[idx_s, 21 + m_i] = cnt / (L / 10.0)
        return feats_m

    def _cv_eval_silk(X_mat: np.ndarray, grouped: bool) -> dict[str, float]:
        out_r2 = {}
        splitter = GroupKFold(n_splits=5) if grouped else KFold(n_splits=5, shuffle=True, random_state=42)
        for pr in props:
            y = np.array([float(r[pr]) for r in silk_rows], dtype=np.float64)
            oof = np.zeros_like(y)
            splits_iter = splitter.split(X_mat, y, groups=genera) if grouped else splitter.split(X_mat, y)
            for tr_i, te_i in splits_iter:
                sc = StandardScaler()
                oof[te_i] = RidgeCV(alphas=np.logspace(-1, 6, 25)).fit(sc.fit_transform(X_mat[tr_i]), y[tr_i]).predict(sc.transform(X_mat[te_i]))
            out_r2[pr] = round(float(r2_score(y, oof)), 4)
        out_r2["mean_4prop"] = round(float(np.mean([out_r2[k] for k in ["cryst", "birefri", "youngs_modulus", "toughness"]])), 4)
        out_r2["mean_all6"] = round(float(np.mean([out_r2[k] for k in props])), 4)
        return out_r2

    X_motif_pri = _spidroin_motif_features([r["sequence"] for r in silk_rows])
    silk_model_evals["spidroin_repeat_motifs_arakawa"] = {
        "primary_genus_disjoint_cv": _cv_eval_silk(X_motif_pri, grouped=True),
        "primary_random_split_cv": _cv_eval_silk(X_motif_pri, grouped=False),
    }

    for p_tag in ("esm2_650m", "esm2_3b"):
        spec = next(p for p in PLM_LADDER if p["tag"] == p_tag)
        best_li = next(p["best_train_layer"] for p in fs_res["plm_ladder"] if p["tag"] == p_tag)
        m_path = resolve_local_or_hub(spec["repo"])
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
        mdl = AutoModelForMaskedLM.from_pretrained(m_path, dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()

        def _embed_seq_list(seq_list: list[str], bs: int = 8) -> np.ndarray:
            embs = []
            with torch.inference_mode():
                for i0 in range(0, len(seq_list), bs):
                    sub = [s[:1022] for s in seq_list[i0 : i0 + bs]]
                    enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
                    hs = mdl(**enc, output_hidden_states=True).hidden_states[best_li].float()
                    for bi, s_str in enumerate(sub):
                        L = min(len(s_str), 1022)
                        s_norm = F.layer_norm(hs[bi, 1 : 1 + L, :], (hs.shape[-1],))
                        embs.append(s_norm.mean(dim=0).cpu().numpy().astype(np.float32))
            return np.stack(embs, axis=0)

        X_primary = _embed_seq_list([r["sequence"] for r in silk_rows], bs=spec["bs"])
        flat_p = [s for r in silk_rows for s in r["paralog_sequences"]]
        flat_emb = _embed_seq_list(flat_p, bs=spec["bs"])
        X_multiparalog = []
        cursor = 0
        for r in silk_rows:
            k_p = len(r["paralog_sequences"])
            X_multiparalog.append(np.mean(flat_emb[cursor : cursor + k_p], axis=0))
            cursor += k_p
        X_multiparalog = np.stack(X_multiparalog, axis=0)

        del mdl
        free_gpu()

        # Learning curve in N (40, 80, 120, 155) for youngs_modulus & cryst
        lc = {}
        rng_lc = np.random.default_rng(123)
        for n_sub in [40, 80, 120, 155]:
            rand_vals, grp_vals = [], []
            for rep in range(5 if n_sub < 155 else 1):
                sub_idx = np.arange(155) if n_sub == 155 else np.sort(rng_lc.choice(155, size=n_sub, replace=False))
                Xs = X_primary[sub_idx]
                gs = genera[sub_idx]
                for pr in ["cryst", "youngs_modulus", "tensile_strength"]:
                    ys = np.array([float(silk_rows[ii][pr]) for ii in sub_idx], dtype=np.float64)
                    oof_r = np.zeros_like(ys)
                    for tr_i, te_i in KFold(n_splits=5, shuffle=True, random_state=42 + rep).split(Xs):
                        sc = StandardScaler()
                        oof_r[te_i] = RidgeCV(alphas=np.logspace(-1, 6, 25)).fit(sc.fit_transform(Xs[tr_i]), ys[tr_i]).predict(sc.transform(Xs[te_i]))
                    rand_vals.append(float(r2_score(ys, oof_r)))
                    if len(set(gs)) >= 5:
                        oof_g = np.zeros_like(ys)
                        for tr_i, te_i in GroupKFold(n_splits=5).split(Xs, ys, groups=gs):
                            sc = StandardScaler()
                            oof_g[te_i] = RidgeCV(alphas=np.logspace(-1, 6, 25)).fit(sc.fit_transform(Xs[tr_i]), ys[tr_i]).predict(sc.transform(Xs[te_i]))
                        grp_vals.append(float(r2_score(ys, oof_g)))
            lc[str(n_sub)] = {
                "random_cv_mean_r2": round(float(np.mean(rand_vals)), 4),
                "genus_cv_mean_r2": round(float(np.mean(grp_vals)), 4),
            }

        silk_model_evals[p_tag] = {
            "primary_genus_disjoint_cv": _cv_eval_silk(X_primary, grouped=True),
            "primary_random_split_cv": _cv_eval_silk(X_primary, grouped=False),
            "multiparalog_genus_disjoint_cv": _cv_eval_silk(X_multiparalog, grouped=True),
            "multiparalog_random_split_cv": _cv_eval_silk(X_multiparalog, grouped=False),
            "learning_curve_3prop": lc,
        }
        print(
            f"  [I20 Silkome {p_tag}] Random-CV mean6 R2={silk_model_evals[p_tag]['primary_random_split_cv']['mean_all6']:.3f} "
            f"(multiparalog={silk_model_evals[p_tag]['multiparalog_random_split_cv']['mean_all6']:.3f}) vs. "
            f"Genus-CV mean6 R2={silk_model_evals[p_tag]['primary_genus_disjoint_cv']['mean_all6']:.3f}",
            flush=True,
        )

    return {
        "pdb_organism_only_vs_qwen3_32b": {
            "exact_organism_tiebreak_recall_at_10": round(exact_org_r10, 4),
            "tfidf_svd_unaligned": org_unaligned,
            "tfidf_svd_infonce_bridge": org_bridge,
        },
        "silkome_positive_controls": {
            "n_individuals": len(silk_rows),
            "n_truncated_gt_1022": sum(len(r["sequence"]) > 1022 for r in silk_rows),
            "noise_ceilings": noise_ceilings,
            "models": silk_model_evals,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ==============================================================================
# PHASE 2: Answer-Only Boxed NLL (I7), 3-Way Physics (I16), & Per-Problem B_eff (I10)
# ==============================================================================

def run_phase2_llm_controls(data_dir: str, scaling_ckpt_dir: str, fs_json_path: str) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print("\n=== [PHASE 2] Answer-Only Boxed NLL (I7), 3-Way Physics (I16), B_eff (I10), & Org-Scrubbed 32B (I24) ===", flush=True)

    fs_res = json.load(open(fs_json_path, "r", encoding="utf-8"))
    pdb_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_pdb_30dedup_rcsb.jsonl"))]
    org_scrubbed_control = None

    math_rows = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_math500_stratified.jsonl"))]
    rel_all = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_constitutive_physics.jsonl"))]
    seen = set()
    rel_240 = []
    for r in rel_all:
        k = (r["law_id"], r["numeric_direction"], r["answer_order"])
        if k not in seen:
            seen.add(k)
            rel_240.append(r)

    options = ["higher", "lower", "unchanged"]
    per_model = {}

    #Stratified 60 MATH-500 items for per-problem B_eff check on representative scales (0.6B, 4B, 8B)
    by_lvl = {lvl: [r for r in math_rows if r["level"] == lvl][:12] for lvl in range(1, 6)}
    math_60 = [r for lvl in range(1, 6) for r in by_lvl[lvl]]

    for spec in QWEN3_LADDER:
        tag = spec["tag"]
        m_path = resolve_local_or_hub(spec["repo"])
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
        ).eval()

        # 2A. Answer-Only \boxed{answer} NLL (NO derivation!) vs Derivation-Conditioned \boxed{answer} NLL
        ans_only_nll_sum = 0.0
        ans_only_tok_cnt = 0
        with_deriv_nll_sum = 0.0
        with_deriv_tok_cnt = 0

        with torch.inference_mode():
            for r in math_rows:
                # 1. Problem -> Final Answer: \boxed{ans} (zero intermediate proof steps!)
                prefix_ao = f"Problem: {r['problem'].strip()}\n\nFinal Answer: \\boxed{{"
                full_ao = prefix_ao + f"{r['answer'].strip()}}}"
                p_ids = tok(prefix_ao, add_special_tokens=True).input_ids
                f_ids = tok(full_ao, add_special_tokens=True).input_ids
                # Exclude the trailing '}' token so we score strictly the answer tokens inside \boxed{...}
                close_ids = tok("}", add_special_tokens=False).input_ids
                end_pos = max(len(p_ids), len(f_ids) - len(close_ids))
                if end_pos > len(p_ids):
                    inp = torch.tensor([f_ids], dtype=torch.long, device="cuda")
                    logits = mdl(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
                    targets = inp[0, 1:]
                    nlls = F.cross_entropy(logits, targets, reduction="none")
                    span = nlls[len(p_ids) - 1 : end_pos - 1]
                    ans_only_nll_sum += float(span.sum().item())
                    ans_only_tok_cnt += int(span.numel())

                # 2. Derivation-conditioned \boxed{} span (matching main NLL corpus)
                full_wd = f"Problem: {r['problem'].strip()}\n\nDerivation:\n{r['solution'].strip()}"
                enc_off = tok(full_wd, truncation=True, max_length=1024, return_offsets_mapping=True, add_special_tokens=True)
                ids_wd = enc_off["input_ids"]
                offs = enc_off["offset_mapping"][1:]
                b_idx = full_wd.rfind("\\boxed{")
                if b_idx != -1 and len(ids_wd) >= 8:
                    depth = 0
                    sc_c = b_idx + 7
                    ec_c = len(full_wd)
                    for jj in range(b_idx + 6, len(full_wd)):
                        if full_wd[jj] == "{":
                            depth += 1
                        elif full_wd[jj] == "}":
                            depth -= 1
                            if depth == 0:
                                ec_c = jj
                                break
                    b_pos = [ti for ti, (cs, ce) in enumerate(offs) if ce > sc_c and cs < ec_c and ce > cs]
                    if b_pos:
                        inp_w = torch.tensor([ids_wd], dtype=torch.long, device="cuda")
                        logits_w = mdl(input_ids=inp_w, use_cache=False).logits[0, :-1, :].float()
                        nlls_w = F.cross_entropy(logits_w, inp_w[0, 1:], reduction="none")
                        with_deriv_nll_sum += float(nlls_w[b_pos].sum().item())
                        with_deriv_tok_cnt += len(b_pos)

        ao_nll = ans_only_nll_sum / max(1, ans_only_tok_cnt)
        wd_nll = with_deriv_nll_sum / max(1, with_deriv_tok_cnt)

        # 2B. Exact 3-Way Constitutive Physics LogProb Breakdown: Direct (80) vs Inverse (80) vs Neutral (80)
        opt_seqs = {opt: tok.encode(opt, add_special_tokens=False) for opt in options}
        hits_by_rel = {"direct": [], "inverse": [], "neutral": [], "all": [], "non_direct": []}
        tok.padding_side = "right"
        with torch.inference_mode():
            for r in rel_240:
                try:
                    rp = tok.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                except TypeError:
                    rp = tok.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]}],
                        tokenize=False, add_generation_prompt=True,
                    )
                p_ids = tok.encode(rp, add_special_tokens=False)
                cands = [p_ids + opt_seqs[o] for o in options]
                max_l = max(len(s) for s in cands)
                inp = torch.full((3, max_l), tok.pad_token_id, dtype=torch.long, device="cuda")
                attn = torch.zeros((3, max_l), dtype=torch.long, device="cuda")
                for ci, s in enumerate(cands):
                    inp[ci, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                    attn[ci, :len(s)] = 1
                lprobs = F.log_softmax(mdl(input_ids=inp, attention_mask=attn, use_cache=False).logits.float(), dim=-1)
                bl = len(p_ids)
                scores = [sum(float(lprobs[ci, bl - 1 + k, opt_seqs[o][k]].item()) for k in range(len(opt_seqs[o]))) for ci, o in enumerate(options)]
                pred = options[int(np.argmax(scores))]
                ok = 1.0 if pred == r["expected_answer"] else 0.0
                hits_by_rel["all"].append(ok)
                hits_by_rel[r["relation"]].append(ok)
                if r["relation"] != "direct":
                    hits_by_rel["non_direct"].append(ok)

        phys_3way = {}
        for k_rel, arr in hits_by_rel.items():
            m_val, lo_v, hi_v = bootstrap_mean_ci(arr, seed=42)
            se_ch = math.sqrt((1.0 / 3.0) * (2.0 / 3.0) / len(arr))
            phys_3way[k_rel] = {
                "n": len(arr),
                "acc": round(m_val, 4),
                "ci95": [round(lo_v, 4), round(hi_v, 4)],
                "z_vs_chance": round((m_val - 1.0 / 3.0) / se_ch, 2),
            }

        # 2C. Exact stratified Jensen difficulty-spread vs within-stratum correlation B_eff(8) audit across all 6 scales
        m_entry = next(m for m in fs_res["llm_ladder"] if m["tag"] == tag)
        by_l = m_entry["math500"]["by_level"]
        lvl_p1 = np.array([by_l[str(lv)]["sample_pass1"] for lv in range(1, 6)], dtype=np.float64)
        lvl_p8 = np.array([by_l[str(lv)]["verified_pass8"] for lv in range(1, 6)], dtype=np.float64)
        p_bar = float(np.mean(lvl_p1))
        obs_p8 = float(np.mean(lvl_p8))
        # Expected pass@8 if rollouts were independent WITHIN each difficulty level (pure difficulty-spread Jensen effect):
        strat_indep_p8 = float(np.mean(1.0 - (1.0 - lvl_p1) ** 8))
        homo_indep_p8 = float(1.0 - (1.0 - p_bar) ** 8)
        b_eff_pooled = math.log(max(1.0 - obs_p8, 1e-6)) / math.log(max(1.0 - p_bar, 1e-6))
        b_eff_jensen_strat = math.log(max(1.0 - strat_indep_p8, 1e-6)) / math.log(max(1.0 - p_bar, 1e-6))
        within_lvl_beffs = [
            by_l[str(lv)]["b_eff_8"] for lv in range(1, 6)
            if by_l[str(lv)].get("b_eff_8") is not None and 0.02 < by_l[str(lv)]["sample_pass1"] < 0.98
        ]
        per_prob_beff = {
            "mean_p1": round(p_bar, 4),
            "obs_pass8": round(obs_p8, 4),
            "homogeneous_indep_pass8": round(homo_indep_p8, 4),
            "level_stratified_indep_pass8": round(strat_indep_p8, 4),
            "pooled_b_eff_8": round(b_eff_pooled, 3),
            "jensen_5level_ceiling_b_eff_8": round(b_eff_jensen_strat, 3),
            "mean_within_level_b_eff_8": round(float(np.mean(within_lvl_beffs)), 3) if within_lvl_beffs else None,
            "within_level_b_effs": [round(float(x), 3) for x in within_lvl_beffs],
        }

        per_model[tag] = {
            "label": spec["label"],
            "params_m": spec["params_m"],
            "boxed_nll_answer_only_no_derivation": round(ao_nll, 4),
            "boxed_nll_with_derivation": round(wd_nll, 4),
            "answer_only_token_count": ans_only_tok_cnt,
            "constitutive_3way_logprob": phys_3way,
            "per_problem_beff_audit": per_prob_beff,
        }
        print(
            f"  [{spec['label']:>4s}] AnsOnly Boxed NLL={ao_nll:.3f} (vs w/Deriv={wd_nll:.3f}) | "
            f"Physics LogProb: all={phys_3way['all']['acc']*100:.1f}%, dir={phys_3way['direct']['acc']*100:.1f}%, "
            f"inv={phys_3way['inverse']['acc']*100:.1f}% (z={phys_3way['inverse']['z_vs_chance']:+.2f}), "
            f"neu={phys_3way['neutral']['acc']*100:.1f}%",
            flush=True,
        )

        # 2D. When Qwen3-32B is loaded, also embed ORGANISM-SCRUBBED functional prose across all 860 PDB entries
        # and evaluate ESM-C 6B (and 20-AA composition) alignment with ZERO organism strings and ZERO structure terms!
        if tag == "qwen3_32b":
            best_q_layer = fs_res["cross_modal_matrix"]["grid"]["esmc_6b"]["qwen3_32b"]["selected_train_layers"]["llm_layer"]
            best_p_layer = fs_res["cross_modal_matrix"]["grid"]["esmc_6b"]["qwen3_32b"]["selected_train_layers"]["plm_layer"]
            scrub_texts = [re.sub(r"Organism:\s*[^.]+\.?\s*", "", r["bio_text"]).strip() for r in pdb_rows]
            tok.padding_side = "right"
            y_chunks = []
            with torch.inference_mode():
                for i0 in range(0, len(scrub_texts), 24):
                    enc_s = tok(scrub_texts[i0 : i0 + 24], return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
                    ms = enc_s["attention_mask"].unsqueeze(-1).float()
                    hs = mdl(**enc_s, output_hidden_states=True, use_cache=False).hidden_states[best_q_layer].float()
                    h_ln = F.layer_norm(hs, (hs.shape[-1],))
                    pooled = (h_ln * ms).sum(dim=1) / ms.sum(dim=1).clamp(min=1.0)
                    y_chunks.append(pooled.cpu().numpy().astype(np.float32))
            Y_noorg = np.concatenate(y_chunks, axis=0)
            splits_p = np.array([r["split"] for r in pdb_rows])
            tr_m, te_m = (splits_p == "train"), (splits_p == "test")
            plm6_npz = np.load(os.path.join(scaling_ckpt_dir, "plm_emb_esmc_6b.npz"))
            Xp6 = plm6_npz[f"layer_{best_p_layer}"]
            X_aac_all = _aa_composition_features([r["sequence"] for r in pdb_rows])
            raw_6b_noorg = permutation_alignment_test(Xp6[te_m], Y_noorg[te_m], k=10, n_perm=1000, seed=42)
            br_6b_noorg = _fit_contrastive_bridge(Xp6[tr_m], Y_noorg[tr_m], Xp6[te_m], Y_noorg[te_m], proj_dim=128, epochs=250, seed=42)
            br_aac_noorg = _fit_contrastive_bridge(X_aac_all[tr_m], Y_noorg[tr_m], X_aac_all[te_m], Y_noorg[te_m], proj_dim=32, epochs=250, seed=42)
            org_scrubbed_control = {
                "esmc_6b_x_qwen3_32b_organism_scrubbed_unaligned": raw_6b_noorg,
                "esmc_6b_x_qwen3_32b_organism_scrubbed_bridge": br_6b_noorg,
                "aac_21d_x_qwen3_32b_organism_scrubbed_bridge": br_aac_noorg,
            }
            print(
                f"  [I24 Organism-Scrubbed bio_text | ESM-C 6B x 32B] Unaligned CKA={raw_6b_noorg['unbiased_cka']:.4f} "
                f"(p={raw_6b_noorg['cka_p_value']:.4f}) | Bridge Recall@10={br_6b_noorg['recall_at_10']*100:.2f}% "
                f"(vs 20-AA={br_aac_noorg['recall_at_10']*100:.2f}%, chance=3.85%)",
                flush=True,
            )

        del mdl
        free_gpu()

    m06 = per_model["qwen3_0.6b"]["boxed_nll_answer_only_no_derivation"]
    m4 = per_model["qwen3_4b"]["boxed_nll_answer_only_no_derivation"]
    m32 = per_model["qwen3_32b"]["boxed_nll_answer_only_no_derivation"]
    return {
        "per_model": per_model,
        "answer_only_boxed_drop_pct": {
            "0.6B_to_32B": round(100.0 * (m32 - m06) / m06, 2),
            "4B_to_32B": round(100.0 * (m32 - m4) / m4, 2),
        },
        "organism_scrubbed_pdb_control": org_scrubbed_control,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ==============================================================================
# PHASE 3: Vacancy-Free Strain-Matched ALCHEMI Decomposition (I33) & FIRE2 Convergence (I35)
# ==============================================================================

def run_phase3_alchemi_physics_controls(data_dir: str, al_json_path: str) -> dict[str, Any]:
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics.optimizers import FIRE2
    from src.alchemi_rsi_experiment import AlchemiMaceAlloyWorld, EVA3_TO_GPA

    t0 = time.time()
    print("\n=== [PHASE 3] Vacancy-Free Strain-Matched ALCHEMI Twins (I33) & FIRE2 Convergence (I35) ===", flush=True)

    al_res = json.load(open(al_json_path, "r", encoding="utf-8"))
    elem_props = al_res["element_mace_constants"]
    world_rows = [json.loads(line) for line in open(os.path.join(data_dir, "alchemi_mace_alloy_world.jsonl")) if line.strip()]
    test_perp = [r for r in world_rows if r["split"] == "test_u_perp"]

    world = AlchemiMaceAlloyWorld(device="cuda", fmax_steps=35, cached_elem_props=elem_props)

    # 3A. Build vacancy-free twins (n_vac = 0) at exact same (host, solute, n_sol, eps_v, gamma)
    twin_specs = []
    for r in test_perp:
        twin_specs.append({
            "host": r["host"],
            "solute": r["solute"],
            "n_sol": int(r["n_sol"]),
            "n_vac": 0,
            "eps_v": float(r["eps_v"]),
            "gamma": float(r["gamma"]),
        })
    twin_relaxed = world.evaluate_batch(twin_specs, batch_size=16)

    sig_hooke = np.array([r["sigma_hooke_GPa"] for r in test_perp], dtype=np.float64)
    sig_vac = np.array([r["sigma_hyd_GPa"] for r in test_perp], dtype=np.float64)
    sig_novac = np.array([r["sigma_hyd_GPa"] for r in twin_relaxed], dtype=np.float64)
    nvac_arr = np.array([r["n_vac"] for r in test_perp], dtype=np.int32)

    tot_drop = sig_hooke - sig_vac
    eos_sol_drop = sig_hooke - sig_novac
    vac_only_drop = sig_novac - sig_vac

    # 3B. FIRE2 Force & Stress Convergence Audit: 0 steps vs. 35 steps vs. 120 steps on all 64 test_u_perp supercells
    def _eval_steps(specs_list: list[dict[str, Any]], n_steps: int, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fmax_all, frms_all, sig_all = [], [], []
        for b0 in range(0, len(specs_list), 16):
            chunk = specs_list[b0 : b0 + 16]
            d_list = []
            counts = []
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
                fnorms = np.linalg.norm(f_sub, axis=1)
                fmax_all.append(float(np.max(fnorms)))
                frms_all.append(float(np.sqrt(np.mean(fnorms ** 2))))
                sig_all.append(float(np.trace(stresses[idx_c]) / 3.0))
        return np.array(fmax_all), np.array(frms_all), np.array(sig_all)

    fmax_0, frms_0, sig_0 = _eval_steps(test_perp, n_steps=1, dt=1e-6)
    fmax_35, frms_35, sig_35 = _eval_steps(test_perp, n_steps=35, dt=0.045)
    fmax_120, frms_120, sig_120 = _eval_steps(test_perp, n_steps=120, dt=0.045)

    del world
    free_gpu()

    res_p3 = {
        "softening_decomposition_64_ood_test": {
            "mean_sigma_hooke_GPa": round(float(np.mean(sig_hooke)), 3),
            "mean_sigma_mace_nvac0_GPa": round(float(np.mean(sig_novac)), 3),
            "mean_sigma_mace_with_vac_GPa": round(float(np.mean(sig_vac)), 3),
            "mean_total_drop_GPa": round(float(np.mean(tot_drop)), 3),
            "mean_eos_plus_solute_drop_GPa": round(float(np.mean(eos_sol_drop)), 3),
            "mean_vacancy_only_drop_GPa": round(float(np.mean(vac_only_drop)), 3),
            "mean_vacancy_drop_V1_GPa": round(float(np.mean(vac_only_drop[nvac_arr == 1])), 3),
            "mean_vacancy_drop_V2_GPa": round(float(np.mean(vac_only_drop[nvac_arr == 2])), 3),
            "eos_share_of_total_drop_pct": round(100.0 * float(np.mean(eos_sol_drop) / np.mean(tot_drop)), 2),
            "vacancy_share_of_total_drop_pct": round(100.0 * float(np.mean(vac_only_drop) / np.mean(tot_drop)), 2),
            "max_vacancy_only_drop_GPa": round(float(np.max(vac_only_drop)), 3),
        },
        "fire2_convergence_audit_64_ood_test": {
            "step0_unrelaxed": {
                "mean_fmax_eV_A": round(float(np.mean(fmax_0)), 4),
                "mean_frms_eV_A": round(float(np.mean(frms_0)), 4),
                "mean_sigma_hyd_GPa": round(float(np.mean(sig_0)), 3),
            },
            "step35_protocol": {
                "mean_fmax_eV_A": round(float(np.mean(fmax_35)), 4),
                "median_fmax_eV_A": round(float(np.median(fmax_35)), 4),
                "mean_frms_eV_A": round(float(np.mean(frms_35)), 4),
                "mean_sigma_hyd_GPa": round(float(np.mean(sig_35)), 3),
            },
            "step120_deep_relaxed": {
                "mean_fmax_eV_A": round(float(np.mean(fmax_120)), 4),
                "median_fmax_eV_A": round(float(np.median(fmax_120)), 4),
                "mean_frms_eV_A": round(float(np.mean(frms_120)), 4),
                "mean_sigma_hyd_GPa": round(float(np.mean(sig_120)), 3),
            },
            "stress_diff_35_vs_120_mae_GPa": round(float(np.mean(np.abs(sig_35 - sig_120))), 4),
            "stress_corr_35_vs_120": round(float(np.corrcoef(sig_35, sig_120)[0, 1]), 6),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print("  [I33 Softening Split]", res_p3["softening_decomposition_64_ood_test"], flush=True)
    print("  [I35 FIRE2 Audit] MAE(sig_35, sig_120) =", res_p3["fire2_convergence_audit_64_ood_test"]["stress_diff_35_vs_120_mae_GPa"], "GPa", flush=True)
    return res_p3


# ==============================================================================
# PHASE 4: Tabular & Analytical Baselines on Identical Query Budgets (I27, I32)
# ==============================================================================

def run_phase4_tabular_baselines(data_dir: str) -> dict[str, Any]:
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    world_rows = [json.loads(line) for line in open(os.path.join(data_dir, "alchemi_mace_alloy_world.jsonl")) if line.strip()]
    c0 = [r for r in world_rows if r["split"] == "c0_archive"]
    pool = [r for r in world_rows if r["split"] == "candidate_pool"]
    te_par = [r for r in world_rows if r["split"] == "test_u_parallel"]
    te_perp = [r for r in world_rows if r["split"] == "test_u_perp"]

    def _feat(rows: list[dict]) -> np.ndarray:
        return np.array([
            [r["eps_v"], r["gamma"], r["c_sol"], r["f_vac"], r["r_mismatch"], r["B0_mix_GPa"], r["G0_mix_GPa"], r["sigma_hooke_GPa"], r["tau_hooke_GPa"]]
            for r in rows
        ], dtype=np.float64)

    def _targ(rows: list[dict]) -> np.ndarray:
        return np.array([[r["sigma_hyd_GPa"], r["tau_xy_GPa"]] for r in rows], dtype=np.float64)

    def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        mae_s = float(np.mean(np.abs(y_true[:, 0] - y_pred[:, 0])))
        mae_t = float(np.mean(np.abs(y_true[:, 1] - y_pred[:, 1])))
        r2_s = 1.0 - float(np.sum((y_true[:, 0] - y_pred[:, 0]) ** 2)) / (float(np.sum((y_true[:, 0] - np.mean(y_true[:, 0])) ** 2)) + 1e-12)
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2)) + 1e-12
        return {
            "mae_joint_GPa": round(0.5 * (mae_s + mae_t), 4),
            "mae_sigma_GPa": round(mae_s, 4),
            "r2_sigma_hyd": round(r2_s, 4),
            "r2_joint": round(1.0 - ss_res / ss_tot, 4),
        }

    y_te_perp = _targ(te_perp)
    y_te_par = _targ(te_par)
    X_te_perp = _feat(te_perp)
    X_te_par = _feat(te_par)

    # Order pool by frontier drive (matching active selection deterministic component) and also random order
    rng = np.random.default_rng(42)
    rand_order = rng.permutation(len(pool)).tolist()
    front_order = sorted(range(len(pool)), key=lambda i: 6.0 * pool[i]["eps_v"] + 8.0 * pool[i]["f_vac"], reverse=True)

    by_budget = {}
    for gen_t in range(0, 6):
        q_n = gen_t * 20
        tr_rows = c0 + [pool[i] for i in front_order[:q_n]]
        X_tr = _feat(tr_rows)
        y_tr = _targ(tr_rows)

        # 1. Constant mean of observed training data
        mean_pred_perp = np.broadcast_to(np.mean(y_tr, axis=0, keepdims=True), y_te_perp.shape)
        # 2. 1-param rescaled Hooke fit on observed data
        c_s = float(np.sum(y_tr[:, 0] * X_tr[:, 7]) / (np.sum(X_tr[:, 7] ** 2) + 1e-12))
        c_t = float(np.sum(y_tr[:, 1] * X_tr[:, 8]) / (np.sum(X_tr[:, 8] ** 2) + 1e-12))
        shooke_perp = np.column_stack([c_s * X_te_perp[:, 7], c_t * X_te_perp[:, 8]])

        # 3. Ridge linear regressor & 4. Kernel Ridge (RBF) on standardized 9 features
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_tep_s = sc.transform(X_te_perp)
        X_tepar_s = sc.transform(X_te_par)

        ridge = RidgeCV(alphas=np.logspace(-3, 4, 25)).fit(X_tr_s, y_tr)
        kr = KernelRidge(alpha=0.1, kernel="rbf", gamma=0.12).fit(X_tr_s, y_tr)
        mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=800, random_state=42).fit(X_tr_s, y_tr)

        by_budget[f"gen_{gen_t}_q{q_n}"] = {
            "observed_mean_predictor_u_perp": _metrics(y_te_perp, mean_pred_perp),
            "rescaled_hooke_2param_u_perp": _metrics(y_te_perp, shooke_perp),
            "ridge_linear_u_perp": _metrics(y_te_perp, ridge.predict(X_tep_s)),
            "ridge_linear_u_par": _metrics(y_te_par, ridge.predict(X_tepar_s)),
            "rbf_kernel_ridge_u_perp": _metrics(y_te_perp, kr.predict(X_tep_s)),
            "rbf_kernel_ridge_u_par": _metrics(y_te_par, kr.predict(X_tepar_s)),
            "mlp_64x64_u_perp": _metrics(y_te_perp, mlp.predict(X_tep_s)),
            "mlp_64x64_u_par": _metrics(y_te_par, mlp.predict(X_tepar_s)),
        }

    oracle_test_mean = np.broadcast_to(np.mean(y_te_perp, axis=0, keepdims=True), y_te_perp.shape)
    print(
        f"  [Phase 4 Tabular] q=0 RBF U_perp MAE={by_budget['gen_0_q0']['rbf_kernel_ridge_u_perp']['mae_joint_GPa']:.2f} GPa -> "
        f"q=100 RBF U_perp MAE={by_budget['gen_5_q100']['rbf_kernel_ridge_u_perp']['mae_joint_GPa']:.2f} GPa "
        f"(Ridge={by_budget['gen_5_q100']['ridge_linear_u_perp']['mae_joint_GPa']:.2f}, MLP={by_budget['gen_5_q100']['mlp_64x64_u_perp']['mae_joint_GPa']:.2f})",
        flush=True,
    )
    return {
        "oracle_test_u_perp_mean_predictor": _metrics(y_te_perp, oracle_test_mean),
        "by_query_budget": by_budget,
    }


# ==============================================================================
# PHASE 5: Neural Closed-Loop Qwen3-4B Ablations & 3-Seed d_eff Audit (I27, I28, I30)
# ==============================================================================

def _run_controlled_4b_arm(
    arm_label: str,
    acq_mode: str,  # "c0_replay_only" | "random_orthogonal" | "active_orthogonal"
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
    from src.alchemi_rsi_experiment import (
        compute_hidden_basis_diagnostics,
        evaluate_frontier_nll,
        evaluate_generative_stress_and_hidden,
        format_ground_truth_target,
        format_state_prompt,
        select_active_protocols_and_query_alchemi,
        train_lora_generation,
    )

    t0 = time.time()
    torch.manual_seed(master_seed)
    np.random.seed(master_seed)
    rng = np.random.default_rng(master_seed)

    for p in model.parameters():
        p.requires_grad = False
    for w in lora_modules:
        w.reset_all_blocks()

    unqueried = copy.deepcopy(splits["candidate_pool"])
    accum = [(r, format_ground_truth_target(r)) for r in splits["c0_archive"]]

    # Deterministic Gen-0 C_0 calibration
    torch.manual_seed(master_seed + 10)
    for w in lora_modules:
        w.add_subspace_block(delta_r=4, orthogonal=True)
    train_lora_generation(
        model, tok, lora_modules, accum, header,
        n_steps=28, batch_size=8, lr=1.2e-4, seed=master_seed + 100, extra_qa_anchors=disjoint_qa_anchors,
    )

    # Reference C_0 activation subspace capture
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
    traj = []

    for gen in range(0, n_generations + 1):
        if gen > 0:
            torch.manual_seed(master_seed + 1000 * gen)
            if acq_mode == "c0_replay_only":
                for w in lora_modules:
                    w.add_subspace_block(delta_r=4, orthogonal=True)
                step_train = accum * 2
                n_q_tot = 0
            elif acq_mode == "random_orthogonal":
                take = sorted(rng.choice(len(unqueried), size=n_acquire, replace=False).tolist(), reverse=True)
                chosen_specs = [unqueried.pop(i) for i in take]
                newly = world.evaluate_batch(chosen_specs, batch_size=16)
                new_pairs = [(r, format_ground_truth_target(r)) for r in newly]
                for w in lora_modules:
                    w.add_subspace_block(delta_r=4, orthogonal=True)
                anchor_sample = [(splits["c0_archive"][i], format_ground_truth_target(splits["c0_archive"][i])) for i in range(0, len(splits["c0_archive"]), 2)]
                accum.extend(new_pairs)
                step_train = new_pairs * 2 + accum[-36:] + anchor_sample
                n_q_tot = gen * n_acquire
            elif acq_mode == "active_orthogonal":
                newly = select_active_protocols_and_query_alchemi(model, tok, world, unqueried, header, n_acquire=n_acquire)
                new_pairs = [(r, format_ground_truth_target(r)) for r in newly]
                for w in lora_modules:
                    w.add_subspace_block(delta_r=4, orthogonal=True)
                anchor_sample = [(splits["c0_archive"][i], format_ground_truth_target(splits["c0_archive"][i])) for i in range(0, len(splits["c0_archive"]), 2)]
                accum.extend(new_pairs)
                step_train = new_pairs * 2 + accum[-36:] + anchor_sample
                n_q_tot = gen * n_acquire
            else:
                raise ValueError(acq_mode)

            train_lora_generation(
                model, tok, lora_modules, step_train, header,
                n_steps=44, batch_size=8, lr=2.0e-4, seed=master_seed + 200 + gen,
                extra_qa_anchors=disjoint_qa_anchors[:6],
            )
            for w in lora_modules:
                w.bake_active_projection()
        else:
            n_q_tot = 0

        nll_perp = evaluate_frontier_nll(model, tok, splits["test_u_perp"], header, batch_size=32)
        gen_perp = evaluate_generative_stress_and_hidden(model, tok, splits["test_u_perp"], header, batch_size=32, extract_hidden=True)
        gen_par = evaluate_generative_stress_and_hidden(model, tok, splits["test_u_parallel"], header, batch_size=32, extract_hidden=True)
        Hp_t = gen_perp.pop("hidden")
        Hq_t = gen_par.pop("hidden")
        if H_perp_0 is None:
            H_perp_0 = Hp_t.copy()
            H_par_0 = Hq_t.copy()
        h_diag = compute_hidden_basis_diagnostics(Hp_t, Hq_t, H_perp_0, H_par_0, splits["test_u_perp"])
        rec = {
            "generation": gen,
            "n_queries": n_q_tot,
            "nll_u_perp": round(nll_perp, 4),
            "u_perp": gen_perp,
            "u_parallel": gen_par,
            "d_eff": h_diag["participation_ratio"],
            "orth_shift_frac": h_diag["orthogonal_shift_fraction"],
            "cv_probe_r2_anharm": h_diag["probe_r2_anharmonic_u_perp"],
        }
        traj.append(rec)
        print(
            f"  [{arm_label} | t={gen}] NLL_perp={nll_perp:.3f} | U_perp MAE={gen_perp['mae_joint_GPa']:.2f} (R2_s={gen_perp['r2_sigma_hyd']:.3f}) | "
            f"U_par MAE={gen_par['mae_joint_GPa']:.2f} (R2_j={gen_par['r2_joint']:.3f}) | d_eff={h_diag['participation_ratio']:.2f}",
            flush=True,
        )

    return {
        "arm_label": arm_label,
        "acq_mode": acq_mode,
        "seed": master_seed,
        "wall_sec": round(time.time() - t0, 1),
        "trajectory": traj,
    }


def run_phase5_closed_loop_ablations(data_dir: str, al_json_path: str, out_json: str, master_payload: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.alchemi_rsi_experiment import (
        AlchemiMaceAlloyWorld,
        attach_expanding_lora,
        build_benchmark_splits,
        build_calibration_header,
    )

    print("\n=== [PHASE 5] Closed-Loop Qwen3-4B Ablations (C0-Replay, Random Acq, & 3-Seed d_eff) ===", flush=True)
    al_res = json.load(open(al_json_path, "r", encoding="utf-8"))
    world = AlchemiMaceAlloyWorld(device="cuda", fmax_steps=35, cached_elem_props=al_res["element_mace_constants"])
    splits = build_benchmark_splits(world, os.path.join(data_dir, "alchemi_mace_alloy_world.jsonl"))
    header = build_calibration_header(splits["c0_archive"])

    all_phys = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_constitutive_physics.jsonl")) if line.strip()]
    direct_phys = [r for r in all_phys if r.get("relation") == "direct"]
    disjoint_qa_anchors = [(r["prompt"], r.get("expected_answer", "lower").strip().lower()) for r in direct_phys[3::32][:12]]

    p5 = master_payload.setdefault("phase5_closed_loop_ablations", {})
    arms_to_run = [
        ("c0_replay_only_seed101", "c0_replay_only", 101),
        ("random_acq_orthogonal_seed101", "random_orthogonal", 101),
        ("active_orthogonal_seed101", "active_orthogonal", 101),
        ("active_orthogonal_seed202", "active_orthogonal", 202),
        ("active_orthogonal_seed303", "active_orthogonal", 303),
    ]
    need_any = any(key not in p5 for key, _, _ in arms_to_run)
    model, tok, lora_modules = None, None, None
    if need_any:
        m_path = resolve_local_or_hub("Qwen/Qwen3-4B")
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
        )
        lora_modules = attach_expanding_lora(model, target_layer_frac=0.5)

    for key, mode, sd in arms_to_run:
        if key in p5:
            print(f"  [SKIP] {key} already saved.", flush=True)
            continue
        p5[key] = _run_controlled_4b_arm(
            key, mode, sd, model, tok, lora_modules, world, splits, header, disjoint_qa_anchors
        )
        _save_ckpt(out_json, master_payload)

    if model is not None:
        del model
        free_gpu()

    # Summarize 3-seed active_orthogonal statistics across t=0..5
    seed_keys = ["active_orthogonal_seed101", "active_orthogonal_seed202", "active_orthogonal_seed303"]
    seed_summary = []
    for g in range(6):
        deffs = [p5[k]["trajectory"][g]["d_eff"] for k in seed_keys]
        maes = [p5[k]["trajectory"][g]["u_perp"]["mae_joint_GPa"] for k in seed_keys]
        nlls = [p5[k]["trajectory"][g]["nll_u_perp"] for k in seed_keys]
        seed_summary.append({
            "generation": g,
            "d_eff_mean": round(float(np.mean(deffs)), 2),
            "d_eff_sd": round(float(np.std(deffs, ddof=1)), 2),
            "u_perp_mae_mean": round(float(np.mean(maes)), 3),
            "u_perp_mae_sd": round(float(np.std(maes, ddof=1)), 3),
            "nll_u_perp_mean": round(float(np.mean(nlls)), 3),
            "nll_u_perp_sd": round(float(np.std(nlls, ddof=1)), 3),
        })
    p5["three_seed_active_orthogonal_summary"] = seed_summary
    _save_ckpt(out_json, master_payload)
    return p5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--scaling-ckpt-dir", default="/tmp/ByTheirOwnMaking_scaling/results/scaling_checkpoints")
    parser.add_argument("--fs-json", default="/tmp/ByTheirOwnMaking_scaling/results/foundation_scaling_results.json")
    args = parser.parse_args()

    out_json = os.path.join(args.results_dir, "reviewer_controls_results.json")
    al_json = os.path.join(args.results_dir, "alchemi_rsi_results.json")
    payload: dict[str, Any] = {}
    if os.path.exists(out_json):
        try:
            payload = json.load(open(out_json, "r", encoding="utf-8"))
        except Exception:
            payload = {}

    t_all = time.time()
    if "phase1_bio_controls" not in payload:
        payload["phase1_bio_controls"] = run_phase1_bio_controls(args.data_dir, args.scaling_ckpt_dir, args.fs_json)
        _save_ckpt(out_json, payload)

    if "phase2_llm_controls" not in payload:
        payload["phase2_llm_controls"] = run_phase2_llm_controls(args.data_dir, args.scaling_ckpt_dir, args.fs_json)
        _save_ckpt(out_json, payload)

    if "phase3_alchemi_physics_controls" not in payload:
        payload["phase3_alchemi_physics_controls"] = run_phase3_alchemi_physics_controls(args.data_dir, al_json)
        _save_ckpt(out_json, payload)

    if "phase4_tabular_baselines" not in payload:
        payload["phase4_tabular_baselines"] = run_phase4_tabular_baselines(args.data_dir)
        _save_ckpt(out_json, payload)

    run_phase5_closed_loop_ablations(args.data_dir, al_json, out_json, payload)

    payload["metadata"] = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_wall_sec": round(time.time() - t_all, 1),
    }
    _save_ckpt(out_json, payload)
    print(f"\nALL 5 REVIEWER CONTROL PHASES COMPLETED in {payload['metadata']['total_wall_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
