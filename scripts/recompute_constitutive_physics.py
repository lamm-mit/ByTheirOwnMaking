"""
Fast, truncation-free evaluation of the 240 balanced constitutive-physics strata
across Qwen3 (0.6B -> 32B) using both:
  1. Exact candidate log-likelihood over {'higher', 'lower', 'unchanged'} at the
     assistant response boundary (immune to preamble formatting / token-limit truncation).
  2. Untruncated greedy generation (max_new_tokens=64) parsing the final answer word.
Updates llm_*.json checkpoints and results/foundation_scaling_results.json in place.
"""

from __future__ import annotations

import json
import os
import re
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.foundation_scaling_experiment import QWEN3_LADDER, free_gpu, resolve_local_or_hub
from src.scaling_utils import bootstrap_mean_ci

OPTIONS = ["higher", "lower", "unchanged"]


def eval_constitutive_for_model(spec: dict, rel_240: list[dict]) -> dict:
    model_path = resolve_local_or_hub(spec["repo"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).eval()

    prompts = []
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
        prompts.append(rp)

    # 1. Exact sequence log-likelihood of each option ("higher", "lower", "unchanged")
    opt_token_seqs = {
        opt: tokenizer.encode(opt, add_special_tokens=False) for opt in OPTIONS
    }

    logprob_preds = []
    tokenizer.padding_side = "right"
    with torch.inference_mode():
        for idx, p_txt in enumerate(prompts):
            p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
            cand_seqs = [p_ids + opt_token_seqs[opt] for opt in OPTIONS]
            max_l = max(len(s) for s in cand_seqs)
            inp = torch.full((3, max_l), tokenizer.pad_token_id, dtype=torch.long, device="cuda")
            attn = torch.zeros((3, max_l), dtype=torch.long, device="cuda")
            for c_i, s in enumerate(cand_seqs):
                inp[c_i, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                attn[c_i, :len(s)] = 1
            logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()
            log_probs = F.log_softmax(logits, dim=-1)

            scores = []
            base_len = len(p_ids)
            for c_i, opt in enumerate(OPTIONS):
                oseq = opt_token_seqs[opt]
                lp = sum(float(log_probs[c_i, base_len - 1 + k, oseq[k]].item()) for k in range(len(oseq)))
                scores.append(lp)
            logprob_preds.append(OPTIONS[int(np.argmax(scores))])

    # 2. Untruncated greedy generation (max_new_tokens=64) extracting last occurrence of option word
    tokenizer.padding_side = "left"
    eos_ids = model.generation_config.eos_token_id or tokenizer.eos_token_id
    gen_preds = []
    bs = spec["gen_bs"]
    with torch.inference_mode():
        for i in range(0, len(prompts), bs):
            batch_p = prompts[i : i + bs]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                use_cache=True,
            )
            txts = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
            for t in txts:
                matches = re.findall(r"\b(higher|lower|unchanged)\b", t.lower())
                gen_preds.append(matches[-1] if matches else None)

    def _score(preds: list[str | None]) -> dict:
        hits, d_hits, i_hits = [], [], []
        by_case = {}
        for r, pr in zip(rel_240, preds):
            ok = 1.0 if pr == r["expected_answer"] else 0.0
            hits.append(ok)
            if r["relation"] == "direct":
                d_hits.append(ok)
            else:
                i_hits.append(ok)
            by_case.setdefault((r["law_id"], r["numeric_direction"]), {})[r["answer_order"]] = pr
        cons = [
            1.0 if len(v) == 2 and len(set(v.values())) == 1 and None not in v.values() else 0.0
            for v in by_case.values()
        ]
        m, lo, hi = bootstrap_mean_ci(hits, seed=42)
        return {
            "n": len(rel_240),
            "chance": 1.0 / 3.0,
            "accuracy": m,
            "ci95": [lo, hi],
            "direct_acc": float(np.mean(d_hits)),
            "inverse_acc": float(np.mean(i_hits)),
            "order_consistency": float(np.mean(cons)),
        }

    gen_res = _score(gen_preds)
    lp_res = _score(logprob_preds)
    # Primary metric uses untruncated greedy generation if >90% parsed, with exact logprob reported alongside
    parsed_rate = float(np.mean([p is not None for p in gen_preds]))
    primary = dict(gen_res if parsed_rate >= 0.90 else lp_res)
    primary["parsed_rate_gen64"] = parsed_rate
    primary["logprob_constrained"] = lp_res
    primary["greedy_gen64"] = gen_res

    print(
        f"  [{spec['label']:>4s}] Gen64={gen_res['accuracy']*100:.1f}% (parsed={parsed_rate*100:.0f}%, "
        f"direct={gen_res['direct_acc']*100:.1f}%, inv={gen_res['inverse_acc']*100:.1f}%) | "
        f"LogProb={lp_res['accuracy']*100:.1f}%",
        flush=True,
    )
    del model
    free_gpu()
    return primary


def main():
    data_dir = os.path.join(ROOT, "data")
    res_dir = os.path.join(ROOT, "results")
    ckpt_dir = os.path.join(res_dir, "scaling_checkpoints")

    rel_all = [json.loads(line) for line in open(os.path.join(data_dir, "scaling_constitutive_physics.jsonl"))]
    seen = set()
    rel_240 = []
    for r in rel_all:
        k = (r["law_id"], r["numeric_direction"], r["answer_order"])
        if k not in seen:
            seen.add(k)
            rel_240.append(r)

    main_json = os.path.join(res_dir, "foundation_scaling_results.json")
    full = json.load(open(main_json, "r", encoding="utf-8"))
    by_tag = {m["tag"]: m for m in full["llm_ladder"]}

    for spec in QWEN3_LADDER:
        c_res = eval_constitutive_for_model(spec, rel_240)
        by_tag[spec["tag"]]["constitutive_physics"] = c_res
        jf = os.path.join(ckpt_dir, f"llm_{spec['tag']}.json")
        with open(jf, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(by_tag[spec["tag"]], indent=2))

    with open(main_json, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(full, indent=2))
    print("Updated foundation_scaling_results.json and all checkpoints cleanly!")


if __name__ == "__main__":
    main()
