"""
Deterministically curate the non-toy scientific, mathematical, constitutive-physics,
and crystallographic-protein benchmarks for the Foundation-Model Scaling Experiment.

All sources are real benchmark datasets with zero synthetic labels:
  1. MATH-500 (Hendrycks et al. / HuggingFaceH4): stratified pure-symbolic mathematical
     problems & step-by-step derivations across Levels 1-5 (no [asy] diagram dependencies).
  2. Peer-reviewed scientific mechanism passages (lamm-mit/scientific-sft-grpo-data +
     materials-heldout-v1): published DOI-backed causal scientific explanations.
  3. Balanced two-stage constitutive physical reasoning (relational_final_60): balanced
     across physical laws, numerical signs, and answer-option orderings (chance = 33.33%).
  4. 30%-sequence-identity deduplicated X-ray crystal structures (RCSB PDB splits30_dedup):
     disjoint train and test splits with experimental 8-state DSSP crystallographic labels.
"""

import glob
import json
import os
import random
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _latest_snapshot(pattern: str) -> str:
    matches = sorted(glob.glob(os.path.join(HF_HUB, pattern, "snapshots", "*")))
    if not matches:
        raise FileNotFoundError(f"No snapshot found for {pattern}")
    return matches[-1]


def build_math_and_science_benchmarks(seed: int = 42) -> dict:
    rng = random.Random(seed)

    # 1. Pure symbolic/text MATH-500 problems stratified across difficulty levels 1..5
    math_snap = _latest_snapshot("datasets--HuggingFaceH4--MATH-500")
    math_file = os.path.join(math_snap, "test.jsonl")
    by_level = {lvl: [] for lvl in range(1, 6)}
    with open(math_file, "r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if "[asy]" in row["problem"] or "[asy]" in row["solution"]:
                continue
            lvl = int(row["level"])
            if lvl in by_level:
                by_level[lvl].append(row)

    math_eval = []
    for lvl in range(1, 6):
        pool = sorted(by_level[lvl], key=lambda r: r["unique_id"])
        rng.shuffle(pool)
        # 25 per level = 125 stratified problems for generation + verification & NLL
        for item in pool[:25]:
            math_eval.append({
                "doc_id": item["unique_id"],
                "domain": "mathematics",
                "subject": item["subject"],
                "level": int(item["level"]),
                "problem": item["problem"].strip(),
                "solution": item["solution"].strip(),
                "answer": item["answer"].strip(),
                "full_text": f"Problem: {item['problem'].strip()}\n\nDerivation:\n{item['solution'].strip()}",
            })

    # 2. Peer-reviewed scientific mechanism & design passages (DOI-backed)
    sci_docs = []
    for sub_glob in [
        "datasets--lamm-mit--scientific-sft-grpo-data/snapshots/*/grpo/*.parquet",
        "datasets--lamm-mit--scientific-sft-grpo-data/snapshots/*/scientific_design_sft/*.parquet",
    ]:
        for pf in sorted(glob.glob(os.path.join(HF_HUB, sub_glob))):
            tbl = pq.read_table(pf)
            cols = set(tbl.column_names)
            for idx in range(tbl.num_rows):
                tid = str(tbl["task_id"][idx].as_py())
                if "reference_reasoning" in cols and "task" in cols:
                    task_txt = str(tbl["task"][idx].as_py()).strip()
                    reas_txt = str(tbl["reference_reasoning"][idx].as_py()).strip()
                    ans_txt = str(tbl["reference_answer"][idx].as_py()).strip()
                    txt = f"Scientific Question: {task_txt}\n\nCausal Mechanism:\n{reas_txt}\n\nConclusion: {ans_txt}"
                    sci_docs.append({
                        "doc_id": f"sci_mech_{tid}",
                        "domain": "science",
                        "full_text": txt,
                    })
                elif "completion" in cols and "prompt" in cols:
                    comp_raw = str(tbl["completion"][idx].as_py())
                    prompt_raw = str(tbl["prompt"][idx].as_py())
                    # Extract clean text content if stored as chat list repr
                    if "'content':" in comp_raw:
                        try:
                            import ast
                            p_list = ast.literal_eval(prompt_raw)
                            c_list = ast.literal_eval(comp_raw)
                            u_txt = next((m["content"] for m in p_list if m.get("role") == "user"), "")
                            a_txt = next((m["content"] for m in c_list if m.get("role") == "assistant"), "")
                            if len(u_txt) > 80 and len(a_txt) > 150:
                                sci_docs.append({
                                    "doc_id": f"sci_sft_{tid}",
                                    "domain": "science",
                                    "full_text": f"{u_txt.strip()}\n\n{a_txt.strip()}"[:2400],
                                })
                        except Exception:
                            pass

    # Deduplicate scientific docs and sample 125
    seen_ids = set()
    unique_sci = []
    for d in sci_docs:
        if d["doc_id"] not in seen_ids:
            seen_ids.add(d["doc_id"])
            unique_sci.append(d)
    rng.shuffle(unique_sci)
    sci_selected = unique_sci[:125]

    out_math = os.path.join(DATA_DIR, "scaling_math500_stratified.jsonl")
    with open(out_math, "w", encoding="utf-8") as fh:
        for r in math_eval:
            fh.write(json.dumps(r) + "\n")

    out_corpus = os.path.join(DATA_DIR, "scaling_nll_corpus.jsonl")
    with open(out_corpus, "w", encoding="utf-8") as fh:
        for r in math_eval:
            fh.write(json.dumps({
                "doc_id": r["doc_id"],
                "domain": "mathematics",
                "level": r["level"],
                "text": r["full_text"],
            }) + "\n")
        for r in sci_selected:
            fh.write(json.dumps({
                "doc_id": r["doc_id"],
                "domain": "science",
                "level": 0,
                "text": r["full_text"],
            }) + "\n")

    # 3. Constitutive physical reasoning benchmark (relational_final_60, balanced)
    mech_snap = _latest_snapshot("datasets--lamm-mit--gemma4-materials-mechanism-prompts")
    rel_path = os.path.join(mech_snap, "data", "relational_final_60.jsonl")
    rel_rows = []
    with open(rel_path, "r", encoding="utf-8") as fh:
        for line in fh:
            rel_rows.append(json.loads(line))

    # Group by (law_id, numeric_direction, answer_order) for exact balance
    groups = {}
    for r in rel_rows:
        key = (r["law_id"], str(r["numeric_direction"]), r["answer_order"])
        groups.setdefault(key, []).append(r)

    balanced_rel = []
    for key in sorted(groups.keys()):
        items = sorted(groups[key], key=lambda x: x["row_id"])
        # Take up to 4 per stratum
        for it in items[:4]:
            balanced_rel.append({
                "row_id": it["row_id"],
                "law_id": it["law_id"],
                "relation": it["relation"],
                "numeric_direction": int(it["numeric_direction"]),
                "answer_order": it["answer_order"],
                "prompt": it["user_prompt"],
                "expected_answer": it["expected_answer"].strip().lower(),
            })

    out_rel = os.path.join(DATA_DIR, "scaling_constitutive_physics.jsonl")
    with open(out_rel, "w", encoding="utf-8") as fh:
        for r in balanced_rel:
            fh.write(json.dumps(r) + "\n")

    return {
        "math_eval_count": len(math_eval),
        "sci_corpus_count": len(sci_selected),
        "constitutive_count": len(balanced_rel),
    }


def build_pdb_30dedup_split(seed: int = 42) -> dict:
    rng = random.Random(seed)
    pdb_snap = _latest_snapshot("datasets--lamm-mit--protein_secondary_structure_from_PDB_splits30_dedup")

    def _load_split(parquet_name: str, target_n: int) -> list[dict]:
        tbl = pq.read_table(os.path.join(pdb_snap, "data", parquet_name))
        rows = []
        seen_pdb = set()
        for i in range(tbl.num_rows):
            pdb_id = str(tbl["PDB_ID"][i].as_py()).strip().upper()
            seq = str(tbl["Sequence"][i].as_py()).strip().upper()
            ss = str(tbl["Secondary_structure"][i].as_py()).strip()
            if len(pdb_id) != 4 or pdb_id in seen_pdb:
                continue
            if not (64 <= len(seq) <= 450) or len(seq) != len(ss):
                continue
            if any(c not in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
                continue
            ah = float(tbl["AH"][i].as_py())
            bs = float(tbl["BS"][i].as_py())
            turn = float(tbl["T"][i].as_py())
            unstr = float(tbl["UNSTRUCTURED"][i].as_py())
            h310 = float(tbl["310HELIX"][i].as_py())
            bend = float(tbl["BEND"][i].as_py())

            if ah >= 0.40 and bs < 0.10:
                fold_class = "all_alpha"
            elif bs >= 0.30 and ah < 0.12:
                fold_class = "all_beta"
            elif ah >= 0.18 and bs >= 0.15:
                fold_class = "alpha_beta"
            else:
                fold_class = "coil_mixed"

            seen_pdb.add(pdb_id)
            rows.append({
                "pdb_id": pdb_id,
                "sequence": seq,
                "dssp8": ss,
                "length": len(seq),
                "AH": round(ah, 6),
                "BS": round(bs, 6),
                "T": round(turn, 6),
                "UNSTRUCTURED": round(unstr, 6),
                "310HELIX": round(h310, 6),
                "BEND": round(bend, 6),
                "fold_class": fold_class,
            })

        # Stratify evenly across the 4 structural fold classes
        by_fc = {}
        for r in rows:
            by_fc.setdefault(r["fold_class"], []).append(r)
        per_fc = target_n // 4
        selected = []
        for fc in ["all_alpha", "all_beta", "alpha_beta", "coil_mixed"]:
            pool = sorted(by_fc.get(fc, []), key=lambda x: x["pdb_id"])
            rng.shuffle(pool)
            selected.extend(pool[:per_fc])
        return selected

    train_rows = _load_split("train-00000-of-00001.parquet", 800)
    test_rows = _load_split("test-00000-of-00001.parquet", 360)

    # Ensure zero PDB_ID overlap across train/test (in addition to <30% seq identity)
    train_ids = {r["pdb_id"] for r in train_rows}
    test_rows = [r for r in test_rows if r["pdb_id"] not in train_ids]

    out_pdb = os.path.join(DATA_DIR, "scaling_pdb_30dedup.jsonl")
    with open(out_pdb, "w", encoding="utf-8") as fh:
        for r in train_rows:
            r["split"] = "train"
            fh.write(json.dumps(r) + "\n")
        for r in test_rows:
            r["split"] = "test"
            fh.write(json.dumps(r) + "\n")

    return {"pdb_train": len(train_rows), "pdb_test": len(test_rows)}


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    stats1 = build_math_and_science_benchmarks(seed=42)
    stats2 = build_pdb_30dedup_split(seed=42)
    print("Prepared scaling benchmarks:", json.dumps({**stats1, **stats2}, indent=2))
