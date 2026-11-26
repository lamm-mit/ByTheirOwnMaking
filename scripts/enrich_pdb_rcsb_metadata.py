"""
Enrich 30%-identity deduplicated RCSB PDB proteins with real macromolecular function,
enzyme class, and source organism metadata from the RCSB PDB GraphQL API, while strictly
scrubbing all secondary-structure, fold-topology, and crystallographic keywords.
"""

import json
import os
import re
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

FORBIDDEN_PATTERNS = [
    r"\b\d*[- ]?heli(?:x|ces|cal)\b",
    r"\b(?:beta|alpha)[ -]?(?:sheet|sheets|strand|strands|barrel|barrels|turn|turns|hairpin|sandwich|bundle|roll|propeller|meander|grasp|helix|helices)?\b",
    r"\b(?:sheet|sheets|strand|strands|barrel|barrels|coiled[- ]coil|coil|turns?|hairpin|bundle|sandwich|propeller|rossmann|globin|pleated)\b",
    r"\b(?:fold|folds|folding|topology|secondary structure|tertiary structure|quaternary)\b",
    r"\b(?:crystal(?:lographic|line)?|x[- ]ray|diffraction|nmr|solution structure|resolution|angstroms?|dssp)\b",
    r"[αβγ]",
]
COMPILED_FORBIDDEN = [re.compile(pat, flags=re.IGNORECASE) for pat in FORBIDDEN_PATTERNS]

AUDIT_SUBSTRINGS = [
    "helix", "helic", "sheet", "strand", "barrel", "coil", "hairpin",
    "rossmann", "propeller", "crystal", "diffraction", "angstrom", "dssp",
]


def scrub_structural_terms(text: str) -> str:
    if not text:
        return ""
    out = text
    for rx in COMPILED_FORBIDDEN:
        out = rx.sub(" ", out)
    # Remove standalone PDB IDs or chain/residue counts
    out = re.sub(r"\b\d+\s*(?:aa|residues?|amino acids?|kda|da)\b", " ", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip(" ,;:-.")
    return out


def fetch_rcsb_batch(pdb_ids: list[str]) -> dict[str, dict]:
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        struct_keywords {
          pdbx_keywords
          text
        }
        polymer_entities {
          rcsb_polymer_entity {
            pdbx_description
            pdbx_ec
          }
          rcsb_entity_source_organism {
            ncbi_scientific_name
          }
        }
      }
    }
    """
    out = {}
    batch_size = 100
    for i in range(0, len(pdb_ids), batch_size):
        chunk = pdb_ids[i : i + batch_size]
        payload = json.dumps({"query": query, "variables": {"ids": chunk}}).encode("utf-8")
        req = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "MIT-LAMM-Scaling-Benchmark/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for entry in (data.get("data", {}).get("entries") or []):
            if entry and entry.get("rcsb_id"):
                out[entry["rcsb_id"].upper()] = entry
    return out


def build_biological_description(entry: dict) -> str | None:
    if not entry:
        return None
    ents = entry.get("polymer_entities") or []
    descs = []
    orgs = []
    ecs = []
    for pe in ents[:2]:
        rpe = pe.get("rcsb_polymer_entity") or {}
        d = scrub_structural_terms(rpe.get("pdbx_description") or "")
        if d and d.lower() not in {"protein", "unknown", "hypothetical protein", "uncharacterized protein"}:
            descs.append(d)
        ec = (rpe.get("pdbx_ec") or "").strip()
        if ec:
            ecs.append(ec)
        for o in (pe.get("rcsb_entity_source_organism") or []):
            sci = scrub_structural_terms(o.get("ncbi_scientific_name") or "")
            if sci and sci not in orgs:
                orgs.append(sci)

    kw_obj = entry.get("struct_keywords") or {}
    kw1 = scrub_structural_terms(kw_obj.get("pdbx_keywords") or "")
    kw2 = scrub_structural_terms(kw_obj.get("text") or "")

    if not descs:
        return None

    parts = [f"Macromolecule: {'; '.join(descs[:2])}."]
    if orgs:
        parts.append(f"Organism: {orgs[0]}.")
    if kw1:
        parts.append(f"Biological classification: {kw1}.")
    if ecs:
        parts.append(f"Enzyme commission: {ecs[0]}.")
    elif kw2 and kw2.lower() != kw1.lower():
        parts.append(f"Functional keywords: {kw2}.")

    full = scrub_structural_terms(" ".join(parts))
    low = full.lower()
    if any(sub in low for sub in AUDIT_SUBSTRINGS):
        return None
    if len(full) < 35:
        return None
    return full


def main():
    in_path = os.path.join(DATA_DIR, "scaling_pdb_30dedup.jsonl")
    rows = [json.loads(line) for line in open(in_path, "r", encoding="utf-8")]
    all_ids = sorted({r["pdb_id"] for r in rows})
    print(f"Querying RCSB GraphQL for {len(all_ids)} unique 30%-deduplicated PDB entries...")
    meta_map = fetch_rcsb_batch(all_ids)
    print(f"Retrieved {len(meta_map)} entries from RCSB.")

    enriched = []
    for r in rows:
        desc = build_biological_description(meta_map.get(r["pdb_id"]))
        if desc is None:
            continue
        # Final strict assertion against any structural leakage
        low = desc.lower()
        for bad in AUDIT_SUBSTRINGS:
            assert bad not in low, f"Leakage {bad} in {desc}"
        r["bio_text"] = desc
        enriched.append(r)

    # Keep balanced fold classes in train (up to 600 = 150/class) and test (240 = 60/class)
    final_rows = []
    for split, per_fc in [("train", 150), ("test", 65)]:
        by_fc = {}
        for r in enriched:
            if r["split"] == split:
                by_fc.setdefault(r["fold_class"], []).append(r)
        for fc in ["all_alpha", "all_beta", "alpha_beta", "coil_mixed"]:
            sub = by_fc.get(fc, [])[:per_fc]
            final_rows.extend(sub)
            print(f"  {split:5s} | {fc:12s}: {len(sub)} proteins")

    out_path = os.path.join(DATA_DIR, "scaling_pdb_30dedup_rcsb.jsonl")
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r) + "\n")
    print(f"Saved {len(final_rows)} strictly audited PDB+RCSB proteins to {out_path}")
    for sample in final_rows[:3]:
        print("  Sample:", sample["pdb_id"], sample["fold_class"], "->", sample["bio_text"])


if __name__ == "__main__":
    main()
