"""
Experiment v5.0: Autonomous / Emergent Agent Role Differentiation
("By Their Own Making") on the 8-Regime, 840-Supercell 3D `NVIDIA ALCHEMI` + `MACE-MP-0`
Materials World with `Shared Orthogonal LoRA` (`Qwen/Qwen3-4B`).

Directly tests Prof. Buehler's next-step hypothesis following the v4.0 1-to-128 scaling study:
  Can an initially undifferentiated multi-agent swarm inspect the shared empirical residual
  ledger + stigmergic peer whiteboard and AUTONOMOUSLY invent its own division of labor
  (both guild ratios and 1-sentence specialist physics charters), with ZERO human-authored
  `MICRO_SPECIALIST_LENSES` / `THEO_SPECIALIST_LENSES` and ZERO fixed `1:3:3:1` quotas?

Three Controlled Arms on Locked `swarm_splits_840.pkl` (`seed = 101`, `T = 6` rounds, `24` ALCHEMI sims/round):
  1. `emergent_stigmergic_orth_lora` (`N in {8, 16, 32, 64, 128}`):
     - Full decentralized stigmergic self-differentiation + domain-agnostic charter-overlap
       niche repulsion + unified `Shared Orthogonal LoRA` consolidating both verified Python
       discoveries and `dBIC`-winning self-authored charters.
  2. `emergent_no_board_orth_lora` (`N in {16, 64}`):
     - Isolated self-differentiation control: agents read the exact same residual ledger and
       author their own `(ROLE, CHARTER)`, but CANNOT see peer claims on the stigmergic
       whiteboard (testing whether stigmergic visibility prevents role crowding/groupthink).
  3. `emergent_specialized_weights_lora` (`N in {16, 64}`):
     - Weight-differentiation control: identical stigmergic self-differentiation and shared
       verified Python libraries, but each guild (`EXP`, `MICRO`, `THEO`, `PRED`) updates its
       OWN separate `OrthogonalExpandingLoRALinear` branch rather than one unified shared brain.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v3")
V2_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v2")
for _p in (SCRIPT_DIR, V3_DIR, V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_multiagent_alchemi_rsi import (
    BCC_METALS,
    BOX_3_RE,
    FCC_METALS,
    MACRO_FEATURE_NAMES,
    OpenCrystalMaceWorld,
    OrthogonalExpandingLoRALinear,
    _ast_is_safe,
    _coupled_design_matrix,
    _exec_with_timeout,
    attach_expanding_lora,
    canonicalize_spec,
    compute_feature_matrix,
    eval_descriptor_on_records,
    format_crystal_target,
    free_gpu,
    random_open_crystal_specs,
    resolve_local_or_hub,
    save_atomic_json,
)

try:
    from run_multiagent_alchemi_v3 import (
        DE_SCALE_GPA_EQ,
        EXP_PREFILL,
        INV_PREFILL,
        MICRO_PREFILL,
        _preflight_descriptor_isolated,
        build_collective_header_v3,
        build_symbolic_design,
        compute_full_coordinate_matrix,
        compute_stationary_addon_strings,
        cv_residual_bic_3d,
        eval_invariant_on_matrix,
        evaluate_accumulated_symbolic_law_ood,
        evaluate_neural_split_v3,
        extract_clean_func_code,
        fast_batched_chat_generate,
        format_crystal_query_v3,
        train_all4_agents_orthogonal_lora,
    )
except ImportError:
    from multiagent_alchemi_v3 import (
        DE_SCALE_GPA_EQ,
        EXP_PREFILL,
        INV_PREFILL,
        MICRO_PREFILL,
        _preflight_descriptor_isolated,
        build_collective_header_v3,
        build_symbolic_design,
        compute_full_coordinate_matrix,
        compute_stationary_addon_strings,
        cv_residual_bic_3d,
        eval_invariant_on_matrix,
        evaluate_accumulated_symbolic_law_ood,
        evaluate_neural_split_v3,
        extract_clean_func_code,
        fast_batched_chat_generate,
        format_crystal_query_v3,
        train_all4_agents_orthogonal_lora,
    )


# ==============================================================================
# 1. Domain-Agnostic Lexical Niche Distance & LoRA Guild State Snapshot Helpers
# ==============================================================================

BOILERPLATE_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "using", "use", "write", "compute", "feature", "invariant", "propose", "protocols",
    "function", "python", "return", "float", "scalar", "value", "values", "crystal",
    "crystals", "supercell", "supercells", "alloy", "alloys", "model", "predict",
    "prediction", "predictions", "residual", "residuals", "error", "errors", "focus",
    "target", "explore", "test", "new", "novel", "one", "single", "dict", "key", "keys",
    "agent", "role", "charter", "guild", "alchemi", "stress", "energy", "gpa", "mev",
}

ROLE_DESCRIPTIONS = {
    "EXP": (
        "EXP (Active Experimentalist): Design `propose_protocols(rng) -> list[dict]` selecting unexplored "
        "alloy compositions, lattices (`fcc`/`bcc`), defect counts (`n_vac`, `n_int`, `sro_bias`, `slip_frac`), "
        "and `strain_6` tensors where current predictions fail."
    ),
    "MICRO": (
        "MICRO (3D Geometry Probe Inventor): Write `compute_feature(s) -> float` using ONLY input geometry "
        "keys in `s` (`pos`, `frac`, `cell`, `dist_mat`, `r_cov`, `b0_atom`, `g0_atom`, `a0_ref`, `n_atoms`, "
        "`n_sites_ideal`, `strain_6`; NEVER target labels `sigma_*` or `dE_relax`)."
    ),
    "THEO": (
        "THEO (Symbolic Law Theorist): Write `compute_invariant(d) -> float` using ONLY scalar coordinate "
        "keys in `d` (`B0_mix`, `G0_mix`, `eps_vol`, `gamma_oct`, `net_deficit`, plus any active `phi_k`; "
        "NEVER `strain_6`, `dist_mat`, or `dE_relax`)."
    ),
    "PRED": (
        "PRED (Constitutive Predictor): Calibrate direct forward neural inference of `(sigma_hyd, sigma_vm, dE_relax)` "
        "across equilibrium and defective crystals."
    ),
}


def extract_charter_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z0-9_]{3,}", text.lower())
    return {t for t in toks if t not in BOILERPLATE_STOPWORDS}


def charter_jaccard(c1: str, c2: str) -> float:
    s1, s2 = extract_charter_tokens(c1), extract_charter_tokens(c2)
    if not s1 or not s2:
        return 1.0 if c1.strip().lower() == c2.strip().lower() else 0.0
    inter = len(s1 & s2)
    union = len(s1 | s2)
    return float(inter) / float(max(1, union))


def snapshot_lora_state(lora_mods: list[OrthogonalExpandingLoRALinear]) -> list[dict[str, Any]]:
    snap = []
    for w in lora_mods:
        snap.append({
            "A_list": [a.detach().cpu().clone() for a in w.A_list],
            "B_list": [b.detach().cpu().clone() for b in w.B_list],
            "Q_frozen": w.Q_frozen.detach().cpu().clone(),
            "active_baked": bool(w._active_baked),
            "orthogonal_mode": bool(w.orthogonal_mode),
        })
    return snap


def restore_lora_state(lora_mods: list[OrthogonalExpandingLoRALinear], snap: list[dict[str, Any]]) -> None:
    for w, st in zip(lora_mods, snap):
        dev = w.base_layer.weight.device
        w.A_list = nn.ParameterList([
            nn.Parameter(t.to(device=dev, dtype=torch.float32), requires_grad=False)
            for t in st["A_list"]
        ])
        w.B_list = nn.ParameterList([
            nn.Parameter(t.to(device=dev, dtype=torch.float32), requires_grad=False)
            for t in st["B_list"]
        ])
        w.Q_frozen = st["Q_frozen"].to(device=dev, dtype=torch.float32)
        w._active_baked = st["active_baked"]
        w.orthogonal_mode = st["orthogonal_mode"]
        if len(w.A_list) > 0 and not w._active_baked:
            w.A_list[-1].requires_grad = True
            w.B_list[-1].requires_grad = True
        w._rebuild_frozen_cache()


# ==============================================================================
# 2. Stage A: Decentralized Empirical Residual Ledger & Stigmergic Self-Differentiation
# ==============================================================================

def summarize_code_oneline(code: str) -> str:
    lines = [ln.strip() for ln in code.strip().splitlines() if ln.strip() and not ln.strip().startswith(("import ", "def "))]
    joined = "; ".join(lines)
    return joined[:120] + ("..." if len(joined) > 120 else "")


def build_empirical_residual_ledger(
    observed: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    rnd: int,
    n_rounds: int,
    prev_yield: dict[str, Any] | None,
) -> str:
    X_obs, names_mp = compute_feature_matrix(observed, desc_library)
    D_obs = build_symbolic_design(X_obs, names_mp, inv_library)
    _, cv_r2 = cv_residual_bic_3d(D_obs, observed, p_complexity=D_obs.shape[1])

    # Fit current linear/symbolic ridge predictor on observed to surface worst unexplained crystals
    Y_obs = np.column_stack([
        [r["sigma_hyd_GPa"] for r in observed],
        [r["sigma_vm_GPa"] for r in observed],
        [DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in observed],
    ])
    mu = D_obs.mean(axis=0, keepdims=True)
    sd = D_obs.std(axis=0, keepdims=True) + 1e-7
    Ps = np.column_stack([np.clip((D_obs - mu) / sd, -6.0, 6.0), np.ones(len(observed))])
    reg = 2.0 * np.eye(Ps.shape[1])
    reg[-1, -1] = 1e-6
    W = np.linalg.solve(Ps.T @ Ps + reg, Ps.T @ Y_obs)
    res_mat = Y_obs - (Ps @ W)
    err_norm = np.linalg.norm(res_mat, axis=1)
    worst_idx = np.argsort(-err_norm)[:4]

    lines = [
        f"=== SHARED EMPIRICAL DISCOVERY LEDGER (Round {rnd}/{n_rounds}) ===",
        f"Observed 3D supercells: {len(observed)} | Active 3D probes phi_k: {len(desc_library)} | Active nonlinear laws psi_m: {len(inv_library)}",
        f"Current cross-validated 3D symbolic R2 = {cv_r2:.3f} (unexplained residual variance = {max(0.0, 1.0 - cv_r2):.3f})",
    ]
    if prev_yield is not None:
        lines.append(
            f"Previous round empirical yield: MICRO accepted {prev_yield['mic_acc']}/{prev_yield['mic_n']} probes "
            f"(max dBIC={prev_yield['mic_max_dbic']:+.1f}); THEO accepted {prev_yield['theo_acc']}/{prev_yield['theo_n']} laws "
            f"(max dBIC={prev_yield['theo_max_dbic']:+.1f}); EXP mean non-Hookean surprise={prev_yield['exp_surp']:.2f} GPa."
        )

    if desc_library:
        lines.append("Active 3D probes phi_k (already discovered - DO NOT duplicate):")
        for d in desc_library[-6:]:
            lines.append(f"  - {d['name']} (dBIC=+{d['delta_bic']:.1f}): {summarize_code_oneline(d['code'])}")
    else:
        lines.append("Active 3D probes phi_k: NONE YET (0/12; macro coordinates miss all local 3D atomic geometry).")

    if inv_library:
        lines.append("Active nonlinear symbolic laws psi_m (already discovered - DO NOT duplicate):")
        for x in inv_library[-6:]:
            lines.append(f"  - {x['name']} (dBIC=+{x['delta_bic']:.1f}): {summarize_code_oneline(x['code'])}")
    else:
        lines.append("Active nonlinear symbolic laws psi_m: NONE YET (only linear Hooke terms active).")

    lines.append("Highest-residual observed 3D crystals (observable inputs vs. unexplained ALCHEMI residuals):")
    for idx in worst_idx:
        r = observed[int(idx)]
        s = r["_struct_3d"]
        comp_s = ",".join([f"{k}:{v:.2f}" for k, v in r["spec"]["composition"].items()])
        s6 = [round(float(x), 3) for x in r["spec"]["strain_6"]]
        dh, dv, de = float(res_mat[idx, 0]), float(res_mat[idx, 1]), float(res_mat[idx, 2] / DE_SCALE_GPA_EQ)
        lines.append(
            f"  * {r['spec']['lattice'].upper()}({comp_s}) N_atoms={s['n_atoms']}/{s['n_sites_ideal']} "
            f"strain_6={s6} -> Residual err: d_hyd={dh:+.2f} GPa, d_vm={dv:+.2f} GPa, d_dE={de:+.1f} meV/atom"
        )
    return "\n".join(lines)


def parse_role_and_charter(raw_txt: str, fallback_role: str) -> tuple[str, str]:
    txt = raw_txt.strip()
    # Expected prefill starts with "ROLE: "
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    first_ln = lines[0] if lines else ""
    m_role = re.search(r"\b(EXP|EXPERIMENT\w*|MICRO\w*|3D\w*|PROBE\w*|THEO\w*|SYMBOL\w*|LAW\w*|INV\w*|PRED\w*|CALIB\w*)\b", first_ln.upper())
    role = fallback_role
    if m_role:
        tok = m_role.group(1)
        if tok.startswith(("EXP",)):
            role = "EXP"
        elif tok.startswith(("MICRO", "3D", "PROBE")):
            role = "MICRO"
        elif tok.startswith(("THEO", "SYMBOL", "LAW", "INV")):
            role = "THEO"
        elif tok.startswith(("PRED", "CALIB")):
            role = "PRED"

    charter = ""
    m_ch = re.search(r"CHARTER\s*:\s*(.+)", txt, flags=re.IGNORECASE)
    if m_ch:
        charter = m_ch.group(1).strip().splitlines()[0].strip()
    elif len(lines) >= 2:
        charter = re.sub(r"^[-\*\d\.\)\s]+", "", lines[1]).strip()
    elif "|" in first_ln:
        charter = first_ln.split("|", 1)[1].strip()
    elif ":" in first_ln:
        after = first_ln.split(":", 1)[1].strip()
        after = re.sub(r"^(EXP|MICRO|THEO|PRED)\b[\s\-:,\|]*", "", after, flags=re.IGNORECASE).strip()
        charter = after

    charter = charter.strip("\"'` ")
    if len(charter) > 180:
        charter = charter[:180].rsplit(" ", 1)[0]
    if len(charter) < 8:
        charter = f"Investigate unexplained 3D constitutive residuals via {role} analysis."
    return role, charter


def run_autonomous_role_differentiation(
    model,
    tokenizer,
    ledger_str: str,
    hall_of_fame: list[str],
    n_agents: int,
    rnd: int,
    use_stigmergic_board: bool,
    seed: int,
    use_scarcity: bool = False,
    n_desc_active: int = 0,
    n_inv_active: int = 0,
) -> dict[str, Any]:
    """
    Decentralized Stage-A Self-Differentiation:
      Every agent starts undifferentiated, inspects `ledger_str` (and, when `use_stigmergic_board=True`,
      the live Round-`rnd` stigmergic whiteboard of peer role counts & claimed charters), and outputs
      its own `ROLE` in `{EXP, MICRO, THEO, PRED}` and 1-sentence specialist `CHARTER`.
    """
    rng = np.random.default_rng(seed * 131 + rnd * 17)
    # 4 stigmergic waves across any swarm size N (keeps Stage A fast even at N=128!)
    wave_size = max(4, (n_agents + 3) // 4) if use_stigmergic_board else min(32, n_agents)

    claimed_counts = {"EXP": 0, "MICRO": 0, "THEO": 0, "PRED": 0}
    board_entries: list[dict[str, Any]] = []
    stage_a_prompts: list[str] = []
    n_collisions_resolved = 0

    all_roles = ["EXP", "MICRO", "THEO", "PRED"]
    prefill = "ROLE: "

    torch.manual_seed(seed * 997 + rnd * 31)
    for w_start in range(0, n_agents, wave_size):
        w_n = min(wave_size, n_agents - w_start)
        prompts_w = []
        fallbacks_w = []

        for j in range(w_n):
            perm = rng.permutation(all_roles).tolist()
            fallbacks_w.append(perm[0])
            opts_block = "\n".join([f"  - {ROLE_DESCRIPTIONS[r_k]}" for r_k in perm])

            board_section = ""
            if use_stigmergic_board:
                tot_so_far = len(board_entries)
                recent_claims = "\n".join(
                    [f"  * [{e['role']}] {e['charter']}" for e in board_entries[-10:]]
                ) or "  * (Whiteboard empty - you are in Wave 1 of Round " + str(rnd) + ".)"
                hof_txt = (
                    "\nPrior dBIC-winning self-authored charters:\n"
                    + "\n".join([f"  + {h}" for h in hall_of_fame[-4:]])
                    if hall_of_fame else ""
                )
                scarcity_line = ""
                if use_scarcity:
                    cap_q = max(2.0, n_agents / 4.0)
                    b_raw = {
                        "EXP":   1.05 / (1.0 + claimed_counts["EXP"] / cap_q),
                        "MICRO": (1.75 if n_desc_active < 5 else 1.0) / (1.0 + claimed_counts["MICRO"] / cap_q),
                        "THEO":  (0.90 if n_desc_active == 0 else 1.35) / (1.0 + claimed_counts["THEO"] / cap_q),
                        "PRED":  0.85 / (1.0 + claimed_counts["PRED"] / cap_q),
                    }
                    scarcity_line = (
                        "Open-niche scarcity bounties (higher = neglected high-value guild): "
                        + ", ".join([f"{gk}={bv:.2f}" for gk, bv in b_raw.items()])
                        + "\n"
                    )
                board_section = (
                    f"\n=== LIVE STIGMERGIC WHITEBOARD ({tot_so_far}/{n_agents} peers assigned in Round {rnd}) ===\n"
                    f"Current guild counts: EXP={claimed_counts['EXP']}, MICRO={claimed_counts['MICRO']}, "
                    f"THEO={claimed_counts['THEO']}, PRED={claimed_counts['PRED']}\n"
                    f"{scarcity_line}"
                    f"Recent peer charters already claimed (DO NOT duplicate; claim an orthogonal niche):\n{recent_claims}{hof_txt}\n"
                )

            p_txt = (
                "You are an autonomous scientist in a decentralized materials discovery swarm.\n"
                "No human coordinator assigns your role. Inspect the shared residual ledger"
                + (" and peer whiteboard" if use_stigmergic_board else "")
                + ", decide which guild has the highest marginal value right now, and self-differentiate.\n\n"
                f"{ledger_str}\n"
                f"{board_section}\n"
                "Available guild actions (choose ONE):\n"
                f"{opts_block}\n\n"
                "Output EXACTLY two lines (no markdown, no extra commentary):\n"
                "ROLE: <EXP or MICRO or THEO or PRED>\n"
                "CHARTER: <1 concise sentence specifying your distinct action plan using ONLY valid input keys of that guild>"
            )
            prompts_w.append(p_txt)

        gc.collect()
        torch.cuda.empty_cache()
        outs_w = fast_batched_chat_generate(
            model, tokenizer, prompts_w, prefill=prefill, max_new_tokens=56, temperature=0.92, bs=24
        )

        parsed_w = []
        retry_indices = []
        retry_prompts = []

        max_guild_cap = max(2, int(0.36 * n_agents))
        for j, raw in enumerate(outs_w):
            role_j, charter_j = parse_role_and_charter(raw, fallbacks_w[j])
            collided_with = None
            overcrowded = False
            live_c_now = dict(claimed_counts)
            for pw in parsed_w:
                live_c_now[pw[0]] += 1

            if use_stigmergic_board:
                if use_scarcity and live_c_now[role_j] >= max_guild_cap:
                    overcrowded = True
                same_role_peers = [e["charter"] for e in board_entries if e["role"] == role_j] + [
                    pw[1] for pw in parsed_w if pw[0] == role_j
                ]
                for peer_c in same_role_peers:
                    if charter_jaccard(charter_j, peer_c) >= 0.35:
                        collided_with = peer_c
                        break
            parsed_w.append([role_j, charter_j, False, prompts_w[j]])
            if collided_with is not None or overcrowded:
                retry_indices.append(j)
                open_guilds = [g for g in all_roles if live_c_now[g] < max_guild_cap] or all_roles
                if overcrowded:
                    # Pick least-crowded high-scarcity guild as fallback if model ignores cap
                    cap_q = max(2.0, n_agents / 4.0)
                    b_now = {
                        "EXP":   1.05 / (1.0 + live_c_now["EXP"] / cap_q),
                        "MICRO": (1.75 if n_desc_active < 5 else 1.0) / (1.0 + live_c_now["MICRO"] / cap_q),
                        "THEO":  (0.90 if n_desc_active == 0 else 1.35) / (1.0 + live_c_now["THEO"] / cap_q),
                        "PRED":  0.85 / (1.0 + live_c_now["PRED"] / cap_q),
                    }
                    fallbacks_w[j] = max(open_guilds, key=lambda g: b_now[g])
                    retry_prompts.append(
                        prompts_w[j]
                        + f"\n\nECOLOGICAL SCARCITY NOTICE: Guild `{role_j}` has reached carrying capacity ({live_c_now[role_j]}/{n_agents} agents). "
                        f"Open under-supplied guilds right now: {open_guilds} (highest scarcity: `{fallbacks_w[j]}`). "
                        f"Choose ONE open guild from {open_guilds} and write a concrete 1-sentence charter using ONLY valid input keys of that guild."
                    )
                else:
                    over_toks = sorted(extract_charter_tokens(charter_j) & extract_charter_tokens(collided_with))[:6]
                    retry_prompts.append(
                        prompts_w[j]
                        + f"\n\nSTIGMERGIC COLLISION NOTICE: Guild `{role_j}` already has a peer charter covering keywords {over_toks}. "
                        f"Live guild counts now: EXP={live_c_now['EXP']}, MICRO={live_c_now['MICRO']}, THEO={live_c_now['THEO']}, PRED={live_c_now['PRED']}. "
                        "Do NOT repeat those keywords: switch to an under-represented guild OR formulate a completely different mechanism using other valid input keys."
                    )

        if retry_prompts:
            outs_retry = fast_batched_chat_generate(
                model, tokenizer, retry_prompts, prefill=prefill, max_new_tokens=56, temperature=0.98, bs=24
            )
            for idx_j, raw_r, r_prompt in zip(retry_indices, outs_retry, retry_prompts):
                r_new, c_new = parse_role_and_charter(raw_r, fallbacks_w[idx_j])
                if use_scarcity:
                    live_check = dict(claimed_counts)
                    for k_p, pw in enumerate(parsed_w):
                        if k_p != idx_j:
                            live_check[pw[0]] += 1
                    if live_check[r_new] >= max_guild_cap:
                        # Redirect role to highest-scarcity open guild and prompt 1 clean charter line if needed
                        r_new = fallbacks_w[idx_j]
                        c_new = f"Explore unoccupied {r_new} niche on high-residual alloy structures using valid {r_new} inputs."
                parsed_w[idx_j] = [r_new, c_new, True, r_prompt]
                n_collisions_resolved += 1

        for j, (r_fin, c_fin, was_repelled, p_used) in enumerate(parsed_w):
            claimed_counts[r_fin] += 1
            board_entries.append({
                "agent_id": w_start + j,
                "role": r_fin,
                "charter": c_fin,
                "repelled_retry": was_repelled,
            })
            stage_a_prompts.append(p_used)

    # Compute pairwise lexical charter diversity across all N agents (`1 - mean_jaccard`)
    if len(board_entries) >= 2:
        j_vals = []
        for a_i in range(len(board_entries)):
            for b_i in range(a_i + 1, len(board_entries)):
                j_vals.append(charter_jaccard(board_entries[a_i]["charter"], board_entries[b_i]["charter"]))
        mean_charter_div = float(1.0 - np.mean(j_vals))
    else:
        mean_charter_div = 1.0

    unique_charters = len({(e["role"], e["charter"].lower()) for e in board_entries})
    return {
        "counts": claimed_counts,
        "fractions": {k: round(claimed_counts[k] / float(max(1, n_agents)), 4) for k in all_roles},
        "entries": board_entries,
        "stage_a_prompts": stage_a_prompts,
        "n_collisions_resolved": n_collisions_resolved,
        "unique_charter_rate": round(unique_charters / float(max(1, n_agents)), 4),
        "charter_lexical_diversity": round(mean_charter_div, 4),
    }


def colliding_str(s: str) -> str:
    return s[:95] + ("..." if len(s) > 95 else "")


# ==============================================================================
# 3. Stage B: Chartered Guild Execution (Zero Human Specialist Lenses!)
# ==============================================================================

def run_emergent_experimentalists(
    model,
    tokenizer,
    world: OpenCrystalMaceWorld,
    observed: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    exp_agents: list[tuple[str, str]],  # list of (stage_a_prompt, charter)
    gen_idx: int,
    n_acquire: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed * 1009 + gen_idx * 53)
    base_exp_prompt = (
        "You are an Experimental Crystallographer Agent designing 3D supercell protocols for NVIDIA ALCHEMI.\n"
        f"Round {gen_idx}: {len(observed)} supercells relaxed so far; {len(desc_library)} 3D probes & {len(inv_library)} symbolic invariants active.\n"
        "Allowed FCC metals: ['Al','Ag','Au','Cu','Pd','Ni','Pt','Rh'] (108-site 3x3x3).\n"
        "Allowed BCC metals: ['V','Nb','Mo','Ta'] (128-site 4x4x4).\n"
        "Allowed `defect_mode`: ['none','mono_vac','divacancy','trivacancy','octa_int','dumbbell_int','planar_slip','vac_plus_slip'].\n"
        "Write pure-Python `propose_protocols(rng) -> list[dict]` using a compact `for i in range(16):` loop (<= 16 lines, NO comments) "
        "appending 16 diverse 3D crystal dicts with keys `lattice`, `composition`, `defect_mode`, `n_vac`, `n_int`, `sro_bias`, `slip_frac`, `strain_6`."
    )

    agent_cands = []
    valid_scripts = []
    exp_vec_sigs = []

    if len(exp_agents) > 0:
        prompts = [f"{base_exp_prompt}\nYour self-selected experimental charter: {ch}" for _, ch in exp_agents]
        gc.collect()
        torch.cuda.empty_cache()
        rollouts = fast_batched_chat_generate(
            model, tokenizer, prompts, prefill=EXP_PREFILL, max_new_tokens=260, temperature=0.84, bs=16
        )
        torch.cuda.empty_cache()

        for idx_e, raw in enumerate(rollouts):
            code = extract_clean_func_code(raw, "propose_protocols")
            ns = _exec_with_timeout(code, sec=2)
            if not ns or not callable(ns.get("propose_protocols")):
                continue
            try:
                res = ns["propose_protocols"](np.random.default_rng(seed + gen_idx * 37 + idx_e))
                if isinstance(res, list) and len(res) >= 4:
                    clean = []
                    for x in res[:16]:
                        if isinstance(x, dict):
                            cs = canonicalize_spec(x, forbid_ood=True, rng=rng)
                            if (
                                all(math.isfinite(float(v)) for v in cs["strain_6"])
                                and math.isfinite(float(cs["sro_bias"]))
                                and math.isfinite(float(cs["slip_frac"]))
                            ):
                                clean.append(cs)
                    if len(clean) >= 4:
                        valid_scripts.append((exp_agents[idx_e][0], exp_agents[idx_e][1], prompts[idx_e], code))
                        agent_cands.extend(clean)
                        # Summarize script's empirical protocol distribution for N_eff_exp participation ratio
                        sig = np.array([
                            np.mean([1.0 if sp["lattice"] == "bcc" else 0.0 for sp in clean]),
                            np.mean([float(sp["n_vac"]) for sp in clean]),
                            np.mean([float(sp["n_int"]) for sp in clean]),
                            np.mean([float(sp["sro_bias"]) for sp in clean]),
                            np.mean([float(sp["slip_frac"]) for sp in clean]),
                            np.mean([float(sum(sp["strain_6"][:3])) for sp in clean]),
                            np.mean([float(np.linalg.norm(sp["strain_6"][3:])) for sp in clean]),
                        ], dtype=np.float64)
                        exp_vec_sigs.append(sig)
            except Exception:
                pass

    n_eff_exp = 0.0
    if len(exp_vec_sigs) == 1:
        n_eff_exp = 1.0
    elif len(exp_vec_sigs) >= 2:
        M = np.stack(exp_vec_sigs, axis=0)
        M = (M - M.mean(axis=0, keepdims=True)) / (M.std(axis=0, keepdims=True) + 1e-6)
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-8
        U = M / norms
        C = U @ U.T
        n_eff_exp = float(1.0 / max(1.0 / len(exp_vec_sigs), float(np.mean(C * C))))

    pool_specs = agent_cands + random_open_crystal_specs(rng, max(28, n_acquire * 2))
    seen_keys = {json.dumps(r["spec"], sort_keys=True) for r in observed}
    stubs = []
    for sp in pool_specs:
        ks = json.dumps(sp, sort_keys=True)
        if ks in seen_keys:
            continue
        seen_keys.add(ks)
        atoms, a_veg, n_sites = world.build_supercell(sp)
        s_in = world.build_struct_descriptor_input(atoms, a_veg, n_sites, sp)
        comp = sp["composition"]
        B_mix = sum(f * world.elem_props[el]["B0_GPa"] for el, f in comp.items())
        G_mix = sum(f * world.elem_props[el]["G0_GPa"] for el, f in comp.items())
        exx, eyy, ezz, gxy, gxz, gyz = sp["strain_6"]
        ev = float(exx + eyy + ezz)
        ed2 = ((exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2) / 6.0 + 0.25 * (gxy ** 2 + gxz ** 2 + gyz ** 2)
        gm = float(math.sqrt(max(0.0, 2.0 * ed2)))
        stubs.append({
            "spec": sp, "n_atoms": len(atoms), "n_sites_ideal": n_sites, "a0_veg": a_veg,
            "B0_mix": B_mix, "G0_mix": G_mix, "eps_vol": ev, "gamma_oct": gm,
            "sigma_hooke_GPa": B_mix * ev, "vm_hooke_GPa": math.sqrt(3.0) * G_mix * gm,
            "_struct_3d": s_in,
        })
        if len(stubs) >= 52:
            break

    X_obs, _ = compute_full_coordinate_matrix(observed, desc_library, inv_library)
    mu_o = X_obs.mean(axis=0, keepdims=True)
    sd_o = X_obs.std(axis=0, keepdims=True) + 1e-8
    Z_obs = (X_obs - mu_o) / sd_o
    X_st, _ = compute_full_coordinate_matrix(stubs, desc_library, inv_library)
    Z_st = (X_st - mu_o) / sd_o

    chosen_idx = []
    Z_ref = Z_obs.copy()
    while len(chosen_idx) < n_acquire and len(chosen_idx) < len(stubs):
        d2 = np.min(np.sum((Z_st[:, None, :] - Z_ref[None, :, :]) ** 2, axis=-1), axis=1)
        for ci in chosen_idx:
            d2[ci] = -1.0
        pick = int(np.argmax(d2))
        chosen_idx.append(pick)
        Z_ref = np.vstack([Z_ref, Z_st[pick : pick + 1]])

    chosen_specs = [stubs[i]["spec"] for i in chosen_idx]
    queried_recs = world.evaluate_specs(chosen_specs, batch_size=8)
    surp = float(np.mean([
        0.5 * (abs(r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"]) + abs(r["sigma_vm_GPa"] - r["vm_hooke_GPa"]))
        for r in queried_recs
    ]))

    accepted_exp_pairs = []
    if valid_scripts:
        s_a_p, ch_win, p_exec, code_win = valid_scripts[0]
        accepted_exp_pairs.append((s_a_p, f"ROLE: EXP\nCHARTER: {ch_win}"))
        accepted_exp_pairs.append((p_exec, f"```python\n{code_win}\n```"))

    return queried_recs, {
        "n_agents": len(exp_agents),
        "n_valid_scripts": len(valid_scripts),
        "n_eff_exp": round(n_eff_exp, 3),
        "falsification_surprise_GPa": round(surp, 3),
        "accepted_pairs": accepted_exp_pairs,
    }


def run_emergent_microscopists(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    micro_agents: list[tuple[str, str]],  # list of (stage_a_prompt, charter)
    gen_idx: int,
    max_accept_per_round: int,
) -> dict[str, Any]:
    n_micro = len(micro_agents)
    if n_micro <= 0:
        return {
            "n_agents": 0, "n_exec": 0, "n_novel": 0, "n_eff_micro": 0.0,
            "max_dbic": 0.0, "accepted_names": [], "accepted_pairs": [], "charter_pairs": [], "hof_entries": [],
        }

    base_prompt = (
        "You are a 3D Structural Microscopist Agent inspecting 108/128-atom supercells in Angstrom space.\n"
        "Input dict `s` keys: `s['pos']` (N,3), `s['frac']` (N,3), `s['cell']` (3,3), `s['dist_mat']` (N,N, np.inf on diag), "
        "`s['r_cov']` (N,), `s['b0_atom']` (N,), `s['g0_atom']` (N,), `s['a0_ref']` (float), "
        "`s['n_atoms']` (int), `s['n_sites_ideal']` (int), `s['strain_6']` (6,).\n"
        "Write pure-Python `compute_feature(s) -> float` (<= 10 lines, `numpy` as `np`, NO comments) returning one finite scalar order parameter."
    )
    prompts = [f"{base_prompt}\nYour self-selected specialist charter: {ch}" for _, ch in micro_agents]

    gc.collect()
    torch.cuda.empty_cache()
    rollouts = fast_batched_chat_generate(
        model, tokenizer, prompts, prefill=MICRO_PREFILL, max_new_tokens=190, temperature=0.85, bs=16
    )
    torch.cuda.empty_cache()

    X_base, _ = compute_feature_matrix(observed, desc_library)
    D_base = _coupled_design_matrix(X_base)
    bic_base, _ = cv_residual_bic_3d(D_base, observed, p_complexity=D_base.shape[1])

    candidates = []
    valid_vectors = []
    n_exec, n_novel = 0, 0
    sample_check = [r["_struct_3d"] for r in observed[:2]] + [r["_struct_3d"] for r in ood_perp[:1]]

    for idx_m, raw in enumerate(rollouts):
        code = extract_clean_func_code(raw, "compute_feature")
        ok_ast, _ = _ast_is_safe(code)
        if not ok_ast or not _preflight_descriptor_isolated(code, sample_check):
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("compute_feature")):
            continue
        fn = ns["compute_feature"]
        v_obs = eval_descriptor_on_records(fn, observed)
        if v_obs is None or eval_descriptor_on_records(fn, ood_perp[:16]) is None:
            continue
        n_exec += 1
        valid_vectors.append((v_obs - np.mean(v_obs)) / (np.std(v_obs) + 1e-8))

        corrs = [abs(float(np.corrcoef(v_obs, X_base[:, j])[0, 1])) for j in range(X_base.shape[1]) if np.std(X_base[:, j]) > 1e-7]
        max_c = max([c for c in corrs if math.isfinite(c)] or [0.0])
        if max_c >= 0.85:
            continue
        n_novel += 1

        X_aug = np.column_stack([X_base, v_obs])
        D_aug = _coupled_design_matrix(X_aug)
        bic_aug, _ = cv_residual_bic_3d(D_aug, observed, p_complexity=D_aug.shape[1])
        dbic = float(bic_base - bic_aug)
        candidates.append({
            "code": code,
            "fn": fn,
            "vals": v_obs,
            "delta_bic": dbic,
            "stage_a_prompt": micro_agents[idx_m][0],
            "charter": micro_agents[idx_m][1],
            "exec_prompt": prompts[idx_m],
        })

    n_eff = 0.0
    if len(valid_vectors) >= 1:
        V = np.stack(valid_vectors, axis=0)
        C = (V @ V.T) / max(1, V.shape[1])
        denom = float(np.mean(C * C))
        n_eff = float(len(valid_vectors)) if len(valid_vectors) == 1 else float(1.0 / max(1.0 / len(valid_vectors), denom))

    candidates.sort(key=lambda x: x["delta_bic"], reverse=True)
    max_dbic = float(candidates[0]["delta_bic"]) if candidates else 0.0

    accepted_names = []
    accepted_codes = []
    charter_pairs = []
    hof_entries = []

    for cand in candidates:
        if len(accepted_names) >= max_accept_per_round or len(desc_library) >= 12 or cand["delta_bic"] < 1.2:
            break
        X_cur, _ = compute_feature_matrix(observed, desc_library)
        cs = [abs(float(np.corrcoef(cand["vals"], X_cur[:, j])[0, 1])) for j in range(X_cur.shape[1]) if np.std(X_cur[:, j]) > 1e-7]
        if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
            continue
        nm = f"phi_{len(desc_library) + 1}"
        desc_library.append({
            "name": nm,
            "gen_discovered": gen_idx,
            "charter": cand["charter"],
            "code": cand["code"],
            "fn": cand["fn"],
            "mu_lock": float(np.mean(cand["vals"])),
            "sd_lock": float(np.std(cand["vals"]) + 1e-7),
            "delta_bic": round(cand["delta_bic"], 3),
        })
        accepted_names.append(nm)
        accepted_codes.append((cand["exec_prompt"], f"```python\n{cand['code']}\n```"))
        charter_pairs.append((cand["stage_a_prompt"], f"ROLE: MICRO\nCHARTER: {cand['charter']}"))
        hof_entries.append(f"[Rnd {gen_idx} | MICRO -> {nm}, dBIC=+{cand['delta_bic']:.1f}] {cand['charter']}")

    return {
        "n_agents": n_micro,
        "n_exec": n_exec,
        "n_novel": n_novel,
        "n_eff_micro": round(n_eff, 3),
        "max_dbic": round(max_dbic, 3),
        "accepted_names": accepted_names,
        "accepted_pairs": accepted_codes,
        "charter_pairs": charter_pairs,
        "hof_entries": hof_entries,
    }


def run_emergent_theorists(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    theo_agents: list[tuple[str, str]],  # list of (stage_a_prompt, charter)
    gen_idx: int,
    max_accept_per_round: int,
) -> dict[str, Any]:
    n_theo = len(theo_agents)
    if n_theo <= 0:
        ood_ev = evaluate_accumulated_symbolic_law_ood(observed, ood_perp, desc_library, inv_library)
        return {
            "n_agents": 0, "accepted_names": [], "accepted_pairs": [], "charter_pairs": [],
            "hof_entries": [], "n_eff_theo": 0.0, "max_dbic": 0.0, **ood_ev,
        }

    X_obs, names_mp = compute_feature_matrix(observed, desc_library)
    X_ood, _ = compute_feature_matrix(ood_perp, desc_library)
    prev_cols = [eval_invariant_on_matrix(x["fn"], X_obs, names_mp) for x in inv_library]
    prev_cols = [c for c in prev_cols if c is not None]
    X_full = np.column_stack([X_obs] + prev_cols) if prev_cols else X_obs
    D_base = np.column_stack([
        np.ones(len(observed)),
        X_obs[:, 0] * X_obs[:, 2],
        np.sqrt(3.0) * X_obs[:, 1] * X_obs[:, 3],
        X_full,
    ])
    bic_base, _ = cv_residual_bic_3d(D_base, observed, p_complexity=D_base.shape[1])

    keys_str = ", ".join([f"'{k}'" for k in names_mp])
    base_prompt = (
        "You are a Symbolic Continuum Theorist Agent discovering nonlinear 3D alloy constitutive couplings.\n"
        f"Available keys in dict `d`: [{keys_str}].\n"
        "Write pure-Python `compute_invariant(d) -> float` (<= 8 lines, NO comments) returning one finite nonlinear combination."
    )
    prompts = [f"{base_prompt}\nYour self-selected specialist charter: {ch}" for _, ch in theo_agents]

    gc.collect()
    torch.cuda.empty_cache()
    rollouts = fast_batched_chat_generate(
        model, tokenizer, prompts, prefill=INV_PREFILL, max_new_tokens=165, temperature=0.85, bs=16
    )
    torch.cuda.empty_cache()

    candidates, valid_vecs = [], []
    for idx_t, raw in enumerate(rollouts):
        code = extract_clean_func_code(raw, "compute_invariant")
        ok_ast, _ = _ast_is_safe(code)
        if not ok_ast:
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("compute_invariant")):
            continue
        fn = ns["compute_invariant"]
        vals = eval_invariant_on_matrix(fn, X_obs, names_mp)
        if vals is None or eval_invariant_on_matrix(fn, X_ood[:16], names_mp) is None:
            continue
        valid_vecs.append((vals - np.mean(vals)) / (np.std(vals) + 1e-8))
        ref_mat = np.column_stack([X_full, D_base])
        cs = [abs(float(np.corrcoef(vals, ref_mat[:, j])[0, 1])) for j in range(ref_mat.shape[1]) if np.std(ref_mat[:, j]) > 1e-7]
        if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
            continue
        D_aug = np.column_stack([D_base, vals])
        bic_aug, _ = cv_residual_bic_3d(D_aug, observed, p_complexity=D_base.shape[1] + 1)
        candidates.append({
            "code": code,
            "fn": fn,
            "vals": vals,
            "delta_bic": float(bic_base - bic_aug),
            "stage_a_prompt": theo_agents[idx_t][0],
            "charter": theo_agents[idx_t][1],
            "exec_prompt": prompts[idx_t],
        })

    n_eff = 0.0
    if len(valid_vecs) >= 1:
        V = np.stack(valid_vecs, axis=0)
        C = (V @ V.T) / max(1, V.shape[1])
        n_eff = float(len(valid_vecs)) if len(valid_vecs) == 1 else float(1.0 / max(1.0 / len(valid_vecs), float(np.mean(C * C))))

    candidates.sort(key=lambda x: x["delta_bic"], reverse=True)
    max_dbic = float(candidates[0]["delta_bic"]) if candidates else 0.0

    accepted_names, accepted_pairs, charter_pairs, hof_entries = [], [], [], []
    cur_cols = [D_base]
    for cand in candidates:
        if len(accepted_names) >= max_accept_per_round or len(inv_library) >= 12 or cand["delta_bic"] < 1.0:
            break
        ref_now = np.column_stack(cur_cols)
        cs = [abs(float(np.corrcoef(cand["vals"], ref_now[:, j])[0, 1])) for j in range(ref_now.shape[1]) if np.std(ref_now[:, j]) > 1e-7]
        if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
            continue
        nm = f"psi_{len(inv_library) + 1}"
        inv_library.append({
            "name": nm,
            "gen_discovered": gen_idx,
            "charter": cand["charter"],
            "code": cand["code"],
            "fn": cand["fn"],
            "mu_lock": float(np.mean(cand["vals"])),
            "sd_lock": float(np.std(cand["vals"]) + 1e-7),
            "delta_bic": round(cand["delta_bic"], 3),
        })
        cur_cols.append(cand["vals"][:, None])
        accepted_names.append(nm)
        accepted_pairs.append((cand["exec_prompt"], f"```python\n{cand['code']}\n```"))
        charter_pairs.append((cand["stage_a_prompt"], f"ROLE: THEO\nCHARTER: {cand['charter']}"))
        hof_entries.append(f"[Rnd {gen_idx} | THEO -> {nm}, dBIC=+{cand['delta_bic']:.1f}] {cand['charter']}")

    ood_ev = evaluate_accumulated_symbolic_law_ood(observed, ood_perp, desc_library, inv_library)
    return {
        "n_agents": n_theo,
        "n_eff_theo": round(n_eff, 3),
        "max_dbic": round(max_dbic, 3),
        "accepted_names": accepted_names,
        "accepted_pairs": accepted_pairs,
        "charter_pairs": charter_pairs,
        "hof_entries": hof_entries,
        **ood_ev,
    }


@torch.no_grad()
def evaluate_emergent_predictors(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    header: str,
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    n_pred_agents: int,
    use_addons: bool,
) -> tuple[dict[str, Any], float]:
    """Evaluates predictor guild and returns `(metrics_dict, n_eff_pred)`."""
    base_ev = evaluate_neural_split_v3(
        model, tokenizer, records, header, desc_library, inv_library, use_multiagent_addons=use_addons
    )
    if n_pred_agents <= 1:
        return base_ev, float(max(0, n_pred_agents))

    k_ens = min(8, n_pred_agents)
    addons = compute_stationary_addon_strings(records, desc_library, inv_library, use_multiagent=use_addons)
    prefill_s = "\\boxed{sigma_hyd="
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    all_ps = np.zeros((k_ens, len(records)), dtype=np.float64)
    all_pv = np.zeros((k_ens, len(records)), dtype=np.float64)
    all_pde = np.zeros((k_ens, len(records)), dtype=np.float64)

    try:
        bs = 24
        for b0 in range(0, len(records), bs):
            chunk = records[b0 : b0 + bs]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": format_crystal_query_v3(r, header, addons[b0 + j])}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + prefill_s
                for j, r in enumerate(chunk)
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc.input_ids.shape[1]
            for ki in range(k_ens):
                do_s = (ki > 0)
                gen = model.generate(
                    **enc, max_new_tokens=24, do_sample=do_s,
                    temperature=0.45 if do_s else 1.0, top_p=0.92 if do_s else 1.0,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                for j, r in enumerate(chunk):
                    txt = prefill_s + tokenizer.decode(gen[j, in_len:], skip_special_tokens=True)
                    m = BOX_3_RE.search(txt)
                    if m:
                        all_ps[ki, b0 + j] = float(np.clip(float(m.group(1)), -120.0, 120.0))
                        all_pv[ki, b0 + j] = float(np.clip(float(m.group(2)), 0.0, 90.0))
                        all_pde[ki, b0 + j] = float(np.clip(float(m.group(3)), 0.0, 600.0)) if m.group(3) else 25.0
                    else:
                        all_ps[ki, b0 + j] = float(r["sigma_hooke_GPa"])
                        all_pv[ki, b0 + j] = float(r["vm_hooke_GPa"])
                        all_pde[ki, b0 + j] = 25.0
                del gen
            del enc
    finally:
        tokenizer.padding_side = orig_side

    # Empirical predictor participation ratio across residual deviations from Hooke
    hk_s = np.array([r["sigma_hooke_GPa"] for r in records], dtype=np.float64)[None, :]
    hk_v = np.array([r["vm_hooke_GPa"] for r in records], dtype=np.float64)[None, :]
    res_vecs = np.concatenate([all_ps - hk_s, all_pv - hk_v, DE_SCALE_GPA_EQ * all_pde], axis=1)
    res_vecs = (res_vecs - res_vecs.mean(axis=1, keepdims=True)) / (res_vecs.std(axis=1, keepdims=True) + 1e-8)
    C_p = (res_vecs @ res_vecs.T) / max(1, res_vecs.shape[1])
    n_eff_pred = float(1.0 / max(1.0 / k_ens, float(np.mean(C_p * C_p))))

    ps = np.median(all_ps, axis=0)
    pv = np.median(all_pv, axis=0)
    pde = np.median(all_pde, axis=0)
    gs = np.array([r["sigma_hyd_GPa"] for r in records], dtype=np.float64)
    gv = np.array([r["sigma_vm_GPa"] for r in records], dtype=np.float64)
    gde = np.array([r["dE_relax_meV"] for r in records], dtype=np.float64)

    mae_s = float(np.mean(np.abs(gs - ps)))
    mae_v = float(np.mean(np.abs(gv - pv)))
    mae_de = float(np.mean(np.abs(gde - pde)))
    mae_3d = (mae_s + mae_v + DE_SCALE_GPA_EQ * mae_de) / 3.0
    r2_s = 1.0 - float(np.sum((gs - ps) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2)) + 1e-12)
    r2_v = 1.0 - float(np.sum((gv - pv) ** 2)) / (float(np.sum((gv - gv.mean()) ** 2)) + 1e-12)
    r2_de = 1.0 - float(np.sum((gde - pde) ** 2)) / (float(np.sum((gde - gde.mean()) ** 2)) + 1e-12)

    base_ev["mae_sigma_GPa"] = round(mae_s, 4)
    base_ev["mae_vm_GPa"] = round(mae_v, 4)
    base_ev["mae_joint_GPa"] = round(0.5 * (mae_s + mae_v), 4)
    base_ev["mae_dE_meV"] = round(mae_de, 2)
    base_ev["mae_3d_GPa"] = round(mae_3d, 4)
    base_ev["r2_3d"] = round(float(np.mean([r2_s, r2_v, r2_de])), 4)
    return base_ev, round(n_eff_pred, 3)


# ==============================================================================
# 4. Main Emergent Self-Differentiating Swarm Runner
# ==============================================================================

def load_locked_840_splits(cache_dir: str) -> dict[str, list[dict[str, Any]]]:
    pkl_path = os.path.join(cache_dir, "swarm_splits_840.pkl")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Expected cached 840-supercell benchmark at {pkl_path}")
    print(f"[EMERGENT v5.0] Loaded locked 840-supercell 8-regime splits from {pkl_path}", flush=True)
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def run_emergent_swarm_condition(
    regime_mode: str,
    n_agents: int,
    repo_id: str,
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    n_rounds: int,
    seed: int,
    out_json: str,
    master: dict[str, Any],
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_key = f"{regime_mode}__N{n_agents:03d}_s{seed}"
    use_board = (regime_mode != "emergent_no_board_orth_lora")
    per_guild_weights = (regime_mode in ("emergent_specialized_weights_lora", "emergent_scarcity_branched_orth_lora"))
    use_scarcity = (regime_mode == "emergent_scarcity_branched_orth_lora")
    max_acc = 1 if n_agents <= 8 else (2 if n_agents <= 32 else 3)

    print(
        f"\n{'='*90}\n[EMERGENT v5.0] {run_key} | StigmergicBoard={use_board} | Scarcity={use_scarcity} | PerGuildWeights={per_guild_weights}\n{'='*90}",
        flush=True,
    )
    t0 = time.time()

    m_path = resolve_local_or_hub(repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)
    for w in lora_mods:
        w.add_subspace_block(delta_r=4, orthogonal=False)

    c0_archive = list(splits["c0_archive"])
    test_par = list(splits["test_u_parallel"])
    test_perp = list(splits["test_u_perp"])

    observed = list(c0_archive)
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []

    elite_code_pairs: list[tuple[str, str]] = []
    elite_charter_pairs: list[tuple[str, str]] = []
    guild_code_archives: dict[str, list[tuple[str, str]]] = {"EXP": [], "MICRO": [], "THEO": []}
    hall_of_fame: list[str] = []

    # Round 0 shared equilibrium C_0 calibration + V_in_ref subspace capture
    hdr0 = build_collective_header_v3(c0_archive, [], [], [], use_multiagent_context=False, include_frontier_shots=False)
    c0_pairs = [(format_crystal_query_v3(r, hdr0, ""), format_crystal_target(r)) for r in c0_archive]
    train_all4_agents_orthogonal_lora(
        model, tok, c0_pairs, [], n_cryst_steps=28, n_code_steps=0, batch_size=8, micro_bs=8, lr=2.4e-4, seed=seed
    )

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

    # If testing per-guild specialized LoRA weights, fork 5 guild states from the identical C_0 trunk:
    # `DIFF` (Stage-A role chooser), `EXP`, `MICRO`, `THEO`, `PRED`
    guild_snaps: dict[str, list[dict[str, Any]]] = {}
    if per_guild_weights:
        base_snap = snapshot_lora_state(lora_mods)
        for g_k in ("DIFF", "EXP", "MICRO", "THEO", "PRED"):
            guild_snaps[g_k] = snapshot_lora_state(lora_mods) if g_k != "DIFF" else base_snap

    init_pred_n = max(1, n_agents // 8)
    ev_par0, _ = evaluate_emergent_predictors(model, tok, test_par, hdr0, [], [], n_pred_agents=init_pred_n, use_addons=False)
    ev_perp0, _ = evaluate_emergent_predictors(model, tok, test_perp, hdr0, [], [], n_pred_agents=init_pred_n, use_addons=False)

    traj = [{
        "round": 0,
        "basis_dim": 5,
        "n_invariants": 0,
        "law_r2": 0.028,
        "ood_law_mae_GPa": 6.8933,
        "ood_law_mae_3d_GPa": 7.55,
        "n_eff_total": 1.0,
        "n_eff_discovery": 0.0,
        "emergent_roles": {"EXP": 0, "MICRO": 0, "THEO": 0, "PRED": init_pred_n},
        "u_parallel": ev_par0,
        "u_perp": ev_perp0,
    }]

    prev_yield = None
    for rnd in range(1, n_rounds + 1):
        tr_start = time.time()

        # --- STAGE A: Autonomous Role & Specialist Charter Differentiation ---
        if per_guild_weights:
            restore_lora_state(lora_mods, guild_snaps["DIFF"])

        ledger_str = build_empirical_residual_ledger(observed, desc_library, inv_library, rnd, n_rounds, prev_yield)
        diff_res = run_autonomous_role_differentiation(
            model, tok, ledger_str, hall_of_fame, n_agents=n_agents, rnd=rnd,
            use_stigmergic_board=use_board, seed=seed, use_scarcity=use_scarcity,
            n_desc_active=len(desc_library), n_inv_active=len(inv_library),
        )
        role_counts = diff_res["counts"]
        entries = diff_res["entries"]
        s_a_prompts = diff_res["stage_a_prompts"]

        exp_list = [(s_a_prompts[i], e["charter"]) for i, e in enumerate(entries) if e["role"] == "EXP"]
        mic_list = [(s_a_prompts[i], e["charter"]) for i, e in enumerate(entries) if e["role"] == "MICRO"]
        theo_list = [(s_a_prompts[i], e["charter"]) for i, e in enumerate(entries) if e["role"] == "THEO"]
        n_pred = role_counts["PRED"]

        # --- STAGE B: Chartered Guild Execution + Live ALCHEMI & BIC Verification ---
        if per_guild_weights:
            restore_lora_state(lora_mods, guild_snaps["EXP"])
        new_recs, exp_res = run_emergent_experimentalists(
            model, tok, world, observed, desc_library, inv_library,
            exp_agents=exp_list, gen_idx=rnd, n_acquire=24, seed=seed + n_agents,
        )
        observed.extend(new_recs)
        observed_frontier.extend(new_recs)

        if per_guild_weights:
            restore_lora_state(lora_mods, guild_snaps["MICRO"])
        mic_res = run_emergent_microscopists(
            model, tok, observed, test_perp, desc_library,
            micro_agents=mic_list, gen_idx=rnd, max_accept_per_round=max_acc,
        )

        if per_guild_weights:
            restore_lora_state(lora_mods, guild_snaps["THEO"])
        theo_res = run_emergent_theorists(
            model, tok, observed, test_perp, desc_library, inv_library,
            theo_agents=theo_list, gen_idx=rnd, max_accept_per_round=max_acc,
        )

        # Update Hall of Fame & Consolidation Archives
        hall_of_fame.extend(mic_res["hof_entries"] + theo_res["hof_entries"])
        new_charter_wins = exp_res["accepted_pairs"][:1] + mic_res["charter_pairs"] + theo_res["charter_pairs"]
        elite_charter_pairs.extend(new_charter_wins)
        elite_code_pairs.extend(exp_res["accepted_pairs"][1:] + mic_res["accepted_pairs"] + theo_res["accepted_pairs"])

        guild_code_archives["EXP"].extend(exp_res["accepted_pairs"])
        guild_code_archives["MICRO"].extend(mic_res["accepted_pairs"])
        guild_code_archives["THEO"].extend(theo_res["accepted_pairs"])

        prev_yield = {
            "mic_n": len(mic_list),
            "mic_acc": len(mic_res["accepted_names"]),
            "mic_max_dbic": mic_res["max_dbic"],
            "theo_n": len(theo_list),
            "theo_acc": len(theo_res["accepted_names"]),
            "theo_max_dbic": theo_res["max_dbic"],
            "exp_surp": exp_res["falsification_surprise_GPa"],
        }

        # --- STAGE C: Orthogonal Subspace Consolidation (Unified vs. Per-Guild Weights) ---
        hdr_r = build_collective_header_v3(c0_archive, observed_frontier, desc_library, inv_library, use_multiagent_context=True)
        addons_tr = compute_stationary_addon_strings(observed_frontier, desc_library, inv_library, use_multiagent=True)
        tr_pairs = [(format_crystal_query_v3(r, hdr_r, addons_tr[k]), format_crystal_target(r)) for k, r in enumerate(observed_frontier)]
        rng_r = np.random.default_rng(seed + rnd * 19)
        c0_rep = [
            (format_crystal_query_v3(c0_archive[i], hdr_r, ""), format_crystal_target(c0_archive[i]))
            for i in rng_r.choice(len(c0_archive), size=max(8, len(tr_pairs) // 3), replace=True)
        ]

        if not per_guild_weights:
            # Unified Shared Orthogonal LoRA Brain: every agent inherits crystal physics + winning code + winning charters!
            combined_code_and_charters = (elite_code_pairs[-14:] + elite_charter_pairs[-6:])
            for w in lora_mods:
                w.add_subspace_block(delta_r=4, orthogonal=True)
            gc.collect()
            torch.cuda.empty_cache()
            train_all4_agents_orthogonal_lora(
                model, tok, tr_pairs + c0_rep, combined_code_and_charters,
                n_cryst_steps=34, n_code_steps=12 if combined_code_and_charters else 0,
                batch_size=8, micro_bs=4, lr=2.2e-4, seed=seed + rnd,
            )
            gc.collect()
            torch.cuda.empty_cache()
            for w in lora_mods:
                w.bake_active_projection()
                w._rebuild_frozen_cache()
        else:
            # Segregated Per-Guild LoRA Branches: each guild updates ONLY on its own specialized task!
            # 1) PRED branch updates strictly on ALCHEMI crystal constitutive targets
            restore_lora_state(lora_mods, guild_snaps["PRED"])
            for w in lora_mods:
                w.add_subspace_block(delta_r=4, orthogonal=True)
            train_all4_agents_orthogonal_lora(
                model, tok, tr_pairs + c0_rep, [],
                n_cryst_steps=34, n_code_steps=0, batch_size=8, micro_bs=4, lr=2.2e-4, seed=seed + rnd,
            )
            for w in lora_mods:
                w.bake_active_projection()
                w._rebuild_frozen_cache()
            guild_snaps["PRED"] = snapshot_lora_state(lora_mods)

            # 2) DIFF, EXP, MICRO, THEO branches update ONLY on their respective code/charter stream (+ minimal C_0 anchor)
            guild_streams = {
                "DIFF": elite_charter_pairs[-12:],
                "EXP": guild_code_archives["EXP"][-10:],
                "MICRO": guild_code_archives["MICRO"][-12:],
                "THEO": guild_code_archives["THEO"][-12:],
            }
            for g_k, stream in guild_streams.items():
                if not stream:
                    continue
                restore_lora_state(lora_mods, guild_snaps[g_k])
                for w in lora_mods:
                    w.add_subspace_block(delta_r=4, orthogonal=True)
                train_all4_agents_orthogonal_lora(
                    model, tok, c0_rep[:12], stream,
                    n_cryst_steps=4, n_code_steps=10, batch_size=8, micro_bs=4, lr=2.2e-4, seed=seed + rnd,
                )
                for w in lora_mods:
                    w.bake_active_projection()
                    w._rebuild_frozen_cache()
                guild_snaps[g_k] = snapshot_lora_state(lora_mods)

            # Activate PRED branch for neural constitutive evaluation
            restore_lora_state(lora_mods, guild_snaps["PRED"])

        ev_par, _ = evaluate_emergent_predictors(
            model, tok, test_par, hdr_r, desc_library, inv_library, n_pred_agents=max(1, n_pred), use_addons=True
        )
        ev_perp, n_eff_pred = evaluate_emergent_predictors(
            model, tok, test_perp, hdr_r, desc_library, inv_library, n_pred_agents=max(1, n_pred), use_addons=True
        )

        law_r2 = theo_res["ood_law_r2"]
        n_eff_disc = float(mic_res["n_eff_micro"] + theo_res["n_eff_theo"])
        n_eff_empirical = float(exp_res["n_eff_exp"] + n_eff_pred + n_eff_disc)
        # Also record v4-compatible formula (capped at N//8 for non-code roles so crowding cannot inflate N_eff)
        cap_aux = max(1, n_agents // 8)
        n_eff_v4_compat = float(min(role_counts["EXP"], cap_aux) + min(role_counts["PRED"], cap_aux)) + n_eff_disc

        traj.append({
            "round": rnd,
            "basis_dim": 5 + len(desc_library),
            "n_invariants": len(inv_library),
            "law_r2": round(float(law_r2), 4),
            "ood_law_mae_GPa": round(float(theo_res.get("ood_law_mae_GPa", 6.89)), 4),
            "ood_law_mae_3d_GPa": round(float(theo_res.get("ood_law_mae_3d_GPa", 7.55)), 4),
            "n_eff_total": round(n_eff_empirical, 3),
            "n_eff_v4_compat": round(n_eff_v4_compat, 3),
            "n_eff_discovery": round(n_eff_disc, 3),
            "n_eff_breakdown": {
                "exp": exp_res["n_eff_exp"],
                "micro": mic_res["n_eff_micro"],
                "theo": theo_res["n_eff_theo"],
                "pred": n_eff_pred,
            },
            "emergent_roles": role_counts,
            "role_fractions": diff_res["fractions"],
            "n_collisions_resolved": diff_res["n_collisions_resolved"],
            "unique_charter_rate": diff_res["unique_charter_rate"],
            "charter_lexical_diversity": diff_res["charter_lexical_diversity"],
            "sample_charters": entries[:16],
            "u_parallel": ev_par,
            "u_perp": ev_perp,
            "round_sec": round(time.time() - tr_start, 1),
        })

        master["runs"][run_key] = {
            "run_key": run_key,
            "regime_mode": regime_mode,
            "n_agents": n_agents,
            "stigmergic_board": use_board,
            "per_guild_weights": per_guild_weights,
            "completed_rounds": rnd,
            "discovered_descriptors": [{k: v for k, v in d.items() if k != "fn"} for d in desc_library],
            "discovered_invariants": [{k: v for k, v in x.items() if k != "fn"} for x in inv_library],
            "hall_of_fame_charters": hall_of_fame,
            "trajectory": traj,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_atomic_json(out_json, master)
        print(
            f"[N={n_agents:3d} | Rnd {rnd}/{n_rounds}] ({regime_mode}) Roles(E={role_counts['EXP']},M={role_counts['MICRO']},"
            f"T={role_counts['THEO']},P={role_counts['PRED']}) | U_perp 3D={ev_perp['mae_3d_GPa']:.2f} GPa "
            f"(SV={ev_perp['mae_joint_GPa']:.2f}, dE={ev_perp['mae_dE_meV']:.1f}) | Basis={5+len(desc_library)}+{len(inv_library)} "
            f"| Law R2={law_r2:.3f} (LawSV={theo_res.get('ood_law_mae_GPa', 6.89):.2f}) | N_eff={n_eff_empirical:.1f} (disc={n_eff_disc:.1f}) "
            f"[{time.time()-tr_start:.1f}s]",
            flush=True,
        )

    del model, tok
    free_gpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--out-json", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/emergent_role_differentiation_v5_results.json")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--only-run", default="", help="Optional filter e.g. emergent_stigmergic_orth_lora:16")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.62)

    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.cache_dir)
    splits = load_locked_840_splits(args.cache_dir)

    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            master = json.load(f)
    else:
        master = {"experiment": "emergent_role_differentiation_v5", "runs": {}}

    schedule = [
        ("emergent_stigmergic_orth_lora", 8),
        ("emergent_stigmergic_orth_lora", 16),
        ("emergent_stigmergic_orth_lora", 32),
        ("emergent_stigmergic_orth_lora", 64),
        ("emergent_stigmergic_orth_lora", 128),
        ("emergent_no_board_orth_lora", 16),
        ("emergent_no_board_orth_lora", 64),
        ("emergent_specialized_weights_lora", 16),
        ("emergent_specialized_weights_lora", 64),
        ("emergent_scarcity_branched_orth_lora", 64),
    ]

    for mode, n_ag in schedule:
        if args.only_run and args.only_run != f"{mode}:{n_ag}":
            continue
        rk = f"{mode}__N{n_ag:03d}_s{args.seed}"
        if rk in master["runs"] and master["runs"][rk].get("completed_rounds", 0) >= args.rounds:
            print(f"[SKIP] {rk} already complete.")
            continue
        run_emergent_swarm_condition(mode, n_ag, args.repo_id, world, splits, args.rounds, args.seed, args.out_json, master)

    print("[EMERGENT v5.0] ALL SCHEDULED RUNS COMPLETE ->", args.out_json, flush=True)


if __name__ == "__main__":
    main()
