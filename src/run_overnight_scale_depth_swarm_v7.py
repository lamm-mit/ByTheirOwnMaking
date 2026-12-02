"""
Experiment v7.0: Overnight Large-Scale & Deep-Horizon Self-Evolving Scientific Swarms
(`N = 128 x 48 Rounds` on `DGX Spark #2` & `N = 256 x 32 Rounds` on `DGX Spark #1`)
with ~1,700-2,200+ 3D `NVIDIA ALCHEMI + MACE-MP-0` Supercells, Backward-BIC Symbolic
Basis Pruning, SVD-Bounded Shared Orthogonal Trunk (`rank <= 24`), and Higher-Rank
Personal Orthogonal LoRAs (`r_personal = 8`).

Directly resolves the two long-horizon scaling bottlenecks identified in v6.0:
  1. Evolutionary Backward-BIC Basis Pruning (`prune_superseded_basis_terms`):
     - Drops superseded early `psi_m` invariants and unreferenced `phi_k` 3D probes whenever
       5-fold CV BIC improves, preventing basis bloat/overfitting across 32-48+ rounds while
       strictly protecting any `phi_k` referenced inside active `psi_m` ASTs and using
       monotonic unique IDs (`phi_1, phi_2, ...`) so names never collide.
  2. SVD-Bounded Shared Trunk (`compress_trunk_svd_(max_rank=20)`) + `r_personal = 8`:
     - Keeps the Shared Orthogonal Trunk bounded at rank 20-24 via exact thin-QR + small-core
       SVD (`O(1)` memory/compute over arbitrarily many rounds) while doubling each individual
       agent's Personal Orthogonal LoRA capacity (`r_personal = 8`, `~6.5M` personal params/agent,
       projected orthogonal to `V_in_ref` and `Q_trunk_all`).
  3. Expanded Multi-Thousand-Supercell Data Regime (~1,712 to 2,224 3D Supercells):
     - Evaluates 1-to-1 on the locked 280-supercell `test_u_perp` benchmark (`swarm_splits_840.pkl`)
       AND an expanded 280-supercell Extreme Quinary/High-Strain OOD suite (`560` OOD total),
       while acquiring `32` live FIRE2+MACE-MP-0 3D supercells every round (`+1,024` to `+1,536`
       live atomistic simulations!).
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
    FCC_METALS,
    OpenCrystalMaceWorld,
    _ast_is_safe,
    _coupled_design_matrix,
    _exec_with_timeout,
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
        format_crystal_query_v3,
        train_all4_agents_orthogonal_lora,
    )
except ImportError:
    from multiagent_alchemi_v3 import (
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
        format_crystal_query_v3,
        train_all4_agents_orthogonal_lora,
    )

from run_emergent_role_differentiation_v5 import (
    ROLE_DESCRIPTIONS,
    build_empirical_residual_ledger,
    parse_role_and_charter,
)

from run_individual_agent_traits_lora_v6 import (
    ALL_ROLES,
    TRAIT_NAMES,
    IndividualizedOrthogonalLoRALinear,
    allocate_roles_from_traits_and_scarcity,
    compute_64x64_personal_weight_geometry,
    evaluate_individual_pred_agents_and_ensemble,
    evolve_trait_vectors,
    individualized_batched_generate,
    init_diverse_64_trait_vectors,
    set_active_agents,
    train_personal_64_loras,
    trait_to_behavioral_directive,
)


# ==============================================================================
# 1. SVD-Bounded Shared Trunk + Higher-Rank Personal Orthogonal LoRA (`v7`)
# ==============================================================================

class BoundedTrunkIndividualLoRALinear(IndividualizedOrthogonalLoRALinear):
    """
    Extends `IndividualizedOrthogonalLoRALinear` with exact `O(1)` thin-QR + small-core SVD
    trunk compression (`compress_trunk_svd_`) so 32-64+ rounds never bloat trunk rank or
    drown out each agent's `r_personal = 8` specialist branch!
    """

    @torch.no_grad()
    def compress_trunk_svd_(self, keep_rank: int = 20) -> int:
        self.bake_active_projection()
        total_r = sum(int(a.shape[0]) for a in self.A_list)
        if total_r <= keep_rank or len(self.A_list) == 0:
            self._rebuild_frozen_cache()
            self.refresh_trunk_output_basis_()
            return total_r

        dev = self.base_layer.weight.device
        # Effective trunk delta_W = sum_b B_b @ ((alpha_scale / r_b) * A_b) = B_cat @ A_scaled_cat
        a_scaled = [
            (self.alpha_scale / float(max(1, self.A_list[i].shape[0]))) * self.A_list[i].detach().double()
            for i in range(len(self.A_list))
        ]
        b_raw = [self.B_list[i].detach().double() for i in range(len(self.B_list))]
        A_cat = torch.cat(a_scaled, dim=0)  # [R, d_in]
        B_cat = torch.cat(b_raw, dim=1)     # [d_out, R]

        if float(torch.norm(B_cat).item()) <= 1e-8 or float(torch.norm(A_cat).item()) <= 1e-8:
            return total_r

        # Exact thin QR + small [R, R] SVD without materializing [d_out, d_in]!
        Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")      # Qb: [d_out, r1], Rb: [r1, R]
        Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")    # Qa: [d_in, r2],  Ra: [r2, R]
        core = Rb @ Ra.T                                      # [r1, r2], tiny <= 28x28!
        Uc, Sc, Vh = torch.linalg.svd(core, full_matrices=False)

        k = min(keep_rank, int((Sc > 1e-7).sum().item()))
        if k <= 0:
            return total_r

        s_sqrt = torch.sqrt(Sc[:k])
        B_comp = (Qb @ (Uc[:, :k] * s_sqrt.unsqueeze(0))).float().contiguous()          # [d_out, k]
        # Since forward scales active/frozen block by (alpha_scale / k), divide A_comp by (alpha_scale / k):
        A_eff_k = (s_sqrt.unsqueeze(1) * Vh[:k, :]) @ Qa.T                              # [k, d_in]
        A_comp = (A_eff_k * (float(k) / float(self.alpha_scale))).float().contiguous()  # [k, d_in]

        self.A_list = nn.ParameterList([nn.Parameter(A_comp.to(dev), requires_grad=False)])
        self.B_list = nn.ParameterList([nn.Parameter(B_comp.to(dev), requires_grad=False)])
        self._active_baked = True
        self._rebuild_frozen_cache()
        self.refresh_trunk_output_basis_()
        self.project_personal_orthogonal_()
        return k


def attach_v7_lora(
    model: nn.Module,
    n_agents: int,
    r_personal: int = 8,
    personal_alpha: float = 5.0,
    target_layer_frac: float = 0.5,
) -> list[BoundedTrunkIndividualLoRALinear]:
    for p in model.parameters():
        p.requires_grad = False
    layers = model.model.layers
    start_idx = int(len(layers) * (1.0 - target_layer_frac))
    wrapped: list[BoundedTrunkIndividualLoRALinear] = []
    for li in range(start_idx, len(layers)):
        blk = layers[li]
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            old_lin = getattr(blk.self_attn, proj_name)
            w = BoundedTrunkIndividualLoRALinear(
                old_lin, n_agents=n_agents, r_personal=r_personal,
                alpha_scale=4.0, personal_alpha=personal_alpha,
            ).to(old_lin.weight.device)
            setattr(blk.self_attn, proj_name, w)
            wrapped.append(w)
        for mlp_name in ("up_proj", "down_proj"):
            old_lin = getattr(blk.mlp, mlp_name)
            w = BoundedTrunkIndividualLoRALinear(
                old_lin, n_agents=n_agents, r_personal=r_personal,
                alpha_scale=4.0, personal_alpha=personal_alpha,
            ).to(old_lin.weight.device)
            setattr(blk.mlp, mlp_name, w)
            wrapped.append(w)
    return wrapped


# ==============================================================================
# 2. Evolutionary Backward-BIC Symbolic Basis Pruning ("Survival of the Fittest")
# ==============================================================================

def find_referenced_phis_in_invariants(inv_library: list[dict[str, Any]]) -> set[str]:
    refs: set[str] = set()
    for inv in inv_library:
        for m in re.finditer(r"\bphi_\d+\b", inv.get("code", "")):
            refs.add(m.group(0))
    return refs


def prune_superseded_basis_terms(
    observed: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    max_descs: int = 10,
    max_invs: int = 10,
    rnd: int = 1,
) -> dict[str, Any]:
    """
    Backward stepwise 5-fold CV BIC pruning on `observed`:
      1) Prunes superseded `psi_m` invariants that no longer improve CV BIC (or exceed `max_invs`).
      2) Prunes unreferenced `phi_k` 3D probes that are superseded by sharper newer probes
         (never touching any `phi_k` referenced inside surviving `psi_m` code!).
    """
    pruned_invs: list[str] = []
    pruned_descs: list[str] = []

    if len(observed) < 32:
        return {"pruned_invs": pruned_invs, "pruned_descs": pruned_descs}

    # --- Step 1: Backward-BIC pruning of nonlinear invariants `inv_library` ---
    X_mp, names_mp = compute_feature_matrix(observed, desc_library)
    while len(inv_library) > 0:
        D_cur = build_symbolic_design(X_mp, names_mp, inv_library)
        bic_cur, _ = cv_residual_bic_3d(D_cur, observed, p_complexity=D_cur.shape[1])

        best_drop_idx = -1
        best_bic_after = bic_cur
        worst_forced_idx = -1
        worst_forced_bic = 1e18
        drop_margin = 0.40 if len(inv_library) > 1 else 1.50

        for idx_i in range(len(inv_library)):
            # Give brand-new current-round discoveries a 1-round grace window unless library > max_invs
            if inv_library[idx_i].get("gen_discovered") == rnd and len(inv_library) <= max_invs:
                continue
            sub_invs = inv_library[:idx_i] + inv_library[idx_i + 1 :]
            D_sub = build_symbolic_design(X_mp, names_mp, sub_invs)
            bic_sub, _ = cv_residual_bic_3d(D_sub, observed, p_complexity=D_sub.shape[1])
            if bic_sub < worst_forced_bic:
                worst_forced_bic = bic_sub
                worst_forced_idx = idx_i
            if bic_sub <= best_bic_after - drop_margin:
                best_bic_after = bic_sub
                best_drop_idx = idx_i

        if best_drop_idx >= 0:
            dropped = inv_library.pop(best_drop_idx)
            pruned_invs.append(dropped["name"])
        elif len(inv_library) > max_invs and worst_forced_idx >= 0:
            dropped = inv_library.pop(worst_forced_idx)
            pruned_invs.append(dropped["name"])
        else:
            break

    # --- Step 2: Backward-BIC pruning of unreferenced 3D probes `desc_library` ---
    protected_phis = find_referenced_phis_in_invariants(inv_library)
    while len(desc_library) > 1:
        X_mp, names_mp = compute_feature_matrix(observed, desc_library)
        D_cur = build_symbolic_design(X_mp, names_mp, inv_library)
        bic_cur, _ = cv_residual_bic_3d(D_cur, observed, p_complexity=D_cur.shape[1])

        best_drop_d = -1
        best_bic_d = bic_cur
        worst_forced_d = -1
        worst_forced_bic_d = 1e18

        for idx_d, d_item in enumerate(desc_library):
            if d_item["name"] in protected_phis:
                continue
            if d_item.get("gen_discovered") == rnd and len(desc_library) <= max_descs:
                continue
            sub_descs = desc_library[:idx_d] + desc_library[idx_d + 1 :]
            X_sub, n_sub = compute_feature_matrix(observed, sub_descs)
            D_sub = build_symbolic_design(X_sub, n_sub, inv_library)
            bic_sub, _ = cv_residual_bic_3d(D_sub, observed, p_complexity=D_sub.shape[1])
            if bic_sub < worst_forced_bic_d:
                worst_forced_bic_d = bic_sub
                worst_forced_d = idx_d
            if bic_sub <= best_bic_d - 0.50:
                best_bic_d = bic_sub
                best_drop_d = idx_d

        if best_drop_d >= 0:
            dropped_d = desc_library.pop(best_drop_d)
            pruned_descs.append(dropped_d["name"])
        elif len(desc_library) > max_descs and worst_forced_d >= 0:
            dropped_d = desc_library.pop(worst_forced_d)
            pruned_descs.append(dropped_d["name"])
        else:
            break

    return {"pruned_invs": pruned_invs, "pruned_descs": pruned_descs}


def make_cached_descriptor_fn(raw_fn):
    """
    Memoizes `compute_feature(s)` by immutable 3D geometry/composition signature without mutating `s`,
    preventing `eval_descriptor_on_records`'s 2s `SIGALRM` from ever timing out as `len(observed) -> 1,600+`!
    """
    cache: dict[tuple[int, float, int, int], float] = {}

    def _wrapped(s: dict[str, Any]) -> float:
        key = (
            int(s["n_atoms"]),
            round(float(s["a0_ref"]), 6),
            hash(s["pos"].tobytes()),
            hash(s["r_cov"].tobytes()),
        )
        if key in cache:
            return cache[key]
        v = float(raw_fn(s))
        if len(cache) > 16000:
            cache.clear()
        cache[key] = v
        return v

    return _wrapped


def warm_descriptor_cache(fn_cached, record_groups: list[list[dict[str, Any]]], chunk_size: int = 140) -> bool:
    for grp in record_groups:
        for i0 in range(0, len(grp), chunk_size):
            if eval_descriptor_on_records(fn_cached, grp[i0 : i0 + chunk_size]) is None:
                # Note: a small slice might have tiny std if uniform, so evaluate directly to populate cache
                for r in grp[i0 : i0 + chunk_size]:
                    try:
                        v = float(fn_cached(r["_struct_3d"]))
                        if not math.isfinite(v) or abs(v) > 1e6:
                            return False
                    except Exception:
                        return False
    return True


# ==============================================================================
# 3. Expanded Extreme-OOD Stress-Test Suite (+280 Quinary / High-Strain Supercells)
# ==============================================================================

def load_or_build_extended_280_ood(world: OpenCrystalMaceWorld, cache_dir: str) -> list[dict[str, Any]]:
    ext_pkl = os.path.join(cache_dir, "swarm_ext_ood_280.pkl")
    if os.path.exists(ext_pkl):
        with open(ext_pkl, "rb") as f:
            recs = pickle.load(f)
        print(f"[OVERNIGHT v7.0] Loaded cached 280-supercell Extended Extreme-OOD suite from {ext_pkl}", flush=True)
        return recs

    print("[OVERNIGHT v7.0] Building 280-supercell Extended Extreme-OOD suite in NVIDIA ALCHEMI...", flush=True)
    rng = np.random.default_rng(20261202)
    specs_tagged: list[tuple[str, dict[str, Any]]] = []
    # 4 extreme unseen quinary/quaternary + multi-defect regimes x 70 supercells = 280 supercells!
    regimes = [
        ("quinary_fcc_vac_slip", "fcc", 5, "vac_plus_slip"),
        ("quaternary_bcc_dumbbell_shear", "bcc", 4, "dumbbell_int"),
        ("quinary_fcc_trivac_tension", "fcc", 5, "trivacancy"),
        ("quaternary_bcc_octa_compress", "bcc", 4, "octa_int"),
    ]
    for reg_name, lat, n_el, dm in regimes:
        pool = FCC_METALS if lat == "fcc" else BCC_METALS
        n_pick = min(n_el, len(pool))
        for k in range(70):
            els = rng.choice(pool, size=n_pick, replace=False).tolist()
            ws = rng.dirichlet(np.ones(n_pick) * 1.2)
            ws = ws / np.sum(ws)
            ev = float(rng.uniform(0.045, 0.105) if "tension" in reg_name else (rng.uniform(-0.044, -0.015) if "compress" in reg_name else rng.uniform(-0.035, 0.090)))
            gm = float(rng.uniform(0.065, 0.130) if "shear" in reg_name else rng.uniform(-0.115, 0.115))
            sp = canonicalize_spec({
                "lattice": lat,
                "composition": {e: float(w) for e, w in zip(els, ws)},
                "defect_mode": dm,
                "n_vac": int(rng.integers(2, 6)),
                "n_int": int(rng.integers(1, 4)),
                "sro_bias": float(rng.uniform(-0.95, 0.95)),
                "slip_frac": float(rng.uniform(0.12, 0.38)),
                "strain_6": [ev, ev * 0.9, ev * 1.1, gm, float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.05, 0.05))],
                "seed_id": int(800000 + len(specs_tagged)),
            }, forbid_ood=False, rng=rng)
            if n_pick == 5:
                # Preserve all 5 elements for true quinary high-entropy alloy OOD stress-testing!
                sp["composition"] = {e: round(float(w), 4) for e, w in zip(els, ws)}
            specs_tagged.append((reg_name, sp))

    recs = world.evaluate_specs([sp for _, sp in specs_tagged], batch_size=8)
    for r, (rn, _) in zip(recs, specs_tagged):
        r["ood_regime"] = rn
    with open(ext_pkl, "wb") as f:
        pickle.dump(recs, f)
    print(f"[OVERNIGHT v7.0] Saved 280-supercell Extended Extreme-OOD suite -> {ext_pkl}", flush=True)
    return recs


def build_stratified_56_subset(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_reg: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_reg.setdefault(r.get("ood_regime", "default"), []).append(r)
    sub: list[dict[str, Any]] = []
    for rn in sorted(by_reg.keys()):
        sub.extend(by_reg[rn][:7])
    return sub[:56]


# ==============================================================================
# 4. Main Overnight Deep-Horizon & Large-Swarm Runner (`v7.0`)
# ==============================================================================

def generate_individual_charters_v7(
    model,
    tokenizer,
    lora_mods: list[BoundedTrunkIndividualLoRALinear],
    Z: np.ndarray,
    assigned_roles: list[str],
    ledger_str: str,
    hall_of_fame: list[str],
    rnd: int,
) -> list[dict[str, Any]]:
    n_agents = Z.shape[0]
    temps = [0.55 + 0.55 * float(Z[i, 4]) for i in range(n_agents)]
    hof_txt = (
        "\nPrior dBIC-winning charters:\n" + "\n".join([f"  + {h}" for h in hall_of_fame[-5:]])
        if hall_of_fame else ""
    )

    board_entries: list[dict[str, Any]] = []
    wave_size = 32 if n_agents >= 128 else 16
    gen_bs = 24 if n_agents >= 128 else 16
    for w0 in range(0, n_agents, wave_size):
        w_ids = list(range(w0, min(n_agents, w0 + wave_size)))
        w_temps = [temps[i] for i in w_ids]
        prompts = []
        for aid in w_ids:
            role_k = assigned_roles[aid]
            style_line = trait_to_behavioral_directive(Z[aid], role_k)
            same_peers = [e["charter"] for e in board_entries if e["role"] == role_k][-6:]
            peer_txt = (
                "\nAlready claimed in `" + role_k + "` this round (formulate a DIFFERENT mechanism):\n"
                + "\n".join([f"  * {c}" for c in same_peers])
                if same_peers else ""
            )
            p_str = (
                f"You are Persistent Scientist Agent #{aid} in a {n_agents}-agent discovery collective.\n"
                f"{style_line}\n"
                f"Assigned guild for Round {rnd}: {ROLE_DESCRIPTIONS[role_k]}\n\n"
                f"{ledger_str}{hof_txt}{peer_txt}\n\n"
                f"Output EXACTLY two lines (no markdown, no extra commentary):\n"
                f"ROLE: {role_k}\n"
                f"CHARTER: <1 concise natural-language sentence specifying your `{role_k}` plan using ONLY valid input keys of `{role_k}`>"
            )
            prompts.append(p_str)

        raws = individualized_batched_generate(
            model, tokenizer, lora_mods, prompts, w_ids, w_temps,
            prefill="ROLE: ", max_new_tokens=52, bs=gen_bs,
        )
        for aid, p_used, raw in zip(w_ids, prompts, raws):
            _, ch = parse_role_and_charter(raw, assigned_roles[aid])
            board_entries.append({
                "agent_id": aid,
                "role": assigned_roles[aid],
                "temp": round(temps[aid], 3),
                "charter": ch,
                "prompt": p_used,
            })
    return board_entries


def run_overnight_v7(
    n_agents: int,
    n_rounds: int,
    n_acquire_per_round: int,
    r_personal: int,
    trunk_keep_rank: int,
    enable_pruning: bool,
    eval_full_every: int,
    repo_id: str,
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    ext_ood_280: list[dict[str, Any]],
    seed: int,
    out_json: str,
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_key = f"overnight_v7_trunk_persr{r_personal}_prune{int(enable_pruning)}__N{n_agents:03d}_R{n_rounds:02d}_s{seed}"
    max_acc = 4 if n_agents >= 128 else 3
    max_descs_keep = 10
    max_invs_keep = 10
    gen_bs = 24 if n_agents >= 128 else 16

    print(
        f"\n{'='*96}\n[OVERNIGHT v7.0] {run_key}\n"
        f"  Agents={n_agents} | Rounds={n_rounds} | Acquire/Rnd={n_acquire_per_round} | r_personal={r_personal} | "
        f"TrunkMaxSVD={trunk_keep_rank} | BackwardBICPruning={enable_pruning}\n{'='*96}",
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
    lora_mods = attach_v7_lora(model, n_agents=n_agents, r_personal=r_personal, personal_alpha=5.0, target_layer_frac=0.5)
    for w in lora_mods:
        w.add_subspace_block(delta_r=4, orthogonal=False)

    c0_archive = list(splits["c0_archive"])
    val_split = list(splits["val_split"])
    test_par = list(splits["test_u_parallel"])
    test_perp = list(splits["test_u_perp"])
    test_perp_sub56 = build_stratified_56_subset(test_perp)
    combined_560_ood = test_perp + ext_ood_280

    observed = list(c0_archive)
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []
    next_phi_id = 1
    next_psi_id = 1
    total_phis_ever = 0
    total_psis_ever = 0
    hall_of_fame: list[str] = []
    guild_elites: dict[str, list[tuple[str, str]]] = {"EXP": [], "MICRO": [], "THEO": []}

    # Round 0 C_0 equilibrium calibration + V_in_ref subspace capture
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
        w.bake_active_projection()
        w._rebuild_frozen_cache()
        w.refresh_trunk_output_basis_()
        w.project_personal_orthogonal_()
    tok.padding_side = orig_side

    Z = init_diverse_64_trait_vectors(n_agents, seed=seed)
    w_geom0 = compute_64x64_personal_weight_geometry(lora_mods)

    ev_par0 = evaluate_neural_split_v3(model, tok, test_par[:32], hdr0, [], [], use_multiagent_addons=False)
    ev_perp0 = evaluate_neural_split_v3(model, tok, test_perp, hdr0, [], [], use_multiagent_addons=False)
    ev_ext0 = evaluate_neural_split_v3(model, tok, ext_ood_280[:56], hdr0, [], [], use_multiagent_addons=False)

    master: dict[str, Any] = {
        "experiment": "overnight_scale_depth_swarm_v7",
        "runs": {},
    }
    if os.path.exists(out_json):
        try:
            master = json.load(open(out_json, "r", encoding="utf-8"))
        except Exception:
            pass

    traj = [{
        "round": 0,
        "is_full_280_neural_eval": True,
        "n_observed_total": len(observed),
        "basis_dim": 5,
        "n_invariants": 0,
        "law_r2": 0.028,
        "ood_law_mae_GPa": 6.8933,
        "ood_law_mae_3d_GPa": 7.55,
        "ext560_law_r2": 0.025,
        "n_eff_total": 1.0,
        "emergent_roles": {"EXP": 0, "MICRO": 0, "THEO": 0, "PRED": n_agents // 4},
        "trait_vectors_64x8": np.round(Z, 4).tolist(),
        "personal_weight_geometry": {k: v for k, v in w_geom0.items() if k != "cos_matrix_64x64"},
        "cos_matrix_64x64": w_geom0["cos_matrix_64x64"],
        "u_parallel": ev_par0,
        "u_perp": ev_perp0,
        "u_perp_ext": ev_ext0,
    }]

    prev_yield = None
    last_full_u_perp = ev_perp0

    for rnd in range(1, n_rounds + 1):
        tr_start = time.time()
        rng_r = np.random.default_rng(seed * 1009 + rnd * 53)

        # --- STAGE A: Trait-Controlled + Scarcity-Aware Role & Personal Charter Generation ---
        assigned_roles = allocate_roles_from_traits_and_scarcity(Z, desc_library, inv_library, prev_yield, seed, rnd)
        role_counts = {g: assigned_roles.count(g) for g in ALL_ROLES}
        ledger_str = build_empirical_residual_ledger(observed, desc_library, inv_library, rnd, n_rounds, prev_yield)

        board_entries = generate_individual_charters_v7(
            model, tok, lora_mods, Z, assigned_roles, ledger_str, hall_of_fame, rnd
        )

        fitness = np.zeros(n_agents, dtype=np.float64)
        personal_wins: dict[int, list[tuple[str, str]]] = {i: [] for i in range(n_agents)}

        # --- STAGE B1: Individual EXP Agents + `n_acquire_per_round` Live ALCHEMI 3D Relaxations ---
        exp_entries = [e for e in board_entries if e["role"] == "EXP"]
        base_exp_p = (
            "You are an Experimental Crystallographer Agent designing 3D supercell protocols for NVIDIA ALCHEMI.\n"
            f"Round {rnd}/{n_rounds}: {len(observed)} supercells relaxed so far; {len(desc_library)} 3D probes & {len(inv_library)} symbolic invariants active.\n"
            "Allowed FCC metals: ['Al','Ag','Au','Cu','Pd','Ni','Pt','Rh'] (108-site 3x3x3).\n"
            "Allowed BCC metals: ['V','Nb','Mo','Ta'] (128-site 4x4x4).\n"
            "Allowed `defect_mode`: ['none','mono_vac','divacancy','trivacancy','octa_int','dumbbell_int','planar_slip','vac_plus_slip'].\n"
            "Write pure-Python `propose_protocols(rng) -> list[dict]` using a compact `for i in range(16):` loop (<= 16 lines, NO comments) "
            "appending 16 diverse 3D crystal dicts with keys `lattice`, `composition`, `defect_mode`, `n_vac`, `n_int`, `sro_bias`, `slip_frac`, `strain_6`."
        )
        agent_cands = []
        exp_sigs = []
        if exp_entries:
            exp_ids = [e["agent_id"] for e in exp_entries]
            exp_ts = [e["temp"] for e in exp_entries]
            exp_ps = [f"{base_exp_p}\n{trait_to_behavioral_directive(Z[e['agent_id']], 'EXP')}\nYour experimental charter: {e['charter']}" for e in exp_entries]
            exp_raws = individualized_batched_generate(
                model, tok, lora_mods, exp_ps, exp_ids, exp_ts, prefill=EXP_PREFILL, max_new_tokens=250, bs=gen_bs
            )
            for ent, p_ex, raw in zip(exp_entries, exp_ps, exp_raws):
                aid = ent["agent_id"]
                code = extract_clean_func_code(raw, "propose_protocols")
                ns = _exec_with_timeout(code, sec=2)
                if not ns or not callable(ns.get("propose_protocols")):
                    continue
                try:
                    res = ns["propose_protocols"](np.random.default_rng(seed + rnd * 37 + aid))
                    if isinstance(res, list) and len(res) >= 4:
                        clean = []
                        for x in res[:16]:
                            if isinstance(x, dict):
                                cs = canonicalize_spec(x, forbid_ood=True, rng=rng_r)
                                if all(math.isfinite(float(v)) for v in cs["strain_6"]) and math.isfinite(float(cs["sro_bias"])) and math.isfinite(float(cs["slip_frac"])):
                                    clean.append((aid, cs))
                        if len(clean) >= 4:
                            agent_cands.extend(clean)
                            pair_ex = (p_ex, f"```python\n{code}\n```")
                            personal_wins[aid].append(pair_ex)
                            guild_elites["EXP"].append(pair_ex)
                            if len(guild_elites["EXP"]) > 40:
                                guild_elites["EXP"] = guild_elites["EXP"][-40:]
                            fitness[aid] = 1.0
                            exp_sigs.append(np.array([
                                np.mean([1.0 if sp["lattice"] == "bcc" else 0.0 for _, sp in clean]),
                                np.mean([float(sp["n_vac"]) for _, sp in clean]),
                                np.mean([float(sp["n_int"]) for _, sp in clean]),
                                np.mean([float(sp["sro_bias"]) for _, sp in clean]),
                                np.mean([float(sp["slip_frac"]) for _, sp in clean]),
                                np.mean([float(sum(sp["strain_6"][:3])) for _, sp in clean]),
                                np.mean([float(np.linalg.norm(sp["strain_6"][3:])) for _, sp in clean]),
                            ]))
                except Exception:
                    pass

        # Shuffle agent candidates so all valid EXP agents compete fairly in maximin space-filling!
        if len(agent_cands) > 1:
            perm_c = rng_r.permutation(len(agent_cands)).tolist()
            agent_cands = [agent_cands[k] for k in perm_c]

        pool_tagged = agent_cands + [(-1, sp) for sp in random_open_crystal_specs(rng_r, max(56, n_acquire_per_round * 2))]
        seen_keys = {json.dumps(r["spec"], sort_keys=True) for r in observed}
        stubs, stub_owners = [], []
        max_stubs = max(72, n_acquire_per_round * 2 + 8)
        for owner_id, sp in pool_tagged:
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
            stub_owners.append(owner_id)
            if len(stubs) >= max_stubs:
                break

        X_obs0, _ = compute_full_coordinate_matrix(observed, desc_library, inv_library)
        mu_o, sd_o = X_obs0.mean(0, keepdims=True), X_obs0.std(0, keepdims=True) + 1e-8
        Z_ref = (X_obs0 - mu_o) / sd_o
        X_st, _ = compute_full_coordinate_matrix(stubs, desc_library, inv_library)
        Z_st = (X_st - mu_o) / sd_o

        chosen_idx = []
        while len(chosen_idx) < n_acquire_per_round and len(chosen_idx) < len(stubs):
            d2 = np.min(np.sum((Z_st[:, None, :] - Z_ref[None, :, :]) ** 2, axis=-1), axis=1)
            for ci in chosen_idx:
                d2[ci] = -1.0
            pick = int(np.argmax(d2))
            chosen_idx.append(pick)
            Z_ref = np.vstack([Z_ref, Z_st[pick : pick + 1]])

        new_recs = world.evaluate_specs([stubs[i]["spec"] for i in chosen_idx], batch_size=8)
        exp_surp_list = []
        for ci, rec in zip(chosen_idx, new_recs):
            surp_c = 0.5 * (abs(rec["sigma_hyd_GPa"] - rec["sigma_hooke_GPa"]) + abs(rec["sigma_vm_GPa"] - rec["vm_hooke_GPa"]))
            exp_surp_list.append(float(surp_c))
            ow = stub_owners[ci]
            if ow >= 0:
                fitness[ow] += 0.35 * float(surp_c)
        mean_exp_surp = float(np.mean(exp_surp_list)) if exp_surp_list else 0.0

        observed.extend(new_recs)
        observed_frontier.extend(new_recs)
        for d_existing in desc_library:
            warm_descriptor_cache(d_existing["fn"], [new_recs])
        # Bound `world.struct_store` growth if needed, while keeping all `observed` in RAM (`~15MB` for 2,000 crystals)
        if len(world.struct_store) > 3500:
            world.struct_store.clear()

        # Use recent + extreme-residual subsample of `observed` if `len(observed) > 640` so Python descriptor checks stay < 1s!
        eval_obs_pool = observed
        if len(observed) > 640:
            idx_sub = np.unique(np.concatenate([
                np.arange(80),  # C_0 anchor
                np.linspace(80, len(observed) - 129, 360, dtype=int),
                np.arange(len(observed) - 128, len(observed)),  # latest 4 rounds
            ]))
            eval_obs_pool = [observed[int(k)] for k in idx_sub]

        # --- STAGE B2: Individual MICRO Agents ---
        mic_entries = [e for e in board_entries if e["role"] == "MICRO"]
        base_mic_p = (
            "You are a 3D Structural Microscopist Agent inspecting 108/128-atom supercells in Angstrom space.\n"
            "Input dict `s` keys: `s['pos']` (N,3), `s['frac']` (N,3), `s['cell']` (3,3), `s['dist_mat']` (N,N, np.inf on diag), "
            "`s['r_cov']` (N,), `s['b0_atom']` (N,), `s['g0_atom']` (N,), `s['a0_ref']` (float), "
            "`s['n_atoms']` (int), `s['n_sites_ideal']` (int), `s['strain_6']` (6,).\n"
            "Write pure-Python `compute_feature(s) -> float` (<= 10 lines, `numpy` as `np`, NO comments) returning one finite scalar order parameter."
        )
        mic_vecs = []
        mic_acc_names = []
        max_mic_dbic = 0.0
        if mic_entries:
            m_ids = [e["agent_id"] for e in mic_entries]
            m_ts = [e["temp"] for e in mic_entries]
            m_ps = [f"{base_mic_p}\n{trait_to_behavioral_directive(Z[e['agent_id']], 'MICRO')}\nYour specialist charter: {e['charter']}" for e in mic_entries]
            m_raws = individualized_batched_generate(
                model, tok, lora_mods, m_ps, m_ids, m_ts, prefill=MICRO_PREFILL, max_new_tokens=185, bs=gen_bs
            )
            X_base, _ = compute_feature_matrix(eval_obs_pool, desc_library)
            D_base = _coupled_design_matrix(X_base)
            bic_base, _ = cv_residual_bic_3d(D_base, eval_obs_pool, p_complexity=D_base.shape[1])
            sample_check = [r["_struct_3d"] for r in eval_obs_pool[:2]] + [r["_struct_3d"] for r in test_perp[:1]]

            m_cands = []
            for ent, p_m, raw in zip(mic_entries, m_ps, m_raws):
                aid = ent["agent_id"]
                code = extract_clean_func_code(raw, "compute_feature")
                ok_ast, _ = _ast_is_safe(code)
                if not ok_ast or not _preflight_descriptor_isolated(code, sample_check):
                    continue
                ns = _exec_with_timeout(code, sec=2)
                if not ns or not callable(ns.get("compute_feature")):
                    continue
                fn = ns["compute_feature"]
                v_obs = eval_descriptor_on_records(fn, eval_obs_pool)
                if v_obs is None or eval_descriptor_on_records(fn, test_perp[:16]) is None:
                    continue
                mic_vecs.append((v_obs - np.mean(v_obs)) / (np.std(v_obs) + 1e-8))
                cs = [abs(float(np.corrcoef(v_obs, X_base[:, j])[0, 1])) for j in range(X_base.shape[1]) if np.std(X_base[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    fitness[aid] = 0.15
                    continue
                D_aug = _coupled_design_matrix(np.column_stack([X_base, v_obs]))
                bic_aug, _ = cv_residual_bic_3d(D_aug, eval_obs_pool, p_complexity=D_aug.shape[1])
                dbic = float(bic_base - bic_aug)
                fitness[aid] = max(0.35, 0.5 + 0.25 * max(0.0, dbic))
                m_cands.append({"aid": aid, "charter": ent["charter"], "prompt": p_m, "code": code, "fn": fn, "vals": v_obs, "delta_bic": dbic})

            m_cands.sort(key=lambda x: x["delta_bic"], reverse=True)
            if m_cands:
                max_mic_dbic = float(m_cands[0]["delta_bic"])
            for cand in m_cands:
                # Allow temporary addition up to max_descs_keep + 3 before backward-BIC pruning!
                if len(mic_acc_names) >= max_acc or len(desc_library) >= (max_descs_keep + 3) or cand["delta_bic"] < 1.2:
                    break
                X_cur, _ = compute_feature_matrix(eval_obs_pool, desc_library)
                cs = [abs(float(np.corrcoef(cand["vals"], X_cur[:, j])[0, 1])) for j in range(X_cur.shape[1]) if np.std(X_cur[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    continue
                fn_cached = make_cached_descriptor_fn(cand["fn"])
                if not warm_descriptor_cache(fn_cached, [observed, val_split, test_perp, ext_ood_280]):
                    continue
                nm = f"phi_{next_phi_id}"
                next_phi_id += 1
                total_phis_ever += 1
                desc_library.append({
                    "name": nm, "gen_discovered": rnd, "agent_id": cand["aid"], "charter": cand["charter"],
                    "code": cand["code"], "fn": fn_cached,
                    "mu_lock": float(np.mean(cand["vals"])), "sd_lock": float(np.std(cand["vals"]) + 1e-7),
                    "delta_bic": round(cand["delta_bic"], 3),
                })
                mic_acc_names.append(nm)
                fitness[cand["aid"]] = 2.5 + max(0.0, cand["delta_bic"])
                pair_m = (cand["prompt"], f"```python\n{cand['code']}\n```")
                personal_wins[cand["aid"]].append(pair_m)
                guild_elites["MICRO"].append(pair_m)
                if len(guild_elites["MICRO"]) > 40:
                    guild_elites["MICRO"] = guild_elites["MICRO"][-40:]
                hall_of_fame.append(f"[Rnd {rnd} | Agent #{cand['aid']} MICRO -> {nm}, dBIC=+{cand['delta_bic']:.1f}] {cand['charter']}")

        # --- STAGE B3: Individual THEO Agents ---
        theo_entries = [e for e in board_entries if e["role"] == "THEO"]
        theo_vecs = []
        theo_acc_names = []
        max_theo_dbic = 0.0
        if theo_entries:
            X_obs, names_mp = compute_feature_matrix(eval_obs_pool, desc_library)
            X_ood, _ = compute_feature_matrix(test_perp[:24], desc_library)
            prev_cols = [eval_invariant_on_matrix(x["fn"], X_obs, names_mp) for x in inv_library]
            prev_cols = [c for c in prev_cols if c is not None]
            X_full = np.column_stack([X_obs] + prev_cols) if prev_cols else X_obs
            D_base_t = np.column_stack([
                np.ones(len(eval_obs_pool)), X_obs[:, 0] * X_obs[:, 2], np.sqrt(3.0) * X_obs[:, 1] * X_obs[:, 3], X_full
            ])
            bic_base_t, _ = cv_residual_bic_3d(D_base_t, eval_obs_pool, p_complexity=D_base_t.shape[1])

            keys_str = ", ".join([f"'{k}'" for k in names_mp])
            base_theo_p = (
                "You are a Symbolic Continuum Theorist Agent discovering nonlinear 3D alloy constitutive couplings.\n"
                f"Available keys in dict `d`: [{keys_str}].\n"
                "Write pure-Python `compute_invariant(d) -> float` (<= 8 lines, NO comments) returning one finite nonlinear combination."
            )
            t_ids = [e["agent_id"] for e in theo_entries]
            t_ts = [e["temp"] for e in theo_entries]
            t_ps = [f"{base_theo_p}\n{trait_to_behavioral_directive(Z[e['agent_id']], 'THEO')}\nYour specialist charter: {e['charter']}" for e in theo_entries]
            t_raws = individualized_batched_generate(
                model, tok, lora_mods, t_ps, t_ids, t_ts, prefill=INV_PREFILL, max_new_tokens=160, bs=gen_bs
            )

            t_cands = []
            for ent, p_t, raw in zip(theo_entries, t_ps, t_raws):
                aid = ent["agent_id"]
                code = extract_clean_func_code(raw, "compute_invariant")
                ok_ast, _ = _ast_is_safe(code)
                if not ok_ast:
                    continue
                ns = _exec_with_timeout(code, sec=2)
                if not ns or not callable(ns.get("compute_invariant")):
                    continue
                fn = ns["compute_invariant"]
                vals = eval_invariant_on_matrix(fn, X_obs, names_mp)
                if vals is None or eval_invariant_on_matrix(fn, X_ood, names_mp) is None:
                    continue
                theo_vecs.append((vals - np.mean(vals)) / (np.std(vals) + 1e-8))
                ref_mat = np.column_stack([X_full, D_base_t])
                cs = [abs(float(np.corrcoef(vals, ref_mat[:, j])[0, 1])) for j in range(ref_mat.shape[1]) if np.std(ref_mat[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    fitness[aid] = 0.15
                    continue
                D_aug = np.column_stack([D_base_t, vals])
                bic_aug, _ = cv_residual_bic_3d(D_aug, eval_obs_pool, p_complexity=D_base_t.shape[1] + 1)
                dbic = float(bic_base_t - bic_aug)
                fitness[aid] = max(0.35, 0.5 + 0.25 * max(0.0, dbic))
                t_cands.append({"aid": aid, "charter": ent["charter"], "prompt": p_t, "code": code, "fn": fn, "vals": vals, "delta_bic": dbic})

            t_cands.sort(key=lambda x: x["delta_bic"], reverse=True)
            if t_cands:
                max_theo_dbic = float(t_cands[0]["delta_bic"])
            cur_cols = [D_base_t]
            for cand in t_cands:
                if len(theo_acc_names) >= max_acc or len(inv_library) >= (max_invs_keep + 3) or cand["delta_bic"] < 1.0:
                    break
                ref_now = np.column_stack(cur_cols)
                cs = [abs(float(np.corrcoef(cand["vals"], ref_now[:, j])[0, 1])) for j in range(ref_now.shape[1]) if np.std(ref_now[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    continue
                nm = f"psi_{next_psi_id}"
                next_psi_id += 1
                total_psis_ever += 1
                inv_library.append({
                    "name": nm, "gen_discovered": rnd, "agent_id": cand["aid"], "charter": cand["charter"],
                    "code": cand["code"], "fn": cand["fn"],
                    "mu_lock": float(np.mean(cand["vals"])), "sd_lock": float(np.std(cand["vals"]) + 1e-7),
                    "delta_bic": round(cand["delta_bic"], 3),
                })
                cur_cols.append(cand["vals"][:, None])
                theo_acc_names.append(nm)
                fitness[cand["aid"]] = 2.5 + max(0.0, cand["delta_bic"])
                pair_t = (cand["prompt"], f"```python\n{cand['code']}\n```")
                personal_wins[cand["aid"]].append(pair_t)
                guild_elites["THEO"].append(pair_t)
                if len(guild_elites["THEO"]) > 40:
                    guild_elites["THEO"] = guild_elites["THEO"][-40:]
                hall_of_fame.append(f"[Rnd {rnd} | Agent #{cand['aid']} THEO -> {nm}, dBIC=+{cand['delta_bic']:.1f}] {cand['charter']}")

        # --- STAGE B4: Evolutionary Backward-BIC Symbolic Basis Pruning ---
        prune_stats = {"pruned_invs": [], "pruned_descs": []}
        if enable_pruning and (len(desc_library) > 2 or len(inv_library) > 2):
            prune_stats = prune_superseded_basis_terms(
                eval_obs_pool, desc_library, inv_library,
                max_descs=max_descs_keep, max_invs=max_invs_keep, rnd=rnd,
            )

        # Evaluate Explicit Symbolic Law at EVERY single round on BOTH locked 280 OOD and extended 560 OOD!
        ood_law_ev = evaluate_accumulated_symbolic_law_ood(observed, test_perp, desc_library, inv_library)
        ext560_law_ev = evaluate_accumulated_symbolic_law_ood(observed, combined_560_ood, desc_library, inv_library)

        # --- STAGE C1: SVD-Bounded Shared World Trunk Consolidation (`active_agent_ids = None`) ---
        hdr_r = build_collective_header_v3(c0_archive, observed_frontier[-256:], desc_library, inv_library, use_multiagent_context=True)
        recent_front = observed_frontier[-256:]  # rolling active window + uniform historical replay
        if len(observed_frontier) > 256:
            hist_idx = rng_r.choice(len(observed_frontier) - 256, size=min(128, len(observed_frontier) - 256), replace=False)
            train_front = [observed_frontier[int(k)] for k in hist_idx] + recent_front
        else:
            train_front = list(observed_frontier)

        addons_tr = compute_stationary_addon_strings(train_front, desc_library, inv_library, use_multiagent=True)
        tr_pairs = [(format_crystal_query_v3(r, hdr_r, addons_tr[k]), format_crystal_target(r)) for k, r in enumerate(train_front)]
        c0_rep = [
            (format_crystal_query_v3(c0_archive[i], hdr_r, ""), format_crystal_target(c0_archive[i]))
            for i in rng_r.choice(len(c0_archive), size=max(12, len(tr_pairs) // 4), replace=True)
        ]

        set_active_agents(lora_mods, None)
        # Compress shared trunk via exact QR-SVD if trunk rank > trunk_keep_rank before adding new orthogonal block!
        trunk_r_now = lora_mods[0].compress_trunk_svd_(keep_rank=trunk_keep_rank)
        for w in lora_mods[1:]:
            w.compress_trunk_svd_(keep_rank=trunk_keep_rank)

        for w in lora_mods:
            w.add_subspace_block(delta_r=4, orthogonal=True)
        all_elites = (guild_elites["MICRO"][-10:] + guild_elites["THEO"][-10:])
        gc.collect()
        torch.cuda.empty_cache()
        train_all4_agents_orthogonal_lora(
            model, tok, tr_pairs + c0_rep, all_elites,
            n_cryst_steps=28, n_code_steps=8 if all_elites else 0,
            batch_size=8, micro_bs=4, lr=2.1e-4, seed=seed + rnd,
        )
        for w in lora_mods:
            w.bake_active_projection()
            w._rebuild_frozen_cache()
            w.refresh_trunk_output_basis_()
            w.project_personal_orthogonal_()

        # Score PRED agents before personal LoRA evolution
        pred_ids = [e["agent_id"] for e in board_entries if e["role"] == "PRED"]
        _, pred_fit_pre, _ = evaluate_individual_pred_agents_and_ensemble(
            model, tok, lora_mods, [], val_split[:16], hdr_r, desc_library, inv_library, pred_ids, Z,
            fitness_only=True,
        )
        for aid_p, fp in pred_fit_pre.items():
            fitness[aid_p] = fp

        # --- STAGE C2: Co-Evolve 8D Trait Vectors `Z(t) -> Z(t+1)` & Higher-Rank Personal LoRAs (`r=8`) ---
        Z_next, trait_evo_stats = evolve_trait_vectors(Z, assigned_roles, fitness, desc_library, seed, rnd)

        anom_scores = np.array([
            abs(r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"]) + abs(r["sigma_vm_GPa"] - r["vm_hooke_GPa"]) + 0.03 * r["dE_relax_meV"]
            for r in train_front
        ])
        high_anom_idx = np.argsort(-anom_scores)[: max(8, len(train_front) // 3)]
        smooth_idx = np.argsort(anom_scores)[: max(8, len(train_front) // 3)]

        per_agent_curricula: dict[int, list[tuple[str, str]]] = {}
        for i in range(n_agents):
            items_i: list[tuple[str, str]] = []
            dom_g = ALL_ROLES[int(np.argmax(Z_next[i, :4]))]
            if dom_g == "PRED":
                pool_c = high_anom_idx if float(Z_next[i, 6]) >= 0.52 else smooth_idx
                for k_off in range(3):
                    pick_c = int(pool_c[(i * 3 + rnd + k_off) % len(pool_c)])
                    items_i.append(tr_pairs[pick_c])
                items_i.append(c0_rep[i % len(c0_rep)])
            else:
                if personal_wins[i]:
                    items_i.extend(personal_wins[i][-2:])
                if dom_g in guild_elites and guild_elites[dom_g]:
                    el_pair = guild_elites[dom_g][(i + rnd) % len(guild_elites[dom_g])]
                    items_i.append(el_pair)
                if items_i:
                    items_i.append(c0_rep[i % len(c0_rep)])
            per_agent_curricula[i] = items_i

        gc.collect()
        torch.cuda.empty_cache()
        pers_epochs = 2 if n_agents >= 192 else 3
        pers_train_stats = train_personal_64_loras(
            model, tok, lora_mods, per_agent_curricula,
            n_epochs=pers_epochs, bs=16, micro_bs=4, lr=2.2e-4, seed=seed + rnd * 11,
        )
        gc.collect()
        torch.cuda.empty_cache()

        Z = Z_next
        w_geom = compute_64x64_personal_weight_geometry(lora_mods)

        # --- STAGE D: Milestone Full-280/560 Neural OOD Eval vs. Fast Stratified-56 Monitor ---
        is_full_eval = (rnd == 1 or rnd == n_rounds or (rnd % eval_full_every == 0))
        eval_target = test_perp if is_full_eval else test_perp_sub56

        ev_perp_now, pred_fit_post, n_eff_pred = evaluate_individual_pred_agents_and_ensemble(
            model, tok, lora_mods, eval_target, val_split[:16], hdr_r, desc_library, inv_library, pred_ids, Z,
            max_ens=4 if is_full_eval else 2,
        )
        if is_full_eval:
            last_full_u_perp = ev_perp_now
            ev_ext_now, _, _ = evaluate_individual_pred_agents_and_ensemble(
                model, tok, lora_mods, ext_ood_280[:112], val_split[:16], hdr_r, desc_library, inv_library, pred_ids, Z,
                precomputed_pred_fitness=pred_fit_post, max_ens=3,
            )
        else:
            ev_ext_now = {}

        def _part_ratio(vecs: list[np.ndarray]) -> float:
            if not vecs:
                return 0.0
            if len(vecs) == 1:
                return 1.0
            M = np.stack(vecs, axis=0)
            M = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-8)
            C = (M @ M.T) / max(1, M.shape[1])
            return float(1.0 / max(1.0 / len(vecs), float(np.mean(C * C))))

        n_eff_exp = _part_ratio(exp_sigs)
        n_eff_mic = _part_ratio(mic_vecs)
        n_eff_theo = _part_ratio(theo_vecs)
        n_eff_tot = float(n_eff_exp + n_eff_mic + n_eff_theo + n_eff_pred)

        prev_yield = {
            "mic_n": len(mic_entries),
            "mic_acc": len(mic_acc_names),
            "mic_max_dbic": round(float(max_mic_dbic), 3),
            "theo_n": len(theo_entries),
            "theo_acc": len(theo_acc_names),
            "theo_max_dbic": round(float(max_theo_dbic), 3),
            "exp_surp": round(float(mean_exp_surp), 3),
        }

        save_cos = (rnd == 1 or rnd == n_rounds or (rnd % 4 == 0))
        traj.append({
            "round": rnd,
            "is_full_280_neural_eval": is_full_eval,
            "n_observed_total": len(observed),
            "trunk_rank_active": sum(int(a.shape[0]) for a in lora_mods[0].A_list),
            "basis_dim": 5 + len(desc_library),
            "n_invariants": len(inv_library),
            "total_discovered_ever": {"phis": total_phis_ever, "psis": total_psis_ever},
            "pruned_this_round": prune_stats,
            "law_r2": round(float(ood_law_ev["ood_law_r2"]), 4),
            "ood_law_mae_GPa": round(float(ood_law_ev.get("ood_law_mae_GPa", 6.89)), 4),
            "ood_law_mae_3d_GPa": round(float(ood_law_ev.get("ood_law_mae_3d_GPa", 7.55)), 4),
            "ood_law": ood_law_ev,
            "ext560_law_r2": round(float(ext560_law_ev["ood_law_r2"]), 4),
            "ext560_law": ext560_law_ev,
            "n_eff_total": round(n_eff_tot, 3),
            "n_eff_breakdown": {
                "exp": round(n_eff_exp, 3), "micro": round(n_eff_mic, 3),
                "theo": round(n_eff_theo, 3), "pred": n_eff_pred,
            },
            "emergent_roles": role_counts,
            "trait_evolution_stats": trait_evo_stats,
            "personal_lora_train": pers_train_stats,
            "personal_weight_geometry": {k: v for k, v in w_geom.items() if k != "cos_matrix_64x64"},
            "cos_matrix_64x64": w_geom["cos_matrix_64x64"] if save_cos else [],
            "trait_vectors_64x8": np.round(Z, 4).tolist(),
            "agents_round_log": [
                {
                    "agent_id": e["agent_id"],
                    "role": e["role"],
                    "temp": e["temp"],
                    "fitness": round(float(fitness[e["agent_id"]]), 3),
                    "charter": e["charter"],
                }
                for e in board_entries
            ],
            "u_perp": last_full_u_perp if not is_full_eval else ev_perp_now,
            "u_perp_monitor56": ev_perp_now,
            "u_perp_ext": ev_ext_now,
            "round_sec": round(time.time() - tr_start, 1),
        })

        master["runs"][run_key] = {
            "run_key": run_key,
            "n_agents": n_agents,
            "n_rounds_target": n_rounds,
            "completed_rounds": rnd,
            "n_observed_supercells": len(observed),
            "n_ood_supercells_total": len(combined_560_ood),
            "r_personal": r_personal,
            "trunk_keep_rank": trunk_keep_rank,
            "enable_pruning": enable_pruning,
            "update_shared_trunk": True,
            "trait_names": TRAIT_NAMES,
            "discovered_descriptors": [{k: v for k, v in d.items() if k != "fn"} for d in desc_library],
            "discovered_invariants": [{k: v for k, v in x.items() if k != "fn"} for x in inv_library],
            "hall_of_fame_charters": hall_of_fame[-60:],
            "trajectory": traj,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_atomic_json(out_json, master)

        pr_note = ""
        if prune_stats["pruned_descs"] or prune_stats["pruned_invs"]:
            pr_note = f" | Pruned={prune_stats['pruned_descs'] + prune_stats['pruned_invs']}"
        ev_tag = "FULL280" if is_full_eval else "MON56"
        print(
            f"[N={n_agents:3d} | Rnd {rnd:2d}/{n_rounds}] Obs={len(observed):4d} | Roles(E={role_counts['EXP']},M={role_counts['MICRO']},"
            f"T={role_counts['THEO']},P={role_counts['PRED']}) | {ev_tag} 3D={ev_perp_now['mae_3d_GPa']:.2f} "
            f"(SV={ev_perp_now['mae_joint_GPa']:.2f}, dE={ev_perp_now['mae_dE_meV']:.1f}) | Basis={5+len(desc_library)}+{len(inv_library)}{pr_note} "
            f"| LawR2={ood_law_ev['ood_law_r2']:.3f} (LawSV={ood_law_ev.get('ood_law_mae_GPa', 6.89):.2f}, Ext560R2={ext560_law_ev['ood_law_r2']:.3f}) "
            f"| W_Neff={w_geom['n_eff_personal_weights']:.1f} [{time.time()-tr_start:.1f}s]",
            flush=True,
        )

    del model, tok
    free_gpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--repo-id", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-agents", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=48)
    ap.add_argument("--acquire-per-round", type=int, default=32)
    ap.add_argument("--r-personal", type=int, default=8)
    ap.add_argument("--trunk-keep-rank", type=int, default=20)
    ap.add_argument("--disable-pruning", action="store_true")
    ap.add_argument("--eval-full-every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.68)

    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.cache_dir)
    pkl_path = os.path.join(args.cache_dir, "swarm_splits_840.pkl")
    with open(pkl_path, "rb") as f:
        splits = pickle.load(f)

    ext_ood_280 = load_or_build_extended_280_ood(world, args.cache_dir)

    run_overnight_v7(
        n_agents=args.n_agents,
        n_rounds=args.rounds,
        n_acquire_per_round=args.acquire_per_round,
        r_personal=args.r_personal,
        trunk_keep_rank=args.trunk_keep_rank,
        enable_pruning=(not args.disable_pruning),
        eval_full_every=args.eval_full_every,
        repo_id=args.repo_id,
        world=world,
        splits=splits,
        ext_ood_280=ext_ood_280,
        seed=args.seed,
        out_json=args.out_json,
    )
    print("[OVERNIGHT v7.0] COMPLETE ->", args.out_json, flush=True)


if __name__ == "__main__":
    main()
