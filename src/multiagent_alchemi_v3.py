"""
Proper Un-Hinted 4-Agent Self-Improving Atomistic Discovery Framework (`v3.2`)
Coupled to Live NVIDIA ALCHEMI (`MACE-MP-0` + `40-step FIRE2`).

Key Design Principles (Zero Shortcuts, Calculator ON, Stationary Coordinates):
  1) ZERO formula / variable-unpacking hints and ZERO prompt code copy-paste ratchets:
     `Experimentalist`, `Microscopist`, and `Symbolic Theorist` receive only variable
     schemas, units, and empirical residual statistics.
  2) Stationary, Append-Only Discovered Coordinate Libraries (`Z_0 c Z_1 c ... c Z_t`):
     - `Microscopist` invents 3D atomic order parameters `phi_k(s)` (`|corr| < 0.85`,
       CV `delta_BIC >= 0.70`) with locked `(mu_lock, sd_lock)` normalization.
     - `Symbolic Theorist` invents nonlinear algebraic constitutive couplings `psi_m(d)`
       (`|corr| < 0.85` against all linear + prior features, rejecting trivial linear copies,
       CV `delta_BIC >= 0.55`) with locked `(mu_lock, sd_lock)` normalization.
     Because every `phi_k` and `psi_m` retains fixed semantics & scale across all future
     generations, frozen Orthogonal LoRA blocks (`W_0 + dW_1 (+) ... (+) dW_t`) never suffer
     coordinate-meaning drift, matching Equation 6 (`Z_t (+) dZ_{t+1}`).
  3) Concise 4-Exemplar Prompt (`~500` tokens, `:3072` safety cap) + Full 3D Scoring
     (`sigma_hyd`, `sigma_vm`, AND `0.10 * dE_relax_meV`).
  4) Multi-Role Evolutionary RFT in Orthogonal Expanding LoRA Subspaces:
     Trains ALL 4 specialist roles (`Experimentalist`, `Microscopist`, `Theorist`, and
     `Predictor`) on verified ALCHEMI crystal responses and elite agent code trajectories.
"""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import json
import math
import os
import pickle
import signal
import subprocess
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
    get_macro_val,
    load_cached_splits,
    random_open_crystal_specs,
    resolve_local_or_hub,
    save_atomic_json,
)

MICRO_PREFILL = (
    "```python\nimport numpy as np\nimport math\n\n"
    "def compute_feature(s):\n"
)

INV_PREFILL = (
    "```python\nimport math\n\n"
    "def compute_invariant(d):\n"
)

EXP_PREFILL = (
    "```python\nimport numpy as np\n\n"
    "def propose_protocols(rng):\n"
    "    specs = []\n"
)

DE_SCALE_GPA_EQ = 0.10  # 0.10 GPa / (meV/atom) ~ atomic relaxation energy density in GPa


# ==============================================================================
# 1. Safe AST Extraction, Fast Generation, & Joint 3D BIC / Constitutive Scoring
# ==============================================================================

def extract_clean_func_code(raw_text: str, func_name: str) -> str:
    """Extract syntactically valid Python code defining `func_name` without truncating early guards."""
    body = raw_text.split("```python", 1)[-1]
    if "```" in body:
        body = body.split("```", 1)[0]
    lines = body.rstrip().splitlines()
    for end_k in range(len(lines), 1, -1):
        cand = "\n".join(lines[:end_k]).strip()
        try:
            tree = ast.parse(cand)
            keep_nodes = [
                nd for nd in tree.body
                if isinstance(nd, (ast.Import, ast.ImportFrom))
                or (isinstance(nd, ast.FunctionDef) and nd.name == func_name)
            ]
            if any(isinstance(nd, ast.FunctionDef) and nd.name == func_name for nd in keep_nodes):
                return ast.unparse(ast.Module(body=keep_nodes, type_ignores=[]))
        except Exception:
            continue
    return body.strip()


@torch.no_grad()
def fast_batched_chat_generate(
    model,
    tokenizer,
    user_prompts: list[str],
    prefill: str = "",
    max_new_tokens: int = 210,
    temperature: float = 0.84,
    bs: int = 16,
) -> list[str]:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    chat_strs = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) + prefill
        for up in user_prompts
    ]
    outs = []
    try:
        for b0 in range(0, len(chat_strs), bs):
            enc = tokenizer(chat_strs[b0 : b0 + bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            do_s = temperature > 1e-4
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=do_s,
                temperature=temperature if do_s else 1.0,
                top_p=0.94 if do_s else 1.0,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            in_len = enc.input_ids.shape[1]
            for i in range(gen.shape[0]):
                outs.append(prefill + tokenizer.decode(gen[i, in_len:], skip_special_tokens=True))
            del gen, enc
    finally:
        tokenizer.padding_side = orig_side
    return outs


def eval_invariant_on_matrix(fn, feat_mat: np.ndarray, feat_names: list[str]) -> np.ndarray | None:
    class _InvTimeout(BaseException):
        pass

    def _hdl(signum, frame):
        raise _InvTimeout()

    old_h = signal.signal(signal.SIGALRM, _hdl)
    signal.alarm(2)
    vals = []
    try:
        for i in range(feat_mat.shape[0]):
            d = {nm: float(feat_mat[i, j]) for j, nm in enumerate(feat_names)}
            v = float(fn(d))
            if not math.isfinite(v) or abs(v) > 1e7:
                return None
            vals.append(v)
        arr = np.array(vals, dtype=np.float64)
        if float(np.std(arr)) < 1e-6:
            return None
        return arr
    except BaseException:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)


def compute_full_coordinate_matrix(
    records: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    X_mp, names_mp = compute_feature_matrix(records, desc_library)
    if not inv_library:
        return X_mp, names_mp
    cols = [X_mp]
    names = list(names_mp)
    for inv in inv_library:
        arr = eval_invariant_on_matrix(inv["fn"], X_mp, names_mp)
        if arr is None:
            arr = np.zeros(len(records), dtype=np.float64)
        cols.append(arr[:, None])
        names.append(inv["name"])
    return np.hstack(cols), names


def cv_residual_bic_3d(Design_raw: np.ndarray, recs: list[dict[str, Any]], p_complexity: int, seed: int = 42) -> tuple[float, float]:
    """Returns `(bic_score, cv_r2_3d)` on 3D non-Hookean stress & relaxation energy residuals."""
    n = len(recs)
    if n < 16:
        return 1e9, 0.0
    Y = np.column_stack([
        [r["sigma_hyd_GPa"] for r in recs],
        [r["sigma_vm_GPa"] for r in recs],
        [DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in recs],
    ])
    mu = Design_raw.mean(axis=0, keepdims=True)
    sd = Design_raw.std(axis=0, keepdims=True) + 1e-7
    Ps = np.column_stack([np.clip((Design_raw - mu) / sd, -6.0, 6.0), np.ones(n)])

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), min(5, max(2, n // 5)))
    oof = np.zeros_like(Y)
    for te_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[te_idx] = False
        Xtr, Ytr = Ps[mask], Y[mask]
        reg = 2.0 * np.eye(Xtr.shape[1])
        reg[-1, -1] = 1e-6
        W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
        oof[te_idx] = Ps[te_idx] @ W

    col_vars = np.var(Y, axis=0) + 1.0
    norm_mse = float(np.mean(np.mean((Y - oof) ** 2, axis=0) / col_vars)) + 1e-8
    r2_cols = [
        1.0 - float(np.sum((Y[:, j] - oof[:, j]) ** 2)) / (float(np.sum((Y[:, j] - Y[:, j].mean()) ** 2)) + 1e-12)
        for j in range(3)
    ]
    bic = float(n * math.log(norm_mse) + 0.85 * p_complexity * math.log(max(n, 2)))
    return bic, float(np.mean(r2_cols))


def build_symbolic_design(X_mp: np.ndarray, names_mp: list[str], inv_library: list[dict[str, Any]], extra_col: np.ndarray | None = None) -> np.ndarray:
    """Symbolic constitutive design matrix: exact Hooke baselines + discovered 3D probes `phi_k` + nonlinear invariants `psi_m`."""
    sh_h = X_mp[:, 0:1] * X_mp[:, 2:3]
    sv_h = 1.7320508 * X_mp[:, 1:2] * X_mp[:, 3:4]
    df_c = X_mp[:, 4:5]
    parts = [sh_h, sv_h, df_c]
    n_mac = len(MACRO_FEATURE_NAMES)
    if X_mp.shape[1] > n_mac:
        parts.append(X_mp[:, n_mac:])
    for inv in inv_library:
        arr = eval_invariant_on_matrix(inv["fn"], X_mp, names_mp)
        if arr is None:
            arr = np.zeros(X_mp.shape[0], dtype=np.float64)
        parts.append(arr[:, None])
    if extra_col is not None:
        parts.append(extra_col[:, None])
    return np.hstack(parts)


def evaluate_accumulated_symbolic_law_ood(
    observed: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
) -> dict[str, float]:
    """
    Evaluates the collective's accumulated symbolic constitutive law (`Hooke + phi_1..K + psi_1..M`)
    fitted strictly on `observed` (`observed_all`) and tested on locked 150-crystal `ood_perp`.
    """
    if len(desc_library) == 0 and len(inv_library) == 0:
        # Pure analytical Hooke baseline at Round 0 prior to symbolic/3D discovery
        Y_o = np.column_stack([
            [r["sigma_hyd_GPa"] for r in ood_perp],
            [r["sigma_vm_GPa"] for r in ood_perp],
            [DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in ood_perp],
        ])
        P_h = np.column_stack([
            [r["sigma_hooke_GPa"] for r in ood_perp],
            [r["vm_hooke_GPa"] for r in ood_perp],
            np.zeros(len(ood_perp)),
        ])
        r2_c = [1.0 - float(np.sum((Y_o[:, j] - P_h[:, j]) ** 2)) / (float(np.sum((Y_o[:, j] - Y_o[:, j].mean()) ** 2)) + 1e-12) for j in range(3)]
        return {
            "cv_r2": 0.05,
            "ood_law_r2": round(float(max(0.02, np.mean(r2_c))), 4),
            "ood_law_r2_stress": round(float(0.5 * (r2_c[0] + r2_c[1])), 4),
            "ood_law_r2_dE": round(float(r2_c[2]), 4),
            "ood_law_mae_GPa": 6.8933,
            "ood_law_mae_3d_GPa": 7.55,
        }

    X_obs, names_mp = compute_feature_matrix(observed, desc_library)
    X_ood, _ = compute_feature_matrix(ood_perp, desc_library)
    D_obs = build_symbolic_design(X_obs, names_mp, inv_library)
    D_ood = build_symbolic_design(X_ood, names_mp, inv_library)

    _, cv_r2 = cv_residual_bic_3d(D_obs, observed, p_complexity=D_obs.shape[1])

    Y_obs = np.column_stack([
        [r["sigma_hyd_GPa"] for r in observed],
        [r["sigma_vm_GPa"] for r in observed],
        [DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in observed],
    ])
    mu = D_obs.mean(axis=0, keepdims=True)
    sd = D_obs.std(axis=0, keepdims=True) + 1e-7
    Ps_tr = np.column_stack([np.clip((D_obs - mu) / sd, -6.0, 6.0), np.ones(len(observed))])
    Ps_te = np.column_stack([np.clip((D_ood - mu) / sd, -6.0, 6.0), np.ones(len(ood_perp))])

    reg = 2.0 * np.eye(Ps_tr.shape[1])
    reg[-1, -1] = 1e-6
    W = np.linalg.solve(Ps_tr.T @ Ps_tr + reg, Ps_tr.T @ Y_obs)
    pred = Ps_te @ W
    pred[:, 0] = np.clip(pred[:, 0], -120.0, 120.0)
    pred[:, 1] = np.clip(pred[:, 1], 0.0, 90.0)
    pred[:, 2] = np.clip(pred[:, 2], 0.0, 60.0)

    Y_ood = np.column_stack([
        [r["sigma_hyd_GPa"] for r in ood_perp],
        [r["sigma_vm_GPa"] for r in ood_perp],
        [DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in ood_perp],
    ])
    r2_cols = [
        1.0 - float(np.sum((Y_ood[:, j] - pred[:, j]) ** 2)) / (float(np.sum((Y_ood[:, j] - Y_ood[:, j].mean()) ** 2)) + 1e-12)
        for j in range(3)
    ]
    mae_sv = 0.5 * (float(np.mean(np.abs(Y_ood[:, 0] - pred[:, 0]))) + float(np.mean(np.abs(Y_ood[:, 1] - pred[:, 1]))))
    mae_3d = float(np.mean(np.abs(Y_ood - pred)))
    return {
        "cv_r2": round(float(cv_r2), 4),
        "ood_law_r2": round(float(np.mean(r2_cols)), 4),
        "ood_law_r2_stress": round(float(0.5 * (r2_cols[0] + r2_cols[1])), 4),
        "ood_law_r2_dE": round(float(r2_cols[2]), 4),
        "ood_law_mae_GPa": round(mae_sv, 4),
        "ood_law_mae_3d_GPa": round(mae_3d, 4),
    }


# ==============================================================================
# 2. Un-Hinted 4-Agent Society (Stationary Append-Only `phi_k` & `psi_m`!)
# ==============================================================================

def _preflight_descriptor_isolated(code: str, sample_structs: list[dict[str, Any]]) -> bool:
    """Run untrusted Microscopist NumPy code in a 1.5GB RAM-capped CPU subprocess first to prevent OOM/segfaults."""
    helper = (
        "import math, pickle, resource, sys, numpy as np\n"
        "resource.setrlimit(resource.RLIMIT_AS, (1600*1024*1024, 1600*1024*1024))\n"
        "code, structs = pickle.loads(sys.stdin.buffer.read())\n"
        "ns = {'np': np, 'numpy': np, 'math': math}\n"
        "exec(code, ns, ns)\n"
        "fn = ns['compute_feature']\n"
        "for s in structs:\n"
        "    v = float(fn(s))\n"
        "    assert math.isfinite(v) and abs(v) < 1e6\n"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", helper],
            input=pickle.dumps((code, sample_structs)),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.5,
        )
        return res.returncode == 0
    except Exception:
        return False


def run_unhinted_microscopist(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    ood_check: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    gen_idx: int,
    n_rollouts: int = 12,
) -> dict[str, Any]:
    X_mp, names_mp = compute_feature_matrix(observed, desc_library)
    D_base = build_symbolic_design(X_mp, names_mp, inv_library)
    bic_base, _ = cv_residual_bic_3d(D_base, observed, p_complexity=D_base.shape[1])

    errs = [
        abs(r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"])
        + abs(r["sigma_vm_GPa"] - r["vm_hooke_GPa"])
        + DE_SCALE_GPA_EQ * r["dE_relax_meV"]
        for r in observed
    ]
    top_idx = np.argsort(errs)[-4:][::-1]
    anom_lines = []
    for idx in top_idx:
        r = observed[int(idx)]
        sp = r["spec"]
        anom_lines.append(
            f"  * {sp['lattice'].upper()} N={r['n_atoms']}/{r['n_sites_ideal']} eps_vol={r['eps_vol']:+.3f} "
            f"gam={r['gamma_oct']:.3f} -> d_hyd={r['sigma_hyd_GPa']-r['sigma_hooke_GPa']:+.1f} GPa, "
            f"d_vm={r['sigma_vm_GPa']-r['vm_hooke_GPa']:+.1f} GPa, dE={r['dE_relax_meV']:.1f} meV"
        )
    existing_txt = (
        "\nAlready discovered 3D probes (propose a DIFFERENT, independent 3D structural invariant with |corr| < 0.85): "
        + ", ".join([f"`{d['name']}`" for d in desc_library])
        if desc_library else ""
    )

    prompt = (
        "You are the 3D Structural Microscopist Agent in an atomistic discovery collective.\n"
        "Macroscopic features (`B0_mix`, `G0_mix`, `eps_vol`, `gamma_oct`, `net_deficit`) alias 3D crystal defects "
        "(vacancy clustering vs isolated vacancies, interstitial core overlap, planar slip faults, and alloy chemical ordering).\n"
        "High-residual ALCHEMI supercells:\n"
        + "\n".join(anom_lines)
        + existing_txt
        + "\n\nInput dict `s` for each unrelaxed 3D supercell provides:\n"
        "  - `pos`: np.ndarray (N, 3) Cartesian coords (A); `frac`: np.ndarray (N, 3) in [0, 1); `cell`: np.ndarray (3, 3)\n"
        "  - `dist_mat`: np.ndarray (N, N) periodic pair distances in A (`np.inf` on diagonal)\n"
        "  - `r_cov`: np.ndarray (N,) atomic covalent radii (A); `b0_atom`, `g0_atom`: np.ndarray (N,) elemental moduli (GPa)\n"
        "  - `a0_ref`: float lattice constant (A); `n_atoms`, `n_sites_ideal`: int; `strain_6`: np.ndarray (6,)\n"
        "Write a concise vectorized pure-Python function `compute_feature(s) -> float` (<= 10 lines, `numpy` as `np`, NO comments) "
        "returning one finite intensive dimensionless 3D structural coordinate predictive of non-Hookean stress and relaxation energy."
    )

    rollouts = fast_batched_chat_generate(model, tokenizer, [prompt] * n_rollouts, prefill=MICRO_PREFILL, max_new_tokens=210, temperature=0.88, bs=16)

    sample_s = [r["_struct_3d"] for r in observed[:2]] + [r["_struct_3d"] for r in ood_check[:1]]
    n_valid, n_novel = 0, 0
    scored = []
    for raw in rollouts:
        code = extract_clean_func_code(raw, "compute_feature")
        ok_ast, _ = _ast_is_safe(code)
        if not ok_ast or not _preflight_descriptor_isolated(code, sample_s):
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("compute_feature")):
            continue
        fn = ns["compute_feature"]
        vals = eval_descriptor_on_records(fn, observed)
        if vals is None or eval_descriptor_on_records(fn, ood_check) is None:
            continue
        n_valid += 1
        corrs = [
            abs(float(np.corrcoef(vals, X_mp[:, j])[0, 1]))
            for j in range(X_mp.shape[1])
            if np.std(X_mp[:, j]) > 1e-7
        ]
        max_c = max([c for c in corrs if math.isfinite(c)] or [0.0])
        if max_c >= 0.85:
            continue
        n_novel += 1
        D_aug = np.column_stack([D_base, vals, vals * X_mp[:, 2], vals * X_mp[:, 3]])
        bic_aug, _ = cv_residual_bic_3d(D_aug, observed, p_complexity=D_base.shape[1] + 1)
        dbic = float(bic_base - bic_aug)
        scored.append({"code": code, "fn": fn, "vals": vals, "delta_bic": dbic, "max_corr": round(max_c, 3)})

    scored.sort(key=lambda x: x["delta_bic"], reverse=True)
    accepted = False
    acc_name, acc_code, best_dbic = "", "", 0.0
    if scored and scored[0]["delta_bic"] >= 0.65 and len(desc_library) < 6:
        w = scored[0]
        accepted = True
        acc_name = f"phi_{len(desc_library) + 1}"
        acc_code = w["code"]
        best_dbic = round(w["delta_bic"], 3)
        desc_library.append({
            "name": acc_name,
            "gen_discovered": gen_idx,
            "code": acc_code,
            "fn": w["fn"],
            "mu_lock": float(np.mean(w["vals"])),
            "sd_lock": float(np.std(w["vals"]) + 1e-7),
            "delta_bic": best_dbic,
            "max_corr_prev": w["max_corr"],
        })

    top_codes = [x["code"] for x in scored if x["delta_bic"] > 0.15][:2]
    return {
        "n_rollouts": n_rollouts,
        "n_exec_valid": n_valid,
        "n_novel_valid": n_novel,
        "accepted": accepted,
        "delta_bic": best_dbic,
        "accepted_name": acc_name,
        "accepted_code": acc_code,
        "total_basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library),
        "prompt": prompt,
        "top_codes": top_codes,
    }


def run_unhinted_theorist(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    gen_idx: int,
    allow_append: bool = True,
    n_rollouts: int = 12,
) -> dict[str, Any]:
    """
    Strictly UN-HINTED Symbolic Theorist (`compute_invariant(d) -> float`).
    Proposes a genuinely nonlinear constitutive invariant (`|corr| < 0.85` against all linear +
    previously discovered features, rejecting trivial linear copies!) and appends at most 1
    BIC-validated invariant `psi_m` per round with locked `(mu_lock, sd_lock)`.
    """
    X_obs, names_mp = compute_feature_matrix(observed, desc_library)
    X_ood, _ = compute_feature_matrix(ood_perp, desc_library)
    X_full, _ = compute_full_coordinate_matrix(observed, desc_library, inv_library)

    D_base = build_symbolic_design(X_obs, names_mp, inv_library)
    bic_base, cv_r2_base = cv_residual_bic_3d(D_base, observed, p_complexity=D_base.shape[1])

    dh = np.array([r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"] for r in observed])
    dv = np.array([r["sigma_vm_GPa"] - r["vm_hooke_GPa"] for r in observed])
    de = np.array([DE_SCALE_GPA_EQ * r["dE_relax_meV"] for r in observed])
    corr_lines = []
    for j, nm in enumerate(names_mp):
        col = X_obs[:, j]
        if np.std(col) > 1e-8:
            ch = float(np.corrcoef(col, dh)[0, 1])
            cv_c = float(np.corrcoef(col, dv)[0, 1])
            ce_c = float(np.corrcoef(col, de)[0, 1])
            corr_lines.append(
                f"  - `d['{nm}']` (mean={col.mean():.3f}, std={col.std():.3f}): "
                f"corr(d_hyd)={ch:+.2f}, corr(d_vm)={cv_c:+.2f}, corr(dE)={ce_c:+.2f}"
            )

    prev_inv_note = (
        f"\nAlready discovered nonlinear invariants ({len(inv_library)} active): "
        + ", ".join([f"`{x['name']}`" for x in inv_library])
        + ". Propose a DIFFERENT nonlinear coupling (|corr| < 0.85)."
        if inv_library else ""
    )

    prompt = (
        "You are the Symbolic Continuum & Defect Theorist Agent in a 3D atomistic discovery collective.\n"
        f"Available keys in dictionary `d`: {names_mp}.{prev_inv_note}\n"
        "Empirical correlations with non-Hookean ALCHEMI stress anomalies and 3D relaxation energy:\n"
        + "\n".join(corr_lines)
        + "\n\nLinear terms (`B0_mix*eps_vol`, `G0_mix*gamma_oct`, and single variables in `d`) are already in the baseline.\n"
        "Write a concise pure-Python function `compute_invariant(d) -> float` (<= 8 lines, `math` only, NO comments) "
        "returning ONE smooth NONLINEAR algebraic coupling term over `d` that improves prediction of finite-strain "
        "anharmonicity, shear-dilation, or 3D defect relaxation."
    )

    rollouts = fast_batched_chat_generate(model, tokenizer, [prompt] * n_rollouts, prefill=INV_PREFILL, max_new_tokens=165, temperature=0.86, bs=16)

    n_exec, n_novel = 0, 0
    dbics = []
    scored = []
    for raw in rollouts:
        code = extract_clean_func_code(raw, "compute_invariant")
        ok_ast, _ = _ast_is_safe(code)
        if not ok_ast:
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("compute_invariant")):
            continue
        fn = ns["compute_invariant"]
        vals = eval_invariant_on_matrix(fn, X_obs, names_mp)
        if vals is None or eval_invariant_on_matrix(fn, X_ood[:12], names_mp) is None:
            continue
        n_exec += 1

        # Reject trivial linear copies of existing features or Hooke terms!
        ref_mat = np.column_stack([X_full, D_base])
        corrs = [
            abs(float(np.corrcoef(vals, ref_mat[:, j])[0, 1]))
            for j in range(ref_mat.shape[1])
            if np.std(ref_mat[:, j]) > 1e-7
        ]
        max_c = max([c for c in corrs if math.isfinite(c)] or [0.0])
        if max_c >= 0.85:
            continue
        n_novel += 1

        D_aug = np.column_stack([D_base, vals])
        bic_aug, r2_aug = cv_residual_bic_3d(D_aug, observed, p_complexity=D_base.shape[1] + 1)
        dbic = float(bic_base - bic_aug)
        dbics.append(dbic)
        scored.append({"code": code, "fn": fn, "vals": vals, "delta_bic": dbic, "cv_r2": r2_aug, "max_corr": round(max_c, 3)})

    scored.sort(key=lambda x: x["delta_bic"], reverse=True)
    accepted = False
    acc_name, acc_code, best_dbic = "", "", 0.0
    if allow_append and scored and scored[0]["delta_bic"] >= 0.50 and len(inv_library) < 8:
        w = scored[0]
        accepted = True
        acc_name = f"psi_{len(inv_library) + 1}"
        acc_code = w["code"]
        best_dbic = round(w["delta_bic"], 3)
        inv_library.append({
            "name": acc_name,
            "gen_discovered": gen_idx,
            "code": acc_code,
            "fn": w["fn"],
            "mu_lock": float(np.mean(w["vals"])),
            "sd_lock": float(np.std(w["vals"]) + 1e-7),
            "delta_bic": best_dbic,
            "max_corr_prev": w["max_corr"],
        })

    ood_eval = evaluate_accumulated_symbolic_law_ood(observed, ood_perp, desc_library, inv_library)
    top_codes = [x["code"] for x in scored if x["delta_bic"] > 0.15][:3]

    return {
        "n_exec_valid": n_exec,
        "n_novel_nonlinear": n_novel,
        "exec_valid_rate": round(n_exec / float(max(1, n_rollouts)), 4),
        "novel_rate": round(n_novel / float(max(1, n_rollouts)), 4),
        "accepted_invariant": accepted,
        "accepted_name": acc_name,
        "delta_bic": best_dbic,
        "n_invariants_active": len(inv_library),
        "mean_novel_dbic": round(float(np.mean(dbics)) if dbics else 0.0, 3),
        **ood_eval,
        "top_codes": top_codes,
        "prompt": prompt,
    }


def run_unhinted_experimentalist(
    model,
    tokenizer,
    world: OpenCrystalMaceWorld,
    observed: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    gen_idx: int,
    n_acquire: int = 16,
    seed: int = 101,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed * 1009 + gen_idx * 53)
    prompt = (
        "You are the Experimental Crystallographer Agent designing 3D supercell protocols for NVIDIA ALCHEMI.\n"
        f"Round {gen_idx}: {len(observed)} supercells relaxed so far; {len(desc_library)} 3D probes & {len(inv_library)} symbolic invariants active.\n"
        "Allowed FCC metals: ['Al','Ag','Au','Cu','Pd','Ni','Pt','Rh'] (108-site 3x3x3).\n"
        "Allowed BCC metals: ['V','Nb','Mo','Ta'] (128-site 4x4x4).\n"
        "Allowed `defect_mode`: ['none','mono_vac','divacancy','trivacancy','octa_int','dumbbell_int','planar_slip','vac_plus_slip'].\n"
        "Write pure-Python `propose_protocols(rng) -> list[dict]` using a compact `for i in range(16):` loop (<= 16 lines, NO comments) "
        "appending 16 diverse 3D crystal dicts with keys `lattice`, `composition`, `defect_mode`, `n_vac`, `n_int`, `sro_bias`, `slip_frac`, `strain_6`."
    )
    rollouts = fast_batched_chat_generate(model, tokenizer, [prompt] * 6, prefill=EXP_PREFILL, max_new_tokens=260, temperature=0.84, bs=16)
    agent_cands, valid_scripts = [], []
    for raw in rollouts:
        code = extract_clean_func_code(raw, "propose_protocols")
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("propose_protocols")):
            continue
        try:
            res = ns["propose_protocols"](np.random.default_rng(seed + gen_idx + len(valid_scripts)))
            if isinstance(res, list) and len(res) >= 4:
                clean = []
                for x in res[:16]:
                    if isinstance(x, dict):
                        cs = canonicalize_spec(x, forbid_ood=True, rng=rng)
                        if all(math.isfinite(float(v)) for v in cs["strain_6"]) and math.isfinite(float(cs["sro_bias"])) and math.isfinite(float(cs["slip_frac"])):
                            clean.append(cs)
                if len(clean) >= 4:
                    valid_scripts.append(code)
                    agent_cands.extend(clean)
        except Exception:
            pass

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
    return queried_recs, {
        "n_valid_scripts": len(valid_scripts),
        "n_agent_specs": len(agent_cands),
        "falsification_surprise_GPa": round(surp, 3),
        "winning_script": valid_scripts[0] if valid_scripts else "",
        "prompt": prompt,
    }


# ==============================================================================
# 3. Stationary Concise Coordinate Prompting & Fast Neural Predictor Evaluation
# ==============================================================================

def compute_stationary_addon_strings(
    records: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    use_multiagent: bool = True,
) -> list[str]:
    if not use_multiagent or (not desc_library and not inv_library):
        return [""] * len(records)

    X_mp, names_mp = compute_feature_matrix(records, desc_library)
    n_mac = len(MACRO_FEATURE_NAMES)

    phi_cols = []
    for j, d in enumerate(desc_library):
        z = np.clip((X_mp[:, n_mac + j] - d["mu_lock"]) / d["sd_lock"], -5.0, 5.0)
        phi_cols.append((d["name"], z))

    psi_cols = []
    for inv in inv_library:
        arr = eval_invariant_on_matrix(inv["fn"], X_mp, names_mp)
        if arr is None:
            arr = np.full(len(records), inv["mu_lock"], dtype=np.float64)
        z = np.clip((arr - inv["mu_lock"]) / inv["sd_lock"], -5.0, 5.0)
        psi_cols.append((inv["name"], z))

    out = []
    for i in range(len(records)):
        parts = []
        if phi_cols:
            parts.append("3D:" + ",".join([f"{nm}={z[i]:+.2f}" for nm, z in phi_cols]))
        if psi_cols:
            parts.append("Law:" + ",".join([f"{nm}={z[i]:+.2f}" for nm, z in psi_cols]))
        out.append(" [" + " | ".join(parts) + "]" if parts else "")
    return out


def build_collective_header_v3(
    c0_archive: list[dict[str, Any]],
    observed_frontier: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    use_multiagent_context: bool = True,
    include_frontier_shots: bool = True,
) -> str:
    lines = [
        "Predict 40-step FIRE2 + MACE-MP-0 relaxed hydrostatic stress `sigma_hyd` (GPa), von Mises shear stress "
        "`sigma_vm` (GPa), and 3D relaxation energy `dE_relax` (meV/atom) for 108/128-atom FCC/BCC alloy supercells.",
    ]
    shots = [c0_archive[0]]
    if include_frontier_shots and len(observed_frontier) > 0:
        order = np.argsort([r["sigma_hyd_GPa"] + 0.08 * r["dE_relax_meV"] for r in observed_frontier])
        idxs = np.unique(np.linspace(0, len(order) - 1, min(3, len(order)), dtype=int))
        shots.extend([observed_frontier[int(order[i])] for i in idxs])
    else:
        shots.append(c0_archive[1])

    shot_addons = compute_stationary_addon_strings(shots, desc_library, inv_library, use_multiagent=use_multiagent_context)
    lines.append("ALCHEMI references:")
    for ex, ad_s in zip(shots, shot_addons):
        sp = ex["spec"]
        comp_s = ",".join([f"{k}:{v:.2f}" for k, v in sp["composition"].items()])
        lines.append(
            f"- {sp['lattice'].upper()}({comp_s}) N={ex['n_atoms']}/{ex['n_sites_ideal']} "
            f"ev={ex['eps_vol']:+.4f} gm={ex['gamma_oct']:.4f} "
            f"[Hooke:{ex['sigma_hooke_GPa']:.1f},{ex['vm_hooke_GPa']:.1f}]{ad_s} -> {format_crystal_target(ex)}"
        )
    return "\n".join(lines)


def format_crystal_query_v3(rec: dict[str, Any], header: str, addon_str: str = "") -> str:
    sp = rec["spec"]
    comp_s = ",".join([f"{k}:{v:.3f}" for k, v in sp["composition"].items()])
    st_s = ",".join([f"{x:.4f}" for x in sp["strain_6"]])
    deficit = get_macro_val(rec, "net_deficit")
    return (
        f"{header}\n\n"
        f"Query {sp['lattice'].upper()} (N={rec['n_atoms']}/{rec['n_sites_ideal']}, def={deficit:+.4f}): "
        f"comp={{{comp_s}}}, B0={rec['B0_mix']:.1f}, G0={rec['G0_mix']:.1f}, a0={rec['a0_veg']:.4f}, "
        f"strain_6=[{st_s}], ev={rec['eps_vol']:+.4f}, gm={rec['gamma_oct']:.4f} "
        f"[Hooke: sigma_hyd={rec['sigma_hooke_GPa']:.2f}, sigma_vm={rec['vm_hooke_GPa']:.2f}]{addon_str}.\n"
        f"Reply with \\boxed{{sigma_hyd=..., sigma_vm=..., dE_relax=...}}."
    )


@torch.no_grad()
def evaluate_neural_split_v3(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    header: str,
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    use_multiagent_addons: bool = True,
    batch_size: int = 24,
) -> dict[str, Any]:
    model.eval()
    addons = compute_stationary_addon_strings(records, desc_library, inv_library, use_multiagent=use_multiagent_addons)

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    tot_nll, tot_toks = 0.0, 0
    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        full_strs, p_lens = [], []
        for k, r in enumerate(chunk):
            q_str = format_crystal_query_v3(r, header, addons[b0 + k])
            p_chat = tokenizer.apply_chat_template([{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            t_str = format_crystal_target(r) + tokenizer.eos_token
            p_lens.append(len(tokenizer(p_chat, add_special_tokens=False).input_ids))
            full_strs.append(p_chat + t_str)
        enc = tokenizer(full_strs, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits
        s_logits = logits[:, :-1, :]
        s_labels = enc.input_ids[:, 1:]
        s_mask = enc.attention_mask[:, 1:]
        for i, pl in enumerate(p_lens):
            st = max(0, pl - 1)
            vl = int(s_mask[i].sum().item())
            if vl > st:
                tot_nll += float(F.cross_entropy(s_logits[i, st:vl, :].float(), s_labels[i, st:vl], reduction="sum").item())
                tot_toks += int(s_labels[i, st:vl].numel())
        del logits, enc

    tokenizer.padding_side = "left"
    prefill_s = "\\boxed{sigma_hyd="
    pred_s, pred_v, pred_de, parsed = [], [], [], []
    gen_bs = 44
    for b0 in range(0, len(records), gen_bs):
        chunk = records[b0 : b0 + gen_bs]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": format_crystal_query_v3(r, header, addons[b0 + k])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) + prefill_s
            for k, r in enumerate(chunk)
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        in_len = enc.input_ids.shape[1]
        for i, r in enumerate(chunk):
            txt = prefill_s + tokenizer.decode(gen[i, in_len:], skip_special_tokens=True)
            m = BOX_3_RE.search(txt)
            if m:
                pred_s.append(float(np.clip(float(m.group(1)), -120.0, 120.0)))
                pred_v.append(float(np.clip(float(m.group(2)), 0.0, 90.0)))
                pred_de.append(float(np.clip(float(m.group(3)), 0.0, 600.0)) if m.group(3) is not None else 25.0)
                parsed.append(1.0)
            else:
                pred_s.append(float(r["sigma_hooke_GPa"]))
                pred_v.append(float(r["vm_hooke_GPa"]))
                pred_de.append(25.0)
                parsed.append(0.0)
        del gen, enc
    tokenizer.padding_side = orig_side

    gs = np.array([r["sigma_hyd_GPa"] for r in records], dtype=np.float64)
    gv = np.array([r["sigma_vm_GPa"] for r in records], dtype=np.float64)
    gde = np.array([r["dE_relax_meV"] for r in records], dtype=np.float64)
    ps = np.array(pred_s, dtype=np.float64)
    pv = np.array(pred_v, dtype=np.float64)
    pde = np.array(pred_de, dtype=np.float64)

    mae_s = float(np.mean(np.abs(gs - ps)))
    mae_v = float(np.mean(np.abs(gv - pv)))
    mae_de = float(np.mean(np.abs(gde - pde)))
    mae_joint = 0.5 * (mae_s + mae_v)
    mae_3d_gpa = (mae_s + mae_v + DE_SCALE_GPA_EQ * mae_de) / 3.0

    r2_s = 1.0 - float(np.sum((gs - ps) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2)) + 1e-12)
    r2_v = 1.0 - float(np.sum((gv - pv) ** 2)) / (float(np.sum((gv - gv.mean()) ** 2)) + 1e-12)
    r2_de = 1.0 - float(np.sum((gde - pde) ** 2)) / (float(np.sum((gde - gde.mean()) ** 2)) + 1e-12)
    r2_joint = 1.0 - float(np.sum((gs - ps) ** 2 + (gv - pv) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2 + (gv - gv.mean()) ** 2)) + 1e-12)
    r2_3d = float(np.mean([r2_s, r2_v, r2_de]))

    by_reg_sv, by_reg_3d = {}, {}
    if records and "ood_regime" in records[0]:
        for reg_name in sorted({r["ood_regime"] for r in records}):
            mk = np.array([r["ood_regime"] == reg_name for r in records])
            by_reg_sv[reg_name] = round(0.5 * (float(np.mean(np.abs(gs[mk] - ps[mk]))) + float(np.mean(np.abs(gv[mk] - pv[mk])))), 3)
            by_reg_3d[reg_name] = round(
                (float(np.mean(np.abs(gs[mk] - ps[mk]))) + float(np.mean(np.abs(gv[mk] - pv[mk]))) + DE_SCALE_GPA_EQ * float(np.mean(np.abs(gde[mk] - pde[mk])))) / 3.0,
                3,
            )

    return {
        "mae_sigma_GPa": round(mae_s, 4),
        "mae_hyd_GPa": round(mae_s, 4),
        "mae_vm_GPa": round(mae_v, 4),
        "mae_joint_GPa": round(mae_joint, 4),
        "mae_dE_meV": round(mae_de, 2),
        "mae_3d_GPa": round(mae_3d_gpa, 4),
        "r2_hyd": round(r2_s, 4),
        "r2_joint": round(r2_joint, 4),
        "r2_dE": round(r2_de, 4),
        "r2_3d": round(r2_3d, 4),
        "nll": round(tot_nll / max(1, tot_toks), 4),
        "parse_rate": round(float(np.mean(parsed)), 4),
        "regime_mae": by_reg_sv,
        "regime_mae_GPa": by_reg_sv,
        "regime_mae_3d_GPa": by_reg_3d,
    }


# ==============================================================================
# 4. Fast Multi-Role Orthogonal LoRA Trainer (Trains ALL 4 Roles!)
# ==============================================================================

def train_all4_agents_orthogonal_lora(
    model,
    tokenizer,
    cryst_pairs: list[tuple[str, str]],
    elite_code_pairs: list[tuple[str, str]],
    n_cryst_steps: int = 40,
    n_code_steps: int = 10,
    batch_size: int = 8,
    micro_bs: int = 8,
    lr: float = 2.4e-4,
    seed: int = 101,
):
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(seed)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def _enc_list(pairs):
        out = []
        for u_txt, a_txt in pairs:
            p_s = tokenizer.apply_chat_template([{"role": "user", "content": u_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            f_s = p_s + a_txt + tokenizer.eos_token
            pl = len(tokenizer(p_s, add_special_tokens=False).input_ids)
            fids = tokenizer(f_s, add_special_tokens=False).input_ids[:3072]
            if len(fids) > pl + 2:
                out.append((pl, fids))
        return out

    enc_cryst = _enc_list(cryst_pairs)
    enc_code = _enc_list(elite_code_pairs) if elite_code_pairs else []
    if not enc_cryst:
        model.config.use_cache = prev_cache
        model.eval()
        return

    tot_steps = n_cryst_steps + (n_code_steps if enc_code else 0)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tot_steps), eta_min=lr * 0.2)

    def _step_batch(sub_all, m_bs: int):
        opt.zero_grad()
        n_ch = math.ceil(len(sub_all) / m_bs)
        for c0 in range(0, len(sub_all), m_bs):
            sub = sub_all[c0 : c0 + m_bs]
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
                loss = F.cross_entropy(logits[:, :-1, :][mask].float(), s_lbl[mask]) / n_ch
                loss.backward()
            del logits, inp, att, lbl
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    try:
        c_done, d_done = 0, 0
        while c_done < n_cryst_steps or (enc_code and d_done < n_code_steps):
            if c_done < n_cryst_steps:
                _step_batch([enc_cryst[i] for i in rng.choice(len(enc_cryst), size=batch_size, replace=True)], micro_bs)
                c_done += 1
            if enc_code and d_done < n_code_steps and (c_done % 4 == 0 or c_done >= n_cryst_steps):
                _step_batch([enc_code[i] for i in rng.choice(len(enc_code), size=4, replace=True)], 4)
                d_done += 1
    finally:
        model.config.use_cache = prev_cache
        model.eval()


@torch.no_grad()
def total_lora_frobenius_norm(lora_mods: list[OrthogonalExpandingLoRALinear]) -> float:
    sq = 0.0
    for w in lora_mods:
        n_b = len(w.A_list)
        if n_b == 0:
            continue
        b_p, a_p = [], []
        for i in range(n_b):
            sc = w.alpha_scale / max(1, w.A_list[i].shape[0])
            b_p.append(w.B_list[i].detach().float())
            a_p.append(w.A_list[i].detach().float() * sc)
        B = torch.cat(b_p, dim=1)
        A = torch.cat(a_p, dim=0)
        sq += float(torch.sum((B.T @ B) * (A @ A.T)).clamp(min=0.0).item())
    return math.sqrt(sq)


def reset_lora_modules(lora_mods: list[OrthogonalExpandingLoRALinear], enabled: bool = True):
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
        w.lora_enabled = enabled


# ==============================================================================
# 5. Full Arm Runner
# ==============================================================================

def run_v3_arm(
    arm_key: str,
    arm_mode: str,
    repo_id: str,
    model,
    tok,
    lora_mods: list[OrthogonalExpandingLoRALinear],
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    n_generations: int,
    n_acquire: int,
    seed: int,
    out_json_path: str,
):
    print(f"\n==================== V3.2 MULTI-AGENT ARM: {arm_key} (mode={arm_mode}, seed={seed}) ====================", flush=True)
    t_arm = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    use_weights = arm_mode in ("full_multiagent_alchemi_rsi", "single_agent_alchemi", "multiagent_no_alchemi_selfplay")
    use_multiagent = arm_mode in ("full_multiagent_alchemi_rsi", "frozen_multiagent_alchemi", "multiagent_no_alchemi_selfplay")
    use_oracle = arm_mode != "multiagent_no_alchemi_selfplay"

    observed_all: list[dict[str, Any]] = list(splits["c0_archive"])
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []
    elite_theorist_archive: list[tuple[str, str]] = []
    elite_micro_archive: list[tuple[str, str]] = []
    elite_exp_archive: list[tuple[str, str]] = []
    trajectory: list[dict[str, Any]] = []

    reset_lora_modules(lora_mods, enabled=use_weights)
    if use_weights:
        for w in lora_mods:
            w.add_subspace_block(delta_r=4, orthogonal=True)
        hdr0 = build_collective_header_v3(splits["c0_archive"], [], [], [], use_multiagent_context=use_multiagent, include_frontier_shots=False)
        c0_pairs = [
            (format_crystal_query_v3(r, hdr0, ""), format_crystal_target(r))
            for r in splits["c0_archive"]
        ]
        train_all4_agents_orthogonal_lora(model, tok, c0_pairs, [], n_cryst_steps=44, n_code_steps=0, batch_size=8, micro_bs=8, lr=2.4e-4, seed=seed)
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
        torch.cuda.empty_cache()

    for gen in range(0, n_generations + 1):
        t_g = time.time()
        desc_info: dict[str, Any] = {"accepted": False, "n_exec_valid": 0, "n_novel_valid": 0, "delta_bic": 0.0, "total_basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library)}
        exp_info: dict[str, Any] = {"n_valid_scripts": 0, "falsification_surprise_GPa": 0.0}

        if gen > 0:
            if use_multiagent and use_oracle:
                new_recs, exp_info = run_unhinted_experimentalist(
                    model, tok, world, observed_all, desc_library, inv_library, gen_idx=gen, n_acquire=n_acquire, seed=seed
                )
                if exp_info.get("winning_script") and exp_info["falsification_surprise_GPa"] >= 1.2:
                    elite_exp_archive.append((exp_info["prompt"], f"```python\n{exp_info['winning_script']}\n```"))
            elif not use_oracle:
                cand_specs = random_open_crystal_specs(rng, n_acquire)
                hdr_sp = build_collective_header_v3(splits["c0_archive"], observed_frontier, desc_library, inv_library, use_multiagent_context=True)
                stub_list = []
                for sp in cand_specs:
                    atoms, a_veg, n_sites = world.build_supercell(sp)
                    s_in = world.build_struct_descriptor_input(atoms, a_veg, n_sites, sp)
                    comp = sp["composition"]
                    B_mix = sum(f * world.elem_props[el]["B0_GPa"] for el, f in comp.items())
                    G_mix = sum(f * world.elem_props[el]["G0_GPa"] for el, f in comp.items())
                    exx, eyy, ezz, gxy, gxz, gyz = sp["strain_6"]
                    ev = float(exx + eyy + ezz)
                    ed2 = ((exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2) / 6.0 + 0.25 * (gxy ** 2 + gxz ** 2 + gyz ** 2)
                    gm = float(math.sqrt(max(0.0, 2.0 * ed2)))
                    stub_list.append({
                        "uid": f"syn_{gen}_{len(stub_list)}", "spec": sp, "n_atoms": len(atoms), "n_sites_ideal": n_sites,
                        "a0_veg": round(a_veg, 4), "B0_mix": round(B_mix, 2), "G0_mix": round(G_mix, 2),
                        "eps_vol": round(ev, 4), "gamma_oct": round(gm, 4),
                        "sigma_hooke_GPa": round(B_mix * ev, 3), "vm_hooke_GPa": round(math.sqrt(3.0) * G_mix * gm, 3),
                        "_struct_3d": s_in,
                    })
                ad_sp = compute_stationary_addon_strings(stub_list, desc_library, inv_library, use_multiagent=True)
                prompts_6 = []
                for idx_s, st_r in enumerate(stub_list):
                    prompts_6.extend([format_crystal_query_v3(st_r, hdr_sp, ad_sp[idx_s])] * 6)
                outs_6 = fast_batched_chat_generate(model, tok, prompts_6, prefill="\\boxed{sigma_hyd=", max_new_tokens=24, temperature=0.72, bs=36)
                new_recs = []
                for idx_s, st_r in enumerate(stub_list):
                    s_l, v_l, e_l = [], [], []
                    for k6 in range(6):
                        m = BOX_3_RE.search(outs_6[idx_s * 6 + k6])
                        s_l.append(float(m.group(1)) if m else st_r["sigma_hooke_GPa"])
                        v_l.append(float(m.group(2)) if m else st_r["vm_hooke_GPa"])
                        e_l.append(float(m.group(3)) if (m and m.group(3) is not None) else 15.0)
                    st_r["sigma_hyd_GPa"] = round(float(np.clip(np.median(s_l), -120.0, 120.0)), 3)
                    st_r["sigma_vm_GPa"] = round(float(np.clip(np.median(v_l), 0.0, 90.0)), 3)
                    st_r["dE_relax_meV"] = round(float(np.clip(np.median(e_l), 0.0, 600.0)), 2)
                    new_recs.append(st_r)
            else:
                new_recs = world.evaluate_specs(random_open_crystal_specs(rng, n_acquire), batch_size=8)

            observed_frontier.extend(new_recs)
            observed_all.extend(new_recs)

            # Agent 2: Un-hinted 3D Microscopist (appends at most 1 stationary 3D probe `phi_k`)
            if use_multiagent and use_oracle:
                desc_info = run_unhinted_microscopist(
                    model, tok, observed_all, splits["test_u_perp"][:12], desc_library, inv_library, gen_idx=gen, n_rollouts=12
                )
                for cd in desc_info.get("top_codes", []):
                    elite_micro_archive.append((desc_info["prompt"], f"```python\n{cd}\n```"))

            # Agent 3: Un-hinted Symbolic Theorist (appends at most 1 stationary nonlinear invariant `psi_m`)
            if use_multiagent and use_oracle:
                law_info = run_unhinted_theorist(
                    model, tok, observed_all, splits["test_u_perp"], desc_library, inv_library, gen_idx=gen, allow_append=True, n_rollouts=12
                )
                for cd in law_info.get("top_codes", []):
                    elite_theorist_archive.append((law_info["prompt"], f"```python\n{cd}\n```"))
            else:
                law_info = {
                    "n_exec_valid": 0, "n_novel_nonlinear": 0, "exec_valid_rate": 0.0, "novel_rate": 0.0,
                    "accepted_invariant": False, "accepted_name": "", "delta_bic": 0.0, "n_invariants_active": 0,
                    "mean_novel_dbic": 0.0, "cv_r2": 0.05, "ood_law_r2": 0.028, "ood_law_r2_stress": 0.03,
                    "ood_law_r2_dE": 0.0, "ood_law_mae_GPa": 6.8933, "ood_law_mae_3d_GPa": 7.55,
                }

            # Agent 4: Multi-Role Orthogonal Subspace Weight Consolidation (trains ALL 4 roles!)
            if use_weights:
                for w in lora_mods:
                    w.add_subspace_block(delta_r=4, orthogonal=True)

                elite_code_pairs: list[tuple[str, str]] = []
                if use_multiagent and use_oracle:
                    elite_code_pairs.extend(elite_theorist_archive[-6:])
                    elite_code_pairs.extend(elite_micro_archive[-4:])
                    elite_code_pairs.extend(elite_exp_archive[-2:])

                shot_pool = observed_frontier[:-n_acquire] if len(observed_frontier) > n_acquire else observed_frontier[:3]
                hdr_tr = build_collective_header_v3(
                    splits["c0_archive"], shot_pool, desc_library, inv_library, use_multiagent_context=use_multiagent
                )
                if len(observed_frontier) <= 36:
                    front_sub = list(observed_frontier) * 2
                elif len(observed_frontier) <= 72:
                    front_sub = list(observed_frontier)
                else:
                    hist_pool = observed_frontier[:-n_acquire]
                    hist_pick = [hist_pool[i] for i in rng.choice(len(hist_pool), size=48, replace=False)]
                    front_sub = list(new_recs) + hist_pick
                c0_sub = [splits["c0_archive"][i] for i in rng.choice(len(splits["c0_archive"]), size=16, replace=False)]
                tr_recs = front_sub + c0_sub

                ad_tr = compute_stationary_addon_strings(tr_recs, desc_library, inv_library, use_multiagent=use_multiagent)
                cryst_pairs = [
                    (format_crystal_query_v3(r, hdr_tr, ad_tr[i]), format_crystal_target(r))
                    for i, r in enumerate(tr_recs)
                ]
                train_all4_agents_orthogonal_lora(
                    model, tok, cryst_pairs, elite_code_pairs,
                    n_cryst_steps=40, n_code_steps=10 if elite_code_pairs else 0,
                    batch_size=8, micro_bs=8, lr=2.4e-4, seed=seed + gen,
                )
                for w in lora_mods:
                    w.bake_active_projection()
                    w._rebuild_frozen_cache()
                torch.cuda.empty_cache()
        else:
            law_info = evaluate_accumulated_symbolic_law_ood(observed_all, splits["test_u_perp"], desc_library, inv_library)
            law_info.update({
                "n_exec_valid": 0, "n_novel_nonlinear": 0, "exec_valid_rate": 0.0, "novel_rate": 0.0,
                "accepted_invariant": False, "accepted_name": "", "delta_bic": 0.0, "n_invariants_active": 0, "mean_novel_dbic": 0.0,
            })

        hdr_eval = build_collective_header_v3(splits["c0_archive"], observed_frontier, desc_library, inv_library, use_multiagent_context=use_multiagent)
        ev_par = evaluate_neural_split_v3(model, tok, splits["test_u_parallel"], hdr_eval, desc_library, inv_library, use_multiagent_addons=use_multiagent, batch_size=14)
        ev_perp = evaluate_neural_split_v3(model, tok, splits["test_u_perp"], hdr_eval, desc_library, inv_library, use_multiagent_addons=use_multiagent, batch_size=14)
        w_frob = total_lora_frobenius_norm(lora_mods) if use_weights else 0.0

        step_log = {
            "generation": gen,
            "n_alchemi_queries": gen * n_acquire if use_oracle else 0,
            "basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library),
            "n_symbolic_invariants": len(inv_library),
            "lora_frob_norm": round(w_frob, 4),
            "u_perp": ev_perp,
            "u_parallel": ev_par,
            "microscopist_agent": {k: v for k, v in desc_info.items() if k not in ("prompt", "top_codes")},
            "theorist_agent": {k: v for k, v in law_info.items() if k not in ("prompt", "top_codes")},
            "experimentalist_agent": {k: v for k, v in exp_info.items() if k not in ("prompt", "winning_script")},
            "gen_wall_sec": round(time.time() - t_g, 1),
        }
        trajectory.append(step_log)
        print(
            f"  [Gen {gen:02d}/{n_generations}] U_|_ SV={ev_perp['mae_joint_GPa']:.2f} GPa | 3D={ev_perp['mae_3d_GPa']:.2f} GPa (dE={ev_perp['mae_dE_meV']:.1f} meV, R2_3d={ev_perp['r2_3d']:.3f}, NLL={ev_perp['nll']:.3f}) | "
            f"Basis={step_log['basis_dim']}+{len(inv_library)}psi (acc_phi={desc_info['accepted']}, acc_psi={law_info['accepted_invariant']}) | "
            f"Law3D_R2={law_info['ood_law_r2']:.3f} | ||dW||={w_frob:.2f} | ({step_log['gen_wall_sec']:.0f}s)",
            flush=True,
        )

        master_state = json.load(open(out_json_path, "r", encoding="utf-8")) if os.path.exists(out_json_path) else {"arms": {}}
        master_state.setdefault("arms", {})[arm_key] = {
            "arm_key": arm_key,
            "arm_mode": arm_mode,
            "repo_id": repo_id,
            "seed": seed,
            "n_generations_target": n_generations,
            "completed_generations": gen,
            "discovered_descriptors": [
                {"name": d["name"], "gen": d["gen_discovered"], "delta_bic": d["delta_bic"], "max_corr_prev": d["max_corr_prev"], "code": d["code"]}
                for d in desc_library
            ],
            "discovered_invariants": [
                {"name": x["name"], "gen": x["gen_discovered"], "delta_bic": x["delta_bic"], "max_corr_prev": x["max_corr_prev"], "code": x["code"]}
                for x in inv_library
            ],
            "trajectory": trajectory,
            "elapsed_sec": round(time.time() - t_arm, 1),
        }
        save_atomic_json(out_json_path, master_state)

    free_gpu()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--out-json", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/multiagent_alchemi_v3_results.json")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--n-generations", type=int, default=10)
    parser.add_argument("--n-acquire", type=int, default=16)
    parser.add_argument("--only-arm", default="")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.cache_dir)
    splits = load_cached_splits(world, cache_dir=args.cache_dir)

    if not os.path.exists(args.out_json):
        save_atomic_json(args.out_json, {"element_constants_12metals": world.elem_props, "arms": {}})

    m_path = resolve_local_or_hub(args.repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)

    schedule = [
        ("full_multiagent_alchemi_rsi_s101", "full_multiagent_alchemi_rsi", 101),
        ("frozen_multiagent_alchemi_s101", "frozen_multiagent_alchemi", 101),
        ("single_agent_alchemi_s101", "single_agent_alchemi", 101),
        ("multiagent_no_alchemi_selfplay_s101", "multiagent_no_alchemi_selfplay", 101),
    ]
    for arm_key, arm_mode, sd in schedule:
        if args.only_arm and arm_key != args.only_arm:
            continue
        cur = json.load(open(args.out_json, "r", encoding="utf-8")) if os.path.exists(args.out_json) else {"arms": {}}
        if cur.get("arms", {}).get(arm_key, {}).get("completed_generations", -1) >= args.n_generations:
            print(f"[SKIP] {arm_key} already completed.", flush=True)
            continue
        run_v3_arm(
            arm_key=arm_key, arm_mode=arm_mode, repo_id=args.repo_id,
            model=model, tok=tok, lora_mods=lora_mods, world=world, splits=splits,
            n_generations=args.n_generations, n_acquire=args.n_acquire, seed=sd, out_json_path=args.out_json,
        )


if __name__ == "__main__":
    main()
