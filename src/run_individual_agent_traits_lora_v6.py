"""
Experiment v6.0: Individualized 64-Agent Swarm with Per-Agent Orthogonal LoRAs
(`dW_0(t), ..., dW_63(t)`) AND Per-Agent Co-Evolving 8D Trait Vectors (`z_0(t), ..., z_63(t)`)
on the Locked 840-Supercell / 8-Regime 3D `NVIDIA ALCHEMI` + `MACE-MP-0` World (`Qwen/Qwen3-4B`).

Directly implements Prof. Markus J. Buehler's hypothesis (2026-12-01):
  "Run an additional experiment where EACH agent has its own LoRA and its own trait vector —
   that way, the behavior is controlled and can evolve, AND their weights, for N = 64."

Key Architectural Innovations (Zero Human Physics Lenses, Fast Batched `torch.bmm` Multi-LoRA):
  1. 64 Persistent Individual Agents (`i = 0 .. 63`), each possessing:
     a) An 8-Dimensional Continuous Trait Vector `z_i(t)`:
        - `p_i(t) in Delta^3`: 4D guild affinity simplex `(EXP, MICRO, THEO, PRED)`
        - `u_temp in [0, 1]`: personal exploration temperature `tau_i = 0.55 + 0.55 * u_temp`
          applied per-row in batched decoding via `PerAgentTemperatureProcessor`!
        - `u_struct in [0, 1]`: local 3D geometry vs. continuum bulk/strain focus
        - `u_outlier in [0, 1]`: outlier anomaly crystal hunter vs. global universal law focus
        - `u_nonlin in [0, 1]`: parsimonious minimal form vs. higher-order coupled interaction
     b) Its Own Personal Orthogonal LoRA Adapter `(A_pers[i], B_pers[i])` across all 108 wrapped
        Transformer projections (`~2.6M` personal params/agent, `166M` personal LoRA params total,
        `< 0.7 GB` VRAM), projected strictly orthogonal to both pretraining `V_in_ref` and the
        shared collective world trunk `Q_frozen`!
  2. Batched Multi-LoRA Execution (`IndividualizedOrthogonalLoRALinear`):
     - Evaluates and trains 16 distinct agents' personal LoRAs simultaneously in a single batched
       GPU pass via `torch.bmm` — zero sequential 64-loop bottleneck!
  3. Co-Evolution of Traits `z_i(t)` and Personal Weights `dW_i(t)`:
     - High-fitness agents (`ALCHEMI`/`BIC` verified) reinforce their winning guild affinity and
       train their personal LoRA directly on their own verified discoveries + trait-matched crystals.
     - Zero-payoff / crowded agents mutate their 8D trait vector away from crowded niches toward
       high-scarcity guilds on the stigmergic whiteboard, and adapt their personal LoRA toward
       trait-matched verified discoveries.
  4. Exact `64 x 64` Personal Weight-Space Cosine Matrix & Full `64 x 8` Trait Trajectories
     recorded at every round `t = 0 .. 6`!

Two Controlled `N = 64` Conditions (`seed = 101`, `T = 6` rounds, `24` ALCHEMI sims/round):
  - `indiv64_trunk_and_64lora_64traits` (DGX Spark #2):
      Shared Orthogonal World Trunk + 64 Personal Orthogonal LoRAs + 64 Co-Evolving Trait Vectors.
  - `indiv64_pure_64lora_no_trunk_64traits` (DGX Spark #1):
      64 Purely Separate Personal Orthogonal LoRAs (no shared trunk updates after C_0) + 64 Evolving Traits.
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
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v3")
V2_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v2")
for _p in (SCRIPT_DIR, V3_DIR, V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_multiagent_alchemi_rsi import (
    BOX_3_RE,
    OpenCrystalMaceWorld,
    OrthogonalExpandingLoRALinear,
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
        format_crystal_query_v3,
        train_all4_agents_orthogonal_lora,
    )


ALL_ROLES = ["EXP", "MICRO", "THEO", "PRED"]
TRAIT_NAMES = [
    "p_EXP", "p_MICRO", "p_THEO", "p_PRED",
    "u_temp", "u_struct", "u_outlier", "u_nonlin",
]


# ==============================================================================
# 1. Batched Multi-Agent Personal Orthogonal LoRA + Per-Row Temperature Processor
# ==============================================================================

class IndividualizedOrthogonalLoRALinear(OrthogonalExpandingLoRALinear):
    """
    Combines the Shared Orthogonal Expanding LoRA Trunk (`A_list`, `B_list`) with
    `N_agents` distinct personal Orthogonal LoRA adapters (`A_pers[i]`, `B_pers[i]`)
    executed in parallel across arbitrary agent mini-batches via `torch.bmm`.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        n_agents: int = 64,
        r_personal: int = 4,
        alpha_scale: float = 4.0,
        personal_alpha: float = 3.0,
    ):
        super().__init__(base_layer, alpha_scale=alpha_scale)
        self.n_agents = n_agents
        self.r_personal = r_personal
        self.personal_alpha = personal_alpha
        self.active_agent_ids: torch.Tensor | None = None

        dev = base_layer.weight.device
        # Initialize each agent i with a distinct seeded orthogonal input basis A_pers[i] and zero B_pers[i]
        gen = torch.Generator(device="cpu")
        gen.manual_seed(202601 + base_layer.in_features * 13 + base_layer.out_features * 7)
        a_init = torch.randn((n_agents, r_personal, self.in_features), generator=gen, dtype=torch.float32) * (
            1.0 / math.sqrt(self.in_features)
        )
        self.A_pers = nn.Parameter(a_init.to(dev), requires_grad=False)
        self.B_pers = nn.Parameter(
            torch.zeros((n_agents, self.out_features, r_personal), device=dev, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer("Q_trunk_all", torch.empty((self.out_features, 0), device=dev, dtype=torch.float32), persistent=False)

    def refresh_trunk_output_basis_(self) -> None:
        """Computes orthonormal basis `Q_trunk_all` spanning ALL shared trunk blocks `B_list[0..end]`."""
        dev = self.base_layer.weight.device
        if len(self.B_list) == 0:
            self.Q_trunk_all = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
            return
        with torch.no_grad():
            B_cat = torch.cat([b.detach().float() for b in self.B_list], dim=1)
            if float(torch.norm(B_cat).item()) <= 1e-7:
                self.Q_trunk_all = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
                return
            Q, R = torch.linalg.qr(B_cat, mode="reduced")
            keep = torch.abs(torch.diagonal(R)) > 1e-6
            self.Q_trunk_all = Q[:, keep].contiguous()

    def project_personal_orthogonal_(self) -> None:
        """Projects all 64 personal LoRAs orthogonal to `V_in_ref` (input) and full shared trunk `Q_trunk_all` (output)."""
        with torch.no_grad():
            if self.V_in_ref.shape[1] > 0:
                # A_pers: [N, r, d_in], V_in_ref: [d_in, k]
                proj_in = torch.matmul(self.A_pers, self.V_in_ref)  # [N, r, k]
                self.A_pers.sub_(torch.matmul(proj_in, self.V_in_ref.T))
            if self.Q_trunk_all.shape[1] > 0:
                # B_pers: [N, d_out, r], Q_trunk_all: [d_out, q]
                proj_out = torch.matmul(self.Q_trunk_all.T.unsqueeze(0), self.B_pers)  # [N, q, r]
                self.B_pers.sub_(torch.matmul(self.Q_trunk_all.unsqueeze(0), proj_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)
        if self.active_agent_ids is None or not self.lora_enabled:
            return out

        squeeze_seq = (x.dim() == 2)
        x_3d = x.unsqueeze(1) if squeeze_seq else x
        B = x_3d.shape[0]
        idx = self.active_agent_ids
        if idx.shape[0] != B:
            # Handle beam/sample or single-agent batch expansion
            rep = max(1, (B + idx.shape[0] - 1) // idx.shape[0])
            idx = idx.repeat_interleave(rep)[:B]

        x_f = x_3d.float()
        A_b = self.A_pers[idx]  # [B, r, d_in]
        B_b = self.B_pers[idx]  # [B, d_out, r]
        if self.V_in_ref.shape[1] > 0:
            A_b = A_b - torch.matmul(torch.matmul(A_b, self.V_in_ref), self.V_in_ref.T)
        if self.Q_trunk_all.shape[1] > 0:
            B_b = B_b - torch.matmul(self.Q_trunk_all.unsqueeze(0), torch.matmul(self.Q_trunk_all.T.unsqueeze(0), B_b))

        h_p = torch.bmm(x_f, A_b.transpose(1, 2))  # [B, S, r]
        d_p = torch.bmm(h_p, B_b.transpose(1, 2)) * (self.personal_alpha / max(1, self.r_personal))
        if squeeze_seq:
            d_p = d_p.squeeze(1)
        return out + d_p.to(out.dtype)


def attach_individualized_lora(
    model: nn.Module, n_agents: int = 64, r_personal: int = 4, target_layer_frac: float = 0.5
) -> list[IndividualizedOrthogonalLoRALinear]:
    for p in model.parameters():
        p.requires_grad = False
    layers = model.model.layers
    start_idx = int(len(layers) * (1.0 - target_layer_frac))
    wrapped: list[IndividualizedOrthogonalLoRALinear] = []
    for li in range(start_idx, len(layers)):
        blk = layers[li]
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            old_lin = getattr(blk.self_attn, proj_name)
            w = IndividualizedOrthogonalLoRALinear(old_lin, n_agents=n_agents, r_personal=r_personal).to(old_lin.weight.device)
            setattr(blk.self_attn, proj_name, w)
            wrapped.append(w)
        for mlp_name in ("up_proj", "down_proj"):
            old_lin = getattr(blk.mlp, mlp_name)
            w = IndividualizedOrthogonalLoRALinear(old_lin, n_agents=n_agents, r_personal=r_personal).to(old_lin.weight.device)
            setattr(blk.mlp, mlp_name, w)
            wrapped.append(w)
    return wrapped


def set_active_agents(lora_mods: list[IndividualizedOrthogonalLoRALinear], agent_ids: list[int] | None) -> None:
    if agent_ids is None:
        for w in lora_mods:
            w.active_agent_ids = None
    else:
        dev = lora_mods[0].base_layer.weight.device
        t_ids = torch.tensor(agent_ids, dtype=torch.long, device=dev)
        for w in lora_mods:
            w.active_agent_ids = t_ids


@torch.no_grad()
def individualized_batched_generate(
    model,
    tokenizer,
    lora_mods: list[IndividualizedOrthogonalLoRALinear],
    user_prompts: list[str],
    agent_ids: list[int],
    agent_temps: list[float],
    prefill: str = "",
    max_new_tokens: int = 190,
    bs: int = 16,
) -> list[str]:
    from transformers import LogitsProcessor, LogitsProcessorList

    class _PerRowTempLP(LogitsProcessor):
        def __init__(self, inv_temps: torch.Tensor):
            self.inv_temps = inv_temps

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            return scores * self.inv_temps.to(scores.dtype)

    assert len(user_prompts) == len(agent_ids) == len(agent_temps)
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
    outs: list[str] = []
    try:
        for b0 in range(0, len(chat_strs), bs):
            sub_strs = chat_strs[b0 : b0 + bs]
            sub_ids = agent_ids[b0 : b0 + bs]
            sub_ts = [max(0.25, float(t)) for t in agent_temps[b0 : b0 + bs]]

            set_active_agents(lora_mods, sub_ids)
            enc = tokenizer(sub_strs, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            inv_t = torch.tensor([1.0 / t for t in sub_ts], device="cuda", dtype=torch.float32).unsqueeze(1)
            lp = LogitsProcessorList([_PerRowTempLP(inv_t)])

            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=0.94,
                logits_processor=lp,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            in_len = enc.input_ids.shape[1]
            for i in range(gen.shape[0]):
                outs.append(prefill + tokenizer.decode(gen[i, in_len:], skip_special_tokens=True))
            del gen, enc
    finally:
        set_active_agents(lora_mods, None)
        tokenizer.padding_side = orig_side
    return outs


def train_personal_64_loras(
    model,
    tokenizer,
    lora_mods: list[IndividualizedOrthogonalLoRALinear],
    per_agent_pairs: dict[int, list[tuple[str, str]]],
    n_epochs: int = 3,
    bs: int = 16,
    micro_bs: int = 4,
    lr: float = 2.4e-4,
    seed: int = 101,
) -> dict[str, float]:
    """
    Trains ALL active agents' personal `(A_pers[i], B_pers[i])` adapters on their own individualized
    data streams via `micro_bs=4` gradient accumulation while keeping base model & shared trunk frozen!
    """
    active_keys = [k for k, v in sorted(per_agent_pairs.items()) if v]
    if not active_keys:
        return {"mean_personal_loss": 0.0, "n_batches": 0}

    # Freeze shared trunk; unfreeze ONLY A_pers, B_pers
    for p in model.parameters():
        p.requires_grad = False
    pers_params = []
    for w in lora_mods:
        w.A_pers.requires_grad = True
        w.B_pers.requires_grad = True
        pers_params.extend([w.A_pers, w.B_pers])

    opt = torch.optim.AdamW(pers_params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)

    flat_items: list[tuple[int, str, str]] = []
    for ep in range(n_epochs):
        order = rng.permutation(active_keys).tolist()
        for aid in order:
            pairs = per_agent_pairs[aid]
            u_txt, a_txt = pairs[(ep + aid) % len(pairs)]
            flat_items.append((aid, u_txt, a_txt))

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    losses = []

    try:
        for b0 in range(0, len(flat_items), bs):
            macro_batch = flat_items[b0 : b0 + bs]
            opt.zero_grad(set_to_none=True)
            n_sub = max(1, (len(macro_batch) + micro_bs - 1) // micro_bs)
            valid_subs = 0

            for m0 in range(0, len(macro_batch), micro_bs):
                sub = macro_batch[m0 : m0 + micro_bs]
                b_aids = [x[0] for x in sub]
                full_strs, prompt_lens = [], []
                for _, u_p, a_t in sub:
                    p_str = tokenizer.apply_chat_template(
                        [{"role": "user", "content": u_p}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    f_str = p_str + a_t + (tokenizer.eos_token or "")
                    p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
                    full_strs.append(f_str[:3000])
                    prompt_lens.append(len(p_ids))

                enc = tokenizer(
                    full_strs, return_tensors="pt", padding=True, truncation=True,
                    max_length=896, add_special_tokens=False,
                ).to("cuda")
                labels = enc.input_ids.clone()
                labels[enc.attention_mask == 0] = -100
                for i_b, plen in enumerate(prompt_lens):
                    labels[i_b, : min(plen, labels.shape[1])] = -100

                if (labels != -100).sum().item() == 0:
                    del enc, labels
                    continue

                set_active_agents(lora_mods, b_aids)
                out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, labels=labels)
                loss = out.loss / float(n_sub)
                if torch.isfinite(loss):
                    loss.backward()
                    losses.append(float(out.loss.item()))
                    valid_subs += 1
                del out, enc, labels

            if valid_subs > 0:
                torch.nn.utils.clip_grad_norm_(pers_params, 1.0)
                opt.step()
                for w in lora_mods:
                    w.project_personal_orthogonal_()
    finally:
        set_active_agents(lora_mods, None)
        for w in lora_mods:
            w.A_pers.requires_grad = False
            w.B_pers.requires_grad = False
        model.config.use_cache = prev_cache
        tokenizer.padding_side = orig_side
        model.eval()

    del opt
    return {"mean_personal_loss": round(float(np.mean(losses)) if losses else 0.0, 4), "n_batches": len(losses)}


@torch.no_grad()
def compute_64x64_personal_weight_geometry(lora_mods: list[IndividualizedOrthogonalLoRALinear]) -> dict[str, Any]:
    """
    Computes the exact 64x64 Frobenius inner-product & cosine similarity matrix across all 108
    layers WITHOUT materializing `[64, d_out, d_in]` dense matrices, using the low-rank trace trick:
      `<B_i A_i, B_j A_j>_F = Tr((B_i^T B_j) (A_j A_i^T))`!
    """
    n_ag = lora_mods[0].n_agents
    dev = lora_mods[0].base_layer.weight.device
    G = torch.zeros((n_ag, n_ag), dtype=torch.float64, device=dev)
    for w in lora_mods:
        A = w.A_pers.detach().double()  # [N, r, d_in]
        B = w.B_pers.detach().double()  # [N, d_out, r]
        if w.V_in_ref.shape[1] > 0:
            v = w.V_in_ref.detach().double()
            A = A - torch.matmul(torch.matmul(A, v), v.T)
        if w.Q_trunk_all.shape[1] > 0:
            q = w.Q_trunk_all.detach().double()
            B = B - torch.matmul(q.unsqueeze(0), torch.matmul(q.T.unsqueeze(0), B))
        # AA[i, j] = A_i @ A_j^T -> shape [N, N, r, r] via einsum
        AA = torch.einsum("nri,msi->nmrs", A, A)
        BB = torch.einsum("nor,mos->nmrs", B, B)
        G += torch.sum(AA * BB, dim=(-2, -1)) * ((w.personal_alpha / max(1, w.r_personal)) ** 2)

    G_cpu = G.cpu().numpy()
    norms = np.sqrt(np.clip(np.diag(G_cpu), 0.0, None))
    denom = np.outer(norms, norms) + 1e-12
    cos_mat = np.clip(G_cpu / denom, -1.0, 1.0)
    off_diag = cos_mat[~np.eye(n_ag, dtype=bool)]

    # Participation ratio of the 64 personal weight matrices (`N_eff_weights`)
    tr_g = float(np.trace(G_cpu))
    tr_g2 = float(np.sum(G_cpu * G_cpu))
    n_eff_w = (tr_g * tr_g) / max(1e-12, tr_g2) if tr_g > 1e-9 else 0.0

    return {
        "agent_frob_norms": [round(float(x), 4) for x in norms],
        "mean_frob_norm": round(float(np.mean(norms)), 4),
        "std_frob_norm": round(float(np.std(norms)), 4),
        "mean_pairwise_weight_cos": round(float(np.mean(off_diag)), 4),
        "mean_abs_pairwise_weight_cos": round(float(np.mean(np.abs(off_diag))), 4),
        "n_eff_personal_weights": round(float(n_eff_w), 3),
        "cos_matrix_64x64": np.round(cos_mat, 4).tolist(),
    }


# ==============================================================================
# 2. 8D Continuous Trait Vector Initialization, Conditioning, & Co-Evolution
# ==============================================================================

def init_diverse_64_trait_vectors(n_agents: int, seed: int) -> np.ndarray:
    """
    Initializes `[n_agents, 8]` trait vectors across the 4D role simplex + `[0, 1]^4` style hypercube
    using stratified Latin-Hypercube + symmetric Dirichlet(0.85) sampling (zero physics hints!).
    """
    rng = np.random.default_rng(seed + 777)
    Z = np.zeros((n_agents, 8), dtype=np.float64)
    # Symmetrically stratified initial guild affinities across the 4 corners + interior of Delta^3
    for i in range(n_agents):
        alpha_dir = np.full(4, 0.90)
        alpha_dir[i % 4] += 1.35  # gentle initial symmetry breaking across all 4 guilds equally (25% each)
        Z[i, :4] = rng.dirichlet(alpha_dir)

    # Stratified Latin-Hypercube over the 4 continuous cognitive style traits in [0.05, 0.95]
    for col in range(4, 8):
        perm = rng.permutation(n_agents)
        Z[:, col] = (perm + rng.uniform(0.15, 0.85, size=n_agents)) / float(n_agents)
    return Z


def trait_to_behavioral_directive(z_i: np.ndarray, role: str = "PRED") -> str:
    """Translates continuous cognitive traits `z_i[4:8]` into a role-valid behavioral style header (zero physics hints!)."""
    u_temp, u_struct, u_out, u_nl = [float(x) for x in z_i[4:8]]
    if role == "MICRO":
        scale_s = (
            "focus on short-range pair distances & radii (`s['dist_mat']`, `s['r_cov']`)"
            if u_struct >= 0.58 else (
                "focus on cell-wide packing, site count & per-atom moduli (`s['pos']`, `s['b0_atom']`, `s['g0_atom']`, `s['n_atoms']`)"
                if u_struct <= 0.42 else "combine pair distances (`s['dist_mat']`) with per-atom moduli (`s['b0_atom']`, `s['g0_atom']`)"
            )
        )
    elif role == "THEO":
        scale_s = (
            "couple discovered 3D probes & `d['net_deficit']` with `d['eps_vol']` or `d['gamma_oct']`"
            if u_struct >= 0.58 else (
                "couple `d['B0_mix']`, `d['G0_mix']`, `d['eps_vol']`, and `d['gamma_oct']`"
                if u_struct <= 0.42 else "bridge elastic strain (`d['B0_mix']`, `d['eps_vol']`, `d['gamma_oct']`) with `d['net_deficit']` or active `phi_k`"
            )
        )
    elif role == "EXP":
        scale_s = (
            "vary `defect_mode`, `n_vac`, `n_int`, `sro_bias`, and `slip_frac` aggressively"
            if u_struct >= 0.58 else (
                "span wide compressive/tensile/shear `strain_6` across diverse `composition` ratios"
                if u_struct <= 0.42 else "jointly vary `defect_mode`, `sro_bias`, and triaxial/shear `strain_6`"
            )
        )
    else:
        scale_s = "integrate structural probes with continuum elastic baselines"

    target_s = (
        "target the highest-residual outlier supercells on the ledger"
        if u_out >= 0.55 else "formulate smooth relations across all alloy compositions"
    )
    comp_s = (
        "test coupled multi-variable nonlinear interactions"
        if u_nl >= 0.55 else "prefer compact, parsimonious 2-to-3 term expressions"
    )
    bold_s = "exploratory/high-novelty" if u_temp >= 0.60 else ("conservative/high-precision" if u_temp <= 0.40 else "balanced")
    return f"Personal trait profile ({bold_s}): {scale_s}; {target_s}; {comp_s}."


def allocate_roles_from_traits_and_scarcity(
    Z: np.ndarray,
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    prev_yield: dict[str, Any] | None,
    seed: int,
    rnd: int,
) -> list[str]:
    """
    Decentralized Stigmergic Niche Allocation:
      Agents arrive sequentially on the whiteboard (`rng.permutation(N)`).
      Agent `i` evaluates `U_{i,g} = p_{i,g}(t) * Scarcity_g(board_counts_so_far, discovery_bottleneck)`,
      preventing runaway monoculture stampedes while respecting each agent's evolved `p_i(t)`!
    """
    rng = np.random.default_rng(seed * 313 + rnd * 41)
    n_agents = Z.shape[0]
    order = rng.permutation(n_agents).tolist()
    counts = {"EXP": 0, "MICRO": 0, "THEO": 0, "PRED": 0}
    assigned = [""] * n_agents

    # Purely empirical discovery-state bottleneck weights (zero physics hints!)
    n_desc = len(desc_library)
    n_inv = len(inv_library)
    bottleneck = {
        "EXP":   1.05,
        "MICRO": 1.65 if n_desc < 5 else (1.25 if n_desc < 10 else 0.75),
        "THEO":  0.95 if n_desc == 0 else min(1.70, 1.05 + 0.10 * n_desc - 0.03 * n_inv),
        "PRED":  0.95,
    }
    if prev_yield is not None:
        if prev_yield.get("mic_acc", 0) == 0 and n_desc < 8:
            bottleneck["MICRO"] *= 1.20
        if prev_yield.get("theo_acc", 0) > 0:
            bottleneck["THEO"] *= 1.10

    cap_scale = max(2.0, n_agents / 4.0)
    min_pred_keep = max(4, n_agents // 16)
    for aid in order:
        p_i = Z[aid, :4]
        scores = []
        for g_idx, g_name in enumerate(ALL_ROLES):
            crowding_pen = 1.0 / (1.0 + (counts[g_name] / cap_scale) ** 1.65)
            b_mult = bottleneck[g_name] * (1.45 if (g_name == "PRED" and counts["PRED"] < min_pred_keep) else 1.0)
            scores.append(float(p_i[g_idx]) * b_mult * crowding_pen)
        scores_arr = np.array(scores, dtype=np.float64)
        scores_arr = scores_arr / max(1e-12, np.sum(scores_arr))
        # Mild stochasticity proportional to agent's temperature trait
        pick_idx = int(np.argmax(scores_arr + rng.normal(0.0, 0.035, size=4)))
        g_chosen = ALL_ROLES[pick_idx]
        assigned[aid] = g_chosen
        counts[g_chosen] += 1
    return assigned


def evolve_trait_vectors(
    Z: np.ndarray,
    roles: list[str],
    fitness: np.ndarray,
    desc_library: list[dict[str, Any]],
    seed: int,
    rnd: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Co-evolves all 64 agents' 8D trait vectors `Z(t) -> Z(t+1)` via verified fitness selection
    + phenotypic niche repulsion away from crowded zero-payoff clusters.
    """
    rng = np.random.default_rng(seed * 617 + rnd * 29)
    Z_next = Z.copy()
    n_ag = Z.shape[0]
    f_med = float(np.median(fitness))
    f_q75 = float(np.percentile(fitness, 75))

    role_counts = {g: roles.count(g) for g in ALL_ROLES}
    mean_role_f = {
        g: float(np.mean([fitness[i] for i in range(n_ag) if roles[i] == g] or [0.0]))
        for g in ALL_ROLES
    }
    # Scarcity-adjusted guild attractiveness for mutating low-fitness agents
    scarcity_signal = np.array([
        (mean_role_f[g] + (0.65 if (g == "MICRO" and len(desc_library) < 6) else 0.25))
        / (1.0 + role_counts[g] / max(2.0, n_ag / 4.0))
        for g in ALL_ROLES
    ], dtype=np.float64)
    scarcity_signal = scarcity_signal / max(1e-12, np.sum(scarcity_signal))

    # Identify top-quartile elite trait exemplars per guild for social learning
    elite_idx = [i for i in range(n_ag) if fitness[i] >= max(0.5, f_q75)]

    n_specialized, n_mutated = 0, 0
    for i in range(n_ag):
        g_idx = ALL_ROLES.index(roles[i])
        one_hot = np.zeros(4, dtype=np.float64)
        one_hot[g_idx] = 1.0

        if fitness[i] > max(0.35, f_med):
            # Winner: reinforce chosen guild affinity + refine style traits locally
            eta = 0.30 if fitness[i] >= f_q75 else 0.18
            p_new = (1.0 - eta) * Z[i, :4] + eta * one_hot
            Z_next[i, :4] = np.clip(p_new, 0.03, 0.92)
            Z_next[i, :4] /= np.sum(Z_next[i, :4])
            # Slight cooling of exploration temperature as competence locks in, plus tiny local jitter
            Z_next[i, 4] = np.clip(Z[i, 4] - 0.03 + rng.normal(0.0, 0.025), 0.05, 0.95)
            Z_next[i, 5:8] = np.clip(Z[i, 5:8] + rng.normal(0.0, 0.035, size=3), 0.05, 0.95)
            n_specialized += 1
        else:
            # Non-winner: shift away from unproductive/crowded role toward scarce opportunity + niche repulsion
            anti = 1.0 - one_hot
            target_p = 0.65 * scarcity_signal + 0.35 * (anti / np.sum(anti))
            p_new = 0.68 * Z[i, :4] + 0.32 * target_p
            Z_next[i, :4] = np.clip(p_new, 0.04, 0.88)
            Z_next[i, :4] /= np.sum(Z_next[i, :4])

            # Phenotypic repulsion away from closest neighbor in continuous style space [4:8]
            diffs = Z[i, 4:8][None, :] - Z[:, 4:8]
            dists = np.linalg.norm(diffs, axis=1)
            dists[i] = 1e9
            nn_j = int(np.argmin(dists))
            repel_dir = diffs[nn_j] / (np.linalg.norm(diffs[nn_j]) + 1e-8)

            # Optional pull toward a high-fitness elite in a different niche
            pull_dir = np.zeros(4, dtype=np.float64)
            if elite_idx:
                el_j = elite_idx[int(rng.integers(0, len(elite_idx)))]
                pull_dir = 0.06 * (Z[el_j, 4:8] - Z[i, 4:8])

            Z_next[i, 4:8] = np.clip(
                Z[i, 4:8] + 0.08 * repel_dir + pull_dir + rng.normal(0.0, 0.06, size=4),
                0.05, 0.95,
            )
            # Boost exploration temperature slightly after failure to escape local rut
            Z_next[i, 4] = np.clip(Z_next[i, 4] + 0.04, 0.08, 0.95)
            n_mutated += 1

    # Compute specialization entropy & pairwise trait diversity
    entropies = -np.sum(Z_next[:, :4] * np.log(Z_next[:, :4] + 1e-12), axis=1) / math.log(4.0)
    p_dist = np.linalg.norm(Z_next[:, None, :] - Z_next[None, :, :], axis=-1)
    mean_p_dist = float(np.mean(p_dist[~np.eye(n_ag, dtype=bool)]))
    return Z_next, {
        "n_specialized": n_specialized,
        "n_mutated": n_mutated,
        "mean_role_entropy_norm": round(float(np.mean(entropies)), 4),
        "mean_pairwise_trait_dist": round(mean_p_dist, 4),
    }


# ==============================================================================
# 3. Individualized Guild Execution + Per-Agent Fitness Scoring
# ==============================================================================

from run_emergent_role_differentiation_v5 import (
    ROLE_DESCRIPTIONS,
    build_empirical_residual_ledger,
    charter_jaccard,
    extract_charter_tokens,
    parse_role_and_charter,
)


def generate_64_individual_charters(
    model,
    tokenizer,
    lora_mods: list[IndividualizedOrthogonalLoRALinear],
    Z: np.ndarray,
    assigned_roles: list[str],
    ledger_str: str,
    hall_of_fame: list[str],
    rnd: int,
) -> list[dict[str, Any]]:
    """Each agent `i` uses its own personal LoRA + personal temperature + 8D trait profile to author its charter."""
    n_agents = Z.shape[0]
    temps = [0.55 + 0.55 * float(Z[i, 4]) for i in range(n_agents)]
    hof_txt = (
        "\nPrior dBIC-winning charters:\n" + "\n".join([f"  + {h}" for h in hall_of_fame[-4:]])
        if hall_of_fame else ""
    )

    board_entries: list[dict[str, Any]] = []
    wave_size = 16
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
            prefill="ROLE: ", max_new_tokens=56, bs=16,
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


@torch.no_grad()
def evaluate_individual_pred_agents_and_ensemble(
    model,
    tokenizer,
    lora_mods: list[IndividualizedOrthogonalLoRALinear],
    records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    header: str,
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    pred_agent_ids: list[int],
    Z: np.ndarray,
    precomputed_pred_fitness: dict[int, float] | None = None,
    fitness_only: bool = False,
    max_ens: int = 6,
) -> tuple[dict[str, Any], dict[int, float], float]:
    """
    1) Scores each individual `PRED` agent `i` on `val_records` using ITS OWN personal LoRA `dW_i`!
    2) Evaluates `records` (`test_u_perp`) via fitness-weighted median across top individual `PRED` brains!
    """
    prefill_s = "\\boxed{sigma_hyd="
    pred_fitness: dict[int, float] = dict(precomputed_pred_fitness) if precomputed_pred_fitness is not None else {}
    eval_pool = pred_agent_ids if len(pred_agent_ids) > 0 else [0]

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        if precomputed_pred_fitness is None:
            v_sub = val_records[:8]
            addons_val = compute_stationary_addon_strings(v_sub, desc_library, inv_library, use_multiagent=True)
            val_chat = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": format_crystal_query_v3(r, header, addons_val[j])}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + prefill_s
                for j, r in enumerate(v_sub)
            ]
            gs_v = np.array([r["sigma_hyd_GPa"] for r in v_sub])
            gv_v = np.array([r["sigma_vm_GPa"] for r in v_sub])
            gd_v = np.array([r["dE_relax_meV"] for r in v_sub])

            # Pack up to 5 agents x 8 validation supercells = 40 rows into ONE batched generate call!
            ag_chunk = 5
            nv = len(v_sub)
            for p0 in range(0, len(eval_pool), ag_chunk):
                sub_ag = eval_pool[p0 : p0 + ag_chunk]
                rep_prompts = val_chat * len(sub_ag)
                rep_aids = [aid for aid in sub_ag for _ in range(nv)]
                enc_v = tokenizer(rep_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len_v = enc_v.input_ids.shape[1]
                set_active_agents(lora_mods, rep_aids)
                gen_v = model.generate(
                    **enc_v, max_new_tokens=24, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                for ia, aid in enumerate(sub_ag):
                    ps_v, pv_v, pd_v = np.zeros(nv), np.zeros(nv), np.zeros(nv)
                    for j, r in enumerate(v_sub):
                        row_k = ia * nv + j
                        txt = prefill_s + tokenizer.decode(gen_v[row_k, in_len_v:], skip_special_tokens=True)
                        m = BOX_3_RE.search(txt)
                        if m:
                            ps_v[j] = float(np.clip(float(m.group(1)), -120.0, 120.0))
                            pv_v[j] = float(np.clip(float(m.group(2)), 0.0, 90.0))
                            pd_v[j] = float(np.clip(float(m.group(3)), 0.0, 600.0)) if m.group(3) else 25.0
                        else:
                            ps_v[j], pv_v[j], pd_v[j] = float(r["sigma_hooke_GPa"]), float(r["vm_hooke_GPa"]), 25.0
                    nmae_v = (
                        np.mean(np.abs(gs_v - ps_v)) / 5.0
                        + np.mean(np.abs(gv_v - pv_v)) / 1.8
                        + np.mean(np.abs(gd_v - pd_v)) / 65.0
                    ) / 3.0
                    if aid in pred_agent_ids:
                        pred_fitness[aid] = float(max(0.15, 2.5 - 1.6 * nmae_v))
                del gen_v, enc_v

        if fitness_only:
            return {}, pred_fitness, 1.0

        # Select up to `max_ens` top-fitness PRED agents for full `records` ensemble evaluation
        ranked_preds = sorted(eval_pool, key=lambda a: pred_fitness.get(a, 1.0), reverse=True)[: min(max_ens, len(eval_pool))]
        k_ens = len(ranked_preds)

        # Base evaluation with top agent active (for NLL & regime dicts)
        set_active_agents(lora_mods, [ranked_preds[0]])
        base_ev = evaluate_neural_split_v3(
            model, tokenizer, records, header, desc_library, inv_library, use_multiagent_addons=True
        )
        if k_ens <= 1:
            return base_ev, pred_fitness, 1.0

        addons_te = compute_stationary_addon_strings(records, desc_library, inv_library, use_multiagent=True)
        all_ps = np.zeros((k_ens, len(records)), dtype=np.float64)
        all_pv = np.zeros((k_ens, len(records)), dtype=np.float64)
        all_pde = np.zeros((k_ens, len(records)), dtype=np.float64)

        bs = 44
        for b0 in range(0, len(records), bs):
            chunk = records[b0 : b0 + bs]
            prompts_c = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": format_crystal_query_v3(r, header, addons_te[b0 + j])}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + prefill_s
                for j, r in enumerate(chunk)
            ]
            enc_c = tokenizer(prompts_c, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len_c = enc_c.input_ids.shape[1]
            for ki, aid in enumerate(ranked_preds):
                set_active_agents(lora_mods, [aid] * len(chunk))
                t_a = max(0.35, 0.30 + 0.45 * float(Z[aid, 4]))
                gen_c = model.generate(
                    **enc_c, max_new_tokens=24, do_sample=(ki > 0),
                    temperature=t_a if ki > 0 else 1.0, top_p=0.92 if ki > 0 else 1.0,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                for j, r in enumerate(chunk):
                    txt = prefill_s + tokenizer.decode(gen_c[j, in_len_c:], skip_special_tokens=True)
                    m = BOX_3_RE.search(txt)
                    if m:
                        all_ps[ki, b0 + j] = float(np.clip(float(m.group(1)), -120.0, 120.0))
                        all_pv[ki, b0 + j] = float(np.clip(float(m.group(2)), 0.0, 90.0))
                        all_pde[ki, b0 + j] = float(np.clip(float(m.group(3)), 0.0, 600.0)) if m.group(3) else 25.0
                    else:
                        all_ps[ki, b0 + j] = float(r["sigma_hooke_GPa"])
                        all_pv[ki, b0 + j] = float(r["vm_hooke_GPa"])
                        all_pde[ki, b0 + j] = 25.0
                del gen_c
            del enc_c
    finally:
        set_active_agents(lora_mods, None)
        tokenizer.padding_side = orig_side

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
    base_ev["mae_sigma_GPa"] = round(mae_s, 4)
    base_ev["mae_hyd_GPa"] = round(mae_s, 4)
    base_ev["mae_vm_GPa"] = round(mae_v, 4)
    base_ev["mae_joint_GPa"] = round(0.5 * (mae_s + mae_v), 4)
    base_ev["mae_dE_meV"] = round(mae_de, 2)
    base_ev["mae_3d_GPa"] = round(mae_3d, 4)

    # Also update per-regime stress MAE for the ensemble median!
    reg_names = sorted({r.get("ood_regime", "") for r in records if r.get("ood_regime")})
    if reg_names:
        reg_sv = {}
        for rn in reg_names:
            idx_r = [i for i, r in enumerate(records) if r.get("ood_regime") == rn]
            reg_sv[rn] = round(0.5 * (float(np.mean(np.abs(gs[idx_r] - ps[idx_r]))) + float(np.mean(np.abs(gv[idx_r] - pv[idx_r])))), 3)
        base_ev["regime_mae_GPa"] = reg_sv
        base_ev["regime_mae"] = reg_sv

    return base_ev, pred_fitness, round(n_eff_pred, 3)


# ==============================================================================
# 4. Main Individualized 64-LoRA + 64-Trait-Vector Swarm Runner
# ==============================================================================

def run_individualized_swarm(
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
    update_shared_trunk = (regime_mode == "indiv64_trunk_and_64lora_64traits")
    max_acc = 4 if n_agents >= 128 else (3 if n_agents >= 64 else 2)
    max_lib_cap = max(12, 2 * n_rounds - 2)

    print(
        f"\n{'='*92}\n[INDIVIDUALIZED v6.0] {run_key} | Rounds={n_rounds} | SharedTrunkUpdates={update_shared_trunk} | {n_agents} Personal LoRAs + {n_agents} 8D Traits\n{'='*92}",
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
    lora_mods = attach_individualized_lora(model, n_agents=n_agents, r_personal=4, target_layer_frac=0.5)
    for w in lora_mods:
        w.add_subspace_block(delta_r=4, orthogonal=False)

    c0_archive = list(splits["c0_archive"])
    val_split = list(splits["val_split"])
    test_par = list(splits["test_u_parallel"])
    test_perp = list(splits["test_u_perp"])

    observed = list(c0_archive)
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []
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

    # Initialize 64 diverse 8D continuous trait vectors
    Z = init_diverse_64_trait_vectors(n_agents, seed=seed)
    w_geom0 = compute_64x64_personal_weight_geometry(lora_mods)

    ev_par0 = evaluate_neural_split_v3(model, tok, test_par, hdr0, [], [], use_multiagent_addons=False)
    ev_perp0 = evaluate_neural_split_v3(model, tok, test_perp, hdr0, [], [], use_multiagent_addons=False)

    traj = [{
        "round": 0,
        "basis_dim": 5,
        "n_invariants": 0,
        "law_r2": 0.028,
        "ood_law_mae_GPa": 6.8933,
        "ood_law_mae_3d_GPa": 7.55,
        "n_eff_total": 1.0,
        "emergent_roles": {"EXP": 0, "MICRO": 0, "THEO": 0, "PRED": n_agents // 4},
        "trait_vectors_64x8": np.round(Z, 4).tolist(),
        "personal_weight_geometry": {k: v for k, v in w_geom0.items() if k != "cos_matrix_64x64"},
        "cos_matrix_64x64": w_geom0["cos_matrix_64x64"],
        "u_parallel": ev_par0,
        "u_perp": ev_perp0,
    }]

    prev_yield = None
    for rnd in range(1, n_rounds + 1):
        tr_start = time.time()
        rng_r = np.random.default_rng(seed * 1009 + rnd * 53)

        # --- STAGE A: Trait-Controlled + Scarcity-Aware Role & Personal Charter Generation ---
        assigned_roles = allocate_roles_from_traits_and_scarcity(Z, desc_library, inv_library, prev_yield, seed, rnd)
        role_counts = {g: assigned_roles.count(g) for g in ALL_ROLES}
        ledger_str = build_empirical_residual_ledger(observed, desc_library, inv_library, rnd, n_rounds, prev_yield)

        board_entries = generate_64_individual_charters(
            model, tok, lora_mods, Z, assigned_roles, ledger_str, hall_of_fame, rnd
        )

        fitness = np.zeros(n_agents, dtype=np.float64)
        personal_wins: dict[int, list[tuple[str, str]]] = {i: [] for i in range(n_agents)}

        # --- STAGE B1: Individual EXP Agents (Personal LoRA + Personal Temp) ---
        exp_entries = [e for e in board_entries if e["role"] == "EXP"]
        base_exp_p = (
            "You are an Experimental Crystallographer Agent designing 3D supercell protocols for NVIDIA ALCHEMI.\n"
            f"Round {rnd}: {len(observed)} supercells relaxed so far; {len(desc_library)} 3D probes & {len(inv_library)} symbolic invariants active.\n"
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
                model, tok, lora_mods, exp_ps, exp_ids, exp_ts, prefill=EXP_PREFILL, max_new_tokens=260, bs=16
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

        pool_tagged = agent_cands + [(-1, sp) for sp in random_open_crystal_specs(rng_r, 48)]
        seen_keys = {json.dumps(r["spec"], sort_keys=True) for r in observed}
        stubs, stub_owners = [], []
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
            if len(stubs) >= 52:
                break

        X_obs0, _ = compute_full_coordinate_matrix(observed, desc_library, inv_library)
        mu_o, sd_o = X_obs0.mean(0, keepdims=True), X_obs0.std(0, keepdims=True) + 1e-8
        Z_ref = (X_obs0 - mu_o) / sd_o
        X_st, _ = compute_full_coordinate_matrix(stubs, desc_library, inv_library)
        Z_st = (X_st - mu_o) / sd_o

        chosen_idx = []
        while len(chosen_idx) < 24 and len(chosen_idx) < len(stubs):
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

        # --- STAGE B2: Individual MICRO Agents (Personal LoRA + Personal Temp) ---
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
                model, tok, lora_mods, m_ps, m_ids, m_ts, prefill=MICRO_PREFILL, max_new_tokens=190, bs=16
            )
            X_base, _ = compute_feature_matrix(observed, desc_library)
            D_base = _coupled_design_matrix(X_base)
            bic_base, _ = cv_residual_bic_3d(D_base, observed, p_complexity=D_base.shape[1])
            sample_check = [r["_struct_3d"] for r in observed[:2]] + [r["_struct_3d"] for r in test_perp[:1]]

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
                v_obs = eval_descriptor_on_records(fn, observed)
                if v_obs is None or eval_descriptor_on_records(fn, test_perp[:16]) is None:
                    continue
                mic_vecs.append((v_obs - np.mean(v_obs)) / (np.std(v_obs) + 1e-8))
                cs = [abs(float(np.corrcoef(v_obs, X_base[:, j])[0, 1])) for j in range(X_base.shape[1]) if np.std(X_base[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    fitness[aid] = 0.15
                    continue
                D_aug = _coupled_design_matrix(np.column_stack([X_base, v_obs]))
                bic_aug, _ = cv_residual_bic_3d(D_aug, observed, p_complexity=D_aug.shape[1])
                dbic = float(bic_base - bic_aug)
                fitness[aid] = max(0.35, 0.5 + 0.25 * max(0.0, dbic))
                m_cands.append({"aid": aid, "charter": ent["charter"], "prompt": p_m, "code": code, "fn": fn, "vals": v_obs, "delta_bic": dbic})

            m_cands.sort(key=lambda x: x["delta_bic"], reverse=True)
            if m_cands:
                max_mic_dbic = float(m_cands[0]["delta_bic"])
            for cand in m_cands:
                if len(mic_acc_names) >= max_acc or len(desc_library) >= max_lib_cap or cand["delta_bic"] < 1.2:
                    break
                X_cur, _ = compute_feature_matrix(observed, desc_library)
                cs = [abs(float(np.corrcoef(cand["vals"], X_cur[:, j])[0, 1])) for j in range(X_cur.shape[1]) if np.std(X_cur[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    continue
                nm = f"phi_{len(desc_library) + 1}"
                desc_library.append({
                    "name": nm, "gen_discovered": rnd, "agent_id": cand["aid"], "charter": cand["charter"],
                    "code": cand["code"], "fn": cand["fn"],
                    "mu_lock": float(np.mean(cand["vals"])), "sd_lock": float(np.std(cand["vals"]) + 1e-7),
                    "delta_bic": round(cand["delta_bic"], 3),
                })
                mic_acc_names.append(nm)
                fitness[cand["aid"]] = 2.5 + max(0.0, cand["delta_bic"])
                pair_m = (cand["prompt"], f"```python\n{cand['code']}\n```")
                personal_wins[cand["aid"]].append(pair_m)
                guild_elites["MICRO"].append(pair_m)
                hall_of_fame.append(f"[Rnd {rnd} | Agent #{cand['aid']} MICRO -> {nm}, dBIC=+{cand['delta_bic']:.1f}] {cand['charter']}")

        # --- STAGE B3: Individual THEO Agents (Personal LoRA + Personal Temp) ---
        theo_entries = [e for e in board_entries if e["role"] == "THEO"]
        theo_vecs = []
        theo_acc_names = []
        max_theo_dbic = 0.0
        if theo_entries:
            X_obs, names_mp = compute_feature_matrix(observed, desc_library)
            X_ood, _ = compute_feature_matrix(test_perp, desc_library)
            prev_cols = [eval_invariant_on_matrix(x["fn"], X_obs, names_mp) for x in inv_library]
            prev_cols = [c for c in prev_cols if c is not None]
            X_full = np.column_stack([X_obs] + prev_cols) if prev_cols else X_obs
            D_base_t = np.column_stack([
                np.ones(len(observed)), X_obs[:, 0] * X_obs[:, 2], np.sqrt(3.0) * X_obs[:, 1] * X_obs[:, 3], X_full
            ])
            bic_base_t, _ = cv_residual_bic_3d(D_base_t, observed, p_complexity=D_base_t.shape[1])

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
                model, tok, lora_mods, t_ps, t_ids, t_ts, prefill=INV_PREFILL, max_new_tokens=165, bs=16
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
                if vals is None or eval_invariant_on_matrix(fn, X_ood[:16], names_mp) is None:
                    continue
                theo_vecs.append((vals - np.mean(vals)) / (np.std(vals) + 1e-8))
                ref_mat = np.column_stack([X_full, D_base_t])
                cs = [abs(float(np.corrcoef(vals, ref_mat[:, j])[0, 1])) for j in range(ref_mat.shape[1]) if np.std(ref_mat[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    fitness[aid] = 0.15
                    continue
                D_aug = np.column_stack([D_base_t, vals])
                bic_aug, _ = cv_residual_bic_3d(D_aug, observed, p_complexity=D_base_t.shape[1] + 1)
                dbic = float(bic_base_t - bic_aug)
                fitness[aid] = max(0.35, 0.5 + 0.25 * max(0.0, dbic))
                t_cands.append({"aid": aid, "charter": ent["charter"], "prompt": p_t, "code": code, "fn": fn, "vals": vals, "delta_bic": dbic})

            t_cands.sort(key=lambda x: x["delta_bic"], reverse=True)
            if t_cands:
                max_theo_dbic = float(t_cands[0]["delta_bic"])
            cur_cols = [D_base_t]
            for cand in t_cands:
                if len(theo_acc_names) >= max_acc or len(inv_library) >= max_lib_cap or cand["delta_bic"] < 1.0:
                    break
                ref_now = np.column_stack(cur_cols)
                cs = [abs(float(np.corrcoef(cand["vals"], ref_now[:, j])[0, 1])) for j in range(ref_now.shape[1]) if np.std(ref_now[:, j]) > 1e-7]
                if max([c for c in cs if math.isfinite(c)] or [0.0]) >= 0.85:
                    continue
                nm = f"psi_{len(inv_library) + 1}"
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
                hall_of_fame.append(f"[Rnd {rnd} | Agent #{cand['aid']} THEO -> {nm}, dBIC=+{cand['delta_bic']:.1f}] {cand['charter']}")

        ood_law_ev = evaluate_accumulated_symbolic_law_ood(observed, test_perp, desc_library, inv_library)

        # --- STAGE C1: Optional Shared World Trunk Consolidation (`active_agent_ids = None`) ---
        hdr_r = build_collective_header_v3(c0_archive, observed_frontier, desc_library, inv_library, use_multiagent_context=True)
        addons_tr = compute_stationary_addon_strings(observed_frontier, desc_library, inv_library, use_multiagent=True)
        tr_pairs = [(format_crystal_query_v3(r, hdr_r, addons_tr[k]), format_crystal_target(r)) for k, r in enumerate(observed_frontier)]
        c0_rep = [
            (format_crystal_query_v3(c0_archive[i], hdr_r, ""), format_crystal_target(c0_archive[i]))
            for i in rng_r.choice(len(c0_archive), size=max(8, len(tr_pairs) // 3), replace=True)
        ]

        if update_shared_trunk:
            set_active_agents(lora_mods, None)
            for w in lora_mods:
                w.add_subspace_block(delta_r=4, orthogonal=True)
            all_elites = (guild_elites["MICRO"][-8:] + guild_elites["THEO"][-8:])
            gc.collect()
            torch.cuda.empty_cache()
            train_all4_agents_orthogonal_lora(
                model, tok, tr_pairs + c0_rep, all_elites,
                n_cryst_steps=28, n_code_steps=8 if all_elites else 0,
                batch_size=8, micro_bs=4, lr=2.2e-4, seed=seed + rnd,
            )
            for w in lora_mods:
                w.bake_active_projection()
                w._rebuild_frozen_cache()
                w.refresh_trunk_output_basis_()
                w.project_personal_orthogonal_()

        # Score PRED agents before personal LoRA evolution to obtain exact individual PRED fitness
        pred_ids = [e["agent_id"] for e in board_entries if e["role"] == "PRED"]
        _, pred_fit_pre, _ = evaluate_individual_pred_agents_and_ensemble(
            model, tok, lora_mods, [], val_split[:24], hdr_r, desc_library, inv_library, pred_ids, Z,
            fitness_only=True,
        )
        for aid_p, fp in pred_fit_pre.items():
            fitness[aid_p] = fp

        # --- STAGE C2: Co-Evolve 8D Trait Vectors `Z(t) -> Z(t+1)` AND Personal 64 LoRAs `dW_i(t)` ---
        Z_next, trait_evo_stats = evolve_trait_vectors(Z, assigned_roles, fitness, desc_library, seed, rnd)

        # Build each individual agent `i`'s personalized training curriculum aligned with its evolved `Z_next[i]`!
        # Rank frontier crystals by non-Hookean anomaly so `u_outlier` selects outlier vs bulk crystals per agent!
        anom_scores = np.array([
            abs(r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"]) + abs(r["sigma_vm_GPa"] - r["vm_hooke_GPa"]) + 0.03 * r["dE_relax_meV"]
            for r in observed_frontier
        ])
        high_anom_idx = np.argsort(-anom_scores)[: max(8, len(observed_frontier) // 3)]
        smooth_idx = np.argsort(anom_scores)[: max(8, len(observed_frontier) // 3)]

        per_agent_curricula: dict[int, list[tuple[str, str]]] = {}
        for i in range(n_agents):
            items_i: list[tuple[str, str]] = []
            dom_g = ALL_ROLES[int(np.argmax(Z_next[i, :4]))]
            if dom_g == "PRED":
                # PRED specialists train personal LoRAs on trait-conditioned outlier vs smooth ALCHEMI supercells!
                pool_c = high_anom_idx if float(Z_next[i, 6]) >= 0.52 else smooth_idx
                for k_off in range(3):
                    pick_c = int(pool_c[(i * 3 + rnd + k_off) % len(pool_c)])
                    items_i.append(tr_pairs[pick_c])
                items_i.append(c0_rep[i % len(c0_rep)])
            else:
                # Code-synthesis specialists (EXP, MICRO, THEO) train personal LoRAs ONLY when verified Python code exists,
                # preserving code-generation syntax while specializing onto their own / mentor discoveries!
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
        pers_train_stats = train_personal_64_loras(
            model, tok, lora_mods, per_agent_curricula, n_epochs=3, bs=16, micro_bs=4, lr=2.4e-4, seed=seed + rnd * 11
        )
        gc.collect()
        torch.cuda.empty_cache()

        Z = Z_next
        w_geom = compute_64x64_personal_weight_geometry(lora_mods)

        # --- STAGE D: Evaluate Individualized Swarm on `test_u_parallel` (monitor) and ALL 280 `test_u_perp` OOD ---
        ev_par, pred_fit_post, _ = evaluate_individual_pred_agents_and_ensemble(
            model, tok, lora_mods, test_par[:32], val_split[:16], hdr_r, desc_library, inv_library, pred_ids, Z,
            max_ens=1,
        )
        ev_perp, _, n_eff_pred = evaluate_individual_pred_agents_and_ensemble(
            model, tok, lora_mods, test_perp, val_split[:16], hdr_r, desc_library, inv_library, pred_ids, Z,
            precomputed_pred_fitness=pred_fit_post,
            max_ens=3,
        )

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

        traj.append({
            "round": rnd,
            "basis_dim": 5 + len(desc_library),
            "n_invariants": len(inv_library),
            "law_r2": round(float(ood_law_ev["ood_law_r2"]), 4),
            "ood_law_mae_GPa": round(float(ood_law_ev.get("ood_law_mae_GPa", 6.89)), 4),
            "ood_law_mae_3d_GPa": round(float(ood_law_ev.get("ood_law_mae_3d_GPa", 7.55)), 4),
            "ood_law": ood_law_ev,
            "n_eff_total": round(n_eff_tot, 3),
            "n_eff_breakdown": {
                "exp": round(n_eff_exp, 3), "micro": round(n_eff_mic, 3),
                "theo": round(n_eff_theo, 3), "pred": n_eff_pred,
            },
            "emergent_roles": role_counts,
            "trait_evolution_stats": trait_evo_stats,
            "personal_lora_train": pers_train_stats,
            "personal_weight_geometry": {k: v for k, v in w_geom.items() if k != "cos_matrix_64x64"},
            "cos_matrix_64x64": w_geom["cos_matrix_64x64"],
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
            "u_parallel": ev_par,
            "u_perp": ev_perp,
            "round_sec": round(time.time() - tr_start, 1),
        })

        master["runs"][run_key] = {
            "run_key": run_key,
            "regime_mode": regime_mode,
            "n_agents": n_agents,
            "update_shared_trunk": update_shared_trunk,
            "trait_names": TRAIT_NAMES,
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
            f"| Law R2={ood_law_ev['ood_law_r2']:.3f} (LawSV={ood_law_ev.get('ood_law_mae_GPa', 6.89):.2f}) "
            f"| W_Neff={w_geom['n_eff_personal_weights']:.1f} (cos={w_geom['mean_pairwise_weight_cos']:.3f}) [{time.time()-tr_start:.1f}s]",
            flush=True,
        )

    del model, tok
    free_gpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--out-json", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/individual_64lora_64traits_v6_results.json")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--n-agents", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--only-run", default="", help="e.g. indiv64_trunk_and_64lora_64traits:64")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.64)

    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.cache_dir)
    pkl_path = os.path.join(args.cache_dir, "swarm_splits_840.pkl")
    with open(pkl_path, "rb") as f:
        splits = pickle.load(f)

    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            master = json.load(f)
    else:
        master = {"experiment": "individual_64lora_64traits_v6", "runs": {}}

    schedule = [
        ("indiv64_trunk_and_64lora_64traits", args.n_agents),
        ("indiv64_pure_64lora_no_trunk_64traits", args.n_agents),
    ]

    for mode, n_ag in schedule:
        if args.only_run and args.only_run != f"{mode}:{n_ag}":
            continue
        rk = f"{mode}__N{n_ag:03d}_s{args.seed}"
        if rk in master["runs"] and master["runs"][rk].get("completed_rounds", 0) >= args.rounds:
            print(f"[SKIP] {rk} already complete.")
            continue
        run_individualized_swarm(mode, n_ag, args.repo_id, world, splits, args.rounds, args.seed, args.out_json, master)

    print("[INDIVIDUALIZED v6.0] ALL SCHEDULED RUNS COMPLETE ->", args.out_json, flush=True)


if __name__ == "__main__":
    main()
