"""
Experiment A (DGX Spark #1): Multi-Agent Discovery with Continuous Latent-Space
Communication (`LatentMAS` / `RecursiveMAS`) + Shared Orthogonal LoRA (`v4.0`).

Directly tests Prof. Buehler's question on the exact `v3.2` `Qwen3-8B` + `NVIDIA ALCHEMI`
12-metal, 150-unseen-3D-supercell benchmark (`base_splits_294.pkl`, `seed=101`, `T=10` gens):
  "Can we train a multi-agent system with communication in latent space without decoding
   into tokens — where agents communicate via predicted & fed-back hidden states and
   decode only the final answer into real tokens, using Shared Orthogonal LoRA?"

Three Head-to-Head Arms (`T = 10` generations, `16` ALCHEMI 3D relaxations/gen, `seed = 101`):
  1. `pure_latentmas_shared_orth_lora_s101`:
     - Agent 1 (Latent 3D Microscopist) encodes 3D supercell geometry (`det(C)`, bond-shell
       distance quantiles, site radius/modulus dispersions, 6-strain) and rolls out `K=6`
       continuous 4096-D latent thought vectors `Z^(1)` WITHOUT token decoding.
     - Agent 2 (Recursive Latent Theorist, `R_rec=2`) ingests `[Prompt_2; Z^(1)]` in
       `inputs_embeds` and recursively refines `K=6` continuous states `Z^(2)`.
     - Agent 3 (Latent Critic/Integrator) ingests `[Prompt_3; Z^(1); Z^(2)]` and emits
       `K=4` consensus continuous states `Z^(3)`.
     - Agent 4 (Predictor) ingests `[Crystal_Query; Z^(1); Z^(2); Z^(3)]` (`16` continuous
       latent states) and decodes the FINAL answer into real tokens:
       `\\boxed{sigma_hyd=..., sigma_vm=..., dE_relax=...}`.
     - Trained end-to-end via backpropagation through the continuous latent bus into BOTH
       `Shared OrthogonalExpandingLoRALinear` (`Z_t (+) dZ_{t+1}`) and lightweight residual
       latent-bridge projections `LatentCommBridge`.
  2. `hybrid_latentmas_code_orth_lora_s101`:
     - Combines the continuous 4096-D `LatentMAS` recurrent hidden-state bus `Z^(1..3)` WITH
       verified Python 3D probes `phi_k(s)` and symbolic couplings `psi_m(d)` in `Shared
       Orthogonal LoRA` — testing whether continuous latent thoughts + verified symbolic
       code beat token-only `Shared Orth. LoRA MA` (`4.49 +/- 0.15 GPa`)!
  3. `frozen_latentmas_no_lora_s101`:
     - Identical 4-stage continuous hidden-state rollout on frozen `Qwen3-8B` (`dW = 0`),
       testing whether continuous hidden-state feedback works without shared weight learning.
"""

from __future__ import annotations

import argparse
import gc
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
V3_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v3")
V2_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "overnight_rsi_v2")
for _p in (SCRIPT_DIR, V3_DIR, V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_multiagent_alchemi_rsi import (
    BOX_3_RE,
    OpenCrystalMaceWorld,
    attach_expanding_lora,
    format_crystal_target,
    free_gpu,
    get_macro_val,
    load_cached_splits,
    resolve_local_or_hub,
    save_atomic_json,
)
try:
    from run_multiagent_alchemi_v3 import (
        DE_SCALE_GPA_EQ,
        build_collective_header_v3,
        compute_stationary_addon_strings,
        format_crystal_query_v3,
        run_unhinted_experimentalist,
        run_unhinted_microscopist,
        run_unhinted_theorist,
    )
except ImportError:
    from multiagent_alchemi_v3 import (
        DE_SCALE_GPA_EQ,
        build_collective_header_v3,
        compute_stationary_addon_strings,
        format_crystal_query_v3,
        run_unhinted_experimentalist,
        run_unhinted_microscopist,
        run_unhinted_theorist,
    )


# ==============================================================================
# 1. Continuous Latent-Space Communication Bridge (`LatentMAS` / `RecursiveMAS`)
# ==============================================================================

class LatentCommBridge(nn.Module):
    """
    Maps last-layer hidden states `h in R^{d}` into continuous embedding-manifold
    thought vectors `z in R^{d}` (RMS-matched to token embeddings `W_embed`) for
    each specialist stage `r in {micro, theo, critic}` without token quantization.
    Zero-initialized low-rank residual so at Step 0 `phi(h) == RMS_match(h)`.
    """

    def __init__(self, d_model: int, embed_rms: float, rank: int = 32):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("embed_rms", torch.tensor(float(embed_rms), dtype=torch.float32))
        self.stages = nn.ModuleDict()
        for nm in ("micro", "theo_1", "theo_2", "critic"):
            a = nn.Linear(d_model, rank, bias=False)
            b = nn.Linear(rank, d_model, bias=False)
            nn.init.normal_(a.weight, mean=0.0, std=0.02)
            nn.init.zeros_(b.weight)
            self.stages[nm] = nn.Sequential(a, nn.SiLU(), b)
        self.gate = nn.ParameterDict({
            nm: nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            for nm in ("micro", "theo_1", "theo_2", "critic")
        })

    def project(self, h: torch.Tensor, stage_name: str, dtype: torch.dtype) -> torch.Tensor:
        hf = h.float()
        delta = self.stages[stage_name](hf)
        v = hf + self.gate[stage_name] * delta
        rms = torch.sqrt(torch.mean(v * v, dim=-1, keepdim=True) + 1e-8)
        z = v * (self.embed_rms / rms)
        return z.to(dtype)


def format_raw_3d_geometry_prompt(rec: dict[str, Any]) -> str:
    """Compact numerical summary of raw 3D supercell geometry for Agent 1 (Latent Microscopist)."""
    s = rec["_struct_3d"]
    sp = rec["spec"]
    cell = np.asarray(s["cell"], dtype=np.float64)
    vol_atom = abs(float(np.linalg.det(cell))) / max(1, int(s["n_atoms"]))
    a0 = float(s["a0_ref"])
    log_v = math.log(max(1e-4, vol_atom / max(1e-4, a0 ** 3)))

    dist = np.asarray(s["dist_mat"], dtype=np.float64)
    iu = np.triu_indices(dist.shape[0], k=1)
    d_pair = dist[iu]
    d_pos = d_pair[(d_pair > 0.4) & np.isfinite(d_pair)]
    if len(d_pos) > 0:
        d_min = float(np.min(d_pos))
        d_p05 = float(np.percentile(d_pos, 5))
        d_p15 = float(np.percentile(d_pos, 15))
        rad_m = float(np.mean(s["r_cov"]))
        shell = d_pos[d_pos < 2.25 * rad_m]
        d_sh_mu = float(np.mean(shell)) if len(shell) > 0 else d_p05
        d_sh_sd = float(np.std(shell)) if len(shell) > 0 else 0.0
    else:
        d_min, d_p05, d_p15, rad_m, d_sh_mu, d_sh_sd = 2.5, 2.6, 2.8, 1.35, 2.7, 0.1

    r_arr = np.asarray(s["r_cov"], dtype=np.float64)
    b_arr = np.asarray(s["b0_atom"], dtype=np.float64)
    g_arr = np.asarray(s["g0_atom"], dtype=np.float64)
    st6 = [round(float(x), 4) for x in sp["strain_6"]]
    deficit = get_macro_val(rec, "net_deficit")

    return (
        f"[3D-MICRO] {sp['lattice'].upper()} N={rec['n_atoms']}/{rec['n_sites_ideal']} def={deficit:+.4f} "
        f"vol/at={vol_atom:.3f} log(V/a0^3)={log_v:+.4f} "
        f"d_pair=({d_min:.3f},{d_p05:.3f},{d_p15:.3f}) shell=({d_sh_mu:.3f}+/-{d_sh_sd:.3f}) "
        f"r_cov={rad_m:.3f}+/-{float(np.std(r_arr)):.3f} "
        f"B0={float(np.mean(b_arr)):.1f}+/-{float(np.std(b_arr)):.1f} "
        f"G0={float(np.mean(g_arr)):.1f}+/-{float(np.std(g_arr)):.1f} "
        f"strain6={st6}"
    )


def format_theorist_latent_prompt(rec: dict[str, Any], addon_str: str = "") -> str:
    return (
        f"[THEORIST] Synthesize nonlinear finite-strain & defect softening state from Microscopist latents: "
        f"B0={rec['B0_mix']:.1f}, G0={rec['G0_mix']:.1f}, ev={rec['eps_vol']:+.4f}, gm={rec['gamma_oct']:.4f}, "
        f"Hooke=({rec['sigma_hooke_GPa']:.2f},{rec['vm_hooke_GPa']:.2f}){addon_str}."
    )


def _encode_prompt_right_padded(tokenizer, texts: list[str], device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        chats = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": t}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for t in texts
        ]
        enc = tokenizer(chats, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(device)
        return enc.input_ids, enc.attention_mask
    finally:
        tokenizer.padding_side = orig_side


def _rollout_continuous_latents(
    model,
    bridge: LatentCommBridge,
    stage_name: str,
    prefix_embeds: torch.Tensor,
    prefix_mask: torch.Tensor,
    k_steps: int,
    grad_last_m: int = 2,
) -> torch.Tensor:
    """
    Autoregressively generates `k_steps` continuous hidden-state vectors `[B, k_steps, D]`
    and feeds each predicted vector directly back into `inputs_embeds` without decoding
    into discrete tokens. During training, keeps exact gradients on the final `grad_last_m`
    steps of each stage so backprop flows cleanly across all 4 agents within `<28 GB` VRAM.
    """
    B, _, D = prefix_embeds.shape
    cur_emb = prefix_embeds
    cur_mask = prefix_mask
    latents = []
    is_grad = torch.is_grad_enabled()

    for step_i in range(k_steps):
        need_grad_here = is_grad and (step_i >= k_steps - grad_last_m)
        ctx = torch.enable_grad() if need_grad_here else torch.no_grad()
        with ctx:
            out = model(inputs_embeds=cur_emb, attention_mask=cur_mask, output_hidden_states=True, use_cache=False)
            last_h = out.hidden_states[-1]  # [B, L, D] (left-padded, so -1 is always active frontier!)
            h_vec = last_h[:, -1, :]  # [B, D]
            z_next = bridge.project(h_vec, stage_name, dtype=cur_emb.dtype)  # [B, D]
            del out, last_h
        latents.append(z_next)
        # Append `z_next` at the right edge; for right-padded sequences, insert at `last_idx + 1`
        # Simpler & exact: append column at end and set mask=1 (valid attention positions attend to all mask==1 tokens;
        # we place pad tokens on the LEFT for rollout stages so the end of the tensor is ALWAYS the active frontier!).
        cur_emb = torch.cat([cur_emb, z_next.unsqueeze(1)], dim=1)
        cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)

    return torch.stack(latents, dim=1)  # [B, k_steps, D]


def _encode_prompt_left_padded(tokenizer, texts: list[str], device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        chats = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": t}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for t in texts
        ]
        enc = tokenizer(chats, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(device)
        return enc.input_ids, enc.attention_mask
    finally:
        tokenizer.padding_side = orig_side


def build_4agent_latent_bus(
    model,
    tokenizer,
    bridge: LatentCommBridge,
    records: list[dict[str, Any]],
    addons: list[str],
    k_micro: int = 6,
    k_theo: int = 6,
    k_critic: int = 4,
    grad_last_m: int = 2,
) -> torch.Tensor:
    """
    Runs Agents 1 -> 2 (2 recursive passes) -> 3 purely in continuous `4096`-D latent space,
    returning `Z_bus` of shape `[B, k_micro + k_theo + k_critic, D]` (`16` latent vectors/crystal).
    """
    embed_layer = model.get_input_embeddings()

    # Agent 1: Latent 3D Microscopist
    p1_ids, p1_mask = _encode_prompt_left_padded(tokenizer, [format_raw_3d_geometry_prompt(r) for r in records])
    p1_emb = embed_layer(p1_ids)
    Z1 = _rollout_continuous_latents(model, bridge, "micro", p1_emb, p1_mask, k_steps=k_micro, grad_last_m=grad_last_m)

    # Agent 2: Recursive Latent Constitutive Theorist (`RecursiveMAS` 2-pass latent refinement)
    p2_ids, p2_mask = _encode_prompt_left_padded(
        tokenizer, [format_theorist_latent_prompt(r, addons[i]) for i, r in enumerate(records)]
    )
    p2_emb = embed_layer(p2_ids)
    ones_z1 = torch.ones((len(records), Z1.shape[1]), dtype=p2_mask.dtype, device=p2_mask.device)
    in2_emb = torch.cat([p2_emb, Z1], dim=1)
    in2_mask = torch.cat([p2_mask, ones_z1], dim=1)
    Z2_pass1 = _rollout_continuous_latents(model, bridge, "theo_1", in2_emb, in2_mask, k_steps=k_theo, grad_last_m=1)

    ones_z2 = torch.ones((len(records), Z2_pass1.shape[1]), dtype=p2_mask.dtype, device=p2_mask.device)
    in2_rec_emb = torch.cat([p2_emb, Z1, Z2_pass1], dim=1)
    in2_rec_mask = torch.cat([p2_mask, ones_z1, ones_z2], dim=1)
    Z2 = _rollout_continuous_latents(model, bridge, "theo_2", in2_rec_emb, in2_rec_mask, k_steps=k_theo, grad_last_m=grad_last_m)

    # Agent 3: Latent Critic & Integrator
    p3_ids, p3_mask = _encode_prompt_left_padded(
        tokenizer, ["[CRITIC] Integrate 3D structural & constitutive latent states into calibrated residual vector."] * len(records)
    )
    p3_emb = embed_layer(p3_ids)
    in3_emb = torch.cat([p3_emb, Z1, Z2], dim=1)
    in3_mask = torch.cat([p3_mask, ones_z1, ones_z2], dim=1)
    Z3 = _rollout_continuous_latents(model, bridge, "critic", in3_emb, in3_mask, k_steps=k_critic, grad_last_m=grad_last_m)

    return torch.cat([Z1, Z2, Z3], dim=1)  # [B, 16, D]


# ==============================================================================
# 2. Differentiable LatentMAS Trainer & Real-Token Boxed Evaluator
# ==============================================================================

def train_latentmas_orthogonal_round(
    model,
    tokenizer,
    bridge: LatentCommBridge,
    lora_mods: list[Any],
    frontier_records: list[dict[str, Any]],
    c0_records: list[dict[str, Any]],
    header: str,
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    use_code_addons: bool = False,
    elite_code_pairs: list[tuple[str, str]] | None = None,
    n_latent_steps: int = 34,
    n_code_steps: int = 10,
    batch_size: int = 4,
    lr: float = 2.2e-4,
    seed: int = 101,
):
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    bridge.train()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    bridge_params = list(bridge.parameters())
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": lr, "weight_decay": 0.01},
        {"params": bridge_params, "lr": lr * 1.5, "weight_decay": 0.005},
    ])
    tot_steps = n_latent_steps + (n_code_steps if elite_code_pairs else 0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tot_steps), eta_min=lr * 0.2)

    rng = np.random.default_rng(seed)
    embed_layer = model.get_input_embeddings()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    try:
        for step_i in range(n_latent_steps):
            # 75% active ALCHEMI frontier + 25% C_0 equilibrium replay
            n_c0 = max(1, batch_size // 4)
            n_fr = max(1, batch_size - n_c0)
            sub_fr = [frontier_records[i] for i in rng.choice(len(frontier_records), size=n_fr, replace=True)]
            sub_c0 = [c0_records[i] for i in rng.choice(len(c0_records), size=n_c0, replace=True)]
            batch_recs = sub_fr + sub_c0
            addons = compute_stationary_addon_strings(batch_recs, desc_library, inv_library, use_multiagent=use_code_addons)

            opt.zero_grad()
            Z_bus = build_4agent_latent_bus(model, tokenizer, bridge, batch_recs, addons, grad_last_m=2)  # [B, 16, D]
            K_bus = Z_bus.shape[1]

            # Build Predictor prompt + target token embeddings and splice `Z_bus` right before generation prompt!
            q_chats, t_ids_list = [], []
            for bi, r in enumerate(batch_recs):
                q_str = format_crystal_query_v3(r, header, addons[bi])
                q_chat = tokenizer.apply_chat_template(
                    [{"role": "user", "content": q_str}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                t_str = format_crystal_target(r) + tokenizer.eos_token
                q_chats.append(tokenizer(q_chat, add_special_tokens=False).input_ids[:1400])
                t_ids_list.append(tokenizer(t_str, add_special_tokens=False).input_ids[:64])

            max_tot = max(len(q) + K_bus + len(t) for q, t in zip(q_chats, t_ids_list))
            B_cur = len(batch_recs)
            D_cur = Z_bus.shape[2]
            full_emb = torch.zeros((B_cur, max_tot, D_cur), dtype=Z_bus.dtype, device="cuda")
            full_mask = torch.zeros((B_cur, max_tot), dtype=torch.long, device="cuda")
            full_lbl = torch.full((B_cur, max_tot), -100, dtype=torch.long, device="cuda")

            for bi, (q_ids, t_ids) in enumerate(zip(q_chats, t_ids_list)):
                q_t = torch.tensor(q_ids, dtype=torch.long, device="cuda")
                t_t = torch.tensor(t_ids, dtype=torch.long, device="cuda")
                q_e = embed_layer(q_t)
                t_e = embed_layer(t_t)
                Lq, Lt = len(q_ids), len(t_ids)
                # Order: [Query_Prompt_Tokens, Continuous_Z_Bus (16 vectors), Target_Answer_Tokens]
                # Wait: keep last 3 assistant-header tokens AFTER Z_bus so chat turn boundary stays natural!
                split_q = max(1, Lq - 3)
                seg = torch.cat([q_e[:split_q], Z_bus[bi], q_e[split_q:], t_e], dim=0)
                Lseg = seg.shape[0]
                full_emb[bi, :Lseg] = seg
                full_mask[bi, :Lseg] = 1
                full_lbl[bi, Lq + K_bus : Lseg] = t_t

            logits = model(inputs_embeds=full_emb, attention_mask=full_mask, use_cache=False).logits
            s_logits = logits[:, :-1, :]
            s_lbl = full_lbl[:, 1:]
            valid = s_lbl != -100
            if int(valid.sum().item()) > 0:
                loss = F.cross_entropy(s_logits[valid].float(), s_lbl[valid])
                loss.backward()
            del logits, full_emb, full_mask, full_lbl, Z_bus
            torch.nn.utils.clip_grad_norm_(lora_params + bridge_params, 1.0)
            opt.step()
            sched.step()
            for w in lora_mods:
                w.bake_active_projection()

        # Optional specialist code RFT steps in Hybrid arm
        if elite_code_pairs:
            for _ in range(n_code_steps):
                sub_c = [elite_code_pairs[i] for i in rng.choice(len(elite_code_pairs), size=min(4, len(elite_code_pairs)), replace=True)]
                opt.zero_grad()
                q_l, f_l = [], []
                for u_s, a_s in sub_c:
                    pc = tokenizer.apply_chat_template([{"role": "user", "content": u_s}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    q_ids = tokenizer(pc, add_special_tokens=False).input_ids
                    f_ids = tokenizer(pc + a_s + tokenizer.eos_token, add_special_tokens=False).input_ids[:1800]
                    if len(f_ids) > len(q_ids) + 2:
                        q_l.append(len(q_ids))
                        f_l.append(f_ids)
                if f_l:
                    ml = max(len(x) for x in f_l)
                    inp = torch.full((len(f_l), ml), pad_id, dtype=torch.long, device="cuda")
                    att = torch.zeros((len(f_l), ml), dtype=torch.long, device="cuda")
                    lbl = torch.full((len(f_l), ml), -100, dtype=torch.long, device="cuda")
                    for bi, (ql, fids) in enumerate(zip(q_l, f_l)):
                        L = len(fids)
                        inp[bi, :L] = torch.tensor(fids, dtype=torch.long, device="cuda")
                        att[bi, :L] = 1
                        lbl[bi, ql:L] = inp[bi, ql:L]
                    lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                    mk = lbl[:, 1:] != -100
                    if int(mk.sum().item()) > 0:
                        lc = F.cross_entropy(lg[:, :-1, :][mk].float(), lbl[:, 1:][mk])
                        lc.backward()
                    del lg, inp, att, lbl
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    sched.step()
                    for w in lora_mods:
                        w.bake_active_projection()
    finally:
        model.config.use_cache = prev_cache
        model.eval()
        bridge.eval()


@torch.no_grad()
def evaluate_latentmas_split(
    model,
    tokenizer,
    bridge: LatentCommBridge,
    records: list[dict[str, Any]],
    header: str,
    desc_library: list[dict[str, Any]],
    inv_library: list[dict[str, Any]],
    use_code_addons: bool = False,
    batch_size: int = 12,
) -> dict[str, Any]:
    """Evaluates 4-stage LatentMAS -> real-token `\\boxed{...}` decoding + teacher-forced NLL."""
    model.eval()
    bridge.eval()
    embed_layer = model.get_input_embeddings()
    addons = compute_stationary_addon_strings(records, desc_library, inv_library, use_multiagent=use_code_addons)
    prefill_s = "\\boxed{sigma_hyd="
    prefill_ids = tokenizer(prefill_s, add_special_tokens=False).input_ids

    tot_nll, tot_toks = 0.0, 0
    pred_s, pred_v, pred_de, parsed = [], [], [], []

    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        sub_ad = addons[b0 : b0 + batch_size]
        Z_bus = build_4agent_latent_bus(model, tokenizer, bridge, chunk, sub_ad, grad_last_m=0)  # [B, 16, D]
        K_bus = Z_bus.shape[1]
        B_cur, D_cur = len(chunk), Z_bus.shape[2]

        # 1) Teacher-forced NLL conditioned on Z_bus
        q_chats, t_ids_list = [], []
        for k, r in enumerate(chunk):
            q_str = format_crystal_query_v3(r, header, sub_ad[k])
            q_chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": q_str}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            t_str = format_crystal_target(r) + tokenizer.eos_token
            q_chats.append(tokenizer(q_chat, add_special_tokens=False).input_ids[:1400])
            t_ids_list.append(tokenizer(t_str, add_special_tokens=False).input_ids[:64])

        max_tot = max(len(q) + K_bus + len(t) for q, t in zip(q_chats, t_ids_list))
        f_emb = torch.zeros((B_cur, max_tot, D_cur), dtype=Z_bus.dtype, device="cuda")
        f_msk = torch.zeros((B_cur, max_tot), dtype=torch.long, device="cuda")
        p_starts, v_lens, t_tensors = [], [], []
        for bi, (q_ids, t_ids) in enumerate(zip(q_chats, t_ids_list)):
            q_e = embed_layer(torch.tensor(q_ids, dtype=torch.long, device="cuda"))
            t_t = torch.tensor(t_ids, dtype=torch.long, device="cuda")
            t_e = embed_layer(t_t)
            split_q = max(1, len(q_ids) - 3)
            seg = torch.cat([q_e[:split_q], Z_bus[bi], q_e[split_q:], t_e], dim=0)
            Lseg = seg.shape[0]
            f_emb[bi, :Lseg] = seg
            f_msk[bi, :Lseg] = 1
            p_starts.append(len(q_ids) + K_bus - 1)
            v_lens.append(Lseg - 1)
            t_tensors.append(t_t)

        logits = model(inputs_embeds=f_emb, attention_mask=f_msk, use_cache=False).logits
        for bi in range(B_cur):
            st, vl = p_starts[bi], v_lens[bi]
            tt = t_tensors[bi]
            if vl > st and len(tt) == (vl - st):
                tot_nll += float(F.cross_entropy(logits[bi, st:vl, :].float(), tt, reduction="sum").item())
                tot_toks += int(tt.numel())
        del logits, f_emb, f_msk

        # 2) Left-padded greedy decoding of real tokens from `[Query_Before, Z_bus, Query_Tail, Prefill]`
        pf_e = embed_layer(torch.tensor(prefill_ids, dtype=torch.long, device="cuda"))
        seq_embs = []
        for bi, q_ids in enumerate(q_chats):
            q_e = embed_layer(torch.tensor(q_ids, dtype=torch.long, device="cuda"))
            split_q = max(1, len(q_ids) - 3)
            seq_embs.append(torch.cat([q_e[:split_q], Z_bus[bi], q_e[split_q:], pf_e], dim=0))

        max_g = max(s.shape[0] for s in seq_embs)
        cur_e = torch.zeros((B_cur, max_g, D_cur), dtype=Z_bus.dtype, device="cuda")
        cur_m = torch.zeros((B_cur, max_g), dtype=torch.long, device="cuda")
        for bi, s in enumerate(seq_embs):
            L = s.shape[0]
            cur_e[bi, max_g - L :] = s
            cur_m[bi, max_g - L :] = 1

        # Fast cached token-by-token greedy decode (24 tokens) from `inputs_embeds`
        gen_toks = [[] for _ in range(B_cur)]
        out_g = model(inputs_embeds=cur_e, attention_mask=cur_m, use_cache=True)
        past_kv = out_g.past_key_values
        next_tok = torch.argmax(out_g.logits[:, -1, :], dim=-1, keepdim=True)  # [B, 1]
        for bi in range(B_cur):
            gen_toks[bi].append(int(next_tok[bi, 0].item()))
        for _ in range(23):
            cur_m = torch.cat([cur_m, torch.ones((B_cur, 1), dtype=torch.long, device="cuda")], dim=1)
            out_g = model(input_ids=next_tok, attention_mask=cur_m, past_key_values=past_kv, use_cache=True)
            past_kv = out_g.past_key_values
            next_tok = torch.argmax(out_g.logits[:, -1, :], dim=-1, keepdim=True)
            for bi in range(B_cur):
                gen_toks[bi].append(int(next_tok[bi, 0].item()))
        del out_g, past_kv, cur_e, cur_m, Z_bus

        for bi, r in enumerate(chunk):
            txt = prefill_s + tokenizer.decode(gen_toks[bi], skip_special_tokens=True)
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

    gs = np.array([r["sigma_hyd_GPa"] for r in records], dtype=np.float64)
    gv = np.array([r["sigma_vm_GPa"] for r in records], dtype=np.float64)
    gde = np.array([r["dE_relax_meV"] for r in records], dtype=np.float64)
    ps, pv, pde = np.array(pred_s), np.array(pred_v), np.array(pred_de)

    mae_s = float(np.mean(np.abs(gs - ps)))
    mae_v = float(np.mean(np.abs(gv - pv)))
    mae_de = float(np.mean(np.abs(gde - pde)))
    mae_joint = 0.5 * (mae_s + mae_v)
    mae_3d = (mae_s + mae_v + DE_SCALE_GPA_EQ * mae_de) / 3.0

    r2_s = 1.0 - float(np.sum((gs - ps) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2)) + 1e-12)
    r2_v = 1.0 - float(np.sum((gv - pv) ** 2)) / (float(np.sum((gv - gv.mean()) ** 2)) + 1e-12)
    r2_de = 1.0 - float(np.sum((gde - pde) ** 2)) / (float(np.sum((gde - gde.mean()) ** 2)) + 1e-12)
    r2_3d = float(np.mean([r2_s, r2_v, r2_de]))

    by_reg_3d = {}
    if records and "ood_regime" in records[0]:
        for rn in sorted({r["ood_regime"] for r in records}):
            mk = np.array([r["ood_regime"] == rn for r in records])
            by_reg_3d[rn] = round(
                (float(np.mean(np.abs(gs[mk] - ps[mk]))) + float(np.mean(np.abs(gv[mk] - pv[mk]))) + DE_SCALE_GPA_EQ * float(np.mean(np.abs(gde[mk] - pde[mk])))) / 3.0,
                3,
            )

    return {
        "mae_sigma_GPa": round(mae_s, 4),
        "mae_vm_GPa": round(mae_v, 4),
        "mae_joint_GPa": round(mae_joint, 4),
        "mae_dE_meV": round(mae_de, 2),
        "mae_3d_GPa": round(mae_3d, 4),
        "r2_3d": round(r2_3d, 4),
        "nll": round(tot_nll / max(1, tot_toks), 4),
        "parse_rate": round(float(np.mean(parsed)), 4),
        "regime_mae_3d_GPa": by_reg_3d,
    }


# ==============================================================================
# 3. Main 3-Arm LatentMAS Campaign Runner
# ==============================================================================

def run_single_latentmas_arm(
    arm_mode: str,
    repo_id: str,
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    n_generations: int,
    seed: int,
    out_json: str,
    master_results: dict[str, Any],
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    is_trained = arm_mode in ("pure_latentmas_orth", "hybrid_latentmas_code_orth")
    use_code = (arm_mode == "hybrid_latentmas_code_orth")

    arm_key = f"{arm_mode}_s{seed}"
    print(f"\n{'='*86}\n[LATENTMAS v4.0] Arm: {arm_key} | Trained={is_trained} | Code={use_code}\n{'='*86}", flush=True)
    t_start = time.time()

    m_path = resolve_local_or_hub(repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )
    lora_mods = []
    if is_trained:
        lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)
        for w in lora_mods:
            w.add_subspace_block(delta_r=4, orthogonal=False)

    with torch.no_grad():
        w_emb = model.get_input_embeddings().weight.detach().float()
        emb_rms = float(torch.sqrt(torch.mean(w_emb * w_emb)).item())
    bridge = LatentCommBridge(d_model=model.config.hidden_size, embed_rms=emb_rms, rank=32).to("cuda")
    if not is_trained:
        for p in bridge.parameters():
            p.requires_grad = False

    c0_archive = list(splits["c0_archive"])
    val_split = list(splits["val_split"])
    test_par = list(splits["test_u_parallel"])
    test_perp = list(splits["test_u_perp"])

    observed = list(c0_archive)
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    inv_library: list[dict[str, Any]] = []
    elite_code_buffer: list[tuple[str, str]] = []

    hdr0 = build_collective_header_v3(c0_archive, [], [], [], use_multiagent_context=False, include_frontier_shots=False)
    if is_trained:
        print("[Gen 0] Calibrating LatentMAS + Block-0 LoRA on C_0 equilibrium crystals...", flush=True)
        train_latentmas_orthogonal_round(
            model, tok, bridge, lora_mods, c0_archive, c0_archive, hdr0,
            [], [], use_code_addons=False, elite_code_pairs=None,
            n_latent_steps=28, n_code_steps=0, batch_size=4, lr=2.4e-4, seed=seed,
        )
        # Capture 99% C_0 input subspace V_in_ref for exact orthogonal preservation
        orig_side = tok.padding_side
        tok.padding_side = "right"
        for w in lora_mods:
            w.start_reference_capture()
        with torch.no_grad():
            q_refs = [
                tok.apply_chat_template([{"role": "user", "content": format_crystal_query_v3(r, hdr0, "")}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for r in c0_archive[:16]
            ]
            enc_r = tok(q_refs, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            _ = model(**enc_r)
            del enc_r
        for w in lora_mods:
            w.finalize_reference_input_subspace(energy_keep=0.99)
        tok.padding_side = orig_side

    ev_par0 = evaluate_latentmas_split(model, tok, bridge, test_par, hdr0, [], [], use_code_addons=False)
    ev_perp0 = evaluate_latentmas_split(model, tok, bridge, test_perp, hdr0, [], [], use_code_addons=False)
    print(f"[Gen 00] U_perp 3D={ev_perp0['mae_3d_GPa']:.2f} GPa (SV={ev_perp0['mae_joint_GPa']:.2f}, dE={ev_perp0['mae_dE_meV']:.1f}, NLL={ev_perp0['nll']:.3f}) | U_par 3D={ev_par0['mae_3d_GPa']:.2f}", flush=True)

    traj = [{
        "generation": 0,
        "basis_dim": 5,
        "u_parallel": ev_par0,
        "u_perp": ev_perp0,
        "law_r2": 0.028,
    }]

    def _save():
        master_results["arms"][arm_key] = {
            "arm_key": arm_key,
            "arm_mode": arm_mode,
            "repo_id": repo_id,
            "seed": seed,
            "completed_generations": len(traj) - 1,
            "discovered_descriptors": [{k: v for k, v in d.items() if k != "fn"} for d in desc_library],
            "discovered_invariants": [{k: v for k, v in x.items() if k != "fn"} for x in inv_library],
            "trajectory": traj,
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        save_atomic_json(out_json, master_results)

    _save()

    for gen in range(1, n_generations + 1):
        tg = time.time()
        new_recs, exp_meta = run_unhinted_experimentalist(
            model, tok, world, observed, desc_library, inv_library, gen_idx=gen, n_acquire=16, seed=seed
        )
        observed.extend(new_recs)
        observed_frontier.extend(new_recs)

        law_r2 = 0.028
        if use_code:
            mic_meta = run_unhinted_microscopist(
                model, tok, observed, test_perp[:12], desc_library, inv_library, gen_idx=gen, n_rollouts=10
            )
            theo_meta = run_unhinted_theorist(
                model, tok, observed, test_perp, desc_library, inv_library, gen_idx=gen, allow_append=True, n_rollouts=10
            )
            law_r2 = theo_meta["ood_law_r2"]
            if mic_meta.get("accepted"):
                elite_code_buffer.append((mic_meta["prompt"], f"```python\n{mic_meta['accepted_code']}\n```"))
            for tc in theo_meta.get("top_codes", [])[:2]:
                elite_code_buffer.append((theo_meta["prompt"], f"```python\n{tc}\n```"))

        hdr_g = build_collective_header_v3(c0_archive, observed_frontier, desc_library, inv_library, use_multiagent_context=use_code)

        if is_trained:
            for w in lora_mods:
                w.add_subspace_block(delta_r=4, orthogonal=True)
            train_latentmas_orthogonal_round(
                model, tok, bridge, lora_mods,
                observed_frontier, c0_archive, hdr_g,
                desc_library, inv_library,
                use_code_addons=use_code,
                elite_code_pairs=elite_code_buffer[-12:] if use_code else None,
                n_latent_steps=34,
                n_code_steps=8 if use_code else 0,
                batch_size=4,
                lr=2.1e-4,
                seed=seed + gen * 31,
            )
            for w in lora_mods:
                w.bake_active_projection()
                w._rebuild_frozen_cache()

        ev_par = evaluate_latentmas_split(model, tok, bridge, test_par, hdr_g, desc_library, inv_library, use_code_addons=use_code)
        ev_perp = evaluate_latentmas_split(model, tok, bridge, test_perp, hdr_g, desc_library, inv_library, use_code_addons=use_code)

        gate_vals = {k: round(float(v.detach().cpu().item()), 4) for k, v in bridge.gate.items()}
        traj.append({
            "generation": gen,
            "basis_dim": 5 + len(desc_library),
            "n_invariants": len(inv_library),
            "law_r2": law_r2,
            "latent_gates": gate_vals,
            "u_parallel": ev_par,
            "u_perp": ev_perp,
            "gen_sec": round(time.time() - tg, 1),
        })
        _save()
        print(
            f"[Gen {gen:02d}/{n_generations:02d}] ({arm_mode}) U_perp 3D={ev_perp['mae_3d_GPa']:.2f} GPa "
            f"(SV={ev_perp['mae_joint_GPa']:.2f}, dE={ev_perp['mae_dE_meV']:.1f}, NLL={ev_perp['nll']:.3f}) | "
            f"U_par 3D={ev_par['mae_3d_GPa']:.2f} | Law R2={law_r2:.3f} | Gates={gate_vals} [{time.time()-tg:.1f}s]",
            flush=True,
        )

    del model, tok, bridge
    free_gpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--out-json", default="/home/mbuehler/overnight_multiagent_alchemi_20261128/latentmas_alchemi_v4_results.json")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--arms", default="pure_latentmas_orth,hybrid_latentmas_code_orth,frozen_latentmas_no_lora")
    args = parser.parse_args()

    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.cache_dir)
    splits = load_cached_splits(world, cache_dir=args.cache_dir)

    if os.path.exists(args.out_json):
        master = json.load(open(args.out_json, "r", encoding="utf-8"))
    else:
        master = {"experiment": "latentmas_vs_tokenmas_alchemi_v4", "arms": {}}

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        ak = f"{arm}_s{args.seed}"
        if ak in master["arms"] and master["arms"][ak].get("completed_generations", 0) >= args.generations:
            print(f"[SKIP] {ak} already complete.")
            continue
        run_single_latentmas_arm(arm, args.repo_id, world, splits, args.generations, args.seed, args.out_json, master)

    print("[LATENTMAS v4.0] ALL ARMS COMPLETE ->", args.out_json, flush=True)


if __name__ == "__main__":
    main()
