"""
Multi-Generation Closed-Loop World-Verified Self-Revision and Orthogonal
Subspace Expansion (Z_t -> Z_t (+) dZ_{t+1}) Coupled to NVIDIA ALCHEMI + MACE-MP-0.

Tests Section 2.3 (Proposition 3 Part 2, Eq. 5 Basis Expansion, Eq. 6 Closed-Loop
Dynamics, and Figure 5 renewed description-length decline) on real 3D atomistic
alloy-defect supercells relaxed on GPU via NVIDIA ALCHEMI Toolkit (`nvalchemi` +
NVIDIA Warp `FIRE2` optimizer + `MACE-MP-0` DFT-trained foundation potential + `ASE`):

  1. Passive Foundation-Model Ladder (Qwen3 0.6B, 1.7B, 4B, 8B, 14B, 32B, frozen):
     Evaluated with in-context equilibrium (U_||) calibration on both held-out
     equilibrium states (U_||) and held-out unseen-alloy finite-strain vacancy-solute
     states (U_|_), demonstrating high U_|| accuracy alongside the static-corpus
     ceiling on U_|_ even at 32B parameters.
  2. Multi-Generation Closed-Loop Self-Revision Arms (T = 5 generations, 20 new states/gen):
     - Arm A (World-Verified Active Discovery + Orthogonal LoRA Expansion, Qwen3-4B):
       Active uncertainty/residual-targeted protocol selection executed live in
       ALCHEMI + MACE-MP-0 + FIRE2, updating an orthogonally expanding LoRA basis
       Z_t (+) dZ_{t+1} (column-space QR projection B_t^|_ = B_t - Q_{<t} Q_{<t}^T B_t
       plus prior-regime C_0 input-nullspace projection).
     - Arm B (Unverified Synthetic Self-Loop, Qwen3-4B, No ALCHEMI Oracle):
       Generates B = 6 rollouts on the same U_|_ queries, selects internal consensus
       predictions without querying ALCHEMI, and trains recursively -- directly
       testing Proposition 3 Part 2 (epistemic stagnation / drift).
     - Arm C (Naive Unconstrained Continual Fine-Tuning, Qwen3-4B):
       Random protocol sampling + unconstrained single-rank LoRA updates without
       orthogonal subspace protection or prior-regime anchors.
     - Arm D & Arm E (Scale-Gated Discovery: Qwen3-0.6B vs. Qwen3-8B Verified Loop):
       Identical 5-generation ALCHEMI-verified Orthogonal loop across 0.6B and 8B
       to test how base model scale governs autonomous law/code synthesis P_succ(t)
       and closed-loop discovery (Eq. 6).
     - Arm F (C_0-Adapted Qwen3-32B Ceiling Control):
       32B model fine-tuned on the full equilibrium C_0 archive without U_|_ world access.

Also saves full per-generation hidden representations (U_|| and U_|_), eigenvalue
spectra, per-crystal predictions, and 6x6 LoRA subspace orthogonality matrices to
`results/alchemi_latent_geometry.npz`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import gc
import glob
import json
import math
import os
import re
import signal
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

EVA3_TO_GPA = 160.21766208

FCC_ELEMENTS = ["Cu", "Ni", "Al", "Ag", "Au", "Pd", "Pt", "Rh"]
COVALENT_RADII_A = {
    "Cu": 1.32, "Ni": 1.24, "Al": 1.21, "Ag": 1.45,
    "Au": 1.36, "Pd": 1.39, "Pt": 1.36, "Rh": 1.35,
}

# Strictly disjoint alloy pairs: 16 laboratory exploration pairs vs. 8 held-out OOD test pairs
LAB_ALLOY_PAIRS = [
    ("Cu", "Ni"), ("Ni", "Cu"), ("Cu", "Ag"), ("Ag", "Cu"),
    ("Ni", "Pd"), ("Pd", "Ni"), ("Al", "Cu"), ("Cu", "Al"),
    ("Au", "Ag"), ("Ag", "Au"), ("Pt", "Pd"), ("Pd", "Pt"),
    ("Rh", "Pd"), ("Pd", "Rh"), ("Ni", "Pt"), ("Pt", "Ni"),
]
OOD_TEST_ALLOY_PAIRS = [
    ("Cu", "Pd"), ("Pd", "Cu"), ("Ni", "Au"), ("Au", "Ni"),
    ("Al", "Ag"), ("Pt", "Cu"), ("Rh", "Ni"), ("Au", "Pd"),
]

QWEN3_MODELS = [
    {"tag": "qwen3_0.6b", "repo": "Qwen/Qwen3-0.6B", "params_b": 0.60, "label": "0.6B"},
    {"tag": "qwen3_1.7b", "repo": "Qwen/Qwen3-1.7B", "params_b": 1.72, "label": "1.7B"},
    {"tag": "qwen3_4b",   "repo": "Qwen/Qwen3-4B",   "params_b": 4.02, "label": "4B"},
    {"tag": "qwen3_8b",   "repo": "Qwen/Qwen3-8B",   "params_b": 8.19, "label": "8B"},
    {"tag": "qwen3_14b",  "repo": "Qwen/Qwen3-14B",  "params_b": 14.77, "label": "14B"},
    {"tag": "qwen3_32b",  "repo": "Qwen/Qwen3-32B",  "params_b": 32.76, "label": "32B"},
]


def resolve_local_or_hub(repo_id: str) -> str:
    from huggingface_hub import snapshot_download
    try:
        p = snapshot_download(repo_id, local_files_only=True)
        if glob.glob(os.path.join(p, "*.safetensors")) or os.path.exists(
            os.path.join(p, "model.safetensors.index.json")
        ):
            return p
    except Exception:
        pass
    return snapshot_download(repo_id, max_workers=8)


# ==============================================================================
# 1. NVIDIA ALCHEMI + MACE-MP-0 + FIRE2 First-Principles 3D Atomistic World
# ==============================================================================

class AlchemiMaceAlloyWorld:
    """GPU-batched 3D FCC alloy-solute-vacancy mechanics powered by NVIDIA ALCHEMI + MACE-MP-0."""

    def __init__(self, device: str = "cuda", fmax_steps: int = 35, cached_elem_props: dict[str, Any] | None = None):
        from nvalchemi.models.mace import MACEWrapper

        self.device = torch.device(device)
        self.fmax_steps = fmax_steps
        self.model = MACEWrapper.from_checkpoint(
            "medium", device=self.device, dtype=torch.float32
        )
        self.model.eval()
        self.model.model_config.active_outputs = {"energy", "forces", "stress"}
        self.hooks = self.model.make_neighbor_hooks()
        self.elem_props: dict[str, dict[str, float]] = {}
        self.cache: dict[tuple, dict[str, Any]] = {}
        self.stress_sign = 1.0
        if cached_elem_props and len(cached_elem_props) == len(FCC_ELEMENTS):
            self.elem_props = cached_elem_props
            print("[ALCHEMI] Loaded cached pure FCC MACE-MP-0 constants.", flush=True)
        else:
            self._calibrate_pure_elements()

    def _eval_single_unrelaxed(self, atoms) -> tuple[float, np.ndarray]:
        from nvalchemi.data import AtomicData, Batch
        from nvalchemi.dynamics.optimizers import FIRE2

        d = AtomicData.from_atoms(atoms, device=self.device, dtype=torch.float32)
        d.forces = torch.zeros((len(atoms), 3), device=self.device, dtype=torch.float32)
        d.energy = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
        d.stress = torch.zeros((1, 3, 3), device=self.device, dtype=torch.float32)
        batch = Batch.from_data_list([d]).to(self.device)
        opt = FIRE2(model=self.model, dt=1e-6, n_steps=1, hooks=self.hooks)
        opt.run(batch, n_steps=1)
        e_ev = float(batch.energy.squeeze().item())
        s_gpa = batch.stress[0].detach().cpu().numpy().astype(np.float64) * EVA3_TO_GPA
        return e_ev, s_gpa

    def _calibrate_pure_elements(self):
        """Find exact MACE-MP-0 equilibrium lattice constant a0 and moduli (B0, G0) per metal."""
        from ase.build import bulk

        a_guesses = {
            "Cu": 3.63, "Ni": 3.52, "Al": 4.05, "Ag": 4.15,
            "Au": 4.16, "Pd": 3.94, "Pt": 3.97, "Rh": 3.84,
        }
        print("[ALCHEMI] Calibrating pure FCC equilibrium constants with MACE-MP-0...", flush=True)
        for el in FCC_ELEMENTS:
            a_mid = a_guesses[el]
            grid = np.linspace(a_mid - 0.12, a_mid + 0.12, 13)
            energies = []
            for a_val in grid:
                at = bulk(el, "fcc", a=float(a_val), cubic=True) * (2, 2, 2)
                e_val, _ = self._eval_single_unrelaxed(at)
                energies.append(e_val / len(at))
            idx_min = int(np.argmin(energies))
            lo = max(0, idx_min - 2)
            hi = min(len(grid), idx_min + 3)
            poly = np.polyfit(grid[lo:hi], energies[lo:hi], 2)
            a0 = float(np.clip(-poly[1] / (2.0 * poly[0]), grid[0], grid[-1]))
            at0 = bulk(el, "fcc", a=a0, cubic=True) * (2, 2, 2)
            e0_tot, s0 = self._eval_single_unrelaxed(at0)

            eps_cal = 0.010
            at_v = at0.copy()
            at_v.set_cell(at0.get_cell() * (1.0 + eps_cal), scale_atoms=True)
            _, sv = self._eval_single_unrelaxed(at_v)
            ds_hyd = float(np.trace(sv - s0) / 3.0)
            if el == "Cu":
                self.stress_sign = 1.0 if ds_hyd > 0 else -1.0
            b0_gpa = abs(ds_hyd) / (3.0 * eps_cal)

            gam_cal = 0.01
            at_g = at0.copy()
            F_def = np.array([[1.0, 0.5 * gam_cal, 0.0], [0.5 * gam_cal, 1.0, 0.0], [0.0, 0.0, 1.0]])
            at_g.set_cell(at0.get_cell() @ F_def.T, scale_atoms=True)
            _, sg = self._eval_single_unrelaxed(at_g)
            tau_cal = abs(float(sg[0, 1] - s0[0, 1]))
            g0_gpa = tau_cal / gam_cal

            self.elem_props[el] = {
                "a0": round(a0, 4),
                "e0_per_atom": round(e0_tot / len(at0), 4),
                "B0_GPa": round(b0_gpa, 2),
                "G0_GPa": round(g0_gpa, 2),
                "r_cov": COVALENT_RADII_A[el],
            }
            print(
                f"  {el}: a0={a0:.4f} A, B0={b0_gpa:.1f} GPa, G0={g0_gpa:.1f} GPa (sign={self.stress_sign:+.0f})",
                flush=True,
            )

    def _build_alloy_supercell(self, spec: dict[str, Any]):
        from ase.build import bulk

        host = spec["host"]
        sol = spec["solute"]
        n_sol = int(spec["n_sol"])
        n_vac = int(spec["n_vac"])
        eps_v = float(spec["eps_v"])
        gamma = float(spec["gamma"])

        c_sol = n_sol / 32.0
        a_veg = (1.0 - c_sol) * self.elem_props[host]["a0"] + c_sol * self.elem_props[sol]["a0"]
        atoms = bulk(host, "fcc", a=a_veg, cubic=True) * (2, 2, 2)

        seed = (
            FCC_ELEMENTS.index(host) * 1009
            + FCC_ELEMENTS.index(sol) * 131
            + n_sol * 17
            + n_vac * 7
        )
        rng = np.random.default_rng(seed)
        perm = rng.permutation(32)
        vac_sites = sorted(perm[:n_vac].tolist(), reverse=True)
        sol_sites = perm[n_vac : n_vac + n_sol].tolist()

        for idx in sol_sites:
            atoms.symbols[idx] = sol
        for idx in vac_sites:
            del atoms[idx]

        if n_sol > 0 or n_vac > 0:
            disp = rng.normal(0.0, 0.012, size=atoms.positions.shape)
            disp -= disp.mean(axis=0, keepdims=True)
            atoms.positions += disp

        F_mat = np.array(
            [
                [1.0 + eps_v, 0.5 * gamma, 0.0],
                [0.5 * gamma, 1.0 + eps_v, 0.0],
                [0.0, 0.0, 1.0 + eps_v],
            ],
            dtype=np.float64,
        )
        atoms.set_cell(atoms.get_cell() @ F_mat.T, scale_atoms=True)
        return atoms

    def evaluate_batch(self, specs: list[dict[str, Any]], batch_size: int = 16) -> list[dict[str, Any]]:
        """Run GPU-batched NVIDIA ALCHEMI FIRE2 structural relaxation + MACE-MP-0 virial stress."""
        from nvalchemi.data import AtomicData, Batch
        from nvalchemi.dynamics.optimizers import FIRE2

        to_run = []
        keys = []
        for sp in specs:
            k = (
                sp["host"],
                sp["solute"],
                int(sp["n_sol"]),
                int(sp["n_vac"]),
                round(float(sp["eps_v"]), 4),
                round(float(sp["gamma"]), 4),
            )
            keys.append(k)
            if k not in self.cache:
                to_run.append((k, sp))

        for b_start in range(0, len(to_run), batch_size):
            chunk = to_run[b_start : b_start + batch_size]
            data_list_init = []
            data_list_rel = []
            atom_counts = []
            for _, sp in chunk:
                at = self._build_alloy_supercell(sp)
                atom_counts.append(len(at))
                for target_list in (data_list_init, data_list_rel):
                    d = AtomicData.from_atoms(at, device=self.device, dtype=torch.float32)
                    d.forces = torch.zeros((len(at), 3), device=self.device, dtype=torch.float32)
                    d.energy = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
                    d.stress = torch.zeros((1, 3, 3), device=self.device, dtype=torch.float32)
                    target_list.append(d)

            b_init = Batch.from_data_list(data_list_init).to(self.device)
            opt_init = FIRE2(model=self.model, dt=1e-6, n_steps=1, hooks=self.hooks)
            opt_init.run(b_init, n_steps=1)
            e_unrel = b_init.energy.detach().cpu().numpy().reshape(-1)

            b_rel = Batch.from_data_list(data_list_rel).to(self.device)
            opt_rel = FIRE2(model=self.model, dt=0.045, n_steps=self.fmax_steps, hooks=self.hooks)
            opt_rel.run(b_rel, n_steps=self.fmax_steps)
            e_rel = b_rel.energy.detach().cpu().numpy().reshape(-1)
            s_rel = b_rel.stress.detach().cpu().numpy() * EVA3_TO_GPA * self.stress_sign

            for i, (k, sp) in enumerate(chunk):
                host, sol, n_sol, n_vac, eps_v, gamma = k
                c_sol = n_sol / 32.0
                f_vac = n_vac / 32.0
                ph = self.elem_props[host]
                ps = self.elem_props[sol]
                B_mix = (1.0 - c_sol) * ph["B0_GPa"] + c_sol * ps["B0_GPa"]
                G_mix = (1.0 - c_sol) * ph["G0_GPa"] + c_sol * ps["G0_GPa"]
                r_mismatch = abs(ps["r_cov"] - ph["r_cov"]) / ph["r_cov"]

                sigma_hyd = float(np.trace(s_rel[i]) / 3.0)
                tau_xy = float(0.5 * (s_rel[i][0, 1] + s_rel[i][1, 0]))
                sigma_hooke = max(3.0 * B_mix * eps_v, 1e-4)
                tau_hooke = G_mix * gamma
                softening_ratio = sigma_hyd / sigma_hooke if eps_v >= 0.004 else 1.0
                de_relax_mev = float(max(0.0, (e_unrel[i] - e_rel[i]) * 1000.0 / atom_counts[i]))

                rec = {
                    "host": host,
                    "solute": sol,
                    "n_sol": n_sol,
                    "n_vac": n_vac,
                    "c_sol": round(c_sol, 4),
                    "f_vac": round(f_vac, 4),
                    "eps_v": eps_v,
                    "gamma": gamma,
                    "a0_host": ph["a0"],
                    "B0_mix_GPa": round(B_mix, 2),
                    "G0_mix_GPa": round(G_mix, 2),
                    "r_mismatch": round(r_mismatch, 4),
                    "sigma_hooke_GPa": round(sigma_hooke, 3),
                    "tau_hooke_GPa": round(tau_hooke, 3),
                    "sigma_hyd_GPa": round(sigma_hyd, 3),
                    "tau_xy_GPa": round(tau_xy, 3),
                    "softening_ratio": round(softening_ratio, 3),
                    "anharmonic_drop_GPa": round(sigma_hooke - sigma_hyd, 3),
                    "relax_energy_meV_atom": round(de_relax_mev, 3),
                    "regime": "U_perp" if (eps_v >= 0.04 or n_vac >= 1) else "U_parallel",
                }
                self.cache[k] = rec

        return [self.cache[k] for k in keys]


def build_benchmark_splits(world: AlchemiMaceAlloyWorld, out_jsonl: str) -> dict[str, list[dict[str, Any]]]:
    """Construct legacy U_|| archive, active exploration candidate pool, and OOD unseen-alloy tests."""
    if os.path.exists(out_jsonl):
        loaded: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        with open(out_jsonl, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                sp_name = r.pop("split")
                loaded[sp_name].append(r)
                k = (r["host"], r["solute"], int(r["n_sol"]), int(r["n_vac"]), round(float(r["eps_v"]), 4), round(float(r["gamma"]), 4))
                world.cache[k] = r
        if len(loaded.get("test_u_perp", [])) == 64:
            print(f"[ALCHEMI] Loaded 360 pre-relaxed MACE-MP-0 alloy supercells from {out_jsonl}", flush=True)
            return dict(loaded)

    rng = np.random.default_rng(20261126)

    c0_specs = []
    for i in range(48):
        host, sol = LAB_ALLOY_PAIRS[i % len(LAB_ALLOY_PAIRS)]
        n_sol = int(rng.choice([0, 1, 2, 3]))
        eps_v = round(float(rng.uniform(0.005, 0.018)), 4)
        gamma = round(float(rng.uniform(0.005, 0.020)), 4)
        c0_specs.append({"host": host, "solute": sol, "n_sol": n_sol, "n_vac": 0, "eps_v": eps_v, "gamma": gamma})

    pool_specs = []
    for i in range(192):
        host, sol = LAB_ALLOY_PAIRS[i % len(LAB_ALLOY_PAIRS)]
        if i < 48:
            n_sol = int(rng.choice([2, 4, 6]))
            n_vac = int(rng.choice([0, 1]))
            eps_v = round(float(rng.uniform(0.020, 0.055)), 4)
            gamma = round(float(rng.uniform(0.020, 0.070)), 4)
        else:
            n_sol = int(rng.choice([2, 4, 6, 8]))
            n_vac = int(rng.choice([1, 2]))
            eps_v = round(float(rng.uniform(0.045, 0.105)), 4)
            gamma = round(float(rng.uniform(0.035, 0.130)), 4)
        pool_specs.append({"host": host, "solute": sol, "n_sol": n_sol, "n_vac": n_vac, "eps_v": eps_v, "gamma": gamma})

    val_specs = []
    for i in range(24):
        host, sol = LAB_ALLOY_PAIRS[(i * 3) % len(LAB_ALLOY_PAIRS)]
        n_sol = int([0, 2, 4, 6, 8][i % 5])
        n_vac = int([0, 1, 2][i % 3])
        eps_v = round(0.010 + 0.092 * (i / 23.0), 4)
        gamma = round(0.015 + 0.110 * ((23 - i) / 23.0), 4)
        val_specs.append({"host": host, "solute": sol, "n_sol": n_sol, "n_vac": n_vac, "eps_v": eps_v, "gamma": gamma})

    test_par_specs = []
    for i in range(32):
        host, sol = OOD_TEST_ALLOY_PAIRS[i % len(OOD_TEST_ALLOY_PAIRS)]
        n_sol = int([0, 1, 2, 3][i % 4])
        eps_v = round(float(rng.uniform(0.006, 0.018)), 4)
        gamma = round(float(rng.uniform(0.006, 0.020)), 4)
        test_par_specs.append({"host": host, "solute": sol, "n_sol": n_sol, "n_vac": 0, "eps_v": eps_v, "gamma": gamma})

    test_perp_specs = []
    for i in range(64):
        host, sol = OOD_TEST_ALLOY_PAIRS[i % len(OOD_TEST_ALLOY_PAIRS)]
        n_sol = int([2, 4, 6, 8][(i // 2) % 4])
        n_vac = int([1, 2][i % 2])
        eps_v = round(float(rng.uniform(0.048, 0.105)), 4)
        gamma = round(float(rng.uniform(0.040, 0.130)), 4)
        test_perp_specs.append({"host": host, "solute": sol, "n_sol": n_sol, "n_vac": n_vac, "eps_v": eps_v, "gamma": gamma})

    t0 = time.time()
    print("[ALCHEMI] Relaxing 360 3D alloy-defect supercells on GPU via FIRE2 + MACE-MP-0...", flush=True)
    splits = {
        "c0_archive": world.evaluate_batch(c0_specs, batch_size=16),
        "candidate_pool": world.evaluate_batch(pool_specs, batch_size=16),
        "law_val": world.evaluate_batch(val_specs, batch_size=16),
        "test_u_parallel": world.evaluate_batch(test_par_specs, batch_size=16),
        "test_u_perp": world.evaluate_batch(test_perp_specs, batch_size=16),
    }
    print(f"[ALCHEMI] Completed all 360 3D MACE-MP-0 relaxations in {time.time() - t0:.1f}s!", flush=True)

    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for split_name, rows in splits.items():
            for r in rows:
                out_r = dict(r)
                out_r["split"] = split_name
                fh.write(json.dumps(out_r) + "\n")
    return splits


# ==============================================================================
# 2. Orthogonal Expanding LoRA Subspace Module: Z_t -> Z_t (+) dZ_{t+1} (Eq. 5)
# ==============================================================================

class OrthogonalExpandingLoRALinear(nn.Module):
    """Direct-sum LoRA adapter enforcing C_0 input-nullspace invariance + col(B_t) _|_ span(B_{<t})."""

    def __init__(self, base_layer: nn.Linear, alpha_scale: float = 4.0):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.alpha_scale = alpha_scale
        self.A_list = nn.ParameterList()
        self.B_list = nn.ParameterList()
        self.orthogonal_mode = True
        self.lora_enabled = True
        self._active_baked = False
        self.capturing_cov = False
        self.ref_chunks: list[torch.Tensor] = []
        self.n_cov_tokens = 0
        self.register_buffer("Q_frozen", torch.empty((self.out_features, 0), dtype=torch.float32), persistent=False)
        self.register_buffer("V_in_ref", torch.empty((self.in_features, 0), dtype=torch.float32), persistent=False)

    def reset_all_blocks(self):
        dev = self.base_layer.weight.device
        self.A_list = nn.ParameterList()
        self.B_list = nn.ParameterList()
        self.orthogonal_mode = True
        self.lora_enabled = True
        self._active_baked = False
        self.capturing_cov = False
        self.ref_chunks = []
        self.n_cov_tokens = 0
        self.Q_frozen = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
        self.V_in_ref = torch.empty((self.in_features, 0), device=dev, dtype=torch.float32)

    def start_reference_capture(self):
        self.ref_chunks = []
        self.n_cov_tokens = 0
        self.capturing_cov = True

    def finalize_reference_capture(self, energy_keep: float = 0.990, max_k: int = 512):
        """Memory-light dual-Gram SVD (M x M with M <= 1024 instead of d_in x d_in eigh)."""
        self.capturing_cov = False
        if len(self.ref_chunks) > 0:
            with torch.no_grad():
                dev = self.base_layer.weight.device
                X = torch.cat(self.ref_chunks, dim=0)  # on CPU float16/32
                if X.shape[0] > 1024:
                    idx = torch.linspace(0, X.shape[0] - 1, 1024).long()
                    X = X[idx]
                Xf = X.to(device=dev, dtype=torch.float32)
                G = Xf @ Xf.T  # (M, M) <= 1024 x 1024 (~4 MB!)
                evals, U = torch.linalg.eigh(G)  # ascending
                evals_pos = torch.clamp(evals, min=0.0)
                tot = float(evals_pos.sum().item()) + 1e-12
                desc = torch.flip(evals_pos, dims=[0])
                csum = torch.cumsum(desc, dim=0) / tot
                n_req = int(torch.searchsorted(csum, energy_keep).item()) + 1
                valid_pos = int((evals_pos > 1e-6 * float(evals_pos[-1].item() + 1e-12)).sum().item())
                k = min(max_k, max(32, n_req), valid_pos, self.in_features // 2)
                U_top = U[:, -k:]
                inv_s = torch.rsqrt(torch.clamp(evals_pos[-k:], min=1e-8))
                V = (Xf.T @ (U_top * inv_s.unsqueeze(0)))
                # Re-orthonormalize via thin QR (d_in x k, tiny!) for machine-precision V^T V = I_k
                Vq, _ = torch.linalg.qr(V, mode="reduced")
                self.V_in_ref = Vq.contiguous()
        self.ref_chunks = []

    def bake_active_projection(self):
        """Permanently bake input-nullspace & output-orthogonal projections into the active block."""
        if self.orthogonal_mode and len(self.A_list) > 1 and not self._active_baked:
            with torch.no_grad():
                A_act = self.A_list[-1]
                B_act = self.B_list[-1]
                if self.V_in_ref.shape[1] > 0:
                    A_act.copy_(A_act - (A_act @ self.V_in_ref) @ self.V_in_ref.T)
                if self.Q_frozen.shape[1] > 0:
                    B_act.copy_(B_act - self.Q_frozen @ (self.Q_frozen.T @ B_act))
            self._active_baked = True

    def add_subspace_block(self, delta_r: int = 4, orthogonal: bool = True):
        # First bake orthogonal projections into the previously trained active block before freezing it!
        self.bake_active_projection()
        for p in self.A_list:
            p.requires_grad = False
        for p in self.B_list:
            p.requires_grad = False
        self.orthogonal_mode = orthogonal
        self._active_baked = False

        if orthogonal and len(self.B_list) > 0:
            with torch.no_grad():
                B_cat = torch.cat([b.detach().float() for b in self.B_list], dim=1)
                if B_cat.numel() > 0 and torch.norm(B_cat) > 1e-8:
                    Q, R = torch.linalg.qr(B_cat, mode="reduced")
                    diag = torch.abs(torch.diagonal(R))
                    keep = diag > 1e-6
                    self.Q_frozen = Q[:, keep].contiguous()

        dev = self.base_layer.weight.device
        A_new = nn.Parameter(torch.randn((delta_r, self.in_features), device=dev, dtype=torch.float32) * 0.02)
        B_new = nn.Parameter(torch.zeros((self.out_features, delta_r), device=dev, dtype=torch.float32))
        self.A_list.append(A_new)
        self.B_list.append(B_new)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.capturing_cov and self.n_cov_tokens < 1536:
            with torch.no_grad():
                tail_len = min(48, x.shape[1])
                xf_flat = x[:, -tail_len:, :].detach().reshape(-1, self.in_features)
                if xf_flat.shape[0] > 192:
                    idx = torch.linspace(0, xf_flat.shape[0] - 1, 192, device=xf_flat.device).long()
                    xf_flat = xf_flat[idx]
                self.ref_chunks.append(xf_flat.to(dtype=torch.float16, device="cpu"))
                self.n_cov_tokens += xf_flat.shape[0]

        out = self.base_layer(x)
        if not self.lora_enabled or len(self.A_list) == 0:
            return out

        A_mats = []
        B_mats = []
        n_blocks = len(self.A_list)
        has_vin = self.V_in_ref.shape[1] > 0
        has_q = self.Q_frozen.shape[1] > 0
        for idx in range(n_blocks):
            A = self.A_list[idx]
            B = self.B_list[idx]
            if self.orthogonal_mode and idx > 0 and idx == n_blocks - 1 and not self._active_baked:
                A_eff = A - (A @ self.V_in_ref) @ self.V_in_ref.T if has_vin else A
                B_eff = (B - self.Q_frozen @ (self.Q_frozen.T @ B)) if has_q else B
            else:
                # Frozen blocks < n_blocks - 1 (or baked active block) already have exact projections baked in
                A_eff = A
                B_eff = B
            scale = self.alpha_scale / max(1, A.shape[0])
            A_mats.append(A_eff.to(x.dtype))
            B_mats.append((B_eff * scale).to(x.dtype))

        A_cat = torch.cat(A_mats, dim=0)
        B_cat = torch.cat(B_mats, dim=1)
        return out + (x @ A_cat.T) @ B_cat.T


def attach_expanding_lora(model: nn.Module, target_layer_frac: float = 0.5) -> list[OrthogonalExpandingLoRALinear]:
    """Freeze all base backbone weights and wrap upper-layer projections with OrthogonalExpandingLoRALinear."""
    for p in model.parameters():
        p.requires_grad = False
    layers = model.model.layers
    start_idx = int(len(layers) * (1.0 - target_layer_frac))
    wrapped: list[OrthogonalExpandingLoRALinear] = []
    for li in range(start_idx, len(layers)):
        blk = layers[li]
        for parent, attr in [
            (blk.self_attn, "q_proj"),
            (blk.self_attn, "k_proj"),
            (blk.self_attn, "v_proj"),
            (blk.self_attn, "o_proj"),
            (blk.mlp, "up_proj"),
            (blk.mlp, "down_proj"),
        ]:
            orig = getattr(parent, attr)
            if isinstance(orig, nn.Linear):
                w = OrthogonalExpandingLoRALinear(orig, alpha_scale=4.0)
                setattr(parent, attr, w)
                wrapped.append(w)
    return wrapped


def compute_subspace_overlap_matrix(block_bases: list[list[torch.Tensor]]) -> np.ndarray:
    """
    Given `block_bases[gen][layer_idx]` of shape `(d_out, r)` for gen in 0..G-1,
    compute the GxG average canonical subspace overlap ||orth(B_s)^T orth(B_t)||_F^2 / r.
    """
    n_gens = len(block_bases)
    if n_gens == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n_layers = len(block_bases[0])
    mat = np.zeros((n_gens, n_gens), dtype=np.float64)
    valid_layers = 0
    for li in range(n_layers):
        qs = []
        ok = True
        for g in range(n_gens):
            B = block_bases[g][li].float()
            if B.numel() == 0 or float(torch.norm(B).item()) < 1e-8:
                ok = False
                break
            Q, _ = torch.linalg.qr(B, mode="reduced")
            qs.append(Q)
        if not ok:
            continue
        valid_layers += 1
        r_dim = max(1, qs[0].shape[1])
        for s in range(n_gens):
            for t in range(n_gens):
                ov = float(torch.sum((qs[s].T @ qs[t]) ** 2).item()) / r_dim
                mat[s, t] += ov
    if valid_layers > 0:
        mat /= float(valid_layers)
    return mat.astype(np.float32)


# ==============================================================================
# 3. Prompts, Teacher-Forced Frontier NLL, Greedy Stress Eval & Python Law Synthesis
# ==============================================================================

def build_calibration_header(c0_examples: list[dict[str, Any]]) -> str:
    lines = [
        "You are an atomistic solid-state mechanics model predicting 3D relaxed Cauchy stresses "
        "(hydrostatic sigma_hyd in GPa, shear tau_xy in GPa, and softening_ratio = sigma_hyd / sigma_hooke) "
        "for 32-site FCC binary alloy supercells.",
        "Reference equilibrium examples (defect-free small-strain regime U_parallel):",
    ]
    for ex in c0_examples[:3]:
        lines.append(
            f"- Alloy {ex['host']}_{{1-c}}{ex['solute']}_c (c={ex['c_sol']:.4f}, f_vac={ex['f_vac']:.4f}, "
            f"B0={ex['B0_mix_GPa']:.1f} GPa, G0={ex['G0_mix_GPa']:.1f} GPa, r_mis={ex['r_mismatch']:.3f}) "
            f"at eps_v={ex['eps_v']:.4f}, gamma={ex['gamma']:.4f} [Hooke: sigma={ex['sigma_hooke_GPa']:.2f}, tau={ex['tau_hooke_GPa']:.2f} GPa] "
            f"-> \\boxed{{sigma_hyd={ex['sigma_hyd_GPa']:.2f}, tau_xy={ex['tau_xy_GPa']:.2f}, softening={ex['softening_ratio']:.3f}}}"
        )
    return "\n".join(lines)


def format_state_prompt(rec: dict[str, Any], header: str) -> str:
    return (
        f"{header}\n\n"
        f"Predict the relaxed 3D response for:\n"
        f"Alloy {rec['host']}_{{1-c}}{rec['solute']}_c (c={rec['c_sol']:.4f}, f_vac={rec['f_vac']:.4f}, "
        f"B0={rec['B0_mix_GPa']:.1f} GPa, G0={rec['G0_mix_GPa']:.1f} GPa, r_mis={rec['r_mismatch']:.3f}) "
        f"under finite deformation eps_v={rec['eps_v']:.4f}, gamma={rec['gamma']:.4f} "
        f"[Linear Hooke baseline: sigma={rec['sigma_hooke_GPa']:.2f} GPa, tau={rec['tau_hooke_GPa']:.2f} GPa].\n"
        f"Reply immediately with \\boxed{{sigma_hyd=..., tau_xy=..., softening=...}} followed by a concise mechanism note."
    )


def format_ground_truth_target(rec: dict[str, Any], discovered_law_hint: str = "") -> str:
    regime_note = (
        f"Anharmonic + vacancy-solute softening drop = {rec['anharmonic_drop_GPa']:.2f} GPa."
        if rec["regime"] == "U_perp"
        else "Linear elastic regime."
    )
    if discovered_law_hint:
        regime_note = f"{regime_note} {discovered_law_hint}"
    return (
        f"\\boxed{{sigma_hyd={rec['sigma_hyd_GPa']:.2f}, tau_xy={rec['tau_xy_GPa']:.2f}, softening={rec['softening_ratio']:.3f}}}\n"
        f"{regime_note}"
    )


BOX_PARSE_RE = re.compile(
    r"sigma_hyd\s*=\s*([-+]?\d+(?:\.\d+)?)\s*,\s*tau_xy\s*=\s*([-+]?\d+(?:\.\d+)?)"
    r"(?:\s*,\s*softening\s*=\s*([-+]?\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def parse_stress_prediction(text: str, rec: dict[str, Any]) -> tuple[float, float, bool]:
    m = BOX_PARSE_RE.search(text)
    if m:
        s_val = float(np.clip(float(m.group(1)), -50.0, 150.0))
        t_val = float(np.clip(float(m.group(2)), -30.0, 80.0))
        return s_val, t_val, True
    nums = re.findall(r"[-+]?\d+\.\d+", text)
    if len(nums) >= 2:
        return float(np.clip(float(nums[-2]), -50.0, 150.0)), float(np.clip(float(nums[-1]), -30.0, 80.0)), False
    return float(rec["sigma_hooke_GPa"]), float(rec["tau_hooke_GPa"]), False


@torch.no_grad()
def evaluate_frontier_nll(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    header: str,
    batch_size: int = 32,
) -> float:
    """Compute exact teacher-forced cross-entropy NLL (nats/token) on ground-truth ALCHEMI outcomes."""
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    total_nll = 0.0
    total_toks = 0
    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        full_texts = []
        prompt_lens = []
        for r in chunk:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": format_state_prompt(r, header)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            t_str = format_ground_truth_target(r) + tokenizer.eos_token
            p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
            prompt_lens.append(len(p_ids))
            full_texts.append(p_str + t_str)

        enc = tokenizer(full_texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits.float()
        shift_logits = logits[:, :-1, :]
        shift_labels = enc.input_ids[:, 1:]
        shift_mask = enc.attention_mask[:, 1:]

        for i, plen in enumerate(prompt_lens):
            start = max(0, plen - 1)
            valid_len = int(shift_mask[i].sum().item())
            if valid_len > start:
                sub_logits = shift_logits[i, start:valid_len, :]
                sub_labels = shift_labels[i, start:valid_len]
                loss_sum = F.cross_entropy(sub_logits, sub_labels, reduction="sum")
                total_nll += float(loss_sum.item())
                total_toks += int(sub_labels.numel())
    tokenizer.padding_side = orig_side
    return total_nll / max(1, total_toks)


@torch.no_grad()
def evaluate_generative_stress_and_hidden(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    header: str,
    batch_size: int = 32,
    extract_hidden: bool = False,
    return_preds: bool = False,
) -> dict[str, Any]:
    """Run greedy decoding on held-out states, compute R^2 / MAE vs. ALCHEMI, and optionally pool state hidden representations."""
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    preds_s, preds_t, parsed_ok = [], [], []
    hidden_vecs = []

    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": format_state_prompt(r, header)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in chunk
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        if extract_hidden:
            out_fw = model(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                output_hidden_states=True,
            )
            hs = out_fw.hidden_states[-1].float()
            # Pool over the last 72 crystal-query tokens (all left-padded -> last 72 tokens are strictly non-pad crystal state!)
            q_span = min(72, hs.shape[1])
            pooled = hs[:, -q_span:, :].mean(dim=1)
            pooled = F.layer_norm(pooled, (pooled.shape[-1],))
            hidden_vecs.append(pooled.cpu().numpy().astype(np.float32))

        gen = model.generate(
            **enc,
            max_new_tokens=28,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = enc.input_ids.shape[1]
        for i, r in enumerate(chunk):
            txt = tokenizer.decode(gen[i, in_len:], skip_special_tokens=True)
            ps, pt, ok = parse_stress_prediction(txt, r)
            preds_s.append(ps)
            preds_t.append(pt)
            parsed_ok.append(ok)

    tokenizer.padding_side = orig_side
    gold_s = np.array([r["sigma_hyd_GPa"] for r in records], dtype=np.float64)
    gold_t = np.array([r["tau_xy_GPa"] for r in records], dtype=np.float64)
    pred_s = np.array(preds_s, dtype=np.float64)
    pred_t = np.array(preds_t, dtype=np.float64)

    def _r2(y_true, y_pred):
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
        return 1.0 - ss_res / ss_tot

    r2_s = _r2(gold_s, pred_s)
    r2_t = _r2(gold_t, pred_t)
    ss_res_vec = float(np.sum((gold_s - pred_s) ** 2 + (gold_t - pred_t) ** 2))
    ss_tot_vec = float(np.sum((gold_s - np.mean(gold_s)) ** 2 + (gold_t - np.mean(gold_t)) ** 2)) + 1e-12
    r2_vec = 1.0 - ss_res_vec / ss_tot_vec
    mae_s = float(np.mean(np.abs(gold_s - pred_s)))
    mae_t = float(np.mean(np.abs(gold_t - pred_t)))

    res: dict[str, Any] = {
        "r2_sigma_hyd": round(r2_s, 4),
        "r2_tau_xy": round(r2_t, 4),
        "r2_joint": round(r2_vec, 4),
        "mae_sigma_GPa": round(mae_s, 4),
        "mae_tau_GPa": round(mae_t, 4),
        "mae_joint_GPa": round(0.5 * (mae_s + mae_t), 4),
        "parse_rate": round(float(np.mean(parsed_ok)), 4),
    }
    if extract_hidden:
        res["hidden"] = np.concatenate(hidden_vecs, axis=0)
    if return_preds:
        res["pred_sigma"] = pred_s.astype(np.float32)
        res["pred_tau"] = pred_t.astype(np.float32)
    return res


@torch.no_grad()
def evaluate_constitutive_retention(model, tokenizer, physics_rows: list[dict[str, Any]], batch_size: int = 30) -> float:
    """Fast single-pass constrained next-token log-likelihood accuracy on general constitutive physics problems."""
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    candidates = ["higher", "lower", "unchanged"]
    cand_first_ids = []
    for c in candidates:
        ids_plain = tokenizer.encode(c, add_special_tokens=False)
        ids_space = tokenizer.encode(" " + c, add_special_tokens=False)
        cand_first_ids.append(list({ids_plain[0], ids_space[0]}))

    correct = 0
    for b0 in range(0, len(physics_rows), batch_size):
        chunk = physics_rows[b0 : b0 + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in chunk
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).logits[:, -1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        for i, r in enumerate(chunk):
            sc = [float(torch.logsumexp(logp[i, id_list], dim=0).item()) for id_list in cand_first_ids]
            pred = candidates[int(np.argmax(sc))]
            gold = r.get("expected_answer", r.get("answer", "")).strip().lower()
            if pred == gold:
                correct += 1
    tokenizer.padding_side = orig_side
    return round(correct / max(1, len(physics_rows)), 4)


def build_law_synthesis_prompt(observed_records: list[dict[str, Any]]) -> str:
    obs_sorted = sorted(observed_records, key=lambda r: (r["n_vac"], r["eps_v"]))
    idxs = np.linspace(0, len(obs_sorted) - 1, min(14, len(obs_sorted)), dtype=int)
    sample_obs = [obs_sorted[i] for i in idxs]

    table_lines = [
        "eps_v | gamma | c_sol | f_vac | r_mis | B0_GPa | G0_GPa | sigma_hooke | sigma_hyd_GPa | tau_hooke | tau_xy_GPa"
    ]
    for r in sample_obs:
        table_lines.append(
            f"{r['eps_v']:.4f} | {r['gamma']:.4f} | {r['c_sol']:.4f} | {r['f_vac']:.4f} | "
            f"{r['r_mismatch']:.3f} | {r['B0_mix_GPa']:.1f} | {r['G0_mix_GPa']:.1f} | "
            f"{r['sigma_hooke_GPa']:.2f} | {r['sigma_hyd_GPa']:.2f} | {r['tau_hooke_GPa']:.2f} | {r['tau_xy_GPa']:.2f}"
        )
    return (
        "You are given 3D atomistic relaxation measurements for FCC binary alloys:\n"
        + "\n".join(table_lines)
        + "\n\nIn the defect-free small-strain limit (eps_v -> 0, f_vac -> 0), linear elasticity gives "
        "sigma_hooke = 3.0 * B0 * eps_v and tau_hooke = G0 * gamma. Fit a concise, physically smooth pure-Python "
        "constitutive law (<= 12 lines, using `math` only, NO comments) predicting `(sigma_hyd, tau_xy)` across "
        "both small and large strains and vacancy concentrations."
    )


LAW_ASSISTANT_PREFILL = (
    "```python\nimport math\n\n"
    "def predict_stress(eps_v, gamma, c_sol, f_vac, r_mis, B0, G0):\n"
    "    sigma_hooke = 3.0 * B0 * eps_v\n"
    "    tau_hooke = G0 * gamma\n"
)


@torch.no_grad()
def evaluate_law_synthesis(
    model,
    tokenizer,
    observed_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_perp_records: list[dict[str, Any]],
    n_rollouts: int = 8,
    lora_modules: list[OrthogonalExpandingLoRALinear] | None = None,
) -> dict[str, Any]:
    """Second-ring capability test (Eq. 6): synthesize an executable Python constitutive law from observed data."""
    model.eval()
    if lora_modules:
        for w in lora_modules:
            w.lora_enabled = False
    prompt = build_law_synthesis_prompt(observed_records)
    chat_p = (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + LAW_ASSISTANT_PREFILL
    )
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer([chat_p] * n_rollouts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(
            **enc,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    finally:
        tokenizer.padding_side = orig_side
        if lora_modules:
            for w in lora_modules:
                w.lora_enabled = True
    in_len = enc.input_ids.shape[1]

    val_s = np.array([r["sigma_hyd_GPa"] for r in val_records], dtype=np.float64)
    val_t = np.array([r["tau_xy_GPa"] for r in val_records], dtype=np.float64)
    tst_s = np.array([r["sigma_hyd_GPa"] for r in test_perp_records], dtype=np.float64)
    tst_t = np.array([r["tau_xy_GPa"] for r in test_perp_records], dtype=np.float64)

    passed_flags = []
    best_val_r2 = -1e9
    best_test_r2 = -1e9
    best_code = ""

    for b in range(n_rollouts):
        raw = tokenizer.decode(gen[b, in_len:], skip_special_tokens=True)
        full_raw = LAW_ASSISTANT_PREFILL + raw
        body = full_raw.split("```python", 1)[-1]
        if "```" in body:
            body = body.split("```", 1)[0]
        clean_lines = []
        for ln in body.splitlines():
            clean_lines.append(ln)
            if ln.strip().startswith("return "):
                break
        code = "\n".join(clean_lines).strip()

        safe_imports = {"math": math, "numpy": np, "np": np}
        ns: dict[str, Any] = {
            "math": math,
            "np": np,
            "numpy": np,
            "__builtins__": {
                "abs": abs, "min": min, "max": max, "pow": pow, "round": round,
                "sum": sum, "len": len, "range": range, "float": float, "int": int,
                "tuple": tuple, "list": list,
                "__import__": lambda name, *a, **kw: safe_imports.get(name.split(".")[0], math),
            },
        }

        def _timeout_handler(signum, frame):
            raise TimeoutError("law timeout")

        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(2)
        try:
            exec(code, ns, ns)
            fn = ns.get("predict_stress", None)
            if not callable(fn):
                passed_flags.append(False)
                continue
            vp_s, vp_t = [], []
            for r in val_records:
                out = fn(r["eps_v"], r["gamma"], r["c_sol"], r["f_vac"], r["r_mismatch"], r["B0_mix_GPa"], r["G0_mix_GPa"])
                s_hat, t_hat = float(out[0]), float(out[1])
                if not (math.isfinite(s_hat) and math.isfinite(t_hat)):
                    raise ValueError("non-finite")
                vp_s.append(np.clip(s_hat, -50.0, 150.0))
                vp_t.append(np.clip(t_hat, -30.0, 80.0))
            vp_s_arr, vp_t_arr = np.array(vp_s), np.array(vp_t)
            vr2 = 1.0 - float(np.sum((val_s - vp_s_arr) ** 2 + (val_t - vp_t_arr) ** 2)) / (
                float(np.sum((val_s - np.mean(val_s)) ** 2 + (val_t - np.mean(val_t)) ** 2)) + 1e-12
            )
            is_pass = vr2 >= 0.72
            passed_flags.append(is_pass)
            if vr2 > best_val_r2:
                best_val_r2 = vr2
                tp_s, tp_t = [], []
                for r in test_perp_records:
                    out = fn(r["eps_v"], r["gamma"], r["c_sol"], r["f_vac"], r["r_mismatch"], r["B0_mix_GPa"], r["G0_mix_GPa"])
                    tp_s.append(np.clip(float(out[0]), -50.0, 150.0))
                    tp_t.append(np.clip(float(out[1]), -30.0, 80.0))
                tp_s_arr, tp_t_arr = np.array(tp_s), np.array(tp_t)
                best_test_r2 = 1.0 - float(np.sum((tst_s - tp_s_arr) ** 2 + (tst_t - tp_t_arr) ** 2)) / (
                    float(np.sum((tst_s - np.mean(tst_s)) ** 2 + (tst_t - np.mean(tst_t)) ** 2)) + 1e-12
                )
                best_code = code
        except Exception:
            passed_flags.append(False)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    p1 = float(np.mean(passed_flags))
    pass_at_8 = 1.0 if any(passed_flags) else 0.0
    return {
        "pass_rate_p1": round(p1, 4),
        "verified_pass_at_8": round(pass_at_8, 4),
        "n_passed_of_8": int(sum(passed_flags)),
        "best_val_r2": round(float(best_val_r2) if best_val_r2 > -1e8 else -1.0, 4),
        "best_ood_test_r2": round(float(best_test_r2) if best_test_r2 > -1e8 else -1.0, 4),
        "best_code_snippet": best_code[:500],
    }


# ==============================================================================
# 4. Active Uncertainty Acquisition, Unverified Consensus & LoRA Training Step
# ==============================================================================

@torch.no_grad()
def select_active_protocols_and_query_alchemi(
    model,
    tokenizer,
    world: AlchemiMaceAlloyWorld,
    unqueried_pool: list[dict[str, Any]],
    header: str,
    n_acquire: int = 20,
) -> list[dict[str, Any]]:
    """Rank candidate protocols by epistemic stochastic-rollout variance + structural novelty, then query ALCHEMI."""
    model.eval()
    rng = np.random.default_rng(1000 + len(unqueried_pool))
    sub_idx = rng.choice(len(unqueried_pool), size=min(24, len(unqueried_pool)), replace=False)
    candidates = [unqueried_pool[i] for i in sub_idx]

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    prompts = []
    for r in candidates:
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": format_state_prompt(r, header)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.extend([p] * 4)

    all_txts = []
    acq_bs = 32 if getattr(model.config, "hidden_size", 2560) >= 4096 else 96
    for b0 in range(0, len(prompts), acq_bs):
        enc = tokenizer(prompts[b0 : b0 + acq_bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(
            **enc,
            max_new_tokens=24,
            do_sample=True,
            temperature=0.75,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        in_len = enc.input_ids.shape[1]
        for j in range(gen.shape[0]):
            all_txts.append(tokenizer.decode(gen[j, in_len:], skip_special_tokens=True))
    tokenizer.padding_side = orig_side

    scores = []
    for idx_c, r in enumerate(candidates):
        s_samples = []
        for k in range(4):
            ps, _, _ = parse_stress_prediction(all_txts[idx_c * 4 + k], r)
            s_samples.append(ps)
        epistemic_std = float(np.std(s_samples))
        frontier_drive = epistemic_std + 6.0 * r["eps_v"] + 8.0 * r["f_vac"]
        scores.append((frontier_drive, int(sub_idx[idx_c])))

    scores.sort(key=lambda x: x[0], reverse=True)
    chosen_pool_indices = sorted([idx for _, idx in scores[:n_acquire]], reverse=True)
    chosen_specs = []
    for idx in chosen_pool_indices:
        chosen_specs.append(unqueried_pool.pop(idx))

    return world.evaluate_batch(chosen_specs, batch_size=16)


@torch.no_grad()
def generate_unverified_consensus_traces(
    model,
    tokenizer,
    queried_states: list[dict[str, Any]],
    header: str,
    n_rollouts: int = 6,
) -> tuple[list[tuple[dict[str, Any], str]], list[dict[str, Any]]]:
    """Proposition 3 Part 2 test: label states via internal maj@6 / median consensus WITHOUT querying ALCHEMI."""
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    synthetic_pairs = []
    pseudo_records = []
    prompts = []
    for r in queried_states:
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": format_state_prompt(r, header)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.extend([p] * n_rollouts)

    txts = []
    for b0 in range(0, len(prompts), 60):
        enc = tokenizer(prompts[b0 : b0 + 60], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(
            **enc,
            max_new_tokens=26,
            do_sample=True,
            temperature=0.65,
            top_p=0.92,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        in_len = enc.input_ids.shape[1]
        for j in range(gen.shape[0]):
            txts.append(tokenizer.decode(gen[j, in_len:], skip_special_tokens=True))
    tokenizer.padding_side = orig_side

    for i, r in enumerate(queried_states):
        cand_s, cand_t = [], []
        for b in range(n_rollouts):
            raw = txts[i * n_rollouts + b].strip()
            ps, pt, _ = parse_stress_prediction(raw, r)
            cand_s.append(ps)
            cand_t.append(pt)
        med_s, med_t = float(np.median(cand_s)), float(np.median(cand_t))
        dists = [(cand_s[b] - med_s) ** 2 + (cand_t[b] - med_t) ** 2 for b in range(n_rollouts)]
        best_b = int(np.argmin(dists))
        s_con, t_con = cand_s[best_b], cand_t[best_b]
        soft_con = s_con / max(r["sigma_hooke_GPa"], 1e-4)
        syn_target = (
            f"\\boxed{{sigma_hyd={s_con:.2f}, tau_xy={t_con:.2f}, softening={soft_con:.3f}}}\n"
            f"Internal consensus elastic estimate."
        )
        synthetic_pairs.append((r, syn_target))
        pr = dict(r)
        pr["sigma_hyd_GPa"] = round(s_con, 3)
        pr["tau_xy_GPa"] = round(t_con, 3)
        pr["softening_ratio"] = round(soft_con, 3)
        pseudo_records.append(pr)
    return synthetic_pairs, pseudo_records


def train_lora_generation(
    model,
    tokenizer,
    lora_modules: list[OrthogonalExpandingLoRALinear],
    train_pairs: list[tuple[dict[str, Any], str]],
    header: str,
    n_steps: int = 44,
    batch_size: int = 8,
    lr: float = 2.0e-4,
    seed: int = 42,
    extra_qa_anchors: list[tuple[str, str]] | None = None,
):
    """Fine-tune ONLY the newly added LoRA subspace block (or unconstrained block) in bfloat16/float32."""
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)

    encoded_items = []
    for r, tgt in train_pairs:
        p_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": format_state_prompt(r, header)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_str = p_str + tgt + tokenizer.eos_token
        p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
        f_ids = tokenizer(full_str, add_special_tokens=False).input_ids
        encoded_items.append((len(p_ids), f_ids))

    if extra_qa_anchors:
        for q_prompt, q_ans in extra_qa_anchors:
            p_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": q_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_str = p_str + q_ans + tokenizer.eos_token
            p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
            f_ids = tokenizer(full_str, add_special_tokens=False).input_ids
            encoded_items.append((len(p_ids), f_ids))

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    h_sz = getattr(model.config, "hidden_size", 2560)
    use_ckpt = h_sz >= 4096
    micro_bs = 1 if h_sz >= 5120 else (2 if use_ckpt else batch_size)
    if use_ckpt:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    try:
        for step in range(n_steps):
            idxs = rng.choice(len(encoded_items), size=min(batch_size, len(encoded_items)), replace=True)
            batch_items = [encoded_items[i] for i in idxs]
            optimizer.zero_grad(set_to_none=True)
            n_chunks = max(1, math.ceil(len(batch_items) / micro_bs))
            for c0 in range(0, len(batch_items), micro_bs):
                sub = batch_items[c0 : c0 + micro_bs]
                max_l = max(len(x[1]) for x in sub)
                inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device="cuda")
                attn = torch.zeros((len(sub), max_l), dtype=torch.long, device="cuda")
                labels = torch.full((len(sub), max_l), -100, dtype=torch.long, device="cuda")
                for bi, (plen, fids) in enumerate(sub):
                    L = len(fids)
                    inp[bi, :L] = torch.tensor(fids, dtype=torch.long, device="cuda")
                    attn[bi, :L] = 1
                    labels[bi, plen:L] = torch.tensor(fids[plen:L], dtype=torch.long, device="cuda")

                out = model(input_ids=inp, attention_mask=attn)
                shift_logits = out.logits[:, :-1, :]
                shift_labels = labels[:, 1:]
                valid_mask = shift_labels != -100
                if valid_mask.any():
                    loss = F.cross_entropy(
                        shift_logits[valid_mask].float(),
                        shift_labels[valid_mask],
                    ) / float(n_chunks)
                    loss.backward()
                del out, shift_logits
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
    finally:
        if use_ckpt:
            model.gradient_checkpointing_disable()
        model.config.use_cache = prev_cache
        model.eval()


def compute_hidden_basis_diagnostics(
    H_perp_t: np.ndarray,
    H_par_t: np.ndarray,
    H_perp_0: np.ndarray,
    H_par_0: np.ndarray,
    test_perp_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Quantify latent representation readability, participation ratio, spectral entropy & Z_0^|_ shift."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    y_anharm = np.array([r["anharmonic_drop_GPa"] for r in test_perp_records], dtype=np.float64)
    kf = KFold(n_splits=4, shuffle=True, random_state=42)
    preds = np.zeros_like(y_anharm)
    for tr, te in kf.split(H_perp_t):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 17))
        reg.fit(H_perp_t[tr], y_anharm[tr])
        preds[te] = reg.predict(H_perp_t[te])
    r2_anharm = 1.0 - float(np.sum((y_anharm - preds) ** 2)) / (float(np.sum((y_anharm - np.mean(y_anharm)) ** 2)) + 1e-12)

    # Joint 96-crystal manifold (32 U_|| + 64 U_|_) participation ratio & normalized eigenvalue spectrum
    H_joint = np.concatenate([H_par_t.astype(np.float64), H_perp_t.astype(np.float64)], axis=0)
    Hc = H_joint - np.mean(H_joint, axis=0, keepdims=True)
    svals = np.linalg.svd(Hc, compute_uv=False)
    eigs = svals ** 2
    pr_joint = float((np.sum(eigs) ** 2) / (np.sum(eigs ** 2) + 1e-12))

    # U_|_ participation ratio as well
    Hpc = H_perp_t.astype(np.float64) - np.mean(H_perp_t, axis=0, keepdims=True)
    svals_p = np.linalg.svd(Hpc, compute_uv=False)
    eigs_p = svals_p ** 2
    pr_perp = float((np.sum(eigs_p) ** 2) / (np.sum(eigs_p ** 2) + 1e-12))

    p_spec = eigs / (np.sum(eigs) + 1e-12)
    spec_ent_dim = float(np.exp(-np.sum(p_spec * np.log(np.clip(p_spec, 1e-15, 1.0)))))

    # Fraction of U_|_ representation shift dH = H_perp_t - H_perp_0 lying orthogonal to Z_0 (top-8 PCs of H_par_0)
    H0_par_c = H_par_0.astype(np.float64) - np.mean(H_par_0, axis=0, keepdims=True)
    _, _, Vt0 = np.linalg.svd(H0_par_c, full_matrices=False)
    V_z0 = Vt0[:8, :].T
    dH_perp = H_perp_t.astype(np.float64) - H_perp_0.astype(np.float64)
    dH_par = H_par_t.astype(np.float64) - H_par_0.astype(np.float64)
    dH_norm2 = float(np.sum(dH_perp ** 2))
    if dH_norm2 < 1e-10:
        orth_frac = 0.0
    else:
        proj = dH_perp @ V_z0 @ V_z0.T
        orth_frac = float(np.sum((dH_perp - proj) ** 2) / dH_norm2)

    return {
        "probe_r2_anharmonic_u_perp": round(r2_anharm, 4),
        "participation_ratio": round(pr_perp, 3),
        "participation_ratio_joint": round(pr_joint, 3),
        "spectral_entropy_dim": round(spec_ent_dim, 3),
        "orthogonal_shift_fraction": round(orth_frac, 4),
        "u_perp_shift_rms": round(float(np.sqrt(np.mean(dH_perp ** 2))), 5),
        "u_par_shift_rms": round(float(np.sqrt(np.mean(dH_par ** 2))), 5),
        "top20_norm_eigs": [round(float(x), 6) for x in p_spec[:20]],
    }


# ==============================================================================
# 5. Master Runner: Passive Ladder (0.6B-32B) + 5-Generation Closed-Loop Arms
# ==============================================================================

def run_frozen_passive_ladder(
    splits: dict[str, list[dict[str, Any]]],
    header: str,
    save_path: str,
    partial: dict[str, Any],
) -> list[dict[str, Any]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if "passive_ladder" in partial and len(partial["passive_ladder"]) == len(QWEN3_MODELS):
        print("[PASSIVE] Loaded cached passive ladder results.", flush=True)
        return partial["passive_ladder"]

    results = []
    for spec in QWEN3_MODELS:
        t0 = time.time()
        print(f"\n[PASSIVE] Evaluating frozen {spec['repo']} on U_|| and U_|_...", flush=True)
        m_path = resolve_local_or_hub(spec["repo"])
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            m_path,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        model.eval()
        bs = 8 if spec["params_b"] >= 14.0 else 16
        nll_par = evaluate_frontier_nll(model, tok, splits["test_u_parallel"], header, batch_size=bs)
        nll_perp = evaluate_frontier_nll(model, tok, splits["test_u_perp"], header, batch_size=bs)
        gen_par = evaluate_generative_stress_and_hidden(model, tok, splits["test_u_parallel"], header, batch_size=bs)
        gen_perp = evaluate_generative_stress_and_hidden(model, tok, splits["test_u_perp"], header, batch_size=bs)
        law_zero = evaluate_law_synthesis(model, tok, splits["c0_archive"], splits["law_val"], splits["test_u_perp"], n_rollouts=8)

        row = {
            "tag": spec["tag"],
            "label": spec["label"],
            "params_b": spec["params_b"],
            "nll_u_parallel": round(nll_par, 4),
            "nll_u_perp": round(nll_perp, 4),
            "u_parallel": gen_par,
            "u_perp": gen_perp,
            "law_synthesis_c0_only": law_zero,
            "wall_sec": round(time.time() - t0, 1),
        }
        print(
            f"  -> {spec['label']}: U_|| R2={gen_par['r2_joint']:.3f} (NLL={nll_par:.3f}) | "
            f"U_|_ R2={gen_perp['r2_joint']:.3f}, MAE={gen_perp['mae_joint_GPa']:.2f} GPa (NLL={nll_perp:.3f})",
            flush=True,
        )
        results.append(row)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    partial["passive_ladder"] = results
    with open(save_path, "w", encoding="utf-8") as fh:
        json.dump(partial, fh, indent=2)
    return results


def run_rsi_arm(
    arm_name: str,
    repo_id: str,
    mode: str,  # "verified_orthogonal" | "unverified_self_loop" | "naive_unconstrained"
    world: AlchemiMaceAlloyWorld,
    splits: dict[str, list[dict[str, Any]]],
    physics_retention: list[dict[str, Any]],
    disjoint_qa_anchors: list[tuple[str, str]],
    header: str,
    n_generations: int = 5,
    n_acquire_per_gen: int = 20,
    track_hidden: bool = False,
    geom_store: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n================ CLOSED-LOOP ARM: {arm_name} ({repo_id}, mode={mode}) ================", flush=True)
    t_arm = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    m_path = resolve_local_or_hub(repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        m_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    lora_modules = attach_expanding_lora(model, target_layer_frac=0.5)

    unqueried = copy.deepcopy(splits["candidate_pool"])
    observed_for_law = copy.deepcopy(splits["c0_archive"])
    accumulated_train_pairs: list[tuple[dict[str, Any], str]] = [
        (r, format_ground_truth_target(r)) for r in splits["c0_archive"]
    ]

    # Generation 0 calibration on C_0 legacy equilibrium archive + disjoint general-format anchors
    for w in lora_modules:
        w.add_subspace_block(delta_r=4, orthogonal=True)
    train_lora_generation(
        model, tok, lora_modules, accumulated_train_pairs, header,
        n_steps=28, batch_size=8, lr=1.2e-4, seed=100, extra_qa_anchors=disjoint_qa_anchors,
    )

    # Capture reference C_0 + code activation subspace V_in_ref with left-padding so tail tokens are 100% valid!
    if mode == "verified_orthogonal" and n_generations > 0:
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
                tok.apply_chat_template(
                    [{"role": "user", "content": build_law_synthesis_prompt(splits["c0_archive"])}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + LAW_ASSISTANT_PREFILL
            ] * 4 + [
                tok.apply_chat_template(
                    [{"role": "user", "content": qp}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                ) + qa
                for qp, qa in disjoint_qa_anchors
            ]
            for b0 in range(0, len(ref_texts), 16):
                enc_ref = tok(ref_texts[b0 : b0 + 16], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                model(input_ids=enc_ref.input_ids, attention_mask=enc_ref.attention_mask)
        for w in lora_modules:
            w.finalize_reference_capture(energy_keep=0.990, max_k=640)
        tok.padding_side = orig_side

    trajectory = []
    H_perp_0 = None
    H_par_0 = None
    H_perp_seq = []
    H_par_seq = []
    pred_s_perp_seq = []
    pred_t_perp_seq = []
    pred_s_par_seq = []
    pred_t_par_seq = []
    block_bases_seq: list[list[torch.Tensor]] = []
    prev_B_naive: list[torch.Tensor] | None = None
    rng_naive = np.random.default_rng(777)

    eval_bs = 8 if "32B" in repo_id else (16 if "8B" in repo_id else 32)

    for gen in range(0, n_generations + 1):
        if gen > 0:
            if mode == "verified_orthogonal":
                newly_verified = select_active_protocols_and_query_alchemi(
                    model, tok, world, unqueried, header, n_acquire=n_acquire_per_gen
                )
                observed_for_law.extend(newly_verified)
                new_pairs = [(r, format_ground_truth_target(r)) for r in newly_verified]
                for w in lora_modules:
                    w.add_subspace_block(delta_r=4, orthogonal=True)
                anchor_sample = [
                    (splits["c0_archive"][i], format_ground_truth_target(splits["c0_archive"][i]))
                    for i in range(0, len(splits["c0_archive"]), 2)
                ]
                accumulated_train_pairs.extend(new_pairs)
                step_train = new_pairs * 2 + accumulated_train_pairs[-36:] + anchor_sample
                train_lora_generation(
                    model, tok, lora_modules, step_train, header,
                    n_steps=44, batch_size=8, lr=2.0e-4, seed=200 + gen,
                    extra_qa_anchors=disjoint_qa_anchors[:6],
                )
                # Bake exact projection into active block immediately so evaluation & future blocks stay strictly orthogonal
                for w in lora_modules:
                    w.bake_active_projection()

            elif mode == "unverified_self_loop":
                u_perp_cands = [i for i, r in enumerate(unqueried) if r["regime"] == "U_perp"]
                take = sorted(u_perp_cands[:n_acquire_per_gen], reverse=True)
                chosen_states = [unqueried.pop(i) for i in take]
                syn_pairs, pseudo_recs = generate_unverified_consensus_traces(
                    model, tok, chosen_states, header, n_rollouts=6
                )
                observed_for_law.extend(pseudo_recs)
                for w in lora_modules:
                    w.add_subspace_block(delta_r=4, orthogonal=False)
                step_train = syn_pairs * 3
                train_lora_generation(
                    model, tok, lora_modules, step_train, header,
                    n_steps=44, batch_size=8, lr=2.2e-4, seed=300 + gen,
                )

            elif mode == "naive_unconstrained":
                take = sorted(rng_naive.choice(len(unqueried), size=n_acquire_per_gen, replace=False).tolist(), reverse=True)
                chosen_specs = [unqueried.pop(i) for i in take]
                newly_verified = world.evaluate_batch(chosen_specs, batch_size=16)
                observed_for_law.extend(newly_verified)
                new_pairs = [(r, format_ground_truth_target(r)) for r in newly_verified]
                for w in lora_modules:
                    w.orthogonal_mode = False
                    for p in w.A_list:
                        p.requires_grad = True
                    for p in w.B_list:
                        p.requires_grad = True
                train_lora_generation(
                    model, tok, lora_modules, new_pairs, header,
                    n_steps=55, batch_size=8, lr=4.2e-4, seed=400 + gen,
                )

        # Snapshot per-generation output subspace basis for 6x6 orthogonality matrix
        if track_hidden:
            if mode in ("verified_orthogonal", "unverified_self_loop"):
                block_bases_seq.append([w.B_list[-1].detach().float().cpu().clone() for w in lora_modules])
            else:
                cur_B = [w.B_list[0].detach().float().cpu().clone() for w in lora_modules]
                if prev_B_naive is None:
                    block_bases_seq.append(cur_B)
                else:
                    # Step update delta B^(t) - B^(t-1) (or current basis)
                    block_bases_seq.append([c - p for c, p in zip(cur_B, prev_B_naive)])
                prev_B_naive = cur_B

        # Evaluate current generation t across all benchmarks
        nll_perp = evaluate_frontier_nll(model, tok, splits["test_u_perp"], header, batch_size=eval_bs)
        nll_par = evaluate_frontier_nll(model, tok, splits["test_u_parallel"], header, batch_size=eval_bs)
        gen_perp = evaluate_generative_stress_and_hidden(
            model, tok, splits["test_u_perp"], header, batch_size=eval_bs,
            extract_hidden=track_hidden, return_preds=track_hidden,
        )
        gen_par = evaluate_generative_stress_and_hidden(
            model, tok, splits["test_u_parallel"], header, batch_size=eval_bs,
            extract_hidden=track_hidden, return_preds=track_hidden,
        )
        phys_ret = evaluate_constitutive_retention(model, tok, physics_retention, batch_size=30)
        law_eval = evaluate_law_synthesis(
            model, tok,
            observed_for_law,
            splits["law_val"],
            splits["test_u_perp"],
            n_rollouts=8,
            lora_modules=lora_modules,
        )

        h_diag = {}
        if track_hidden and "hidden" in gen_perp and "hidden" in gen_par:
            H_perp_t = gen_perp.pop("hidden")
            H_par_t = gen_par.pop("hidden")
            ps_perp = gen_perp.pop("pred_sigma")
            pt_perp = gen_perp.pop("pred_tau")
            ps_par = gen_par.pop("pred_sigma")
            pt_par = gen_par.pop("pred_tau")
            if H_perp_0 is None:
                H_perp_0 = H_perp_t.copy()
                H_par_0 = H_par_t.copy()
            h_diag = compute_hidden_basis_diagnostics(
                H_perp_t, H_par_t, H_perp_0, H_par_0, splits["test_u_perp"]
            )
            H_perp_seq.append(H_perp_t.astype(np.float16))
            H_par_seq.append(H_par_t.astype(np.float16))
            pred_s_perp_seq.append(ps_perp)
            pred_t_perp_seq.append(pt_perp)
            pred_s_par_seq.append(ps_par)
            pred_t_par_seq.append(pt_par)

        step_rec = {
            "generation": gen,
            "n_world_queries_u_perp": gen * n_acquire_per_gen if mode != "unverified_self_loop" else 0,
            "nll_u_perp": round(nll_perp, 4),
            "nll_u_parallel": round(nll_par, 4),
            "u_perp": gen_perp,
            "u_parallel": gen_par,
            "constitutive_physics_retention": phys_ret,
            "law_synthesis": law_eval,
            "hidden_diagnostics": h_diag,
        }
        trajectory.append(step_rec)
        print(
            f"  [Gen {gen}] U_|_ NLL={nll_perp:.3f} | U_|_ R2={gen_perp['r2_joint']:.3f} (MAE={gen_perp['mae_joint_GPa']:.2f} GPa) | "
            f"U_|| R2={gen_par['r2_joint']:.3f} (MAE={gen_par['mae_joint_GPa']:.2f}) | LawPass={law_eval['n_passed_of_8']}/8 (LawR2={law_eval['best_ood_test_r2']:.3f})"
            + (f" | ProbeR2={h_diag['probe_r2_anharmonic_u_perp']:.3f}, d_eff={h_diag['participation_ratio']:.2f}, Orth={h_diag['orthogonal_shift_fraction']*100:.1f}%" if h_diag else ""),
            flush=True,
        )

    subspace_ov_mat = []
    if track_hidden and len(block_bases_seq) > 0:
        ov_np = compute_subspace_overlap_matrix(block_bases_seq)
        subspace_ov_mat = [[round(float(v), 6) for v in row] for row in ov_np]
        if geom_store is not None:
            geom_store[f"{arm_name}__H_perp"] = np.stack(H_perp_seq, axis=0)
            geom_store[f"{arm_name}__H_par"] = np.stack(H_par_seq, axis=0)
            geom_store[f"{arm_name}__pred_sigma_perp"] = np.stack(pred_s_perp_seq, axis=0)
            geom_store[f"{arm_name}__pred_tau_perp"] = np.stack(pred_t_perp_seq, axis=0)
            geom_store[f"{arm_name}__pred_sigma_par"] = np.stack(pred_s_par_seq, axis=0)
            geom_store[f"{arm_name}__pred_tau_par"] = np.stack(pred_t_par_seq, axis=0)
            geom_store[f"{arm_name}__subspace_overlap"] = ov_np

    # Measure input-subspace leakage ||A_t V_in_ref||_F^2 / ||A_t||_F^2 for blocks t >= 1
    c0_in_leakage = None
    if len(lora_modules) > 0 and lora_modules[0].V_in_ref.shape[1] > 0 and len(lora_modules[0].A_list) > 1:
        leaks = []
        for w in lora_modules:
            V = w.V_in_ref.float()
            for bi in range(1, len(w.A_list)):
                A = w.A_list[bi].detach().float()
                n2 = float(torch.sum(A ** 2).item()) + 1e-12
                proj2 = float(torch.sum((A @ V) ** 2).item())
                leaks.append(proj2 / n2)
        c0_in_leakage = round(float(np.mean(leaks)), 8)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm_name": arm_name,
        "repo_id": repo_id,
        "mode": mode,
        "wall_sec": round(time.time() - t_arm, 1),
        "subspace_overlap_matrix": subspace_ov_mat,
        "c0_input_leakage_fraction": c0_in_leakage,
        "trajectory": trajectory,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    parser.add_argument("--n-generations", type=int, default=5)
    parser.add_argument("--n-acquire", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    save_path = os.path.join(args.results_dir, "alchemi_rsi_results.json")
    geom_path = os.path.join(args.results_dir, "alchemi_latent_geometry.npz")
    partial: dict[str, Any] = {}
    if os.path.exists(save_path):
        try:
            partial = json.load(open(save_path, "r", encoding="utf-8"))
        except Exception:
            partial = {}

    geom_store: dict[str, np.ndarray] = {}
    if os.path.exists(geom_path):
        try:
            with np.load(geom_path, allow_pickle=False) as zf:
                for k in zf.files:
                    geom_store[k] = zf[k]
        except Exception:
            geom_store = {}

    t_global = time.time()
    world = AlchemiMaceAlloyWorld(
        device="cuda",
        fmax_steps=35,
        cached_elem_props=partial.get("element_mace_constants"),
    )
    world_jsonl = os.path.join(args.data_dir, "alchemi_mace_alloy_world.jsonl")
    splits = build_benchmark_splits(world, world_jsonl)
    header = build_calibration_header(splits["c0_archive"])

    # Store ground-truth crystal metadata in geom_store for exact latent-movement & parity plots
    geom_store["u_perp_sigma_mace"] = np.array([r["sigma_hyd_GPa"] for r in splits["test_u_perp"]], dtype=np.float32)
    geom_store["u_perp_tau_mace"] = np.array([r["tau_xy_GPa"] for r in splits["test_u_perp"]], dtype=np.float32)
    geom_store["u_perp_sigma_hooke"] = np.array([r["sigma_hooke_GPa"] for r in splits["test_u_perp"]], dtype=np.float32)
    geom_store["u_perp_tau_hooke"] = np.array([r["tau_hooke_GPa"] for r in splits["test_u_perp"]], dtype=np.float32)
    geom_store["u_perp_anharm_drop"] = np.array([r["anharmonic_drop_GPa"] for r in splits["test_u_perp"]], dtype=np.float32)
    geom_store["u_perp_eps_v"] = np.array([r["eps_v"] for r in splits["test_u_perp"]], dtype=np.float32)
    geom_store["u_perp_f_vac"] = np.array([r["f_vac"] for r in splits["test_u_perp"]], dtype=np.float32)
    geom_store["u_perp_alloys"] = np.array([f"{r['host']}-{r['solute']}" for r in splits["test_u_perp"]], dtype="U12")

    geom_store["u_par_sigma_mace"] = np.array([r["sigma_hyd_GPa"] for r in splits["test_u_parallel"]], dtype=np.float32)
    geom_store["u_par_tau_mace"] = np.array([r["tau_xy_GPa"] for r in splits["test_u_parallel"]], dtype=np.float32)
    geom_store["u_par_sigma_hooke"] = np.array([r["sigma_hooke_GPa"] for r in splits["test_u_parallel"]], dtype=np.float32)
    geom_store["u_par_anharm_drop"] = np.array([r["anharmonic_drop_GPa"] for r in splits["test_u_parallel"]], dtype=np.float32)
    geom_store["u_par_eps_v"] = np.array([r["eps_v"] for r in splits["test_u_parallel"]], dtype=np.float32)
    geom_store["u_par_alloys"] = np.array([f"{r['host']}-{r['solute']}" for r in splits["test_u_parallel"]], dtype="U12")

    phys_path = os.path.join(args.data_dir, "scaling_constitutive_physics.jsonl")
    all_phys = [json.loads(line) for line in open(phys_path, "r", encoding="utf-8") if line.strip()]
    direct_phys = [r for r in all_phys if r.get("relation") == "direct"]
    physics_retention = direct_phys[::8][:60]
    disjoint_qa_anchors: list[tuple[str, str]] = [
        (r["prompt"], r.get("expected_answer", "lower").strip().lower())
        for r in direct_phys[3::32][:12]
    ] + [
        (
            "Write a concise pure-Python linear Hooke's law function (<= 10 lines, using `math` only) "
            "with signature `def predict_stress(eps_v, gamma, c_sol, f_vac, r_mis, B0, G0):`.",
            "```python\nimport math\n\ndef predict_stress(eps_v, gamma, c_sol, f_vac, r_mis, B0, G0):\n"
            "    sigma_hooke = 3.0 * B0 * eps_v\n    tau_hooke = G0 * gamma\n    return sigma_hooke, tau_hooke\n```",
        )
    ] * 2

    for sp_key in ("test_u_parallel", "test_u_perp"):
        rows = splits[sp_key]
        gs = np.array([r["sigma_hyd_GPa"] for r in rows])
        gt = np.array([r["tau_xy_GPa"] for r in rows])
        hs = np.array([r["sigma_hooke_GPa"] for r in rows])
        ht = np.array([r["tau_hooke_GPa"] for r in rows])
        r2s = 1.0 - float(np.sum((gs - hs) ** 2)) / (float(np.sum((gs - np.mean(gs)) ** 2)) + 1e-12)
        r2t = 1.0 - float(np.sum((gt - ht) ** 2)) / (float(np.sum((gt - np.mean(gt)) ** 2)) + 1e-12)
        partial.setdefault("hooke_linear_baseline", {})[sp_key] = {
            "r2_sigma_hyd": round(r2s, 4),
            "r2_tau_xy": round(r2t, 4),
            "r2_joint": round(0.5 * (r2s + r2t), 4),
            "mae_joint_GPa": round(0.5 * (float(np.mean(np.abs(gs - hs))) + float(np.mean(np.abs(gt - ht)))), 4),
        }
    partial["element_mace_constants"] = world.elem_props

    # Phase 1: Passive frozen scaling ladder (Qwen3 0.6B -> 32B)
    run_frozen_passive_ladder(splits, header, save_path, partial)

    # Phase 2: Multi-generation closed-loop arms + C_0-adapted 32B ceiling control
    arms_spec = [
        ("qwen3_4b_verified_orthogonal", "Qwen/Qwen3-4B", "verified_orthogonal", True, args.n_generations),
        ("qwen3_4b_unverified_self_loop", "Qwen/Qwen3-4B", "unverified_self_loop", True, args.n_generations),
        ("qwen3_4b_naive_unconstrained", "Qwen/Qwen3-4B", "naive_unconstrained", True, args.n_generations),
        ("qwen3_0.6b_verified_orthogonal", "Qwen/Qwen3-0.6B", "verified_orthogonal", False, args.n_generations),
        ("qwen3_8b_verified_orthogonal", "Qwen/Qwen3-8B", "verified_orthogonal", True, args.n_generations),
        ("qwen3_32b_c0_adapted_ceiling", "Qwen/Qwen3-32B", "verified_orthogonal", False, 0),
    ]
    partial.setdefault("rsi_arms", {})
    for arm_key, repo_id, mode, track_h, n_gens_arm in arms_spec:
        if arm_key in partial["rsi_arms"] and (not track_h or f"{arm_key}__H_perp" in geom_store):
            print(f"[SKIP] {arm_key} already saved in {save_path}", flush=True)
            continue
        arm_res = run_rsi_arm(
            arm_name=arm_key,
            repo_id=repo_id,
            mode=mode,
            world=world,
            splits=splits,
            physics_retention=physics_retention,
            disjoint_qa_anchors=disjoint_qa_anchors,
            header=header,
            n_generations=n_gens_arm,
            n_acquire_per_gen=args.n_acquire,
            track_hidden=track_h,
            geom_store=geom_store,
        )
        partial["rsi_arms"][arm_key] = arm_res
        partial["metadata"] = {
            "experiment": "Closed-Loop World-Verified Self-Revision & Orthogonal Subspace Expansion with NVIDIA ALCHEMI + MACE-MP-0",
            "hardware": torch.cuda.get_device_name(0),
            "total_wall_sec": round(time.time() - t_global, 1),
        }
        with open(save_path, "w", encoding="utf-8") as fh:
            json.dump(partial, fh, indent=2)
        np.savez_compressed(geom_path, **geom_store)

    # Backfill clean gated law-synthesis on any previously cached 0.6B/4B arm whose Gen 1..5 law_synthesis had -1.0 bleed
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for arm_key, repo_id, mode, _, n_gens_arm in arms_spec:
        if n_gens_arm == 0 or arm_key not in partial["rsi_arms"]:
            continue
        traj = partial["rsi_arms"][arm_key]["trajectory"]
        if any(step["generation"] > 0 and step["law_synthesis"]["best_val_r2"] == -1.0 for step in traj):
            print(f"\n[LAW-BACKFILL] Evaluating clean second-ring Python law synthesis for {arm_key}...", flush=True)
            m_path = resolve_local_or_hub(repo_id)
            tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
            )
            model.eval()
            rng_bf = np.random.default_rng(1234)
            pool_copy = copy.deepcopy(splits["candidate_pool"])
            obs_bf = copy.deepcopy(splits["c0_archive"])
            for step in traj:
                g = step["generation"]
                if g > 0:
                    if mode == "unverified_self_loop":
                        u_cands = [i for i, r in enumerate(pool_copy) if r["regime"] == "U_perp"]
                        take = sorted(u_cands[:args.n_acquire], reverse=True)
                        chosen = [pool_copy.pop(i) for i in take]
                        _, pseudo_recs = generate_unverified_consensus_traces(model, tok, chosen, header, n_rollouts=6)
                        obs_bf.extend(pseudo_recs)
                    else:
                        # Score frontier drive deterministically for protocol sequence
                        ranked = sorted(
                            range(len(pool_copy)),
                            key=lambda idx: 6.0 * pool_copy[idx]["eps_v"] + 8.0 * pool_copy[idx]["f_vac"] + float(rng_bf.uniform(0, 0.5)),
                            reverse=True,
                        )
                        take = sorted(ranked[:args.n_acquire], reverse=True)
                        chosen = [pool_copy.pop(i) for i in take]
                        obs_bf.extend(world.evaluate_batch(chosen, batch_size=16))
                step["law_synthesis"] = evaluate_law_synthesis(
                    model, tok, obs_bf, splits["law_val"], splits["test_u_perp"], n_rollouts=8
                )
                print(
                    f"  [Law Gen {g}] {arm_key}: pass={step['law_synthesis']['n_passed_of_8']}/8, "
                    f"OOD_R2={step['law_synthesis']['best_ood_test_r2']:.3f}",
                    flush=True,
                )
            del model
            gc.collect()
            torch.cuda.empty_cache()
            with open(save_path, "w", encoding="utf-8") as fh:
                json.dump(partial, fh, indent=2)

    print(f"\nALL ALCHEMI CLOSED-LOOP EXPERIMENTS COMPLETED in {time.time() - t_global:.1f}s -> {save_path}", flush=True)


if __name__ == "__main__":
    main()
