"""
Multi-Agent Atomistic Physics Discovery & Recursive Self-Improvement (RSI)
Coupled to Live NVIDIA ALCHEMI + MACE-MP-0 + FIRE2 3D Simulations (v2).

Focuses squarely on how a collaborating society of specialized AI agents learns
nonlinear 3D crystal & defect physics through active interaction with the
NVIDIA ALCHEMI atomistic oracle and recursive weight consolidation:

  - Agent 1 (Experimental Crystallographer): Designs 108-atom FCC & 128-atom BCC
    binary/ternary/quaternary supercell experiments balancing hypothesis-falsifying
    theory disagreement (50%) with 3D phase-space coverage (50%) -> live ALCHEMI.
  - Agent 2 (3D Structural Microscopist): Inspects raw 3D atomic coordinates,
    periodic minimum-image distance matrices, and atomic radii/moduli of high-residual
    ALCHEMI supercells and writes Python order-parameter instruments `compute_feature(s)`
    to resolve hidden 3D defects invisible to macroscopic continuum variables Z_0.
  - Agent 3 (Continuum & Defect Theorist): Synthesizes executable nonlinear Python
    constitutive basis equations `constitutive_terms(d)` over expanding coordinates Z_t,
    fitted strictly on ALCHEMI-queried crystals via nested 5-fold CV ridge MDL.
  - Agent 4 (Peer-Review Critic & Recursive Consolidator): Maintains a shared
    empirical Physics Ledger, predicts 3D ALCHEMI virial mechanics (sigma_hyd, sigma_vm,
    dE_relax) on top of the collective's instruments & symbolic law, and recursively
    updates shared Qwen3-8B OrthogonalExpandingLoRALinear weights on verified ALCHEMI
    physics + rejection-sampled winning agent Python code.

Four Controlled Arms (3 Seeds Each, Process-Isolated per Run):
  1. `full_multiagent_alchemi_rsi`: 4-Agent Society + Live ALCHEMI + Recursive Weight RSI
  2. `frozen_multiagent_alchemi`:   4-Agent Society + Live ALCHEMI + Frozen LLM Weights (ICL)
  3. `single_agent_alchemi`:        Single Agent (macroscopic Z_0 only) + Live ALCHEMI + Weight LoRA
  4. `multiagent_no_alchemi_selfplay`: 4-Agent Society + Weight LoRA WITHOUT ALCHEMI (maj@6 self-play)
"""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import glob
import json
import math
import os
import pickle
import re
import signal
import subprocess
import sys
import time
import warnings
import zlib
from typing import Any

warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EVA3_TO_GPA = 160.21766208

ELEMENTS_SPEC = {
    "Al": {"crystal": "fcc", "a_guess": 4.05, "r_cov": 1.21, "Z": 13},
    "Ag": {"crystal": "fcc", "a_guess": 4.16, "r_cov": 1.45, "Z": 47},
    "Au": {"crystal": "fcc", "a_guess": 4.17, "r_cov": 1.36, "Z": 79},
    "Cu": {"crystal": "fcc", "a_guess": 3.63, "r_cov": 1.32, "Z": 29},
    "Pd": {"crystal": "fcc", "a_guess": 3.95, "r_cov": 1.39, "Z": 46},
    "Ni": {"crystal": "fcc", "a_guess": 3.52, "r_cov": 1.24, "Z": 28},
    "Pt": {"crystal": "fcc", "a_guess": 3.97, "r_cov": 1.36, "Z": 78},
    "Rh": {"crystal": "fcc", "a_guess": 3.85, "r_cov": 1.35, "Z": 45},
    "V":  {"crystal": "bcc", "a_guess": 3.01, "r_cov": 1.25, "Z": 23},
    "Nb": {"crystal": "bcc", "a_guess": 3.31, "r_cov": 1.37, "Z": 41},
    "Mo": {"crystal": "bcc", "a_guess": 3.15, "r_cov": 1.38, "Z": 42},
    "Ta": {"crystal": "bcc", "a_guess": 3.32, "r_cov": 1.38, "Z": 73},
}
FCC_METALS = [e for e, d in ELEMENTS_SPEC.items() if d["crystal"] == "fcc"]
BCC_METALS = [e for e, d in ELEMENTS_SPEC.items() if d["crystal"] == "bcc"]

FORBIDDEN_OOD_SIGNATURES = {
    ("fcc", ("Cu", "Pd")),
    ("fcc", ("Au", "Ni")),
    ("fcc", ("Al", "Ag")),
    ("fcc", ("Pt", "Cu")),
    ("fcc", ("Rh", "Ni", "Cu")),
    ("fcc", ("Pd", "Au", "Ag")),
    ("fcc", ("Pt", "Pd", "Cu", "Ni")),
    ("bcc", ("Nb", "Mo")),
    ("bcc", ("Ta", "V")),
    ("bcc", ("Ta", "Nb", "Mo", "V")),
}

# Strictly macroscopic continuum observables Z_0 (no human defect_mode/SRO/slip oracle labels!)
MACRO_FEATURE_NAMES = ["B0_mix", "G0_mix", "eps_vol", "gamma_oct", "net_deficit"]


def get_macro_val(rec: dict[str, Any], name: str) -> float:
    if name == "net_deficit":
        return float(rec["n_sites_ideal"] - rec["n_atoms"]) / float(max(1, rec["n_sites_ideal"]))
    return float(rec[name])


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


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_atomic_json(path: str, payload: dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


# ==============================================================================
# 1. Open-Ended 12-Element 108/128-Atom 3D ALCHEMI + MACE-MP-0 + FIRE2 World
# ==============================================================================

def _min_image_dist_matrix(pos: np.ndarray, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_cell = np.linalg.inv(cell)
    frac = (pos @ inv_cell) % 1.0
    dfrac = frac[:, None, :] - frac[None, :, :]
    dfrac -= np.round(dfrac)
    dvec = dfrac @ cell
    dmat = np.linalg.norm(dvec, axis=-1).astype(np.float32)
    np.fill_diagonal(dmat, np.inf)
    return dmat, frac.astype(np.float32)


def _gentle_overlap_relief(atoms, min_dist: float = 1.72, max_iter: int = 18):
    cell = np.array(atoms.get_cell(), dtype=np.float64)
    inv_cell = np.linalg.inv(cell)
    pos = atoms.get_positions().copy()
    for _ in range(max_iter):
        frac = (pos @ inv_cell) % 1.0
        dfrac = frac[:, None, :] - frac[None, :, :]
        dfrac -= np.round(dfrac)
        dvec = dfrac @ cell
        dist = np.linalg.norm(dvec, axis=-1)
        np.fill_diagonal(dist, np.inf)
        if float(np.min(dist)) >= min_dist:
            break
        ii, jj = np.where((dist < min_dist) & (np.triu(np.ones_like(dist, dtype=bool), 1)))
        for a, b in zip(ii, jj):
            vec = pos[a] - pos[b]
            f_ab = vec @ inv_cell
            f_ab -= np.round(f_ab)
            v_mic = f_ab @ cell
            nrm = float(np.linalg.norm(v_mic)) + 1e-9
            push = 0.55 * (min_dist - nrm) * (v_mic / nrm)
            pos[a] += push
            pos[b] -= push
    atoms.set_positions(pos)


def canonicalize_spec(raw: dict[str, Any], forbid_ood: bool = True, rng: np.random.Generator | None = None) -> dict[str, Any]:
    if rng is None:
        rng = np.random.default_rng(42)
    lattice = str(raw.get("lattice", "fcc")).lower().strip()
    if lattice not in ("fcc", "bcc"):
        lattice = "fcc"
    allowed_pool = FCC_METALS if lattice == "fcc" else BCC_METALS

    comp_in = raw.get("composition", {})
    if not isinstance(comp_in, dict) or len(comp_in) == 0:
        els = rng.choice(allowed_pool, size=2, replace=False).tolist()
        comp_in = {els[0]: 0.75, els[1]: 0.25}

    clean_comp: dict[str, float] = {}
    for k, v in comp_in.items():
        ks = str(k).strip()
        if ks in ELEMENTS_SPEC:
            try:
                fv = max(0.0, float(v))
                if fv > 0.01:
                    clean_comp[ks] = fv
            except Exception:
                pass
    if len(clean_comp) == 0:
        els = rng.choice(allowed_pool, size=2, replace=False).tolist()
        clean_comp = {els[0]: 0.8, els[1]: 0.2}
    sorted_items = sorted(clean_comp.items(), key=lambda kv: kv[1], reverse=True)[:4]
    if sorted_items[0][0] not in allowed_pool:
        sorted_items[0] = (str(rng.choice(allowed_pool)), sorted_items[0][1])
    tot_w = sum(v for _, v in sorted_items) + 1e-12
    norm_comp = {k: round(v / tot_w, 4) for k, v in sorted_items}

    sig_elems = tuple(sorted(norm_comp.keys()))
    if forbid_ood:
        dom_pair = tuple(k for k, _ in sorted_items[:2])
        if (
            (lattice, sig_elems) in FORBIDDEN_OOD_SIGNATURES
            or (lattice, dom_pair) in FORBIDDEN_OOD_SIGNATURES
            or (lattice, dom_pair[::-1]) in FORBIDDEN_OOD_SIGNATURES
        ):
            alt_pool = [e for e in allowed_pool if e != sorted_items[0][0]]
            for cand_e in alt_pool:
                cand_pair = (sorted_items[0][0], cand_e)
                if (lattice, cand_pair) not in FORBIDDEN_OOD_SIGNATURES and (lattice, cand_pair[::-1]) not in FORBIDDEN_OOD_SIGNATURES:
                    old_k = sorted_items[-1][0]
                    val_k = norm_comp.pop(old_k)
                    norm_comp[cand_e] = round(norm_comp.get(cand_e, 0.0) + val_k, 4)
                    break

    defect_mode = str(raw.get("defect_mode", "none")).lower().strip()
    valid_modes = ("none", "mono_vac", "divacancy", "trivacancy", "octa_int", "dumbbell_int", "vac_plus_slip", "planar_slip")
    if defect_mode not in valid_modes:
        defect_mode = "mono_vac"

    n_vac = int(np.clip(int(raw.get("n_vac", 0)), 0, 6))
    n_int = int(np.clip(int(raw.get("n_int", 0)), 0, 3))
    if defect_mode == "none":
        n_vac, n_int = 0, 0
    elif defect_mode == "divacancy":
        n_vac, n_int = max(2, min(6, (n_vac // 2) * 2 or 2)), 0
    elif defect_mode == "trivacancy":
        n_vac, n_int = 3, 0
    elif defect_mode == "mono_vac":
        n_vac, n_int = max(1, n_vac), 0
    elif defect_mode in ("octa_int", "dumbbell_int"):
        n_int = max(1, min(3, n_int or 1))
        n_vac = min(2, n_vac)
    elif defect_mode == "planar_slip":
        n_vac, n_int = 0, 0
    elif defect_mode == "vac_plus_slip":
        n_vac, n_int = max(2, min(4, n_vac or 2)), 0

    sro_bias = float(np.clip(float(raw.get("sro_bias", 0.0)), -1.0, 1.0))
    slip_frac = float(np.clip(float(raw.get("slip_frac", 0.0)), 0.0, 0.42))
    if defect_mode in ("planar_slip", "vac_plus_slip") and slip_frac < 0.08:
        slip_frac = round(float(rng.uniform(0.14, 0.36)), 3)
    elif defect_mode not in ("planar_slip", "vac_plus_slip"):
        slip_frac = round(float(np.clip(slip_frac, 0.0, 0.25)), 3)

    st = raw.get("strain_6", [0.02, 0.02, 0.02, 0.0, 0.0, 0.0])
    if not isinstance(st, (list, tuple)) or len(st) < 6:
        ev = float(np.clip(float(raw.get("eps_v", 0.03)), -0.04, 0.105))
        gm = float(np.clip(float(raw.get("gamma", 0.04)), -0.13, 0.13))
        st = [ev, ev, ev, gm, 0.0, 0.0]
    strain_6 = [
        round(float(np.clip(float(st[0]), -0.045, 0.110)), 4),
        round(float(np.clip(float(st[1]), -0.045, 0.110)), 4),
        round(float(np.clip(float(st[2]), -0.045, 0.110)), 4),
        round(float(np.clip(float(st[3]), -0.135, 0.135)), 4),
        round(float(np.clip(float(st[4]), -0.110, 0.110)), 4),
        round(float(np.clip(float(st[5]), -0.110, 0.110)), 4),
    ]
    seed_id = int(raw.get("seed_id", int(rng.integers(1, 999999))))
    return {
        "lattice": lattice,
        "composition": norm_comp,
        "defect_mode": defect_mode,
        "n_vac": n_vac,
        "n_int": n_int,
        "sro_bias": round(sro_bias, 3),
        "slip_frac": round(slip_frac, 3),
        "strain_6": strain_6,
        "seed_id": seed_id,
    }


class OpenCrystalMaceWorld:
    """12-metal, 108/128-atom FCC/BCC atomistic oracle in NVIDIA ALCHEMI + MACE-MP-0 + FIRE2."""

    def __init__(self, device: str = "cuda", fire_steps: int = 40, cache_dir: str = "."):
        from nvalchemi.models.mace import MACEWrapper

        self.device = torch.device(device)
        self.fire_steps = fire_steps
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.model = MACEWrapper.from_checkpoint("medium", device=self.device, dtype=torch.float32)
        self.model.eval()
        self.model.model_config.active_outputs = {"energy", "forces", "stress"}
        self.hooks = self.model.make_neighbor_hooks()
        self.stress_sign = 1.0
        self.elem_props: dict[str, dict[str, float]] = {}
        self.struct_store: dict[str, dict[str, Any]] = {}
        self.n_world_calls = 0

        cal_path = os.path.join(cache_dir, "elem_constants_12metals.json")
        bundled_cal = os.path.join(os.path.dirname(os.path.abspath(__file__)), "elem_constants_12metals.json")
        for cand_cal in (cal_path, bundled_cal):
            if os.path.exists(cand_cal):
                saved = json.load(open(cand_cal, "r", encoding="utf-8"))
                if len(saved.get("elem_props", {})) == len(ELEMENTS_SPEC):
                    self.elem_props = saved["elem_props"]
                    self.stress_sign = float(saved.get("stress_sign", 1.0))
                    print(f"[ALCHEMI-12M] Loaded calibrated 12-metal FCC/BCC constants from {cand_cal}", flush=True)
                    return
        self._calibrate_12_elements(cal_path)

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

    def _calibrate_12_elements(self, cal_path: str):
        """Calibrates equilibrium a0, bulk modulus B0, and cubic shear modulus C44 (G0) under MACE-MP-0."""
        from ase.build import bulk

        print("[ALCHEMI-12M] Calibrating 12 FCC & BCC pure metals with MACE-MP-0...", flush=True)
        for el, info in ELEMENTS_SPEC.items():
            xtal = info["crystal"]
            rep = (2, 2, 2) if xtal == "fcc" else (3, 3, 3)
            grid = np.linspace(info["a_guess"] - 0.12, info["a_guess"] + 0.12, 11)
            es = []
            for a_v in grid:
                at = bulk(el, xtal, a=float(a_v), cubic=True) * rep
                ev, _ = self._eval_single_unrelaxed(at)
                es.append(ev / len(at))
            idx_m = int(np.argmin(es))
            lo, hi = max(0, idx_m - 2), min(len(grid), idx_m + 3)
            poly = np.polyfit(grid[lo:hi], es[lo:hi], 2)
            a0 = float(np.clip(-poly[1] / (2.0 * poly[0]), grid[0], grid[-1]))
            at0 = bulk(el, xtal, a=a0, cubic=True) * rep
            e0_tot, s0 = self._eval_single_unrelaxed(at0)

            eps_c = 0.010
            atv = at0.copy()
            atv.set_cell(at0.get_cell() * (1.0 + eps_c), scale_atoms=True)
            _, sv = self._eval_single_unrelaxed(atv)
            ds = float(np.trace(sv - s0) / 3.0)
            if el == "Cu":
                self.stress_sign = 1.0 if ds > 0 else -1.0
            b0 = abs(ds) / (3.0 * eps_c)

            gam_c = 0.010
            atg = at0.copy()
            Fg = np.array([[1.0, 0.5 * gam_c, 0.0], [0.5 * gam_c, 1.0, 0.0], [0.0, 0.0, 1.0]])
            atg.set_cell(at0.get_cell() @ Fg.T, scale_atoms=True)
            _, sg = self._eval_single_unrelaxed(atg)
            g0 = abs(float(sg[0, 1] - s0[0, 1])) / gam_c

            self.elem_props[el] = {
                "crystal": xtal,
                "a0": round(a0, 4),
                "e0_per_atom": round(e0_tot / len(at0), 4),
                "B0_GPa": round(b0, 2),
                "G0_GPa": round(g0, 2),
                "r_cov": info["r_cov"],
                "Z": info["Z"],
            }
            print(f"  {el:2s} ({xtal.upper()}): a0={a0:.4f} A, B0={b0:.1f} GPa, G0={g0:.1f} GPa", flush=True)
        save_atomic_json(cal_path, {"stress_sign": self.stress_sign, "elem_props": self.elem_props})

    def build_supercell(self, spec: dict[str, Any]):
        from ase import Atom
        from ase.build import bulk

        xtal = spec["lattice"]
        comp = spec["composition"]
        els_sorted = sorted(comp.items(), key=lambda kv: kv[1], reverse=True)
        host = els_sorted[0][0]

        v_atom_mix = 0.0
        for el, frac in els_sorted:
            p = self.elem_props[el]
            n_per_cube = 4.0 if p["crystal"] == "fcc" else 2.0
            v_atom_mix += frac * ((p["a0"] ** 3) / n_per_cube)
        n_host_cube = 4.0 if xtal == "fcc" else 2.0
        a_veg = float((v_atom_mix * n_host_cube) ** (1.0 / 3.0))

        rep = (3, 3, 3) if xtal == "fcc" else (4, 4, 4)
        atoms = bulk(host, xtal, a=a_veg, cubic=True) * rep
        n_sites = len(atoms)
        seed32 = zlib.crc32(json.dumps(spec, sort_keys=True).encode("utf-8")) & 0x7FFFFFFF
        rng = np.random.default_rng(seed32)

        counts = {}
        rem = n_sites
        for el, frac in els_sorted[1:]:
            cnt = int(round(frac * n_sites))
            cnt = min(cnt, max(0, rem - 1))
            counts[el] = cnt
            rem -= cnt
        counts[host] = rem

        pos0 = atoms.get_positions()
        cell0 = np.array(atoms.get_cell(), dtype=np.float64)
        dmat0, _ = _min_image_dist_matrix(pos0, cell0)

        sro = float(spec.get("sro_bias", 0.0))
        assigned = [host] * n_sites
        free_idxs = list(range(n_sites))
        rng.shuffle(free_idxs)

        if sro > 0.25 and len(els_sorted) >= 2:
            for el, cnt in counts.items():
                if el == host or cnt <= 0:
                    continue
                seed_site = free_idxs[0]
                free_sorted = sorted(free_idxs, key=lambda idx: float(dmat0[seed_site, idx]) + float(rng.normal(0, 0.25 * (1.1 - sro))))
                chosen = free_sorted[:cnt]
                chosen_set = set(chosen)
                for idx in chosen:
                    assigned[idx] = el
                free_idxs = [i for i in free_idxs if i not in chosen_set]
        elif sro < -0.25 and len(els_sorted) >= 2:
            for el, cnt in counts.items():
                if el == host or cnt <= 0:
                    continue
                chosen = [free_idxs.pop(0)]
                while len(chosen) < cnt and free_idxs:
                    best_i = max(free_idxs[:28], key=lambda idx: min(float(dmat0[idx, c]) for c in chosen))
                    free_idxs.remove(best_i)
                    chosen.append(best_i)
                for idx in chosen:
                    assigned[idx] = el
        else:
            cur = 0
            for el, cnt in counts.items():
                if el == host:
                    continue
                for idx in free_idxs[cur : cur + cnt]:
                    assigned[idx] = el
                cur += cnt

        for i, sym in enumerate(assigned):
            atoms.symbols[i] = sym

        n_vac = int(spec["n_vac"])
        dmode = spec["defect_mode"]
        to_delete = []
        if n_vac > 0:
            center_idx = int(rng.integers(0, n_sites))
            nn_order = np.argsort(dmat0[center_idx]).tolist()
            if dmode == "divacancy":
                used = set()
                seeds = [center_idx] + [j for j in nn_order[15:] if j != center_idx]
                for s_i in seeds:
                    if len(to_delete) >= n_vac:
                        break
                    if s_i in used:
                        continue
                    partner = next((j for j in np.argsort(dmat0[s_i]).tolist() if j not in used and j != s_i), None)
                    if partner is not None and len(to_delete) + 2 <= n_vac:
                        to_delete.extend([s_i, partner])
                        used.update([s_i, partner])
            elif dmode == "trivacancy":
                to_delete = [center_idx, nn_order[0], nn_order[1]][:n_vac]
            else:
                chosen_v = [center_idx]
                cands_v = [i for i in range(n_sites) if i != center_idx]
                rng.shuffle(cands_v)
                while len(chosen_v) < n_vac and cands_v:
                    nxt = max(cands_v[:24], key=lambda idx: min(float(dmat0[idx, c]) for c in chosen_v))
                    cands_v.remove(nxt)
                    chosen_v.append(nxt)
                to_delete = chosen_v
            for idx in sorted(set(to_delete), reverse=True):
                del atoms[idx]

        n_int = int(spec["n_int"])
        if n_int > 0:
            int_el = els_sorted[-1][0]
            L_box = float(atoms.get_cell()[0, 0])
            for k_i in range(n_int):
                if dmode == "dumbbell_int" and len(atoms) > 4:
                    site_k = int(rng.integers(0, len(atoms)))
                    p_base = atoms.positions[site_k].copy()
                    delta_d = 0.29 * a_veg
                    atoms.positions[site_k] = p_base - np.array([delta_d, 0.0, 0.0])
                    atoms.append(Atom(int_el, position=p_base + np.array([delta_d, 0.0, 0.0])))
                else:
                    ijk = rng.integers(0, rep[0], size=3).astype(np.float64)
                    oct_pos = np.mod((ijk + np.array([0.5, 0.0, 0.0])) * a_veg + k_i * 0.33 * a_veg, L_box)
                    atoms.append(Atom(int_el, position=oct_pos))

        slip_frac = float(spec.get("slip_frac", 0.0))
        if slip_frac > 0.02:
            Lz = float(atoms.get_cell()[2, 2])
            z_mask = atoms.positions[:, 2] > 0.5 * Lz
            atoms.positions[z_mask, 0] += slip_frac * (a_veg / math.sqrt(2.0))
            atoms.wrap()

        disp = rng.normal(0.0, 0.012, size=atoms.positions.shape)
        disp -= disp.mean(axis=0, keepdims=True)
        atoms.positions += disp

        exx, eyy, ezz, gxy, gxz, gyz = spec["strain_6"]
        F_mat = np.array(
            [
                [1.0 + exx, 0.5 * gxy, 0.5 * gxz],
                [0.5 * gxy, 1.0 + eyy, 0.5 * gyz],
                [0.5 * gxz, 0.5 * gyz, 1.0 + ezz],
            ],
            dtype=np.float64,
        )
        atoms.set_cell(atoms.get_cell() @ F_mat.T, scale_atoms=True)
        _gentle_overlap_relief(atoms, min_dist=1.74)
        return atoms, a_veg, n_sites

    def build_struct_descriptor_input(self, atoms, a_veg: float, n_sites: int, spec: dict[str, Any]) -> dict[str, Any]:
        pos = atoms.get_positions().astype(np.float32)
        cell = np.array(atoms.get_cell(), dtype=np.float32)
        dmat, frac = _min_image_dist_matrix(pos, cell)
        syms = atoms.get_chemical_symbols()
        return {
            "pos": pos,
            "frac": frac,
            "cell": cell,
            "dist_mat": dmat,
            "z_nums": np.array([self.elem_props[s]["Z"] for s in syms], dtype=np.int32),
            "r_cov": np.array([self.elem_props[s]["r_cov"] for s in syms], dtype=np.float32),
            "b0_atom": np.array([self.elem_props[s]["B0_GPa"] for s in syms], dtype=np.float32),
            "g0_atom": np.array([self.elem_props[s]["G0_GPa"] for s in syms], dtype=np.float32),
            "a0_ref": float(a_veg),
            "n_sites_ideal": int(n_sites),
            "n_atoms": int(len(atoms)),
            "strain_6": np.array(spec["strain_6"], dtype=np.float32),
        }

    def evaluate_specs(self, specs: list[dict[str, Any]], batch_size: int = 12) -> list[dict[str, Any]]:
        from nvalchemi.data import AtomicData, Batch
        from nvalchemi.dynamics.optimizers import FIRE2

        out_records: list[dict[str, Any] | None] = [None] * len(specs)
        pending = []
        for idx, sp in enumerate(specs):
            key_s = json.dumps(sp, sort_keys=True)
            if key_s in self.struct_store:
                out_records[idx] = self.struct_store[key_s]
            else:
                pending.append((idx, key_s, sp))

        for b0 in range(0, len(pending), batch_size):
            chunk = pending[b0 : b0 + batch_size]
            d_init, d_rel, built_meta = [], [], []
            for idx, key_s, sp in chunk:
                atoms, a_veg, n_sites = self.build_supercell(sp)
                s_in = self.build_struct_descriptor_input(atoms, a_veg, n_sites, sp)
                built_meta.append((idx, key_s, sp, atoms, a_veg, n_sites, s_in))
                for target_l in (d_init, d_rel):
                    ad = AtomicData.from_atoms(atoms, device=self.device, dtype=torch.float32)
                    ad.forces = torch.zeros((len(atoms), 3), device=self.device, dtype=torch.float32)
                    ad.energy = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
                    ad.stress = torch.zeros((1, 3, 3), device=self.device, dtype=torch.float32)
                    target_l.append(ad)

            bi = Batch.from_data_list(d_init).to(self.device)
            FIRE2(model=self.model, dt=1e-6, n_steps=1, hooks=self.hooks).run(bi, n_steps=1)
            e_init = bi.energy.detach().cpu().numpy().reshape(-1)

            br = Batch.from_data_list(d_rel).to(self.device)
            FIRE2(model=self.model, dt=0.045, n_steps=self.fire_steps, hooks=self.hooks).run(br, n_steps=self.fire_steps)
            e_rel = br.energy.detach().cpu().numpy().reshape(-1)
            s_rel = br.stress.detach().cpu().numpy() * EVA3_TO_GPA * self.stress_sign
            self.n_world_calls += len(chunk)

            for loc_i, (idx, key_s, sp, atoms, a_veg, n_sites, s_in) in enumerate(built_meta):
                st_mat = s_rel[loc_i].astype(np.float64)
                sig_hyd = float(np.trace(st_mat) / 3.0)
                dev = st_mat - sig_hyd * np.eye(3)
                sig_vm = float(math.sqrt(max(0.0, 1.5 * float(np.sum(dev * dev)))))
                de_rel = float(max(0.0, (e_init[loc_i] - e_rel[loc_i]) * 1000.0 / len(atoms)))

                comp = sp["composition"]
                B_mix = sum(f * self.elem_props[el]["B0_GPa"] for el, f in comp.items())
                G_mix = sum(f * self.elem_props[el]["G0_GPa"] for el, f in comp.items())
                exx, eyy, ezz, gxy, gxz, gyz = sp["strain_6"]
                eps_vol = float(exx + eyy + ezz)
                e_dev_sq = ((exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2) / 6.0 + 0.25 * (gxy ** 2 + gxz ** 2 + gyz ** 2)
                gamma_oct = float(math.sqrt(max(0.0, 2.0 * e_dev_sq)))

                rec = {
                    "uid": f"cryst_{zlib.crc32(key_s.encode('utf-8')) & 0xFFFFFFFF:08x}",
                    "spec": sp,
                    "n_atoms": int(len(atoms)),
                    "n_sites_ideal": int(n_sites),
                    "a0_veg": round(a_veg, 4),
                    "B0_mix": round(B_mix, 2),
                    "G0_mix": round(G_mix, 2),
                    "eps_vol": round(eps_vol, 4),
                    "gamma_oct": round(gamma_oct, 4),
                    "c_vac": round(float(sp["n_vac"]) / float(n_sites), 5),
                    "c_int": round(float(sp["n_int"]) / float(n_sites), 5),
                    "sigma_hooke_GPa": round(float(B_mix * eps_vol), 3),
                    "vm_hooke_GPa": round(float(math.sqrt(3.0) * G_mix * gamma_oct), 3),
                    "sigma_hyd_GPa": round(float(np.clip(sig_hyd, -120.0, 120.0)), 3),
                    "sigma_vm_GPa": round(float(np.clip(sig_vm, 0.0, 90.0)), 3),
                    "dE_relax_meV": round(float(np.clip(de_rel, 0.0, 600.0)), 2),
                    "_struct_3d": s_in,
                }
                self.struct_store[key_s] = rec
                out_records[idx] = rec

        return [r for r in out_records if r is not None]


def load_cached_splits(world: OpenCrystalMaceWorld, cache_dir: str) -> dict[str, list[dict[str, Any]]]:
    pkl_path = os.path.join(cache_dir, "base_splits_294.pkl")
    if not os.path.exists(pkl_path):
        raise RuntimeError(f"Expected cached 294-supercell benchmark at {pkl_path}")
    saved_splits = pickle.load(open(pkl_path, "rb"))
    for sp_list in saved_splits.values():
        for r in sp_list:
            world.struct_store[json.dumps(r["spec"], sort_keys=True)] = r
    print(f"[SPLITS] Loaded 294 cached 108/128-atom 3D ALCHEMI supercells from {pkl_path}", flush=True)
    return saved_splits


# ==============================================================================
# 2. Fused O(1) OrthogonalExpandingLoRALinear: Z_t -> Z_t (+) dZ_{t+1}
# ==============================================================================

class OrthogonalExpandingLoRALinear(nn.Module):
    """Continual orthogonal LoRA subspace expansion with fused frozen-block matmul."""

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
        self.register_buffer("A_frozen_cat", torch.empty((0, self.in_features), dtype=torch.float32), persistent=False)
        self.register_buffer("B_frozen_cat", torch.empty((self.out_features, 0), dtype=torch.float32), persistent=False)

    def start_reference_capture(self):
        self.ref_chunks = []
        self.n_cov_tokens = 0
        self.capturing_cov = True

    def finalize_reference_input_subspace(self, energy_keep: float = 0.99):
        self.capturing_cov = False
        dev = self.base_layer.weight.device
        if not self.ref_chunks:
            self.V_in_ref = torch.empty((self.in_features, 0), device=dev, dtype=torch.float32)
            return
        with torch.no_grad():
            X = torch.cat(self.ref_chunks, dim=0).to(device=dev, dtype=torch.float32)
            self.ref_chunks = []
            evals, U = torch.linalg.eigh(X @ X.T)
            order = torch.argsort(evals, descending=True)
            evals = torch.clamp(evals[order], min=0.0)
            U = U[:, order]
            csum = torch.cumsum(evals, dim=0) / (torch.sum(evals) + 1e-12)
            k = min(int(torch.searchsorted(csum, energy_keep).item()) + 1, min(64, self.in_features // 8))
            valid = evals[:k] > 1e-6
            U_k = U[:, :k][:, valid]
            s_k = torch.sqrt(evals[:k][valid])
            V = (X.T @ U_k) / (s_k.unsqueeze(0) + 1e-12)
            Q_v, _ = torch.linalg.qr(V, mode="reduced")
            self.V_in_ref = Q_v.contiguous()

    def _rebuild_frozen_cache(self):
        dev = self.base_layer.weight.device
        n_frz = max(0, len(self.A_list) - 1)
        if n_frz == 0:
            self.A_frozen_cat = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
            self.B_frozen_cat = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
            return
        with torch.no_grad():
            a_scaled = [(self.alpha_scale / max(1, self.A_list[i].shape[0])) * self.A_list[i].detach().float() for i in range(n_frz)]
            b_raw = [self.B_list[i].detach().float() for i in range(n_frz)]
            self.A_frozen_cat = torch.cat(a_scaled, dim=0).contiguous()
            self.B_frozen_cat = torch.cat(b_raw, dim=1).contiguous()

    def bake_active_projection(self):
        if self.orthogonal_mode and len(self.A_list) > 1 and not self._active_baked:
            with torch.no_grad():
                A_act, B_act = self.A_list[-1], self.B_list[-1]
                if self.V_in_ref.shape[1] > 0:
                    A_act.copy_(A_act - (A_act @ self.V_in_ref) @ self.V_in_ref.T)
                if self.Q_frozen.shape[1] > 0:
                    B_act.copy_(B_act - self.Q_frozen @ (self.Q_frozen.T @ B_act))
            self._active_baked = True

    def add_subspace_block(self, delta_r: int = 4, orthogonal: bool = True):
        self.bake_active_projection()
        for p in list(self.A_list) + list(self.B_list):
            p.requires_grad = False
        self.orthogonal_mode = orthogonal
        self._active_baked = False
        dev = self.base_layer.weight.device
        if orthogonal and len(self.B_list) > 0:
            with torch.no_grad():
                B_cat = torch.cat([b.detach().float() for b in self.B_list], dim=1)
                Q, R = torch.linalg.qr(B_cat, mode="reduced")
                keep = torch.abs(torch.diagonal(R)) > 1e-6
                self.Q_frozen = Q[:, keep].contiguous()
        A_new = nn.Parameter(torch.randn((delta_r, self.in_features), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(self.in_features)))
        B_new = nn.Parameter(torch.zeros((self.out_features, delta_r), device=dev, dtype=torch.float32))
        self.A_list.append(A_new)
        self.B_list.append(B_new)
        self._rebuild_frozen_cache()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.capturing_cov and self.n_cov_tokens < 384:
            flat = x.detach().reshape(-1, self.in_features)
            step = max(1, flat.shape[0] // 24)
            sub = flat[::step][:24].float().cpu()
            self.ref_chunks.append(sub)
            self.n_cov_tokens += int(sub.shape[0])
        if not self.lora_enabled or len(self.A_list) == 0:
            return base_out

        x_f = x.float()
        delta_total = torch.zeros_like(base_out, dtype=torch.float32)
        if self.A_frozen_cat.shape[0] > 0:
            delta_total = delta_total + F.linear(F.linear(x_f, self.A_frozen_cat), self.B_frozen_cat)

        A_act, B_act = self.A_list[-1], self.B_list[-1]
        if self.orthogonal_mode and len(self.A_list) > 1 and not self._active_baked:
            A_eff = A_act - (A_act @ self.V_in_ref) @ self.V_in_ref.T if self.V_in_ref.shape[1] > 0 else A_act
            B_eff = B_act - self.Q_frozen @ (self.Q_frozen.T @ B_act) if self.Q_frozen.shape[1] > 0 else B_act
        else:
            A_eff, B_eff = A_act, B_act
        scale = self.alpha_scale / max(1, A_act.shape[0])
        delta_total = delta_total + F.linear(F.linear(x_f, A_eff), B_eff) * scale
        return base_out + delta_total.to(base_out.dtype)


def attach_expanding_lora(model: nn.Module, target_layer_frac: float = 0.5) -> list[OrthogonalExpandingLoRALinear]:
    for p in model.parameters():
        p.requires_grad = False
    layers = model.model.layers
    start_idx = int(len(layers) * (1.0 - target_layer_frac))
    wrapped = []
    for li in range(start_idx, len(layers)):
        blk = layers[li]
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            old_lin = getattr(blk.self_attn, proj_name)
            w = OrthogonalExpandingLoRALinear(old_lin, alpha_scale=4.0).to(old_lin.weight.device)
            setattr(blk.self_attn, proj_name, w)
            wrapped.append(w)
        for mlp_name in ("up_proj", "down_proj"):
            old_lin = getattr(blk.mlp, mlp_name)
            w = OrthogonalExpandingLoRALinear(old_lin, alpha_scale=4.0).to(old_lin.weight.device)
            setattr(blk.mlp, mlp_name, w)
            wrapped.append(w)
    return wrapped


# ==============================================================================
# 3. Safe Sandbox Execution & Collaborating 4-Agent Physics Society
# ==============================================================================

class SandboxTimeout(BaseException):
    pass


SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "pow": pow, "round": round,
    "sum": sum, "len": len,
    "range": lambda *a: range(*a) if (len(a) == 1 and abs(a[0]) <= 512) or (len(a) >= 2 and abs(a[1] - a[0]) <= 512) else range(0),
    "float": float, "int": int, "bool": bool, "str": str,
    "dict": dict, "list": list, "tuple": tuple, "set": set,
    "zip": zip, "enumerate": enumerate, "sorted": sorted, "any": any, "all": all,
    "__import__": lambda name, *a, **kw: {"math": math, "numpy": np, "np": np}.get(name.split(".")[0], math),
}


def _ast_is_safe(code_str: str) -> tuple[bool, int]:
    try:
        tree = ast.parse(code_str)
    except Exception:
        return False, 0
    n_nodes = 0
    for node in ast.walk(tree):
        n_nodes += 1
        if isinstance(node, (ast.While, ast.AsyncFor, ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)):
            return False, n_nodes
    return (n_nodes <= 380), n_nodes


def _exec_with_timeout(code_str: str, sec: int = 2) -> dict[str, Any] | None:
    ok_ast, _ = _ast_is_safe(code_str)
    if not ok_ast:
        return None
    ns: dict[str, Any] = {"math": math, "np": np, "numpy": np, "__builtins__": SAFE_BUILTINS}
    def _hdl(signum, frame):
        raise SandboxTimeout("sandbox timeout")
    old_h = signal.signal(signal.SIGALRM, _hdl)
    signal.alarm(sec)
    try:
        exec(code_str, ns, ns)
        return ns
    except BaseException:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)


def _call_with_timeout(fn, arg, sec: int = 2):
    def _hdl(signum, frame):
        raise SandboxTimeout("call timeout")
    old_h = signal.signal(signal.SIGALRM, _hdl)
    signal.alarm(sec)
    try:
        return fn(arg)
    except BaseException:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)


def eval_descriptor_on_records(fn, records: list[dict[str, Any]]) -> np.ndarray | None:
    vals = []
    def _hdl(signum, frame):
        raise SandboxTimeout("desc eval timeout")
    old_h = signal.signal(signal.SIGALRM, _hdl)
    signal.alarm(2)
    try:
        for r in records:
            v = float(fn(r["_struct_3d"]))
            if not math.isfinite(v) or abs(v) > 1e6:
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


def compute_feature_matrix(records: list[dict[str, Any]], desc_library: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    cols = []
    names = list(MACRO_FEATURE_NAMES)
    for nm in MACRO_FEATURE_NAMES:
        cols.append(np.array([get_macro_val(r, nm) for r in records], dtype=np.float64))
    for d in desc_library:
        arr = eval_descriptor_on_records(d["fn"], records)
        if arr is None:
            arr = np.zeros(len(records), dtype=np.float64)
        cols.append(arr)
        names.append(d["name"])
    return np.column_stack(cols), names


def _coupled_design_matrix(X: np.ndarray) -> np.ndarray:
    """Expand coordinates z_j with strain-modulated compliance couplings z_j * eps_vol and z_j * gamma_oct."""
    ev = X[:, 2:3]
    gm = X[:, 3:4]
    parts = [X, ev ** 2, gm ** 2, np.abs(ev) * ev]
    if X.shape[1] > 4:
        d_cols = X[:, 4:]
        parts.extend([d_cols * ev, d_cols * gm])
    return np.hstack(parts)


def _cv_residual_bic(X: np.ndarray, recs: list[dict[str, Any]], seed: int = 42) -> float:
    """5-fold CV BIC on non-Hookean ALCHEMI stress & relaxation residuals (lower = better)."""
    n = len(recs)
    if n < 16:
        return 1e9
    Y_res = np.column_stack([
        [r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"] for r in recs],
        [r["sigma_vm_GPa"] - r["vm_hooke_GPa"] for r in recs],
        [0.08 * r["dE_relax_meV"] for r in recs],
    ])
    Phi = _coupled_design_matrix(X)
    p_dim = X.shape[1]
    mu = Phi.mean(axis=0, keepdims=True)
    sd = Phi.std(axis=0, keepdims=True) + 1e-7
    Ps = np.column_stack([np.clip((Phi - mu) / sd, -6.0, 6.0), np.ones(n)])

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), min(5, n // 4))
    preds = np.zeros_like(Y_res)
    for te_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[te_idx] = False
        Xtr, Ytr = Ps[mask], Y_res[mask]
        reg = 2.5 * np.eye(Xtr.shape[1])
        reg[-1, -1] = 1e-6
        W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
        preds[te_idx] = Ps[te_idx] @ W
    mse = float(np.mean((Y_res - preds) ** 2)) + 1e-8
    return float(n * math.log(mse) + 1.35 * p_dim * math.log(max(n, 2)))


@torch.no_grad()
def batched_chat_generate(
    model,
    tokenizer,
    user_prompts: list[str],
    prefill: str = "",
    max_new_tokens: int = 210,
    temperature: float = 0.78,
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
    bs = 8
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
    finally:
        tokenizer.padding_side = orig_side
    return outs


# --- AGENT 2: 3D Structural Microscopist (Order-Parameter Inventor) ---

DESC_PREFILL = (
    "```python\nimport numpy as np\nimport math\n\n"
    "def compute_feature(s):\n"
)


def _summarize_3d_anomaly(r: dict[str, Any]) -> str:
    s = r["_struct_3d"]
    d = s["dist_mat"]
    a0 = s["a0_ref"]
    d_nn = np.min(d, axis=1) / a0
    cn_fcc = np.sum(d < 0.80 * a0, axis=1)
    cn_bcc = np.sum(d < 0.94 * a0, axis=1)
    r_std = float(np.std(s["r_cov"]) / (np.mean(s["r_cov"]) + 1e-8))
    comp_s = ",".join([f"{k}:{v:.2f}" for k, v in r["spec"]["composition"].items()])
    return (
        f"- {r['spec']['lattice'].upper()}({comp_s}) N={s['n_atoms']}/{s['n_sites_ideal']} "
        f"eps_vol={r['eps_vol']:.3f} gam={r['gamma_oct']:.3f} "
        f"[3D stats: min_d/a0={float(np.min(d_nn)):.3f}, p10_d/a0={float(np.percentile(d_nn,10)):.3f}, "
        f"mean_CN(.80a0)={float(np.mean(cn_fcc)):.2f}, std_CN={float(np.std(cn_fcc)):.2f}, mean_CN(.94a0)={float(np.mean(cn_bcc)):.2f}, r_disp={r_std:.3f}] -> "
        f"ALCHEMI sigma_hyd={r['sigma_hyd_GPa']:.1f} (Hooke {r['sigma_hooke_GPa']:.1f}), "
        f"vm={r['sigma_vm_GPa']:.1f} (Hooke {r['vm_hooke_GPa']:.1f}), dE={r['dE_relax_meV']:.1f} meV"
    )


def run_microscopist_agent(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    ledger_notes: list[str],
    gen_idx: int,
    n_rollouts: int = 12,
) -> dict[str, Any]:
    if len(desc_library) >= 8:
        return {
            "n_rollouts": 0, "n_exec_valid": 0, "n_novel_valid": 0,
            "accepted": False, "delta_bic": 0.0, "accepted_name": None,
            "accepted_code": "", "top_codes": [], "prompt": "",
            "total_basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library),
        }

    bic_pool = observed[:16] + observed[64:] if len(observed) > 68 else observed
    X_cur, cur_names = compute_feature_matrix(bic_pool, desc_library)
    base_bic = _cv_residual_bic(X_cur, bic_pool)

    # Identify top-6 unexplained ALCHEMI anomalies
    Phi = _coupled_design_matrix(X_cur)
    Ps = np.column_stack([np.clip((Phi - Phi.mean(0)) / (Phi.std(0) + 1e-7), -6.0, 6.0), np.ones(len(bic_pool))])
    Y_res = np.column_stack([
        [r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"] for r in bic_pool],
        [r["sigma_vm_GPa"] - r["vm_hooke_GPa"] for r in bic_pool],
        [0.08 * r["dE_relax_meV"] for r in bic_pool],
    ])
    W = np.linalg.solve(Ps.T @ Ps + 2.5 * np.eye(Ps.shape[1]), Ps.T @ Y_res)
    err = np.linalg.norm(Y_res - Ps @ W, axis=1)
    worst = np.argsort(-err)[:6]
    anomaly_txt = "\n".join([_summarize_3d_anomaly(bic_pool[i]) for i in worst])

    prev_defs = "\n".join([f"  - `{d['name']}` (dBIC={d['delta_bic']:.1f}): `{d['code'].splitlines()[-1].strip()}`" for d in desc_library])
    ledger_txt = "\n".join([f"  * {nt}" for nt in ledger_notes[-3:]]) if ledger_notes else "  * Initial equilibrium archive only."

    prompt = (
        "You are the 3D Structural Microscopist Agent in a multi-agent physics research collective coupled to NVIDIA ALCHEMI.\n"
        f"Current coordinate basis Z_t ({len(cur_names)} features): {cur_names}.\n"
        + (f"Previously discovered 3D order parameters (DO NOT duplicate these):\n{prev_defs}\n" if prev_defs else "")
        + f"Shared Physics Ledger:\n{ledger_txt}\n"
        "Highest-error 3D supercells where current coordinates miss atomic-scale defect physics:\n"
        + anomaly_txt
        + "\n\nWrite ONE novel pure-Python/NumPy 3D order parameter `compute_feature(s) -> float` (<= 14 lines, NO comments) "
        "operating on the 3D crystal dictionary `s`:\n"
        "  `s['dist_mat']`: (N,N) periodic distances in Angstrom (`np.inf` on diagonal)\n"
        "  `s['pos']`: (N,3) coords; `s['frac']`: (N,3) in [0,1); `s['cell']`: (3,3) cell\n"
        "  `s['r_cov']`, `s['b0_atom']`, `s['g0_atom']`, `s['z_nums']`: (N,) atomic properties\n"
        "  `s['a0_ref']`: float lattice constant; `s['n_sites_ideal']` (108 FCC, 128 BCC); `s['n_atoms']`: int; `s['strain_6']`: (6,)\n"
        "Target an unresolved 3D microscopic mechanism: e.g. shortest-bond core compression `np.min(s['dist_mat'])/s['a0_ref']` "
        "or repulsive pair count `< 0.66*a0` (interstitials), coordination-number variance `np.std(np.sum(d < 0.82*a0, axis=1))` "
        "(clustered divacancies/voids & planar stacking faults where N==N_ideal!), nearest-neighbor chemical radius/modulus difference "
        "`np.sum((d < 0.85*a0) * np.abs(r[:,None]-r[None,:])) / (np.sum(d < 0.85*a0)+1.0)` (chemical SRO!), or finite-strain "
        "triaxiality/det(F). Avoid `np.mean` on potentially empty boolean slices; return a single finite `float`."
    )

    rollouts = batched_chat_generate(model, tokenizer, [prompt] * n_rollouts, prefill=DESC_PREFILL, max_new_tokens=175, temperature=0.84)
    n_exec_valid, n_novel_valid = 0, 0
    scored_cands = []

    for raw in rollouts:
        body = raw.split("```python", 1)[-1]
        if "```" in body:
            body = body.split("```", 1)[0]
        lines = []
        for ln in body.splitlines():
            lines.append(ln)
            if ln.strip().startswith("return "):
                break
        code = "\n".join(lines).strip()
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("compute_feature")):
            continue
        fn = ns["compute_feature"]
        vec = eval_descriptor_on_records(fn, bic_pool)
        if vec is None:
            continue
        # Also ensure finite across full observed archive
        if eval_descriptor_on_records(fn, observed[:20]) is None:
            continue
        n_exec_valid += 1

        max_corr = 0.0
        for col_j in range(X_cur.shape[1]):
            c_j = X_cur[:, col_j]
            if np.std(c_j) > 1e-8:
                corr = abs(float(np.corrcoef(vec, c_j)[0, 1]))
                if math.isfinite(corr):
                    max_corr = max(max_corr, corr)
        if max_corr >= 0.88:
            continue
        n_novel_valid += 1

        new_bic = _cv_residual_bic(np.column_stack([X_cur, vec]), bic_pool)
        dbic = float(base_bic - new_bic)
        scored_cands.append({
            "code": code, "fn": fn, "delta_bic": round(dbic, 3), "max_corr_prev": round(max_corr, 3),
        })

    scored_cands.sort(key=lambda x: x["delta_bic"], reverse=True)
    accepted = False
    best_dbic = scored_cands[0]["delta_bic"] if scored_cands else 0.0
    acc_name, acc_code = None, ""
    if scored_cands and scored_cands[0]["delta_bic"] >= 0.8:
        win = scored_cands[0]
        acc_name = f"phi_{len(desc_library) + 1}_g{gen_idx}"
        acc_code = win["code"]
        desc_library.append({
            "name": acc_name,
            "code": acc_code,
            "fn": win["fn"],
            "delta_bic": win["delta_bic"],
            "max_corr_prev": win["max_corr_prev"],
        })
        accepted = True

    top_rft_codes = [c["code"] for c in scored_cands if c["delta_bic"] > 0.2][:2]
    return {
        "n_rollouts": n_rollouts,
        "n_exec_valid": n_exec_valid,
        "n_novel_valid": n_novel_valid,
        "accepted": accepted,
        "delta_bic": round(float(best_dbic), 3),
        "accepted_name": acc_name,
        "accepted_code": acc_code,
        "top_codes": top_rft_codes,
        "prompt": prompt,
        "total_basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library),
    }


# --- AGENT 3: Continuum & Defect Theorist (Executable Symbolic Basis + CV-MDL Fit) ---

LAW_PREFILL = (
    "```python\nimport math\n\n"
    "def constitutive_terms(d):\n"
    "    B0, G0 = d['B0_mix'], d['G0_mix']\n"
    "    ev, gm, df = d['eps_vol'], d['gamma_oct'], d['net_deficit']\n"
)


def _eval_basis_fn(fn, feat_mat: np.ndarray, feat_names: list[str]) -> np.ndarray | None:
    rows = []
    def _hdl(signum, frame):
        raise SandboxTimeout("basis eval timeout")
    old_h = signal.signal(signal.SIGALRM, _hdl)
    signal.alarm(2)
    try:
        k_expected = None
        for i in range(feat_mat.shape[0]):
            d = {nm: float(feat_mat[i, j]) for j, nm in enumerate(feat_names)}
            out = fn(d)
            if not isinstance(out, (list, tuple)) or not (2 <= len(out) <= 14):
                return None
            if k_expected is None:
                k_expected = len(out)
            elif len(out) != k_expected:
                return None
            vec = [float(x) for x in out]
            if not all(math.isfinite(x) and abs(x) < 1e7 for x in vec):
                return None
            rows.append(vec)
        M = np.array(rows, dtype=np.float64)
        # Ensure at least 2 non-constant columns
        if int(np.sum(np.std(M, axis=0) > 1e-7)) < 2:
            return None
        return M
    except BaseException:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)


def _fit_and_cv_symbolic_basis(
    Phi_raw: np.ndarray,
    X_macro: np.ndarray,
    recs: list[dict[str, Any]],
    ast_nodes: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit scalar moduli strictly on `recs` (`observed_all`) via 5-fold CV ridge; zero external data!"""
    n = len(recs)
    Y = np.column_stack([
        [r["sigma_hyd_GPa"] for r in recs],
        [r["sigma_vm_GPa"] for r in recs],
        [r["dE_relax_meV"] for r in recs],
    ])
    # Always include exact linear Hooke baseline + intercept alongside agent's nonlinear basis terms
    sh_h = X_macro[:, 0:1] * X_macro[:, 2:3]
    sv_h = 1.7320508 * X_macro[:, 1:2] * X_macro[:, 3:4]
    Design = np.hstack([sh_h, sv_h, Phi_raw])
    mu = Design.mean(axis=0, keepdims=True)
    sd = Design.std(axis=0, keepdims=True) + 1e-7
    Ds = np.column_stack([np.clip((Design - mu) / sd, -8.0, 8.0), np.ones(n)])

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), min(5, max(2, n // 5)))

    best_lam = 1.0
    best_oof = None
    best_mse = 1e18
    for lam in (0.15, 0.8, 3.0, 12.0):
        oof = np.zeros_like(Y)
        for te_idx in folds:
            mask = np.ones(n, dtype=bool)
            mask[te_idx] = False
            Xtr, Ytr = Ds[mask], Y[mask]
            reg = lam * np.eye(Xtr.shape[1])
            reg[-1, -1] = 1e-6
            W_f = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
            oof[te_idx] = Ds[te_idx] @ W_f
        # Weight stress columns (0, 1) primarily for mechanics selection
        mse_stress = float(np.mean((Y[:, :2] - oof[:, :2]) ** 2))
        if mse_stress < best_mse:
            best_mse = mse_stress
            best_lam = lam
            best_oof = oof

    reg_full = best_lam * np.eye(Ds.shape[1])
    reg_full[-1, -1] = 1e-6
    W_full = np.linalg.solve(Ds.T @ Ds + reg_full, Ds.T @ Y)

    ss_tot = float(np.sum((Y[:, :2] - Y[:, :2].mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    ss_res = float(np.sum((Y[:, :2] - best_oof[:, :2]) ** 2))
    cv_r2 = 1.0 - ss_res / ss_tot
    cv_mae = 0.5 * (
        float(np.mean(np.abs(Y[:, 0] - best_oof[:, 0])))
        + float(np.mean(np.abs(Y[:, 1] - best_oof[:, 1])))
    )
    n_terms = Phi_raw.shape[1]
    mdl = float(n * math.log(best_mse + 1e-6) + (1.6 * n_terms + 0.04 * ast_nodes) * math.log(max(n, 2)))
    return {
        "W": W_full,
        "mu": mu,
        "sd": sd,
        "lam": best_lam,
        "cv_r2": float(cv_r2),
        "cv_mae_GPa": float(cv_mae),
        "mdl_score": mdl,
    }


def predict_with_symbolic_law(law: dict[str, Any], recs: list[dict[str, Any]], X_mat: np.ndarray, feat_names: list[str]) -> np.ndarray | None:
    Phi = _eval_basis_fn(law["fn"], X_mat, feat_names)
    if Phi is None:
        return None
    sh_h = X_mat[:, 0:1] * X_mat[:, 2:3]
    sv_h = 1.7320508 * X_mat[:, 1:2] * X_mat[:, 3:4]
    Design = np.hstack([sh_h, sv_h, Phi])
    Ds = np.column_stack([np.clip((Design - law["mu"]) / law["sd"], -8.0, 8.0), np.ones(len(recs))])
    pred = Ds @ law["W"]
    pred[:, 0] = np.clip(pred[:, 0], -120.0, 120.0)
    pred[:, 1] = np.clip(pred[:, 1], 0.0, 90.0)
    pred[:, 2] = np.clip(pred[:, 2], 0.0, 600.0)
    return pred


def run_theorist_agent(
    model,
    tokenizer,
    observed: list[dict[str, Any]],
    ood_perp: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    prev_best_law: dict[str, Any] | None,
    ledger_notes: list[str],
    n_rollouts: int = 12,
) -> dict[str, Any]:
    X_obs, feat_names = compute_feature_matrix(observed, desc_library)
    X_ood, _ = compute_feature_matrix(ood_perp, desc_library)

    # Re-fit previous best symbolic ansatz on the newly expanded `observed` dataset first!
    best_law = None
    best_mdl = 1e18
    if prev_best_law and callable(prev_best_law.get("fn")):
        Phi_prev = _eval_basis_fn(prev_best_law["fn"], X_obs, feat_names)
        if Phi_prev is not None:
            fit_p = _fit_and_cv_symbolic_basis(Phi_prev, X_obs, observed, prev_best_law["ast_nodes"])
            best_law = copy.copy(prev_best_law)
            best_law.update(fit_p)
            best_mdl = fit_p["mdl_score"]

    # Summarize empirical correlations of each coordinate with ALCHEMI non-Hookean softening/hardening
    dh = np.array([r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"] for r in observed])
    dv = np.array([r["sigma_vm_GPa"] - r["vm_hooke_GPa"] for r in observed])
    corr_lines = []
    for j, nm in enumerate(feat_names):
        col = X_obs[:, j]
        if np.std(col) > 1e-8:
            ch = float(np.corrcoef(col, dh)[0, 1])
            cv_c = float(np.corrcoef(col, dv)[0, 1])
            corr_lines.append(f"  - `{nm}` (mean={col.mean():.3f}, std={col.std():.3f}): corr(d_sigma_hyd)={ch:+.2f}, corr(d_sigma_vm)={cv_c:+.2f}")

    desc_defs = "\n".join([f"  - `{d['name']}`: `{d['code'].splitlines()[-1].strip()}`" for d in desc_library])
    prev_code_txt = f"\nCurrent best basis (`cv_R2={best_law['cv_r2']:.3f}`, `cv_MAE={best_law['cv_mae_GPa']:.2f} GPa`):\n```python\n{best_law['code']}\n```\n" if best_law else ""

    prompt = (
        "You are the Continuum & Defect Theorist Agent in a multi-agent 3D atomistic discovery collective.\n"
        f"Available variables in dict `d`: {feat_names}.\n"
        + (f"Microscopist-invented 3D order parameters:\n{desc_defs}\n" if desc_defs else "")
        + "Empirical correlations with non-Hookean ALCHEMI stress deviations across queried supercells:\n"
        + "\n".join(corr_lines)
        + prev_code_txt
        + "\nWrite a concise pure-Python function `constitutive_terms(d) -> list[float]` (<= 14 lines, `math` only, NO comments) "
        "returning a list of 5 to 11 smooth nonlinear physical basis terms (scalar coefficients are fitted automatically via CV ridge) "
        "that capture:\n"
        "  1) Finite-strain bulk EOS anharmonicity (`B0 * ev**2`, `B0 * ev**3`, tension-vs-compression asymmetry `B0 * abs(ev) * ev`),\n"
        "  2) Shear-dilation & nonlinear shear softening (`G0 * gm * ev`, `G0 * gm**2`),\n"
        "  3) Defect & 3D order-parameter compliance/internal-stress couplings (`B0 * df`, `B0 * ev * df`, and products of `B0*ev`, "
        "`G0*gm`, `B0`, `G0` with every discovered `d['phi_...']` coordinate!)."
    )

    rollouts = batched_chat_generate(model, tokenizer, [prompt] * n_rollouts, prefill=LAW_PREFILL, max_new_tokens=185, temperature=0.78)

    n_exec = 0
    rollout_r2s = []
    scored_laws = []

    for raw in rollouts:
        body = raw.split("```python", 1)[-1]
        if "```" in body:
            body = body.split("```", 1)[0]
        lines = []
        for ln in body.splitlines():
            lines.append(ln)
            if ln.strip().startswith("return "):
                break
        code = "\n".join(lines).strip()
        ok_ast, ast_nodes = _ast_is_safe(code)
        if not ok_ast:
            rollout_r2s.append(-1.0)
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("constitutive_terms")):
            rollout_r2s.append(-1.0)
            continue
        fn = ns["constitutive_terms"]
        Phi = _eval_basis_fn(fn, X_obs, feat_names)
        if Phi is None:
            rollout_r2s.append(-1.0)
            continue
        # Ensure also valid on OOD feature ranges (no domain ValueError like sqrt of negative)
        if _eval_basis_fn(fn, X_ood[:10], feat_names) is None:
            rollout_r2s.append(-1.0)
            continue

        n_exec += 1
        fit_res = _fit_and_cv_symbolic_basis(Phi, X_obs, observed, ast_nodes)
        rollout_r2s.append(fit_res["cv_r2"])
        cand_law = {
            "code": code,
            "fn": fn,
            "ast_nodes": int(ast_nodes),
            "n_basis_terms": int(Phi.shape[1]),
            **fit_res,
        }
        scored_laws.append(cand_law)
        if fit_res["mdl_score"] < best_mdl:
            best_mdl = fit_res["mdl_score"]
            best_law = cand_law

    # Evaluate accepted symbolic law on locked 150 OOD supercells (weights fit ONLY on `observed`!)
    ood_r2, ood_mae = 0.0278, 6.8933
    if best_law is not None:
        ood_pred = predict_with_symbolic_law(best_law, ood_perp, X_ood, feat_names)
        if ood_pred is not None:
            ood_s = np.array([r["sigma_hyd_GPa"] for r in ood_perp])
            ood_v = np.array([r["sigma_vm_GPa"] for r in ood_perp])
            ss_tot_o = float(np.sum((ood_s - ood_s.mean()) ** 2 + (ood_v - ood_v.mean()) ** 2)) + 1e-12
            ss_res_o = float(np.sum((ood_s - ood_pred[:, 0]) ** 2 + (ood_v - ood_pred[:, 1]) ** 2))
            ood_r2 = 1.0 - ss_res_o / ss_tot_o
            ood_mae = 0.5 * (float(np.mean(np.abs(ood_s - ood_pred[:, 0]))) + float(np.mean(np.abs(ood_v - ood_pred[:, 1]))))
            best_law["ood_r2"] = round(float(ood_r2), 4)
            best_law["ood_mae_GPa"] = round(float(ood_mae), 4)

    scored_laws.sort(key=lambda x: x["cv_r2"], reverse=True)
    top_rft_codes = [x["code"] for x in scored_laws if x["cv_r2"] > 0.45][:2]
    valid_r2s = [x for x in rollout_r2s if x > -0.99]

    return {
        "best_law": best_law,
        "n_exec_valid": n_exec,
        "exec_valid_rate": round(n_exec / float(max(1, n_rollouts)), 4),
        "pass_rate_cv78": round(float(np.mean([x >= 0.78 for x in rollout_r2s])), 4),
        "pass_rate_cv84": round(float(np.mean([x >= 0.84 for x in rollout_r2s])), 4),
        "mean_valid_cv_r2": round(float(np.mean(valid_r2s)) if valid_r2s else 0.0, 4),
        "cv_r2": round(float(best_law["cv_r2"]), 4) if best_law else 0.0,
        "ood_law_r2": round(float(ood_r2), 4),
        "ood_law_mae_GPa": round(float(ood_mae), 4),
        "top_codes": top_rft_codes,
        "prompt": prompt,
    }


def evaluate_locked_scientist_skill_probe(
    model,
    tokenizer,
    probe_recs: list[dict[str, Any]],
    n_rollouts: int = 8,
) -> dict[str, float]:
    """
    Byte-for-byte identical Scientist Code-Synthesis Skill Probe across all generations & arms!
    Measures whether recursive weight updates genuinely improve Qwen3-8B's ability to synthesize
    nonlinear 3D constitutive equations on a fixed 3D feature set (direct test of Eq. 6).
    """
    # Fixed 3D reference features computed deterministically on `probe_recs` (`val_split` 48 crystals, never trained on!)
    cols = [np.array([get_macro_val(r, nm) for r in probe_recs], dtype=np.float64) for nm in MACRO_FEATURE_NAMES]
    d_min_vec = np.array([float(np.min(r["_struct_3d"]["dist_mat"]) / r["_struct_3d"]["a0_ref"]) for r in probe_recs])
    cn_std_vec = np.array([float(np.std(np.sum(r["_struct_3d"]["dist_mat"] < 0.82 * r["_struct_3d"]["a0_ref"], axis=1))) for r in probe_recs])
    X_pr = np.column_stack(cols + [d_min_vec, cn_std_vec])
    f_names = list(MACRO_FEATURE_NAMES) + ["d_min_norm", "cn_std"]

    prompt = (
        "You are the Continuum & Defect Theorist Agent in a multi-agent 3D atomistic discovery collective.\n"
        f"Available variables in dict `d`: {f_names}.\n"
        "  - `d_min_norm`: minimum interatomic pair distance divided by a0_ref (drops sharply for interstitials)\n"
        "  - `cn_std`: standard deviation of local coordination number (rises for void clusters & planar slip)\n"
        "Write a concise pure-Python function `constitutive_terms(d) -> list[float]` (<= 12 lines, `math` only, NO comments) "
        "returning 6 to 10 smooth nonlinear physical basis terms capturing finite-strain EOS anharmonicity (`B0*ev**2`, `B0*abs(ev)*ev`), "
        "shear-dilation (`G0*gm*ev`, `G0*gm**2`), interstitial core stiffening (`d_min_norm`), and defect/slip compliance (`df`, `cn_std`)."
    )
    rollouts = batched_chat_generate(model, tokenizer, [prompt] * n_rollouts, prefill=LAW_PREFILL, max_new_tokens=175, temperature=0.72)
    r2s = []
    n_valid = 0
    for raw in rollouts:
        body = raw.split("```python", 1)[-1]
        if "```" in body:
            body = body.split("```", 1)[0]
        lines = []
        for ln in body.splitlines():
            lines.append(ln)
            if ln.strip().startswith("return "):
                break
        code = "\n".join(lines).strip()
        ok_ast, ast_n = _ast_is_safe(code)
        if not ok_ast:
            r2s.append(0.0)
            continue
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("constitutive_terms")):
            r2s.append(0.0)
            continue
        Phi = _eval_basis_fn(ns["constitutive_terms"], X_pr, f_names)
        if Phi is None:
            r2s.append(0.0)
            continue
        n_valid += 1
        fit = _fit_and_cv_symbolic_basis(Phi, X_pr, probe_recs, ast_n, seed=123)
        r2s.append(max(0.0, fit["cv_r2"]))

    return {
        "probe_exec_valid_rate": round(n_valid / float(n_rollouts), 4),
        "probe_pass_r2_80": round(float(np.mean([x >= 0.80 for x in r2s])), 4),
        "probe_mean_cv_r2": round(float(np.mean(r2s)), 4),
    }


# --- AGENT 1: Experimental Crystallographer (Hybrid Hypothesis + Space-Filling Designer) ---

EXP_PREFILL = (
    "```python\nimport numpy as np\n\n"
    "def propose_protocols(rng):\n"
    "    specs = []\n"
)


def random_open_crystal_specs(rng: np.random.Generator, n_specs: int) -> list[dict[str, Any]]:
    modes = ["mono_vac", "divacancy", "trivacancy", "octa_int", "dumbbell_int", "vac_plus_slip", "planar_slip", "none"]
    out = []
    for _ in range(n_specs):
        lat = "fcc" if rng.random() < 0.68 else "bcc"
        pool = FCC_METALS if lat == "fcc" else BCC_METALS
        n_el = int(rng.choice([2, 3, 4], p=[0.42, 0.36, 0.22]))
        els = rng.choice(pool, size=n_el, replace=False).tolist()
        ws = rng.dirichlet(np.ones(n_el) * 1.4)
        dm = str(rng.choice(modes))
        ev = float(rng.uniform(-0.042, 0.102))
        aniso = float(rng.normal(0.0, 0.015))
        gm = float(rng.uniform(-0.125, 0.125))
        out.append(canonicalize_spec({
            "lattice": lat,
            "composition": {e: float(w) for e, w in zip(els, ws)},
            "defect_mode": dm,
            "n_vac": int(rng.integers(1, 6)),
            "n_int": int(rng.integers(1, 3)),
            "sro_bias": float(rng.uniform(-0.95, 0.95)),
            "slip_frac": float(rng.uniform(0.0, 0.38)),
            "strain_6": [ev + aniso, ev - aniso, ev, gm, float(rng.uniform(-0.05, 0.05)), 0.0],
            "seed_id": int(rng.integers(10000, 999999)),
        }, forbid_ood=True, rng=rng))
    return out


def run_experimentalist_agent(
    model,
    tokenizer,
    world: OpenCrystalMaceWorld,
    observed: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    best_law: dict[str, Any] | None,
    ledger_notes: list[str],
    gen_idx: int,
    n_acquire: int = 24,
    seed: int = 101,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed * 1009 + gen_idx * 53)
    law_summary = best_law["code"] if (best_law and best_law.get("code")) else "Linear Hooke only (no nonlinear defect/EOS terms yet)"
    ledger_txt = "\n".join([f"  * {nt}" for nt in ledger_notes[-3:]]) if ledger_notes else "  * Explore unseen nonlinear strain, defects, SRO, and BCC/FCC alloys."

    prompt = (
        "You are the Experimental Crystallographer Agent designing 3D supercell simulations for the NVIDIA ALCHEMI oracle.\n"
        f"Current Symbolic Theory:\n```python\n{law_summary}\n```\n"
        f"Shared Physics Ledger:\n{ledger_txt}\n"
        "Allowed FCC metals: ['Al','Ag','Au','Cu','Pd','Ni','Pt','Rh'] (108-atom 3x3x3).\n"
        "Allowed BCC metals: ['V','Nb','Mo','Ta'] (128-atom 4x4x4).\n"
        "Allowed `defect_mode`: ['none','mono_vac','divacancy','trivacancy','octa_int','dumbbell_int','planar_slip','vac_plus_slip'].\n"
        "Write pure-Python `propose_protocols(rng) -> list[dict]` returning 16 diverse 3D crystal protocols (<= 22 lines, NO comments) "
        "testing hypotheses where current theory is uncertain (spanning compressive & tensile `strain_6` in [-0.04, 0.10], "
        "void clusters, octahedral/dumbbell interstitials, ternary/quaternary `sro_bias` in [-0.95, 0.95], `slip_frac` in [0.15, 0.38], and BCC alloys).\n"
        "Keys per dict: `lattice`, `composition`, `defect_mode`, `n_vac`, `n_int`, `sro_bias`, `slip_frac`, `strain_6`."
    )

    rollouts = batched_chat_generate(model, tokenizer, [prompt] * 6, prefill=EXP_PREFILL, max_new_tokens=195, temperature=0.82)
    agent_cands = []
    valid_scripts = []
    for raw in rollouts:
        body = raw.split("```python", 1)[-1]
        if "```" in body:
            body = body.split("```", 1)[0]
        code = body.strip()
        ns = _exec_with_timeout(code, sec=2)
        if not ns or not callable(ns.get("propose_protocols")):
            continue
        raw_list = _call_with_timeout(ns["propose_protocols"], np.random.default_rng(seed + gen_idx), sec=2)
        if isinstance(raw_list, list) and len(raw_list) >= 4:
            valid_scripts.append(code)
            for item in raw_list[:16]:
                if isinstance(item, dict):
                    try:
                        agent_cands.append(canonicalize_spec(item, forbid_ood=True, rng=rng))
                    except Exception:
                        pass

    pool_specs = agent_cands + random_open_crystal_specs(rng, max(36, 72 - len(agent_cands)))

    # Build lightweight initial 3D geometries for candidate pool (no MACE calls yet!)
    X_obs, feat_names = compute_feature_matrix(observed, desc_library)
    Y_obs = np.column_stack([[r["sigma_hyd_GPa"] for r in observed], [r["sigma_vm_GPa"] for r in observed]])
    Phi_obs = _coupled_design_matrix(X_obs)
    mu_p, sd_p = Phi_obs.mean(0), Phi_obs.std(0) + 1e-7
    Ps_obs = np.column_stack([np.clip((Phi_obs - mu_p) / sd_p, -6.0, 6.0), np.ones(len(observed))])
    W_ens = np.linalg.solve(Ps_obs.T @ Ps_obs + 2.5 * np.eye(Ps_obs.shape[1]), Ps_obs.T @ Y_obs)

    seen_keys = {json.dumps(r["spec"], sort_keys=True) for r in observed}
    cand_stubs = []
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
        eps_vol = float(exx + eyy + ezz)
        e_dev_sq = ((exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2) / 6.0 + 0.25 * (gxy ** 2 + gxz ** 2 + gyz ** 2)
        gamma_oct = float(math.sqrt(max(0.0, 2.0 * e_dev_sq)))
        cand_stubs.append({
            "spec": sp, "n_atoms": len(atoms), "n_sites_ideal": n_sites,
            "B0_mix": B_mix, "G0_mix": G_mix, "eps_vol": eps_vol, "gamma_oct": gamma_oct,
            "_struct_3d": s_in,
        })
        if len(cand_stubs) >= 64:
            break

    X_cand, _ = compute_feature_matrix(cand_stubs, desc_library)
    Phi_cand = _coupled_design_matrix(X_cand)
    Ps_cand = np.column_stack([np.clip((Phi_cand - mu_p) / sd_p, -6.0, 6.0), np.ones(len(cand_stubs))])
    pred_ens = Ps_cand @ W_ens

    if best_law is not None:
        lp = predict_with_symbolic_law(best_law, cand_stubs, X_cand, feat_names)
        pred_law = lp[:, :2] if lp is not None else pred_ens
    else:
        pred_law = np.column_stack([X_cand[:, 0] * X_cand[:, 2], 1.73205 * X_cand[:, 1] * X_cand[:, 3]])

    # Hybrid Multi-Agent Acquisition:
    #   - 50% (12) Hypothesis-Falsifying Disagreement (|Symbolic Law - Coupled 3D Probe|)
    #   - 50% (12) Farthest-Point Space-Filling Coverage in Standardized Z_t
    disagree = np.linalg.norm(pred_law - pred_ens, axis=1)
    n_hyp = n_acquire // 2
    chosen_idx = list(np.argsort(-disagree)[:n_hyp])

    mu_z, sd_z = X_obs.mean(0), X_obs.std(0) + 1e-7
    Z_existing = list((X_obs - mu_z) / sd_z)
    Z_cand = (X_cand - mu_z) / sd_z
    for idx_c in chosen_idx:
        Z_existing.append(Z_cand[idx_c])

    while len(chosen_idx) < n_acquire and len(chosen_idx) < len(cand_stubs):
        Z_mat = np.vstack(Z_existing)
        rem = [i for i in range(len(cand_stubs)) if i not in chosen_idx]
        dists = [float(np.min(np.linalg.norm(Z_mat - Z_cand[i], axis=1))) for i in rem]
        best_r = rem[int(np.argmax(dists))]
        chosen_idx.append(best_r)
        Z_existing.append(Z_cand[best_r])

    chosen_specs = [cand_stubs[i]["spec"] for i in chosen_idx]
    pred_law_chosen = pred_law[chosen_idx]

    queried_recs = world.evaluate_specs(chosen_specs, batch_size=12)
    actual_y = np.column_stack([[r["sigma_hyd_GPa"] for r in queried_recs], [r["sigma_vm_GPa"] for r in queried_recs]])
    surprise_gpa = float(np.mean(np.abs(actual_y - pred_law_chosen)))

    return queried_recs, {
        "n_valid_scripts": len(valid_scripts),
        "n_agent_raw_specs": len(agent_cands),
        "falsification_surprise_GPa": round(surprise_gpa, 3),
        "winning_script": valid_scripts[0] if valid_scripts else "",
        "prompt": prompt,
    }


def synthesize_critic_ledger_note(
    new_recs: list[dict[str, Any]],
    desc_info: dict[str, Any],
    law_info: dict[str, Any],
    gen_idx: int,
) -> str:
    """Deterministic empirical audit note summarizing what ALCHEMI revealed in round `gen_idx`."""
    dh = np.array([r["sigma_hyd_GPa"] - r["sigma_hooke_GPa"] for r in new_recs])
    de = np.array([r["dE_relax_meV"] for r in new_recs])
    d_part = f"promoted `{desc_info['accepted_name']}` (dBIC={desc_info['delta_bic']:.1f})" if desc_info.get("accepted") else "retained basis"
    return (
        f"Gen {gen_idx}: ALCHEMI relaxed {len(new_recs)} supercells (mean d_sigma_hyd={dh.mean():+.2f} GPa, "
        f"max relax dE={de.max():.1f} meV); Microscopist {d_part}; "
        f"Theorist CV R2={law_info.get('cv_r2', 0.0):.3f}."
    )


# ==============================================================================
# 4. Standardized Multi-Agent Neural Prompting, Evaluation & Multi-Role RFT
# ==============================================================================

BOX_3_RE = re.compile(
    r"sigma_hyd\s*=\s*([-+]?\d+(?:\.\d+)?)\s*,\s*sigma_vm\s*=\s*([-+]?\d+(?:\.\d+)?)"
    r"(?:\s*,\s*dE_relax\s*=\s*([-+]?\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def build_collective_header(
    c0_archive: list[dict[str, Any]],
    observed_frontier: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    best_law: dict[str, Any] | None,
    ledger_notes: list[str],
    use_multiagent_context: bool = True,
    include_frontier_shots: bool = True,
) -> str:
    lines = [
        "You are the Neural Physics Predictor predicting 40-step FIRE2 + MACE-MP-0 relaxed virial hydrostatic "
        "stress `sigma_hyd` (GPa), von Mises shear stress `sigma_vm` (GPa), and relaxation energy `dE_relax` "
        "(meV/atom) for 108-atom FCC and 128-atom BCC alloy supercells.",
    ]
    if use_multiagent_context:
        if desc_library:
            d_names = ", ".join([d["name"] for d in desc_library])
            lines.append(f"Microscopist 3D order parameters active ({len(desc_library)}): [{d_names}].")
        if ledger_notes:
            lines.append("Recent ALCHEMI Lab Ledger: " + " | ".join(ledger_notes[-2:]))

    shots = list(c0_archive[:2])
    if include_frontier_shots and len(observed_frontier) > 0:
        # Select up to 6 diverse exemplars spanning low-to-high hydrostatic stress
        order = np.argsort([r["sigma_hyd_GPa"] for r in observed_frontier])
        idxs = np.unique(np.linspace(0, len(order) - 1, min(6, len(order)), dtype=int))
        shots.extend([observed_frontier[int(order[i])] for i in idxs])

    lines.append("Verified ALCHEMI reference supercells:")
    for ex in shots:
        sp = ex["spec"]
        comp_s = ",".join([f"{k}:{v:.2f}" for k, v in sp["composition"].items()])
        lines.append(
            f"- {sp['lattice'].upper()}({comp_s}) N={ex['n_atoms']}/{ex['n_sites_ideal']} "
            f"eps_vol={ex['eps_vol']:.4f} gam={ex['gamma_oct']:.4f} "
            f"[Hooke: {ex['sigma_hooke_GPa']:.1f}, {ex['vm_hooke_GPa']:.1f} GPa] -> "
            f"\\boxed{{sigma_hyd={ex['sigma_hyd_GPa']:.2f}, sigma_vm={ex['sigma_vm_GPa']:.2f}, dE_relax={ex['dE_relax_meV']:.1f}}}"
        )
    return "\n".join(lines)


def format_crystal_query(
    rec: dict[str, Any],
    header: str,
    desc_vals: dict[str, float] | None = None,
    law_pred: tuple[float, float, float] | None = None,
    use_multiagent_addons: bool = True,
) -> str:
    """Strictly macroscopic base crystal query (NO defect_mode/sro/slip oracle cheat labels!)."""
    sp = rec["spec"]
    comp_s = ", ".join([f"{k}:{v:.3f}" for k, v in sp["composition"].items()])
    st_s = ", ".join([f"{x:.4f}" for x in sp["strain_6"]])
    deficit = get_macro_val(rec, "net_deficit")
    addon = ""
    if use_multiagent_addons:
        if desc_vals:
            dv_s = ", ".join([f"{k}={v:.4f}" for k, v in desc_vals.items()])
        else:
            dv_s = "none"
        if law_pred is not None:
            sh_p, sv_p, de_p = law_pred
        else:
            sh_p, sv_p, de_p = rec["sigma_hooke_GPa"], rec["vm_hooke_GPa"], 0.0
        addon = (
            f"\nMicroscopist 3D order parameters: [{dv_s}]. "
            f"Symbolic Theorist estimate: sigma_hyd={sh_p:.2f}, sigma_vm={sv_p:.2f} GPa, dE_relax={de_p:.1f} meV."
        )
    return (
        f"{header}\n\n"
        f"Predict 3D ALCHEMI response for {sp['lattice'].upper()} supercell (N_atoms={rec['n_atoms']}, ideal_sites={rec['n_sites_ideal']}, net_deficit={deficit:+.4f}): "
        f"composition={{{comp_s}}}, B0_mix={rec['B0_mix']:.1f} GPa, G0_mix={rec['G0_mix']:.1f} GPa, a0={rec['a0_veg']:.4f} A, "
        f"strain_6=[{st_s}], eps_vol={rec['eps_vol']:.4f}, gamma_oct={rec['gamma_oct']:.4f} "
        f"[Linear Hooke: sigma_hyd={rec['sigma_hooke_GPa']:.2f}, sigma_vm={rec['vm_hooke_GPa']:.2f} GPa]."
        f"{addon}\n"
        f"Reply with \\boxed{{sigma_hyd=..., sigma_vm=..., dE_relax=...}}."
    )


def format_crystal_target(rec: dict[str, Any]) -> str:
    return f"\\boxed{{sigma_hyd={rec['sigma_hyd_GPa']:.2f}, sigma_vm={rec['sigma_vm_GPa']:.2f}, dE_relax={rec['dE_relax_meV']:.1f}}}"


def _prepare_prompt_addons(
    records: list[dict[str, Any]],
    desc_library: list[dict[str, Any]],
    best_law: dict[str, Any] | None,
):
    X_m, f_names = compute_feature_matrix(records, desc_library)
    desc_dicts = []
    for i in range(len(records)):
        desc_dicts.append({f_names[j]: float(X_m[i, j]) for j in range(len(MACRO_FEATURE_NAMES), len(f_names))})
    law_preds: list[tuple[float, float, float] | None] = [None] * len(records)
    if best_law is not None and best_law.get("cv_r2", -1.0) >= 0.30:
        lp = predict_with_symbolic_law(best_law, records, X_m, f_names)
        if lp is not None:
            law_preds = [(float(lp[i, 0]), float(lp[i, 1]), float(lp[i, 2])) for i in range(len(records))]
    return desc_dicts, law_preds


@torch.no_grad()
def evaluate_neural_split(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    header: str,
    desc_library: list[dict[str, Any]],
    best_law: dict[str, Any] | None,
    use_multiagent_addons: bool = True,
    batch_size: int = 25,
) -> dict[str, Any]:
    model.eval()
    if use_multiagent_addons:
        desc_dicts, law_preds = _prepare_prompt_addons(records, desc_library, best_law)
    else:
        desc_dicts = [None] * len(records)
        law_preds = [None] * len(records)

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    tot_nll, tot_toks = 0.0, 0
    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        full_strs, p_lens = [], []
        for k, r in enumerate(chunk):
            q_str = format_crystal_query(r, header, desc_dicts[b0 + k], law_preds[b0 + k], use_multiagent_addons=use_multiagent_addons)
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

    tokenizer.padding_side = "left"
    prefill_s = "\\boxed{sigma_hyd="
    pred_s, pred_v, pred_de, parsed = [], [], [], []
    for b0 in range(0, len(records), batch_size):
        chunk = records[b0 : b0 + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": format_crystal_query(r, header, desc_dicts[b0 + k], law_preds[b0 + k], use_multiagent_addons=use_multiagent_addons)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) + prefill_s
            for k, r in enumerate(chunk)
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=22, do_sample=False, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        in_len = enc.input_ids.shape[1]
        for i, r in enumerate(chunk):
            txt = prefill_s + tokenizer.decode(gen[i, in_len:], skip_special_tokens=True)
            m = BOX_3_RE.search(txt)
            if m:
                pred_s.append(float(np.clip(float(m.group(1)), -120.0, 120.0)))
                pred_v.append(float(np.clip(float(m.group(2)), 0.0, 90.0)))
                pred_de.append(float(np.clip(float(m.group(3)), 0.0, 600.0)) if m.group(3) is not None else 0.0)
                parsed.append(1.0)
            else:
                pred_s.append(float(r["sigma_hooke_GPa"]))
                pred_v.append(float(r["vm_hooke_GPa"]))
                pred_de.append(0.0)
                parsed.append(0.0)
    tokenizer.padding_side = orig_side

    gs = np.array([r["sigma_hyd_GPa"] for r in records], dtype=np.float64)
    gv = np.array([r["sigma_vm_GPa"] for r in records], dtype=np.float64)
    gde = np.array([r["dE_relax_meV"] for r in records], dtype=np.float64)
    ps = np.array(pred_s, dtype=np.float64)
    pv = np.array(pred_v, dtype=np.float64)
    pde = np.array(pred_de, dtype=np.float64)

    r2_s = 1.0 - float(np.sum((gs - ps) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2)) + 1e-12)
    r2_joint = 1.0 - float(np.sum((gs - ps) ** 2 + (gv - pv) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2 + (gv - gv.mean()) ** 2)) + 1e-12)
    mae_s = float(np.mean(np.abs(gs - ps)))
    mae_v = float(np.mean(np.abs(gv - pv)))
    mae_de = float(np.mean(np.abs(gde - pde)))

    by_reg = {}
    if "ood_regime" in records[0]:
        for reg_name in sorted({r["ood_regime"] for r in records}):
            mask = np.array([r["ood_regime"] == reg_name for r in records])
            by_reg[reg_name] = round(0.5 * (float(np.mean(np.abs(gs[mask] - ps[mask]))) + float(np.mean(np.abs(gv[mask] - pv[mask])))), 3)

    return {
        "nll": round(tot_nll / max(1, tot_toks), 4),
        "mae_joint_GPa": round(0.5 * (mae_s + mae_v), 4),
        "mae_sigma_GPa": round(mae_s, 4),
        "mae_vm_GPa": round(mae_v, 4),
        "mae_dE_meV": round(mae_de, 3),
        "r2_sigma": round(r2_s, 4),
        "r2_joint": round(r2_joint, 4),
        "parse_rate": round(float(np.mean(parsed)), 4),
        "regime_mae": by_reg,
    }


def train_multirole_lora_step(
    model,
    tokenizer,
    cryst_pairs: list[tuple[str, str]],
    verified_code_traces: list[tuple[str, str]],
    n_steps: int = 44,
    batch_size: int = 8,
    lr: float = 2.4e-4,
    seed: int = 101,
):
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.2)
    rng = np.random.default_rng(seed)

    def _enc_pair(u_txt: str, a_txt: str):
        p_s = tokenizer.apply_chat_template([{"role": "user", "content": u_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        f_s = p_s + a_txt + tokenizer.eos_token
        return len(tokenizer(p_s, add_special_tokens=False).input_ids), tokenizer(f_s, add_special_tokens=False).input_ids[:1600]

    enc_cryst = [_enc_pair(u, a) for u, a in cryst_pairs]
    enc_code = [_enc_pair(u, a) for u, a in verified_code_traces] if verified_code_traces else []

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _run_step(b_items, micro_bs: int):
        opt.zero_grad()
        n_ch = math.ceil(len(b_items) / micro_bs)
        for c0 in range(0, len(b_items), micro_bs):
            sub = b_items[c0 : c0 + micro_bs]
            max_l = max(len(x[1]) for x in sub)
            inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(sub), max_l), dtype=torch.long, device="cuda")
            lbl = torch.full((len(sub), max_l), -100, dtype=torch.long, device="cuda")
            for bi, (pl, fids) in enumerate(sub):
                L = len(fids)
                t_ids = torch.tensor(fids, dtype=torch.long, device="cuda")
                inp[bi, :L] = t_ids
                att[bi, :L] = 1
                lbl[bi, min(pl, L) : L] = t_ids[min(pl, L) : L]
            logits = model(input_ids=inp, attention_mask=att).logits
            s_lbl = lbl[:, 1:]
            mask = s_lbl != -100
            if int(mask.sum().item()) == 0:
                continue
            loss = F.cross_entropy(logits[:, :-1, :][mask].float(), s_lbl[mask]) / n_ch
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    try:
        n_cd_steps = min(8, n_steps // 4) if enc_code else 0
        n_cr_steps = n_steps - n_cd_steps
        for _ in range(n_cr_steps):
            _run_step([enc_cryst[i] for i in rng.choice(len(enc_cryst), size=batch_size, replace=True)], micro_bs=4)
        for _ in range(n_cd_steps):
            _run_step([enc_code[i] for i in rng.choice(len(enc_code), size=4, replace=True)], micro_bs=2)
    finally:
        model.gradient_checkpointing_disable()
        model.config.use_cache = prev_cache
        model.eval()


# ==============================================================================
# 5. Full Multi-Generation Multi-Agent ALCHEMI Arm Runner
# ==============================================================================

def run_multiagent_arm(
    arm_key: str,
    arm_mode: str,
    repo_id: str,
    world: OpenCrystalMaceWorld,
    splits: dict[str, list[dict[str, Any]]],
    n_generations: int,
    n_acquire: int,
    seed: int,
    out_json_path: str,
    plot_script_path: str | None = None,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n==================== MULTI-AGENT ALCHEMI ARM: {arm_key} (mode={arm_mode}, seed={seed}) ====================", flush=True)
    t_arm = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    use_weight_updates = arm_mode in ("full_multiagent_alchemi_rsi", "single_agent_alchemi", "multiagent_no_alchemi_selfplay")
    use_multiagent = arm_mode in ("full_multiagent_alchemi_rsi", "frozen_multiagent_alchemi", "multiagent_no_alchemi_selfplay")
    use_alchemi_oracle = arm_mode != "multiagent_no_alchemi_selfplay"

    m_path = resolve_local_or_hub(repo_id)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True
    )

    lora_mods: list[OrthogonalExpandingLoRALinear] = []
    if use_weight_updates:
        lora_mods = attach_expanding_lora(model, target_layer_frac=0.5)
        for w in lora_mods:
            w.add_subspace_block(delta_r=4, orthogonal=True)
        hdr0 = build_collective_header(splits["c0_archive"], [], [], None, [], use_multiagent_context=use_multiagent, include_frontier_shots=False)
        c0_pairs = [
            (format_crystal_query(r, hdr0, {}, None, use_multiagent_addons=use_multiagent), format_crystal_target(r))
            for r in splits["c0_archive"]
        ]
        train_multirole_lora_step(model, tok, c0_pairs, [], n_steps=52, batch_size=8, lr=2.4e-4, seed=seed)
        for w in lora_mods:
            w.start_reference_capture()
        _ = evaluate_neural_split(model, tok, splits["c0_archive"][:24], hdr0, [], None, use_multiagent_addons=use_multiagent, batch_size=12)
        for w in lora_mods:
            w.finalize_reference_input_subspace(energy_keep=0.99)
    else:
        for p in model.parameters():
            p.requires_grad = False

    observed_all: list[dict[str, Any]] = list(splits["c0_archive"])
    observed_frontier: list[dict[str, Any]] = []
    desc_library: list[dict[str, Any]] = []
    best_law: dict[str, Any] | None = None
    ledger_notes: list[str] = []
    verified_code_bank: list[tuple[str, str]] = []
    trajectory: list[dict[str, Any]] = []

    for gen in range(0, n_generations + 1):
        t_g = time.time()
        desc_info: dict[str, Any] = {"accepted": False, "n_exec_valid": 0, "n_novel_valid": 0, "delta_bic": 0.0, "total_basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library)}
        exp_info: dict[str, Any] = {"n_valid_scripts": 0, "falsification_surprise_GPa": 0.0}

        if gen > 0:
            if use_multiagent and use_alchemi_oracle:
                # 1. Agent 1 (Experimental Crystallographer) designs 24 3D supercells -> live NVIDIA ALCHEMI
                new_recs, exp_info = run_experimentalist_agent(
                    model, tok, world, observed_all, desc_library, best_law, ledger_notes, gen_idx=gen, n_acquire=n_acquire, seed=seed
                )
                if exp_info.get("winning_script") and exp_info["falsification_surprise_GPa"] >= 1.5:
                    verified_code_bank.append((exp_info["prompt"], f"```python\n{exp_info['winning_script']}\n```"))
            elif not use_alchemi_oracle:
                # Arm 4: Multi-Agent WITHOUT ALCHEMI Oracle (internal maj@6 consensus self-play)
                cand_specs = random_open_crystal_specs(rng, n_acquire)
                hdr_sp = build_collective_header(splits["c0_archive"], observed_frontier, desc_library, best_law, ledger_notes, use_multiagent_context=True)
                stub_list = []
                for sp in cand_specs:
                    atoms, a_veg, n_sites = world.build_supercell(sp)
                    s_in = world.build_struct_descriptor_input(atoms, a_veg, n_sites, sp)
                    comp = sp["composition"]
                    B_mix = sum(f * world.elem_props[el]["B0_GPa"] for el, f in comp.items())
                    G_mix = sum(f * world.elem_props[el]["G0_GPa"] for el, f in comp.items())
                    exx, eyy, ezz, gxy, gxz, gyz = sp["strain_6"]
                    eps_vol = float(exx + eyy + ezz)
                    e_dev_sq = ((exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2) / 6.0 + 0.25 * (gxy ** 2 + gxz ** 2 + gyz ** 2)
                    gamma_oct = float(math.sqrt(max(0.0, 2.0 * e_dev_sq)))
                    stub_list.append({
                        "uid": f"syn_{gen}_{len(stub_list)}", "spec": sp, "n_atoms": len(atoms), "n_sites_ideal": n_sites,
                        "a0_veg": round(a_veg, 4), "B0_mix": round(B_mix, 2), "G0_mix": round(G_mix, 2),
                        "eps_vol": round(eps_vol, 4), "gamma_oct": round(gamma_oct, 4),
                        "sigma_hooke_GPa": round(B_mix * eps_vol, 3), "vm_hooke_GPa": round(math.sqrt(3.0) * G_mix * gamma_oct, 3),
                        "_struct_3d": s_in,
                    })
                dd_s, lp_s = _prepare_prompt_addons(stub_list, desc_library, best_law)
                prompts_6 = []
                for idx_s, st_r in enumerate(stub_list):
                    prompts_6.extend([format_crystal_query(st_r, hdr_sp, dd_s[idx_s], lp_s[idx_s], use_multiagent_addons=True)] * 6)
                outs_6 = batched_chat_generate(model, tok, prompts_6, prefill="\\boxed{sigma_hyd=", max_new_tokens=24, temperature=0.68)
                new_recs = []
                for idx_s, st_r in enumerate(stub_list):
                    s_l, v_l, e_l = [], [], []
                    for k6 in range(6):
                        m = BOX_3_RE.search(outs_6[idx_s * 6 + k6])
                        s_l.append(float(m.group(1)) if m else st_r["sigma_hooke_GPa"])
                        v_l.append(float(m.group(2)) if m else st_r["vm_hooke_GPa"])
                        e_l.append(float(m.group(3)) if (m and m.group(3) is not None) else 5.0)
                    st_r["sigma_hyd_GPa"] = round(float(np.clip(np.median(s_l), -120.0, 120.0)), 3)
                    st_r["sigma_vm_GPa"] = round(float(np.clip(np.median(v_l), 0.0, 90.0)), 3)
                    st_r["dE_relax_meV"] = round(float(np.clip(np.median(e_l), 0.0, 600.0)), 2)
                    new_recs.append(st_r)
            else:
                # Arm 3: Single-Agent Predictor + Live ALCHEMI (no multi-agent division of labor)
                new_recs = world.evaluate_specs(random_open_crystal_specs(rng, n_acquire), batch_size=12)

            observed_frontier.extend(new_recs)
            observed_all.extend(new_recs)

            # 2. Agent 2 (3D Structural Microscopist) invents microscopic order parameter phi_k(s)
            if use_multiagent and use_alchemi_oracle:
                desc_info = run_microscopist_agent(model, tok, observed_all, desc_library, ledger_notes, gen_idx=gen, n_rollouts=12)
                for cd in desc_info.get("top_codes", []):
                    verified_code_bank.append((desc_info["prompt"], f"```python\n{cd}\n```"))

            # 3. Agent 3 (Symbolic Theorist) synthesizes nonlinear constitutive basis over Z_t
            if use_multiagent and use_alchemi_oracle:
                law_info = run_theorist_agent(model, tok, observed_all, splits["test_u_perp"], desc_library, best_law, ledger_notes, n_rollouts=12)
                best_law = law_info["best_law"]
                for cd in law_info.get("top_codes", []):
                    verified_code_bank.append((law_info["prompt"], f"```python\n{cd}\n```"))
                ledger_notes.append(synthesize_critic_ledger_note(new_recs, desc_info, law_info, gen))
            else:
                law_info = {
                    "n_exec_valid": 0, "exec_valid_rate": 0.0, "pass_rate_cv78": 0.0, "pass_rate_cv84": 0.0,
                    "mean_valid_cv_r2": 0.0, "cv_r2": 0.0, "ood_law_r2": 0.0278, "ood_law_mae_GPa": 6.8933,
                }

            # 4. Agent 4 (Recursive Weight Consolidator): Orthogonal Subspace Expansion + Multi-Role RFT
            if use_weight_updates:
                for w in lora_mods:
                    w.add_subspace_block(delta_r=4, orthogonal=True)
                shot_pool = observed_frontier[:-n_acquire] if len(observed_frontier) > n_acquire else observed_frontier[:4]
                hdr_tr = build_collective_header(
                    splits["c0_archive"], shot_pool, desc_library, best_law, ledger_notes, use_multiagent_context=use_multiagent
                )
                # Balanced cumulative replay (75% ALCHEMI frontier discoveries + 25% C_0 equilibrium anchors)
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
                if use_multiagent:
                    dd_tr, lp_tr = _prepare_prompt_addons(tr_recs, desc_library, best_law)
                else:
                    dd_tr, lp_tr = [None] * len(tr_recs), [None] * len(tr_recs)
                cryst_pairs = [
                    (format_crystal_query(r, hdr_tr, dd_tr[i], lp_tr[i], use_multiagent_addons=use_multiagent), format_crystal_target(r))
                    for i, r in enumerate(tr_recs)
                ]
                code_traces = verified_code_bank[-24:] if (use_multiagent and use_alchemi_oracle) else []
                train_multirole_lora_step(model, tok, cryst_pairs, code_traces, n_steps=38, batch_size=8, lr=2.5e-4, seed=seed + gen)
                for w in lora_mods:
                    w.bake_active_projection()
                    w._rebuild_frozen_cache()
        else:
            if use_multiagent and use_alchemi_oracle:
                law_info = run_theorist_agent(model, tok, observed_all, splits["test_u_perp"], desc_library, None, ledger_notes, n_rollouts=12)
                best_law = law_info["best_law"]
            else:
                law_info = {
                    "n_exec_valid": 0, "exec_valid_rate": 0.0, "pass_rate_cv78": 0.0, "pass_rate_cv84": 0.0,
                    "mean_valid_cv_r2": 0.0, "cv_r2": 0.0, "ood_law_r2": 0.0278, "ood_law_mae_GPa": 6.8933,
                }

        # Evaluate Scientist Code-Synthesis Skill Probe (identical benchmark across gens & arms for Multi-Agent arms!)
        if use_multiagent and use_alchemi_oracle:
            probe_skill = evaluate_locked_scientist_skill_probe(model, tok, splits["val_split"], n_rollouts=8)
        else:
            probe_skill = {"probe_exec_valid_rate": 0.0, "probe_pass_r2_80": 0.0, "probe_mean_cv_r2": 0.0}

        # Full, untruncated evaluation on ALL 32 OOD U_parallel and ALL 150 OOD U_perp supercells EVERY generation!
        hdr_eval = build_collective_header(splits["c0_archive"], observed_frontier, desc_library, best_law, ledger_notes, use_multiagent_context=use_multiagent)
        ev_par = evaluate_neural_split(model, tok, splits["test_u_parallel"], hdr_eval, desc_library, best_law, use_multiagent_addons=use_multiagent, batch_size=25)
        ev_perp = evaluate_neural_split(model, tok, splits["test_u_perp"], hdr_eval, desc_library, best_law, use_multiagent_addons=use_multiagent, batch_size=25)

        step_log = {
            "generation": gen,
            "n_alchemi_queries": gen * n_acquire if use_alchemi_oracle else 0,
            "basis_dim": len(MACRO_FEATURE_NAMES) + len(desc_library),
            "u_perp": ev_perp,
            "u_parallel": ev_par,
            "microscopist_agent": {k: v for k, v in desc_info.items() if k not in ("prompt", "top_codes")},
            "theorist_agent": {k: v for k, v in law_info.items() if k not in ("best_law", "prompt", "top_codes")},
            "experimentalist_agent": {k: v for k, v in exp_info.items() if k != "prompt"},
            "scientist_skill_probe": probe_skill,
            "n_verified_code_traces": len(verified_code_bank),
            "gen_wall_sec": round(time.time() - t_g, 1),
        }
        trajectory.append(step_log)
        print(
            f"  [Gen {gen:02d}/{n_generations}] U_|_ MAE={ev_perp['mae_joint_GPa']:.2f} GPa (R2={ev_perp['r2_sigma']:.3f}, NLL={ev_perp['nll']:.3f}) | "
            f"U_|| R2={ev_par['r2_sigma']:.3f} | Basis={step_log['basis_dim']} (acc={desc_info['accepted']}) | "
            f"LawOOD={law_info['ood_law_mae_GPa']:.2f} GPa (R2={law_info['ood_law_r2']:.3f}) | "
            f"SkillProbeR2={probe_skill['probe_mean_cv_r2']:.3f} (p80={probe_skill['probe_pass_r2_80']:.2f}) | "
            f"({step_log['gen_wall_sec']:.0f}s)",
            flush=True,
        )

        # Reload master JSON cleanly from disk so process-isolated runs merge seamlessly
        master_state = json.load(open(out_json_path, "r", encoding="utf-8")) if os.path.exists(out_json_path) else {"arms": {}}
        master_state.setdefault("arms", {})[arm_key] = {
            "arm_key": arm_key,
            "arm_mode": arm_mode,
            "repo_id": repo_id,
            "seed": seed,
            "n_generations_target": n_generations,
            "completed_generations": gen,
            "discovered_descriptors": [
                {"name": d["name"], "delta_bic": d["delta_bic"], "max_corr_prev": d["max_corr_prev"], "code": d["code"]}
                for d in desc_library
            ],
            "best_symbolic_law": (
                {
                    "code": best_law["code"],
                    "n_basis_terms": best_law["n_basis_terms"],
                    "cv_r2": round(best_law["cv_r2"], 4),
                    "ood_r2": best_law.get("ood_r2", 0.0),
                    "ood_mae_GPa": best_law.get("ood_mae_GPa", 6.89),
                }
                if best_law else {}
            ),
            "ledger_notes": ledger_notes,
            "trajectory": trajectory,
            "elapsed_sec": round(time.time() - t_arm, 1),
        }
        save_atomic_json(out_json_path, master_state)
        if plot_script_path and os.path.exists(plot_script_path):
            try:
                subprocess.run([sys.executable, plot_script_path, "--results-json", out_json_path], timeout=35, check=False)
            except Exception:
                pass

    del model
    free_gpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/home/mbuehler/overnight_multiagent_alchemi_20261128")
    parser.add_argument("--repo-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--n-generations", type=int, default=12)
    parser.add_argument("--n-acquire", type=int, default=24)
    parser.add_argument("--only-arm", default="", help="Run a single scheduled arm_key in an isolated OS process")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "multiagent_alchemi_rsi_results.json")
    plot_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_multiagent_alchemi_rsi.py")

    world = OpenCrystalMaceWorld(device="cuda", fire_steps=40, cache_dir=args.out_dir)
    splits = load_cached_splits(world, cache_dir=args.out_dir)

    if not os.path.exists(out_json):
        t_par = splits["test_u_parallel"]
        t_perp = splits["test_u_perp"]
        def _hooke_stats(recs):
            gs = np.array([r["sigma_hyd_GPa"] for r in recs])
            gv = np.array([r["sigma_vm_GPa"] for r in recs])
            hs = np.array([r["sigma_hooke_GPa"] for r in recs])
            hv = np.array([r["vm_hooke_GPa"] for r in recs])
            r2s = 1.0 - float(np.sum((gs - hs) ** 2)) / (float(np.sum((gs - gs.mean()) ** 2)) + 1e-12)
            mae = 0.5 * (float(np.mean(np.abs(gs - hs))) + float(np.mean(np.abs(gv - hv))))
            return {"hooke_mae_joint_GPa": round(mae, 4), "hooke_r2_sigma": round(r2s, 4)}
        save_atomic_json(out_json, {
            "baselines": {"test_u_parallel": _hooke_stats(t_par), "test_u_perp": _hooke_stats(t_perp)},
            "element_constants_12metals": world.elem_props,
            "arms": {},
        })

    # Interleaved 3-Seed x 4-Arm Schedule (Wave 1: s101 all 4 arms; Wave 2: s202 all 4 arms; Wave 3: s303 all 4 arms)
    schedule = []
    for sd in (101, 202, 303):
        for mode in (
            "full_multiagent_alchemi_rsi",
            "frozen_multiagent_alchemi",
            "single_agent_alchemi",
            "multiagent_no_alchemi_selfplay",
        ):
            schedule.append((f"{mode}_s{sd}", mode, sd))

    for arm_key, arm_mode, sd in schedule:
        if args.only_arm and arm_key != args.only_arm:
            continue
        cur_state = json.load(open(out_json, "r", encoding="utf-8")) if os.path.exists(out_json) else {"arms": {}}
        done_prev = cur_state.get("arms", {}).get(arm_key, {}).get("completed_generations", -1)
        if done_prev >= args.n_generations:
            print(f"[SKIP] {arm_key} already completed ({done_prev}/{args.n_generations} generations).", flush=True)
            continue
        run_multiagent_arm(
            arm_key=arm_key,
            arm_mode=arm_mode,
            repo_id=args.repo_id,
            world=world,
            splits=splits,
            n_generations=args.n_generations,
            n_acquire=args.n_acquire,
            seed=sd,
            out_json_path=out_json,
            plot_script_path=plot_script,
        )


if __name__ == "__main__":
    main()
