"""
Export exact 3D initial & NVIDIA ALCHEMI + MACE-MP-0 + FIRE2 relaxed atomic
coordinates, deformed simulation cells, and vacancy site positions for ALL 24
binary FCC alloy designs studied in Section 2.5:
  - 16 Training & Active-Laboratory Binary Alloy Pairs (LAB_ALLOY_PAIRS):
      * 4 Legacy Equilibrium Archive (C_0, U_parallel, defect-free n_vac = 0)
      * 12 Active ALCHEMI Laboratory Exploration Pool (U_perp, finite strain + vacancies)
  - 8 Strictly Held-Out Out-of-Distribution Test Alloy Pairs (OOD_TEST_ALLOY_PAIRS):
      * All 8 unseen test alloys in the deformed vacancy-solute U_perp regime

Saves `data/alchemi_crystal_gallery_24.json` for publication vector rendering.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


C0_EQUIL_PAIRS = [
    ("Al", "Cu"),
    ("Ag", "Au"),
    ("Cu", "Ag"),
    ("Ni", "Pt"),
]


def select_24_gallery_records(world_rows: list[dict[str, Any]], elem_props: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically select 1 representative crystal for each of the 24 binary FCC alloy pairs."""
    c0_set = set(C0_EQUIL_PAIRS)
    selected: list[dict[str, Any]] = []

    # 1. Row 1 of Panel (a): 4 C_0 equilibrium archive designs (U_parallel, n_vac = 0)
    for host, sol in C0_EQUIL_PAIRS:
        cands = [
            r for r in world_rows
            if r["host"] == host and r["solute"] == sol and r["split"] == "c0_archive" and r["n_sol"] >= 2
        ]
        if not cands:
            cands = [r for r in world_rows if r["host"] == host and r["solute"] == sol and r["split"] == "c0_archive"]
        cands.sort(key=lambda r: (r["n_sol"], r["eps_v"] + r["gamma"]), reverse=True)
        chosen = dict(cands[0])
        chosen["gallery_group"] = "train_c0_u_parallel"
        selected.append(chosen)

    # 2. Rows 2-4 of Panel (a): Remaining 12 active-laboratory binary alloy designs (U_perp)
    lab_pairs_all = sorted(
        {(r["host"], r["solute"]) for r in world_rows if r["split"] in ("c0_archive", "candidate_pool", "law_val")},
        key=lambda hs: (elem_props[hs[0]]["B0_GPa"], elem_props[hs[1]]["B0_GPa"]),
    )
    for host, sol in lab_pairs_all:
        if (host, sol) in c0_set:
            continue
        cands = [
            r for r in world_rows
            if r["host"] == host and r["solute"] == sol
            and r["split"] == "candidate_pool"
            and r["regime"] == "U_perp"
            and r["n_vac"] >= 1
            and r["n_sol"] >= 2
        ]
        cands.sort(key=lambda r: r["anharmonic_drop_GPa"] + 25.0 * r["gamma"], reverse=True)
        chosen = dict(cands[0])
        chosen["gallery_group"] = "train_lab_u_perp"
        selected.append(chosen)

    # 3. Panel (b): All 8 strictly held-out unseen OOD test binary alloy designs (U_perp)
    ood_pairs_all = sorted(
        {(r["host"], r["solute"]) for r in world_rows if r["split"] == "test_u_perp"},
        key=lambda hs: (elem_props[hs[0]]["B0_GPa"], elem_props[hs[1]]["B0_GPa"]),
    )
    for host, sol in ood_pairs_all:
        cands = [
            r for r in world_rows
            if r["host"] == host and r["solute"] == sol and r["split"] == "test_u_perp"
        ]
        cands.sort(key=lambda r: r["anharmonic_drop_GPa"] + 25.0 * r["gamma"], reverse=True)
        chosen = dict(cands[0])
        chosen["gallery_group"] = "ood_test_u_perp"
        selected.append(chosen)

    assert len(selected) == 24, f"Expected 24 alloy designs, got {len(selected)}"
    return selected


def relax_and_export_24():
    import torch
    from ase.build import bulk
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics.optimizers import FIRE2
    from src.alchemi_rsi_experiment import AlchemiMaceAlloyWorld, EVA3_TO_GPA, FCC_ELEMENTS

    res_path = os.path.join(ROOT, "results", "alchemi_rsi_results.json")
    world_path = os.path.join(ROOT, "data", "alchemi_mace_alloy_world.jsonl")
    out_path = os.path.join(ROOT, "data", "alchemi_crystal_gallery_24.json")

    res = json.load(open(res_path, "r", encoding="utf-8"))
    elem_props = res["element_mace_constants"]
    world_rows = [json.loads(line) for line in open(world_path, "r", encoding="utf-8") if line.strip()]

    selected = select_24_gallery_records(world_rows, elem_props)
    world = AlchemiMaceAlloyWorld(device="cuda", fmax_steps=35, cached_elem_props=elem_props)

    atoms_list = []
    vac_pos_list = []
    for sp in selected:
        at = world._build_alloy_supercell(sp)
        atoms_list.append(at)

        host, sol = sp["host"], sp["solute"]
        n_sol, n_vac = int(sp["n_sol"]), int(sp["n_vac"])
        eps_v, gamma = float(sp["eps_v"]), float(sp["gamma"])
        c_sol = n_sol / 32.0
        a_veg = (1.0 - c_sol) * elem_props[host]["a0"] + c_sol * elem_props[sol]["a0"]
        at_full = bulk(host, "fcc", a=a_veg, cubic=True) * (2, 2, 2)
        seed = (
            FCC_ELEMENTS.index(host) * 1009
            + FCC_ELEMENTS.index(sol) * 131
            + n_sol * 17
            + n_vac * 7
        )
        rng = np.random.default_rng(seed)
        perm = rng.permutation(32)
        vac_sites = sorted(perm[:n_vac].tolist(), reverse=True)
        F_mat = np.array(
            [
                [1.0 + eps_v, 0.5 * gamma, 0.0],
                [0.5 * gamma, 1.0 + eps_v, 0.0],
                [0.0, 0.0, 1.0 + eps_v],
            ],
            dtype=np.float64,
        )
        at_full.set_cell(at_full.get_cell() @ F_mat.T, scale_atoms=True)
        vac_pos_list.append(np.round(at_full.positions[vac_sites], 4).tolist() if n_vac > 0 else [])

    # Relax all 24 supercells in GPU batches via NVIDIA ALCHEMI FIRE2 + MACE-MP-0
    gallery_out = []
    batch_size = 12
    for b0 in range(0, len(selected), batch_size):
        sub_specs = selected[b0 : b0 + batch_size]
        sub_atoms = atoms_list[b0 : b0 + batch_size]
        sub_vacs = vac_pos_list[b0 : b0 + batch_size]

        d_list = []
        counts = []
        for at in sub_atoms:
            counts.append(len(at))
            d = AtomicData.from_atoms(at, device=world.device, dtype=torch.float32)
            d.forces = torch.zeros((len(at), 3), device=world.device, dtype=torch.float32)
            d.energy = torch.zeros((1, 1), device=world.device, dtype=torch.float32)
            d.stress = torch.zeros((1, 3, 3), device=world.device, dtype=torch.float32)
            d_list.append(d)

        batch = Batch.from_data_list(d_list).to(world.device)
        opt = FIRE2(model=world.model, dt=0.045, n_steps=35, hooks=world.hooks)
        opt.run(batch, n_steps=35)

        pos_all = batch.positions.detach().cpu().numpy().astype(np.float64)
        stress_all = batch.stress.detach().cpu().numpy().astype(np.float64) * EVA3_TO_GPA * world.stress_sign

        cursor = 0
        for i, (sp, at, vacs) in enumerate(zip(sub_specs, sub_atoms, sub_vacs)):
            n_i = counts[i]
            p_rel = pos_all[cursor : cursor + n_i]
            cursor += n_i
            p_ini = at.positions.astype(np.float64)
            # Remove tiny rigid drift if any
            p_rel = p_rel - np.mean(p_rel - p_ini, axis=0, keepdims=True)
            disp_mag = np.linalg.norm(p_rel - p_ini, axis=1)
            sig_hyd = float(np.trace(stress_all[i]) / 3.0)

            n_host = 32 - int(sp["n_sol"]) - int(sp["n_vac"])
            gallery_out.append({
                "pair": f"{sp['host']}-{sp['solute']}",
                "gallery_group": sp["gallery_group"],
                "split": sp["split"],
                "regime": sp["regime"],
                "host": sp["host"],
                "solute": sp["solute"],
                "n_host": n_host,
                "n_sol": int(sp["n_sol"]),
                "n_vac": int(sp["n_vac"]),
                "eps_v": float(sp["eps_v"]),
                "gamma": float(sp["gamma"]),
                "B0_host_GPa": float(elem_props[sp["host"]]["B0_GPa"]),
                "sigma_hooke_GPa": float(sp["sigma_hooke_GPa"]),
                "sigma_hyd_GPa": round(sig_hyd, 3),
                "anharmonic_drop_GPa": round(float(sp["sigma_hooke_GPa"]) - sig_hyd, 3),
                "relax_energy_meV_atom": float(sp["relax_energy_meV_atom"]),
                "max_disp_A": round(float(np.max(disp_mag)), 4),
                "cell": np.round(np.array(at.get_cell(), dtype=np.float64), 4).tolist(),
                "symbols": list(at.get_chemical_symbols()),
                "pos_init": np.round(p_ini, 4).tolist(),
                "pos_relaxed": np.round(p_rel, 4).tolist(),
                "vac_positions": vacs,
            })

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(gallery_out, fh, indent=2)
    print(f"[GALLERY] Exported {len(gallery_out)} 3D relaxed crystal structures -> {out_path}", flush=True)


if __name__ == "__main__":
    if "--dry-check" in sys.argv:
        res = json.load(open(os.path.join(ROOT, "results", "alchemi_rsi_results.json")))
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "alchemi_mace_alloy_world.jsonl")) if l.strip()]
        sel = select_24_gallery_records(rows, res["element_mace_constants"])
        for idx, s in enumerate(sel, 1):
            nh = 32 - s["n_sol"] - s["n_vac"]
            v_str = f"V{s['n_vac']}" if s["n_vac"] > 0 else ""
            print(
                f"{idx:2d}. [{s['gallery_group']:20s}] {s['host']}{nh}{s['solute']}{s['n_sol']}{v_str:3s} | "
                f"eps={s['eps_v']:.3f}, gam={s['gamma']:.3f} | sig={s['sigma_hyd_GPa']:5.1f} GPa | drop={s['anharmonic_drop_GPa']:5.1f} GPa"
            )
    else:
        relax_and_export_24()
