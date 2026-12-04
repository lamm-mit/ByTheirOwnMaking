#!/usr/bin/env python3
"""
Programmatically generates LaTeX rows for Supplementary Table S8 directly from stored JSON results
and `results/static_refit_840_metrics.json` (zero hand-typed numbers; resolves B1, B2, B3, F1, F2).
"""
from __future__ import annotations

import json
import os
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

v4 = json.load(open(os.path.join(ROOT_DIR, "results/swarm_scaling_1_to_128_v4_complete.json")))["runs"]
v5 = json.load(open(os.path.join(ROOT_DIR, "results/emergent_role_differentiation_v5_complete.json")))["runs"]
v5_sc = json.load(open(os.path.join(ROOT_DIR, "results/emergent_scarcity_branched_64_results.json")))["runs"]
v6_t64 = json.load(open(os.path.join(ROOT_DIR, "results/individual_64lora_64traits_v6_results.json")))["runs"]
v6_s64 = json.load(open(os.path.join(ROOT_DIR, "results/individual_64lora_notrunk_v6_results.json")))["runs"]
v6_t128 = json.load(open(os.path.join(ROOT_DIR, "results/individual_128lora_trunk_10rnd_v6_results.json")))["runs"]
v6_s128 = json.load(open(os.path.join(ROOT_DIR, "results/individual_128lora_notrunk_10rnd_v6_results.json")))["runs"]
v7_128 = json.load(open(os.path.join(ROOT_DIR, "results/overnight_v7_N128_R48_results.json")))["runs"]
v7_256 = json.load(open(os.path.join(ROOT_DIR, "results/overnight_v7_N256_R32_results.json")))["runs"]
refit_db = json.load(open(os.path.join(ROOT_DIR, "results/static_refit_840_metrics.json")))["runs"]


def format_row(label_tex: str, scale_tex: str, store: dict, key: str, is_v4: bool = False, use_last8: bool = False, footnote: str = "") -> str:
    r = store[key]
    act = r["trajectory"][1:]
    end = act[-1]
    n_ag = int(r.get("n_agents", int(key.split("__N")[1].split("_")[0])))

    full_steps = [s for s in act if s.get("is_full_280_neural_eval", True)] or act
    u_end = full_steps[-1]["u_perp"]
    neu_sv_end = float(u_end["mae_joint_GPa"])
    neu_sv_min = min(float(s["u_perp"]["mae_joint_GPa"]) for s in full_steps)
    neu_de_end = float(u_end["mae_dE_meV"])

    if "unverified_consensus" in key:
        return (
            f"{label_tex} & {scale_tex} & --- & --- & --- & --- & "
            f"${neu_sv_end:.2f}$ (${neu_sv_min:.2f}$) & ${neu_de_end:.1f}$ & --- & --- \\\\"
        )

    r2_end = float(end["law_r2"])
    r2_pk = max(float(s["law_r2"]) for s in act)
    if use_last8:
        tail = [float(s["law_r2"]) for s in act[-8:]]
        live_col = f"${np.mean(tail):.3f}\\pm{np.std(tail):.3f}$ [${r2_end:.3f}$]{footnote}"
    else:
        live_col = f"${r2_end:.3f}${footnote}"

    cv_steps = [s for s in act if s.get("ood_law", {}).get("cv_r2") is not None]
    if cv_steps:
        best_cv = max(cv_steps, key=lambda s: float(s["ood_law"]["cv_r2"]))
        r2_cv = float(best_cv["law_r2"])
        cv_rnd = int(best_cv["round"])
        cv_pk_col = f"${r2_cv:.3f}_{{\\mathrm{{R{cv_rnd}}}}}$ (${r2_pk:.3f}$)"
        sv_cv = best_cv.get("ood_law_mae_GPa", best_cv.get("ood_law", {}).get("ood_law_mae_GPa"))
        sv_cv_str = f"${float(sv_cv):.2f}$" if sv_cv is not None else "---"
    else:
        cv_pk_col = f"--- (${r2_pk:.3f}$)"
        sv_end = end.get("ood_law_mae_GPa")
        sv_cv_str = f"${float(sv_end):.2f}_{{\\mathrm{{R{int(end['round'])}}}}}$" if sv_end is not None else "---"

    n_disc = len(r.get("discovered_descriptors", [])) + len(r.get("discovered_invariants", []))
    rf = refit_db[key]
    if n_disc > 0:
        refit_col = f"${rf['refit_r2_3d']:.3f}$ (${rf['refit_nmae_3d']:.3f}$)"
        sv_rf_str = f"${rf['refit_mae_stress_GPa']:.2f}$"
    else:
        refit_col = f"${rf['refit_r2_3d']:.3f}$ (${rf['refit_nmae_3d']:.3f}$, 0 terms)"
        sv_rf_str = f"${rf['refit_mae_stress_GPa']:.2f}$"

    law_sv_col = f"{sv_cv_str} / {sv_rf_str}"

    # Behavioral N_eff: report stored n_eff_total and measured MICRO+THEO component!
    neff_tot = float(end["n_eff_total"])
    bd = end.get("n_eff_breakdown")
    if bd and "micro" in bd and "theo" in bd:
        mt_val = float(bd["micro"]) + float(bd["theo"])
        beh_col = f"${neff_tot:.1f}$ (${mt_val:.1f}$)"
    elif is_v4:
        ep_fixed = 2 * max(1, n_ag // 8)
        mt_val = max(0.0, neff_tot - ep_fixed)
        beh_col = f"${neff_tot:.1f}^*$ (${mt_val:.1f}$)"
    else:
        beh_col = f"${neff_tot:.1f}$"

    # Weight N_eff^W
    pw = end.get("personal_weight_geometry", {})
    if "n_eff_personal_weights" in pw:
        w_col = f"${float(pw['n_eff_personal_weights']):.1f}/{n_ag}$"
    else:
        w_col = "---"

    return (
        f"{label_tex} & {scale_tex} & {live_col} & {cv_pk_col} & {refit_col} & "
        f"{law_sv_col} & ${neu_sv_end:.2f}$ (${neu_sv_min:.2f}$) & ${neu_de_end:.1f}$ & {beh_col} & {w_col} \\\\"
    )


BLOCK_I = [
    ("\\textbf{Distilled Trunk ($20{+}4$) + $128$ Orth.\\ LoRAs ($r{=}8$) + BIC Prune}", "$N{=}128, 48\\mathrm{R}$", v7_128, "overnight_v7_trunk_persr8_prune1__N128_R48_s101", False, True, "$^{\\dagger}$"),
    ("\\textbf{Distilled Trunk ($20{+}4$) + $256$ Orth.\\ LoRAs ($r{=}8$) + BIC Prune}", "$N{=}256, 32\\mathrm{R}$", v7_256, "overnight_v7_trunk_persr8_prune1__N256_R32_s101", False, True, "$^{\\dagger}$"),
    ("Pre-Assigned $1{:}3{:}3{:}1$ Guilds + Shared Orth.\\ Trunk", "$N{=}128, 6\\mathrm{R}$", v4, "specialized_orth_lora__N128_s101", True, False, ""),
    ("Unpruned Shared Trunk + $128$ Personal LoRAs ($r{=}4$)", "$N{=}128, 10\\mathrm{R}$", v6_t128, "indiv64_trunk_and_64lora_64traits__N128_s101", False, False, ""),
    ("Homogeneous Clones + Shared Orth.\\ Trunk", "$N{=}128, 6\\mathrm{R}$", v4, "homogeneous_clones_orth_lora__N128_s101", True, False, ""),
    ("Self-Selected Roles + Unified Shared Brain", "$N{=}128, 6\\mathrm{R}$", v5, "emergent_stigmergic_orth_lora__N128_s101", False, False, ""),
    ("$128$ Siloed Personal LoRAs + Traits (no trunk, unpruned)", "$N{=}128, 10\\mathrm{R}$", v6_s128, "indiv64_pure_64lora_no_trunk_64traits__N128_s101", False, False, "$^{\\ddagger}$"),
]

BLOCK_II = [
    ("Pre-Assigned $1{:}3{:}3{:}1$ Guilds + Shared Orth.\\ Trunk", "$N{=}64, 6\\mathrm{R}$", v4, "specialized_orth_lora__N064_s101", True, False, ""),
    ("Homogeneous Clones + Shared Orth.\\ Trunk", "$N{=}64, 6\\mathrm{R}$", v4, "homogeneous_clones_orth_lora__N064_s101", True, False, ""),
    ("Self-Selected Roles + 4-Guild Branched LoRA", "$N{=}64, 6\\mathrm{R}$", v5, "emergent_specialized_weights_lora__N064_s101", False, False, ""),
    ("Scarcity Whiteboard + 4-Guild Branched LoRA", "$N{=}64, 6\\mathrm{R}$", v5_sc, "emergent_scarcity_branched_orth_lora__N064_s101", False, False, ""),
    ("Unpruned Shared Trunk + $64$ Personal LoRAs ($r{=}4$)", "$N{=}64, 6\\mathrm{R}$", v6_t64, "indiv64_trunk_and_64lora_64traits__N064_s101", False, False, ""),
    ("$64$ Siloed Personal LoRAs + Traits (no shared trunk)", "$N{=}64, 6\\mathrm{R}$", v6_s64, "indiv64_pure_64lora_no_trunk_64traits__N064_s101", False, False, "$^{\\ddagger}$"),
    ("Self-Selected Roles + Unified Shared Brain", "$N{=}64, 6\\mathrm{R}$", v5, "emergent_stigmergic_orth_lora__N064_s101", False, False, ""),
    ("Isolated Agents Control (\\texttt{ALCHEMI} on, no whiteboard)", "$N{=}64, 6\\mathrm{R}$", v5, "emergent_no_board_orth_lora__N064_s101", False, False, ""),
    ("Consensus Self-Play (law discovery \\& \\texttt{ALCHEMI} disabled)", "$N{=}64, 6\\mathrm{R}$", v4, "unverified_consensus_no_alchemi__N064_s101", True, False, ""),
]


def main() -> None:
    print("% --- AUTO-GENERATED BY scripts/generate_si_table_s8.py ---")
    print("\\multicolumn{10}{@{}l}{\\emph{Block I --- Large-scale \\& deep-horizon runs ($N = 128\\text{--}256$; for $32\\text{--}48\\mathrm{R}$ runs, Live column shows Last-$8$ mean $\\pm$ SD [End-of-run])}} \\\\")
    for args in BLOCK_I:
        print(format_row(*args))
    print("\\midrule")
    print("\\multicolumn{10}{@{}l}{\\emph{Block II --- Controlled $N = 64$ architecture, self-selection, and whiteboard/oracle ablations ($T = 6$ rounds)}} \\\\")
    for args in BLOCK_II:
        print(format_row(*args))


if __name__ == "__main__":
    main()
