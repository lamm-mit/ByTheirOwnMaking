#!/usr/bin/env python3
"""
SwarmWorld Network-Science & Co-Evolution Movie/Figure Renderer for Experiment v7
(`N = 128 x 48 Rounds` and `N = 256 x 32 Rounds`).

Generates TWO complementary animations (both `.mp4` H.264 and `.gif`) + static summary plates for each run:
  1. `Anim_SwarmWorld_Network_<tag>.{mp4,gif}` + `Fig_SwarmWorld_Network_<tag>.{png,pdf}`:
     - Left Arena: Dynamic Force-Directed Multiplex Agent Network (`N = 128` or `N = 256` nodes)
       combining Personal LoRA weight-space cosine coupling `cos(dW_i, dW_j)`, 8D phenotypic trait
       similarity, charter lexical overlap, and directed cross-guild epistemic citation arrows
       (`EXP -> MICRO -> THEO -> PRED`, including exact `phi_k -> psi_m` AST citations & Hall-of-Fame hubs).
     - Top-Right: Live Network Science Topology (`Newman Modularity Q(t)`, `Clustering C(t)`, `W-N_eff(t)/N`).
     - Middle-Right: Live `4 x 4` Inter-Guild Epistemic & Synaptic Interaction Flux Matrix.
     - Bottom-Right: Live Zero-Hint Symbolic Law `R^2(t)` (`280` Locked OOD & `560` Extreme-OOD) + Pruning Ticker.

  2. `Anim_CoEvolution_<tag>.{mp4,gif}` + `Fig_CoEvolution_<tag>.{png,pdf}`:
     - Upgraded `v7` 4-panel static plate (with `N x (T+1)` Evolution Kymograph, `N x N` Weight Cosine Matrix,
       Simplex Flow, and Spectral Weight Subspace) + smooth side-by-side Trait & LoRA Weight movie.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_agy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROLE_ORDER = ["EXP", "MICRO", "THEO", "PRED"]
ROLE_COLORS = {
    "EXP":   "#D35400",  # vibrant terracotta orange
    "MICRO": "#117A65",  # deep mineral emerald
    "THEO":  "#1F618D",  # royal sapphire blue
    "PRED":  "#7D3C98",  # deep amethyst purple
}
ROLE_SHORT = {
    "EXP":   "EXP (Protocols)",
    "MICRO": "MICRO (3D Probes)",
    "THEO":  "THEO (Laws)",
    "PRED":  "PRED (Neural)",
}

# Soft quadrant anchors in unit disk so guilds have readable compass orientation while spring physics dominates
GUILD_ANCHORS = {
    "EXP":   np.array([-0.62,  0.52], dtype=np.float64),
    "MICRO": np.array([ 0.62,  0.52], dtype=np.float64),
    "THEO":  np.array([ 0.62, -0.52], dtype=np.float64),
    "PRED":  np.array([-0.62, -0.52], dtype=np.float64),
}

SIMPLEX_CORNERS = np.array([
    [-1.00,  0.00],  # EXP
    [ 0.00,  1.00],  # MICRO
    [ 1.00,  0.00],  # THEO
    [ 0.00, -1.00],  # PRED
], dtype=np.float64)


# ==============================================================================
# 1. Data Reconstruction: Interpolated Weight Cosines, Epistemic Citations & Metrics
# ==============================================================================

def reconstruct_cosine_matrices_all_rounds(traj: list[dict[str, Any]], n_ag: int) -> np.ndarray:
    """
    Reconstructs `[T+1, N, N]` Personal LoRA cosine matrices across all rounds,
    smoothly interpolating intermediate rounds where `cos_matrix_64x64` was omitted (`[]`).
    """
    n_steps = len(traj)
    C_all = np.zeros((n_steps, n_ag, n_ag), dtype=np.float64)
    known_idx: list[int] = []
    for t_i, step in enumerate(traj):
        cm = step.get("cos_matrix_64x64", [])
        if cm and len(cm) == n_ag:
            arr = np.array(cm, dtype=np.float64)
            arr = 0.5 * (arr + arr.T)
            np.fill_diagonal(arr, 1.0)
            C_all[t_i] = arr
            known_idx.append(t_i)
    if not known_idx:
        for t_i in range(n_steps):
            C_all[t_i] = np.eye(n_ag, dtype=np.float64)
        return C_all

    for t_i in range(n_steps):
        if t_i in known_idx:
            continue
        prev_ks = [k for k in known_idx if k < t_i]
        next_ks = [k for k in known_idx if k > t_i]
        k0 = prev_ks[-1] if prev_ks else next_ks[0]
        k1 = next_ks[0] if next_ks else prev_ks[-1]
        if k0 == k1:
            C_all[t_i] = C_all[k0]
        else:
            w = float(t_i - k0) / float(k1 - k0)
            C_all[t_i] = (1.0 - w) * C_all[k0] + w * C_all[k1]
            np.fill_diagonal(C_all[t_i], 1.0)
    return C_all


def parse_hall_of_fame_events(run_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Extracts every accepted discovery event `(rnd, agent_id, role, term_name, dbic)` from
    both `hall_of_fame_charters` and surviving `discovered_descriptors` / `discovered_invariants`.
    """
    events: dict[str, dict[str, Any]] = {}
    pat = re.compile(r"\[Rnd\s+(\d+)\s*\|\s*Agent\s+#(\d+)\s+(MICRO|THEO)\s*->\s*(phi_\d+|psi_\d+),\s*dBIC=\+?([0-9.]+)\]")
    for line in run_dict.get("hall_of_fame_charters", []):
        m = pat.search(line)
        if m:
            nm = m.group(4)
            events[nm] = {
                "name": nm,
                "rnd": int(m.group(1)),
                "agent_id": int(m.group(2)),
                "role": m.group(3),
                "dbic": float(m.group(5)),
                "code": "",
            }
    for d in run_dict.get("discovered_descriptors", []):
        nm = d["name"]
        events[nm] = {
            "name": nm,
            "rnd": int(d.get("gen_discovered", 1)),
            "agent_id": int(d.get("agent_id", 0)),
            "role": "MICRO",
            "dbic": float(d.get("delta_bic", 2.0)),
            "code": d.get("code", ""),
        }
    for x in run_dict.get("discovered_invariants", []):
        nm = x["name"]
        events[nm] = {
            "name": nm,
            "rnd": int(x.get("gen_discovered", 1)),
            "agent_id": int(x.get("agent_id", 0)),
            "role": "THEO",
            "dbic": float(x.get("delta_bic", 2.0)),
            "code": x.get("code", ""),
        }
    return sorted(events.values(), key=lambda e: (e["rnd"], e["name"]))


def build_multiplex_network_trajectory(run_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Precomputes for every round `t = 0 .. T`:
      - Node roles, fitnesses, active discovery status, cumulative hub scores
      - Weighted undirected coupling matrix `W_syn[t]` (`[N, N]`)
      - Directed cross-guild epistemic flow edges `E_dir[t]` (`list[(u, v, weight, kind)]`)
      - `4 x 4` inter-guild interaction flux matrix `Flux4x4[t]`
      - Exact Network-Science metrics: Newman Modularity `Q(t)`, Weighted Clustering `C(t)`, `W_Neff(t)/N`
      - Smooth force-directed node coordinates `Pos[t]` (`[T+1, N, 2]`)
    """
    traj = run_dict["trajectory"]
    n_steps = len(traj)
    n_rounds = n_steps - 1
    Z_all = np.array([step["trait_vectors_64x8"] for step in traj], dtype=np.float64)
    n_ag = Z_all.shape[1]
    C_lora = reconstruct_cosine_matrices_all_rounds(traj, n_ag)

    disc_events = parse_hall_of_fame_events(run_dict)
    # Track active terms across rounds accounting for `pruned_this_round`!
    events_by_rnd: dict[int, list[dict[str, Any]]] = {}
    for ev in disc_events:
        events_by_rnd.setdefault(ev["rnd"], []).append(ev)

    roles_t: list[list[str]] = []
    fitness_t = np.zeros((n_steps, n_ag), dtype=np.float64)
    cum_hub = np.zeros((n_steps, n_ag), dtype=np.float64)
    active_hub_agents_t: list[set[int]] = []
    new_disc_agents_t: list[set[int]] = []
    W_syn_t = np.zeros((n_steps, n_ag, n_ag), dtype=np.float64)
    dir_edges_t: list[list[tuple[int, int, float, str]]] = []
    flux_4x4_t = np.zeros((n_steps, 4, 4), dtype=np.float64)
    modularity_Q = np.zeros(n_steps, dtype=np.float64)
    clustering_C = np.zeros(n_steps, dtype=np.float64)
    neff_frac = np.zeros(n_steps, dtype=np.float64)

    active_terms: dict[str, dict[str, Any]] = {}
    stop_words = {"the", "and", "with", "for", "from", "using", "across", "into", "that", "this", "only", "valid"}

    for t_i, step in enumerate(traj):
        log_map = {int(a["agent_id"]): a for a in step.get("agents_round_log", [])}
        r_list = []
        tok_sets: list[set[str]] = []
        for i in range(n_ag):
            if i in log_map:
                r_i = log_map[i]["role"]
                fitness_t[t_i, i] = float(log_map[i].get("fitness", 0.0))
                ch = str(log_map[i].get("charter", "")).lower()
                toks = {w for w in re.findall(r"[a-z_][a-z0-9_]{2,}", ch) if w not in stop_words}
            else:
                r_i = ROLE_ORDER[int(np.argmax(Z_all[t_i, i, :4]))]
                toks = set()
            r_list.append(r_i)
            tok_sets.append(toks)
        roles_t.append(r_list)

        if t_i > 0:
            cum_hub[t_i] = 0.90 * cum_hub[t_i - 1] + 0.35 * np.clip(fitness_t[t_i], 0.0, 6.0)

        # Update active discovered basis terms & apply Backward-BIC pruning
        new_aids: set[int] = set()
        for ev in events_by_rnd.get(t_i, []):
            active_terms[ev["name"]] = ev
            if 0 <= ev["agent_id"] < n_ag:
                new_aids.add(ev["agent_id"])
                cum_hub[t_i, ev["agent_id"]] += 2.2
        pruned_info = step.get("pruned_this_round", {})
        for p_nm in pruned_info.get("pruned_descs", []) + pruned_info.get("pruned_invs", []):
            active_terms.pop(p_nm, None)

        act_aids = {int(ev["agent_id"]) for ev in active_terms.values() if 0 <= int(ev["agent_id"]) < n_ag}
        active_hub_agents_t.append(act_aids)
        new_disc_agents_t.append(new_aids)

        # 1) Undirected Synaptic + Phenotypic + Charter Coupling Matrix `W`
        Z_t = Z_all[t_i]
        dZ2 = np.sum((Z_t[:, None, :] - Z_t[None, :, :]) ** 2, axis=-1)
        A_trait = np.exp(-dZ2 / 0.32)
        if t_i == 0:
            A_lora = np.zeros((n_ag, n_ag), dtype=np.float64)
        else:
            c_raw = C_lora[t_i].copy()
            np.fill_diagonal(c_raw, 0.0)
            # Standardize positive cosine alignment above round median so true specialist tribes pop cleanly
            q60 = float(np.percentile(c_raw, 60))
            sd_c = float(np.std(c_raw)) + 1e-6
            A_lora = np.clip((c_raw - q60) / (2.2 * sd_c), 0.0, 1.0)

        A_lex = np.zeros((n_ag, n_ag), dtype=np.float64)
        if any(tok_sets):
            for i in range(n_ag):
                if not tok_sets[i]:
                    continue
                for j in range(i + 1, n_ag):
                    if tok_sets[j]:
                        inter = len(tok_sets[i] & tok_sets[j])
                        if inter > 0:
                            jac = inter / float(len(tok_sets[i] | tok_sets[j]))
                            A_lex[i, j] = A_lex[j, i] = jac

        W = 0.52 * A_lora + 0.33 * A_trait + 0.15 * A_lex
        np.fill_diagonal(W, 0.0)
        W_syn_t[t_i] = W

        # 2) Newman Modularity `Q(t)` w.r.t. Emergent Guild Partition & Weighted Clustering `C(t)`
        two_m = float(np.sum(W))
        if two_m > 1e-8:
            deg = np.sum(W, axis=1)
            same_role = (np.array(r_list)[:, None] == np.array(r_list)[None, :]).astype(np.float64)
            Q_val = float(np.sum((W - np.outer(deg, deg) / two_m) * same_role) / two_m)
            # Keep top-6 neighbors per node to compute sparse local clustering coefficient cleanly
            k_nn = min(8, max(3, n_ag // 16))
            A_bin = np.zeros_like(W)
            top_nb = np.argsort(-W, axis=1)[:, :k_nn]
            rows_idx = np.arange(n_ag)[:, None]
            A_bin[rows_idx, top_nb] = 1.0
            A_bin = np.maximum(A_bin, A_bin.T)
            deg_b = np.sum(A_bin, axis=1)
            tri = np.einsum("ij,jk,ki->i", A_bin, A_bin, A_bin)
            denom_c = deg_b * (deg_b - 1.0)
            valid_c = denom_c > 0
            C_val = float(np.mean(tri[valid_c] / denom_c[valid_c])) if np.any(valid_c) else 0.0
        else:
            Q_val, C_val = 0.0, 0.0

        modularity_Q[t_i] = Q_val
        clustering_C[t_i] = C_val
        w_neff = float(step.get("personal_weight_geometry", {}).get("n_eff_personal_weights", 1.0 if t_i == 0 else n_ag * 0.5))
        neff_frac[t_i] = min(1.0, w_neff / float(n_ag))

        # 3) Directed Cross-Guild Epistemic Flow Edges `E_dir[t]` (`EXP -> MICRO -> THEO -> PRED`)
        d_edges: list[tuple[int, int, float, str]] = []
        if t_i > 0:
            active_phis = [ev for ev in active_terms.values() if ev["role"] == "MICRO" and 0 <= ev["agent_id"] < n_ag]
            active_psis = [ev for ev in active_terms.values() if ev["role"] == "THEO" and 0 <= ev["agent_id"] < n_ag]

            exp_winners = sorted(
                [i for i in range(n_ag) if r_list[i] == "EXP" and fitness_t[t_i, i] >= 1.2],
                key=lambda i: fitness_t[t_i, i], reverse=True,
            )[:4]
            pred_elites = sorted(
                [i for i in range(n_ag) if r_list[i] == "PRED"],
                key=lambda i: fitness_t[t_i, i], reverse=True,
            )[:4]
            mic_targets = [ev["agent_id"] for ev in active_phis[-4:]] or sorted(
                [i for i in range(n_ag) if r_list[i] == "MICRO"], key=lambda i: fitness_t[t_i, i], reverse=True
            )[:3]

            # (a) EXP high-surprise crystal protocols -> MICRO probe inventors
            for e_id in exp_winners[:3]:
                for m_id in mic_targets[:2]:
                    if e_id != m_id:
                        d_edges.append((e_id, m_id, 0.65, "EXP->MICRO"))

            # (b) Exact AST `phi_k -> psi_m` citations + active MICRO -> THEO synthesis links
            cited_pairs: set[tuple[int, int]] = set()
            for psi_ev in active_psis:
                t_aid = psi_ev["agent_id"]
                code_s = psi_ev.get("code", "")
                matched_any = False
                for phi_ev in active_phis:
                    if phi_ev["name"] in code_s and phi_ev["agent_id"] != t_aid:
                        pair = (phi_ev["agent_id"], t_aid)
                        if pair not in cited_pairs:
                            cited_pairs.add(pair)
                            d_edges.append((phi_ev["agent_id"], t_aid, 1.0, "MICRO->THEO"))
                        matched_any = True
                if not matched_any and active_phis:
                    src_m = active_phis[-1]["agent_id"]
                    if src_m != t_aid and (src_m, t_aid) not in cited_pairs:
                        cited_pairs.add((src_m, t_aid))
                        d_edges.append((src_m, t_aid, 0.85, "MICRO->THEO"))

            # (c) Active MICRO/THEO symbolic basis -> top PRED constitutive predictors
            law_hubs = ([ev["agent_id"] for ev in active_psis[-3:]] + [ev["agent_id"] for ev in active_phis[-2:]])[:4]
            for h_id in law_hubs:
                for p_id in pred_elites[:3]:
                    if h_id != p_id:
                        d_edges.append((h_id, p_id, 0.80, "LAW->PRED"))

        dir_edges_t.append(d_edges)

        # 4) `4 x 4` Inter-Guild Interaction Flux Matrix (combining synaptic top edges + epistemic directed flow)
        flx = np.zeros((4, 4), dtype=np.float64)
        role_idx_arr = np.array([ROLE_ORDER.index(r) for r in r_list], dtype=int)
        for g1 in range(4):
            m1 = (role_idx_arr == g1)
            for g2 in range(4):
                m2 = (role_idx_arr == g2)
                sub_w = W[np.ix_(m1, m2)]
                flx[g1, g2] = float(np.mean(sub_w)) if sub_w.size > 0 else 0.0
        for u, v, w_e, _ in d_edges:
            flx[role_idx_arr[u], role_idx_arr[v]] += 0.14 * w_e
        if np.max(flx) > 1e-8:
            flx = flx / np.max(flx)
        flux_4x4_t[t_i] = flx

    # 5) Smooth Continuous Force-Directed Network Layout `Pos[t]` (`[T+1, N, 2]`)
    rng_layout = np.random.default_rng(20261203)
    Pos = np.zeros((n_steps, n_ag, 2), dtype=np.float64)
    angles0 = np.linspace(0.0, 2.0 * math.pi, n_ag, endpoint=False)
    cur_p = 0.28 * np.column_stack([np.cos(angles0), np.sin(angles0)]) + rng_layout.normal(0.0, 0.05, size=(n_ag, 2))

    k_keep = 4 if n_ag <= 128 else 3
    k_spring = 0.16 if n_ag <= 128 else 0.115

    for t_i in range(n_steps):
        W = W_syn_t[t_i]
        # Sparsify W to top-`k_keep` mutual/strongest edges so layout shows crisp network clusters!
        W_sp = np.zeros_like(W)
        if t_i > 0:
            top_k = np.argsort(-W, axis=1)[:, :k_keep]
            for i in range(n_ag):
                for j in top_k[i]:
                    W_sp[i, j] = max(W_sp[i, j], W[i, j])
                    W_sp[j, i] = max(W_sp[j, i], W[i, j])
            for u, v, w_e, _ in dir_edges_t[t_i]:
                W_sp[u, v] += 0.35 * w_e
                W_sp[v, u] += 0.35 * w_e

        anchors = np.array([GUILD_ANCHORS[r] for r in roles_t[t_i]], dtype=np.float64)
        n_iter = 45 if t_i == 0 else 28
        step_lr = 0.045 if t_i == 0 else 0.032

        for _ in range(n_iter):
            diff = cur_p[:, None, :] - cur_p[None, :, :]  # [N, N, 2]
            dist2 = np.sum(diff * diff, axis=-1) + 1e-4
            dist = np.sqrt(dist2)
            # Short-range repulsion
            rep_mag = (k_spring * k_spring) / dist2
            np.fill_diagonal(rep_mag, 0.0)
            f_rep = np.sum((diff / dist[:, :, None]) * rep_mag[:, :, None], axis=1)
            f_rep = np.clip(f_rep, -0.35, 0.35)

            # Synaptic/epistemic spring attraction
            f_att = -np.sum(diff * W_sp[:, :, None], axis=1) * 0.22

            # Gentle compass-quadrant guild pull + radial containment inside disk `R <= 0.96`
            pull_strength = 0.10 if t_i == 0 else 0.22
            f_anc = pull_strength * (anchors - cur_p)
            rad = np.linalg.norm(cur_p, axis=1, keepdims=True)
            f_wall = np.where(rad > 0.88, -0.35 * (rad - 0.88) * (cur_p / (rad + 1e-8)), 0.0)

            disp = step_lr * (f_rep + f_att + f_anc) + f_wall
            disp = np.clip(disp, -0.06, 0.06)
            cur_p = cur_p + disp

        # Normalize gently so cloud fills `[-0.95, 0.95]^2` cleanly
        max_r = float(np.percentile(np.linalg.norm(cur_p, axis=1), 98))
        if max_r > 0.92:
            cur_p = cur_p * (0.90 / max_r)
        Pos[t_i] = cur_p.copy()

    return {
        "n_ag": n_ag,
        "n_rounds": n_rounds,
        "Z_all": Z_all,
        "C_lora": C_lora,
        "roles_t": roles_t,
        "fitness_t": fitness_t,
        "cum_hub": cum_hub,
        "active_hub_agents_t": active_hub_agents_t,
        "new_disc_agents_t": new_disc_agents_t,
        "W_syn_t": W_syn_t,
        "dir_edges_t": dir_edges_t,
        "flux_4x4_t": flux_4x4_t,
        "modularity_Q": modularity_Q,
        "clustering_C": clustering_C,
        "neff_frac": neff_frac,
        "Pos": Pos,
        "disc_events": disc_events,
    }


# ==============================================================================
# 2. Save Animation Helper (Fast Direct `ffmpeg` MP4 + Optimized GIF)
# ==============================================================================

def save_anim_mp4_and_gif(anim: FuncAnimation, fig: plt.Figure, out_prefix: str, fps: int = 15) -> None:
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    mp4_path = f"{out_prefix}.mp4"
    gif_path = f"{out_prefix}.gif"
    if shutil.which("ffmpeg"):
        writer_mp4 = FFMpegWriter(
            fps=fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"],
        )
        anim.save(mp4_path, writer=writer_mp4)
        print(f"Saved H.264 MP4 movie -> {mp4_path}", flush=True)
        # Convert MP4 -> high-quality palette GIF via ffmpeg (10x faster and cleaner than PillowWriter!)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", mp4_path,
                "-vf", f"fps={min(12, fps)},scale=1100:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192[p];[s1][p]paletteuse=dither=bayer",
                gif_path,
            ],
            check=False,
        )
        print(f"Saved palette-optimized GIF -> {gif_path}", flush=True)
    else:
        anim.save(gif_path, writer=PillowWriter(fps=min(12, fps)))
        print(f"Saved GIF -> {gif_path}", flush=True)
    plt.close(fig)


# ==============================================================================
# 3. Render SwarmWorld Network-Science Movie & Static Final-State Summary Plate
# ==============================================================================

def render_swarmworld_network(run_dict: dict[str, Any], net: dict[str, Any], out_anim_prefix: str, out_fig_prefix: str, static_only: bool = False) -> None:
    traj = run_dict["trajectory"]
    n_ag = net["n_ag"]
    n_rounds = net["n_rounds"]
    Pos = net["Pos"]
    W_syn_t = net["W_syn_t"]
    roles_t = net["roles_t"]
    cum_hub = net["cum_hub"]
    active_hubs_t = net["active_hub_agents_t"]
    new_disc_t = net["new_disc_agents_t"]
    dir_edges_t = net["dir_edges_t"]
    flux_t = net["flux_4x4_t"]
    mod_Q = net["modularity_Q"]
    clust_C = net["clustering_C"]
    neff_f = net["neff_frac"]

    xs_r = np.arange(n_rounds + 1, dtype=np.float64)
    law_r2_arr = np.array([float(s.get("law_r2", 0.028)) for s in traj], dtype=np.float64)
    ext_r2_arr = np.array([float(s.get("ext560_law_r2", s.get("law_r2", 0.025))) for s in traj], dtype=np.float64)
    pruned_rounds = [
        t_i for t_i, s in enumerate(traj)
        if s.get("pruned_this_round", {}).get("pruned_descs") or s.get("pruned_this_round", {}).get("pruned_invs")
    ]

    # Choose frames per round so total video length is a crisp ~16-22 seconds (`240-320` frames)
    fpr = 6 if n_rounds >= 36 else (8 if n_rounds >= 24 else 12)
    hold_end = 18
    t_grid = np.concatenate([
        np.linspace(0.0, float(n_rounds), n_rounds * fpr + 1, endpoint=True),
        np.full(hold_end, float(n_rounds)),
    ])

    def _interp(arr: np.ndarray, tv: float) -> np.ndarray:
        lo = int(math.floor(tv))
        hi = min(n_rounds, lo + 1)
        a = tv - lo
        s = a * a * (3.0 - 2.0 * a)
        return (1.0 - s) * arr[lo] + s * arr[hi]

    k_draw = 3 if n_ag <= 128 else 2

    def _draw_swarmworld_axes(fig_obj: plt.Figure, ax_net, ax_top, ax_mid, ax_bot, tv: float, show_suptitle: bool = True) -> None:
        ax_net.clear()
        ax_top.clear()
        ax_mid.clear()
        ax_bot.clear()

        r_idx = min(n_rounds, int(round(tv)))
        step_s = traj[r_idx]
        pos_now = _interp(Pos, tv)
        hub_now = _interp(cum_hub, tv)
        flx_now = _interp(flux_t, tv)
        cur_roles = roles_t[r_idx]
        cols_now = [ROLE_COLORS[r] for r in cur_roles]

        # --- LEFT ARENA: SwarmWorld Multiplex Interaction Graph ---
        ax_net.set_facecolor("#FAFBFD")
        for rad_ring in (0.45, 0.88):
            ax_net.add_patch(plt.Circle((0.0, 0.0), rad_ring, color="#E5E8EC", fill=False, ls="--", lw=0.9, zorder=0))
        ax_net.axhline(0.0, color="#EEF1F5", lw=0.9, zorder=0)
        ax_net.axvline(0.0, color="#EEF1F5", lw=0.9, zorder=0)

        quad_titles = [
            (-0.98,  0.96, "EXP Guild Sector\n(3D Crystal Protocols)", "left", "top", ROLE_COLORS["EXP"]),
            ( 0.98,  0.96, "MICRO Guild Sector\n(3D Order Parameters)", "right", "top", ROLE_COLORS["MICRO"]),
            ( 0.98, -0.96, "THEO Guild Sector\n(Symbolic Laws)", "right", "bottom", ROLE_COLORS["THEO"]),
            (-0.98, -0.96, "PRED Guild Sector\n(Constitutive Predictors)", "left", "bottom", ROLE_COLORS["PRED"]),
        ]
        for qx, qy, qtxt, qha, qva, qcol in quad_titles:
            ax_net.text(qx, qy, qtxt, ha=qha, va=qva, fontsize=8.3, color=qcol, fontweight="bold", alpha=0.88)

        # 1) Undirected Synaptic / Phenotypic Backbone (`LineCollection` for fast crisp rendering)
        W_now = _interp(W_syn_t, tv)
        segs_intra, cols_intra = [], []
        segs_inter, cols_inter = [], []
        if tv > 0.05:
            top_nb = np.argsort(-W_now, axis=1)[:, :k_draw]
            seen_e: set[tuple[int, int]] = set()
            w_max = float(np.percentile(W_now[W_now > 0], 96)) if np.any(W_now > 0) else 1.0
            for u in range(n_ag):
                for v in top_nb[u]:
                    if u == v:
                        continue
                    e_key = (min(u, v), max(u, v))
                    if e_key in seen_e or W_now[u, v] < 0.14:
                        continue
                    seen_e.add(e_key)
                    strength = float(np.clip(W_now[u, v] / max(0.2, w_max), 0.15, 1.0))
                    seg = [pos_now[u], pos_now[v]]
                    if cur_roles[u] == cur_roles[v]:
                        rgb = matplotlib.colors.to_rgb(ROLE_COLORS[cur_roles[u]])
                        segs_intra.append(seg)
                        cols_intra.append((*rgb, 0.12 + 0.24 * strength))
                    else:
                        segs_inter.append(seg)
                        cols_inter.append((0.42, 0.47, 0.53, 0.08 + 0.16 * strength))

        if segs_inter:
            ax_net.add_collection(LineCollection(segs_inter, colors=cols_inter, linewidths=0.75, zorder=1))
        if segs_intra:
            ax_net.add_collection(LineCollection(segs_intra, colors=cols_intra, linewidths=1.05, zorder=2))

        # 2) Directed Cross-Guild Epistemic Citation & Feature-Flow Arcs (`EXP -> MICRO -> THEO -> PRED`)
        arc_palette = {
            "EXP->MICRO": "#D35400",
            "MICRO->THEO": "#117A65",
            "LAW->PRED": "#1F618D",
        }
        for u, v, w_e, kind in dir_edges_t[r_idx][:22]:
            p_u, p_v = pos_now[u], pos_now[v]
            if float(np.linalg.norm(p_v - p_u)) < 0.04:
                continue
            arr = FancyArrowPatch(
                posA=(float(p_u[0]), float(p_u[1])),
                posB=(float(p_v[0]), float(p_v[1])),
                connectionstyle="arc3,rad=0.18",
                arrowstyle="-|>,head_length=5.2,head_width=3.1",
                color=arc_palette.get(kind, "#2C3E50"),
                lw=1.35 + 0.55 * w_e,
                alpha=0.68,
                zorder=4,
            )
            ax_net.add_patch(arr)

        # 3) Agent Nodes + Epistemic Hub Diamonds + New-Discovery Halo Rings
        base_s = 34.0 if n_ag <= 128 else 21.0
        node_sizes = base_s + (16.0 if n_ag <= 128 else 10.0) * np.clip(hub_now, 0.0, 5.5)
        ax_net.scatter(
            pos_now[:, 0], pos_now[:, 1],
            s=node_sizes, c=cols_now, edgecolors="white", linewidths=0.65, alpha=0.92, zorder=5,
        )

        act_hubs = sorted(active_hubs_t[r_idx])
        if act_hubs:
            ax_net.scatter(
                pos_now[act_hubs, 0], pos_now[act_hubs, 1],
                s=node_sizes[act_hubs] * 1.65,
                marker="D",
                c=[cols_now[i] for i in act_hubs],
                edgecolors="#1C2833",
                linewidths=1.25,
                zorder=6,
            )
            # Label top 6 epistemic hub agents cleanly without overlap
            top_lbl = sorted(act_hubs, key=lambda i: hub_now[i], reverse=True)[:6]
            for aid in top_lbl:
                ax_net.text(
                    pos_now[aid, 0] + 0.028, pos_now[aid, 1] + 0.028,
                    f"#{aid}",
                    fontsize=7.6, fontweight="bold", color="#1C2833",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#BDC3C7", alpha=0.86),
                    zorder=8,
                )

        new_aids = sorted(new_disc_t[r_idx])
        if new_aids:
            ax_net.scatter(
                pos_now[new_aids, 0], pos_now[new_aids, 1],
                s=node_sizes[new_aids] * 3.1,
                facecolors="none", edgecolors="#F39C12", linewidths=2.0, alpha=0.90, zorder=7,
            )

        rc_counts = {g: cur_roles.count(g) for g in ROLE_ORDER}
        # Compact Node-Size & Symbol Legend in lower-center margin inside arena
        h_s1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#566573", markersize=5.8, label="Size: Cumul. verified fitness")
        h_s2 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#117A65", markeredgecolor="#1C2833", markersize=6.8, label="Active law/probe hub")
        h_s3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#F39C12", markeredgewidth=1.6, markersize=7.8, label="New discovery")
        ax_net.legend(handles=[h_s1, h_s2, h_s3], loc="lower center", bbox_to_anchor=(0.50, 0.008), ncol=3,
                      fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", handletextpad=0.35, columnspacing=0.9)
        ax_net.set_xlim(-1.05, 1.05)
        ax_net.set_ylim(-1.08, 1.05)
        ax_net.set_xticks([])
        ax_net.set_yticks([])
        for sp in ax_net.spines.values():
            sp.set_color("#D5D8DC")
            sp.set_linewidth(1.1)
        ax_net.set_title(
            f"a  SwarmWorld Multiplex Agent Network ({n_ag} Agents: E={rc_counts['EXP']}, M={rc_counts['MICRO']}, "
            f"T={rc_counts['THEO']}, P={rc_counts['PRED']})",
            loc="left", fontsize=10.3, fontweight="bold", pad=7,
        )

        # --- TOP-RIGHT PANEL: Network Science Topology Evolution ---
        mask_t = xs_r <= tv + 1e-6
        xs_sub = np.append(xs_r[mask_t], tv) if tv > xs_r[mask_t][-1] else xs_r[mask_t]

        def _curve_upto(arr_1d: np.ndarray) -> np.ndarray:
            vals = arr_1d[mask_t]
            if tv > xs_r[mask_t][-1]:
                vals = np.append(vals, float(_interp(arr_1d[:, None], tv)[0]))
            return vals

        q_sub = _curve_upto(mod_Q)
        c_sub = _curve_upto(clust_C)
        n_sub = _curve_upto(neff_f)

        ax_top.plot(xs_r, mod_Q, color="#1F618D", lw=1.0, alpha=0.18)
        ax_top.plot(xs_r, clust_C, color="#117A65", lw=1.0, alpha=0.18)
        ax_top.plot(xs_r, neff_f, color="#D35400", lw=1.0, alpha=0.18)

        ax_top.plot(xs_sub, n_sub, color="#D35400", lw=2.0, label=f"LoRA Weight Rank $N_{{\\mathrm{{eff}}}}/N$ ({n_sub[-1]:.2f})")
        ax_top.plot(xs_sub, c_sub, color="#117A65", lw=1.9, label=f"Clustering Coeff. $C(t)$ ({c_sub[-1]:.2f})")
        ax_top.plot(xs_sub, q_sub, color="#1F618D", lw=2.0, label=f"Composite Modularity $Q(t)$ ({q_sub[-1]:+.2f})")
        ax_top.axvline(tv, color="#7F8C8D", ls=":", lw=1.0)
        ax_top.set_xlim(0, n_rounds)
        ax_top.set_ylim(-0.08, 1.06)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.set_ylabel("Network Metric", fontsize=8.6)
        ax_top.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), fontsize=7.4, frameon=True, framealpha=0.92)
        ax_top.set_title("b  Emergent Network Modularity, Clustering & Weight Rank", loc="left", fontsize=9.6, fontweight="bold", pad=5)

        # --- MIDDLE-RIGHT PANEL: 4 x 4 Directed Inter-Guild Interaction Flux ---
        im = ax_mid.imshow(flx_now, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax_mid.set_xticks(range(4))
        ax_mid.set_yticks(range(4))
        ax_mid.set_xticklabels(ROLE_ORDER, fontsize=8.2, fontweight="bold")
        ax_mid.set_yticklabels(ROLE_ORDER, fontsize=8.2, fontweight="bold")
        ax_mid.set_xlabel("Target Guild (Receiver)", fontsize=8.3)
        ax_mid.set_ylabel("Source Guild", fontsize=8.3)
        for gi in range(4):
            for gj in range(4):
                v_ij = float(flx_now[gi, gj])
                ax_mid.text(
                    gj, gi, f"{v_ij:.2f}",
                    ha="center", va="center", fontsize=7.8,
                    color="white" if v_ij > 0.58 else "#1C2833", fontweight="bold" if gi != gj and v_ij > 0.35 else "normal",
                )
        ax_mid.set_title("c  Inter-Guild Synaptic & Epistemic Flux Matrix $F_{g\\to g'}(t)$", loc="left", fontsize=9.6, fontweight="bold", pad=5)

        # --- BOTTOM-RIGHT PANEL: Collective Symbolic Law R^2 + Pruning Trajectory ---
        l_sub = _curve_upto(law_r2_arr)
        e_sub = _curve_upto(ext_r2_arr)
        ax_bot.plot(xs_r, law_r2_arr, color="#117A65", lw=1.0, alpha=0.18)
        ax_bot.plot(xs_r, ext_r2_arr, color="#7D3C98", lw=1.0, alpha=0.18, ls="--")
        for pr_r in pruned_rounds:
            if pr_r <= tv + 1e-6:
                ax_bot.axvline(pr_r, color="#E67E22", lw=0.8, alpha=0.28, zorder=1)

        ax_bot.plot(xs_sub, l_sub, color="#117A65", lw=2.2, label=f"Locked 280-OOD Law $R^2$ ({l_sub[-1]:.3f})")
        ax_bot.plot(xs_sub, e_sub, color="#7D3C98", lw=1.8, ls="--", label=f"560-Supercell Extended-OOD $R^2$ ({e_sub[-1]:.3f})")
        ax_bot.axvline(tv, color="#7F8C8D", ls=":", lw=1.0)
        ax_bot.set_xlim(0, n_rounds)
        ax_bot.set_ylim(0.0, max(0.90, float(np.max(law_r2_arr)) + 0.06))
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        ax_bot.set_xlabel("Self-Organizing Discovery Round $t$", fontsize=8.6)
        ax_bot.set_ylabel("Discovered Law $R^2$", fontsize=8.6)
        ax_bot.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.90)
        n_phi_now = max(0, int(step_s.get("basis_dim", 5)) - 5)
        n_psi_now = int(step_s.get("n_invariants", 0))
        ax_bot.set_title(
            f"d  Collective Discovery Payoff  [Active Pruned Basis: {n_phi_now} Probes + {n_psi_now} Laws]",
            loc="left", fontsize=9.6, fontweight="bold", pad=5,
        )

        obs_n = int(step_s.get("n_observed_total", 80 + 32 * r_idx))
        law_sv = float(step_s.get("ood_law_mae_GPa", 6.89))
        neu_sv = float(step_s.get("u_perp", {}).get("mae_joint_GPa", 3.50))
        neu_de = float(step_s.get("u_perp", {}).get("mae_dE_meV", 110.0))
        if show_suptitle:
            fig_obj.suptitle(
                f"SwarmWorld Network Dynamics  |  N = {n_ag} Persistent Agents  |  Round {r_idx:02d}/{n_rounds} ({obs_n} 3D Supercells)  |  "
                f"Law R² = {l_sub[-1]:.3f} (Stress = {law_sv:.2f} GPa)  |  Neural Stress = {neu_sv:.2f} GPa (dE = {neu_de:.0f} meV)",
                fontsize=11.2, fontweight="bold", y=0.968,
            )

    # 1) Save Static Final-Round SwarmWorld Summary Plate (`PNG` + `PDF`, NO top banner title!)
    fig_s = plt.figure(figsize=(16.2, 8.8), dpi=200)
    gs_s = fig_s.add_gridspec(3, 2, width_ratios=[1.58, 1.0], wspace=0.22, hspace=0.40, left=0.04, right=0.975, top=0.945, bottom=0.065)
    ax_n_s = fig_s.add_subplot(gs_s[:, 0])
    ax_t_s = fig_s.add_subplot(gs_s[0, 1])
    ax_m_s = fig_s.add_subplot(gs_s[1, 1])
    ax_b_s = fig_s.add_subplot(gs_s[2, 1])
    _draw_swarmworld_axes(fig_s, ax_n_s, ax_t_s, ax_m_s, ax_b_s, float(n_rounds), show_suptitle=False)
    os.makedirs(os.path.dirname(out_fig_prefix) or ".", exist_ok=True)
    fig_s.savefig(f"{out_fig_prefix}.png", dpi=200)
    fig_s.savefig(f"{out_fig_prefix}.pdf")
    plt.close(fig_s)
    print(f"Saved static SwarmWorld network figure -> {out_fig_prefix}.{{png,pdf}}", flush=True)
    if static_only:
        return

    # 2) Render Full SwarmWorld Network Animation (`MP4` + `GIF`)
    fig_a = plt.figure(figsize=(15.2, 8.6), dpi=130)
    gs_a = fig_a.add_gridspec(3, 2, width_ratios=[1.58, 1.0], wspace=0.22, hspace=0.42, left=0.04, right=0.975, top=0.90, bottom=0.07)
    ax_n_a = fig_a.add_subplot(gs_a[:, 0])
    ax_t_a = fig_a.add_subplot(gs_a[0, 1])
    ax_m_a = fig_a.add_subplot(gs_a[1, 1])
    ax_b_a = fig_a.add_subplot(gs_a[2, 1])

    def _frame_fn(f_idx: int):
        _draw_swarmworld_axes(fig_a, ax_n_a, ax_t_a, ax_m_a, ax_b_a, float(t_grid[f_idx]))

    anim = FuncAnimation(fig_a, _frame_fn, frames=len(t_grid), interval=66)
    save_anim_mp4_and_gif(anim, fig_a, out_anim_prefix, fps=15)


# ==============================================================================
# 4. Render Trait + Personal LoRA Weight Co-Evolution Movie & Kymograph Plate
# ==============================================================================

def render_coevolution_kymograph_and_movie(run_dict: dict[str, Any], net: dict[str, Any], out_anim_prefix: str, out_fig_prefix: str, static_only: bool = False) -> None:
    traj = run_dict["trajectory"]
    n_ag = net["n_ag"]
    n_rounds = net["n_rounds"]
    Z_all = net["Z_all"]
    C_lora = net["C_lora"]
    roles_t = net["roles_t"]
    active_hubs_t = net["active_hub_agents_t"]

    XY_trait = Z_all[:, :, :4] @ SIMPLEX_CORNERS + 0.08 * np.stack([Z_all[:, :, 5] - 0.5, Z_all[:, :, 6] - 0.5], axis=-1)

    # Smooth spectral weight coordinates across all rounds using interpolated C_lora!
    def _double_center(M: np.ndarray) -> np.ndarray:
        return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + float(M.mean())

    C_final = C_lora[-1].copy()
    A_off = C_final.copy()
    np.fill_diagonal(A_off, 0.0)
    evals, evecs = np.linalg.eigh(_double_center(A_off))
    V_top = evecs[:, np.argsort(evals)[::-1][:2]]
    unit_final = V_top / (np.linalg.norm(V_top, axis=1, keepdims=True) + 1e-8)

    W_xy = np.zeros((n_rounds + 1, n_ag, 2), dtype=np.float64)
    for t_i, step in enumerate(traj):
        norms_t = np.array(step.get("personal_weight_geometry", {}).get("agent_frob_norms", [0.0] * n_ag), dtype=np.float64)
        if t_i == 0:
            norms_t = np.zeros(n_ag, dtype=np.float64)
        if np.max(norms_t) > 1e-6:
            C_t = C_lora[t_i].copy()
            np.fill_diagonal(C_t, 0.0)
            proj_t = np.einsum("ij,jk->ik", _double_center(C_t), V_top)
            pn = np.linalg.norm(proj_t, axis=1, keepdims=True)
            dirs_t = np.where(pn > 1e-7, proj_t / np.maximum(pn, 1e-7), unit_final)
            a_f = float(t_i) / float(max(1, n_rounds))
            blended = (1.0 - 0.55 * a_f) * dirs_t + (0.55 * a_f) * unit_final
            blended /= (np.linalg.norm(blended, axis=1, keepdims=True) + 1e-8)
            W_xy[t_i] = blended * norms_t[:, None]

    max_rad = max(0.5, float(np.max(np.linalg.norm(W_xy, axis=-1))) * 1.18)

    # Sort agents by final guild + Frobenius norm for Kymograph & N x N Cosine Matrix
    final_roles = roles_t[-1]
    final_norms = np.linalg.norm(W_xy[-1], axis=-1)
    sort_order = sorted(range(n_ag), key=lambda i: (ROLE_ORDER.index(final_roles[i]), -float(final_norms[i])))

    # 1) Static 4-Panel Co-Evolution & Kymograph Master Plate (NO top banner title!)
    fig = plt.figure(figsize=(16.4, 10.6), dpi=220)
    gs = fig.add_gridspec(2, 2, wspace=0.24, hspace=0.27, left=0.065, right=0.955, top=0.945, bottom=0.065)

    # Panel a: Simplex trajectories
    ax_a = fig.add_subplot(gs[0, 0])
    poly_closed = np.vstack([SIMPLEX_CORNERS, SIMPLEX_CORNERS[0]])
    ax_a.plot(poly_closed[:, 0], poly_closed[:, 1], color="#BDC3C7", lw=1.3, zorder=1)
    ax_a.axhline(0.0, color="#ECF0F1", lw=0.9, zorder=0)
    ax_a.axvline(0.0, color="#ECF0F1", lw=0.9, zorder=0)
    for cx, cy, c_txt, ha_v, va_v, c_col in [
        (-1.05, 0.0, "EXP", "right", "center", ROLE_COLORS["EXP"]),
        (0.0, 1.06, "MICRO", "center", "bottom", ROLE_COLORS["MICRO"]),
        (1.05, 0.0, "THEO", "left", "center", ROLE_COLORS["THEO"]),
        (0.0, -1.07, "PRED", "center", "top", ROLE_COLORS["PRED"]),
    ]:
        ax_a.text(cx, cy, c_txt, ha=ha_v, va=va_v, fontsize=9.0, color=c_col, fontweight="bold")
    hub_final = active_hubs_t[-1]
    for i in range(n_ag):
        is_h = (i in hub_final)
        ax_a.plot(XY_trait[:, i, 0], XY_trait[:, i, 1], color=ROLE_COLORS[final_roles[i]], lw=1.3 if is_h else 0.65, alpha=0.75 if is_h else 0.25)
        ax_a.scatter([XY_trait[-1, i, 0]], [XY_trait[-1, i, 1]], s=65 if is_h else 26, marker="D" if is_h else "o",
                     color=ROLE_COLORS[final_roles[i]], edgecolors="#1C2833" if is_h else "white", lw=0.9 if is_h else 0.45, zorder=5 if is_h else 4)
    ax_a.set_xlim(-1.35, 1.35)
    ax_a.set_ylim(-1.25, 1.25)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_xlabel("Guild Affinity $p_{\\mathrm{THEO}} - p_{\\mathrm{EXP}}$", fontsize=9.2)
    ax_a.set_ylabel("Guild Affinity $p_{\\mathrm{MICRO}} - p_{\\mathrm{PRED}}$", fontsize=9.2)
    ax_a.set_title(f"a  {n_ag}-Agent Phenotypic Guild-Simplex Trajectories (Rounds 0 to {n_rounds})", loc="left", fontsize=10.5, fontweight="bold")

    # Panel b: N-Agent x (T+1)-Round Evolution Kymograph
    ax_b = fig.add_subplot(gs[0, 1])
    kymo_rgb = np.zeros((n_ag, n_rounds + 1, 3), dtype=np.float64)
    for row_k, aid in enumerate(sort_order):
        for t_i in range(n_rounds + 1):
            dom_g = roles_t[t_i][aid]
            base_c = np.array(matplotlib.colors.to_rgb(ROLE_COLORS[dom_g]))
            conf = float(np.max(Z_all[t_i, aid, :4]))
            kymo_rgb[row_k, t_i] = (1.0 - 0.85 * conf) * np.ones(3) + (0.85 * conf) * base_c
    ax_b.imshow(kymo_rgb, aspect="auto", interpolation="nearest", extent=[-0.5, n_rounds + 0.5, n_ag - 0.5, -0.5])
    sorted_roles_final = [final_roles[i] for i in sort_order]
    cum_g = 0
    for g_nm in ROLE_ORDER:
        cnt_g = sorted_roles_final.count(g_nm)
        if cnt_g > 0 and cum_g + cnt_g < n_ag:
            ax_b.axhline(cum_g + cnt_g - 0.5, color="#1C2833", ls="--", lw=0.9, alpha=0.75)
        cum_g += cnt_g
    ax_b.set_xlabel("Discovery Round $t$", fontsize=9.2)
    ax_b.set_ylabel(f"Persistent Agent Row ($1 \\dots {n_ag}$, Guild-Sorted)", fontsize=9.2)
    ax_b.set_title(f"b  Spatiotemporal Specialization Kymograph ({n_ag} Agents × {n_rounds+1} Steps)", loc="left", fontsize=10.5, fontweight="bold")

    # Panel c: Option C1 — Robust Z-Scored Guild-Sorted N x N Personal LoRA Cosine Matrix!
    ax_c = fig.add_subplot(gs[1, 0])
    C_sorted = C_lora[-1][np.ix_(sort_order, sort_order)].copy()
    np.fill_diagonal(C_sorted, np.nan)
    off_v = C_sorted[np.isfinite(C_sorted)]
    med_c = float(np.median(off_v)) if off_v.size else 0.0
    iqr_c = (float(np.percentile(off_v, 75) - np.percentile(off_v, 25)) if off_v.size else 1.0) + 1e-8
    Z_mat = (C_sorted - med_c) / (iqr_c / 1.349)
    im_c = ax_c.imshow(Z_mat, cmap="RdBu_r", vmin=-2.2, vmax=3.0, aspect="equal", interpolation="nearest")
    cum_g = 0
    for g_nm in ROLE_ORDER:
        cnt_g = sorted_roles_final.count(g_nm)
        if cnt_g > 0:
            mid_g = cum_g + cnt_g / 2.0 - 0.5
            ax_c.text(-n_ag * 0.025, mid_g, g_nm, ha="right", va="center", fontsize=8.0, fontweight="bold", color=ROLE_COLORS[g_nm], clip_on=False)
            if cum_g + cnt_g < n_ag:
                ax_c.axhline(cum_g + cnt_g - 0.5, color="#1C2833", ls="--", lw=0.85, alpha=0.75)
                ax_c.axvline(cum_g + cnt_g - 0.5, color="#1C2833", ls="--", lw=0.85, alpha=0.75)
        cum_g += cnt_g
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.045, pad=0.03)
    cb_c.set_label("Alignment Z-Score $(\\cos(\\Delta W_i, \\Delta W_j) - \\mu)/\\sigma$", fontsize=8.6)
    ax_c.set_xlabel(f"Guild-Sorted Scientist Agents ($1 \\dots {n_ag}$)", fontsize=9.2)
    w_neff_end = traj[-1].get("personal_weight_geometry", {}).get("n_eff_personal_weights", 0.0)
    ax_c.set_title(f"c  Z-Scored {n_ag}×{n_ag} LoRA Alignment (Weight $N_{{\\mathrm{{eff}}}} = {w_neff_end:.1f} / {n_ag}$)", loc="left", fontsize=10.5, fontweight="bold")

    # Panel d: 2D Spectral Weight-Subspace Divergence
    ax_d = fig.add_subplot(gs[1, 1])
    for fr in (0.33, 0.66, 1.0):
        ax_d.add_patch(plt.Circle((0.0, 0.0), fr * (max_rad / 1.15), color="#EAECEE", fill=False, ls="--", lw=0.9, zorder=1))
    ax_d.axhline(0.0, color="#EAECEE", lw=0.9, zorder=0)
    ax_d.axvline(0.0, color="#EAECEE", lw=0.9, zorder=0)
    for i in range(n_ag):
        is_h = (i in hub_final)
        ax_d.plot(W_xy[:, i, 0], W_xy[:, i, 1], color=ROLE_COLORS[final_roles[i]], lw=1.3 if is_h else 0.65, alpha=0.75 if is_h else 0.25)
        ax_d.scatter([W_xy[-1, i, 0]], [W_xy[-1, i, 1]], s=65 if is_h else 26, marker="D" if is_h else "o",
                     color=ROLE_COLORS[final_roles[i]], edgecolors="#1C2833" if is_h else "white", lw=0.9 if is_h else 0.45, zorder=5 if is_h else 4)
    ax_d.set_xlim(-max_rad, max_rad)
    ax_d.set_ylim(-max_rad, max_rad)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_xlabel("Spectral Personal-LoRA Axis $\\xi_1(\\Delta W_i)$", fontsize=9.2)
    ax_d.set_ylabel("Spectral Personal-LoRA Axis $\\xi_2(\\Delta W_i)$", fontsize=9.2)
    ax_d.set_title(f"d  Personal LoRA Weight-Subspace Divergence ($r_{{\\mathrm{{personal}}}}={run_dict.get('r_personal', 8)}$)", loc="left", fontsize=10.5, fontweight="bold")

    os.makedirs(os.path.dirname(out_fig_prefix) or ".", exist_ok=True)
    fig.savefig(f"{out_fig_prefix}.png", dpi=220)
    fig.savefig(f"{out_fig_prefix}.pdf")
    plt.close(fig)
    print(f"Saved static 4-panel co-evolution figure -> {out_fig_prefix}.{{png,pdf}}", flush=True)
    if static_only:
        return

    # 2) Smooth Side-by-Side Co-Evolution Movie (`MP4` + `GIF`)
    fpr = 6 if n_rounds >= 36 else (8 if n_rounds >= 24 else 12)
    t_grid = np.concatenate([
        np.linspace(0.0, float(n_rounds), n_rounds * fpr + 1, endpoint=True),
        np.full(18, float(n_rounds)),
    ])

    def _interp_arr(arr: np.ndarray, tv: float) -> np.ndarray:
        lo = int(math.floor(tv))
        hi = min(n_rounds, lo + 1)
        a = tv - lo
        s = a * a * (3.0 - 2.0 * a)
        return (1.0 - s) * arr[lo] + s * arr[hi]

    fig_m, (ax_tr, ax_wt) = plt.subplots(1, 2, figsize=(14.0, 6.4), dpi=130)
    fig_m.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.12, wspace=0.22)

    def _draw_coev_frame(f_idx: int):
        ax_tr.clear()
        ax_wt.clear()
        tv = float(t_grid[f_idx])
        r_idx = min(n_rounds, int(round(tv)))
        step_s = traj[r_idx]

        xy_now = _interp_arr(XY_trait, tv)
        z_now = _interp_arr(Z_all, tv)
        w_now = _interp_arr(W_xy, tv)
        tail_ts = np.linspace(max(0.0, tv - 1.6), tv, 8)
        tail_xy = np.stack([_interp_arr(XY_trait, tt) for tt in tail_ts], axis=0)
        tail_w = np.stack([_interp_arr(W_xy, tt) for tt in tail_ts], axis=0)

        cur_roles = roles_t[r_idx]
        cols_now = [ROLE_COLORS[r] for r in cur_roles]
        s_now = (48 if n_ag <= 128 else 28) + 32 * z_now[:, 4]
        act_h = sorted(active_hubs_t[r_idx])

        ax_tr.plot(poly_closed[:, 0], poly_closed[:, 1], color="#BDC3C7", lw=1.3, zorder=1)
        ax_tr.axhline(0.0, color="#ECF0F1", lw=0.9, zorder=0)
        ax_tr.axvline(0.0, color="#ECF0F1", lw=0.9, zorder=0)
        for cx, cy, c_txt, ha_v, va_v, c_col in [
            (-1.06, 0.0, "EXP\n(Protocols)", "right", "center", ROLE_COLORS["EXP"]),
            (0.0, 1.07, "MICRO (3D Probes)", "center", "bottom", ROLE_COLORS["MICRO"]),
            (1.06, 0.0, "THEO\n(Laws)", "left", "center", ROLE_COLORS["THEO"]),
            (0.0, -1.08, "PRED (Neural)", "center", "top", ROLE_COLORS["PRED"]),
        ]:
            ax_tr.text(cx, cy, c_txt, ha=ha_v, va=va_v, fontsize=8.3, color=c_col, fontweight="bold")
        for i in range(n_ag):
            ax_tr.plot(tail_xy[:, i, 0], tail_xy[:, i, 1], color=cols_now[i], lw=1.0, alpha=0.35, zorder=2)
        ax_tr.scatter(xy_now[:, 0], xy_now[:, 1], s=s_now, c=cols_now, edgecolors="white", lw=0.55, zorder=4)
        if act_h:
            ax_tr.scatter(xy_now[act_h, 0], xy_now[act_h, 1], s=95, marker="D", c=[cols_now[i] for i in act_h], edgecolors="#1C2833", lw=1.2, zorder=5)
        rc_now = {r: cur_roles.count(r) for r in ROLE_ORDER}
        ax_tr.set_xlim(-1.42, 1.42)
        ax_tr.set_ylim(-1.26, 1.26)
        ax_tr.spines["top"].set_visible(False)
        ax_tr.spines["right"].set_visible(False)
        ax_tr.set_xlabel("Guild Affinity $p_{\\mathrm{THEO}} - p_{\\mathrm{EXP}}$", fontsize=9.0)
        ax_tr.set_ylabel("Guild Affinity $p_{\\mathrm{MICRO}} - p_{\\mathrm{PRED}}$", fontsize=9.0)
        ax_tr.set_title(f"{n_ag} Evolving Agent Trait Vectors  [E={rc_now['EXP']}, M={rc_now['MICRO']}, T={rc_now['THEO']}, P={rc_now['PRED']}]", loc="left", fontsize=10.0, fontweight="bold")

        for fr in (0.33, 0.66, 1.0):
            ax_wt.add_patch(plt.Circle((0.0, 0.0), fr * (max_rad / 1.15), color="#EAECEE", fill=False, ls="--", lw=0.9, zorder=1))
        ax_wt.axhline(0.0, color="#EAECEE", lw=0.9, zorder=0)
        ax_wt.axvline(0.0, color="#EAECEE", lw=0.9, zorder=0)
        for i in range(n_ag):
            ax_wt.plot(tail_w[:, i, 0], tail_w[:, i, 1], color=cols_now[i], lw=1.0, alpha=0.35, zorder=2)
        ax_wt.scatter(w_now[:, 0], w_now[:, 1], s=s_now, c=cols_now, edgecolors="white", lw=0.55, zorder=4)
        if act_h:
            ax_wt.scatter(w_now[act_h, 0], w_now[act_h, 1], s=95, marker="D", c=[cols_now[i] for i in act_h], edgecolors="#1C2833", lw=1.2, zorder=5)
        ax_wt.scatter([0.0], [0.0], s=75, color="white", edgecolors="#1C2833", lw=1.3, zorder=6)
        ax_wt.set_xlim(-max_rad, max_rad)
        ax_wt.set_ylim(-max_rad, max_rad)
        ax_wt.spines["top"].set_visible(False)
        ax_wt.spines["right"].set_visible(False)
        ax_wt.set_xlabel("Spectral Weight Axis $\\xi_1(\\Delta W_i)$", fontsize=9.0)
        ax_wt.set_ylabel("Spectral Weight Axis $\\xi_2(\\Delta W_i)$", fontsize=9.0)
        w_neff_t = step_s.get("personal_weight_geometry", {}).get("n_eff_personal_weights", 0.0)
        ax_wt.set_title(f"{n_ag} Personal Orthogonal LoRA Brains  [Weight $N_{{\\mathrm{{eff}}}} = {w_neff_t:.1f} / {n_ag}$]", loc="left", fontsize=10.0, fontweight="bold")

        law_r2_t = float(step_s.get("law_r2", 0.028))
        law_sv_t = float(step_s.get("ood_law_mae_GPa", 6.89))
        sv_t = float(step_s["u_perp"]["mae_joint_GPa"])
        de_t = float(step_s["u_perp"].get("mae_dE_meV", 105.0))
        fig_m.suptitle(
            f"Round t = {tv:.1f} / {n_rounds}  |  Basis = {step_s['basis_dim']}+{step_s['n_invariants']}  |  "
            f"Law R² = {law_r2_t:.3f} (Stress = {law_sv_t:.2f} GPa)  |  Neural Stress = {sv_t:.2f} GPa (dE = {de_t:.0f} meV)",
            fontsize=11.0, fontweight="bold", y=0.945,
        )

    anim_c = FuncAnimation(fig_m, _draw_coev_frame, frames=len(t_grid), interval=66)
    save_anim_mp4_and_gif(anim_c, fig_m, out_anim_prefix, fps=15)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", required=True)
    ap.add_argument("--run-key", default="")
    ap.add_argument("--tag", required=True, help="e.g., 128Agent_48Round or 256Agent_32Round")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--static-only", action="store_true")
    args = ap.parse_args()

    data = json.load(open(args.in_json, "r", encoding="utf-8"))
    rk = args.run_key or next(iter(data["runs"].keys()))
    run_dict = data["runs"][rk]

    net = build_multiplex_network_trajectory(run_dict)
    render_swarmworld_network(
        run_dict, net,
        out_anim_prefix=os.path.join(args.out_dir, f"Anim_SwarmWorld_Network_{args.tag}"),
        out_fig_prefix=os.path.join(args.out_dir, f"Fig_SwarmWorld_Network_{args.tag}"),
        static_only=args.static_only,
    )
    render_coevolution_kymograph_and_movie(
        run_dict, net,
        out_anim_prefix=os.path.join(args.out_dir, f"Anim_CoEvolution_{args.tag}"),
        out_fig_prefix=os.path.join(args.out_dir, f"Fig_CoEvolution_{args.tag}"),
        static_only=args.static_only,
    )


if __name__ == "__main__":
    main()
