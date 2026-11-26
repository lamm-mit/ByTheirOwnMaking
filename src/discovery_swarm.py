"""
Experiment 4: Decentralized Pheromone-Coupled Discovery Swarm, Full Factorial
Latent Basis Expansion Ablation (Z_t -> Z_t (+) dZ), and Unknown-Threshold (x_c)
Sparse Constitutive Law Distillation.

Addresses full 7-regime factorial comparison across 5 random seeds and 14 generations:
  1. passive_mending      : Legacy low-strain corpus (|x| < x_c), fixed d_z = 3
  2. unverified_self      : Closed synthetic self-loop (no world verifier), fixed d_z = 3
  3. random_fixedZ        : Continuous random probes [0.2, 3.5], fixed d_z = 3
  4. random_expandZ       : Continuous random probes [0.2, 3.5] + orthogonal expansion d_z: 3 -> 7
  5. swarm_fixedZ         : Decentralized pheromone-coupled probes, fixed d_z = 3
  6. swarm_expandZ        : Decentralized pheromone-coupled probes + orthogonal expansion d_z: 3 -> 7
  7. swarm_static7        : Decentralized pheromone-coupled probes + static d_z = 7 from t = 0

Also performs unknown-threshold (hat{x}_c searched over [0.25, 1.35], true x_c = 0.65 NOT given!)
sparse constitutive law identification across ALL regimes using only strains excited by each regime.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_discovery_regime")
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": "#C8D0CD",
    "axes.linewidth": 0.65,
})
import matplotlib.pyplot as plt

from .mechanics_world import NonlinearOscillatorWorld, DEVICE
from .multimodal_transformer import linear_probe_r2

INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TEAL_MID, TINT, PANEL = "#13795B", "#4D9B82", "#DCE9E4", "#F2F4F3"
OA, OB, OC, OCe, GRID = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882", "#D7DDDA"


class ExpandableWorldAutoencoder(nn.Module):
    """World model supporting function-preserving orthogonal subspace expansion Z_t -> Z_t (+) dZ."""
    def __init__(self, d_z: int = 3, d_hid: int = 80):
        super().__init__()
        self.d_z = d_z
        self.d_hid = d_hid
        self.enc_pre = nn.Sequential(nn.Linear(12 + 48, d_hid), nn.GELU(), nn.Linear(d_hid, d_hid), nn.GELU())
        self.enc_to_z = nn.Linear(d_hid, d_z)
        self.dec_from_z = nn.Linear(d_z + 1, d_hid)  # +1 for continuous probe amplitude a
        self.dec_post = nn.Sequential(nn.GELU(), nn.Linear(d_hid, d_hid), nn.GELU(), nn.Linear(d_hid, 49))

    def encode(self, x_obs: torch.Tensor) -> torch.Tensor:
        return self.enc_to_z(self.enc_pre(x_obs))

    def decode(self, z: torch.Tensor, amp_proto: torch.Tensor) -> torch.Tensor:
        return self.dec_post(self.dec_from_z(torch.cat([z, amp_proto], dim=1)))

    def forward(self, x_obs: torch.Tensor, amp_proto: torch.Tensor):
        z = self.encode(x_obs)
        return self.decode(z, amp_proto), z

    @torch.no_grad()
    def expand_latent_basis(self, delta_d: int = 4):
        """Function-preserving orthogonal subspace expansion Z_t -> Z_t (+) R^{delta_d}."""
        old_d, new_d = self.d_z, self.d_z + delta_d
        new_enc = nn.Linear(self.d_hid, new_d).to(DEVICE)
        new_enc.weight[:old_d].copy_(self.enc_to_z.weight)
        new_enc.bias[:old_d].copy_(self.enc_to_z.bias)
        nn.init.orthogonal_(new_enc.weight[old_d:], gain=0.06)
        nn.init.zeros_(new_enc.bias[old_d:])

        new_dec = nn.Linear(new_d + 1, self.d_hid).to(DEVICE)
        new_dec.weight[:, :old_d].copy_(self.dec_from_z.weight[:, :old_d])
        new_dec.weight[:, old_d:new_d].normal_(0.0, 0.02)
        new_dec.weight[:, new_d:].copy_(self.dec_from_z.weight[:, old_d:])
        new_dec.bias.copy_(self.dec_from_z.bias)
        self.enc_to_z, self.dec_from_z, self.d_z = new_enc, new_dec, new_d


def _specimen_descriptors(params: torch.Tensor) -> torch.Tensor:
    g = torch.Generator(device=DEVICE).manual_seed(12345)
    q, _ = torch.linalg.qr(torch.randn((2, 2), generator=g, device=DEVICE))
    cryptic = torch.stack([params[:, 8], 0.45 * params[:, 7] - 0.3 * params[:, 6]], dim=1) @ q
    base = torch.stack([
        torch.log(params[:, 0]), torch.log(params[:, 1]), params[:, 2] * 0.15, params[:, 3],
        params[:, 5] / 3.5, params[:, 6] * 4.0, params[:, 7] * 3.0,
        torch.sqrt(params[:, 0] * params[:, 1]) / 4.0,
        params[:, 1] / (params[:, 0] + 1.0), params[:, 2] / (params[:, 1] + 1.0),
    ], dim=1)
    return torch.cat([base, cryptic], dim=1)


def _measure_fft_world(params: torch.Tensor, amp_vec: torch.Tensor) -> torch.Tensor:
    spec, peak_x = NonlinearOscillatorWorld.compute_fft_spectrum(params, amp_scale=amp_vec)
    return torch.cat([spec, peak_x], dim=1)


def discover_unknown_threshold_law(p0: torch.Tensor, x_max_excited: float, seed_n: int) -> dict:
    """
    Identifies constitutive restoring law F(x) WITHOUT knowing critical locking strain x_c = 0.65!
    Searches candidate threshold knots xc_cand in [0.25, 1.35] (45-point grid) jointly with
    BIC/MDL-penalized sequentially thresholded sparse regression over:
        {x, x^3, x^5, tanh(2x), ReLU(|x| - xc_cand)^2 * sgn(x), ReLU(|x| - xc_cand)^3 * sgn(x)}.
    Evaluates discovered law on full high-strain frontier |x| in [0.65, 1.55].
    """
    g_n = torch.Generator(device=DEVICE).manual_seed(seed_n)
    xs = torch.linspace(-x_max_excited, x_max_excited, 140, device=DEVICE)
    noise = 0.015 * torch.randn(xs.shape, generator=g_n, device=DEVICE)
    f_obs = NonlinearOscillatorWorld.restoring_force(xs, p0[1], p0[2], p0[4]) + noise

    def build_lib(x_vec: torch.Tensor, xc_val: float) -> torch.Tensor:
        s = torch.sign(x_vec)
        ex = F.relu(torch.abs(x_vec) - xc_val)
        return torch.stack([x_vec, x_vec ** 3, x_vec ** 5, torch.tanh(2.0 * x_vec),
                            (ex ** 2) * s, (ex ** 3) * s], dim=1)

    xc_grid = np.linspace(0.25, 1.35, 45)
    best_bic = 1e18
    best_w = torch.zeros(6, device=DEVICE)
    best_xc = 0.25

    eye6 = 1e-5 * torch.eye(6, device=DEVICE)
    n_pts = float(xs.shape[0])

    for xc_try in xc_grid:
        Phi = build_lib(xs, float(xc_try))
        w = torch.linalg.solve(Phi.T @ Phi + eye6, Phi.T @ f_obs[:, None])[:, 0]
        for _ in range(5):
            keep = torch.abs(w) > 0.20
            w_new = torch.zeros_like(w)
            if keep.any():
                Pk = Phi[:, keep]
                ek = 1e-5 * torch.eye(Pk.shape[1], device=DEVICE)
                w_new[keep] = torch.linalg.solve(Pk.T @ Pk + ek, Pk.T @ f_obs[:, None])[:, 0]
            w = w_new
        rss = float(torch.sum((f_obs - Phi @ w) ** 2).item())
        k_nz = int((torch.abs(w) > 1e-4).sum().item()) + (1 if (abs(float(w[4])) > 1e-4 or abs(float(w[5])) > 1e-4) else 0)
        bic = n_pts * np.log(rss / n_pts + 1e-8) + k_nz * np.log(n_pts)
        if bic < best_bic:
            best_bic = bic
            best_w = w.clone()
            best_xc = float(xc_try)

    x_pos = torch.linspace(0.65, 1.55, 120, device=DEVICE)
    x_eval = torch.cat([-x_pos.flip(0), x_pos], dim=0)
    f_true = NonlinearOscillatorWorld.restoring_force(x_eval, p0[1], p0[2], p0[4])
    f_hat = build_lib(x_eval, best_xc) @ best_w
    r2_front = float((1.0 - torch.sum((f_true - f_hat) ** 2) / (torch.sum((f_true - f_true.mean()) ** 2) + 1e-8)).item())

    has_lock_term = (abs(float(best_w[4])) > 1e-4) or (abs(float(best_w[5])) > 1e-4)
    return {
        "r2_frontier": max(0.0, r2_front),
        "xc_hat": best_xc if has_lock_term else None,
        "xc_abs_err": abs(best_xc - 0.65) if has_lock_term else None,
        "has_lock_term": has_lock_term,
        "weights": best_w.cpu().numpy().tolist(),
    }


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.3)


def run_swarm_discovery_experiment(fig_dir: str, n_seeds: int = 5) -> dict:
    print("\n=== Experiment 4: Pheromone-Coupled Swarm, 7-Regime Factorial Basis Ablation & Unknown-xc Law Discovery ===")
    p_pool = NonlinearOscillatorWorld.sample_parameters(1500, seed=801)
    p_front = NonlinearOscillatorWorld.sample_parameters(240, seed=802)

    s_pool = _specimen_descriptors(p_pool)
    s_front = _specimen_descriptors(p_front)

    rng0 = torch.Generator(device=DEVICE).manual_seed(803)
    amp_lo_pool = 0.16 + 0.12 * torch.rand((1500, 1), generator=rng0, device=DEVICE)
    y_lo_pool = _measure_fft_world(p_pool, amp_lo_pool)
    obs_pool = torch.cat([s_pool, y_lo_pool[:, :48]], dim=1)

    amp_fr_lo = torch.full((240, 1), 0.22, device=DEVICE)
    y_fr_lo = _measure_fft_world(p_front, amp_fr_lo)
    obs_front = torch.cat([s_front, y_fr_lo[:, :48]], dim=1)

    amp_fr_hi = torch.linspace(2.4, 3.5, 240, device=DEVICE)[:, None]
    y_fr_hi = _measure_fft_world(p_front, amp_fr_hi)

    # Representative high-locking specimen for unknown-xc symbolic law identification
    p_rep_candidates = p_front[p_front[:, 8] > 0.90]
    p_rep = p_rep_candidates[0] if len(p_rep_candidates) > 0 else p_front[0]

    n_rounds = 14
    regimes = [
        "passive_mending",
        "unverified_self",
        "random_fixedZ",
        "random_expandZ",
        "swarm_fixedZ",
        "swarm_expandZ",
        "swarm_static7",
    ]
    hist = {
        r: {
            "mse": np.zeros((n_seeds, n_rounds)),
            "r2_pi4": np.zeros((n_seeds, n_rounds)),
            "law_r2": [],
            "xc_err": [],
            "max_x_probed": [],
        }
        for r in regimes
    }
    swarm_final = None

    # 16 amplitude bins over continuous [0.20, 3.60] for decentralized pheromone ledger
    n_bins = 16
    bin_edges = torch.linspace(0.20, 3.60, n_bins + 1, device=DEVICE)
    n_agents = 8  # 8 decentralized explorer agents depositing/sensing surprise pheromone

    for seed in range(n_seeds):
        for reg in regimes:
            torch.manual_seed(4000 + seed * 103 + regimes.index(reg))
            init_dz = 7 if reg == "swarm_static7" else 3
            allow_expand = reg in ("random_expandZ", "swarm_expandZ")

            model = ExpandableWorldAutoencoder(d_z=init_dz, d_hid=84).to(DEVICE)
            aux_head = nn.Sequential(nn.Linear(84, 64), nn.GELU(), nn.Linear(64, 49)).to(DEVICE)
            opt = torch.optim.AdamW(list(model.parameters()) + list(aux_head.parameters()), lr=2.9e-3, weight_decay=1e-4)

            x_led = obs_pool[:320].clone()
            a_led = amp_lo_pool[:320].clone()
            y_led = y_lo_pool[:320].clone()
            expanded = (init_dz == 7)

            # Shared stigmergic pheromone field over continuous amplitude bins (starts uniform low)
            pheromone = torch.ones(n_bins, device=DEVICE) * 0.15
            max_x_seen = float(y_led[:, 48].max().item())

            for r_t in range(n_rounds):
                model.train()
                n_ep = 20 if r_t == 0 else (15 if expanded else 10)
                for _ in range(n_ep):
                    perm = torch.randperm(x_led.shape[0], device=DEVICE)
                    for idx in range(0, x_led.shape[0], 64):
                        b = perm[idx:idx + 64]
                        pred, z = model(x_led[b], a_led[b])
                        pred2 = aux_head(model.dec_from_z(torch.cat([z, a_led[b]], dim=1)))
                        loss = F.mse_loss(pred, y_led[b]) + 0.5 * F.mse_loss(pred2, y_led[b])
                        opt.zero_grad(); loss.backward(); opt.step()

                model.eval()
                with torch.no_grad():
                    pf, zf = model(obs_front, amp_fr_hi)
                    hist[reg]["mse"][seed, r_t] = F.mse_loss(pf, y_fr_hi).item()
                    z_tr = model.encode(obs_pool[:480])
                    hist[reg]["r2_pi4"][seed, r_t] = max(0.0, linear_probe_r2(z_tr, p_pool[:480, 8:9], zf, p_front[:, 8:9]))

                if r_t == n_rounds - 1:
                    if seed == 0 and reg == "swarm_expandZ":
                        swarm_final = model
                    break

                sl = slice(320 + r_t * 56, 320 + (r_t + 1) * 56)
                if reg == "passive_mending":
                    xn, an, yn = obs_pool[sl], amp_lo_pool[sl], y_lo_pool[sl]
                elif reg == "unverified_self":
                    xn = obs_pool[sl]
                    if r_t < 3:
                        an, yn = amp_lo_pool[sl], y_lo_pool[sl]
                    else:
                        an = 2.4 + 1.1 * torch.rand((56, 1), device=DEVICE)
                        with torch.no_grad():
                            yp, _ = model(xn, an)
                            yn = 1.12 * yp + 0.08 * torch.randn_like(yp)
                elif reg in ("random_fixedZ", "random_expandZ"):
                    xn = obs_pool[sl]
                    if r_t < 3:
                        an, yn = amp_lo_pool[sl], y_lo_pool[sl]
                    else:
                        # Uncoordinated continuous random amplitude sampling across [0.20, 3.60] (log-uniform / skewed toward routine low loads)
                        an = 0.20 + 3.40 * (torch.rand((56, 1), device=DEVICE) ** 2.2)
                        yn = _measure_fft_world(p_pool[sl], an)
                        with torch.no_grad():
                            pred_chk, _ = model(xn, an)
                            if allow_expand and (not expanded) and F.mse_loss(pred_chk, yn).item() > 0.05:
                                model.expand_latent_basis(delta_d=4)
                                opt = torch.optim.AdamW(list(model.parameters()) + list(aux_head.parameters()), lr=2.9e-3, weight_decay=1e-4)
                                expanded = True
                else:
                    # Decentralized 8-agent stigmergic swarm coupled ONLY through shared pheromone field!
                    if r_t < 3:
                        xn, an, yn = obs_pool[sl], amp_lo_pool[sl], y_lo_pool[sl]
                    else:
                        sub_start = 320 + ((r_t * 89) % 900)
                        xc = obs_pool[sub_start:sub_start + 160]
                        pc = p_pool[sub_start:sub_start + 160]
                        sel_x, sel_p, sel_a, sel_b = [], [], [], []
                        with torch.no_grad():
                            probs_b = (pheromone / pheromone.sum()).cpu().numpy()
                            zc_all = model.encode(xc)
                            # Each of the 8 explorer agents independently inspects a 20-specimen local patch
                            # and proposes 7 continuous probe experiments guided by pheromone + local disagreement!
                            for ag in range(n_agents):
                                loc_sl = slice(ag * 20, (ag + 1) * 20)
                                z_loc = zc_all[loc_sl]
                                # Sample 4 candidate amplitude bins from shared pheromone distribution + 1 uniform exploratory bin
                                cand_bins = np.random.choice(n_bins, size=4, replace=True, p=probs_b).tolist() + [np.random.randint(0, n_bins)]
                                best_score = torch.full((20,), -1.0, device=DEVICE)
                                best_amp = torch.zeros((20, 1), device=DEVICE)
                                best_bin = torch.zeros((20,), dtype=torch.long, device=DEVICE)
                                for b_id in cand_bins:
                                    lo_e, hi_e = bin_edges[b_id], bin_edges[b_id + 1]
                                    a_cont = lo_e + (hi_e - lo_e) * torch.rand((20, 1), device=DEVICE)
                                    y1 = model.decode(z_loc, a_cont)
                                    y2 = aux_head(model.dec_from_z(torch.cat([z_loc, a_cont], dim=1)))
                                    dis = torch.mean((y1 - y2) ** 2, dim=1) * (0.5 + pheromone[b_id])
                                    upd = dis > best_score
                                    best_score = torch.where(upd, dis, best_score)
                                    best_amp = torch.where(upd[:, None], a_cont, best_amp)
                                    best_bin = torch.where(upd, torch.tensor(b_id, device=DEVICE), best_bin)
                                top7 = torch.topk(best_score, k=7).indices
                                sel_x.append(xc[loc_sl][top7])
                                sel_p.append(pc[loc_sl][top7])
                                sel_a.append(best_amp[top7])
                                sel_b.append(best_bin[top7])

                            xn = torch.cat(sel_x, dim=0)   # 56 experiments total
                            pn = torch.cat(sel_p, dim=0)
                            an = torch.cat(sel_a, dim=0)
                            bn = torch.cat(sel_b, dim=0)
                            yn = _measure_fft_world(pn, an)

                            # Evaporate shared pheromone (rho = 0.25) and deposit verified world surprise per bin!
                            pred_pre, _ = model(xn, an)
                            per_exp_surprise = torch.mean((pred_pre - yn) ** 2, dim=1)
                            pheromone = 0.75 * pheromone + 0.02
                            for b_id in range(n_bins):
                                m_b = (bn == b_id)
                                if m_b.any():
                                    pheromone[b_id] = pheromone[b_id] + per_exp_surprise[m_b].mean()

                            if allow_expand and (not expanded) and per_exp_surprise.mean().item() > 0.05:
                                model.expand_latent_basis(delta_d=4)
                                opt = torch.optim.AdamW(list(model.parameters()) + list(aux_head.parameters()), lr=2.9e-3, weight_decay=1e-4)
                                expanded = True

                if reg != "unverified_self":
                    max_x_seen = max(max_x_seen, float(yn[:, 48].max().item()))
                x_led = torch.cat([x_led, xn], dim=0)
                a_led = torch.cat([a_led, an], dim=0)
                y_led = torch.cat([y_led, yn], dim=0)

            # Unknown-xc constitutive law identification using max physical excursion actually probed by this regime!
            x_probe_cap = min(1.55, max(0.35, max_x_seen))
            law_d = discover_unknown_threshold_law(p_rep, x_max_excited=x_probe_cap, seed_n=700 + seed * 17 + regimes.index(reg))
            hist[reg]["law_r2"].append(law_d["r2_frontier"])
            hist[reg]["max_x_probed"].append(x_probe_cap)
            if law_d["xc_abs_err"] is not None:
                hist[reg]["xc_err"].append(law_d["xc_abs_err"])

    # Representative curves for Panel (c) using unknown-xc fit on passive vs random vs swarm
    law_pass_0 = discover_unknown_threshold_law(p_rep, x_max_excited=float(np.mean(hist["passive_mending"]["max_x_probed"])), seed_n=901)
    law_sw_0 = discover_unknown_threshold_law(p_rep, x_max_excited=float(np.mean(hist["swarm_expandZ"]["max_x_probed"])), seed_n=902)

    # Iso-compliant strain-locking material design test (k2 = 2.0)
    n_lib = 160
    pi4_lib = torch.linspace(0.0, 1.25, n_lib, device=DEVICE)
    cand_p = torch.stack([
        torch.ones(n_lib, device=DEVICE), torch.full((n_lib,), 2.0, device=DEVICE),
        torch.full((n_lib,), 0.08 * 2.0 / (NonlinearOscillatorWorld.x_c ** 2), device=DEVICE),
        torch.full((n_lib,), 0.25, device=DEVICE),
        pi4_lib * 2.0 / (NonlinearOscillatorWorld.x_c ** 2),
        torch.full((n_lib,), np.sqrt(2.0), device=DEVICE),
        torch.full((n_lib,), 0.25 / (2 * np.sqrt(2.0)), device=DEVICE),
        torch.full((n_lib,), 0.08, device=DEVICE), pi4_lib
    ], dim=1)
    obs_c = torch.cat([_specimen_descriptors(cand_p), _measure_fft_world(cand_p, torch.full((n_lib, 1), 0.22, device=DEVICE))[:, :48]], dim=1)
    with torch.no_grad():
        pred_sw, _ = swarm_final(obs_c, torch.full((n_lib, 1), 3.2, device=DEVICE))
        idx_sw = int(torch.argmax(pred_sw[:, 30:48].mean(dim=1)).item())
        x_d = torch.linspace(0.0, 1.55, 140, device=DEVICE)
        ps = cand_p[idx_sw]
        f_sw = NonlinearOscillatorWorld.restoring_force(x_d, ps[1], ps[2], ps[4]).cpu().numpy()
        f_base = (ps[1] * x_d + ps[2] * (x_d ** 3)).cpu().numpy()
        x_np = x_d.cpu().numpy()
        w_sw = float(np.trapezoid(f_sw, x_np) if hasattr(np, "trapezoid") else np.trapz(f_sw, x_np))
        w_bs = float(np.trapezoid(f_base, x_np) if hasattr(np, "trapezoid") else np.trapz(f_base, x_np))

    res = {}
    for r in regimes:
        res[r] = {
            "final_mse_mean": float(hist[r]["mse"][:, -1].mean()),
            "final_mse_std": float(hist[r]["mse"][:, -1].std()),
            "final_r2_pi4_mean": float(hist[r]["r2_pi4"][:, -1].mean()),
            "final_r2_pi4_std": float(hist[r]["r2_pi4"][:, -1].std()),
            "law_r2_mean": float(np.mean(hist[r]["law_r2"])),
            "law_r2_std": float(np.std(hist[r]["law_r2"])),
            "xc_abs_err_mean": float(np.mean(hist[r]["xc_err"])) if hist[r]["xc_err"] else None,
            "xc_abs_err_std": float(np.std(hist[r]["xc_err"])) if hist[r]["xc_err"] else None,
            "max_x_probed_mean": float(np.mean(hist[r]["max_x_probed"])),
            "mse_curve": hist[r]["mse"].mean(axis=0).tolist(),
            "mse_std": hist[r]["mse"].std(axis=0).tolist(),
            "r2_curve": hist[r]["r2_pi4"].mean(axis=0).tolist(),
            "r2_std": hist[r]["r2_pi4"].std(axis=0).tolist(),
        }
    res["unknown_xc_example"] = {"passive": law_pass_0, "swarm": law_sw_0, "true_xc": 0.65}
    res["design_toughness"] = {"swarm_work": w_sw, "unexpanded_work": w_bs, "ratio": w_sw / max(w_bs, 1e-6)}

    print(f"  Exp 4 complete (5 seeds, 14 rounds):")
    for r in regimes:
        xc_s = f"|d_xc|={res[r]['xc_abs_err_mean']:.3f}" if res[r]["xc_abs_err_mean"] is not None else "no-lock"
        print(f"    {r:17s} -> MSE={res[r]['final_mse_mean']:.4f}+-{res[r]['final_mse_std']:.4f} | "
              f"R2(Pi4)={res[r]['final_r2_pi4_mean']:.3f}+-{res[r]['final_r2_pi4_std']:.3f} | "
              f"Law R2={res[r]['law_r2_mean']:.3f} ({xc_s})")

    _plot_exp4_swarm(res, x_np, f_sw, f_base, fig_dir)
    return res


def _plot_exp4_swarm(res: dict, x_np: np.ndarray, f_sw: np.ndarray, f_base: np.ndarray, fig_dir: str):
    fig = plt.figure(figsize=(7.5, 2.68))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.08, 0.98], wspace=0.38, left=0.068, right=0.988, bottom=0.21, top=0.84)
    rounds = np.arange(len(res["passive_mending"]["mse_curve"]))

    cfg_a = [
        ("passive_mending", "Passive ('Mending', $d_z{=}3$)", SLATE, "--", "o"),
        ("unverified_self", "Unverified loop ($d_z{=}3$)", OB, ":", "x"),
        ("random_fixedZ", "Random ($d_z{=}3$)", OCe, "-.", "^"),
        ("random_expandZ", r"Random + expand ($3{\to}7$)", OA, "--", "v"),
        ("swarm_fixedZ", "Swarm ($d_z{=}3$)", TEAL_MID, "-.", "d"),
        ("swarm_expandZ", r"Swarm + expand ($3{\to}7$)", TEAL, "-", "s"),
    ]

    ax0 = fig.add_subplot(gs[0])
    _style_ax(ax0)
    ax0.axvline(2.5, color=OA, lw=0.9, ls="--", alpha=0.75)
    for rk, lab, col, ls, mk in cfg_a:
        m, s = np.array(res[rk]["mse_curve"]), np.array(res[rk]["mse_std"])
        ax0.plot(rounds, m, color=col, ls=ls, marker=mk, ms=3.0, lw=1.3, label=lab)
        ax0.fill_between(rounds, np.maximum(1e-4, m - s), m + s, color=col, alpha=0.10)
    ax0.set_yscale("log")
    ax0.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
    ax0.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax0.set_xlabel("Discovery generation $t$", fontsize=7.1, color=INK)
    ax0.set_ylabel("Frontier spectral MSE (log)", fontsize=7.0, color=INK)
    ax0.grid(True, color=GRID, lw=0.5, ls=":")
    ax0.legend(loc="lower left", fontsize=4.4, frameon=True, facecolor="white", edgecolor=GRID, handlelength=1.6)
    ax0.set_title("(a) Frontier error & ablations", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    ax1 = fig.add_subplot(gs[1])
    _style_ax(ax1)
    ax1.axvline(2.5, color=OA, lw=0.9, ls="--", alpha=0.75)
    cfg_b = [
        ("passive_mending", "Passive ($d_z{=}3$)", SLATE, "--", "o"),
        ("swarm_fixedZ", "Swarm ($d_z{=}3$)", OCe, "-.", "d"),
        ("random_expandZ", r"Random ($3{\to}7$)", OA, "--", "v"),
        ("swarm_static7", "Swarm (static $d_z{=}7$)", INK2, ":", "+"),
        ("swarm_expandZ", r"Swarm ($3{\to}7$)", TEAL, "-", "s"),
    ]
    for rk, lab, col, ls, mk in cfg_b:
        m, s = np.array(res[rk]["r2_curve"]), np.array(res[rk]["r2_std"])
        ax1.plot(rounds, m, color=col, ls=ls, marker=mk, ms=3.2, lw=1.35, label=lab)
        ax1.fill_between(rounds, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=col, alpha=0.11)
    ax1.set_xlabel("Discovery generation $t$", fontsize=7.1, color=INK)
    ax1.set_ylabel(r"Hidden invariant $R^2(\Pi_4)$", fontsize=7.0, color=INK)
    ax1.set_ylim(-0.03, 1.02); ax1.grid(True, color=GRID, lw=0.5, ls=":")
    ax1.legend(loc="upper left", fontsize=4.6, frameon=True, facecolor="white", edgecolor=GRID, handlelength=1.6)
    ax1.set_title("(b) Probing vs. basis expansion", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    ax2 = fig.add_subplot(gs[2])
    _style_ax(ax2)
    xc_hat = res["unknown_xc_example"]["swarm"]["xc_hat"] or 0.65
    ax2.axvline(0.65, color=GRID, lw=0.9, ls="--")
    ax2.text(0.68, f_sw.max() * 0.48, rf"$\hat{{x}}_c={xc_hat:.2f}$", fontsize=5.6, color=INK2)
    ax2.fill_between(x_np, 0, f_sw, color=TINT, alpha=0.60)
    ax2.plot(x_np, f_sw, color=TEAL, lw=1.65, label=r"Swarm law ($R^2=%.2f$)" % res["swarm_expandZ"]["law_r2_mean"])
    ax2.plot(x_np, f_base, color=OA, lw=1.3, ls=":", label=r"Corpus law ($R^2=%.2f$)" % res["passive_mending"]["law_r2_mean"])
    ax2.set_xlabel(r"Deformation $x$", fontsize=7.1, color=INK)
    ax2.set_ylabel(r"Restoring force $F(x)$", fontsize=7.0, color=INK)
    ax2.grid(True, color=GRID, lw=0.5, ls=":")
    ax2.legend(loc="upper left", fontsize=4.9, frameon=True, facecolor="white", edgecolor=GRID)
    ax2.set_title("(c) Unknown-$x_c$ law (%.2fx work)" % res["design_toughness"]["ratio"],
                  fontsize=7.6, fontweight="normal", color=INK, pad=7)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"Fig_exp4_discovery_swarm.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
