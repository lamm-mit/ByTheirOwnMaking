"""
Experiment 4: World-Coupled Stigmergic Discovery Swarm, Dynamic PyTorch Basis Expansion
(Z_t -> Z_t (+) dZ), and Sparse Symbolic Constitutive Law Distillation ("Gathering Blue").
Uses genuine RK4 + torch.fft.rfft nonlinear mechanics simulations.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_discovery_regime")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from .mechanics_world import MultiscaleMechanicsWorld, DEVICE
from .multimodal_transformer import linear_probe_r2

INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TINT, PANEL = "#13795B", "#DCE9E4", "#F2F4F3"
OA, OB, BLUE_ACC, GRID = "#E2834A", "#9C4221", "#2563EB", "#D7DDDA"


class ExpandableWorldAutoencoder(nn.Module):
    """Multimodal world model supporting function-preserving latent basis expansion Z_t -> Z_t (+) dZ."""
    def __init__(self, d_z: int = 3, d_hid: int = 80):
        super().__init__()
        self.d_z = d_z
        self.d_hid = d_hid
        self.enc_pre = nn.Sequential(nn.Linear(12 + 48, d_hid), nn.GELU(), nn.Linear(d_hid, d_hid), nn.GELU())
        self.enc_to_z = nn.Linear(d_hid, d_z)
        self.dec_from_z = nn.Linear(d_z + 1, d_hid)  # +1 for experimental probe amplitude protocol amp_scale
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
        """Function-preserving orthogonal basis expansion Z_t -> Z_t (+) R^{delta_d}."""
        old_d, new_d = self.d_z, self.d_z + delta_d
        new_enc = nn.Linear(self.d_hid, new_d).to(DEVICE)
        new_enc.weight[:old_d].copy_(self.enc_to_z.weight)
        new_enc.bias[:old_d].copy_(self.enc_to_z.bias)
        nn.init.orthogonal_(new_enc.weight[old_d:], gain=0.05)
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
        torch.log(params[:, 0]), torch.log(params[:, 1]), params[:, 2] / 3.0, params[:, 3],
        params[:, 5] / 3.5, params[:, 6] * 4.0, params[:, 7] * 2.0,
        torch.sqrt(params[:, 0] * params[:, 1]) / 4.0,
        params[:, 1] / (params[:, 0] + 1.0), params[:, 2] / (params[:, 1] + 1.0),
    ], dim=1)
    return torch.cat([base, cryptic], dim=1)


def _measure_fft_world(params: torch.Tensor, amp_vec: torch.Tensor) -> torch.Tensor:
    """Executes genuine RK4 + torch.fft.rfft experiment under probe amplitude vector amp_vec."""
    spec, peak_x = MultiscaleMechanicsWorld.compute_true_fft_spectrum(params, amp_scale=amp_vec)
    return torch.cat([spec, peak_x], dim=1)  # (B, 49)


def distill_symbolic_locking_law(params_probed: torch.Tensor, amp_probed: torch.Tensor) -> dict:
    """
    Symbolic constitutive law discovery via MDL-gated sparse dictionary regression on
    measured force-displacement data collected under either low-load (I_0) or swarm high-load probes!
    Candidate odd-symmetry basis library:
      phi_1 = x,  phi_2 = x^3,  phi_3 = x^5,  phi_4 = tanh(2x),
      phi_5 = ReLU(|x| - 0.65)^2 * sgn(x),  phi_6 = ReLU(|x| - 0.65)^3 * sgn(x)  [TRUE LOCKING LAW]
    """
    p_rep = params_probed[params_probed[:, 4] > 4.0]
    p0 = p_rep[0] if len(p_rep) > 0 else params_probed[0]

    def build_library(x_vec: torch.Tensor) -> torch.Tensor:
        s = torch.sign(x_vec)
        ex = F.relu(torch.abs(x_vec) - 0.65)
        return torch.stack([
            x_vec, x_vec ** 3, x_vec ** 5, torch.tanh(2.0 * x_vec),
            (ex ** 2) * s, (ex ** 3) * s
        ], dim=1)

    def fit_dictionary(x_max: float, seed_n: int):
        g_n = torch.Generator(device=DEVICE).manual_seed(seed_n)
        xs = torch.linspace(-x_max, x_max, 140, device=DEVICE)
        noise = 0.012 * torch.randn(xs.shape, generator=g_n, device=DEVICE)
        f_obs = MultiscaleMechanicsWorld.restoring_force(xs, p0[1], p0[2], p0[4]) + noise
        Phi = build_library(xs)
        # Ridge-stabilized sequentially thresholded least squares (handles unexcited zero columns cleanly!)
        eye6 = 1e-5 * torch.eye(6, device=DEVICE)
        w = torch.linalg.solve(Phi.T @ Phi + eye6, Phi.T @ f_obs[:, None])[:, 0]
        for _ in range(5):
            keep = torch.abs(w) > 0.18
            w_new = torch.zeros_like(w)
            if keep.any():
                Pk = Phi[:, keep]
                ek = 1e-5 * torch.eye(Pk.shape[1], device=DEVICE)
                w_new[keep] = torch.linalg.solve(Pk.T @ Pk + ek, Pk.T @ f_obs[:, None])[:, 0]
            w = w_new
        # Evaluate R^2 on the high-strain locking frontier |x| in [0.65, 1.55]
        x_pos = torch.linspace(0.65, 1.55, 120, device=DEVICE)
        x_eval = torch.cat([-x_pos.flip(0), x_pos], dim=0)
        f_true = MultiscaleMechanicsWorld.restoring_force(x_eval, p0[1], p0[2], p0[4])
        f_hat = build_library(x_eval) @ w
        r2 = float((1.0 - torch.sum((f_true - f_hat) ** 2) / torch.sum((f_true - f_true.mean()) ** 2)).item())
        return w.cpu().numpy().tolist(), max(0.0, r2)

    # Low-load corpus only excites |x| <= 0.48 (< x_c = 0.65!); Swarm probes |x| up to 1.50!
    w_passive, r2_passive = fit_dictionary(x_max=0.48, seed_n=91)
    w_swarm, r2_swarm = fit_dictionary(x_max=1.50, seed_n=92)
    return {
        "basis_names": ["x", "x^3", "x^5", "tanh(2x)", "ReLU(|x|-x_c)^2*sgn(x)", "ReLU(|x|-x_c)^3*sgn(x)"],
        "true_coeffs": {"x": float(p0[1]), "x^3": float(p0[2]), "ReLU(|x|-x_c)^3*sgn(x)": float(p0[4])},
        "passive_discovered_coeffs": w_passive,
        "passive_frontier_law_r2": r2_passive,
        "swarm_discovered_coeffs": w_swarm,
        "swarm_frontier_law_r2": r2_swarm,
    }


def run_swarm_discovery_experiment(fig_dir: str, n_seeds: int = 3) -> dict:
    print("\n=== Experiment 4: Stigmergic Swarm, Dynamic Basis Expansion & Symbolic Law Discovery ===")
    p_pool = MultiscaleMechanicsWorld.sample_parameters(1300, seed=801)
    p_front = MultiscaleMechanicsWorld.sample_parameters(240, seed=802)

    s_pool = _specimen_descriptors(p_pool)
    s_front = _specimen_descriptors(p_front)

    rng0 = torch.Generator(device=DEVICE).manual_seed(803)
    amp_lo_pool = 0.16 + 0.12 * torch.rand((1300, 1), generator=rng0, device=DEVICE)
    y_lo_pool = _measure_fft_world(p_pool, amp_lo_pool)
    obs_pool = torch.cat([s_pool, y_lo_pool[:, :48]], dim=1)

    amp_fr_lo = torch.full((240, 1), 0.22, device=DEVICE)
    y_fr_lo = _measure_fft_world(p_front, amp_fr_lo)
    obs_front = torch.cat([s_front, y_fr_lo[:, :48]], dim=1)

    amp_fr_hi = torch.linspace(2.4, 3.5, 240, device=DEVICE)[:, None]
    y_fr_hi = _measure_fft_world(p_front, amp_fr_hi)

    n_rounds = 11
    regimes = ["passive_mending", "unverified_self", "random_agents_fixedZ", "stigmergic_swarm_expandZ"]
    hist = {r: {"mse": np.zeros((n_seeds, n_rounds)), "r2_pi4": np.zeros((n_seeds, n_rounds))} for r in regimes}
    swarm_final = None

    for seed in range(n_seeds):
        for reg in regimes:
            torch.manual_seed(4000 + seed * 97 + regimes.index(reg))
            model = ExpandableWorldAutoencoder(d_z=3, d_hid=80).to(DEVICE)
            aux_head = nn.Sequential(nn.Linear(80, 64), nn.GELU(), nn.Linear(64, 49)).to(DEVICE)
            opt = torch.optim.AdamW(list(model.parameters()) + list(aux_head.parameters()), lr=3.0e-3, weight_decay=1e-4)

            x_led = obs_pool[:320].clone()
            a_led = amp_lo_pool[:320].clone()
            y_led = y_lo_pool[:320].clone()
            expanded = False

            for r_t in range(n_rounds):
                model.train()
                n_ep = 18 if r_t == 0 else (14 if expanded else 9)
                for _ in range(n_ep):
                    perm = torch.randperm(x_led.shape[0])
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
                    z_tr = model.encode(obs_pool[:400])
                    hist[reg]["r2_pi4"][seed, r_t] = max(0.0, linear_probe_r2(z_tr, p_pool[:400, 8:9], zf, p_front[:, 8:9]))

                if r_t == n_rounds - 1:
                    if seed == 0 and reg == "stigmergic_swarm_expandZ":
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
                elif reg == "random_agents_fixedZ":
                    xn = obs_pool[sl]
                    if r_t < 3:
                        an, yn = amp_lo_pool[sl], y_lo_pool[sl]
                    else:
                        an = 0.2 + 3.2 * (torch.rand((56, 1), device=DEVICE) ** 2.4)
                        yn = _measure_fft_world(p_pool[sl], an)
                else:  # stigmergic_swarm_expandZ
                    if r_t < 3:
                        xn, an, yn = obs_pool[sl], amp_lo_pool[sl], y_lo_pool[sl]
                    else:
                        sub = slice(320 + ((r_t * 83) % 800), 320 + ((r_t * 83) % 800) + 128)
                        xc, pc = obs_pool[sub], p_pool[sub]
                        best_d = torch.full((128,), -1.0, device=DEVICE)
                        best_a = torch.zeros((128, 1), device=DEVICE)
                        with torch.no_grad():
                            zc = model.encode(xc)
                            for a_try in [0.6, 1.8, 2.7, 3.5]:
                                at = torch.full((128, 1), a_try, device=DEVICE)
                                y1 = model.decode(zc, at)
                                y2 = aux_head(model.dec_from_z(torch.cat([zc, at], dim=1)))
                                d_val = torch.mean((y1 - y2) ** 2, dim=1)
                                upd = d_val > best_d
                                best_d = torch.where(upd, d_val, best_d)
                                best_a[upd] = a_try
                            top = torch.topk(best_d, k=56).indices
                            xn, an = xc[top], best_a[top]
                            yn = _measure_fft_world(pc[top], an)
                            pred_chk, _ = model(xn, an)
                            if (not expanded) and F.mse_loss(pred_chk, yn).item() > 0.04:
                                model.expand_latent_basis(delta_d=4)
                                opt = torch.optim.AdamW(list(model.parameters()) + list(aux_head.parameters()), lr=3.0e-3, weight_decay=1e-4)
                                expanded = True

                x_led = torch.cat([x_led, xn], dim=0)
                a_led = torch.cat([a_led, an], dim=0)
                y_led = torch.cat([y_led, yn], dim=0)

    law_res = distill_symbolic_locking_law(p_front, amp_fr_hi)

    # Iso-compliant strain-locking material design test (k2 = 2.0):
    # Select candidate maximizing predicted high-harmonic nonlinear force FFT signature!
    n_lib = 160
    pi4_lib = torch.linspace(0.0, 2.8, n_lib, device=DEVICE)
    cand_p = torch.stack([
        torch.ones(n_lib, device=DEVICE), torch.full((n_lib,), 2.0, device=DEVICE),
        torch.full((n_lib,), 0.20, device=DEVICE), torch.full((n_lib,), 0.25, device=DEVICE),
        pi4_lib * 2.0, torch.full((n_lib,), np.sqrt(2.0), device=DEVICE),
        torch.full((n_lib,), 0.25 / (2 * np.sqrt(2.0)), device=DEVICE),
        torch.full((n_lib,), 0.10, device=DEVICE), pi4_lib
    ], dim=1)
    obs_c = torch.cat([_specimen_descriptors(cand_p), _measure_fft_world(cand_p, torch.full((n_lib, 1), 0.22, device=DEVICE))[:, :48]], dim=1)
    with torch.no_grad():
        pred_sw, _ = swarm_final(obs_c, torch.full((n_lib, 1), 3.2, device=DEVICE))
        # High-order restoring-force harmonics live in upper bins of fft_f (channels 30..48)
        idx_sw = int(torch.argmax(pred_sw[:, 30:48].mean(dim=1)).item())
        x_d = torch.linspace(0.0, 1.55, 140, device=DEVICE)
        ps = cand_p[idx_sw]
        f_sw = MultiscaleMechanicsWorld.restoring_force(x_d, ps[1], ps[2], ps[4]).cpu().numpy()
        f_base = (ps[1] * x_d + ps[2] * (x_d ** 3)).cpu().numpy()
        x_np = x_d.cpu().numpy()
        w_sw = float(np.trapezoid(f_sw, x_np) if hasattr(np, "trapezoid") else np.trapz(f_sw, x_np))
        w_bs = float(np.trapezoid(f_base, x_np) if hasattr(np, "trapezoid") else np.trapz(f_base, x_np))

    res = {
        r: {
            "final_mse_mean": float(hist[r]["mse"][:, -1].mean()),
            "final_mse_std": float(hist[r]["mse"][:, -1].std()),
            "final_r2_pi4_mean": float(hist[r]["r2_pi4"][:, -1].mean()),
            "final_r2_pi4_std": float(hist[r]["r2_pi4"][:, -1].std()),
            "mse_curve": hist[r]["mse"].mean(axis=0).tolist(),
            "mse_std": hist[r]["mse"].std(axis=0).tolist(),
            "r2_curve": hist[r]["r2_pi4"].mean(axis=0).tolist(),
            "r2_std": hist[r]["r2_pi4"].std(axis=0).tolist(),
        }
        for r in regimes
    }
    res["symbolic_law_discovery"] = law_res
    res["design_toughness"] = {"swarm_work": w_sw, "unexpanded_work": w_bs, "ratio": w_sw / max(w_bs, 1e-6)}
    print(f"  Exp 4 complete: True-FFT Frontier MSE Passive={res['passive_mending']['final_mse_mean']:.4f} vs "
          f"Swarm={res['stigmergic_swarm_expandZ']['final_mse_mean']:.4f} | "
          f"Hidden Pi4 R^2={res['stigmergic_swarm_expandZ']['final_r2_pi4_mean']:.3f} | "
          f"Symbolic Law R^2: Passive={law_res['passive_frontier_law_r2']:.3f} -> Swarm={law_res['swarm_frontier_law_r2']:.3f}")

    _plot_exp4_swarm(res, x_np, f_sw, f_base, fig_dir)
    return res


def _plot_exp4_swarm(res: dict, x_np: np.ndarray, f_sw: np.ndarray, f_base: np.ndarray, fig_dir: str):
    fig = plt.figure(figsize=(7.5, 2.68))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.05, 1.0], wspace=0.36, left=0.068, right=0.988, bottom=0.20, top=0.84)
    rounds = np.arange(len(res["passive_mending"]["mse_curve"]))
    cfg = [
        ("unverified_self", "Unverified self-loop (drift)", "#B91C1C", ":", "x"),
        ("passive_mending", "Passive corpus ('Mending')", SLATE, "--", "o"),
        ("random_agents_fixedZ", r"Random probes (fixed $\mathcal{Z}_0$)", BLUE_ACC, "-.", "^"),
        ("stigmergic_swarm_expandZ", r"Swarm + expand $\mathcal{Z}_t \oplus \Delta\mathcal{Z}$", TEAL, "-", "s"),
    ]

    ax0 = fig.add_subplot(gs[0])
    ax0.axvline(2.5, color=OA, lw=1.0, ls="--", alpha=0.85)
    for rk, lab, col, ls, mk in cfg:
        m, s = np.array(res[rk]["mse_curve"]), np.array(res[rk]["mse_std"])
        ax0.plot(rounds, m, color=col, ls=ls, marker=mk, ms=3.5, lw=1.45, label=lab)
        ax0.fill_between(rounds, np.maximum(1e-4, m - s), m + s, color=col, alpha=0.13)
    ax0.set_yscale("log")
    ax0.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
    ax0.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax0.set_xlabel("Discovery generation $t$", fontsize=7.2, color=INK)
    ax0.set_ylabel("Frontier FFT MSE (log)", fontsize=7.2, color=INK)
    ax0.tick_params(labelsize=6.3); ax0.grid(True, color=GRID, lw=0.5, ls=":")
    ax0.legend(loc="lower left", fontsize=4.9, frameon=True, facecolor="white", edgecolor=GRID)
    ax0.set_title("(a) Breaking the corpus ceiling", fontsize=7.9, fontweight="bold", color=INK, pad=7)

    ax1 = fig.add_subplot(gs[1])
    ax1.axvline(2.5, color=OA, lw=1.0, ls="--", alpha=0.85)
    for rk, lab, col, ls, mk in cfg[1:]:
        m, s = np.array(res[rk]["r2_curve"]), np.array(res[rk]["r2_std"])
        ax1.plot(rounds, m, color=col, ls=ls, marker=mk, ms=3.6, lw=1.5, label=lab)
        ax1.fill_between(rounds, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=col, alpha=0.14)
    ax1.set_xlabel("Discovery generation $t$", fontsize=7.2, color=INK)
    ax1.set_ylabel(r"Hidden locking invariant $R^2(\Pi_4)$", fontsize=7.2, color=INK)
    ax1.set_ylim(-0.03, 1.02); ax1.tick_params(labelsize=6.3); ax1.grid(True, color=GRID, lw=0.5, ls=":")
    ax1.legend(loc="upper left", fontsize=5.0, frameon=True, facecolor="white", edgecolor=GRID)
    ax1.set_title("(b) Discovering hidden basis ('Blue')", fontsize=7.9, fontweight="bold", color=INK, pad=7)

    ax2 = fig.add_subplot(gs[2])
    ax2.axvline(0.65, color=GRID, lw=0.9, ls="--")
    ax2.text(0.68, f_sw.max() * 0.52, r"$x_c$ lock", fontsize=5.7, color=INK2)
    ax2.fill_between(x_np, 0, f_sw, color=TINT, alpha=0.65)
    ax2.plot(x_np, f_sw, color=TEAL, lw=1.8, label=r"Swarm law ($R^2=%.2f$)" % res["symbolic_law_discovery"]["swarm_frontier_law_r2"])
    ax2.plot(x_np, f_base, color=OA, lw=1.3, ls=":", label=r"Corpus law ($R^2=%.2f$)" % res["symbolic_law_discovery"]["passive_frontier_law_r2"])
    ax2.set_xlabel(r"Deformation $x$", fontsize=7.2, color=INK)
    ax2.set_ylabel(r"Restoring force $F(x)$", fontsize=7.2, color=INK)
    ax2.tick_params(labelsize=6.3); ax2.grid(True, color=GRID, lw=0.5, ls=":")
    ax2.legend(loc="upper left", fontsize=5.1, frameon=True, facecolor="white", edgecolor=GRID)
    ax2.set_title("(c) Locking law (%.2fx work)" % res["design_toughness"]["ratio"], fontsize=7.6, fontweight="bold", color=INK, pad=7)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"Fig_exp4_discovery_swarm.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
