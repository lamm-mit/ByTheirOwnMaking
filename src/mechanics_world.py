"""
Single-Degree-of-Freedom Nonlinear Duffing-Locking Oscillator World with
Discrete Fourier Vibrational Spectroscopy and Multi-Dialect Symbolic Tokenization.

Dimensionless Buckingham Pi invariants (using reference frequency omega_ref = 1.0 rad/s
and critical locking displacement x_c = 0.65 L_0):
    Pi_1 = omega_0 / omega_ref = sqrt(k_2 / m) / omega_ref
    Pi_2 = zeta                = gamma_damp / (2 * sqrt(m * k_2))
    Pi_3 = alpha_3 * x_c^2 / k_2
    Pi_4 = kappa_4 * x_c^2 / k_2
"""

import math
import numpy as np
import torch
import torch.nn.functional as F


def get_preferred_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_preferred_device()


class MathExpressionTokenizer:
    """
    Subword/symbol tokenizer for mathematical physics expressions across 4 distinct
    scientific notation dialects (LaTeX equation, Buckingham Pi, JSON/code, prose report).
    """
    TOKENS = [
        "<pad>", "<bos>", "<eos>", "<mask>",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ".", "+", "-", "=", ";", ":", ",", "|", "{", "}", "[", "]", "(", ")", " ",
        "\\Pi_1", "\\zeta", "\\Pi_3", "\\text",
        "Pi", "p1", "w", "zeta", "z", "pi3", "a", "Q", "cls", "mode",
        "freq", "norm", "damp", "anharm",
        "soft", "linear", "hard", "stable", "instab",
    ]

    def __init__(self):
        self.tok2id = {t: i for i, t in enumerate(self.TOKENS)}
        self.id2tok = {i: t for i, t in enumerate(self.TOKENS)}
        self.vocab_size = len(self.TOKENS)
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.mask_id = 3
        self._multi = sorted([t for t in self.TOKENS[4:] if len(t) > 1], key=len, reverse=True)

    def encode_str(self, s: str, max_len: int = 34) -> list[int]:
        ids = [self.bos_id]
        i = 0
        n = len(s)
        while i < n and len(ids) < max_len - 1:
            matched = False
            for mt in self._multi:
                if s.startswith(mt, i):
                    ids.append(self.tok2id[mt])
                    i += len(mt)
                    matched = True
                    break
            if not matched:
                ch = s[i]
                if ch in self.tok2id:
                    ids.append(self.tok2id[ch])
                i += 1
        ids.append(self.eos_id)
        while len(ids) < max_len:
            ids.append(self.pad_id)
        return ids[:max_len]

    def decode_ids(self, ids: list[int]) -> str:
        out = []
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            out.append(self.id2tok.get(idx, ""))
        return "".join(out)

    @classmethod
    def format_physics_expression(cls, pi1: float, zeta: float, pi3: float, style: int) -> str:
        reg = "soft" if pi3 < -0.02 else ("linear" if pi3 < 0.08 else "hard")
        stab = "instab" if (pi3 < -0.05 and zeta < 0.11) else "stable"
        q_val = 1.0 / max(2.0 * zeta, 0.04)
        w_s = f"{pi1:.1f}"
        z_s = f"{zeta:.2f}"
        p_s = f"{pi3:+.2f}"
        q_s = f"{q_val:.1f}"

        if style == 0:  # LaTeX symbolic dialect
            return f"\\Pi_1={w_s};\\zeta={z_s};\\Pi_3={p_s};\\text{{{reg},{stab}}};Q={q_s}"
        elif style == 1:  # Buckingham dimensionless dialect
            return f"Pi:[w={w_s},z={z_s},a={p_s}]|mode={reg}|Q={q_s}|{stab}"
        elif style == 2:  # Structured code / JSON dialect
            return f"{{p1:{w_s},zeta:{z_s},pi3:{p_s},cls:{reg},Q:{q_s},{stab}}}"
        else:  # Mechanics summary dialect
            return f"freq {w_s} norm; damp {z_s}; anharm {p_s} ({reg}, Q={q_s}, {stab})"


class NonlinearOscillatorWorld:
    """
    Single-degree-of-freedom damped Duffing oscillator with piecewise-cubic strain locking
    above critical deformation x_c = 0.65:
        m * x'' + gamma_damp * x' + k_2 * x + alpha_3 * x^3
            + kappa_4 * ReLU(|x| - x_c)^3 * sgn(x) = F(t)

    Dimensionless invariants (omega_ref = 1.0 rad/s, x_c = 0.65):
        Pi_1 = omega_0 / omega_ref = sqrt(k_2 / m)
        Pi_2 = zeta                = gamma_damp / (2 * sqrt(m * k_2))
        Pi_3 = alpha_3 * x_c^2 / k_2
        Pi_4 = kappa_4 * x_c^2 / k_2
    """
    x_c = 0.65
    omega_ref = 1.0
    max_seq_len = 34
    tokenizer = MathExpressionTokenizer()

    @classmethod
    def sample_parameters(cls, n: int, seed: int = 0, ood_scale: bool = False) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        if not ood_scale:
            m = rng.uniform(0.6, 2.0, size=n)
        else:
            # 3x-5x scaled mass/stiffness/damping/force sharing identical dimensionless invariants
            m = rng.uniform(3.2, 5.5, size=n)
        pi1 = rng.uniform(1.4, 3.6, size=n)  # omega_0 / omega_ref
        omega0 = pi1 * cls.omega_ref
        k2 = m * (omega0 ** 2)
        zeta = rng.uniform(0.05, 0.28, size=n)
        gamma_damp = 2.0 * zeta * np.sqrt(m * k2)
        # Truly dimensionless Pi_3 = alpha_3 * x_c^2 / k_2 and Pi_4 = kappa_4 * x_c^2 / k_2
        pi3 = rng.uniform(-0.08, 0.22, size=n)
        alpha3 = pi3 * k2 / (cls.x_c ** 2)
        pi4 = rng.uniform(0.0, 1.25, size=n)
        kappa4 = pi4 * k2 / (cls.x_c ** 2)
        arr = np.stack([m, k2, alpha3, gamma_damp, kappa4, pi1, zeta, pi3, pi4], axis=1)
        return torch.tensor(arr, dtype=torch.float32, device=DEVICE)

    @classmethod
    def restoring_force(cls, x: torch.Tensor, k2: torch.Tensor, alpha3: torch.Tensor, kappa4: torch.Tensor) -> torch.Tensor:
        excess = F.relu(torch.abs(x) - cls.x_c)
        lock = kappa4 * (excess ** 3) * torch.sign(x)
        return k2 * x + alpha3 * (x ** 3) + lock

    @classmethod
    def simulate_rk4(cls, params: torch.Tensor, f_amp=0.32, omega_drive=None,
                     n_steps: int = 160, dt: float = 0.05, phase_shift=None, impulse_v0=None,
                     scale_force_by_k2: bool = False):
        """Vectorized fourth-order Runge-Kutta ODE integrator."""
        B = params.shape[0]
        m = params[:, 0:1]
        k2 = params[:, 1:2]
        alpha3 = params[:, 2:3]
        gamma_damp = params[:, 3:4]
        kappa4 = params[:, 4:5]
        omega0 = params[:, 5:6] * cls.omega_ref

        f_base = torch.full((B, 1), float(f_amp), device=DEVICE) if isinstance(f_amp, (int, float)) else f_amp.view(B, 1)
        f_vec = (f_base * k2 * cls.x_c) if scale_force_by_k2 else f_base
        w_vec = (0.93 * omega0) if omega_drive is None else (
            torch.full((B, 1), float(omega_drive), device=DEVICE) if isinstance(omega_drive, (int, float)) else omega_drive.view(B, 1)
        )
        phi = torch.zeros((B, 1), device=DEVICE) if phase_shift is None else phase_shift.view(B, 1)

        x = torch.zeros((B, 1), device=DEVICE)
        v = torch.zeros((B, 1), device=DEVICE) if impulse_v0 is None else impulse_v0.view(B, 1).clone()

        def accel(x_s, v_s, t_s):
            f_ext = f_vec * torch.cos(w_vec * t_s + phi) + 0.35 * f_vec * torch.cos(1.85 * w_vec * t_s + 0.5 * phi)
            return (f_ext - gamma_damp * v_s - cls.restoring_force(x_s, k2, alpha3, kappa4)) / m

        xs, vs = [], []
        t = 0.0
        for _ in range(n_steps):
            k1_x, k1_v = v, accel(x, v, t)
            k2_x, k2_v = v + 0.5 * dt * k1_v, accel(x + 0.5 * dt * k1_x, v + 0.5 * dt * k1_v, t + 0.5 * dt)
            k3_x, k3_v = v + 0.5 * dt * k2_v, accel(x + 0.5 * dt * k2_x, v + 0.5 * dt * k2_v, t + 0.5 * dt)
            k4_x, k4_v = v + dt * k3_v, accel(x + dt * k3_x, v + dt * k3_v, t + dt)
            x = torch.clamp(x + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x), -4.5, 4.5)
            v = torch.clamp(v + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v), -18.0, 18.0)
            t += dt
            xs.append(x)
            vs.append(v)
        return torch.cat(xs, dim=1), torch.cat(vs, dim=1)

    @classmethod
    def compute_fft_spectrum(cls, params: torch.Tensor, amp_scale=0.38, freq_ratio=0.93) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes discrete Fourier power spectrum via Hann-windowed torch.fft.rfft on
        256-step forced RK4 trajectories.
        """
        k2 = params[:, 1:2]
        zeta = params[:, 6:7]
        omega0 = params[:, 5:6] * cls.omega_ref
        amp_t = amp_scale if isinstance(amp_scale, torch.Tensor) else float(amp_scale)
        w_ratio = freq_ratio if isinstance(freq_ratio, torch.Tensor) else float(freq_ratio)
        f_drive = (2.1 * zeta * k2) * amp_t
        v0 = 0.5 * omega0 * amp_t
        x_tr, _ = cls.simulate_rk4(params, f_amp=f_drive, omega_drive=w_ratio * omega0,
                                   n_steps=256, dt=0.08, impulse_v0=v0)
        hann = torch.hann_window(256, device=params.device)[None, :]
        fft_x = torch.abs(torch.fft.rfft(x_tr * hann, dim=1))[:, 1:25]
        f_int = cls.restoring_force(x_tr, params[:, 1:2], params[:, 2:3], params[:, 4:5])
        fft_f = torch.abs(torch.fft.rfft(f_int * hann, dim=1))[:, 1:25] / (k2 + 1e-6)
        spec = torch.log1p(3.0 * torch.cat([fft_x, fft_f], dim=1))
        peak_x = torch.max(torch.abs(x_tr[:, 64:]), dim=1, keepdim=True).values
        return spec, peak_x

    @classmethod
    def generate_modalities(cls, params: torch.Tensor, amp_scale: float = 0.38, seed: int = 42,
                            noise_scale: float = 1.0) -> dict:
        """Generates all 4 dialects + exact nuisance ground truth for invariance probing."""
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        B = params.shape[0]
        m, k2, alpha3, gamma_damp = params[:, 0], params[:, 1], params[:, 2], params[:, 3]
        pi1, zeta, pi3 = params[:, 5], params[:, 6], params[:, 7]

        # 1. Mechanical parameter / planar frame view x_struct (R^24) with random 2D rotation angle theta
        theta = torch.rand((B, 1), generator=g, device=DEVICE) * 2 * math.pi
        c_r, s_r = torch.cos(theta), torch.sin(theta)
        # Canonical dimensionless/scaled physical coordinates (12D) + rotated planar gauge coordinates (12D)
        struct_canon = torch.stack([
            pi1 / 3.6, zeta * 3.5, pi3 * 4.0, 1.0 / (2.0 * zeta * 10.0),
            torch.log(k2 / m) / 2.5, (alpha3 * (cls.x_c ** 2)) / (k2 + 1e-6) * 4.0,
            gamma_damp / (2.0 * torch.sqrt(m * k2) + 1e-6) * 3.5,
            torch.log(m) * 0.25, torch.log(k2) * 0.18,
            (pi1 ** 2) / 12.0, pi1 * zeta, pi3 / (zeta + 0.1),
        ], dim=1)
        rot_nuis = torch.cat([
            c_r * pi1[:, None] - s_r * (4.0 * pi3[:, None]),
            s_r * pi1[:, None] + c_r * (4.0 * pi3[:, None]),
            c_r * (zeta[:, None] * 4.0), s_r * (zeta[:, None] * 4.0),
            c_r, s_r,
            torch.cos(2 * theta), torch.sin(2 * theta),
            0.08 * noise_scale * torch.randn((B, 4), generator=g, device=DEVICE),
        ], dim=1)
        x_struct = torch.cat([struct_canon + 0.08 * noise_scale * torch.randn((B, 12), generator=g, device=DEVICE), rot_nuis], dim=1)

        # 2. Steady-state RK4 displacement waveform x_traj (R^48) with random trigger phase phi_0
        phi_trig = (torch.rand((B, 1), generator=g, device=DEVICE) - 0.5) * 2 * math.pi
        x_full, _ = cls.simulate_rk4(params, f_amp=amp_scale, n_steps=160, dt=0.06,
                                     phase_shift=phi_trig, scale_force_by_k2=True)
        traj_clean = x_full[:, -96::2] * 2.2
        x_traj = traj_clean + 0.06 * noise_scale * torch.randn((B, 48), generator=g, device=DEVICE)

        # 3. Discrete Fourier power spectrum x_spec (R^48) + linear instrument baseline drift (offset b_0, slope b_1)
        spec_clean, _ = cls.compute_fft_spectrum(params, amp_scale=amp_scale)
        f_idx = torch.linspace(-1.0, 1.0, 48, device=DEVICE)[None, :]
        drift_offset = 0.22 * (torch.rand((B, 1), generator=g, device=DEVICE) - 0.5)
        drift_slope = 0.22 * (torch.rand((B, 1), generator=g, device=DEVICE) - 0.5)
        x_spec = spec_clean + drift_offset + drift_slope * f_idx + 0.05 * noise_scale * torch.randn((B, 48), generator=g, device=DEVICE)

        # 4. Tokenized mathematical expressions x_sym (Z^34) across 4 notation styles
        styles = torch.randint(0, 4, (B,), generator=g, device=DEVICE)
        sym_ids, expr_strings = [], []
        w_np, z_np, p_np, st_np = pi1.cpu().numpy(), zeta.cpu().numpy(), pi3.cpu().numpy(), styles.cpu().numpy()
        for i in range(B):
            expr = cls.tokenizer.format_physics_expression(float(w_np[i]), float(z_np[i]), float(p_np[i]), int(st_np[i]))
            expr_strings.append(expr)
            sym_ids.append(cls.tokenizer.encode_str(expr, max_len=cls.max_seq_len))
        x_sym = torch.tensor(sym_ids, dtype=torch.long, device=DEVICE)

        # Quantized semantic tuple targets (3 regimes x 5 Pi_1 bins x 5 zeta bins = 75 combinations; random chance = 1/75 = 1.33%)
        reg_cls = torch.where(pi3 < -0.02, 0, torch.where(pi3 < 0.08, 1, 2))
        w_bin = torch.clamp(((pi1 - 1.4) / 2.2 * 5.0).long(), 0, 4)
        z_bin = torch.clamp(((zeta - 0.05) / 0.23 * 5.0).long(), 0, 4)
        sem_targets = torch.stack([reg_cls, w_bin, z_bin], dim=1)

        return {
            "struct": x_struct,
            "struct_canon": struct_canon,
            "traj": x_traj,
            "traj_clean": traj_clean,
            "spec": x_spec,
            "spec_clean": spec_clean,
            "sym": x_sym,
            "styles": styles,
            "nuisances": {
                "rot_sincos": torch.cat([c_r, s_r], dim=1),
                "phase_sincos": torch.cat([torch.cos(phi_trig), torch.sin(phi_trig)], dim=1),
                "spec_drift": torch.cat([drift_offset, drift_slope], dim=1),
                "style_cls": styles,
            },
            "sem_targets": sem_targets,
            "expr_strings": expr_strings[:8],
            "invariants": torch.stack([pi1, zeta, pi3], dim=1),
            "params": params,
        }


# Backward-compatible alias
MultiscaleMechanicsWorld = NonlinearOscillatorWorld
