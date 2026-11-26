"""
Multiscale Nonlinear Mechanics World with True PyTorch FFT Spectroscopy
and Multi-Dialect Symbolic Mathematical Expression Tokenization.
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
        "\\omega_0", "\\zeta", "\\Pi_3", "\\text",
        "Pi", "w0", "w", "zeta", "z", "pi3", "a", "Q", "cls", "mode",
        "freq", "rad/s", "damp", "anharm",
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
        # Sort multi-char tokens longest-first for greedy exact tokenization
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
    def format_physics_expression(cls, omega0: float, zeta: float, pi3: float, style: int) -> str:
        reg = "soft" if pi3 < -0.04 else ("linear" if pi3 < 0.14 else "hard")
        stab = "instab" if (pi3 < -0.09 and zeta < 0.11) else "stable"
        q_val = 1.0 / max(2.0 * zeta, 0.04)
        w_s = f"{omega0:.1f}"
        z_s = f"{zeta:.2f}"
        p_s = f"{pi3:+.2f}"
        q_s = f"{q_val:.1f}"

        if style == 0:  # LaTeX symbolic dialect
            return f"\\omega_0={w_s};\\zeta={z_s};\\Pi_3={p_s};\\text{{{reg},{stab}}};Q={q_s}"
        elif style == 1:  # Buckingham dimensionless dialect
            return f"Pi:[w={w_s},z={z_s},a={p_s}]|mode={reg}|Q={q_s}|{stab}"
        elif style == 2:  # Structured code / JSON dialect
            return f"{{w0:{w_s},zeta:{z_s},pi3:{p_s},cls:{reg},Q:{q_s},{stab}}}"
        else:  # Mechanics summary dialect
            return f"freq {w_s} rad/s; damp {z_s}; anharm {p_s} ({reg}, Q={q_s}, {stab})"


class MultiscaleMechanicsWorld:
    """
    Ground-truth nonlinear physical system: damped anharmonic oscillator / fibrillar unit
    with high-strain microstructural locking above critical deformation x_c = 0.65:
        m * x'' + gamma * x' + k2 * x + alpha3 * x^3 + beta4 * ReLU(|x| - x_c)^3 * sgn(x) = F(t)

    All vibrational spectra are computed via genuine PyTorch Fast Fourier Transform (torch.fft.rfft)
    of numerically integrated RK4 trajectories.
    """
    x_c = 0.65
    max_seq_len = 34
    tokenizer = MathExpressionTokenizer()

    @staticmethod
    def sample_parameters(n: int, seed: int = 0, ood_scale: bool = False) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        if not ood_scale:
            m = rng.uniform(0.6, 2.0, size=n)
        else:
            # 3x-5x heavier/stiffer scale shift sharing identical dimensionless invariants!
            m = rng.uniform(3.2, 5.5, size=n)
        omega0 = rng.uniform(1.4, 3.6, size=n)
        k2 = m * (omega0 ** 2)
        zeta = rng.uniform(0.05, 0.28, size=n)
        gamma = 2.0 * zeta * np.sqrt(m * k2)
        pi3 = rng.uniform(-0.18, 0.45, size=n)
        alpha3 = pi3 * k2
        pi4 = rng.uniform(0.0, 2.8, size=n)
        beta4 = pi4 * k2
        arr = np.stack([m, k2, alpha3, gamma, beta4, omega0, zeta, pi3, pi4], axis=1)
        return torch.tensor(arr, dtype=torch.float32, device=DEVICE)

    @classmethod
    def restoring_force(cls, x: torch.Tensor, k2: torch.Tensor, alpha3: torch.Tensor, beta4: torch.Tensor) -> torch.Tensor:
        excess = F.relu(torch.abs(x) - cls.x_c)
        lock = beta4 * (excess ** 3) * torch.sign(x)
        return k2 * x + alpha3 * (x ** 3) + lock

    @classmethod
    def simulate_rk4(cls, params: torch.Tensor, f_amp=0.32, omega_drive=None,
                     n_steps: int = 160, dt: float = 0.05, phase_shift=None, impulse_v0=None):
        """Vectorized 4th-order Runge-Kutta ODE solver returning displacement and velocity trajectories."""
        B = params.shape[0]
        m = params[:, 0:1]
        k2 = params[:, 1:2]
        alpha3 = params[:, 2:3]
        gamma = params[:, 3:4]
        beta4 = params[:, 4:5]
        omega0 = params[:, 5:6]

        f_vec = torch.full((B, 1), float(f_amp), device=DEVICE) if isinstance(f_amp, (int, float)) else f_amp.view(B, 1)
        w_vec = (0.93 * omega0) if omega_drive is None else (
            torch.full((B, 1), float(omega_drive), device=DEVICE) if isinstance(omega_drive, (int, float)) else omega_drive.view(B, 1)
        )
        phi = torch.zeros((B, 1), device=DEVICE) if phase_shift is None else phase_shift.view(B, 1)

        x = torch.zeros((B, 1), device=DEVICE)
        v = torch.zeros((B, 1), device=DEVICE) if impulse_v0 is None else impulse_v0.view(B, 1).clone()

        def accel(x_s, v_s, t_s):
            f_ext = f_vec * torch.cos(w_vec * t_s + phi) + 0.35 * f_vec * torch.cos(1.85 * w_vec * t_s + 0.5 * phi)
            return (f_ext - gamma * v_s - cls.restoring_force(x_s, k2, alpha3, beta4)) / m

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
    def compute_true_fft_spectrum(cls, params: torch.Tensor, amp_scale: float = 0.38) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes genuine vibrational power spectral density via torch.fft.rfft on
        Hann-windowed 256-step steady-state forced RK4 trajectories!
        """
        # Scale steady-state resonant driving force by (2 * zeta * k2 * amp_scale) so linear peak
        # excursion is ~amp_scale: strictly < x_c=0.65 at low probe (~0.22) and > x_c at high probe (>1.4)!
        k2 = params[:, 1:2]
        zeta = params[:, 6:7]
        amp_t = amp_scale if isinstance(amp_scale, torch.Tensor) else float(amp_scale)
        f_drive = (2.1 * zeta * k2) * amp_t
        v0 = 0.5 * params[:, 5:6] * amp_t
        x_tr, _ = cls.simulate_rk4(params, f_amp=f_drive, n_steps=256, dt=0.08, impulse_v0=v0)
        hann = torch.hann_window(256, device=params.device)[None, :]
        # FFT of both displacement x(t) and internal restoring force F_rest(x(t)) under Hann window
        fft_x = torch.abs(torch.fft.rfft(x_tr * hann, dim=1))[:, 1:25]
        f_int = cls.restoring_force(x_tr, params[:, 1:2], params[:, 2:3], params[:, 4:5])
        fft_f = torch.abs(torch.fft.rfft(f_int * hann, dim=1))[:, 1:25] / (k2 + 1.0)
        spec = torch.log1p(3.0 * torch.cat([fft_x, fft_f], dim=1))  # 48 genuine rfft spectral bins
        peak_x = torch.max(torch.abs(x_tr[:, 64:]), dim=1, keepdim=True).values
        return spec, peak_x

    @classmethod
    def generate_modalities(cls, params: torch.Tensor, amp_scale: float = 0.38, seed: int = 42) -> dict:
        """Generates all 4 scientific dialects from true RK4 dynamics + rfft spectra + tokenized math strings."""
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        B = params.shape[0]
        m, k2, alpha3, gamma = params[:, 0], params[:, 1], params[:, 2], params[:, 3]
        omega0, zeta, pi3 = params[:, 5], params[:, 6], params[:, 7]

        # 1. Structural chain tensor x_struct (R^24 -> 6 patches of dim 4) with random 3D/2D frame rotation nuisance
        theta = torch.rand((B, 1), generator=g, device=DEVICE) * 2 * math.pi
        c_r, s_r = torch.cos(theta), torch.sin(theta)
        # 4-bead local stiffnesses & masses + rotated bond vectors
        inv_part = torch.stack([
            torch.log(m), torch.log(k2), alpha3 / 3.0, gamma,
            omega0 / 3.5, zeta * 4.0, pi3 * 2.0, torch.sqrt(m * k2) / 4.0,
            0.5 * k2 / (m + 0.5), alpha3 / (k2 + 1.0),
            torch.log1p(k2 / m), 1.0 / (2.0 * zeta * 10.0),
        ], dim=1)  # (B, 12)
        rot_nuis = torch.cat([
            c_r * omega0[:, None] - s_r * pi3[:, None],
            s_r * omega0[:, None] + c_r * pi3[:, None],
            c_r * zeta[:, None] * 4.0, s_r * zeta[:, None] * 4.0,
            torch.cos(2 * theta), torch.sin(2 * theta),
            0.12 * torch.randn((B, 6), generator=g, device=DEVICE),
        ], dim=1)  # (B, 12)
        x_struct = torch.cat([inv_part, rot_nuis], dim=1)  # (B, 24)

        # 2.Steady-state RK4 Waveform x_traj (R^48) with random trigger phase nuisance
        phi_trig = (torch.rand((B, 1), generator=g, device=DEVICE) - 0.5) * 2 * math.pi
        x_full, _ = cls.simulate_rk4(params, f_amp=amp_scale, n_steps=160, dt=0.06, phase_shift=phi_trig)
        traj_win = x_full[:, -96::2]  # (B, 48)
        x_traj = traj_win * 2.5 + 0.02 * torch.randn((B, 48), generator=g, device=DEVICE)

        # 3. Genuine rfft Vibrational Spectrum x_spec (R^48) + instrument baseline drift nuisance
        spec_clean, _ = cls.compute_true_fft_spectrum(params, amp_scale=amp_scale)
        f_idx = torch.linspace(-1.0, 1.0, 48, device=DEVICE)[None, :]
        drift = 0.08 * (torch.rand((B, 1), generator=g, device=DEVICE) - 0.5) + \
                0.08 * (torch.rand((B, 1), generator=g, device=DEVICE) - 0.5) * f_idx
        x_spec = spec_clean + drift + 0.018 * torch.randn((B, 48), generator=g, device=DEVICE)

        # 4. Tokenized Mathematical Expressions x_sym (Z^34) across 4 notation dialects
        styles = torch.randint(0, 4, (B,), generator=g, device=DEVICE)
        sym_ids = []
        expr_strings = []
        w_np, z_np, p_np, st_np = omega0.cpu().numpy(), zeta.cpu().numpy(), pi3.cpu().numpy(), styles.cpu().numpy()
        for i in range(B):
            expr = cls.tokenizer.format_physics_expression(float(w_np[i]), float(z_np[i]), float(p_np[i]), int(st_np[i]))
            expr_strings.append(expr)
            sym_ids.append(cls.tokenizer.encode_str(expr, max_len=cls.max_seq_len))
        x_sym = torch.tensor(sym_ids, dtype=torch.long, device=DEVICE)

        # Also discrete regime & quantized invariant targets for exact semantic accuracy evaluation
        reg_cls = torch.where(pi3 < -0.04, 0, torch.where(pi3 < 0.14, 1, 2))
        w_bin = torch.clamp(((omega0 - 1.4) / 2.2 * 5.0).long(), 0, 4)
        z_bin = torch.clamp(((zeta - 0.05) / 0.23 * 5.0).long(), 0, 4)
        sem_targets = torch.stack([reg_cls, w_bin, z_bin], dim=1)

        return {
            "struct": x_struct,
            "traj": x_traj,
            "spec": x_spec,
            "spec_clean": spec_clean,
            "sym": x_sym,
            "styles": styles,
            "sem_targets": sem_targets,
            "expr_strings": expr_strings[:8],
            "invariants": torch.stack([omega0, zeta, pi3], dim=1),
            "params": params,
        }
