"""
DiscoveryTransformer: Multi-Head Self-Attention PyTorch Transformer
for Multimodal Scientific Compression, Nuisance-Invariance Probing,
Cross-Dialect Attention Inspection, Second-Ring Emergence Thresholds,
and RK4+FFT Verified Latent Inverse Design.
"""

import os
import math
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
from matplotlib.colors import LinearSegmentedColormap

from .mechanics_world import NonlinearOscillatorWorld, DEVICE

# Consistent muted botanical/mineral palette matching conceptual schematics
INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TEAL_MID, TINT, PANEL = "#13795B", "#4D9B82", "#DCE9E4", "#F2F4F3"
OA, OB, OC, OCe, GRID = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882", "#D7DDDA"

SUBTLE_CMAP = LinearSegmentedColormap.from_list("subtle_phys", [SLATE, TEAL, OA, OB])
ATTN_CMAP = LinearSegmentedColormap.from_list("subtle_attn", ["#F7F9F8", TINT, TEAL_MID, TEAL, INK])


def r2_score_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    ss_res = torch.sum((y_true - y_pred) ** 2, dim=0)
    ss_tot = torch.sum((y_true - torch.mean(y_true, dim=0, keepdim=True)) ** 2, dim=0) + 1e-8
    return float(torch.mean(1.0 - ss_res / ss_tot).item())


def linear_probe_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor, reg: float = 2e-2) -> float:
    X_tr = torch.cat([z_tr, torch.ones((z_tr.shape[0], 1), device=DEVICE)], dim=1)
    X_te = torch.cat([z_te, torch.ones((z_te.shape[0], 1), device=DEVICE)], dim=1)
    W = torch.linalg.solve(X_tr.T @ X_tr + reg * torch.eye(X_tr.shape[1], device=DEVICE), X_tr.T @ y_tr)
    return r2_score_torch(y_te, X_te @ W)


def linear_probe_acc(z_tr: torch.Tensor, c_tr: torch.Tensor, z_te: torch.Tensor, c_te: torch.Tensor, n_cls: int = 4, reg: float = 5e-2) -> float:
    Y_tr = F.one_hot(c_tr, n_cls).float()
    X_tr = torch.cat([z_tr, torch.ones((z_tr.shape[0], 1), device=DEVICE)], dim=1)
    X_te = torch.cat([z_te, torch.ones((z_te.shape[0], 1), device=DEVICE)], dim=1)
    W = torch.linalg.solve(X_tr.T @ X_tr + reg * torch.eye(X_tr.shape[1], device=DEVICE), X_tr.T @ Y_tr)
    preds = (X_te @ W).argmax(dim=-1)
    return float((preds == c_te).float().mean().item())


def fit_gompertz_numpy(eps_arr: np.ndarray, y_arr: np.ndarray) -> tuple[float, float, float]:
    """Fits P(eps) = a_max * (1 - exp(-exp(-kappa * (eps - eps_c)))) over excess risk eps >= 0."""
    ec_grid = np.linspace(float(eps_arr.min()) - 0.1, float(eps_arr.max()) + 0.1, 70)
    kap_grid = np.geomspace(0.4, 14.0, 60)
    best_err, best_p = 1e18, (float(np.median(eps_arr)), 2.0, 1.0)
    a_max = float(np.clip(np.max(y_arr) * 1.02, 0.25, 1.0))
    for ec in ec_grid:
        z = np.clip(-kap_grid[:, None] * (eps_arr[None, :] - ec), -30.0, 30.0)
        pred = a_max * (1.0 - np.exp(-np.exp(z)))
        errs = np.mean((pred - y_arr[None, :]) ** 2, axis=1)
        idx = int(np.argmin(errs))
        if errs[idx] < best_err:
            best_err, best_p = float(errs[idx]), (float(ec), float(kap_grid[idx]), a_max)
    return best_p


class AttentionRecordingEncoderLayer(nn.Module):
    """Pre-norm Multi-Head Self-Attention Transformer block recording attention weights."""
    def __init__(self, d_model: int = 96, nhead: int = 4, dim_ff: int = 192, dropout: float = 0.04):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model)
        )
        self.last_attn = None

    def forward(self, x: torch.Tensor, key_padding_mask=None, record_attn: bool = False) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, weights = self.attn(
            h, h, h, key_padding_mask=key_padding_mask,
            need_weights=record_attn, average_attn_weights=False
        )
        if record_attn:
            self.last_attn = weights.detach()
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class DiscoveryTransformer(nn.Module):
    """
    Multimodal Scientific Transformer mapping M = 4 dialects into shared space Z in R^{d_z}.
    """
    MOD_IDS = {"struct": 0, "traj": 1, "spec": 2, "sym": 3}

    def __init__(self, d_model: int = 96, d_z: int = 24, nhead: int = 4, num_enc_layers: int = 3,
                 vocab_size: int = 52, max_sym_len: int = 34, disjoint_subspaces: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_z = d_z
        self.vocab_size = vocab_size
        self.max_sym_len = max_sym_len
        self.disjoint_subspaces = disjoint_subspaces

        self.patch_struct = nn.Linear(4, d_model)   # 24 -> 6 x 4
        self.patch_traj = nn.Linear(8, d_model)     # 48 -> 6 x 8
        self.patch_spec = nn.Linear(8, d_model)     # 48 -> 6 x 8
        self.sym_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mod_emb = nn.Embedding(5, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        self.enc_layers = nn.ModuleList([
            AttentionRecordingEncoderLayer(d_model=d_model, nhead=nhead, dim_ff=d_model * 2)
            for _ in range(num_enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d_model)
        self.to_z = nn.Linear(d_model, d_z)

        # Normalized modality decoders out of shared space Z (7 dimensionless canonical struct features)
        self.dec_struct = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, 128), nn.GELU(), nn.Linear(128, 7))
        self.dec_traj = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, 128), nn.GELU(), nn.Linear(128, 48))
        self.dec_spec = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, 128), nn.GELU(), nn.Linear(128, 48))
        self.sem_head = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, 96), nn.GELU(), nn.Linear(96, 3 + 5 + 5))

        # Causal Transformer Decoder for mathematical physics expressions
        self.z_to_mem = nn.Linear(d_z, d_model * 2)
        self.dec_pos = nn.Parameter(torch.randn(1, max_sym_len + 2, d_model) * 0.02)
        self.style_emb = nn.Embedding(4, d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.04, batch_first=True
        )
        self.sym_decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def _tokenize_modality(self, mod_name: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        if mod_name == "struct":
            toks = self.patch_struct(x.view(B, 6, 4))
            pad_mask = torch.zeros((B, 6), dtype=torch.bool, device=x.device)
        elif mod_name == "traj":
            s_env, _ = torch.sort(torch.abs(x), dim=1)
            toks = self.patch_traj(s_env.view(B, 6, 8))
            pad_mask = torch.zeros((B, 6), dtype=torch.bool, device=x.device)
        elif mod_name == "spec":
            toks = self.patch_spec(x.view(B, 6, 8))
            pad_mask = torch.zeros((B, 6), dtype=torch.bool, device=x.device)
        elif mod_name == "sym":
            toks = self.sym_emb(x)
            pad_mask = (x == 0)
        else:
            raise ValueError(mod_name)
        toks = toks + self.mod_emb.weight[self.MOD_IDS[mod_name]]
        return toks, pad_mask

    def encode_modalities(self, mod_dict: dict[str, torch.Tensor], record_attn: bool = False) -> torch.Tensor:
        first_x = next(iter(mod_dict.values()))
        B = first_x.shape[0]
        cls = self.cls_token.expand(B, 1, -1) + self.mod_emb.weight[4]
        seq_parts = [cls]
        mask_parts = [torch.zeros((B, 1), dtype=torch.bool, device=first_x.device)]

        for m_name in mod_dict:
            t_m, p_m = self._tokenize_modality(m_name, mod_dict[m_name])
            seq_parts.append(t_m)
            mask_parts.append(p_m)

        seq = torch.cat(seq_parts, dim=1)
        pad_mask = torch.cat(mask_parts, dim=1)
        seq = seq + self.pos_emb[:, :seq.shape[1], :]

        for layer in self.enc_layers:
            seq = layer(seq, key_padding_mask=pad_mask, record_attn=record_attn)
        z = F.layer_norm(self.to_z(self.enc_norm(seq[:, 0, :])), (self.d_z,))

        if self.disjoint_subspaces and len(mod_dict) == 1:
            slot = self.MOD_IDS[next(iter(mod_dict.keys()))]
            q = self.d_z // 4
            mask = torch.zeros_like(z)
            mask[:, slot * q:(slot + 1) * q] = 1.0
            z = z * mask
        return z

    def encode(self, mod_name: str, x: torch.Tensor) -> torch.Tensor:
        return self.encode_modalities({mod_name: x})

    def decode_sym_logits(self, z: torch.Tensor, sym_tokens: torch.Tensor, styles: torch.Tensor) -> torch.Tensor:
        B, L = sym_tokens.shape
        mem = self.z_to_mem(z).view(B, 2, self.d_model)
        mem[:, 0, :] = mem[:, 0, :] + self.style_emb(styles)
        inp_tokens = sym_tokens[:, :-1]
        tgt = self.sym_emb(inp_tokens) + self.dec_pos[:, :L - 1, :]
        causal_mask = torch.triu(torch.ones((L - 1, L - 1), dtype=torch.bool, device=z.device), diagonal=1)
        tgt_pad_mask = (inp_tokens == 0)
        out = self.sym_decoder(tgt, mem, tgt_mask=causal_mask, tgt_key_padding_mask=tgt_pad_mask)
        return self.lm_head(out)

    def sym_nll_loss(self, z: torch.Tensor, sym_tokens: torch.Tensor, styles: torch.Tensor) -> torch.Tensor:
        logits = self.decode_sym_logits(z, sym_tokens, styles)
        targets = sym_tokens[:, 1:]
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=0)


class LatentOperatorTransformer(nn.Module):
    """Residual latent operator T_dk : Z -> Z for +10% dimensionless stiffness shift."""
    def __init__(self, d_z: int = 24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z, 96), nn.GELU(), nn.Linear(96, d_z))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(z + self.net(z), (z.shape[-1],))


def traj_env(tr: torch.Tensor) -> torch.Tensor:
    s, _ = torch.sort(torch.abs(tr), dim=1)
    return s


def mask_math_tokens(sym_tensor: torch.Tensor, drop_prob: float = 0.45, seed: int = 7) -> torch.Tensor:
    g = torch.Generator(device=sym_tensor.device).manual_seed(seed)
    masked = sym_tensor.clone()
    valid = (sym_tensor > 3)
    bern = torch.rand(sym_tensor.shape, generator=g, device=sym_tensor.device) < drop_prob
    masked[valid & bern] = 3
    return masked


def mask_math_value_tokens(sym_tensor: torch.Tensor) -> torch.Tensor:
    """Masks numeric digits/signs and regime labels in encoder input so physical values must come from Z."""
    masked = sym_tensor.clone()
    # Token IDs 4..16 are 0..9, ., +, - ; IDs 47..51 are soft, linear, hard, stable, instab
    val_mask = ((sym_tensor >= 4) & (sym_tensor <= 16)) | (sym_tensor >= 47)
    masked[val_mask] = 3
    return masked


def infonce_pair(za: torch.Tensor, zb: torch.Tensor, tau: float = 0.12) -> torch.Tensor:
    za_n, zb_n = F.normalize(za, dim=-1), F.normalize(zb, dim=-1)
    logits = (za_n @ zb_n.T) / tau
    labels = torch.arange(za.shape[0], device=za.device)
    nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return 0.35 * nce + 2.5 * F.mse_loss(za, zb)


def run_transformer_experiment_1(fig_dir: str, n_seeds: int = 5) -> dict:
    print("\n=== Experiment 1: DiscoveryTransformer Multimodal Synergy, Nuisance Filtering & 6-Pair Bridges ===")
    vocab_sz = NonlinearOscillatorWorld.tokenizer.vocab_size
    p_tr = NonlinearOscillatorWorld.sample_parameters(1800, seed=101)
    p_te = NonlinearOscillatorWorld.sample_parameters(400, seed=202)
    tr_d = NonlinearOscillatorWorld.generate_modalities(p_tr, amp_scale=0.38, seed=101, noise_scale=1.2)
    te_d = NonlinearOscillatorWorld.generate_modalities(p_te, amp_scale=0.38, seed=202, noise_scale=1.2)
    print("  Sample tokenized math expressions:", tr_d["expr_strings"][:2])

    # Part A: Multimodal description-length synergy & explicit 4-nuisance filtering across M = 1..4
    # M=1: masked-value syntax skeleton alone; M=2: + noisy Spec; M=3: + noisy Traj; M=4: + noisy Struct
    mod_configs = [
        ["sym"],
        ["sym", "spec"],
        ["sym", "spec", "traj"],
        ["sym", "spec", "traj", "struct"],
    ]
    synergy = {
        m_c: {
            "lnP": [], "inv_r2": [],
            "nuis_rot_r2": [], "nuis_phase_r2": [], "nuis_drift_r2": [], "nuis_style_acc": [], "nuis_mean_r2": []
        }
        for m_c in [1, 2, 3, 4]
    }

    # Baseline raw-input nuisance decodability (verifying nuisances are strongly present in raw inputs!)
    raw_nuis = {
        "rot_r2_in_struct": max(0.0, linear_probe_r2(tr_d["struct"][:500], tr_d["nuisances"]["rot_sincos"][:500],
                                                     te_d["struct"], te_d["nuisances"]["rot_sincos"])),
        "drift_r2_in_spec": max(0.0, linear_probe_r2(tr_d["spec"][:500], tr_d["nuisances"]["spec_drift"][:500],
                                                     te_d["spec"], te_d["nuisances"]["spec_drift"])),
        "phase_r2_in_traj": max(0.0, linear_probe_r2(tr_d["traj"][:500], tr_d["nuisances"]["phase_sincos"][:500],
                                                     te_d["traj"], te_d["nuisances"]["phase_sincos"])),
        "style_acc_in_sym": linear_probe_acc(F.one_hot(tr_d["sym"][:500], vocab_sz).float().flatten(1),
                                             tr_d["nuisances"]["style_cls"][:500],
                                             F.one_hot(te_d["sym"], vocab_sz).float().flatten(1),
                                             te_d["nuisances"]["style_cls"], n_cls=4),
    }

    n_sub = 640
    tr_sym_valmask = mask_math_value_tokens(tr_d["sym"])
    te_sym_valmask = mask_math_value_tokens(te_d["sym"])

    for seed in range(n_seeds):
        for m_list in mod_configs:
            m_cnt = len(m_list)
            torch.manual_seed(1100 + seed * 37 + m_cnt)
            model = DiscoveryTransformer(d_model=96, d_z=24, nhead=4, num_enc_layers=3, vocab_size=vocab_sz).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=1e-4)

            for ep in range(48):
                model.train()
                perm = torch.randperm(n_sub, device=DEVICE)
                for idx in range(0, n_sub, 64):
                    b = perm[idx:idx + 64]
                    mod_batch = {m_name: (tr_sym_valmask[b] if m_name == "sym" else tr_d[m_name][b]) for m_name in m_list}
                    z_joint = model.encode_modalities(mod_batch)
                    loss = model.sym_nll_loss(z_joint, tr_d["sym"][b], tr_d["styles"][b])
                    if m_cnt > 1:
                        zs_phys = [model.encode(m_name, tr_d[m_name][b]) for m_name in m_list if m_name != "sym"]
                        for zp in zs_phys:
                            loss = loss + 0.35 * model.sym_nll_loss(zp, tr_d["sym"][b], tr_d["styles"][b])
                        for i_p in range(len(zs_phys)):
                            for j_p in range(i_p + 1, len(zs_phys)):
                                loss = loss + 0.45 * infonce_pair(zs_phys[i_p], zs_phys[j_p])
                    if "spec" in m_list:
                        loss = loss + 1.0 * F.mse_loss(model.dec_spec(z_joint), tr_d["spec_clean"][b])
                    if "traj" in m_list:
                        loss = loss + 0.8 * F.mse_loss(model.dec_traj(z_joint), traj_env(tr_d["traj_clean"][b]))
                    if "struct" in m_list:
                        loss = loss + 1.0 * F.mse_loss(model.dec_struct(z_joint), tr_d["struct_canon"][b][:, :7])

                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

            model.eval()
            with torch.no_grad():
                tr_mb = {m_name: (tr_sym_valmask[:n_sub] if m_name == "sym" else tr_d[m_name][:n_sub]) for m_name in m_list}
                te_mb = {m_name: (te_sym_valmask if m_name == "sym" else te_d[m_name]) for m_name in m_list}
                z_tr_j = model.encode_modalities(tr_mb)
                z_te_j = model.encode_modalities(te_mb)
                lnp = model.sym_nll_loss(z_te_j, te_d["sym"], te_d["styles"]).item()
                inv_r2 = max(0.0, linear_probe_r2(z_tr_j, tr_d["invariants"][:n_sub], z_te_j, te_d["invariants"]))

                r_rot = max(0.0, linear_probe_r2(z_tr_j, tr_d["nuisances"]["rot_sincos"][:n_sub], z_te_j, te_d["nuisances"]["rot_sincos"]))
                r_phs = max(0.0, linear_probe_r2(z_tr_j, tr_d["nuisances"]["phase_sincos"][:n_sub], z_te_j, te_d["nuisances"]["phase_sincos"]))
                r_drf = max(0.0, linear_probe_r2(z_tr_j, tr_d["nuisances"]["spec_drift"][:n_sub], z_te_j, te_d["nuisances"]["spec_drift"]))
                a_sty = linear_probe_acc(z_tr_j, tr_d["nuisances"]["style_cls"][:n_sub], z_te_j, te_d["nuisances"]["style_cls"], n_cls=4)

                synergy[m_cnt]["lnP"].append(lnp)
                synergy[m_cnt]["inv_r2"].append(inv_r2)
                synergy[m_cnt]["nuis_rot_r2"].append(r_rot)
                synergy[m_cnt]["nuis_phase_r2"].append(r_phs)
                synergy[m_cnt]["nuis_drift_r2"].append(r_drf)
                synergy[m_cnt]["nuis_style_acc"].append(a_sty)
                synergy[m_cnt]["nuis_mean_r2"].append(float(np.mean([r_rot, r_phs, r_drf])))

    # Part B: Multi-seed Chain-Paired Zero-Shot Bridges across all 6 Unpaired Directions
    pair_keys = ["St->Sp", "Sp->St", "Tr->Sy", "Sy->Tr", "St->Sy", "Sy->St"]
    hub_runs = {k: [] for k in pair_keys}
    chain_runs = {k: [] for k in pair_keys}
    cos_runs = []
    pca_2d, w0_np, attn_5x5 = None, None, None

    c1, c2, c3 = slice(0, 600), slice(600, 1200), slice(1200, 1800)

    def eval_sem_acc(logits_13, sem_true):
        # Marginal mean attribute accuracy (chance = (1/3 + 1/5 + 1/5)/3 = 0.2444)
        a0 = (logits_13[:, :3].argmax(-1) == sem_true[:, 0]).float().mean().item()
        a1 = (logits_13[:, 3:8].argmax(-1) == sem_true[:, 1]).float().mean().item()
        a2 = (logits_13[:, 8:13].argmax(-1) == sem_true[:, 2]).float().mean().item()
        return (a0 + a1 + a2) / 3.0

    for seed in range(n_seeds):
        torch.manual_seed(2026 + seed * 53)
        hub = DiscoveryTransformer(d_model=96, d_z=24, nhead=4, num_enc_layers=3, vocab_size=vocab_sz).to(DEVICE)
        opt_h = torch.optim.AdamW(hub.parameters(), lr=2.3e-3, weight_decay=1e-4)

        for ep in range(68):
            hub.train()
            perm = torch.randperm(600, device=DEVICE)
            for idx in range(0, 600, 64):
                b = perm[idx:idx + 64]
                # Cohort 1: (struct, traj)
                zs1, zt1 = hub.encode("struct", tr_d["struct"][c1][b]), hub.encode("traj", tr_d["traj"][c1][b])
                st_t1 = tr_d["struct_canon"][c1][b][:, :7]
                tr_t1 = traj_env(tr_d["traj"][c1][b])
                l1 = (0.75 * infonce_pair(zs1, zt1)
                      + 1.8 * 0.5 * (F.mse_loss(hub.dec_struct(zs1), st_t1) + F.mse_loss(hub.dec_struct(zt1), st_t1))
                      + 1.5 * 0.5 * (F.mse_loss(hub.dec_traj(zs1), tr_t1) + F.mse_loss(hub.dec_traj(zt1), tr_t1)))

                # Cohort 2: (traj, spec)
                zt2, zsp2 = hub.encode("traj", tr_d["traj"][c2][b]), hub.encode("spec", tr_d["spec"][c2][b])
                tr_t2 = traj_env(tr_d["traj"][c2][b])
                sp_t2 = tr_d["spec"][c2][b]
                l2 = (0.75 * infonce_pair(zt2, zsp2)
                      + 1.5 * 0.5 * (F.mse_loss(hub.dec_traj(zt2), tr_t2) + F.mse_loss(hub.dec_traj(zsp2), tr_t2))
                      + 1.8 * 0.5 * (F.mse_loss(hub.dec_spec(zt2), sp_t2) + F.mse_loss(hub.dec_spec(zsp2), sp_t2)))

                # Cohort 3: (spec, sym)
                zsp3, zsy3 = hub.encode("spec", tr_d["spec"][c3][b]), hub.encode("sym", tr_d["sym"][c3][b])
                sp_t3 = tr_d["spec"][c3][b]
                sem_t = tr_d["sem_targets"][c3][b]
                l_sem = 0.5 * sum(
                    F.cross_entropy(hub.sem_head(z_)[:, :3], sem_t[:, 0])
                    + F.cross_entropy(hub.sem_head(z_)[:, 3:8], sem_t[:, 1])
                    + F.cross_entropy(hub.sem_head(z_)[:, 8:13], sem_t[:, 2])
                    for z_ in (zsp3, zsy3)
                )
                l3 = (0.75 * infonce_pair(zsp3, zsy3)
                      + 1.8 * 0.5 * (F.mse_loss(hub.dec_spec(zsp3), sp_t3) + F.mse_loss(hub.dec_spec(zsy3), sp_t3))
                      + 0.35 * (hub.sym_nll_loss(zsp3, tr_d["sym"][c3][b], tr_d["styles"][c3][b])
                                + hub.sym_nll_loss(zsy3, tr_d["sym"][c3][b], tr_d["styles"][c3][b]))
                      + 0.55 * l_sem)

                # Also sparse 4-modality self-attention warmup on known embeddings (no cross-cohort ground truth!)
                loss = l1 + l2 + l3
                opt_h.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(hub.parameters(), 2.0)
                opt_h.step()

        # Pairwise multi-hop baseline trained on identical 3 cohorts
        def mlp(di, do):
            return nn.Sequential(nn.Linear(di, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, do)).to(DEVICE)

        b_st_tr, b_tr_st = mlp(24, 48), mlp(48, 7)
        b_tr_sp, b_sp_tr = mlp(48, 48), mlp(48, 48)
        b_sp_sem = mlp(48, 13)
        b_sy_emb = nn.Embedding(vocab_sz, 12).to(DEVICE)
        b_sy_sp = mlp(34 * 12, 48)
        pw_opt = torch.optim.AdamW(
            list(b_st_tr.parameters()) + list(b_tr_st.parameters()) + list(b_tr_sp.parameters())
            + list(b_sp_tr.parameters()) + list(b_sp_sem.parameters()) + list(b_sy_emb.parameters()) + list(b_sy_sp.parameters()),
            lr=2.4e-3, weight_decay=1e-4
        )
        for _ in range(55):
            perm = torch.randperm(600, device=DEVICE)
            for idx in range(0, 600, 64):
                b = perm[idx:idx + 64]
                sem_t = tr_d["sem_targets"][c3][b]
                out_sem = b_sp_sem(tr_d["spec"][c3][b])
                lpw = (
                    F.mse_loss(b_st_tr(tr_d["struct"][c1][b]), traj_env(tr_d["traj"][c1][b]))
                    + F.mse_loss(b_tr_st(traj_env(tr_d["traj"][c1][b])), tr_d["struct_canon"][c1][b][:, :7])
                    + F.mse_loss(b_tr_sp(traj_env(tr_d["traj"][c2][b])), tr_d["spec"][c2][b])
                    + F.mse_loss(b_sp_tr(tr_d["spec"][c2][b]), traj_env(tr_d["traj"][c2][b]))
                    + F.cross_entropy(out_sem[:, :3], sem_t[:, 0])
                    + F.cross_entropy(out_sem[:, 3:8], sem_t[:, 1])
                    + F.cross_entropy(out_sem[:, 8:13], sem_t[:, 2])
                    + F.mse_loss(b_sy_sp(b_sy_emb(tr_d["sym"][c3][b]).flatten(1)), tr_d["spec"][c3][b])
                )
                pw_opt.zero_grad(); lpw.backward(); pw_opt.step()

        hub.eval()
        mods = ["struct", "traj", "spec", "sym"]
        with torch.no_grad():
            z_te = {m: hub.encode(m, te_d[m]) for m in mods}
            cos_pairs = [F.cosine_similarity(z_te[mods[i]], z_te[mods[j]], dim=-1).mean().item()
                         for i in range(4) for j in range(i + 1, 4)]
            cos_runs.append(float(np.mean(cos_pairs)))

            st_true = te_d["struct_canon"][:, :7]
            tr_true = traj_env(te_d["traj"])
            sp_true = te_d["spec_clean"]

            zs_h = {
                "St->Sp": max(0.0, r2_score_torch(sp_true, hub.dec_spec(z_te["struct"]))),
                "Sp->St": max(0.0, r2_score_torch(st_true, hub.dec_struct(z_te["spec"]))),
                "Tr->Sy": eval_sem_acc(hub.sem_head(z_te["traj"]), te_d["sem_targets"]),
                "Sy->Tr": max(0.0, r2_score_torch(tr_true, hub.dec_traj(z_te["sym"]))),
                "St->Sy": eval_sem_acc(hub.sem_head(z_te["struct"]), te_d["sem_targets"]),
                "Sy->St": max(0.0, r2_score_torch(st_true, hub.dec_struct(z_te["sym"]))),
            }
            sy_flat = b_sy_emb(te_d["sym"]).flatten(1)
            zs_c = {
                "St->Sp": max(0.0, r2_score_torch(sp_true, b_tr_sp(b_st_tr(te_d["struct"])))),
                "Sp->St": max(0.0, r2_score_torch(st_true, b_tr_st(b_sp_tr(te_d["spec"])))),
                "Tr->Sy": eval_sem_acc(b_sp_sem(b_tr_sp(tr_true)), te_d["sem_targets"]),
                "Sy->Tr": max(0.0, r2_score_torch(tr_true, b_sp_tr(b_sy_sp(sy_flat)))),
                "St->Sy": eval_sem_acc(b_sp_sem(b_tr_sp(b_st_tr(te_d["struct"]))), te_d["sem_targets"]),
                "Sy->St": max(0.0, r2_score_torch(st_true, b_tr_st(b_sp_tr(b_sy_sp(sy_flat))))),
            }
            for k in pair_keys:
                hub_runs[k].append(zs_h[k])
                chain_runs[k].append(zs_c[k])

            if seed == 0:
                _ = hub.encode_modalities({
                    "struct": te_d["struct"][:64], "traj": te_d["traj"][:64],
                    "spec": te_d["spec"][:64], "sym": te_d["sym"][:64][:, :14]
                }, record_attn=True)
                raw_attn = hub.enc_layers[-1].last_attn.mean(dim=(0, 1)).cpu().numpy()
                blk_slices = [slice(0, 1), slice(1, 7), slice(7, 13), slice(13, 19), slice(19, 33)]
                attn_5x5 = np.zeros((5, 5))
                for r_i, sr in enumerate(blk_slices):
                    for c_j, sc in enumerate(blk_slices):
                        attn_5x5[r_i, c_j] = float(raw_attn[sr, sc].sum() / max(sr.stop - sr.start, 1))

                z_cat = torch.cat([z_te[m][:90] for m in mods], dim=0)
                z_c = z_cat - z_cat.mean(dim=0, keepdim=True)
                _, _, Vh = torch.linalg.svd(z_c, full_matrices=False)
                pca_2d = (z_c @ Vh[:2].T).cpu().numpy()
                w0_np = te_d["invariants"][:90, 0].cpu().numpy()

    res = {
        "raw_input_nuisance_leakage": raw_nuis,
        "synergy": {
            str(k): {
                m: {"mean": float(np.mean(v[m])), "std": float(np.std(v[m]))}
                for m in ["lnP", "inv_r2", "nuis_rot_r2", "nuis_phase_r2", "nuis_drift_r2", "nuis_style_acc", "nuis_mean_r2"]
            }
            for k, v in synergy.items()
        },
        "mean_cross_modal_cosine": {"mean": float(np.mean(cos_runs)), "std": float(np.std(cos_runs))},
        "zeroshot_chance_levels": {"regression_r2": 0.0, "marginal_sem_acc": (1.0 / 3.0 + 1.0 / 5.0 + 1.0 / 5.0) / 3.0},
        "zeroshot_hub": {k: {"mean": float(np.mean(hub_runs[k])), "std": float(np.std(hub_runs[k]))} for k in pair_keys},
        "zeroshot_chained": {k: {"mean": float(np.mean(chain_runs[k])), "std": float(np.std(chain_runs[k]))} for k in pair_keys},
        "zeroshot_hub_mean": float(np.mean([np.mean(hub_runs[k]) for k in pair_keys])),
        "zeroshot_chained_mean": float(np.mean([np.mean(chain_runs[k]) for k in pair_keys])),
        "attn_5x5": attn_5x5.tolist(),
        "sample_expressions": tr_d["expr_strings"][:4],
    }
    print(f"  Exp 1 complete: Math lnP M=1: {res['synergy']['1']['lnP']['mean']:.3f} -> M=4: {res['synergy']['4']['lnP']['mean']:.3f} | "
          f"Inv R^2: {res['synergy']['1']['inv_r2']['mean']:.3f} -> {res['synergy']['4']['inv_r2']['mean']:.3f} | "
          f"Nuis R^2(M=4)={res['synergy']['4']['nuis_mean_r2']['mean']:.3f} | "
          f"Zero-shot Hub={res['zeroshot_hub_mean']:.3f} vs Chained={res['zeroshot_chained_mean']:.3f}")

    _plot_exp1(res, pca_2d, w0_np, attn_5x5, fig_dir)
    return res


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.3)


def _plot_exp1(res: dict, pca_2d: np.ndarray, w0_np: np.ndarray, attn_5x5: np.ndarray, fig_dir: str):
    fig = plt.figure(figsize=(7.5, 2.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 1.10, 1.06], wspace=0.48, left=0.068, right=0.988, bottom=0.21, top=0.84)

    ax0 = fig.add_subplot(gs[0])
    _style_ax(ax0)
    ms = np.array([1, 2, 3, 4])
    lnp_m = [res["synergy"][str(k)]["lnP"]["mean"] for k in ms]
    lnp_s = [res["synergy"][str(k)]["lnP"]["std"] for k in ms]
    inv_m = [res["synergy"][str(k)]["inv_r2"]["mean"] for k in ms]
    inv_s = [res["synergy"][str(k)]["inv_r2"]["std"] for k in ms]
    nuis_m = [res["synergy"][str(k)]["nuis_mean_r2"]["mean"] for k in ms]
    nuis_s = [res["synergy"][str(k)]["nuis_mean_r2"]["std"] for k in ms]

    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.spines["left"].set_visible(False)
    ax0_r.spines["right"].set_color("#B8C2BE")

    l1 = ax0.errorbar(ms, lnp_m, yerr=lnp_s, color=OB, marker="o", ms=4.4, lw=1.4, capsize=2.2, label=r"Math $\ln\mathcal{P}$")
    l2 = ax0_r.errorbar(ms, inv_m, yerr=inv_s, color=TEAL, marker="s", ms=4.2, lw=1.4, ls="--", capsize=2.2, label=r"Invariant $R^2(U)$")
    l3 = ax0_r.errorbar(ms, nuis_m, yerr=nuis_s, color=SLATE, marker="^", ms=4.0, lw=1.1, ls=":", capsize=2.0, label=r"Nuisance $R^2(N)$")

    ax0.set_xticks(ms)
    ax0.set_xticklabels(["1\n(Syntax)", "2\n(+Spec)", "3\n(+Traj)", "4\n(+Struct)"], fontsize=6.0)
    ax0.set_xlabel("Modalities fused $M$", fontsize=7.1, color=INK)
    ax0.set_ylabel(r"Conditional math $\ln\mathcal{P}$ (nats)", fontsize=7.0, color=OB)
    ax0_r.set_ylabel(r"Linear probe $R^2$", fontsize=7.0, color=TEAL, labelpad=3)
    ax0_r.set_ylim(-0.04, 1.05)
    ax0_r.tick_params(axis="y", labelsize=6.3, colors=TEAL)
    ax0.grid(True, color=GRID, lw=0.5, ls=":")
    ax0.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
               loc="center right", fontsize=5.1, frameon=True, facecolor="white", edgecolor=GRID)
    ax0.set_title("(a) Cross-modal MDL & nuisance sieve", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    ax1 = fig.add_subplot(gs[1])
    _style_ax(ax1)
    markers, m_labels = ["o", "^", "s", "D"], ["Struct", "Traj", "Spec", "Math"]
    n_p = len(w0_np)
    norm = mpl.colors.Normalize(vmin=w0_np.min(), vmax=w0_np.max())
    for k in range(4):
        pts = pca_2d[k * n_p:(k + 1) * n_p]
        sc = ax1.scatter(pts[:42, 0], pts[:42, 1], c=w0_np[:42], cmap=SUBTLE_CMAP, norm=norm,
                         marker=markers[k], s=16, alpha=0.84, edgecolors="white", linewidths=0.3, label=m_labels[k])
    for s_i in [3, 12, 22, 31, 39]:
        c_pts = np.array([pca_2d[k * n_p + s_i] for k in range(4)])
        ax1.plot(c_pts[:, 0], c_pts[:, 1], color=INK2, lw=0.5, alpha=0.45, zorder=1)
    cb = fig.colorbar(sc, ax=ax1, pad=0.025, fraction=0.046)
    cb.set_label(r"$\Pi_1$", fontsize=6.6, labelpad=2, color=INK)
    cb.ax.tick_params(labelsize=5.5, colors=INK2)
    cb.outline.set_edgecolor("#B8C2BE")
    cb.outline.set_linewidth(0.5)
    ax1.set_xlabel("CLS principal component 1", fontsize=7.1, color=INK)
    ax1.set_ylabel("CLS PC 2", fontsize=7.1, color=INK, labelpad=2)
    ax1.grid(True, color=GRID, lw=0.5, ls=":")
    ax1.legend(loc="upper left", fontsize=5.2, ncol=2, frameon=True, facecolor="white", edgecolor=GRID, handletextpad=0.2, columnspacing=0.4)
    ax1.set_title(r"(b) Chain-aligned $\mathcal{Z}$ ($\overline{\cos}=%.2f$)" % res["mean_cross_modal_cosine"]["mean"],
                  fontsize=7.8, fontweight="normal", color=INK, pad=7)

    ax2 = fig.add_subplot(gs[2])
    _style_ax(ax2)
    keys = ["St->Sp", "Sp->St", "Tr->Sy", "Sy->Tr", "St->Sy", "Sy->St"]
    disp = [r"St$\to$Sp", r"Sp$\to$St", r"Tr$\to$Ma", r"Ma$\to$Tr", r"St$\to$Ma", r"Ma$\to$St"]
    x_pos = np.arange(len(keys)); wb = 0.36
    c_m = [res["zeroshot_chained"][k]["mean"] for k in keys]
    c_s = [res["zeroshot_chained"][k]["std"] for k in keys]
    h_m = [res["zeroshot_hub"][k]["mean"] for k in keys]
    h_s = [res["zeroshot_hub"][k]["std"] for k in keys]
    ax2.bar(x_pos - wb / 2, c_m, yerr=c_s, capsize=1.6, error_kw=dict(lw=0.7, ecolor=INK2),
            width=wb, color=SLATE, alpha=0.76, label="Chained MLPs")
    ax2.bar(x_pos + wb / 2, h_m, yerr=h_s, capsize=1.6, error_kw=dict(lw=0.7, ecolor=INK),
            width=wb, color=TEAL, alpha=0.90, label=r"Shared $\mathcal{Z}$ (unpaired)")
    ax2.set_xticks(x_pos); ax2.set_xticklabels(disp, fontsize=5.9, rotation=24, ha="right")
    ax2.set_ylim(0, 1.06); ax2.set_ylabel("Fidelity ($R^2$ or Acc.)", fontsize=7.0, color=INK, labelpad=2)
    ax2.grid(True, axis="y", color=GRID, lw=0.5, ls=":")
    ax2.legend(loc="upper right", fontsize=5.2, frameon=True, facecolor="white", edgecolor=GRID)
    ax2.set_title("(c) All 6 unpaired bridges", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"Fig_exp1_shared_representation.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)

    # Supplementary Figure S1: Cross-Modal Multi-Head Self-Attention Heatmap (unbolded Arial, subtle palette)
    fig_s, ax_s = plt.subplots(figsize=(4.4, 3.55))
    im = ax_s.imshow(attn_5x5, cmap=ATTN_CMAP, vmin=0.0)
    lbls = ["[CLS]", "Struct\npatches", "Waveform\npatches", "Spectrum\npatches", "Math\ntokens"]
    ax_s.set_xticks(range(5)); ax_s.set_xticklabels(lbls, fontsize=7.1, color=INK)
    ax_s.set_yticks(range(5)); ax_s.set_yticklabels(lbls, fontsize=7.1, color=INK)
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#B8C2BE"); sp.set_linewidth(0.6)
    for i in range(5):
        for j in range(5):
            ax_s.text(j, i, f"{attn_5x5[i, j]:.2f}", ha="center", va="center",
                      fontsize=7.0, color="white" if attn_5x5[i, j] > attn_5x5.max() * 0.62 else INK)
    cb_s = fig_s.colorbar(im, ax=ax_s, fraction=0.046, pad=0.04)
    cb_s.set_label("Aggregated attention mass", fontsize=7.2, color=INK)
    cb_s.ax.tick_params(labelsize=6.4, colors=INK2)
    cb_s.outline.set_edgecolor("#B8C2BE"); cb_s.outline.set_linewidth(0.6)
    ax_s.set_title("DiscoveryTransformer cross-dialect self-attention", fontsize=8.4, fontweight="normal", color=INK, pad=8)
    fig_s.tight_layout()
    for ext in ("pdf", "png"):
        fig_s.savefig(os.path.join(fig_dir, f"Fig_S1_transformer_attention.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig_s)


def _eval_transformer_second_ring(hub: DiscoveryTransformer, op_net: LatentOperatorTransformer,
                                  pack: dict, b_budget: int = 1, run_inv_design: bool = True) -> dict:
    hub.eval(); op_net.eval()
    te_b, te_ood, roll_sp = pack["test"], pack["ood"], pack["roll_specs"]
    with torch.no_grad():
        # 1. Zero-shot Spectrum -> Symbolic 3-tuple exact match (random chance = 1/(3*5*5) = 1.33%)
        z_sp = hub.encode("spec", te_b["spec"])
        sem_logits = hub.sem_head(z_sp)
        m0 = (sem_logits[:, :3].argmax(-1) == te_b["sem_targets"][:, 0])
        m1 = (sem_logits[:, 3:8].argmax(-1) == te_b["sem_targets"][:, 1])
        m2 = (sem_logits[:, 8:13].argmax(-1) == te_b["sem_targets"][:, 2])
        zeroshot_tuple = float((m0 & m1 & m2).float().mean().item())

        # 2. OOD Dimensionless Scale Analogy (m in [3.2, 5.5] vs [0.6, 2.0]; random chance computed on random perm)
        z_ood = F.normalize(hub.encode("struct", te_ood["struct"]), dim=-1)
        z_ref = F.normalize(z_sp, dim=-1)
        sim = z_ood @ z_ref.T
        inv_std = torch.std(te_b["invariants"], dim=0, keepdim=True) + 1e-6
        if b_budget == 1:
            idx = sim.argmax(dim=1)
            rel = torch.norm((te_ood["invariants"] - te_b["invariants"][idx]) / inv_std, dim=1)
            ood_analogy = float((rel < 0.65).float().mean().item())
        else:
            topk = torch.topk(sim, k=min(b_budget, sim.shape[1]), dim=1).indices
            hits = [torch.norm((te_ood["invariants"][i:i + 1] - te_b["invariants"][topk[i]]) / inv_std, dim=1).min().item() < 0.65
                    for i in range(z_ood.shape[0])]
            ood_analogy = float(np.mean(hits))

        # 3. Multi-step latent operator composition rollout (k=3 and k=8)
        # With B > 1 stochastic latent dropout/perturbation candidates verified against ODE spectrum consistency!
        roll = {}
        if b_budget == 1:
            z_c = hub.encode("struct", pack["roll_init"]["struct"])
            for k_s in range(1, 9):
                z_c = op_net(z_c)
                if k_s in (3, 8):
                    mse_k = torch.mean((hub.dec_spec(z_c) - roll_sp[k_s]) ** 2, dim=1)
                    roll[k_s] = float((mse_k < 0.015).float().mean().item())
        else:
            z_base = hub.encode("struct", pack["roll_init"]["struct"])
            best_m3 = torch.full((z_base.shape[0],), 1e9, device=DEVICE)
            best_m8 = torch.full((z_base.shape[0],), 1e9, device=DEVICE)
            g_r = torch.Generator(device=DEVICE).manual_seed(7100)
            for b_i in range(b_budget):
                eps_z = 0.0 if b_i == 0 else (0.12 * torch.randn(z_base.shape, generator=g_r, device=DEVICE))
                z_c = F.layer_norm(z_base + eps_z, (hub.d_z,))
                for k_s in range(1, 9):
                    z_c = op_net(z_c)
                    if k_s == 3:
                        best_m3 = torch.minimum(best_m3, torch.mean((hub.dec_spec(z_c) - roll_sp[3]) ** 2, dim=1))
                    elif k_s == 8:
                        best_m8 = torch.minimum(best_m8, torch.mean((hub.dec_spec(z_c) - roll_sp[8]) ** 2, dim=1))
            roll[3] = float((best_m3 < 0.015).float().mean().item())
            roll[8] = float((best_m8 < 0.015).float().mean().item())

    if not run_inv_design:
        return {"zeroshot_tuple": zeroshot_tuple, "ood_analogy": ood_analogy,
                "rollout_k3": roll[3], "rollout_k8": roll[8], "inv_design": 0.0}

    # 4. Autograd Latent Inverse Design -> Verified in RK4 + FFT Solver
    n_des = 36
    tgt_sp = te_b["spec_clean"][:n_des].detach()
    best_mse = torch.full((n_des,), 1e9, device=DEVICE)
    best_sp0 = np.zeros(48)

    for r in range(b_budget):
        torch.manual_seed(6000 + r)
        z_opt = torch.randn((n_des, hub.d_z), device=DEVICE, requires_grad=True)
        opt_z = torch.optim.Adam([z_opt], lr=0.15)
        for _ in range(42):
            zn = F.layer_norm(z_opt, (hub.d_z,))
            if hub.disjoint_subspaces:
                q = hub.d_z // 4
                m_sp = torch.zeros_like(zn); m_sp[:, 2 * q:3 * q] = 1.0
                sp_h = hub.dec_spec(zn * m_sp)
            else:
                sp_h = hub.dec_spec(zn)
            lz = F.mse_loss(sp_h, tgt_sp, reduction="sum") + 0.002 * (z_opt ** 2).sum()
            opt_z.zero_grad(); lz.backward(); opt_z.step()

        with torch.no_grad():
            zf = F.layer_norm(z_opt, (hub.d_z,))
            if hub.disjoint_subspaces:
                q = hub.d_z // 4
                m_st = torch.zeros_like(zf); m_st[:, 0:q] = 1.0
                st_h = hub.dec_struct(zf * m_st)
            else:
                st_h = hub.dec_struct(zf)
            # Recover dimensionless (Pi_1, zeta, Pi_3) from canonical struct output (pi1/3.6, zeta*3.5, pi3*4.0)
            pi1_c = torch.clamp(st_h[:, 0] * 3.6, 1.3, 3.8)
            zeta_c = torch.clamp(st_h[:, 1] / 3.5, 0.04, 0.32)
            pi3_c = torch.clamp(st_h[:, 2] / 4.0, -0.10, 0.26)
            mc = torch.ones_like(pi1_c)
            kc = mc * (pi1_c ** 2)
            ac = pi3_c * kc / (NonlinearOscillatorWorld.x_c ** 2)
            gc = 2.0 * zeta_c * torch.sqrt(mc * kc)
            zr = torch.zeros_like(mc)
            cand_p = torch.stack([mc, kc, ac, gc, zr, pi1_c, zeta_c, pi3_c, zr], dim=1)
            sim_sp, _ = NonlinearOscillatorWorld.compute_fft_spectrum(cand_p, amp_scale=0.38)
            mse_p = torch.mean((tgt_sp - sim_sp) ** 2, dim=1)
            if mse_p[0].item() < best_mse[0].item():
                best_sp0 = sim_sp[0].cpu().numpy()
            best_mse = torch.minimum(best_mse, mse_p)

    return {
        "zeroshot_tuple": zeroshot_tuple,
        "ood_analogy": ood_analogy,
        "rollout_k3": roll[3],
        "rollout_k8": roll[8],
        "inv_design": float((best_mse < 0.010).float().mean().item()),
        "target_sp0": tgt_sp[0].cpu().numpy(),
        "sim_sp0": best_sp0,
    }


def run_transformer_experiment_2(fig_dir: str, n_seeds: int = 5) -> dict:
    print("\n=== Experiment 2: Second-Ring Thresholds, Depth Scaling & Strictly Matched-lnP Counterfactual ===")
    vocab_sz = NonlinearOscillatorWorld.tokenizer.vocab_size
    p_tr = NonlinearOscillatorWorld.sample_parameters(1800, seed=301)
    p_te = NonlinearOscillatorWorld.sample_parameters(320, seed=302)
    p_ood = NonlinearOscillatorWorld.sample_parameters(220, seed=303, ood_scale=True)

    tr_d = NonlinearOscillatorWorld.generate_modalities(p_tr, amp_scale=0.38, seed=301, noise_scale=0.8)
    te_d = NonlinearOscillatorWorld.generate_modalities(p_te, amp_scale=0.38, seed=302, noise_scale=0.8)
    ood_d = NonlinearOscillatorWorld.generate_modalities(p_ood, amp_scale=0.38, seed=303, noise_scale=0.8)

    # Compute exact random-chance levels on held-out test set
    with torch.no_grad():
        inv_std = torch.std(te_d["invariants"], dim=0, keepdim=True) + 1e-6
        g_ch = torch.Generator(device=DEVICE).manual_seed(999)
        r_idx = torch.randint(0, te_d["invariants"].shape[0], (ood_d["invariants"].shape[0],), generator=g_ch, device=DEVICE)
        chance_ood_b1 = float((torch.norm((ood_d["invariants"] - te_d["invariants"][r_idx]) / inv_std, dim=1) < 0.65).float().mean().item())
        p_rand_des = NonlinearOscillatorWorld.sample_parameters(360, seed=998)
        p_rand_des[:, 4] = 0.0; p_rand_des[:, 8] = 0.0
        sp_rand, _ = NonlinearOscillatorWorld.compute_fft_spectrum(p_rand_des, amp_scale=0.38)
        tgt_rep = te_d["spec_clean"][:36].repeat(10, 1)
        chance_inv_b1 = float((torch.mean((tgt_rep - sp_rand) ** 2, dim=1) < 0.010).float().mean().item())

    chance_levels = {
        "zeroshot_tuple": 1.0 / 75.0,
        "ood_analogy_B1": chance_ood_b1,
        "rollout_k3_B1": 0.0,
        "rollout_k8_B1": 0.0,
        "inv_design_B1": chance_inv_b1,
    }

    p_r0 = p_te[:140].clone(); p_r0[:, 4] = 0.0; p_r0[:, 8] = 0.0
    roll_init = NonlinearOscillatorWorld.generate_modalities(p_r0, amp_scale=0.38, seed=777, noise_scale=0.8)
    roll_specs = {}
    pc = p_r0.clone()
    for ks in range(1, 9):
        pc = pc.clone()
        pc[:, 1] *= 1.10
        pc[:, 2] = pc[:, 7] * pc[:, 1] / (NonlinearOscillatorWorld.x_c ** 2)
        pc[:, 5] = torch.sqrt(pc[:, 1] / pc[:, 0])
        pc[:, 6] = pc[:, 3] / (2.0 * torch.sqrt(pc[:, 0] * pc[:, 1]))
        if ks in (3, 8):
            sp_k, _ = NonlinearOscillatorWorld.compute_fft_spectrum(pc, amp_scale=0.38)
            roll_specs[ks] = sp_k

    p_tr_nx = p_tr[:900].clone()
    p_tr_nx[:, 1] *= 1.10
    p_tr_nx[:, 2] = p_tr_nx[:, 7] * p_tr_nx[:, 1] / (NonlinearOscillatorWorld.x_c ** 2)
    p_tr_nx[:, 5] = torch.sqrt(p_tr_nx[:, 1] / p_tr_nx[:, 0])
    p_tr_nx[:, 6] = p_tr_nx[:, 3] / (2.0 * torch.sqrt(p_tr_nx[:, 0] * p_tr_nx[:, 1]))
    tr_nx_d = NonlinearOscillatorWorld.generate_modalities(p_tr_nx, amp_scale=0.38, seed=301, noise_scale=0.8)

    pack = {"test": te_d, "ood": ood_d, "roll_init": roll_init, "roll_specs": roll_specs}
    te_sym_m = mask_math_tokens(te_d["sym"], drop_prob=0.45, seed=88)

    # 15 dense log-spaced checkpoints up to epoch 96 across seeds
    eval_eps = [0, 1, 2, 4, 6, 9, 13, 18, 25, 34, 45, 58, 72, 84, 96]
    cap_keys = ["zeroshot_tuple", "ood_analogy", "rollout_k3", "rollout_k8", "inv_design"]

    traj_seeds = []
    cf_runs = {k: {m: [] for m in ["lnP"] + cap_keys} for k in ["unimodal_U", "shared_S_B1", "shared_S_B12"]}
    sp_true_plot, sp_s_plot, sp_u_plot = None, None, None

    for seed in range(n_seeds):
        torch.manual_seed(42 + seed * 101)
        hub_s = DiscoveryTransformer(d_model=96, d_z=24, nhead=4, num_enc_layers=3, vocab_size=vocab_sz).to(DEVICE)
        op_s = LatentOperatorTransformer(d_z=24).to(DEVICE)
        opt_s = torch.optim.AdamW(list(hub_s.parameters()) + list(op_s.parameters()), lr=2.4e-3, weight_decay=1e-4)

        seed_traj = []
        for ep in range(max(eval_eps) + 1):
            # Record full 15-checkpoint trajectory on seed 0 (with B=12 verification as in Prop. 2) and final on all 5 seeds
            if (seed == 0 and ep in eval_eps):
                hub_s.eval()
                with torch.no_grad():
                    z_sy = hub_s.encode("sym", te_sym_m)
                    z_sp = hub_s.encode("spec", te_d["spec"])
                    z_st = hub_s.encode("struct", te_d["struct"])
                    lnp = hub_s.sym_nll_loss(z_sy, te_d["sym"], te_d["styles"]).item()
                    j_loss = (lnp
                              + 2.0 * F.mse_loss(hub_s.dec_spec(z_st), te_d["spec_clean"]).item()
                              + 2.0 * F.mse_loss(hub_s.dec_struct(z_sp), te_d["struct_canon"][:, :7]).item())
                caps_b12 = _eval_transformer_second_ring(hub_s, op_s, pack, b_budget=12, run_inv_design=True)
                seed_traj.append({"epoch": ep, "lnP": lnp, "joint_loss": j_loss,
                                  **{k: caps_b12[k] for k in cap_keys}})
            if ep == max(eval_eps):
                break

            hub_s.train(); op_s.train()
            perm = torch.randperm(1800, device=DEVICE)
            for idx in range(0, 1800, 64):
                b = perm[idx:idx + 64]
                sym_m = mask_math_tokens(tr_d["sym"][b], drop_prob=0.45, seed=ep * 13 + idx + seed)
                zs = [hub_s.encode(m, tr_d[m][b]) for m in ["struct", "traj", "spec", "sym"]]
                z_sym_m = hub_s.encode("sym", sym_m)
                z_bar = torch.stack(zs, dim=0).mean(dim=0)
                sem_t = tr_d["sem_targets"][b]

                loss = hub_s.sym_nll_loss(z_sym_m, tr_d["sym"][b], tr_d["styles"][b])
                for zi in zs:
                    sh = hub_s.sem_head(zi)
                    l_sem = (F.cross_entropy(sh[:, :3], sem_t[:, 0])
                             + F.cross_entropy(sh[:, 3:8], sem_t[:, 1])
                             + F.cross_entropy(sh[:, 8:13], sem_t[:, 2]))
                    loss = loss + (
                        0.30 * hub_s.sym_nll_loss(zi, tr_d["sym"][b], tr_d["styles"][b])
                        + 1.6 * F.mse_loss(hub_s.dec_spec(zi), tr_d["spec_clean"][b])
                        + 0.8 * F.mse_loss(hub_s.dec_traj(zi), traj_env(tr_d["traj"][b]))
                        + 1.5 * F.mse_loss(hub_s.dec_struct(zi), tr_d["struct_canon"][b][:, :7])
                        + 0.40 * l_sem
                        + 0.9 * F.mse_loss(zi, z_bar.detach())
                    ) / 4.0

                b_op = b[b < 900]
                if len(b_op) > 4:
                    z0 = hub_s.encode("struct", tr_d["struct"][b_op])
                    z1_t = hub_s.encode("struct", tr_nx_d["struct"][b_op]).detach()
                    z1_h = op_s(z0)
                    loss = loss + 1.6 * F.mse_loss(z1_h, z1_t) + 1.3 * F.mse_loss(hub_s.dec_spec(z1_h), tr_nx_d["spec_clean"][b_op])

                opt_s.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(hub_s.parameters(), 2.0)
                opt_s.step()

        if seed == 0:
            traj_seeds = seed_traj

        hub_s.eval()
        with torch.no_grad():
            s_lnp = hub_s.sym_nll_loss(hub_s.encode("sym", te_sym_m), te_d["sym"], te_d["styles"]).item()

        # Train Unaligned Counterfactual U until its unimodal math lnP is <= shared S lnP!
        torch.manual_seed(299 + seed * 101)
        hub_u = DiscoveryTransformer(d_model=96, d_z=24, nhead=4, num_enc_layers=3, vocab_size=vocab_sz, disjoint_subspaces=True).to(DEVICE)
        op_u = LatentOperatorTransformer(d_z=24).to(DEVICE)
        opt_u = torch.optim.AdamW(list(hub_u.parameters()) + list(op_u.parameters()), lr=2.6e-3, weight_decay=5e-5)

        u_lnp = 99.0
        for ep_u in range(130):
            hub_u.train(); op_u.train()
            perm = torch.randperm(1800, device=DEVICE)
            for idx in range(0, 1800, 64):
                b = perm[idx:idx + 64]
                sym_m = mask_math_tokens(tr_d["sym"][b], drop_prob=0.45, seed=ep_u * 19 + idx + seed)
                z_sy = hub_u.encode("sym", sym_m)
                z_sp = hub_u.encode("spec", tr_d["spec"][b])
                z_trj = hub_u.encode("traj", tr_d["traj"][b])
                z_st = hub_u.encode("struct", tr_d["struct"][b])
                sem_t = tr_d["sem_targets"][b]
                sh_sy = hub_u.sem_head(z_sy)
                lu = (1.3 * hub_u.sym_nll_loss(z_sy, tr_d["sym"][b], tr_d["styles"][b])
                      + F.mse_loss(hub_u.dec_spec(z_sp), tr_d["spec_clean"][b])
                      + F.mse_loss(hub_u.dec_traj(z_trj), traj_env(tr_d["traj"][b]))
                      + F.mse_loss(hub_u.dec_struct(z_st), tr_d["struct_canon"][b][:, :7])
                      + 0.25 * F.cross_entropy(sh_sy[:, :3], sem_t[:, 0]))
                b_op = b[b < 900]
                if len(b_op) > 4:
                    lu = lu + F.mse_loss(op_u(hub_u.encode("struct", tr_d["struct"][b_op])),
                                         hub_u.encode("struct", tr_nx_d["struct"][b_op]).detach())
                opt_u.zero_grad(); lu.backward()
                nn.utils.clip_grad_norm_(hub_u.parameters(), 2.0)
                opt_u.step()

            hub_u.eval()
            with torch.no_grad():
                u_lnp = hub_u.sym_nll_loss(hub_u.encode("sym", te_sym_m), te_d["sym"], te_d["styles"]).item()
            if ep_u >= 45 and u_lnp <= s_lnp:
                break

        caps_u = _eval_transformer_second_ring(hub_u, op_u, pack, b_budget=1, run_inv_design=True)
        caps_s1 = _eval_transformer_second_ring(hub_s, op_s, pack, b_budget=1, run_inv_design=True)
        caps_s12 = _eval_transformer_second_ring(hub_s, op_s, pack, b_budget=12, run_inv_design=True)

        cf_runs["unimodal_U"]["lnP"].append(float(u_lnp))
        cf_runs["shared_S_B1"]["lnP"].append(float(s_lnp))
        cf_runs["shared_S_B12"]["lnP"].append(float(s_lnp))
        for k in cap_keys:
            cf_runs["unimodal_U"][k].append(caps_u[k])
            cf_runs["shared_S_B1"][k].append(caps_s1[k])
            cf_runs["shared_S_B12"][k].append(caps_s12[k])

        if seed == 0:
            sp_true_plot, sp_s_plot, sp_u_plot = caps_s12["target_sp0"], caps_s12["sim_sp0"], caps_u["sim_sp0"]

    def summarize_cf(d_in):
        return {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in d_in.items()}

    cf_summary = {rk: summarize_cf(cf_runs[rk]) for rk in cf_runs}

    # Depth scaling check (k=3 -> k=8 at B=1) and correlated rollout B_eff check (B=1 -> B=12)
    p_k3 = cf_summary["shared_S_B1"]["rollout_k3"]["mean"]
    p_k8 = cf_summary["shared_S_B1"]["rollout_k8"]["mean"]
    pred_k8_from_k3 = float(max(0.0, p_k3) ** (8.0 / 3.0))

    def calc_b_eff(p1, p12):
        if p1 <= 1e-5 or p1 >= 0.999 or p12 >= 0.999:
            return 1.0
        return float(math.log(max(1e-6, 1.0 - p12)) / math.log(max(1e-6, 1.0 - p1)))

    res = {
        "chance_levels": chance_levels,
        "trajectory_B12": traj_seeds,
        "counterfactual": cf_summary,
        "scaling_checks": {
            "rollout_k3_B1": p_k3,
            "rollout_k8_B1_observed": p_k8,
            "rollout_k8_predicted_from_k3_power_8_3": pred_k8_from_k3,
            "ood_B12_independent_pred": float(1.0 - (1.0 - cf_summary["shared_S_B1"]["ood_analogy"]["mean"]) ** 12),
            "ood_B_eff": calc_b_eff(cf_summary["shared_S_B1"]["ood_analogy"]["mean"], cf_summary["shared_S_B12"]["ood_analogy"]["mean"]),
            "inv_design_B12_independent_pred": float(1.0 - (1.0 - cf_summary["shared_S_B1"]["inv_design"]["mean"]) ** 12),
            "inv_design_B_eff": calc_b_eff(cf_summary["shared_S_B1"]["inv_design"]["mean"], cf_summary["shared_S_B12"]["inv_design"]["mean"]),
        },
    }
    print(f"  Exp 2 complete: Strictly matched lnP (U={cf_summary['unimodal_U']['lnP']['mean']:.3f} <= S={cf_summary['shared_S_B1']['lnP']['mean']:.3f}) | "
          f"Depth k3->k8: pred={pred_k8_from_k3:.3f}, obs={p_k8:.3f} | "
          f"InvDesign: U={cf_summary['unimodal_U']['inv_design']['mean']:.3f} vs S(B=12)={cf_summary['shared_S_B12']['inv_design']['mean']:.3f}")

    _plot_exp2(res, sp_true_plot, sp_s_plot, sp_u_plot, fig_dir)
    return res


def _plot_exp2(res: dict, sp_true: np.ndarray, sp_s: np.ndarray, sp_u: np.ndarray, fig_dir: str):
    fig = plt.figure(figsize=(7.5, 2.68))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.14, 0.96], wspace=0.38, left=0.065, right=0.988, bottom=0.21, top=0.84)

    ax0 = fig.add_subplot(gs[0])
    _style_ax(ax0)
    traj = res["trajectory_B12"]
    j_loss = np.array([t["joint_loss"] for t in traj])
    eps_vec = np.maximum(1e-3, j_loss - j_loss.min() + 0.02)
    log_eps = np.log(eps_vec)

    series = [
        ("rollout_k3", r"Rollout ($k=3$)", TEAL, "s"),
        ("ood_analogy", r"OOD scale analogy", OA, "^"),
        ("rollout_k8", r"Deep rollout ($k=8$)", SLATE, "v"),
        ("zeroshot_tuple", r"Spec$\to$Math tuple", OB, "o"),
        ("inv_design", r"Inverse design", OCe, "D"),
    ]
    u_grid = np.linspace(log_eps.min() - 0.08, log_eps.max() + 0.08, 220)
    for key, lab, col, mk in series:
        yv = np.array([t[key] for t in traj])
        ax0.plot(eps_vec, yv, marker=mk, ms=3.5, lw=0.0, color=col, alpha=0.90, label=lab)
        uc, kap, amax = fit_gompertz_numpy(log_eps, yv)
        ax0.plot(np.exp(u_grid), amax * (1.0 - np.exp(-np.exp(-kap * (u_grid - uc)))), color=col, lw=1.25, alpha=0.82)
    ax0.set_xscale("log"); ax0.invert_xaxis()
    ticks = np.geomspace(eps_vec.max(), eps_vec.min(), 4)
    ax0.set_xticks(ticks)
    ax0.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2g"))
    ax0.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax0.set_xlabel(r"Excess joint risk $\varepsilon$ ($\rightarrow$)", fontsize=7.1, color=INK)
    ax0.set_ylabel(r"Capability success ($B=12$)", fontsize=7.1, color=INK)
    ax0.set_ylim(-0.03, 1.05); ax0.grid(True, color=GRID, lw=0.5, ls=":")
    ax0.legend(loc="upper left", fontsize=4.9, frameon=True, facecolor="white", edgecolor=GRID, handletextpad=0.25)
    ax0.set_title("(a) Capability emergence vs. excess risk", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    ax1 = fig.add_subplot(gs[1])
    _style_ax(ax1)
    cf = res["counterfactual"]
    metrics = ["zeroshot_tuple", "ood_analogy", "inv_design", "rollout_k8"]
    m_names = ["Spec->Math\nTuple", "OOD Scale\nAnalogy", "Spectral Inv.\nDesign", "Deep Rollout\n(k=8)"]
    x = np.arange(4); wb = 0.25
    for off, rk, col, al, lab in [
        (-wb, "unimodal_U", SLATE, 0.78, r"Unaligned ($\ln\mathcal{P}=%.2f$)" % cf["unimodal_U"]["lnP"]["mean"]),
        (0.0, "shared_S_B1", TEAL, 0.88, r"Shared $\mathcal{Z}$, $B{=}1$ ($\ln\mathcal{P}=%.2f$)" % cf["shared_S_B1"]["lnP"]["mean"]),
        (+wb, "shared_S_B12", OA, 0.90, r"Shared $\mathcal{Z}$ + verify ($B{=}12$)"),
    ]:
        ym = [cf[rk][m]["mean"] for m in metrics]
        ys = [cf[rk][m]["std"] for m in metrics]
        ax1.bar(x + off, ym, yerr=ys, capsize=1.5, error_kw=dict(lw=0.65, ecolor=INK2),
                width=wb, color=col, alpha=al, label=lab)
    ax1.set_xticks(x); ax1.set_xticklabels(m_names, fontsize=5.7)
    ax1.set_ylim(0, 1.12); ax1.set_ylabel("Success rate (mean ± s.d.)", fontsize=7.0, color=INK)
    ax1.grid(True, axis="y", color=GRID, lw=0.5, ls=":")
    ax1.legend(loc="upper left", fontsize=4.9, frameon=True, facecolor="white", edgecolor=GRID)
    ax1.set_title(r"(b) Matched $\ln\mathcal{P}$, divergent reach", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    ax2 = fig.add_subplot(gs[2])
    _style_ax(ax2)
    bins = np.arange(1, 49)
    ax2.plot(bins, sp_true, color=INK, lw=1.6, label=r"Target $S^*$")
    ax2.plot(bins, sp_s, color=OA, lw=1.35, ls="--", label=r"Shared $\mathcal{Z}$ (ODE)")
    ax2.plot(bins, sp_u, color=SLATE, lw=1.15, ls=":", alpha=0.88, label="Unaligned (ODE)")
    ax2.set_xlabel("Spectral channel index", fontsize=7.1, color=INK)
    ax2.set_ylabel("Log spectral power", fontsize=7.1, color=INK)
    ax2.grid(True, color=GRID, lw=0.5, ls=":")
    ax2.legend(loc="upper right", fontsize=5.1, frameon=True, facecolor="white", edgecolor=GRID)
    ax2.set_title("(c) Verified inverse design", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"Fig_exp2_emergence_rings.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
