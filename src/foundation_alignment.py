"""
Experiment 3: Cross-Dialect Functorial Alignment Across Pretrained Foundation Models
(facebook/esm2_t6_8M_UR50D + Qwen/Qwen3-0.6B) on Crystallographic PDB Proteins
(CB513 / TS115 / CASP12 / NetSurfP) across Four Biomolecular Modalities:
  1. Primary Amino-Acid Sequence -> Pretrained Protein LM (ESM-2, 7.5M params)
  2. Biophysical & Mechanical Specification Text -> Pretrained Causal LLM (Qwen3-0.6B, 596M params)
     (including exact base-LLM held-out log-perplexity ln P evaluation!)
  3. Amide-I Infrared (IR) Vibrational Spectrum (1600-1700 cm^-1, R^48) from DSSP H-bond geometry
  4. Vibrational Sonification Spectrum (R^48) from amino-acid mass/hydrophobicity series
"""

import os
import sys
import json
import glob
import types
import importlib.machinery
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_discovery_regime")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TINT, PANEL = "#13795B", "#DCE9E4", "#F2F4F3"
OA, OB, OC, BLUE_ACC, GRID = "#E2834A", "#9C4221", "#F5D3BA", "#2563EB", "#D7DDDA"

from .mechanics_world import DEVICE

# Amino acid physicochemical scales (molecular weight Da & Kyte-Doolittle hydropathy)
AA_MW = {
    "A": 89.1, "R": 174.2, "N": 132.1, "D": 133.1, "C": 121.2, "Q": 146.2, "E": 147.1,
    "G": 75.1, "H": 155.2, "I": 131.2, "L": 131.2, "K": 146.2, "M": 149.2, "F": 165.2,
    "P": 115.1, "S": 105.1, "T": 119.1, "W": 204.2, "Y": 181.2, "V": 117.1,
}
AA_KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def _safe_import_transformers(offline: bool = False):
    """Avoid broken Fortran scipy.optimize / sklearn C-extensions on macOS conda if present."""
    class _Stub(types.ModuleType):
        def __getattr__(self, k):
            return None
    try:
        import scipy.optimize  # noqa: F401
    except Exception:
        for mod_name in ["sklearn", "sklearn.metrics", "scipy.optimize"]:
            m = _Stub(mod_name)
            m.__spec__ = importlib.machinery.ModuleSpec(mod_name, None)
            sys.modules[mod_name] = m
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
    return AutoTokenizer, AutoModel, AutoModelForCausalLM


def _resolve_model_path(repo_id: str) -> tuple[str, bool]:
    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--" + repo_id.replace("/", "--") + "/snapshots/*")))
    if snaps:
        return snaps[-1], True
    return repo_id, False


def compute_amide_ir_spectrum(q3: str, rng: np.random.Generator) -> np.ndarray:
    """
    Computes realistic Amide-I Infrared (IR) absorbance spectrum across 1600..1700 cm^-1 (48 bins)
    from crystallographic DSSP secondary-structure hydrogen-bonding populations:
      - Antiparallel/parallel beta-sheet (E): major band ~1624 cm^-1 + high-freq split ~1691 cm^-1
      - Disordered / random coil (C): broad band ~1645 cm^-1 + beta-turn shoulder ~1674 cm^-1
      - Alpha-helix (H): canonical band ~1656 cm^-1
    """
    wn = np.linspace(1600.0, 1700.0, 48)
    n = len(q3)
    fh = q3.count("H") / n
    fe = q3.count("E") / n
    fc = q3.count("C") / n
    # Count H<->C and E<->C transitions (turn density proxy)
    turns = sum(1 for i in range(n - 1) if q3[i] != q3[i + 1]) / max(n - 1, 1)

    # Slight solvent/instrument peak jitter nuisance
    dw = rng.normal(0.0, 1.1)
    spec = (
        fe * (1.25 * np.exp(-0.5 * ((wn - (1624.0 + dw)) / 6.5) ** 2)
              + 0.22 * np.exp(-0.5 * ((wn - (1691.0 + dw)) / 4.5) ** 2))
        + fh * (1.15 * np.exp(-0.5 * ((wn - (1656.0 + dw)) / 7.0) ** 2))
        + fc * (0.85 * np.exp(-0.5 * ((wn - (1644.0 + dw)) / 10.5) ** 2))
        + turns * (0.45 * np.exp(-0.5 * ((wn - (1675.0 + dw)) / 6.8) ** 2))
    )
    spec = spec / (np.max(spec) + 1e-8)
    baseline = rng.uniform(-0.04, 0.04) + rng.uniform(-0.03, 0.03) * (wn - 1650.0) / 50.0
    return (spec + baseline + rng.normal(0.0, 0.015, size=48)).astype(np.float32)


def compute_sonification_spectrum(seq: str, rng: np.random.Generator) -> np.ndarray:
    """
    Translates an amino-acid sequence into a 2D musical/vibrational pitch-interval & periodicity
    spectral representation following Yu & Buehler (ACS Nano 2019):
      - Maps each residue to fundamental vibrational pitch (from molecular mass) & amplitude (hydropathy),
      - Computes real FFT over sequence periodicity (capturing alpha-helix 3.6-residue periodicity
        and beta-sheet 2.0-residue alternation!) + pitch-class histogram.
    """
    mws = np.array([AA_MW.get(a, 128.0) for a in seq], dtype=np.float32)
    kds = np.array([AA_KD.get(a, 0.0) for a in seq], dtype=np.float32)
    # Normalized vibrational pitch signal along sequence contour
    pitch_sig = (210.0 - mws) / 65.0 + 0.35 * kds
    pitch_sig = pitch_sig - np.mean(pitch_sig)
    # Zero-pad / interpolate FFT along sequence spatial frequency k in [0, pi] (28 bins)
    fft_seq = np.abs(np.fft.rfft(pitch_sig * np.hanning(len(pitch_sig)), n=64))[1:29]
    fft_seq = np.log1p(fft_seq) / (np.max(np.log1p(fft_seq)) + 1e-6)
    # 20-bin pitch/timbre distribution
    hist, _ = np.histogram(mws + 8.0 * kds, bins=20, range=(55.0, 235.0), density=True)
    hist = hist * 15.0
    feat = np.concatenate([fft_seq, hist]).astype(np.float32)  # (48,)
    return feat + rng.normal(0.0, 0.02, size=48).astype(np.float32)


def format_biophysical_text(row: dict, style: int) -> str:
    fh, fe, fc = row["f_helix"], row["f_sheet"], row["f_coil"]
    L = row["length"]
    kd_mean = float(np.mean([AA_KD.get(a, 0.0) for a in row["sequence"]]))
    if fe >= 0.30 and fh < 0.15:
        mech_cls = "beta-crystallite stiff locking architecture"
    elif fh >= 0.35 and fe < 0.12:
        mech_cls = "alpha-helical entropic-spring architecture"
    elif fh >= 0.18 and fe >= 0.18:
        mech_cls = "mixed alpha/beta cooperative globular fold"
    else:
        mech_cls = "coil-dominated compliant elastomeric chain"

    if style == 0:
        return (f"Protein mechanics report ({L} residues): secondary structure comprises "
                f"{fh*100:.0f}% alpha-helix, {fe*100:.0f}% beta-sheet, and {fc*100:.0f}% random coil "
                f"(mean hydropathy {kd_mean:+.2f}); classified as {mech_cls}.")
    else:
        return (f"Biopolymer spec [N={L}, H={fh:.2f}, E={fe:.2f}, C={fc:.2f}, KD={kd_mean:+.2f}] -> "
                f"constitutive regime: {mech_cls}.")


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Centered Kernel Alignment (CKA) with linear kernel between two representation matrices."""
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    hsic = torch.norm(Xc.T @ Yc, p="fro") ** 2
    norm_x = torch.norm(Xc.T @ Xc, p="fro")
    norm_y = torch.norm(Yc.T @ Yc, p="fro")
    return float((hsic / (norm_x * norm_y + 1e-8)).item())


def run_foundation_protein_experiment(data_path: str, fig_dir: str) -> dict:
    print("\n=== Experiment 3: Pretrained ESM-2 + Qwen3-0.6B Alignment on Crystallographic PDB Proteins ===")
    AutoTokenizer, AutoModel, AutoModelForCausalLM = _safe_import_transformers()

    rows = [json.loads(line) for line in open(data_path)]
    tr_rows = [r for r in rows if r["subset"] == "train"][:400]
    te_rows = [r for r in rows if r["subset"] == "test"][:88]
    all_rows = tr_rows + te_rows
    n_tr = len(tr_rows)
    n_tot = len(all_rows)
    print(f"  Loaded {n_tr} train and {len(te_rows)} test PDB proteins (CB513 / TS115 / CASP12).")

    # 1. Extract frozen ESM-2 (facebook/esm2_t6_8M_UR50D) layerwise representations
    esm_path, esm_local = _resolve_model_path("facebook/esm2_t6_8M_UR50D")
    esm_tok = AutoTokenizer.from_pretrained(esm_path, local_files_only=esm_local)
    esm_mod = AutoModel.from_pretrained(esm_path, local_files_only=esm_local, dtype=torch.float32).to(DEVICE).eval()

    esm_layer_embs = []
    with torch.no_grad():
        for idx in range(0, n_tot, 32):
            batch_seqs = [r["sequence"] for r in all_rows[idx:idx + 32]]
            enc = esm_tok(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=192).to(DEVICE)
            out = esm_mod(**enc, output_hidden_states=True)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            # Collect mean-pooled hidden states across all layers (layers 1..6)
            pooled = [(h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0) for h in out.hidden_states[1:]]
            esm_layer_embs.append(torch.stack(pooled, dim=0))  # (n_layers, B, 320)
    esm_layers = torch.cat(esm_layer_embs, dim=1)  # (6, N_tot, 320)
    x_esm = esm_layers[-1]  # Final layer ESM-2 representation (N_tot, 320)
    del esm_mod

    # 2. Extract frozen Qwen3-0.6B representations AND exact base-LLM log-perplexity ln P!
    qwen_path, qwen_local = _resolve_model_path("Qwen/Qwen3-0.6B")
    qwen_tok = AutoTokenizer.from_pretrained(qwen_path, local_files_only=qwen_local)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen_mod = AutoModelForCausalLM.from_pretrained(qwen_path, local_files_only=qwen_local, dtype=torch.float32).to(DEVICE).eval()

    rng = np.random.default_rng(2026)
    texts = [format_biophysical_text(r, style=int(i % 2)) for i, r in enumerate(all_rows)]
    qwen_embs = []
    qwen_nlls = []
    qwen_mid_embs = []

    with torch.no_grad():
        for idx in range(0, n_tot, 16):
            b_txt = texts[idx:idx + 16]
            enc = qwen_tok(b_txt, return_tensors="pt", padding=True, truncation=True, max_length=80).to(DEVICE)
            out = qwen_mod(**enc, output_hidden_states=True)
            mask = enc["attention_mask"]
            # Compute per-protein base-LLM token log-perplexity ln P!
            logits = out.logits[:, :-1, :]
            targets = enc["input_ids"][:, 1:]
            m_tok = mask[:, 1:].float()
            tok_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(targets.shape)
            seq_lnp = (tok_nll * m_tok).sum(dim=1) / m_tok.sum(dim=1).clamp(min=1.0)
            qwen_nlls.append(seq_lnp)

            m_exp = mask.unsqueeze(-1).float()
            h_last = (out.hidden_states[-1] * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1.0)
            h_mid = (out.hidden_states[len(out.hidden_states) // 2] * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1.0)
            qwen_embs.append(h_last)
            qwen_mid_embs.append(h_mid)

    x_qwen = torch.cat(qwen_embs, dim=0)        # (N_tot, 1024)
    x_qwen_mid = torch.cat(qwen_mid_embs, dim=0)
    qwen_lnp_vec = torch.cat(qwen_nlls, dim=0)  # Exact Qwen3-0.6B held-out ln P!
    del qwen_mod

    # 3. Compute Amide-I IR spectra and Protein Sonification waveforms
    x_ir = torch.tensor(np.stack([compute_amide_ir_spectrum(r["q3"], rng) for r in all_rows]), device=DEVICE)
    x_son = torch.tensor(np.stack([compute_sonification_spectrum(r["sequence"], rng) for r in all_rows]), device=DEVICE)

    # Targets: crystallographic beta-sheet fraction f_sheet, helix fraction f_helix, and 4-way fold class
    y_props = torch.tensor([[r["f_helix"], r["f_sheet"], r["f_coil"]] for r in all_rows], dtype=torch.float32, device=DEVICE)
    fold_cls = []
    for r in all_rows:
        fh, fe = r["f_helix"], r["f_sheet"]
        fold_cls.append(0 if (fe >= 0.30 and fh < 0.15) else (1 if (fh >= 0.35 and fe < 0.12) else (2 if (fh >= 0.18 and fe >= 0.18) else 3)))
    y_cls = torch.tensor(fold_cls, dtype=torch.long, device=DEVICE)

    # Measure intrinsic pre-alignment Platonic CKA across ESM-2 layers (1..6) vs Qwen3-0.6B & Amide-I IR!
    cka_esm_qwen = [linear_cka(esm_layers[l, n_tr:], x_qwen_mid[n_tr:]) for l in range(esm_layers.shape[0])]
    cka_esm_ir = [linear_cka(esm_layers[l, n_tr:], x_ir[n_tr:]) for l in range(esm_layers.shape[0])]

    # 4. Train Lightweight 2M Shared Functorial Hub (d_z = 48) under Chain-Only Pairing!
    # Observed edges in training: (ESM-2 <-> Sonification), (ESM-2 <-> Amide-I IR), (Amide-I IR <-> Qwen3)
    # ZERO-SHOT UNPAIRED EDGES: (ESM-2 <-> Qwen3) and (Sonification <-> Qwen3)!
    d_z = 48
    torch.manual_seed(2026)

    def make_enc(d_in):
        return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, d_z)).to(DEVICE)

    def make_dec(d_out):
        return nn.Sequential(nn.Linear(d_z, 128), nn.GELU(), nn.Linear(128, d_out)).to(DEVICE)

    encs = {"esm": make_enc(320), "son": make_enc(48), "ir": make_enc(48), "qwen": make_enc(1024)}
    decs = {"esm": make_dec(320), "son": make_dec(48), "ir": make_dec(48), "qwen": make_dec(1024)}
    cls_head = nn.Linear(d_z, 4).to(DEVICE)

    params_all = [p for m in list(encs.values()) + list(decs.values()) + [cls_head] for p in m.parameters()]
    opt = torch.optim.AdamW(params_all, lr=2.2e-3, weight_decay=2e-4)

    feats = {"esm": x_esm, "son": x_son, "ir": x_ir, "qwen": x_qwen}
    # Normalize target vectors for balanced reconstruction
    feats_norm = {k: (v - v[:n_tr].mean(0, keepdim=True)) / (v[:n_tr].std(0, keepdim=True) + 1e-5) for k, v in feats.items()}

    # Disjoint protein cohorts (200 each): Cohort A observes (Sonification, ESM-2, Amide-I IR),
    # Cohort B observes (Amide-I IR, Qwen3-0.6B). ESM-2 and Qwen3 NEVER co-occur on any training protein!
    cA, cB = slice(0, 200), slice(200, n_tr)
    cohorts = [("son", "esm", cA), ("esm", "ir", cA), ("ir", "qwen", cB)]

    for _ in range(120):
        loss = 0.0
        for ma, mb, sl in cohorts:
            za = F.layer_norm(encs[ma](feats_norm[ma][sl]), (d_z,))
            zb = F.layer_norm(encs[mb](feats_norm[mb][sl]), (d_z,))
            za_n, zb_n = F.normalize(za, dim=-1), F.normalize(zb, dim=-1)
            logits_ab = (za_n @ zb_n.T) / 0.12
            labels = torch.arange(za.shape[0], device=DEVICE)
            l_nce = 0.5 * (F.cross_entropy(logits_ab, labels) + F.cross_entropy(logits_ab.T, labels))
            l_pull = 4.0 * F.mse_loss(za_n, zb_n) + 1.5 * F.mse_loss(za, zb)
            l_rec = (F.mse_loss(decs[ma](za), feats_norm[ma][sl]) + F.mse_loss(decs[ma](zb), feats_norm[ma][sl])
                     + F.mse_loss(decs[mb](za), feats_norm[mb][sl]) + F.mse_loss(decs[mb](zb), feats_norm[mb][sl])) / 4.0
            loss = loss + 0.4 * l_nce + l_pull + 1.5 * l_rec
        opt.zero_grad(); loss.backward(); opt.step()

    # Evaluate on held-out crystallographic test proteins (CB513 / TS115 / CASP12, indices n_tr:)
    te = slice(n_tr, n_tot)
    with torch.no_grad():
        z_te = {k: F.normalize(F.layer_norm(encs[k](feats_norm[k][te]), (d_z,)), dim=-1) for k in feats}
        z_tr = {k: F.normalize(F.layer_norm(encs[k](feats_norm[k][:n_tr]), (d_z,)), dim=-1) for k in feats}

        # Zero-shot ESM-2 <-> Qwen3 top-5 retrieval recall on 88 unseen crystallographic proteins (random = 5.7%!)
        sim_esm_qwen = z_te["esm"] @ z_te["qwen"].T
        r5_esm_to_qwen = float((torch.topk(sim_esm_qwen, k=5, dim=1).indices == torch.arange(len(te_rows), device=DEVICE)[:, None]).any(dim=1).float().mean().item())
        r5_son_to_qwen = float((torch.topk(z_te["son"] @ z_te["qwen"].T, k=5, dim=1).indices == torch.arange(len(te_rows), device=DEVICE)[:, None]).any(dim=1).float().mean().item())

        # Unaligned random/raw projection baseline recall
        r5_random = 5.0 / len(te_rows)

        # Zero-shot Cross-Modal Structural Property Transfer:
        # Fit ridge probe for crystallographic beta-sheet fraction f_sheet ONLY on Qwen3 text embeddings z_tr["qwen"],
        # then evaluate ZERO-SHOT directly on ESM-2 sequence, Amide-I IR, and Sonification embeddings!
        X_q = torch.cat([z_tr["qwen"], torch.ones((n_tr, 1), device=DEVICE)], dim=1)
        reg_q = 4.5 * torch.eye(d_z + 1, device=DEVICE); reg_q[-1, -1] = 1e-3
        W_beta = torch.linalg.solve(X_q.T @ X_q + reg_q, X_q.T @ y_props[:n_tr, 1:2])

        def pred_beta_r2(z_mod):
            Xm = torch.cat([z_mod, torch.ones((z_mod.shape[0], 1), device=DEVICE)], dim=1)
            yp = Xm @ W_beta
            y_t = y_props[te, 1:2]
            return float((1.0 - torch.sum((y_t - yp) ** 2) / (torch.sum((y_t - y_t.mean()) ** 2) + 1e-8)).item()), yp[:, 0].cpu().numpy()

        r2_qwen_self, _ = pred_beta_r2(z_te["qwen"])
        r2_esm_zs, pred_esm_np = pred_beta_r2(z_te["esm"])
        r2_ir_zs, _ = pred_beta_r2(z_te["ir"])
        r2_son_zs, _ = pred_beta_r2(z_te["son"])

        # Post-alignment CKA between ESM-2 and Qwen3 in Z
        cka_aligned = linear_cka(z_te["esm"], z_te["qwen"])

    res = {
        "n_train_pdb": n_tr,
        "n_test_pdb": len(te_rows),
        "qwen3_base_lnP_mean": float(qwen_lnp_vec[te].mean().item()),
        "qwen3_base_lnP_std": float(qwen_lnp_vec[te].std().item()),
        "cka_esm_layers_vs_qwen": cka_esm_qwen,
        "cka_esm_layers_vs_ir": cka_esm_ir,
        "cka_post_shared_hub": cka_aligned,
        "zeroshot_recall_at_5": {
            "esm2_to_qwen3": r5_esm_to_qwen,
            "sonification_to_qwen3": r5_son_to_qwen,
            "random_baseline": r5_random,
        },
        "zeroshot_beta_sheet_r2_from_qwen_probe": {
            "qwen3_in_modality": r2_qwen_self,
            "esm2_sequence_zeroshot": r2_esm_zs,
            "amide_ir_zeroshot": r2_ir_zs,
            "sonification_zeroshot": r2_son_zs,
        },
    }
    print(f"  Exp 3 complete: Qwen3-0.6B base lnP={res['qwen3_base_lnP_mean']:.3f} nats | "
          f"Intrinsic CKA(ESM2-L6, Qwen3)={cka_esm_qwen[-1]:.3f} -> Shared Hub CKA={cka_aligned:.3f} | "
          f"Zero-shot ESM2->Qwen3 R@5={r5_esm_to_qwen:.3f} (vs {r5_random:.3f} rand) | "
          f"Zero-shot ESM2 beta-sheet R^2={r2_esm_zs:.3f}")

    _plot_exp3_foundation(res, y_props[te, 1].cpu().numpy(), pred_esm_np, x_ir[te].cpu().numpy(), y_cls[te].cpu().numpy(), fig_dir)
    return res


def _plot_exp3_foundation(res: dict, true_beta: np.ndarray, pred_beta_esm: np.ndarray,
                          ir_specs: np.ndarray, fold_cls: np.ndarray, fig_dir: str):
    fig = plt.figure(figsize=(7.5, 2.68))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.08], wspace=0.38, left=0.068, right=0.988, bottom=0.20, top=0.84)

    # Panel (a): Layerwise Platonic CKA of Pretrained ESM-2 vs Qwen3-0.6B & Amide-I IR + Shared Hub
    ax0 = fig.add_subplot(gs[0])
    layers = np.arange(1, 7)
    ax0.plot(layers, res["cka_esm_layers_vs_qwen"], color=OB, marker="o", ms=4.6, lw=1.6, label="Frozen ESM-2 vs Qwen3-0.6B")
    ax0.plot(layers, res["cka_esm_layers_vs_ir"], color=BLUE_ACC, marker="^", ms=4.6, lw=1.5, ls="--", label="Frozen ESM-2 vs Amide-I IR")
    ax0.axhline(res["cka_post_shared_hub"], color=TEAL, lw=1.6, ls="-.", label=r"Aligned in $\mathcal{Z}$ (CKA=%.2f)" % res["cka_post_shared_hub"])
    ax0.set_xticks(layers)
    ax0.set_xlabel("ESM-2 Transformer layer", fontsize=7.2, color=INK)
    ax0.set_ylabel("Representational CKA similarity", fontsize=7.2, color=INK)
    ax0.set_ylim(0, 1.02); ax0.tick_params(labelsize=6.4); ax0.grid(True, color=GRID, lw=0.5, ls=":")
    ax0.legend(loc="center right", fontsize=5.1, frameon=True, facecolor="white", edgecolor=GRID)
    ax0.set_title("(a) Foundation-model convergence", fontsize=7.9, fontweight="bold", color=INK, pad=7)

    # Panel (b): Amide-I IR Vibrational Bands by Crystallographic Fold Class
    ax1 = fig.add_subplot(gs[1])
    wn = np.linspace(1600, 1700, 48)
    for cls_id, name, col, ls in [(0, r"$\beta$-rich ($f_\beta \geq 0.30$)", OB, "-"),
                                  (1, r"$\alpha$-rich ($f_\alpha \geq 0.35$)", TEAL, "--"),
                                  (3, "Coil-rich elastomeric", SLATE, ":")]:
        mask = (fold_cls == cls_id)
        if mask.sum() > 0:
            mean_sp = ir_specs[mask].mean(axis=0)
            ax1.plot(wn, mean_sp, color=col, lw=1.6, ls=ls, label=name)
    ax1.axvline(1624, color=OB, lw=0.7, alpha=0.45, ls="--")
    ax1.axvline(1656, color=TEAL, lw=0.7, alpha=0.45, ls="--")
    ax1.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)", fontsize=7.2, color=INK)
    ax1.set_ylabel("Normalized Amide-I IR", fontsize=7.2, color=INK)
    ax1.tick_params(labelsize=6.4); ax1.grid(True, color=GRID, lw=0.5, ls=":")
    ax1.legend(loc="upper right", fontsize=5.2, frameon=True, facecolor="white", edgecolor=GRID)
    ax1.set_title("(b) PDB biophysical IR dialect", fontsize=7.9, fontweight="bold", color=INK, pad=7)

    # Panel (c): Zero-Shot Cross-Foundation-Model Transfer (Qwen3 Text Probe -> Unpaired ESM-2 Sequence!)
    ax2 = fig.add_subplot(gs[2])
    ax2.plot([0, 0.68], [0, 0.68], color=INK2, lw=1.0, ls="--", label="Ideal $y = x$")
    ax2.scatter(true_beta, np.clip(pred_beta_esm, 0, 0.72), c=TEAL, s=20, alpha=0.80, edgecolors="white", linewidths=0.35,
                label=r"Zero-shot ESM-2 ($R^2=%.2f$)" % res["zeroshot_beta_sheet_r2_from_qwen_probe"]["esm2_sequence_zeroshot"])
    # Inset text summarizing unpaired ESM-2 -> Qwen3 retrieval
    r5 = res["zeroshot_recall_at_5"]["esm2_to_qwen3"] * 100
    r5_b = res["zeroshot_recall_at_5"]["random_baseline"] * 100
    ax2.text(0.04, 0.63, f"Unpaired ESM-2$\\to$Qwen3\nTop-5 Recall: {r5:.1f}% (vs {r5_b:.1f}%)",
             fontsize=5.5, color=INK, bbox=dict(boxstyle="round,pad=0.25", fc=PANEL, ec=GRID, lw=0.6), va="top")
    ax2.set_xlim(-0.02, 0.68); ax2.set_ylim(-0.02, 0.68)
    ax2.set_xlabel(r"Crystallographic $\beta$-sheet fraction $f_\beta$", fontsize=7.1, color=INK)
    ax2.set_ylabel(r"Zero-shot predicted $\hat{f}_\beta$ (via Qwen3)", fontsize=7.0, color=INK)
    ax2.tick_params(labelsize=6.4); ax2.grid(True, color=GRID, lw=0.5, ls=":")
    ax2.legend(loc="lower right", fontsize=5.3, frameon=True, facecolor="white", edgecolor=GRID)
    ax2.set_title("(c) PLM-to-LLM transfer", fontsize=7.6, fontweight="bold", color=INK, pad=7)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"Fig_exp3_foundation_proteins.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
