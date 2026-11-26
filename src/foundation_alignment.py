"""
Experiment 3: Cross-Dialect Alignment Across Pretrained Foundation Models
(facebook/esm2_t6_8M_UR50D + Qwen/Qwen3-0.6B) and Wet-Lab Experimental Spider Silk
Modalities from SilkomeDB (Arakawa et al., Science Advances 2022; 155 unique spider individuals):
  1. Spidroin Amino-Acid Sequence -> Frozen Pretrained Protein LM (ESM-2, 7.5M params, layers 1..6)
  2. Taxonomic & Paralog Text (ZERO numerical properties!) -> Frozen Pretrained Causal LLM (Qwen3-0.6B)
  3. Experimental Structural & Optical Characterization (WAXS crystallinity, birefringence, diameter)
  4. Experimental Instron Tensile Mechanics (toughness, Young's modulus, tensile strength, strain at break)

Controls & Statistical Tests:
  - 1,000-trial permutation null distributions (mean, 95th percentile, empirical p-value) for CKA
  - 5-seed spider-individual-disjoint (idv) train/test splits (115 train / 40 test)
  - Direct multimodal hub alignment vs. strictly disjoint-cohort WAXS/tensile bridge (testing DPI bottleneck!)
  - Balanced 3-way spidroin subfamily transfer (MaSp1 vs MaSp2/2B vs MaSp/MaSp3; majority chance = 39.4%)
  - Random chance (12.5%), 1D scalar length, and unaligned projection retrieval baselines
"""

import os
import sys
import json
import glob
import types
import importlib.machinery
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

from .mechanics_world import DEVICE

INK, INK2, SLATE = "#17211E", "#596662", "#526B75"
TEAL, TEAL_MID, TINT, PANEL = "#13795B", "#4D9B82", "#DCE9E4", "#F2F4F3"
OA, OB, OC, OCe, GRID = "#E2834A", "#9C4221", "#F5D3BA", "#D9A882", "#D7DDDA"


def _safe_import_transformers(offline: bool = False):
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


def format_taxonomic_text(row: dict) -> str:
    """
    Pure biological & taxonomic metadata string containing ZERO structural, optical, or mechanical numbers.
    """
    cat = row["primary_category"]
    return (f"Spider dragline silk spidroin ({cat}) from species "
            f"{row['genus']} {row['species']}, taxonomic family {row['family']}.")


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    hsic = torch.norm(Xc.T @ Yc, p="fro") ** 2
    norm_x = torch.norm(Xc.T @ Xc, p="fro")
    norm_y = torch.norm(Yc.T @ Yc, p="fro")
    return float((hsic / (norm_x * norm_y + 1e-8)).item())


def permutation_cka_null(X: torch.Tensor, Y: torch.Tensor, obs_cka: float, n_perm: int = 1000, seed: int = 42) -> dict:
    g = torch.Generator(device=X.device).manual_seed(seed)
    n = X.shape[0]
    null_vals = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        perm = torch.randperm(n, generator=g, device=X.device)
        null_vals[p_i] = linear_cka(X, Y[perm])
    p_val = float((np.sum(null_vals >= obs_cka) + 1.0) / (n_perm + 1.0))
    return {
        "mean": float(np.mean(null_vals)),
        "std": float(np.std(null_vals)),
        "p95": float(np.percentile(null_vals, 95.0)),
        "p99": float(np.percentile(null_vals, 99.0)),
        "p_value": p_val,
    }


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B8C2BE")
    ax.spines["bottom"].set_color("#B8C2BE")
    ax.tick_params(colors=INK2, labelsize=6.3)


def run_foundation_protein_experiment(data_path: str, fig_dir: str, n_seeds: int = 5) -> dict:
    print("\n=== Experiment 3: Pretrained ESM-2 + Qwen3-0.6B Alignment on Experimental SilkomeDB Fibers ===")
    AutoTokenizer, AutoModel, AutoModelForCausalLM = _safe_import_transformers()

    silk_path = os.path.join(os.path.dirname(data_path), "silkome_multimodal.jsonl")
    use_path = silk_path if os.path.exists(silk_path) else data_path
    rows = [json.loads(line) for line in open(use_path)]
    n_tot = len(rows)
    print(f"  Loaded {n_tot} unique spider individuals with WAXS/optical + Instron tensile measurements.")

    # 1. Frozen ESM-2 (facebook/esm2_t6_8M_UR50D) layerwise sequence embeddings
    esm_path, esm_local = _resolve_model_path("facebook/esm2_t6_8M_UR50D")
    esm_tok = AutoTokenizer.from_pretrained(esm_path, local_files_only=esm_local)
    esm_mod = AutoModel.from_pretrained(esm_path, local_files_only=esm_local, dtype=torch.float32).to(DEVICE).eval()

    seqs = [r["sequence"][:512] for r in rows]
    esm_layer_embs = []
    with torch.no_grad():
        for idx in range(0, n_tot, 32):
            enc = esm_tok(seqs[idx:idx + 32], return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
            out = esm_mod(**enc, output_hidden_states=True)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = [(h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0) for h in out.hidden_states[1:]]
            esm_layer_embs.append(torch.stack(pooled, dim=0))
    esm_layers = torch.cat(esm_layer_embs, dim=1)  # (6, 155, 320)
    x_esm = esm_layers[3]  # Layer 4
    del esm_mod

    # 2. Frozen Qwen3-0.6B representations + base-LLM log-perplexity on zero-number taxonomic/paralog text
    qwen_path, qwen_local = _resolve_model_path("Qwen/Qwen3-0.6B")
    qwen_tok = AutoTokenizer.from_pretrained(qwen_path, local_files_only=qwen_local)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen_mod = AutoModelForCausalLM.from_pretrained(qwen_path, local_files_only=qwen_local, dtype=torch.float32).to(DEVICE).eval()

    texts = [format_taxonomic_text(r) for r in rows]
    qwen_mid_embs, qwen_nlls = [], []
    with torch.no_grad():
        for idx in range(0, n_tot, 16):
            enc = qwen_tok(texts[idx:idx + 16], return_tensors="pt", padding=True, truncation=True, max_length=64).to(DEVICE)
            out = qwen_mod(**enc, output_hidden_states=True)
            mask = enc["attention_mask"]
            logits = out.logits[:, :-1, :]
            targets = enc["input_ids"][:, 1:]
            m_tok = mask[:, 1:].float()
            tok_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(targets.shape)
            qwen_nlls.append((tok_nll * m_tok).sum(dim=1) / m_tok.sum(dim=1).clamp(min=1.0))

            m_exp = mask.unsqueeze(-1).float()
            mid_idx = len(out.hidden_states) // 2
            qwen_mid_embs.append((out.hidden_states[mid_idx] * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1.0))

    x_qwen = torch.cat(qwen_mid_embs, dim=0)     # (155, 1024)
    qwen_lnp_vec = torch.cat(qwen_nlls, dim=0)
    del qwen_mod

    # 3. Experimental Structural/Optical Characterization & Instron Tensile Mechanics
    x_struct_raw = torch.tensor(
        [[r["cryst"], r["birefri"], r["birefri_sd"], r["diameter"], r["diameter_sd"]] for r in rows],
        dtype=torch.float32, device=DEVICE
    )
    x_mech_raw = torch.tensor(
        [[r["toughness"], r["youngs_modulus"], r["tensile_strength"], r["strain_at_break"]] for r in rows],
        dtype=torch.float32, device=DEVICE
    )
    x_struct_std = (x_struct_raw - x_struct_raw.mean(0, keepdim=True)) / (x_struct_raw.std(0, keepdim=True) + 1e-6)
    x_mech_std = (x_mech_raw - x_mech_raw.mean(0, keepdim=True)) / (x_mech_raw.std(0, keepdim=True) + 1e-6)

    # Layerwise pre-alignment CKA + 1,000-trial permutation nulls
    cka_esm_qwen = [linear_cka(esm_layers[l], x_qwen) for l in range(6)]
    cka_esm_struct = [linear_cka(esm_layers[l], x_struct_std) for l in range(6)]
    cka_esm_mech = [linear_cka(esm_layers[l], x_mech_std) for l in range(6)]

    null_esm_qwen_L4 = permutation_cka_null(esm_layers[3], x_qwen, cka_esm_qwen[3], n_perm=1000, seed=11)
    null_esm_qwen_L6 = permutation_cka_null(esm_layers[5], x_qwen, cka_esm_qwen[5], n_perm=1000, seed=12)
    null_esm_struct_L2 = permutation_cka_null(esm_layers[1], x_struct_std, cka_esm_struct[1], n_perm=1000, seed=13)
    null_esm_mech_L6 = permutation_cka_null(esm_layers[5], x_mech_std, cka_esm_mech[5], n_perm=1000, seed=14)

    # Balanced 3-way spidroin subfamily label for zero-shot probe evaluation ONLY (NEVER used in hub training!):
    # Class 0: MaSp1 (61/155 = 39.4%), Class 1: MaSp2/MaSp2B (56/155 = 36.1%), Class 2: MaSp/MaSp3/3B (38/155 = 24.5%)
    paralog_cls = []
    for r in rows:
        c = r["primary_category"]
        paralog_cls.append(0 if c == "MaSp1" else (1 if c in ("MaSp2", "MaSp2B") else 2))
    y_paralog = torch.tensor(paralog_cls, dtype=torch.long, device=DEVICE)
    majority_chance = float(np.bincount(paralog_cls).max() / n_tot)

    # 4. 5-Seed Individual-Disjoint Split Evaluation (115 train spiders / 40 unseen test spiders)
    # Compare TWO strictly unsupervised alignment regimes:
    #   (A) Multimodal 4-dialect hub (all 4 dialects observed on the 115 training spiders, tested on 40 unseen spiders)
    #   (B) Disjoint-cohort physical bridge (Cohort A=58 spiders sees ESM+Struct+Mech; Cohort B=57 sees Struct+Mech+Qwen;
    #       ESM-2 and Qwen3 never co-occur, testing data-processing attenuation through the 9D fiber bottleneck!)
    n_tr = 115
    n_te = n_tot - n_tr

    r5_full, r5_bridge, r5_unaligned, r5_scalar = [], [], [], []
    cka_full_list, cka_bridge_list = [], []
    paralog_zs_full, paralog_zs_bridge = [], []
    strength_r_full = []

    seq_lens = torch.tensor([float(r["length"]) for r in rows], dtype=torch.float32, device=DEVICE)
    txt_lens = torch.tensor([float(len(t)) for t in texts], dtype=torch.float32, device=DEVICE)

    def train_hub(fn_dict, cohort_edges, seed_val, d_z=32):
        torch.manual_seed(seed_val)
        encs = {k: nn.Sequential(nn.LayerNorm(fn_dict[k].shape[1]), nn.Linear(fn_dict[k].shape[1], 96), nn.GELU(), nn.Linear(96, d_z)).to(DEVICE) for k in fn_dict}
        decs = {k: nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, 96), nn.GELU(), nn.Linear(96, fn_dict[k].shape[1])).to(DEVICE) for k in fn_dict}
        opt = torch.optim.AdamW([p for m in list(encs.values()) + list(decs.values()) for p in m.parameters()], lr=2.0e-3, weight_decay=2e-3)
        for _ in range(125):
            loss = 0.0
            for ma, mb, idx_c in cohort_edges:
                za = F.layer_norm(encs[ma](fn_dict[ma][idx_c]), (d_z,))
                zb = F.layer_norm(encs[mb](fn_dict[mb][idx_c]), (d_z,))
                za_n, zb_n = F.normalize(za, dim=-1), F.normalize(zb, dim=-1)
                logits = (za_n @ zb_n.T) / 0.15
                lbl = torch.arange(len(idx_c), device=DEVICE)
                l_nce = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
                l_pull = 3.0 * F.mse_loss(za_n, zb_n) + 1.0 * F.mse_loss(za, zb)
                l_rec = 0.25 * (F.mse_loss(decs[ma](za), fn_dict[ma][idx_c]) + F.mse_loss(decs[ma](zb), fn_dict[ma][idx_c])
                                + F.mse_loss(decs[mb](za), fn_dict[mb][idx_c]) + F.mse_loss(decs[mb](zb), fn_dict[mb][idx_c]))
                loss = loss + 0.40 * l_nce + l_pull + 1.1 * l_rec
            opt.zero_grad(); loss.backward(); opt.step()
        return encs

    for seed in range(n_seeds):
        rng_s = np.random.default_rng(500 + seed)
        perm = rng_s.permutation(n_tot)
        tr_idx = torch.tensor(perm[:n_tr], dtype=torch.long, device=DEVICE)
        te_idx = torch.tensor(perm[n_tr:], dtype=torch.long, device=DEVICE)

        raw_feats = {"esm": x_esm, "qwen": x_qwen, "struct": x_struct_raw, "mech": x_mech_raw}
        fn = {k: (v - v[tr_idx].mean(0, keepdim=True)) / (v[tr_idx].std(0, keepdim=True) + 1e-5) for k, v in raw_feats.items()}

        # Regime A: Full 4-modality hub on training spiders (strictly unsupervised, zero labels!)
        edges_full = [("esm", "qwen", tr_idx), ("esm", "struct", tr_idx), ("struct", "mech", tr_idx), ("qwen", "mech", tr_idx)]
        encs_full = train_hub(fn, edges_full, 2026 + seed * 41)

        # Regime B: Disjoint-cohort 9D WAXS/tensile physical bridge (ESM-2 and Qwen3 never co-occur!)
        cA, cB = tr_idx[:58], tr_idx[58:]
        edges_bridge = [("esm", "struct", cA), ("esm", "mech", cA), ("struct", "mech", cA),
                        ("struct", "qwen", cB), ("mech", "qwen", cB), ("struct", "mech", cB)]
        encs_bridge = train_hub(fn, edges_bridge, 3026 + seed * 41)

        with torch.no_grad():
            t_eye = torch.arange(n_te, device=DEVICE)[:, None]

            def eval_encs(encs_d):
                zt = {k: F.normalize(F.layer_norm(encs_d[k](fn[k][te_idx]), (32,)), dim=-1) for k in fn}
                zr = {k: F.normalize(F.layer_norm(encs_d[k](fn[k][tr_idx]), (32,)), dim=-1) for k in fn}
                cka_v = linear_cka(zt["esm"], zt["qwen"])
                r5_v = float((torch.topk(zt["esm"] @ zt["qwen"].T, k=5, dim=1).indices == t_eye).any(dim=1).float().mean().item())
                # Fit linear 3-way paralog probe ONLY on Qwen3 text embeddings, evaluate zero-shot on ESM-2 sequence embeddings!
                Xq = torch.cat([zr["qwen"], torch.ones((n_tr, 1), device=DEVICE)], dim=1)
                Yp = F.one_hot(y_paralog[tr_idx], 3).float()
                Wp = torch.linalg.solve(Xq.T @ Xq + 1.2 * torch.eye(33, device=DEVICE), Xq.T @ Yp)
                Xe = torch.cat([zt["esm"], torch.ones((n_te, 1), device=DEVICE)], dim=1)
                p_acc = float(((Xe @ Wp).argmax(dim=-1) == y_paralog[te_idx]).float().mean().item())
                return cka_v, r5_v, p_acc, zr, zt

            ck_f, r5_f, pa_f, zr_f, zt_f = eval_encs(encs_full)
            ck_b, r5_b, pa_b, _, _ = eval_encs(encs_bridge)
            cka_full_list.append(ck_f); r5_full.append(r5_f); paralog_zs_full.append(pa_f)
            cka_bridge_list.append(ck_b); r5_bridge.append(r5_b); paralog_zs_bridge.append(pa_b)

            # Cross-modal tensile strength correlation from WAXS/Optical via shared Z
            Xm = torch.cat([zr_f["mech"], torch.ones((n_tr, 1), device=DEVICE)], dim=1)
            Ws = torch.linalg.solve(Xm.T @ Xm + 3.0 * torch.eye(33, device=DEVICE), Xm.T @ fn["mech"][tr_idx, 2:3])
            pred_s = torch.cat([zt_f["struct"], torch.ones((n_te, 1), device=DEVICE)], dim=1) @ Ws
            c_st = float(torch.corrcoef(torch.stack([fn["mech"][te_idx, 2], pred_s[:, 0]]))[0, 1].item())
            strength_r_full.append(c_st if not np.isnan(c_st) else 0.0)

            # Baselines
            g_rp = torch.Generator(device=DEVICE).manual_seed(900 + seed)
            P_rp = torch.randn((320, 1024), generator=g_rp, device=DEVICE) / np.sqrt(320.0)
            sim_raw = F.normalize(fn["esm"][te_idx] @ P_rp, dim=-1) @ F.normalize(fn["qwen"][te_idx], dim=-1).T
            r5_unaligned.append(float((torch.topk(sim_raw, k=5, dim=1).indices == t_eye).any(dim=1).float().mean().item()))

            sl_n = (seq_lens[te_idx] - seq_lens[tr_idx].mean()) / (seq_lens[tr_idx].std() + 1e-5)
            tl_n = (txt_lens[te_idx] - txt_lens[tr_idx].mean()) / (txt_lens[tr_idx].std() + 1e-5)
            r5_scalar.append(float((torch.topk(-torch.abs(sl_n[:, None] - tl_n[None, :]), k=5, dim=1).indices == t_eye).any(dim=1).float().mean().item()))

    res = {
        "dataset": "SilkomeDB (Arakawa et al., Science Advances 2022)",
        "n_unique_spiders": n_tot,
        "n_train": n_tr,
        "n_test": n_te,
        "text_template_example": texts[0],
        "qwen3_base_lnP": {"mean": float(qwen_lnp_vec.mean().item()), "std": float(qwen_lnp_vec.std().item())},
        "cka_esm_layers_vs_qwen": cka_esm_qwen,
        "cka_esm_layers_vs_struct": cka_esm_struct,
        "cka_esm_layers_vs_mech": cka_esm_mech,
        "permutation_null_1000": {
            "esm_L4_vs_qwen": null_esm_qwen_L4,
            "esm_L6_vs_qwen": null_esm_qwen_L6,
            "esm_L2_vs_struct": null_esm_struct_L2,
            "esm_L6_vs_mech": null_esm_mech_L6,
        },
        "cka_post_hub": {
            "paired_4mod_mean": float(np.mean(cka_full_list)),
            "paired_4mod_std": float(np.std(cka_full_list)),
            "disjoint_9D_bridge_mean": float(np.mean(cka_bridge_list)),
            "disjoint_9D_bridge_std": float(np.std(cka_bridge_list)),
        },
        "esm_to_qwen_recall_at_5": {
            "paired_4mod_mean": float(np.mean(r5_full)),
            "paired_4mod_std": float(np.std(r5_full)),
            "disjoint_9D_bridge_mean": float(np.mean(r5_bridge)),
            "disjoint_9D_bridge_std": float(np.std(r5_bridge)),
            "scalar_length_baseline_mean": float(np.mean(r5_scalar)),
            "scalar_length_baseline_std": float(np.std(r5_scalar)),
            "unaligned_proj_mean": float(np.mean(r5_unaligned)),
            "unaligned_proj_std": float(np.std(r5_unaligned)),
            "random_chance": float(5.0 / n_te),
        },
        "zeroshot_qwen_to_esm_paralog_acc": {
            "paired_4mod_mean": float(np.mean(paralog_zs_full)),
            "paired_4mod_std": float(np.std(paralog_zs_full)),
            "disjoint_9D_bridge_mean": float(np.mean(paralog_zs_bridge)),
            "disjoint_9D_bridge_std": float(np.std(paralog_zs_bridge)),
            "majority_chance": majority_chance,
            "uniform_chance": 1.0 / 3.0,
        },
        "waxs_to_tensile_strength_pearson_r": {
            "mean": float(np.mean(strength_r_full)),
            "std": float(np.std(strength_r_full)),
        },
    }
    print(f"  Exp 3 complete: Intrinsic CKA(L4)={cka_esm_qwen[3]:.3f} (perm95={null_esm_qwen_L4['p95']:.3f}, p={null_esm_qwen_L4['p_value']:.4f}) | "
          f"Post-hub CKA: Paired={res['cka_post_hub']['paired_4mod_mean']:.3f}, DisjointBridge={res['cka_post_hub']['disjoint_9D_bridge_mean']:.3f} | "
          f"R@5: Paired={res['esm_to_qwen_recall_at_5']['paired_4mod_mean']:.3f}, Bridge={res['esm_to_qwen_recall_at_5']['disjoint_9D_bridge_mean']:.3f}, Scalar={res['esm_to_qwen_recall_at_5']['scalar_length_baseline_mean']:.3f}, Rand=0.125 | "
          f"Paralog ZS Acc: Paired={res['zeroshot_qwen_to_esm_paralog_acc']['paired_4mod_mean']:.3f} vs MajChance={majority_chance:.3f}")

    _plot_exp3_silkome(res, rows, fig_dir)
    return res


def _plot_exp3_silkome(res: dict, rows: list[dict], fig_dir: str):
    fig = plt.figure(figsize=(7.5, 2.68))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.04, 1.08], wspace=0.38, left=0.068, right=0.988, bottom=0.22, top=0.84)

    # Panel (a): Pre-alignment CKA across ESM-2 layers with 1,000-permutation 95% null band + post-hub CKA
    ax0 = fig.add_subplot(gs[0])
    _style_ax(ax0)
    layers = np.arange(1, 7)
    null95 = res["permutation_null_1000"]["esm_L4_vs_qwen"]["p95"]
    ax0.axhspan(0.0, null95, color=GRID, alpha=0.55, label=rf"95% perm. null ($\leq${null95:.2f})")
    ax0.plot(layers, res["cka_esm_layers_vs_qwen"], color=OB, marker="o", ms=4.3, lw=1.45, label="Frozen ESM-2 vs. Qwen3")
    ax0.plot(layers, res["cka_esm_layers_vs_struct"], color=SLATE, marker="^", ms=4.1, lw=1.3, ls="--", label="Frozen ESM-2 vs. WAXS/opt.")
    ax0.plot(layers, res["cka_esm_layers_vs_mech"], color=OCe, marker="v", ms=4.0, lw=1.2, ls=":", label="Frozen ESM-2 vs. tensile")
    hub_m = res["cka_post_hub"]["paired_4mod_mean"]
    ax0.axhline(hub_m, color=TEAL, lw=1.45, ls="-.", label=r"Aligned in $\mathcal{Z}$ (%.2f)" % hub_m)
    ax0.set_xticks(layers)
    ax0.set_xlabel("ESM-2 layer", fontsize=7.1, color=INK)
    ax0.set_ylabel("Linear CKA", fontsize=7.1, color=INK)
    ax0.set_ylim(0.0, max(0.55, hub_m + 0.12))
    ax0.grid(True, color=GRID, lw=0.5, ls=":")
    ax0.legend(loc="upper right", fontsize=4.8, frameon=True, facecolor="white", edgecolor=GRID)
    ax0.set_title("(a) Intrinsic vs. aligned CKA", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    # Panel (b): Experimental SilkomeDB structural vs tensile fiber modalities across spidroin classes
    ax1 = fig.add_subplot(gs[1])
    _style_ax(ax1)
    cls_cfg = [
        ("MaSp1", lambda r: r["primary_category"] == "MaSp1", TEAL, "o"),
        ("MaSp2 / 2B", lambda r: r["primary_category"] in ("MaSp2", "MaSp2B"), OA, "s"),
        ("MaSp / MaSp3", lambda r: r["primary_category"] not in ("MaSp1", "MaSp2", "MaSp2B"), SLATE, "^"),
    ]
    for c_name, pred_fn, col, mk in cls_cfg:
        sub = [r for r in rows if pred_fn(r)]
        ax1.scatter([r["birefri"] for r in sub], [r["tensile_strength"] for r in sub],
                    c=col, marker=mk, s=17, alpha=0.80, edgecolors="white", linewidths=0.3, label=c_name)
    ax1.set_xlabel(r"Optical birefringence ($\times 10^{-3}$)", fontsize=7.0, color=INK)
    ax1.set_ylabel("Tensile strength (GPa)", fontsize=7.0, color=INK)
    ax1.grid(True, color=GRID, lw=0.5, ls=":")
    ax1.legend(loc="upper left", fontsize=5.0, frameon=True, facecolor="white", edgecolor=GRID)
    ax1.set_title("(b) Experimental silk modalities", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    # Panel (c): Retrieval Recall@5 & balanced paralog transfer across regimes & baselines (5 seeds)
    ax2 = fig.add_subplot(gs[2])
    _style_ax(ax2)
    r5 = res["esm_to_qwen_recall_at_5"]
    pz = res["zeroshot_qwen_to_esm_paralog_acc"]
    labels = ["Chance\nR@5", "Scalar\nlength", "9D fiber\nbridge", "4-mod\nhub R@5", "Maj.\nclass", "Zero-shot\nMaSp"]
    means = [r5["random_chance"], r5["scalar_length_baseline_mean"], r5["disjoint_9D_bridge_mean"],
             r5["paired_4mod_mean"], pz["majority_chance"], pz["paired_4mod_mean"]]
    stds = [0.0, r5["scalar_length_baseline_std"], r5["disjoint_9D_bridge_std"],
            r5["paired_4mod_std"], 0.0, pz["paired_4mod_std"]]
    cols = [GRID, OCe, SLATE, TEAL, GRID, OA]
    x_b = np.arange(len(labels))
    ax2.bar(x_b, means, yerr=stds, capsize=1.6, error_kw=dict(lw=0.65, ecolor=INK2),
            width=0.58, color=cols, edgecolor="#B8C2BE", linewidth=0.5)
    ax2.axvline(3.5, color=GRID, lw=0.8, ls="--")
    ax2.set_xticks(x_b); ax2.set_xticklabels(labels, fontsize=5.3)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_ylabel("Recall@5  |  3-way accuracy", fontsize=6.9, color=INK)
    ax2.grid(True, axis="y", color=GRID, lw=0.5, ls=":")
    ax2.set_title("(c) Retrieval & paralog transfer", fontsize=7.8, fontweight="normal", color=INK, pad=7)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"Fig_exp3_foundation_proteins.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
