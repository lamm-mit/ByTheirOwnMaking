# By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science

**Markus J. Buehler**  
*Laboratory for Atomistic and Molecular Mechanics (LAMM), Massachusetts Institute of Technology (MIT)*

<p align="center">
  <img src="figures/Fig_discovery_regime_architecture.png" width="92%" alt="Architecture of the Discovery Regime"/>
</p>

## Overview

This repository contains the reference PyTorch implementations, multimodal Transformer architectures, pretrained foundation-model alignment benchmarks, stigmergic discovery swarm simulations, and figure-generation scripts accompanying the paper **"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science."**

The framework investigates how predictive compression across heterogeneous scientific dialects gives rise to unified functorial representations, sharp capability phase transitions ("concentric rings"), and open-ended scientific discovery when coupled to external physical or formal consequence layers:

1. **Multimodal `DiscoveryTransformer` Hub (`src/multimodal_transformer.py`, `src/mechanics_world.py`)**  
   Multi-head self-attention Transformer jointly compressing four physical dialects of nonlinear mechanical lattices—rotated structural descriptors, RK4 displacement waveforms, genuine `torch.fft.rfft` vibrational spectra, and tokenized mathematical expressions across four human notation styles (LaTeX, Buckingham $\Pi$, JSON/code, and prose reports). Demonstrates cross-modal MDL compression synergy, syntactic nuisance filtering, cross-dialect attention maps, and zero-shot unpaired translation.

2. **Second-Ring Capability Emergence & Matched-Perplexity Counterfactual (`src/multimodal_transformer.py`)**  
   Tracks untrained compositional capabilities (zero-shot spectrum-to-math readout, multi-step latent operator rollouts, $3\times$–$5\times$ out-of-distribution dimensionless scale analogy, and autograd inverse design verified directly inside the RK4 + `rfft` simulator) along Gompertz transition laws. Includes a controlled counterfactual comparing unaligned vs. shared Transformers at identical mathematical token log-perplexity $\ln\mathcal{P}$.

3. **Pretrained Foundation-Model Alignment on Experimental PDB Proteins (`src/foundation_alignment.py`)**  
   Evaluates representational convergence (CKA) and $2M$ shared functorial projection across pretrained **`facebook/esm2_t6_8M_UR50D`** (protein sequence LM) and **`Qwen/Qwen3-0.6B`** (causal language model), coupled with biophysical Amide-I infrared ($1600\text{--}1700~\mathrm{cm}^{-1}$) vibrational spectra and amino-acid vibrational sonification on crystallographic proteins from `CB513`, `TS115`, and `CASP12` (`data/pdb_proteins_multimodal.jsonl`).

4. **Stigmergic Discovery Swarms, Dynamic Basis Expansion & Symbolic Law Distillation (`src/discovery_swarm.py`)**  
   Demonstrates the identifiability ceiling of passive corpus scaling ("mending the record") and unverified synthetic self-loops versus epistemic-uncertainty-guided agent swarms that synthesize high-amplitude probing instruments, trigger function-preserving PyTorch layer expansion ($\mathcal{Z}_t \hookrightarrow \mathcal{Z}_t \oplus \Delta\mathcal{Z}$), and distill hidden high-strain fibrillar locking laws ($\beta_4\,\mathrm{ReLU}(|x|-x_c)^3\operatorname{sgn}(x)$).

---

## Repository Structure

```text
ByTheirOwnMaking/
├── data/
│   └── pdb_proteins_multimodal.jsonl   # Curated crystallographic PDB benchmark (NetSurfP / CB513 / TS115 / CASP12)
├── src/
│   ├── mechanics_world.py              # Vectorized RK4 nonlinear lattice solver, true rfft spectra & math tokenizer
│   ├── multimodal_transformer.py       # Multi-head DiscoveryTransformer, attention recording & inverse design
│   ├── foundation_alignment.py         # Pretrained ESM-2 + Qwen3-0.6B alignment across 4 protein dialects
│   └── discovery_swarm.py              # Stigmergic swarm probing, dynamic basis expansion & symbolic law discovery
├── scripts/
│   ├── run_all_experiments.py          # Master script reproducing all 4 experiments, JSON metrics & figures
│   └── generate_conceptual_figures.py  # Generates conceptual architecture schematics
├── results/
│   └── metrics_summary.json            # Exact numerical outputs across all experiments
├── figures/                            # Publication vector PDF and PNG figures
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
pip install -r requirements.txt
python3 scripts/run_all_experiments.py
```

All four experiments run end-to-end on standard CPU or GPU hardware in ~3–4 minutes and regenerate `results/metrics_summary.json` alongside all experimental figures in `figures/`.

## License

MIT License. Copyright (c) 2026 Markus J. Buehler, Laboratory for Atomistic and Molecular Mechanics (LAMM), MIT.
