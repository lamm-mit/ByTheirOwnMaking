# By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science

**Markus J. Buehler**  
*Laboratory for Atomistic and Molecular Mechanics (LAMM), Massachusetts Institute of Technology (MIT)*

<p align="center">
  <img src="figures/Fig_discovery_regime_architecture.png" width="92%" alt="Architecture of the Discovery Regime"/>
</p>

## Overview

This repository contains the reference PyTorch implementations, multimodal Transformer architectures, experimental spider-silk foundation-model alignment benchmarks, factorial stigmergic discovery swarm simulations, and figure-generation scripts accompanying the Perspective article **"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science."**

The codebase provides controlled computational tests of three organizing principles:

1. **Multimodal `DiscoveryTransformer` Hub & Explicit Nuisance Filtering (`src/multimodal_transformer.py`, `src/mechanics_world.py`)**  
   Multi-head self-attention Transformer jointly compressing four dialects of a single-degree-of-freedom nonlinear Duffing-locking oscillator—planar rotated structural descriptors, phase-shifted RK4 waveforms, discrete Fourier power spectra, and tokenized mathematical expressions across four human notation dialects (LaTeX, Buckingham $\Pi$, JSON/code, and prose). Tests conditional cross-dialect description length, linear-probe invariance against all four dialect nuisances ($\theta, \phi_0$, spectral drift, notation style), cross-dialect attention routing, and 6-pair unpaired translation across 5 random seeds.

2. **Second-Ring Capability Thresholds, Depth/Compute Scaling & Matched-Perplexity Counterfactual (`src/multimodal_transformer.py`)**  
   Evaluates untrained compositional capabilities across 15 checkpoints, tests depth scaling ($k = 3 \to 8$) and effective rollout sample size ($B_{\mathrm{eff}}$ at $B = 12$ ODE-verified rollouts), and compares aligned vs. block-diagonal unaligned Transformers at strictly matched unimodal mathematical token log-perplexity $\ln\mathcal{P}$.

3. **Pretrained Foundation-Model Alignment on Experimental SilkomeDB Spider Silks (`src/foundation_alignment.py`)**  
   Evaluates layerwise linear CKA against 1,000-trial permutation nulls and $2M$ adapter alignment across frozen **`facebook/esm2_t6_8M_UR50D`** (spidroin amino-acid sequence) and frozen **`Qwen/Qwen3-0.6B`** (zero-number taxonomic/paralog descriptions), bridged through wet-lab WAXS crystallinity / optical birefringence / diameter and Instron tensile measurements across 155 unique spider individuals from `SilkomeDB` (`data/silkome_multimodal.jsonl`, Arakawa et al., *Science Advances* 2022).

4. **Decentralized Pheromone-Coupled Swarms, Factorial Basis Expansion & Unknown-$x_c$ Law Identification (`src/discovery_swarm.py`)**  
   Executes a 7-regime factorial ablation separating sampling policy (passive low-strain corpus, unverified synthetic self-loop, continuous random probes, 8-agent pheromone-coupled probes) from latent bottleneck capacity (fixed $d_z=3$, dynamic orthogonal expansion $d_z: 3 \to 7$, static $d_z=7$), paired with BIC-regularized sparse constitutive law identification over unknown critical locking thresholds $\hat{x}_c \in [0.25, 1.35]$.

---

## Repository Structure

```text
ByTheirOwnMaking/
├── data/
│   ├── silkome_multimodal.jsonl        # 155 unique spider individuals (Seq, Taxonomy, WAXS/Optical, Tensile)
│   └── pdb_proteins_multimodal.jsonl   # Crystallographic PDB secondary-structure dataset
├── src/
│   ├── mechanics_world.py              # Dimensionless Duffing-locking ODE solver, FFT spectra & math tokenizer
│   ├── multimodal_transformer.py       # Multi-head DiscoveryTransformer, nuisance probes & inverse design
│   ├── foundation_alignment.py         # ESM-2 + Qwen3-0.6B alignment on SilkomeDB with permutation nulls
│   └── discovery_swarm.py              # Pheromone-coupled swarm, 7-regime factorial ablation & unknown-xc law search
├── scripts/
│   ├── run_all_experiments.py          # Master script reproducing all 4 experiments (5 seeds), JSON metrics & figures
│   └── generate_conceptual_figures.py  # Generates conceptual architecture schematics
├── results/
│   └── metrics_summary.json            # Numerical outputs across all experiments and ablations
├── figures/                            # Publication vector PDF and PNG figures (Arial/Helvetica subtle palette)
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
pip install -r requirements.txt
python3 scripts/generate_conceptual_figures.py
python3 scripts/run_all_experiments.py
```

## License

MIT License. Copyright (c) 2026 Markus J. Buehler, Laboratory for Atomistic and Molecular Mechanics (LAMM), MIT.
