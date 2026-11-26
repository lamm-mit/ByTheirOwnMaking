#!/usr/bin/env python3
"""
Master Reproducibility Entrypoint for:
"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science"
Author: Markus J. Buehler (MIT LAMM)

Executes all four computational experiments (5 random seeds each):
  1. Experiment 1: Multimodal DiscoveryTransformer Compression Synergy, Explicit Nuisance Filtering,
     Cross-Modal Self-Attention, and 6-Pair Unpaired Bridges.
  2. Experiment 2: Second-Ring Capability Emergence Thresholds, Depth/Rollout Scaling Checks,
     ODE-Verified Spectral Inverse Design, and Matched-Perplexity Counterfactual.
  3. Experiment 3: Pretrained Foundation-Model Alignment (facebook/esm2_t6_8M_UR50D + Qwen/Qwen3-0.6B)
     on Wet-Lab Experimental SilkomeDB Spider Silk Fibers (WAXS/Optical + Instron Tensile Mechanics)
     with 1,000-Permutation CKA Nulls and Disjoint-Cohort Transfer.
  4. Experiment 4: Decentralized Pheromone-Coupled Swarm Probing, 7-Regime Factorial Basis Expansion
     Ablation (Z_t -> Z_t (+) dZ), and Unknown-Threshold (x_c) Constitutive Law Identification.
"""

import os
import sys
import json
import time
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

torch.set_num_threads(min(8, os.cpu_count() or 4))

from src.multimodal_transformer import run_transformer_experiment_1, run_transformer_experiment_2
from src.foundation_alignment import run_foundation_protein_experiment
from src.discovery_swarm import run_swarm_discovery_experiment


def main():
    fig_dir = os.path.join(ROOT_DIR, "figures")
    res_dir = os.path.join(ROOT_DIR, "results")
    data_path = os.path.join(ROOT_DIR, "data", "silkome_multimodal.jsonl")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    t0 = time.time()
    print(f"Running on device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU/MPS'}")
    exp1 = run_transformer_experiment_1(fig_dir=fig_dir, n_seeds=5)
    exp2 = run_transformer_experiment_2(fig_dir=fig_dir, n_seeds=5)
    exp3 = run_foundation_protein_experiment(data_path=data_path, fig_dir=fig_dir, n_seeds=5)
    exp4 = run_swarm_discovery_experiment(fig_dir=fig_dir, n_seeds=5)

    summary = {
        "total_runtime_seconds": round(time.time() - t0, 2),
        "experiment_1_transformer_hub": exp1,
        "experiment_2_transformer_emergence": exp2,
        "experiment_3_foundation_proteins": exp3,
        "experiment_4_discovery_swarm": exp4,
    }
    out_file = os.path.join(res_dir, "metrics_summary.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll 4 experiments completed in {summary['total_runtime_seconds']}s -> {out_file}")


if __name__ == "__main__":
    main()
