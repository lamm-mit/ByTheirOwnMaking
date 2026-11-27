#!/usr/bin/env python3
"""
Master Reproducibility Entrypoint for:
"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science"
Author: Markus J. Buehler (MIT LAMM)

Reproduces:
  1. Conceptual schematics (Figs. 1-5) via scripts/generate_conceptual_figures.py
  2. Unified 14-model foundation scaling evaluation (8M to 32.8B parameters:
     Qwen3 0.6B-32B + ESM-2 / ESM-C 8M-6B) via src/foundation_scaling_experiment.py
     and scripts/recompute_constitutive_physics.py (or plots directly from saved
     results/foundation_scaling_results.json with --plot-only)
  3. Publication figures (Fig_foundation_scaling, Fig_S1_scaling_diagnostics,
     Fig_S2_cross_modal_controls in PDF & PNG) via scripts/plot_foundation_scaling.py
"""

import argparse
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_step(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate all conceptual and empirical figures from saved results JSON without re-running GPU inference.",
    )
    args = parser.parse_args()

    py = sys.executable
    run_step([py, "scripts/generate_conceptual_figures.py"])
    if not args.plot_only:
        run_step([py, "src/foundation_scaling_experiment.py", "--n-math", "60", "--n-rollouts", "8"])
        run_step([py, "scripts/recompute_constitutive_physics.py"])
        run_step([py, "src/alchemi_rsi_experiment.py"])
    run_step([py, "scripts/plot_foundation_scaling.py"])
    run_step([py, "scripts/plot_alchemi_discovery.py"])
    print("\nAll requested steps completed successfully.")


if __name__ == "__main__":
    main()
