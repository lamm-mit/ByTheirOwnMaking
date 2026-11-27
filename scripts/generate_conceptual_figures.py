#!/usr/bin/env python3
"""
Master script to regenerate all conceptual architecture figures in figures/:
  - Fig1_language_of_physics_v3.{pdf,png}
  - Fig_shared_representation.{pdf,png}
  - Fig_shared_representation_emergence_smooth.{pdf,png}
  - Fig_epistemic_ring_progression.{pdf,png}
  - Fig_discovery_regime_architecture.{pdf,png}
"""
import glob
import os
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_discovery_regime")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

for sc in [
    "fig1_v3.py",
    "shared_rep.py",
    "shared_emergence_smooth.py",
    "epistemic_ring_progression.py",
    "discovery_regime_architecture.py",
    "plot_gathering_blue_and_aristotle.py",
]:
    path = os.path.join(SCRIPTS_DIR, sc)
    if os.path.exists(path):
        print(f"Running {sc}...")
        run_cwd = FIG_DIR if sc in ("fig1_v3.py", "shared_rep.py", "shared_emergence_smooth.py") else ROOT
        subprocess.run([sys.executable, path], cwd=run_cwd, check=True)

for svg_f in glob.glob(os.path.join(FIG_DIR, "*.svg")):
    os.remove(svg_f)
