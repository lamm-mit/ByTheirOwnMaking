# By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science

**Markus J. Buehler**  
*Laboratory for Atomistic and Molecular Mechanics (LAMM), Massachusetts Institute of Technology (MIT)*

<p align="center">
  <img src="figures/Fig_discovery_regime_architecture.png" width="92%" alt="Architecture of the Discovery Regime"/>
</p>

## Overview

This repository contains the modular PyTorch evaluation suite, curated scientific/mathematical/crystallographic/wet-lab benchmarks, statistical anti-leakage controls, numerical results, and publication figure scripts accompanying the Perspective article **"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science."**

To test our three information-theoretic propositions directly on real foundation-model architectures without synthetic toy problems, the codebase evaluates **14 pretrained foundation models spanning nearly four orders of magnitude ($7.5\times 10^6$ to $3.28\times 10^{10}$ parameters)** across two controlled families:

- **Language, Mathematics & Physics Ladder ($55\times$ span, identical `151,936`-token BPE vocabulary):** `Qwen/Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B`, `Qwen3-14B`, and `Qwen3-32B`.
- **Structural Biology Ladder ($750\times$ span, commensurate 20-canonical-amino-acid entropy):** `facebook/esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D`, `esm2_t36_3B_UR50D`, `biohub/ESMC-300M`, `ESMC-600M`, and `ESMC-6B`.

---

## Non-Linear Perplexity Steepening & Four Regime Boundaries (`8M`–`32.8B` Parameters)

<p align="center">
  <img src="figures/Fig_perplexity_inflection.png" width="94%" alt="Non-Linear Perplexity Steepening Across Foundation-Model Scale"/>
</p>

<p align="center">
  <img src="figures/Fig_foundation_scaling.png" width="94%" alt="Empirical Regime Boundaries Across Foundation-Model Scales"/>
</p>

1. **Syntax-to-Answer Compression Flip (`Fig_foundation_scaling.pdf` panel a)**  
   Decomposes held-out token cross-entropy across 250 peer-reviewed scientific mechanism passages and worked `MATH-500` derivations (`103,412` evaluated tokens) into syntactic/layout scaffolding $H(X \mid U)$, scientific/mathematical tokens $I(X; U)$, and final `\boxed{}` proof answers. Small-scale scaling (`0.6B -> 1.7B`) compresses syntax nearly $10\times$ faster than proof answers (`-9.8%` vs. `-1.0%`), whereas once syntax saturates at multi-billion-parameter scale (`4B -> 32B`), `\boxed{}` proof-answer NLL plunges **`-67.5%`** (`0.490 -> 0.159` nats).

2. **Smooth Distilled Benchmarks vs. Sharp Causal Phase Transitions & External Verification (`Fig_foundation_scaling.pdf` panel b)**  
   Contrasts `MATH-500` symbolic derivations (`B = 1` greedy, unverified `maj@8` consensus, and external `SymPy` symbolic verification `pass@8`, quantifying correlated-rollout effective sample size $B_{\mathrm{eff}}(8) \in [1.36, 1.83]$) against 240 uncontaminated balanced two-stage constitutive physical law problems (exact guessing floor `33.3%`). Small models (`0.6B`–`4B`) score **below random chance (`22.5%`–`32.5%`)** on inverse physical laws due to surface sign-copying, before snapping across a sharp phase transition at `8B`–`32B` to **`95.0%`** (`95.8%` overall), while coupling `B = 8` rollouts to `SymPy` lifts `0.6B` (`56.7%`) above unverified `14B` (`53.3%`) overall and `8B` (`45.8%`) above unverified `32B` (`37.5%`) on deep `Levels 4–5`.

3. **Bounded Spontaneous Cross-Modal Convergence vs. Multimodal Grounding (`Fig_foundation_scaling.pdf` panel c & `Fig_S2_cross_modal_controls.pdf`)**  
   Evaluates all $8 \times 6 = 48$ frozen `(PLM, LLM)` pairs on `<30%`-sequence-identity RCSB PDB crystal structures (`600` train, `260` test) paired with structure-scrubbed RCSB biological function descriptions using the dimension-unbiased HSIC/CKA estimator and mutual-$k$NN ($1,000$ permutations). Unaligned CKA rises $18\times$ above the 95th-percentile permutation null (`0.175` vs. `0.010`, $p = 0.001$) yet plateaus near `~0.18`, whereas lightweight InfoNCE linear bridges trained strictly on `<30%`-identity pairs reach **`40.2%` Recall@10** at `6B x 32B` (vs. `11.3%` 20-AA composition, `7.3%` 1D length, `5.8%` crystallographic fold scalars, and `3.8%` chance).

4. **The Epistemic Wall Separating Static Corpora ($U_\parallel$) from Unrecorded Physical Processes ($U_\perp$) (`Fig_foundation_scaling.pdf` panel d)**  
   Across $750\times$ protein scale (`8M -> 6B`), linear probes on frozen sequence embeddings recover sequence-encoded 3D X-ray crystallographic secondary structure ($U_\parallel$: $\alpha$-helix $R^2 = 0.892$, $\beta$-sheet $R^2 = 0.856$, per-residue $Q_3 = 86.8\%$, $Q_8 = 76.5\%$), yet remain **pinned at $R^2 \approx 0.00$ (`-0.067` to `-0.045`)** under 5-fold genus-disjoint cross-validation on 155 wet-lab spider-silk fibers (`SilkomeDB` WAXS crystallinity, birefringence, modulus, strength, and toughness, governed by unrecorded spinning-duct conditions $U_\perp$).

5. **Breaking the Passive Wall via Closed-Loop 3D Atomistic Self-Revision & Orthogonal Subspace Expansion (`Fig_alchemi_closed_loop.pdf`, `Fig_alloy_crystal_gallery.pdf` & `Fig_S3_alchemi_diagnostics.pdf`)**  
   Couples `Qwen3` (`0.6B`–`32.8B`) directly to GPU-batched 3D FCC binary-alloy supercell relaxations (`NVIDIA ALCHEMI` + `MACE-MP-0` + `FIRE2`) across 360 crystals spanning 8 transition/simple metals (`Al, Ag, Au, Cu, Pd, Ni, Pt, Rh`) and 24 binary alloy designs (16 training/active-laboratory alloys vs. 8 strictly held-out unseen test alloys). Whereas every passive model up to `32.8B` stalls on unseen-alloy finite-strain vacancy softening (`MAE = 8.23–11.41 GPa`, `32B` $\ln\mathcal{P}_{U_\perp} = 1.544$ nats) and unverified `maj@6` synthetic self-loops diverge monotonically (`3.07 -> 8.18` nats), world-verified `OrthogonalExpandingLoRALinear` updates ($\mathcal{Z}_t \hookrightarrow \mathcal{Z}_t \oplus \Delta\mathcal{Z}_{t+1}$; `0.000000` off-diagonal subspace overlap and `0.00000000` $\mathcal{C}_0$ input leakage) drive `4B` and `8B` frontier loss more than $2\times$ below the `32.8B` wall (`3.40 -> 0.63` nats; unseen-alloy `MAE = 1.64 GPa`, $R^2 = 0.58$ on $\sigma_{\mathrm{hyd}}$), double effective latent dimensionality ($d_{\mathrm{eff}}: 10.2 \to 21.3$, `97%` in $\mathcal{Z}_0^\perp$; vs. unconstrained rank-1 collapse `15.8 -> 1.29–3.0` and $20\times$ $U_\parallel$ forgetting), and preserve prior equilibrium mechanics (`8B` $U_\parallel$ `MAE = 0.37 GPa`, $R^2 = 0.923$).

<p align="center">
  <img src="figures/Fig_alchemi_closed_loop.png" width="94%" alt="Closed-Loop 3D Atomistic Discovery and Orthogonal Subspace Expansion"/>
</p>

<p align="center">
  <img src="figures/Fig_alloy_crystal_gallery.png" width="94%" alt="Complete 3D Gallery of All 24 Binary FCC Crystal Alloy Designs (16 Training/Lab vs. 8 Held-Out OOD Test)"/>
</p>

6. **Seeing Beyond — Weaving, *Gathering Blue*, and Twenty-Four Centuries from Aristotle to Machine-Checked `Lean 4` (`Fig_gathering_blue_weaving.pdf` & `Fig_aristotle_to_lean_riemann.pdf`)**  
   Visualizes how macro-scale world structure $I(X; U)$ emerges from local thread crossings $H(X \mid U)$ within an existing palette $\mathcal{Z}_0$ versus how introducing a new primary axis ($\mathcal{Z}_0 \oplus \Delta\mathcal{Z}_\perp$, *woad blue*) opens previously unrepresentable states, alongside the historical arc from Aristotle's *Metaphysics* (`980a21`) and Riemann's critical line $\operatorname{Re}(s) = \tfrac{1}{2}$ to machine-checked `Lean 4` formal verification.

<p align="center">
  <img src="figures/Fig_gathering_blue_weaving.png" width="94%" alt="Weaving and Gathering Blue: Emergent Macro-Structure vs. Basis Expansion"/>
</p>

<p align="center">
  <img src="figures/Fig_aristotle_to_lean_riemann.png" width="94%" alt="From Aristotle's Metaphysics (980a21) to Riemann's Critical Line and Machine-Checked Lean 4 Proof"/>
</p>

---

## Repository Structure

```text
ByTheirOwnMaking/
├── data/
│   ├── scaling_nll_corpus.jsonl            # 250 peer-reviewed scientific passages & MATH-500 worked proofs
│   ├── scaling_math500_stratified.jsonl    # Stratified pure-symbolic MATH-500 problems (Levels 1-5)
│   ├── scaling_constitutive_physics.jsonl  # 240 balanced two-stage constitutive physical law strata
│   ├── scaling_pdb_30dedup_rcsb.jsonl      # 860 <30%-seq-id RCSB PDB crystal structures + scrubbed prose
│   ├── silkome_multimodal.jsonl            # 155 spider individuals (SilkomeDB WAXS/Optical + Tensile)
│   ├── alchemi_mace_alloy_world.jsonl      # 360 MACE-MP-0 + FIRE2 relaxed 3D binary FCC alloy-defect supercells
│   ├── alchemi_crystal_gallery_24.json     # 3D initial & FIRE2-relaxed structures for all 24 binary FCC alloy designs
│   ├── alchemi_showcase_structures.json    # 3D initial & FIRE2-relaxed atomic coordinates for supercell visualization
│   └── aristotle_metaphysica_980a.png      # Public-domain Bekker critical Greek page of Aristotle's Metaphysics I.1 (980a21)
├── src/
│   ├── foundation_scaling_experiment.py    # 14-model GPU evaluation suite (Qwen3 0.6B-32B + ESM-2/ESM-C 8M-6B)
│   ├── alchemi_rsi_experiment.py           # Closed-loop NVIDIA ALCHEMI + MACE-MP-0 + OrthogonalExpandingLoRALinear suite
│   └── scaling_utils.py                    # Token taxonomy, SymPy verifier, unbiased HSIC/CKA & bootstrap CIs
├── scripts/
│   ├── prepare_scaling_benchmarks.py       # Deterministic curation of NLL, MATH-500, physics & <30%-id PDB splits
│   ├── enrich_pdb_rcsb_metadata.py         # RCSB GraphQL metadata fetch + zero-match fold-leakage scrubber
│   ├── recompute_constitutive_physics.py   # Untruncated Gen64 + exact candidate LogProb constitutive evaluation
│   ├── export_crystal_gallery_24.py        # Exports 3D MACE-MP-0 + FIRE2 structures for all 24 binary alloy designs
│   ├── plot_foundation_scaling.py          # Generates Fig_perplexity_inflection, Fig_foundation_scaling, Fig_S1, Fig_S2
│   ├── plot_alchemi_discovery.py           # Generates Fig_alchemi_closed_loop, Fig_alloy_crystal_gallery & Fig_S3
│   ├── plot_gathering_blue_and_aristotle.py# Generates Fig_gathering_blue_weaving & Fig_aristotle_to_lean_riemann
│   ├── generate_conceptual_figures.py      # Generates conceptual schematics (Figs. 1-5, 10, 11)
│   └── run_all_experiments.py              # Master CLI entrypoint (--plot-only or full GPU run)
├── results/
│   ├── foundation_scaling_results.json     # Complete 14-model passive scaling metrics, 48-pair matrices & CIs
│   ├── alchemi_rsi_results.json            # Passive 0.6B-32B + 5-generation ALCHEMI closed-loop metrics
│   └── alchemi_latent_geometry.npz         # Per-crystal hidden-state trajectories & 6x6 LoRA subspace matrices
├── figures/                                # Vector PDF and 300-DPI PNG figures
├── requirements.txt
└── LICENSE
```

---

## Quickstart

Regenerate all conceptual and empirical publication figures (PDF & PNG) directly from the saved `results/foundation_scaling_results.json`:

```bash
pip install -r requirements.txt
python3 scripts/run_all_experiments.py --plot-only
```

Re-run the full 14-model GPU scaling evaluation (`~90 GB` VRAM / unified memory recommended for `Qwen3-32B` in `bfloat16`):

```bash
python3 scripts/run_all_experiments.py
```

## License

MIT License. Copyright (c) 2026 Markus J. Buehler, Laboratory for Atomistic and Molecular Mechanics (LAMM), MIT.
