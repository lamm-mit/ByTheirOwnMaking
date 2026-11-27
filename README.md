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
- **Structural Biology Ladder ($800\times$ nominal span, commensurate 20-canonical-amino-acid entropy):** `facebook/esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D`, `esm2_t36_3B_UR50D`, `biohub/ESMC-300M`, `ESMC-600M`, and `ESMC-6B`.

---

## Non-Linear Perplexity Steepening & Four Regime Boundaries (`7.5M`–`32.8B` Parameters)

<p align="center">
  <img src="figures/Fig_perplexity_inflection.png" width="94%" alt="Non-Linear Perplexity Steepening Across Foundation-Model Scale"/>
</p>

<p align="center">
  <img src="figures/Fig_foundation_scaling.png" width="94%" alt="Empirical Regime Boundaries Across Foundation-Model Scales"/>
</p>

1. **Syntax-to-Answer Compression Flip (`Fig_perplexity_inflection.pdf` & `Fig_foundation_scaling.pdf` panel a)**  
   Decomposes held-out token cross-entropy across 250 peer-reviewed scientific mechanism passages and worked `MATH-500` derivations (`87,559` evaluated target tokens: `31,983` syntactic and `55,576` semantic) into lexical proxies for surface scaffolding $H(X \mid U)$, scientific/mathematical content $I(X; U)$, and final `\boxed{}` proof answers. Initial scaling (`0.6B -> 1.7B`) compresses syntax nearly $10\times$ faster than derivation-conditioned proof answers (`-9.8%` vs. `-1.0%`), whereas above `4B` syntactic compression slows (`0.13` nats/decade across `8B -> 32B` vs. `0.57` nats/decade on semantic tokens, $4.4\times$ steeper) and `\boxed{}` proof-answer NLL drops **`-54.8%` from `4B` to `32B`** (`0.353 -> 0.159` nats; **`-67.5%` across `0.6B -> 32B`**; answer-only `\boxed{}` NLL without derivations drops `-24.3%` from `4B` to `32B`).

2. **Smooth Distilled Benchmarks vs. Sharp Constitutive Inflections & Oracle Verification (`Fig_foundation_scaling.pdf` panel b)**  
   Contrasts `MATH-500` symbolic derivations (`B = 1` greedy, unverified `maj@8` plurality voting, and external `SymPy` oracle symbolic verification `pass@8`, quantifying correlated-rollout effective sample size $B_{\mathrm{eff}}(8) \in [1.36, 1.83]$) against 240 uncontaminated three-way balanced constitutive physical law problems (`80` direct, `80` inverse, `80` neutral/invariant; exact guessing floor `33.3%`, evaluated via truncation-free `LogProb`). Small models (`0.6B`–`4B`) already beat chance on direct (`56.2%`–`68.8%`) and pure inverse (`47.5%`–`65.0%`) laws yet score **`0.0%`–`8.8%` on causal-invariance (`neutral`) laws** (pulling combined non-direct accuracy to `23.8%` at `0.6B`), before snapping upward across `8B`–`32B` to **`100.0%` neutral, `92.5%` inverse, and `96.7%` overall** ($\ln\text{acc}$ vs. semantic NLL slope `-1.11` $\mathrm{nat}^{-1}$, $R^2 = 0.98$), while oracle `SymPy` `pass@8` consistently improves multi-step `MATH-500` accuracy (`0.6B` `34/60` vs. `14B` greedy `32/60`; deep `L4-5` `8B` `11/24` vs. `32B` greedy `9/24`).

3. **Bounded Spontaneous Cross-Modal Convergence vs. Multimodal Grounding (`Fig_foundation_scaling.pdf` panel c & `Fig_S2_cross_modal_controls.pdf`)**  
   Evaluates all $8 \times 6 = 48$ frozen `(PLM, LLM)` pairs on `<30%`-sequence-identity RCSB PDB crystal structures (`600` train, `260` test) paired with structure-scrubbed RCSB biological function descriptions using the dimension-unbiased HSIC/CKA estimator and mutual-$k$NN ($1,000$ permutations). Unaligned CKA increases along the language axis up to `0.175` at `6B x 32B` (48-pair maximum `0.180` at `35M x 8B`, vs. `0.010` 95th-percentile permutation null, $p = 0.001$) yet plateaus near `~0.18`, whereas lightweight InfoNCE linear bridges trained strictly on `<30%`-identity pairs reach **`40.2%` Recall@10** at `6B x 32B` (**`36.4%`** even when `"Organism: ..."` is completely scrubbed from `bio_text`; vs. `11.3%` 20-AA composition, `7.3%` 1D length, `5.8%` crystallographic fold scalars, and `3.8%` chance).

4. **The Epistemic Wall Separating Static Corpora ($U_\parallel$) from Unrecorded Physical Processes ($U_\perp$) (`Fig_foundation_scaling.pdf` panel d)**  
   Across $800\times$ protein scale (`7.5M -> 6B`), linear probes on frozen sequence embeddings recover sequence-encoded 3D X-ray crystallographic secondary structure ($U_\parallel$: per-residue $Q_3 = 74.9\% \to 86.8\%$, $Q_8 = 61.7\% \to 76.5\%$, $\alpha$-helix $R^2 = 0.892$, $\beta$-sheet $R^2 = 0.856$), yet show **no detectable cross-genus or random-split linear-probe signal at $N = 155$ ($R^2 \approx 0.00$)** on wet-lab spider-silk fibers (`SilkomeDB` WAXS crystallinity, birefringence, modulus, strength, and toughness, despite `0.72`–`0.81` replicate noise ceilings).

5. **Breaking the Passive Wall via Closed-Loop 3D Atomistic Self-Revision & Orthogonal Subspace Expansion (`Fig_alchemi_closed_loop.pdf`, `Fig_alloy_crystal_gallery.pdf` & `Fig_S3_alchemi_diagnostics.pdf`)**  
   Couples `Qwen3` (`0.6B`–`32.8B`) directly to GPU-batched 3D FCC binary-alloy supercell partial relaxations (`35` `FIRE2` steps in `NVIDIA ALCHEMI` + `MACE-MP-0`; `25/35/50`-step $r = 0.988\text{--}0.989$) across 360 crystals spanning 8 transition/simple metals (`Al, Ag, Au, Cu, Pd, Ni, Pt, Rh`) and 24 binary alloy designs (16 active-laboratory alloys vs. 8 strictly held-out unseen test alloys). Whereas `100%`-parsed passive models up to `32.8B` capture equilibrium $U_\parallel$ ($R^2 = 0.39\text{--}0.88$) yet stall on unseen-alloy finite-strain EOS anharmonic (`89.6%`) and vacancy-cage (`10.4%`) softening (`MAE = 9.34–12.66 GPa`; `32B`: `9.47 GPa`, $\ln\mathcal{P}_{U_\perp} = 1.544$ nats) and $\mathcal{C}_0$-replay (`9.88 GPa`) or unverified `maj@6` synthetic self-loops (`3.07 -> 8.18` nats, `8.33 GPa`) grow overconfident without reducing error, world-verified `OrthogonalExpandingLoRALinear` updates ($\mathcal{Z}_t \hookrightarrow \mathcal{Z}_t \oplus \Delta\mathcal{Z}_{t+1}$; `0.000000` off-diagonal subspace overlap and `0.00000000` $\mathcal{C}_0$ input leakage) drive 3-seed pure-LoRA `4B` frontier loss $5\times$ below the `32.8B` wall (**`0.310 ± 0.009` nats**; `8B`: `0.60`–`0.71` nats), cut unseen-alloy `MAE` monotonically across 5 rounds to **`0.95 ± 0.05 GPa`** ($R^2 = 0.856 \pm 0.033$, ahead of single-seed random acquisition in Round 1 [`2.67` vs. `3.38`] and Round 5 [`1.13 GPa`] and Ridge/MLP/RBF regressors; `8B`: `1.64 GPa`), align leave-one-alloy-out cross-validated $\hat{u}_\perp \in \mathcal{Z}_0^\perp$ with softening ($r_{\mathrm{CV}} = 0.81$), and protect prior $U_\parallel$ elasticity both without replay on a frozen base ($R^2 = +0.60$ vs. `-6.36` peak / `-0.77` final under continual unconstrained LoRA) and with $\mathcal{C}_0$ anchors (**`MAE = 0.28 ± 0.03 GPa`, $R^2 = 0.929 \pm 0.007$**).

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
│   ├── generate_conceptual_figures.py      # Generates conceptual schematics (Figs. 1-5)
│   ├── run_reviewer_controls.py            # Phases 1-5 statistical, bio, atomistic & 3-seed closed-loop control suite
│   ├── run_colleague_round2_controls.py    # Phase 6 100%-parsed passive wall, frozen-base 2x2 LoRA & FIRE2 25/35/50 checks
│   └── run_all_experiments.py              # Master CLI entrypoint (--plot-only or full GPU run)
├── results/
│   ├── foundation_scaling_results.json     # Complete 14-model passive scaling metrics, 48-pair matrices & CIs
│   ├── alchemi_rsi_results.json            # Passive 0.6B-32B + 5-generation ALCHEMI closed-loop metrics
│   ├── reviewer_controls_results.json      # 3-way physics, answer-only NLL, org-scrubbed PDB, Silkome & ALCHEMI controls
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
