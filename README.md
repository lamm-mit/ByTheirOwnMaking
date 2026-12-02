# By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science

**Markus J. Buehler**  
*Laboratory for Atomistic and Molecular Mechanics (LAMM), Massachusetts Institute of Technology (MIT)*  
**Preprint:** [https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery](https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery)

<p align="center">
  <img src="figures/Fig_discovery_regime_architecture.png" width="92%" alt="Architecture of the Discovery Regime"/>
</p>

## Overview

This repository contains the modular PyTorch evaluation suite, curated scientific/mathematical/crystallographic/wet-lab benchmarks, statistical anti-leakage controls, numerical results, and publication figure scripts accompanying the Perspective article **"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science."**

To test the scaling and closed-loop predictions of our three information-theoretic propositions on real foundation-model architectures without synthetic toy problems, the codebase evaluates **14 pretrained foundation models spanning nearly four orders of magnitude ($7.5\times 10^6$ to $3.28\times 10^{10}$ parameters)** across two controlled families:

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
   Contrasts `MATH-500` symbolic derivations (`B = 1` greedy, unverified `maj@8` plurality voting, and external `SymPy` oracle symbolic verification `pass@8`, with $B_{\mathrm{eff}}(8) \in [1.36, 1.83]$ reflecting item-level epistemic dispersion) against 240 uncontaminated three-way balanced constitutive physical law problems (`80` direct, `80` inverse, `80` neutral/invariant; uniform 3-way chance `33.3%`, binary `higher`/`lower` floor `50%` on direct/inverse and `25%` on combined non-direct when `unchanged` is omitted; evaluated via truncation-free `LogProb`). Small models (`0.6B`–`1.7B`) rarely select `unchanged` (**`0.0%`–`8.8%` on `neutral` laws**, sitting at the `50%` binary floor on inverse [`47.5%`–`48.8%`] while direct rises from `56.2%` [`0.6B`] to `68.8%` [`1.7B`]), before `4B` lifts inverse to `65.0%` (`two-sided p = 0.010`) and `8B`–`32B` snap upward to **`100.0%` neutral, `92.5%` inverse, and `96.7%` overall** ($\ln\text{acc}$ vs. semantic NLL slope `-1.11` $\mathrm{nat}^{-1}$, $R^2 = 0.98$), while oracle `SymPy` `pass@8` consistently improves multi-step `MATH-500` accuracy (`0.6B` `34/60` vs. `14B` greedy `32/60`; deep `L4-5` `8B` `11/24` vs. `32B` greedy `9/24`).

3. **Bounded Spontaneous Cross-Modal Convergence vs. Multimodal Grounding (`Fig_foundation_scaling.pdf` panel c & `Fig_S2_cross_modal_controls.pdf`)**  
   Evaluates all $8 \times 6 = 48$ frozen `(PLM, LLM)` pairs on `<30%`-sequence-identity RCSB PDB crystal structures (`600` train, `260` test) paired with structure-scrubbed RCSB biological function descriptions using the dimension-unbiased HSIC/CKA estimator and mutual-$k$NN ($1,000$ permutations). Unaligned CKA increases along the language axis up to `0.175` at `6B x 32B` (48-pair maximum `0.180` at `35M x 8B`, vs. `0.010` 95th-percentile permutation null, $p = 0.001$) yet plateaus near `~0.18`, whereas lightweight InfoNCE linear bridges trained strictly on `<30%`-identity pairs reach **`40.2%` Recall@10** at `6B x 32B` (**`36.4%`** even when `"Organism: ..."` is completely scrubbed from `bio_text`; vs. `11.3%` 20-AA composition, `7.3%` 1D length, `5.8%` crystallographic fold scalars, and `3.8%` chance).

4. **The Epistemic Wall Separating Static Corpora ($U_\parallel$) from Unrecorded Physical Processes ($U_\perp$) (`Fig_foundation_scaling.pdf` panel d)**  
   Across $800\times$ protein scale (`7.5M -> 6B`), linear probes on frozen sequence embeddings recover sequence-encoded 3D X-ray crystallographic secondary structure ($U_\parallel$: per-residue $Q_3 = 74.9\% \to 86.8\%$, $Q_8 = 61.7\% \to 76.5\%$, $\alpha$-helix $R^2 = 0.892$, $\beta$-sheet $R^2 = 0.856$), yet show **no detectable cross-genus or random-split linear-probe signal at $N = 155$ ($R^2 \approx 0.00$)** on wet-lab spider-silk fibers (`SilkomeDB` WAXS crystallinity, birefringence, modulus, strength, and toughness, despite `0.72`–`0.81` replicate noise ceilings).

5. **Breaking the Passive Wall via Closed-Loop 3D Atomistic Self-Revision, Replay & Orthogonal Subspace Expansion (`Fig_alchemi_closed_loop.pdf`, `Fig_alloy_crystal_gallery.pdf` & `Fig_S3_alchemi_diagnostics.pdf`)**  
   Couples `Qwen3` (`0.6B`–`32.8B`) directly to GPU-batched 3D FCC binary-alloy supercell partial relaxations (`35` `FIRE2` steps in `NVIDIA ALCHEMI` + DFT-trained `MACE-MP-0`; `25/35/50`-step $r = 0.988\text{--}0.989$, step shift `0.86–0.98 GPa`) across 360 crystals spanning 8 metals (`Al, Ag, Au, Cu, Pd, Ni, Pt, Rh`) and 24 binary alloy designs (16 active-laboratory alloys vs. 8 strictly held-out unseen test alloys). Whereas `100%`-parsed passive models up to `32.8B` capture equilibrium $U_\parallel$ ($R^2 = 0.39\text{--}0.88$) yet stall on unseen-alloy finite-strain EOS anharmonic (`89.6%`) and vacancy-cage (`10.4%`) softening (`MAE = 9.34–12.66 GPa`; `32B`: `9.47 GPa`, matched $\ln\mathcal{P}_{U_\perp} = 2.60$ nats) and $\mathcal{C}_0$-replay (`9.88 GPa`) or unverified `maj@6` synthetic self-loops (`3.07 -> 8.18` nats, `8.33 GPa`) grow overconfident without reducing error, world-verified closed-loop `ALCHEMI` labels cut unseen-alloy 35-step target error across all four frozen-base `4B` LoRA arms to **`0.83–1.02 GPa`** (`0.95 ± 0.05 GPa`, $R^2 = 0.856 \pm 0.033$ across 3 active orthogonal seeds; unfrozen-lower `8B`: `1.64 GPa`), achieving lower stress MAE than zero-query analytical Murnaghan/Birch–Murnaghan EOS (`3.92 / 3.45 GPa`), 100-query fitted Murnaghan+shear EOS (`1.18 GPa`; $\sigma_{\mathrm{hyd}}$ `R² = 0.822` vs. `0.856`), Ridge/MLP/RBF regressors (`1.35–1.58 GPa`), and single-seed random acquisition (`2.67` vs. `3.38` in Round 1; `1.13 GPa` at Round 5), aligning cross-validated $\hat{u}_\perp \in \mathcal{Z}_0^\perp$ with softening ($r_{\mathrm{CV}} = 0.81$). Sparse $\mathcal{C}_0$ replay on a frozen base preserves $U_\parallel$ (`R² = 0.930` unconstrained vs. `0.929 ± 0.007` orthogonal), while `OrthogonalExpandingLoRALinear` ($\mathcal{Z}_t \hookrightarrow \mathcal{Z}_t \oplus \Delta\mathcal{Z}_{t+1}$) yields better-calibrated full-completion frontier NLL (**`0.310 ± 0.009` vs. `0.379–0.560` nats**) and partial single-seed $U_\parallel$ retention when replay is unavailable ($R^2 = +0.60$ vs. `-0.77`).

<p align="center">
  <img src="figures/Fig_alchemi_closed_loop.png" width="94%" alt="Closed-Loop 3D Atomistic Discovery and Orthogonal Subspace Expansion"/>
</p>

<p align="center">
  <img src="figures/Fig_alloy_crystal_gallery.png" width="94%" alt="Complete 3D Gallery of All 24 Binary FCC Crystal Alloy Designs (16 Training/Lab vs. 8 Held-Out OOD Test)"/>
</p>

6. **Multi-Agent 3D Coordinate Invention & Shared vs. Siloed Weight Consolidation (`Fig_multiagent_alchemi.pdf` & `Fig_lora_weight_geometry.pdf`)**  
   Escalates in one matched-seed run (`s = 101`; `±` denotes spread over Generations `7–10`) from single-agent calibration to a 6-arm, 4-role `Qwen3-8B` discovery collective (*Experimentalist*, *3D Structural Microscopist* over raw 3D coordinates, *Symbolic Theorist*, and *Predictor & Consolidator*) confronting `150` strictly held-out OOD `108`–`128`-atom 3D supercells (`294` static + `160` active = `454` total supercells) across `12` FCC + refractory BCC metals (`Al, Ag, Au, Cu, Pd, Ni, Pt, Rh, V, Nb, Mo, Ta`) and `5` 3D defect regimes (`void clusters`, `<100>/octahedral interstitials`, `quaternary MPEA + chemical SRO`, `planar stacking-fault slip`, and `refractory BCC shear-dilation`) relaxed for `40` `FIRE2` steps in `NVIDIA ALCHEMI` + `MACE-MP-0`. With zero formula hints, the collective's strongest product is an **explicit Python constitutive law** reaching **`2.10 GPa` joint stress error** (`MAE_3D = 3.21 GPa`, `R² = 0.612`; Rounds `3–10` mean `R² = 0.586 ± 0.015`) under **shared `OrthogonalExpandingLoRALinear` consolidation** ($\mathcal{Z}_t \hookrightarrow \mathcal{Z}_t \oplus \Delta\mathcal{Z}_{t+1}$)—ahead of every neural predictor and beating **siloed 4-adapter laws** (`2.39 GPa` stress, `MAE_3D = 4.33 GPa`, `R² = 0.390`, Rounds `3–10` mean `0.432 ± 0.034`), **unconstrained stream laws** (`2.50 GPa` stress, `R² = 0.490`), **frozen laws** on Rounds `3–10` mean `R²` (`0.492 ± 0.190`; Gen-10 `2.31 GPa` stress, `R² = 0.647`), and **Hooke** (`6.89 GPa` stress, `7.55 GPa` 3D; static 112-crystal refit: `3.76` vs. `4.04 GPa` 3D and `2.22` vs. `2.08 GPa` stress against siloed)—while world-verified LoRA calibrates neural joint stress (`3.19 ± 0.14 GPa` shared and `3.33 ± 0.24 GPa` single-agent vs. `3.66 ± 0.26 GPa` siloed, `5.41 ± 0.39 GPa` unconstrained stream, `6.93 ± 0.02 GPa` frozen, and `7.91 ± 0.12 GPa` self-play) and avoids single-agent $\Delta E_{\mathrm{relax}}$ degradation (`71.0 ± 1.9` vs. `107.7 ± 14.0 meV/atom`, matching the constant median).

<p align="center">
  <img src="figures/Fig_multiagent_alchemi.png" width="94%" alt="Multi-Agent 3D Coordinate Invention and Six-Arm Dominance of Shared Orthogonal LoRA"/>
</p>

<p align="center">
  <img src="figures/Fig_lora_weight_geometry.png" width="94%" alt="Behavioral, Transformer-Activation, and 2.57B-Parameter LoRA Weight-Space Geometry"/>
</p>

7. **Seeing Beyond — Weaving, *Gathering Blue*, and Twenty-Four Centuries from Aristotle to Machine-Checked `Lean 4` (`Fig_gathering_blue_weaving.pdf` & `Fig_aristotle_to_lean_riemann.pdf`)**  
   Visualizes how macro-scale world structure $I(X; U)$ emerges from local thread crossings $H(X \mid U)$ within an existing palette $\mathcal{Z}_0$ versus how introducing a new primary axis ($\mathcal{Z}_0 \oplus \Delta\mathcal{Z}_\perp$, *woad blue*) opens previously unrepresentable states, alongside the historical arc from Aristotle's *Metaphysics* (`980a21`) and Riemann's critical line $\operatorname{Re}(s) = \tfrac{1}{2}$ to machine-checked `Lean 4` formal verification.

<p align="center">
  <img src="figures/Fig_gathering_blue_weaving.png" width="94%" alt="Weaving and Gathering Blue: Emergent Macro-Structure vs. Basis Expansion"/>
</p>

<p align="center">
  <img src="figures/Fig_aristotle_to_lean_riemann.png" width="94%" alt="From Aristotle's Metaphysics (980a21) to Riemann's Critical Line and Machine-Checked Lean 4 Proof"/>
</p>

---

## Extended Multi-Agent Swarm Scaling (`N = 1 → 128`) & Emergent Self-Differentiation Suites (`v4.0`–`v5.0`)

Beyond the benchmarks in the current manuscript (`main.tex` / `SI.tex`), this repository archives **30 additional closed-loop GPU runs** testing how collective discovery scales from `1` to `128` agents on an expanded `840`-supercell / `8`-regime 3D `NVIDIA ALCHEMI` + `MACE-MP-0` benchmark (`Qwen3-4B`) and whether initially undifferentiated swarms can invent their own specialist roles, trait vectors, and personal weight subspaces *by their own making*:

1. **Swarm Scaling (`N = 1 → 128`, `16` runs) — `src/run_swarm_scaling_alchemi_v4.py` & `results/swarm_scaling_1_to_128_v4_complete.json`**  
   Role-specialized guilds sharing one `OrthogonalExpandingLoRALinear` brain exhibit sub-linear epistemic diversity scaling ($N_{\mathrm{eff}} \approx 1.07\,N^{0.79}$, reaching `43.3` independent modes at `N = 128`) and saturate explicit symbolic law discovery (`Law R² = 0.790` at `N = 64`; `12 + 12` probes/laws at `N = 128`), whereas homogeneous clones suffer round-over-round groupthink shrinkage (`N_eff` drops `-14%` to `-25%`; `Law R²` stalls at `0.60` and inverts to `0.545` at `N = 128`) and unverified consensus collapses onto `5.6` modes (`Law R² = 0.028` flat).
2. **Autonomous Role & Per-Guild Weight Differentiation (`10` runs, incl. Scarcity Whiteboard) — `src/run_emergent_role_differentiation_v5.py`, `results/emergent_role_differentiation_v5_complete.json` & `results/emergent_scarcity_branched_64_results.json`**  
   Removing all human-written specialist lenses and fixed `1:3:3:1` quotas shows that: (i) without a shared stigmergic whiteboard of claimed niches, `91–94%` of agents stampede into `EXP` and analytical traits go extinct (`Law R² = 0.020`); (ii) with stigmergic niche repulsion, autonomous swarms dynamically reallocate roles across rounds and achieve the lowest unseen neural stress error (`1.76 GPa` best / `1.83 GPa` final at `N = 64`); (iii) **branched shared-trunk + per-guild orthogonal LoRA** lifts zero-hint symbolic discovery (`1.22 GPa` stress MAE); and (iv) adding decentralized **ecological scarcity bounties** balances `MICRO`/`THEO` niche occupancy and improves variance-balanced 3D equation NMAE (`0.629 → 0.555`).
3. **Individualized Per-Agent Orthogonal LoRAs + Co-Evolving 8D Trait Vectors (`N = 64 → 128`, `T = 6 → 10` rounds, `4` runs) — `src/run_individual_agent_traits_lora_v6.py`, `results/individual_128lora_trunk_10rnd_v6_results.json` & `results/individual_64lora_notrunk_v6_results.json`**  
   Giving every persistent agent $i \in \{0,\dots,N-1\}$ its own rank-`4` personal Orthogonal LoRA (`~2.6M` params/agent across `108` projections, executed in parallel via `torch.bmm`) co-evolving alongside an `8D` continuous trait vector $\mathbf{z}_i(t)$ uncovers how swarm memory scales: at `N = 64, T = 6`, `64` purely independent personal LoRAs (`W-N_eff = 60.4/64`) spontaneously cluster into specialist guild blocks in weight space and set `N = 64` OOD symbolic law records (`Balanced 3D Law NMAE = 0.495`, `Law Stress MAE = 1.15 GPa`, `Locked R² = 0.715` with zero human hints); when scaled to **`N = 128` agents over `T = 10` rounds**, coupling **`128` personal Orthogonal LoRAs (`W-N_eff = 118.7/128`) to a Shared Orthogonal World Trunk** prevents `1/128` experience fragmentation, autonomously discovers `9` `3D` structural probes + `4` nonlinear laws (`Law R² = 0.668`, cutting symbolic `3D` relaxation-energy error to `37.5 meV/atom`), and achieves the **lowest held-out `3D` neural prediction error across all `30` runs** (`3.82 GPa` 3D MAE / `0.662` Balanced `3D` NMAE, breaking the `100 meV/atom` neural `dE_relax` barrier down to `69.3 meV/atom`).

<p align="center">
  <img src="figures/Fig_Overall_Swarm_Architecture_Benchmark.png" width="96%" alt="Overall Scientific Swarm Architecture Scorecard and Performance Benchmark"/>
</p>

<p align="center">
  <img src="figures/Anim_128Agent_10Round_Traits_and_LoRA_Weights.gif" width="94%" alt="Animation of 128 Individual Agent Trait Vectors and Shared Trunk + 128 Personal Orthogonal LoRA Brains Across 10 Rounds"/>
</p>

<p align="center">
  <img src="figures/Fig_Summary_5_128Agent_10Round_CoEvolution.png" width="94%" alt="Master Summary 5: Co-Evolution of 128 Individual Agent Trait Vectors and 128 Personal Orthogonal LoRA Brains"/>
</p>

<p align="center">
  <img src="figures/Fig_Summary_4_Individual_LoRA_and_Trait_CoEvolution.png" width="94%" alt="Master Summary 4: Co-Evolution of 64 Individual Agent Trait Vectors and 64 Personal Orthogonal LoRA Brains"/>
</p>

<p align="center">
  <img src="figures/Fig_Summary_1_Scaling_and_Media.png" width="94%" alt="Master Summary 1: Swarm Scaling N=1 to 128"/>
</p>

<p align="center">
  <img src="figures/Fig_Summary_2_Emergent_Self_Organization.png" width="94%" alt="Master Summary 2: Autonomous Role and Per-Guild Weight Differentiation"/>
</p>

<p align="center">
  <img src="figures/Fig_Summary_3_Agent_Traits_Over_Iterations.png" width="94%" alt="Master Summary 3: Evolution of Individual and Collective Agent Traits Over Iterations"/>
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
│   ├── alchemi_rsi_experiment.py           # Single-loop NVIDIA ALCHEMI + MACE-MP-0 + OrthogonalExpandingLoRALinear suite
│   ├── run_multiagent_alchemi_rsi.py       # 12-metal 108/128-atom OpenCrystalMaceWorld & multi-agent helper core
│   ├── elem_constants_12metals.json        # Calibrated MACE-MP-0 (medium) a0, B0, and C44 (G0) for 12 FCC/BCC metals
│   ├── multiagent_alchemi_v3.py            # 4-role Qwen3-8B + NVIDIA ALCHEMI 12-metal 3D defect-discovery engine
│   ├── multiagent_shared_vs_isolated_v3.py # Shared vs. siloed 4-adapter & unconstrained stream LoRA ablations
│   ├── capture_lora_weight_trajectory.py   # Exact low-rank Frobenius Gram & increment-cosine helper primitives
│   ├── capture_lora_activation_geometry_v3.py # Exact 2.57B-parameter Frobenius Gram & Qwen3-8B hidden-state probe
│   ├── run_swarm_scaling_alchemi_v4.py     # N = 1..128 multi-agent swarm scaling on 840-supercell / 8-regime world
│   ├── run_emergent_role_differentiation_v5.py # Zero-lens autonomous role, scarcity & per-guild weight differentiation (v5.0)
│   ├── run_individual_agent_traits_lora_v6.py  # 64 persistent personal Orthogonal LoRAs + co-evolving 8D trait vectors (v6.0)
│   └── scaling_utils.py                    # Token taxonomy, SymPy verifier, unbiased HSIC/CKA & bootstrap CIs
├── scripts/
│   ├── prepare_scaling_benchmarks.py       # Deterministic curation of NLL, MATH-500, physics & <30%-id PDB splits
│   ├── enrich_pdb_rcsb_metadata.py         # RCSB GraphQL metadata fetch + zero-match fold-leakage scrubber
│   ├── recompute_constitutive_physics.py   # Untruncated Gen64 + exact candidate LogProb constitutive evaluation
│   ├── export_crystal_gallery_24.py        # Exports 3D MACE-MP-0 + FIRE2 structures for all 24 binary alloy designs
│   ├── plot_foundation_scaling.py          # Generates Fig_perplexity_inflection, Fig_foundation_scaling, Fig_S1, Fig_S2
│   ├── plot_alchemi_discovery.py           # Generates Fig_alchemi_closed_loop, Fig_alloy_crystal_gallery & Fig_S3
│   ├── plot_multiagent_alchemi_v3.py       # Generates 3x3 Fig_multiagent_alchemi (network, trajectories & law/neural view)
│   ├── plot_lora_weight_geometry_v3.py     # Generates 1x3 Fig_lora_weight_geometry (embedding, dH & 2.57B dW)
│   ├── plot_6arm_dominance_proof.py        # Generates standalone 1x3 Fig_proof_shared_orthogonal_dominance
│   ├── reproduce_law_ablations_and_bootstrap.py # Zero-training CPU law ablations, Z0-Ridge, 150-crystal CIs & SRO audit
│   ├── render_discovery_animations_v3.py   # Renders all 4 HD (16:9 & 9:16, Dark & Light) multi-agent animations
│   ├── render_dominance_win_animations.py  # Renders 4 HD animations of the 6-arm neural + law comparison
│   ├── render_2panel_widescreen_win.py     # Renders 2-panel widescreen (3D crystal error + joint frontier) animations
│   ├── plot_gathering_blue_and_aristotle.py# Generates Fig_gathering_blue_weaving & Fig_aristotle_to_lean_riemann
│   ├── generate_conceptual_figures.py      # Generates conceptual schematics (Figs. 1-5)
│   ├── run_reviewer_controls.py            # Phases 1-5 statistical, bio, atomistic & 3-seed closed-loop control suite
│   ├── run_colleague_round2_controls.py    # Phase 6 100%-parsed passive wall, frozen-base 2x2 LoRA & FIRE2 25/35/50 checks
│   ├── plot_swarm_scaling_1_to_128.py      # Renders N = 1..128 specialized vs. clone vs. unverified scaling curves
│   ├── plot_emergent_role_differentiation_v5.py # Renders v5.0 emergent role & per-guild weight differentiation curves
│   ├── plot_overall_swarm_benchmark.py     # Renders overall checkmarked swarm scorecard & performance figure
│   ├── plot_master_experiment_synthesis.py # Renders 2x2 Master Summary 1 (1-128 scaling) & Summary 2 (self-org)
│   ├── plot_agent_traits_over_iterations.py# Renders 2x2 Master Summary 3 (per-agent traits across Rounds 0-6)
│   ├── plot_individual_64lora_and_traits_v6.py # Renders 2D/3D trait+weight co-evolution figures & smooth GIF animations
│   └── run_all_experiments.py              # Master CLI entrypoint (--plot-only or full GPU run)
├── results/
│   ├── foundation_scaling_results.json     # Complete 14-model passive scaling metrics, 48-pair matrices & CIs
│   ├── alchemi_rsi_results.json            # Passive 0.6B-32B + 5-generation ALCHEMI closed-loop metrics
│   ├── multiagent_alchemi_v3_complete_6arms.json # Complete 6-arm 10-gen Qwen3-8B multi-agent ALCHEMI results & code
│   ├── multiagent_v3_law_ablations_and_controls.json # Zero-training CPU law ablations, paired 150-crystal CIs & SRO split
│   ├── v3_lora_and_activation_geometry_s101.npz  # Exact 89x89 2.57B-param Frobenius Gram & Qwen3-8B activation shifts
│   ├── swarm_scaling_1_to_128_v4_complete.json   # Complete 16-run N = 1..128 swarm scaling & control trajectories
│   ├── emergent_role_differentiation_v5_complete.json # Complete 9-run autonomous role & per-guild weight study
│   ├── emergent_scarcity_branched_64_results.json     # N = 64 emergent + scarcity whiteboard + branched guild LoRA
│   ├── individual_64lora_notrunk_v6_results.json      # N = 64 pure 64 personal LoRAs + 64 evolving 8D trait vectors
│   ├── individual_64lora_64traits_v6_results.json     # N = 64 shared trunk + 64 personal LoRAs + 64 evolving traits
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

## Citation

If you find this repository or perspective useful in your research, please cite:

```bibtex
@misc{2611.shared-representations-scientific-discovery,
      title={By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science},
      author={Markus J. Buehler},
      year={2026},
      publisher={alphaXiv},
      url={https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery},
}
```

## License

Licensed under the Apache License, Version 2.0 (`Apache-2.0`). Copyright 2026 Markus J. Buehler, Laboratory for Atomistic and Molecular Mechanics (LAMM), Massachusetts Institute of Technology (MIT). See [`LICENSE`](LICENSE) for the full text.
