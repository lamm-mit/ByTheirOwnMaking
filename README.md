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
   Motivated by the Shannon entropy decomposition $H(X) = H(X \mid U) + I(X; U)$, partitions held-out token cross-entropy across 250 peer-reviewed scientific mechanism passages and worked `MATH-500` derivations (`87,559` evaluated target tokens: `31,983` syntactic and `55,576` scientific-content) into syntactic NLL, scientific-content NLL, and final `\boxed{}` proof-answer NLL. Initial scaling (`0.6B -> 1.7B`) reduces syntactic NLL nearly $10\times$ faster than derivation-conditioned proof answers (`-9.8%` vs. `-1.0%`), whereas above `4B` syntactic NLL reduction slows (`0.13` nats/decade across `8B -> 32B` vs. `0.57` nats/decade on scientific-content NLL, $4.4\times$ steeper) and `\boxed{}` proof-answer NLL drops **`-54.8%` from `4B` to `32B`** (`0.353 -> 0.159` nats; **`-67.5%` across `0.6B -> 32B`**; answer-only `\boxed{}` NLL without derivations drops `-24.3%` from `4B` to `32B`).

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

## Self-Organizing Scientific Swarms, Role-Routed LoRA Phylogenies & Two-Factor Scaling (Section 2.6, `v4.0`–`v7.0`)

Section 2.6 of the manuscript (`Figs. 12–15`, `Supplementary Figs. S4–S9`, and `Table S8`; single seed `s = 101`) evaluates **32 closed-loop GPU runs** scaling from `1` to `256` persistent `Qwen3-4B` agents coupled to `NVIDIA ALCHEMI` + `MACE-MP-0` across `12` FCC/BCC metals (`results/swarm_splits_840.pkl`: `96` $\mathcal{C}_0$ archive + `64` validation + `48` equilibrium $U_\parallel$ + `280` locked 8-regime OOD test supercells, extended in `v7.0` up to `1,632` live-simulated observed supercells and a `560`-supercell extended OOD split including `140` quinary FCC HEAs and `140` multi-defect BCC supercells):

1. **Swarm Scaling (`N = 1 → 128`, `16` runs) — `src/run_swarm_scaling_alchemi_v4.py` & `results/swarm_scaling_1_to_128_v4_complete.json`**  
   Pre-assigned `1:3:3:1` specialist guilds sharing one `OrthogonalExpandingLoRALinear` trunk reach live end-of-run `Law R² = 0.790` at `N = 64` and `0.776` (peak `0.788`) at `N = 128` (`N_eff^(MICRO+THEO) = 11.3–12.2` for `N >= 32`), whereas homogeneous clones contract in measured `MICRO+THEO` diversity (`7.8 → 2.3` at `N = 128`, `Law R² = 0.545`), and removing `ALCHEMI` (`consensus self-play, law discovery disabled`) degrades neural stress at `N = 4` (`3.62` vs. `2.31 GPa`) while plateauing at `2.15–2.57 GPa` for `N >= 16` consistent with $\mathcal{C}_0$ replay.
2. **Self-Selected Roles & Scarcity Routing (`10` runs) — `src/run_emergent_role_differentiation_v5.py`, `results/emergent_role_differentiation_v5_complete.json` & `results/emergent_scarcity_branched_64_results.json`**  
   Agents self-selecting across four predefined role templates (`EXP, MICRO, THEO, PRED`, with no functional-form hints) stall at `0` discovered terms (`Law R² = 0.020`) when stigmergic whiteboard communication is removed (`MICRO` count = `0`), reach `Law R² = 0.328` (peak `0.385`) at `N = 128` on a unified shared LoRA brain (`1.83 GPa` end / `1.76 GPa` min neural stress at `N = 64`), and reach `0.441–0.553` live (`0.564–0.616` on `208`-crystal common-pool refit) with 4-guild branched LoRAs.
3. **Per-Agent Orthogonal LoRAs + Co-Evolving 8D Traits (`4` runs) — `src/run_individual_agent_traits_lora_v6.py`, `results/individual_*_v6_results.json`**  
   At `N = 64` (`6` rounds), unpruned shared-trunk + `64` personal LoRAs (`0.405` live, `0.517` refit) and siloed `64` personal LoRAs (`0.380` live, `0.695` refit) achieve comparable live accuracy; at `N = 128` (`10` rounds), shared-trunk + `128` personal LoRAs reaches `Law R² = 0.668` (`1.71 GPa` law stress, `2.24 GPa` end neural stress), whereas the single-seed `N = 128` siloed run suffers a Round-4 basis collapse (`cv_r2: 0.68 → 0.19`, live OOD `R²: 0.053 → -0.452`) triggered by an unpruned cubic invariant on newly acquired defect supercells.
4. **Distilled Shared Trunk + `128`/`256` Orthogonal Personal LoRAs + Per-Round Backward-BIC Pruning (`2` flagship runs, `21.4 h` & `22.8 h`) — `src/run_overnight_scale_depth_swarm_v7.py`, `results/overnight_v7_N128_R48_results.json` & `results/overnight_v7_N256_R32_results.json`**  
   Compressing the shared trunk via QR-SVD (`trunk_keep_rank = 20` + `Δr = 4` = active rank `24`), projecting rank-`8` personal LoRAs orthogonal to the trunk (`N_eff^W = 121–124/128` from Round `9`; `227–230/256` from Round `4`), and running per-round backward-BIC pruning achieves **last-8-round `Law R² = 0.787 ± 0.024`** in `N = 128 × 48R` (**CV-selected Round `32`: `R² = 0.797`, `0.98 GPa` stress MAE**; peak Round `37`: `0.844`; Round-`48` `9`-probe, `5`-law board: `0.728`; `560`-extended OOD: `0.720 ± 0.055`, peak `0.821`) and **`0.727 ± 0.038`** in `N = 256 × 32R` (CV-selected Round `15`: `0.779`; peak Round `27`: `0.800`), matching pre-assigned `1:3:3:1` guilds without manual role assignment. Label-blind LoRA weight trees recover guild-routed training histories (`93.8%` and `87.9%` nearest-neighbor hemisphere agreement vs. `50.0%` / `51.6%` chance; `r_M: 0.31 → 0.82` in `N = 128`), and a parsimonious two-factor index $\Phi_2(t) = \mathcal{C}_{\mathrm{trunk}}(t)\,\tanh(\overline{\|\Delta W\|_F}/3)$ predicts cumulative best `R²` across all `54` saved checkpoints (`R² = 0.894`, leave-one-run-out `R² = 0.853`).

<p align="center">
  <img src="figures/Fig_Paper_Focused_Swarm_Comparison.png" width="96%" alt="Architectural Mechanism Comparison Across Symbolic-Law Swarm Collectives"/>
</p>

<p align="center">
  <img src="figures/Fig_SwarmWorld_Paired_128_and_256.png" width="96%" alt="Paired SwarmWorld Multiplex Networks for 128-Agent and 256-Agent Collectives"/>
</p>

<p align="center">
  <img src="figures/Fig_LoRA_Phylogenetic_Trees_128_and_256.png" width="96%" alt="Label-Blind Circular LoRA Weight Trees and Two-Factor Scaling"/>
</p>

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

## Compositional Categorical Synthesis, Machine-Checked `Lean 4` Gates & Multiphysics Co-Evolution (Section 2.7, `PRINCIPIA`)

Section 2.7 of the manuscript (`Figs. 16–17`, `Table 4`, `Supplementary Fig. S11`, and `Tables S9–S12`; standalone companion codebase at [**`lamm-mit/Principia`**](https://github.com/lamm-mit/Principia)) extends discovery across physical domains in **PRINCIPIA**—an embodied five-biome multiphysics laboratory inhabited by **`N = 256` open-weight `google/gemma-4-E4B-it` scientists** (`37,376` generative decisions, `3.88M` tokens across Campaign I [`160` ticks, 5 arms] and Campaign II [`512` ticks, 3 zero-spoiler arms]):

- **Dual Formal–Numerical Verification (`FormalGen` + `Lean 4.36.0` + Multiphysics Simulators):** Agents recombine Registry mechanisms across domains via typed categorical string diagrams (`Addition`, `Substitution`, `Crossover`), pass `Lean 4.36.0` kernel verification of 6D SI wire interfaces and integer surrogates ($f_{\mathbb{Z}}$, `0 sorryAx`), and test real-valued constitutive predictions ($f_{\mathbb{R}}$) against deterministic continuum enthalpy-conduction PDE, 49-band dispersive $490\text{ nm}$ spectral cavity, transient piezo-inductive RLC ODE, and 4-field cryo-collider simulators.
- **4.61-Fold Formal Verification Gain & Competence–Exploration Trade-Off:** Under an identical `8,192`-decision zero-spoiler budget (`strict_llm_authoring = True`), bi-orthogonal Dual-LoRA co-evolution ($W_i = W_0 + \Delta W_{\mathrm{tr}} + \Delta W_{i,\mathrm{p}}$) yields **`1,947` successful `Lean 4` formal verifications** (`25.4%`, `199.6/h`; peak `40.3%` at `t = 464`) versus `1,312` in Personal-Only LoRAs (`16.5%`, `169.9/h`) and `422` in Frozen RAG (`5.3%`, `98.4/h`, stationary `4.1%` across Ticks `10–512`), while Personal-Only LoRAs reach the $13$-pair Zone-III optical relay `205` ticks earlier (`t = 296`, `Noether-117`, $940.6\text{ W/m}^2$ vs. simulated $940.5621\text{ W/m}^2$, `0.0040%` error).
- **Curriculum-Free Weight-Space Specialization:** Across the `174` active evolved `Gemma-4` personal adapters (`0` guild-routed SFT curricula), circular $W_0$-rooted Ward cosine clustering recovers **`60.3%` (`105/174`) nearest-neighbor agreement** on weight-independent behavioral strata (`DELV, ALCH, ARTF, PHIL`) versus `31.3%` permutation null ($1.93\times$, $p < 10^{-4}$).

<p align="center">
  <img src="figures/Anim_Principia_Multiplex_and_FormalDynamics_512t.gif" width="96%" alt="512-Tick Live 256-Agent Multiplex Discovery Society & 3-Arm Co-Evolution Dynamics"/>
</p>

<p align="center">
  <img src="figures/Anim_Principia_Dendrogram_and_Multiphysics_512t.gif" width="96%" alt="512-Tick Curriculum-Free Circular LoRA Weight Dendrogram, FormalGen String Diagrams & Multiphysics Simulators"/>
</p>

<p align="center">
  <img src="figures/Fig_BTOM_Principia_Main1_World_and_Scorecard.png" width="96%" alt="Principia Multiphysics Laboratory, Co-Evolution Loop, and 37,376-Decision Architectural Scorecard"/>
</p>

<p align="center">
  <img src="figures/Fig_BTOM_Principia_Main2_Coevolution_and_FormalPhysics.png" width="96%" alt="Principia 512-Tick Dynamics, 174-Adapter Circular Weight Dendrogram, FormalGen String Diagram & Multiphysics Breakthroughs"/>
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
│   ├── run_swarm_scaling_alchemi_v4.py     # N = 1..128 multi-agent swarm scaling on 8-regime ALCHEMI world (v4.0)
│   ├── run_emergent_role_differentiation_v5.py # Self-selected role, scarcity & 4-guild branched LoRA study (v5.0)
│   ├── run_individual_agent_traits_lora_v6.py  # Persistent personal Orthogonal LoRAs + co-evolving 8D traits (v6.0)
│   ├── run_overnight_scale_depth_swarm_v7.py   # Distilled trunk + 128/256 personal LoRAs + backward-BIC pruning (v7.0)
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
│   ├── plot_overall_swarm_benchmark.py     # Renders 19-run overall swarm benchmark figure (Fig. S9)
│   ├── plot_si_crystal_atlas_and_ashby.py  # Renders 162-cell 3D crystal atlas & 638-cell Ashby landscape (Fig. S10)
│   ├── plot_paper_focused_swarm_comparison.py # Renders 8-arm focused swarm comparison figure (Fig. 12)
│   ├── render_swarmworld_network_and_coevolution_v7.py # Renders SwarmWorld multiplex & co-evolution figures/movies (Fig. 13, S6-S8)
│   ├── plot_paired_swarmworld_128_and_256.py  # Renders paired 128- and 256-agent SwarmWorld network plate (Fig. 14)
│   ├── plot_lora_phylogenetic_trees_128_and_256.py # Renders circular LoRA weight trees & two-factor scaling (Fig. 15)
│   ├── render_social_media_5act_films.py   # Renders 30 fps 5-act HD/4K swarm films (N=128 & 256, Labeled & Clean)
│   ├── render_unified_swarm_mandala_film.py# Renders 78 s single-canvas Unified Epistemic Mandala film (N=128 & 256)
│   ├── render_paper_thesis_film.py         # Renders 80 s Grand Paper Thesis film (7.5M-32.8B wall -> 128/256 swarm cosmos)
│   ├── render_grand_master_swarm_whiteboard_film.py # Renders 58 s pure network-science evolution films (16:9, 1:1, 9:16)
│   ├── stitch_social_trilogy_films.py      # Stitches 3-part Social Trilogy (LoRA Phylogeny -> Mandala -> Network)
│   ├── reproduce_static_refit_840.py       # Reproducible 208-supercell static-refit evaluation on 280 OOD supercells
│   ├── generate_si_table_s8.py             # Programmatically emits LaTeX Table S8 directly from stored JSONs
│   ├── plot_master_experiment_synthesis.py # Renders 2x2 Master Summary 1 (1-128 scaling) & Summary 2 (self-org)
│   ├── plot_agent_traits_over_iterations.py# Renders 2x2 Master Summary 3 (per-agent traits across Rounds 0-6)
│   ├── plot_individual_64lora_and_traits_v6.py # Renders 2D/3D trait+weight co-evolution figures & smooth GIF animations
│   └── run_all_experiments.py              # Master CLI entrypoint (--plot-only or full GPU run)
├── results/
│   ├── foundation_scaling_results.json     # Complete 14-model passive scaling metrics, 48-pair matrices & CIs
│   ├── alchemi_rsi_results.json            # Passive 0.6B-32B + 5-generation ALCHEMI closed-loop metrics
│   ├── base_splits_294.pkl                 # Cached 294-supercell 5-regime 3D ALCHEMI splits (Section 2.5)
│   ├── swarm_splits_840.pkl                # Cached 488-supercell (208 refit + 280 8-regime OOD) 3D ALCHEMI splits (Section 2.6)
│   ├── static_refit_840_metrics.json       # Reproducible 208-supercell static-refit metrics across all swarm runs
│   ├── multiagent_alchemi_v3_complete_6arms.json # Complete 6-arm 10-gen Qwen3-8B multi-agent ALCHEMI results & code
│   ├── multiagent_v3_law_ablations_and_controls.json # Zero-training CPU law ablations, paired 150-crystal CIs & SRO split
│   ├── v3_lora_and_activation_geometry_s101.npz  # Exact 89x89 2.57B-param Frobenius Gram & Qwen3-8B activation shifts
│   ├── swarm_scaling_1_to_128_v4_complete.json   # Complete 16-run N = 1..128 swarm scaling & control trajectories
│   ├── emergent_role_differentiation_v5_complete.json # Complete 9-run autonomous role & per-guild weight study
│   ├── emergent_scarcity_branched_64_results.json     # N = 64 emergent + scarcity whiteboard + branched guild LoRA
│   ├── individual_64lora_notrunk_v6_results.json      # N = 64 siloed 64 personal LoRAs + 64 evolving 8D trait vectors
│   ├── individual_64lora_64traits_v6_results.json     # N = 64 shared trunk + 64 personal LoRAs + 64 evolving traits
│   ├── individual_128lora_notrunk_10rnd_v6_results.json # N = 128 siloed 128 personal LoRAs (10 rounds)
│   ├── individual_128lora_trunk_10rnd_v6_results.json   # N = 128 unpruned shared trunk + 128 personal LoRAs (10 rounds)
│   ├── overnight_v7_N128_R48_results.json             # Flagship N = 128 x 48-round distilled trunk + personal LoRAs + BIC prune
│   ├── overnight_v7_N256_R32_results.json             # Flagship N = 256 x 32-round distilled trunk + personal LoRAs + BIC prune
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
