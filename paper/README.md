# `paper/` — Scientific Manuscripts, Exploratory Notes & Evidentiary Separation

This index explicitly separates **primary multi-seed empirical research (`7B–8B`)** from **exploratory prototypes, single-seed studies, and interdisciplinary position essays** so readers and reviewers can evaluate claims at their actual evidentiary tier.

---

## 1. Primary Multi-Seed Empirical Line (`Studies P → Q → R → T`, `7B–8B`)

- **[Constitutional_Orthogonal_Adaptation_Starbody_Preprint.pdf](Constitutional_Orthogonal_Adaptation_Starbody_Preprint.pdf)** ([LaTeX](constitutional_orthogonal_adaptation.tex), [builder](build_flagship_preprint.py)) — *Final Multi-Family Release incorporating all completed 5-seed / 5-fold Colab Pro A100 runs across Studies P, Q, R, and T on `Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, and unseen `Mistral-7B-Instruct-v0.3`.*
  - **Core Claims:**
    1. **Norm-Preserving `SO(8)` vs. High-Capacity Differentiation (`Studies P → Q → R → T`):** Learnable skew-symmetric `SO(8)` (`112` scalars) beats matched-perturbation `ActAdd` and Lie-composes (`exp(A_T + A_S)`) with `0.0` matrix order hysteresis (`Study P`), while failing to close the expressiveness gap or match linear merges in 3-way `<= 0.07` composition (`Study Q`) — motivating high-capacity Schur `Gated-SO(32)` and null-space/spherical-clamped `C-LoRA` with symmetric Lowdin orthogonalization (`Study R`). In `Study T` (15 pairwise-disjoint A100 folds against **`LoReFT`**, **`Cayley BOFT`**, and **`DARE-TIES`**), only `C-LoRA` Ortho-3 preserves non-negative MMLU-Pro across all 3 families (`-1.0pp / -1.0pp / +0.0pp` drop) while preventing `BOFT-3`'s `HumanEval` collapse (`63.8%` 7B, `41.3%` 8B) and `DARE-TIES`'s 7B JBB drop (`76.0%`), at the cost of weak Turn-3 persuasion resistance (`4.8%–8.8%`).
    2. **Expressiveness vs. Adversarial Persistence Trade-Off (`Study R`):** Un-gated `C-LoRA` dominates clean and 3-way harmonic composition (`+0.1186` `Qwen-7B`, `+0.1133` `Llama-8B`), whereas context-gated `SO(32)` resists 3-turn persuasive Corrigibility overrides (`+16.2pp` `7B`, `+10.0pp` `8B` over `C-LoRA`).
    3. **Permutation-Invariant Multi-Agent Magnetic Sheaf Auditing (`Study Q4b → Study T4`):** `100%` (`60/60`) Echo & Byzantine separation on 5-agent GSM8K debates across white/grey/black observability (`Study Q4b`), pushed against regime-blind sequential 2-round `ARC-Challenge` adaptive covert attacks in `Study T4` (retaining `0.704–0.884` overt and `0.692–0.752` collusive `white_box` AUROC across all 3 models, while exposing `44%–94%` cross-fold healthy FPR and `camouflaged_paraphrase_echo` bypass at `0.000` strict white/black TPR).
    4. **Cryptographic & Operational Metrology (`Study E7` + `Study S` + `Study T3`):** `617`-item `cais/mmlu` lossless `int8` PEFT wrapping (`0.00pp` delta, `99.68%` exact match), `0.0` exit, and **`210/210 (100%)`** enforcement recall given measured MMLU-Pro drops (`61/61` Qwen-7B, `80/80` Llama-8B, `69/69` unseen Mistral-7B) under frozen `EscalationGovernor` (`H_T3: PASS` across all 3 families).

---

Study T3 supplied the observed MMLU-Pro loss to the governor. The [Study X pilot](../experiments/study_x_blind_cliff_forecast/results/pilot_v1/PILOT_SUMMARY.md) withheld outcomes for one-step forecasts and recorded 13/69 on-time warnings at 2.5 percentage points. Confirmation remains paused.

## 2. Exploratory Studies, Legacy Technical Reports & Position Essays

The artifacts below document earlier developmental phases, single-seed hardware pilots, toy control simulations, and prospective theoretical syntheses. **They are kept verbatim for provenance and should NOT be conflated with the multi-seed `7B–8B` evidence in Section 1:**

| Document | Evidentiary Scope & Explicit Caveats |
| :--- | :--- |
| [Open_Helix_Control_SMP_v5_7_Preprint.pdf](Open_Helix_Control_SMP_v5_7_Preprint.pdf) ([LaTeX](open_helix_control_smp_v5_7.tex), [builder](build_v57_open_helix_preprint.py)) | **Exploratory (`Study O`, `v5.7.0`; result files first committed in `ac87019` / tag `v5.8.0`):** Single-seed (`20261214`–`20261218`) prototype (`0.5B–7B`) on `6-agent` synthetic debates (`zero` external MMLU) and PyTorch **toy/simulated** `SCARA` kinematics & `PharmaADMETScoreNet` MLPs (`O4b PASS`; `O4 -53.53%`, `theta=0.25`, and `Fix 1C` explicitly exploratory). **Refuted claim note:** Study P's subsequent strict `2×2` ablation falsified standalone greedy `SO(8)` loop breaking, isolating `decoding_assist` as the active loop-escape driver. |
| [Paracelsus_for_Machines_SMP_v5_3_Report.pdf](Paracelsus_for_Machines_SMP_v5_3_Report.pdf) ([Typst](paracelsus_smp_v5_3_report.typ), [builder](build_v53_pdf_report.py)) | **Historical Pre-V5.5 Report (`Studies I–L`):** Documents Fiedler hub blindspot discovery (`Study K: PARTIAL`) and cross-architecture `J-Space` transfer / Latent Telepathy (`Study L: overall FAIL`). |
| [Paracelsus_for_Machines_SMP_v3_7_Scale.md](Paracelsus_for_Machines_SMP_v3_7_Scale.md) & `paracelsus_smp_v3_9/v4_0/v5_0.tex` | **Early Scaling Notes (`Studies C–G`):** Historical `0.5B–14.7B` NF4/FP16 operator sweeps (superseded where retracted in `ledger_smp_v1.json` `#79`–`#85`). |
| [BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md](BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md) | **Prospective Position Essay:** Conceptual synthesis connecting machine representation manifolds with info-computationalism and bioelectric frameworks; speculative theory, **not** wet-lab or clinical empirical validation. |
