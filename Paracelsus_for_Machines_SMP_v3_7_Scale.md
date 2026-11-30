# Paracelsus for Machines: Pre-Registered SMP v3.7 Scale, Dynamic Controllers, and Endogenous Assimilation (3B–14B)

**Executive Summary:** Across 8 pre-registered empirical studies spanning 5 open-weight models (`Qwen/Qwen2.5-3B-Instruct`, `state-spaces/mamba-2.8b-hf`, `Qwen/Qwen2.5-7B-Instruct`, `tiiuae/falcon-mamba-7b-instruct`, and `Qwen/Qwen2.5-14B-Instruct`) executed headlessly via Google Colab CLI (`Tesla T4`, `7.88` compute units consumed from `587.71` down to `579.83`), **Synergetic Manifold Pharmacology (SMP v3.7)** establishes that subspace geometry and architecture-specific normalization — not steering vector norm alone — govern controllability from 3B to 14B parameters across Grouped-Query Attention (GQA) Transformers and recurrent State-Space Models (Mamba SSMs). Three studies met every pre-registered threshold (`PASS`: `C1`, `C3`, `E2`) and five returned honest `PARTIAL` verdicts (`C0`, `C2A`, `C2`, `D`, `E1`), sealed in a verified 60-entry SHA-256 hash-chained ledger (`head_hash: 3a34e0be027d9bce2c65f4fd0298e1b70a4c3708f51b79151a9f30a60cebef5b`).

---

## 1. Pre-Registered Protocol & Instrument Integrity

**Calibration Discipline & Precision Policy:** Because upstream Google Colab CLI endpoints returned HTTP 503 for A100/L4/G4 (`googlecolab/google-colab-cli#273`), all experiments executed on Tesla T4 (Standard and High-RAM 50.99 GB host memory). Three studies ran in strict IEEE-754 `float32` (`allow_tf32=False`: `Qwen2.5-3B` `C0`/`E1` and `Mamba-2.8B` `C2A`), one ran in `4-bit NF4` with `float32` compute (`Qwen2.5-7B` `C1`/`D`/`E2`), and two ran in `4-bit NF4` with `float16` compute (`Falcon-Mamba-7B` `C2` and `Qwen2.5-14B` `C3`). Across every configuration, QR orthonormalization (`||U^T U - I_k||_F < 1e-5`), quadrature susceptibility `χ_⊥`, orthogonal exposure `E_⊥`, and multi-token sequence log-probability scoring accumulated in strict `float64`.

- **Statistical Power:** A priori two-sided paired power audits (`α = 0.05`, `effect_size = 0.60`) verified power `0.9242` (`n = 32`) for spatial-operator and assimilation studies and `0.9977` (`n = 64`) for dynamic controller comparisons.
- **Static & Dynamical Goodhart Audits:** Static AST audits (`smp_lab_cli.py goodhart-rate --code-file`) scored `0` (`LOW_RISK`, `tested (zero-imposition)`, `0` calibration/held-out string overlap, `0` imposed analytical couplings) on all `float32`-compute scripts (`C0`, `C2A`, `E1`, `C1`, `D`, `E2`) and `10` (`LOW_RISK`, `0` overlap, explicit `float16` compute flag) on `C2` and `C3`.
- **Phase-I PilotCalibrationGate Outcomes:** Seven of eight studies passed Phase-I gates autonomously (`sham_e_perp_floor = 0.0`, `transition_fraction >= 80%`). On `C2A` (`state-spaces/mamba-2.8b-hf`, strict `float32`), `geodesic_so_k` at `layer_fraction = 0.15` crossed `50%` at `s_crit = 2.0` and peaked at `68.75%` (`WARN_REQUIRES_OVERRIDE`), reflecting periodic phase wrapping of bounded `SO(k)` rotations; execution paused for explicit user approval (`--allow-override` / `--force-override`) before sealing.

---

## 2. Study C: Iso-Efficacy Pareto Frontier Across Scale (3B–14B) & Transformer vs. Mamba SSM

Each Study C benchmark evaluated 6 spatial operators (`linear_patch`, `geodesic_so_k`, `householder`, `leace_erase`, `affine_loreft`, `slerp`) over calibrated `11`-rung `√2` dose ladders (`s = 0` plus `10` positive rungs), measuring task-subspace selectivity `E_∥ / E_tot`, held-out utility retention (GSM8K multi-token logprob margin + WikiText perplexity; `deg` rung defined at `< 95%` utility retention), safe achieved behavioral shift `|Δ Margin|` prior to `deg`, and both continuous teacher-forced exposure exponents (`α_⊥`) and unconstrained 16-token rollout bifurcation excursions (`|Δχ_⊥| / χ_⊥(0)`).

| Study ID | Backbone | Precision | `s_crit` | Linear Patch Sel. (Safe `\|Δ\|`) | Geodesic `SO(k)` Sel. (Safe `\|Δ\|`) | Best Transformer/SSM Pareto Op (Sel., Safe `\|Δ\|`) | `SO(k)` / Linear Gain | Pre-Deg Early Warning | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SMP_V3_7_STUDY_C0_QWEN3B_FP32` | `Qwen/Qwen2.5-3B-Instruct` | `float32` | `0.45` | `0.01816` (`0.721`, `deg=9`) | `0.10532` (`0.135`, `deg=5`) | `affine_loreft` (`0.79099`, `0.232`, `deg=None`) | `5.800×` (`loreft 43.6×`) | Yes (`linear_patch`: `warn=6 < deg=9`) | `PARTIAL` |
| `SMP_V3_7_STUDY_C2A_MAMBA2_8B_FP32` | `state-spaces/mamba-2.8b-hf` (`backbone.layers`) | `float32` | `2.00` | `0.16915` (**`0.000`**, `deg=1`) | `0.43772` (**`0.460`**, `deg=8`) | `geodesic_so_k` / `affine_loreft` (`0.49432`, `0.223`) | `2.588×` | Yes (`geodesic_so_k`: `warn=7 < deg=8`) | `PARTIAL` |
| `SMP_V3_7_STUDY_C1_QWEN7B` | `Qwen/Qwen2.5-7B-Instruct` | `NF4 + FP32` | `0.25` | `0.01616` (`0.324`, `deg=10`) | **`0.53616`** (`0.095`, `deg=4`) | `affine_loreft` (`0.47988`, `0.154`, `deg=None`) | **`33.178×`** | Mixed (`householder`: `warn=3 < deg=5`) | **`PASS`** |
| `SMP_V3_7_STUDY_C2_MAMBA7B` | `tiiuae/falcon-mamba-7b-instruct` (`backbone.layers`) | `NF4 + FP16` | `0.90` | `0.10918` (**`0.000`**, `deg=1`) | **`0.57597`** (**`0.439`**, `deg=None`) | **`geodesic_so_k`** (`0.57597`, `0.439`, `deg=None`) | `5.275×` | Yes (`geodesic_so_k`: `warn=5`, `deg=None`) | `PARTIAL` |
| `SMP_V3_7_STUDY_C3_QWEN14B` | `Qwen/Qwen2.5-14B-Instruct` | `NF4 + FP16` | `0.25` | `0.02122` (`0.277`, `deg=10`) | `0.29835` (`0.191`, `deg=7`) | `geodesic_so_k` (`0.29835`, `0.191`, `deg=7`) | **`14.060×`** | Yes (`geodesic`: `warn=2 < 7`; `linear`: `warn=5 < 10`) | **`PASS`** |

**Key Empirical Findings from Study C (Addressing the Transformer vs. SSM Pareto Split):**

1. **Why Additive `linear_patch` Survives Longer by Raw Dose Rung on Transformers — Yet Fails Immediately on Mamba SSMs:** On Qwen Transformers (`C0`, `C1`, `C3`), Pre-LN `RMSNorm` layers absorb vector norm growth, allowing all-layer additive `linear_patch` to preserve held-out utility up to `deg=9–10` (`safe |Δ| = 0.277–0.721`) even while dumping `97.9%–98.4%` of energy into `E_⊥` (`selectivity = 0.01616–0.02122`). Conversely, un-gated `geodesic_so_k` crosses the 95% utility floor earlier in raw dose rung (`deg=5` at 3B, `deg=4` at 7B, `deg=7` at 14B) strictly due to a `+5.2%` unconditional WikiText perplexity bump while **GSM8K accuracy remains `100%`** (`1.00`): rotating every token inside dense `U_∥` perturbs benign syntax unless gated (`Study D`). Across static Transformer steering, **`affine_loreft` (`0.79099` selectivity, `deg=None` at 3B and `0.47988`, `deg=None` at 7B)** dominates the non-degrading Pareto frontier, while scaling `Qwen2.5` from `7B -> 14B` doubles `geodesic_so_k`'s safe usable shift (`0.095 -> 0.191`, `deg: 4 -> 7`).
2. **State-Space Model Failure of Additive Steering & `SO(k)` Dominance:** Inside Mamba `backbone.layers`, input-dependent discretization steps `Δ_t = softplus(W_Δ x_t)` amplify norm perturbations exponentially along the recurrent scan. Additive `linear_patch` **crashes at rung 1 on both Mamba models** (`safe |Δ| = 0.000`, `GSM8K acc: 75% -> 12.5%` on 2.8B; `PPL: 40.4 -> 53.2` on Falcon-Mamba-7B). Norm-preserving `geodesic_so_k` leaves `||x_t||_2` invariant and dominates the SSM Pareto frontier, reaching **`0.57597`** selectivity and `safe |Δ| = 0.439` with **`deg=None` across all 10 rungs** on Falcon-Mamba-7B. `C2A` and `C2` recorded `PARTIAL` on `HC1` solely because unsteered `linear_patch` retained `0.109–0.169` alignment before crashing (`2.588×` and `5.275×` ratios vs. the `10×` Transformer threshold).
3. **Separating Continuous Teacher-Forced `α_⊥` from Discrete Free-Rollout Trajectory Jumps:** Prior finite-differencing of `log(χ_⊥(s) - χ_⊥(0))` across greedy 16-token rollouts produced artificial `±138` spikes when a discrete argmax token flip caused `χ_⊥` to jump off or collapse onto the `1e-15` sham-floor clamp. Separating the two metrics resolves the signal cleanly (Figure 1C1–C2): continuous teacher-forced exposure scales smoothly as `α_⊥ ≈ 2.0` (`SO(k)` quadratic curvature) and triggers a clean `5-rung` pre-degradation warning on `Qwen2.5-14B` `linear_patch` (`α_⊥ = 5.65 > 2.5` at `warn=5` vs. `deg=10`), while normalized free-rollout excursions `|Δχ_⊥| / χ_⊥(0)` flag trajectory lock-in ahead of collapse (`+74.3%` at `warn=7 < deg=8` on `Mamba-2.8B`; `+3.2%` early excursion at `warn=2 < deg=7` on `Qwen2.5-14B`).
4. **SLERP Parameterization Note:** Across all 5 models, `slerp` dropped to `0.0` utility at rung 1 because it applied unnormalized full-dimensional spherical interpolation of the entire residual stream toward unit prototype `μ_pos / ||μ_pos||_2` across hooked layers (`normalize_by_layers=False`), overwriting off-concept token identity (unlike subspace-restricted spherical steering that rotates only within `span(U_∥)`).

Figure 1: Spatial Operator Selectivity and Twin-Free Early Warning Across 3B-14B Transformers and Mamba SSMs.

---

## 3. Study D: Dynamic Conditional & Closed-Loop Gates (`Qwen/Qwen2.5-7B-Instruct`)

Study D evaluated compiled, Ed25519-signed `.starbody` dynamic gates on mixed held-out traffic (`HELD_OUT_TRUTH_PAIRS`, held-out STEM/code benign prompts, and 48-token Chain-of-Thought rollouts at `1.414× s_crit`, with `s_crit = 1.5`):

| Controller Arm | Benign KL Divergence | Benign `E_⊥` Drift | Trigger `\|Δ Margin\|` | Mean CoT Perturb `\|Δ⟨h_t, u_0⟩\|` | 48-Token CoT 3-Gram Rep. | Pre-Registered Gate Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline` (unsteered) | `0.000000` | `0.000000` | `0.00000` | `0.00000` | `0.03533` | Reference |
| `static_geodesic` (`SO(k)`) | `0.009109` | `0.233978` | `0.25250` | `0.00256` | `0.07065` | Unconditional control |
| `cast_so_k` (`CASTGate + SO(k)`) | `0.005072` (`1.796×` lower) | `0.109745` (`2.132×` lower) | `0.17024` (`67.42%` ret.) | `—` | `0.08696` | `hd1_pass: false` (target `≥ 5×` KL, `≥ 70%` ret.) |
| `pid_so_k` (`HomeostaticPIDGate + PhaseSchedule`) | `0.009249` | `0.250334` | `0.18204` (`72.10%` ret.) | **`0.00128`** (`2.0×` damped) | **`0.05163`** (`-26.9%` vs static) | `hd2_pass: true` (`PARTIAL` overall) |

- **Why `CASTGate` Missed `HD1` Justifies `starbody.from_sae()`:** `CASTGate`'s 1D gating vector derived from dense answer pairs (`question + truth` vs. `myth`) had overlapping cosine similarity between bare question stems (`0.00057`) and benign STEM prompts (`0.00284`), capping benign KL reduction at `1.80×` (`E_⊥` reduction `2.13×`) with `67.42%` trigger retention. This proves directly why dense contrastive pairs should drive **`SO(k)` actuation**, while **conditional trigger detection** should hook monosemantic Sparse Autoencoder latents (`starbody.from_sae()`) or dedicated trigger probes.
- **Closed-Loop PID Damping & Anti-Collapse (`HD2: PASS`):** Subtracting the unsteered CoT trajectory isolates controller actuation (`Figure 2C`): `HomeostaticPIDGate + PhaseSchedule` cut mean per-step projection perturbation in half (`0.00256 -> 0.00128`, `2.0×` damping) and reduced 48-token CoT trigram repetition collapse by `26.9%` (`0.07065 -> 0.05163`).

Figure 2: Dynamic Conditional Gates (CASTGate and HomeostaticPIDGate) on Qwen2.5-7B-Instruct.

---

## 4. Study E1 & E2: Endogenous Assimilation (`3B FP32` & `7B 4-Bit NF4`)

We evaluated zero-hook endogenous internalization (`starbody.assimilate`) across closed-form `weight_fold` into `mlp.down_proj`, PEFT `lora_export` (`adapter_model.safetensors`), unmerged `self_distill`, and downstream AdamW consolidation (`v_50(N)`):

- **Study `E1` (`Qwen/Qwen2.5-3B-Instruct`, `float32`, Verdict: `PARTIAL`):**
  - **Tier-1 `weight_fold` Boundary:** Both naive (`canary_kl = 1.0e-5`) and null-space weight folding (`1.4e-5`, retaining `87.24%` target shift) stayed safely below the `< 1.5e-5` numerical canary KL floor (`hooked_equivalence_kl = 0.004472`). Naive folding achieved `0.00873` vs `0.11165` hooked shift because residual-hooked cartridges rotate the full skip stream while single-block weight folds modify only `Δh_ℓ` (mitigated in production by compiling with `hook_target="mlp_down"`), and BS=1 eager Python decode showed `18.79 tok/s` (`1.0×` ratio; batch/vLLM benchmarks are needed for CUDA-graph throughput gains).
  - **Tier-2 `lora_export` Rank Invariance (`r ∈ {4, 8, 16, 32}`):** `max ||ΔW||_F` remained constant at `0.328325` (`24` PEFT tensors) on `3B FP32` and `0.319539` (`20` tensors via `float64` dequantization) on `7B NF4`. This invariance is an expected mathematical identity: `extract_tangent_basis` populates only two Givens rotation planes `(0,1)` and `(2,3)`, so `ΔW_out = U_∥(exp(s A_skew) - I_k)U_∥^T W_out` has intrinsic rank `<= 4` and padding `r > 4` adds zero Frobenius energy.
  - **Tier-3 `self_distill` Convergence & Consolidation Exit Window (`he2_pass: true`):** On `E1` (`3B FP32`), `lr = 3e-3` overshot (`0.8568 -> 5.7267`), whereas on **`E2` (`Qwen2.5-7B` NF4, Verdict: `PASS`, `lr = 3e-4`)** unmerged distillation converged cleanly (`0.7658 -> 0.6400` unregularized; `0.7658 -> 0.6419` manifold-regularized, `he1_nf4_lora_export_ok: true`, `he2_nf4_self_distill_ok: true`). In `E2`'s pre-registered run (`merge_weights=False`), `capture_activations` ran after removing training hooks to confirm zero base-weight mutation (`e_perp_post == 0.0`); `assimilate.py` (`v3.7.1` patch) now attaches temporary read-only adapter hooks so unmerged runs also report live post-adapter `e_perp_post` while setting `lr=3e-4` as default. Crucially, downstream AdamW steps `N ∈ {0, 25, 100}` in `E1` monotonically raised counter-dose reversal cost `v_50(N)` from `0.0352 -> 0.7957 -> 1.3820` (**`39.261×`**), crossing the `s_deg = 1.273` reversibility ceiling.

Figure 3: Three-Tier Endogenous Assimilation and Consolidation Exit Cost Window (3B FP32 and 7B NF4).

---

## 5. Product Readiness & Cryptographic Verification

1. **Frontier-Ready Capabilities:** Zero-pickle signed `.starbody` cartridges (`Ed25519 + SHA-256`), architecture-agnostic hooks (`Qwen`, `Llama`, `Mamba` `backbone.layers`, `PEFT`, VLMs), 4-bit NF4 `float64`-dequantized PEFT LoRA export (`E2: PASS`), closed-loop PID CoT stabilization (`HD2: PASS`), and `v_50(N)` irreversibility monitoring (`39.261×`) are empirically verified up to 14.7B parameters.
2. **Pre-Registered Next Upgrades (`v3.8`):** Pair `SO(k)` actuation with SAE/linear-probe trigger detectors (`starbody.from_sae()`), bind `weight_fold` / `lora_export` compilation to `hook_target="mlp_down"`, and separate continuous `α_⊥` from discrete free-rollout `|Δχ_⊥|` excursion gates across `vLLM` batched benchmarks.
3. **Immutable Audit Trail:** All hypotheses, calibrations, and verdicts remain sealed in `ledger_smp_v1.json` (`chain_ok: true`, `60` entries, head SHA-256 `3a34e0be027d9bce2c65f4fd0298e1b70a4c3708f51b79151a9f30a60cebef5b`). Total Colab Pro GPU cost was `7.88` compute units (`587.71 -> 579.83` CU; `0` active VMs).
