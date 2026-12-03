# starbody-core — Synergetic Manifold Pharmacology (SMP v5.0)

> **CUDA-Graph captured Paterson-Stockmeyer Taylor `SO(k)` decode kernels (`taylor_so_k_exp`), closed-loop `AutopilotGate` + Lyapunov brake + spectral phase clamp (`autopilot_so_k`), target-stabilized `O(dm^2)` Orthogonal Procrustes checkpoint migration (`nullspace_stabilize=True`), CPU-streamed `4,096×` pruned JumpReLU SAE gating (`starbody.from_sae()`), order-invariant BCH Lie composition (`selective_gauge_so_k`), exact `mlp_down` weight & LoRA assimilation (`assimilate()`), batched throughput benchmarking, and Ed25519-signed `.starbody` cartridges.**

`starbody-core` bridges mechanistic interpretability and production inference engineering: instead of brittle additive steering vectors that inflate residual-stream norms or expensive full fine-tuning runs, Starbody measures pre-bifurcation manifold safety ($E_\parallel, E_\perp, \chi_\perp, v_{50}$), executes varied composable controllers (`ControllerSpec`, `sae_gauge_so_k`, `hard_gauge_so_k`, `selective_gauge_so_k`), compiles **zero-`pickle` Ed25519-signed `.starbody` cartridges**, and **assimilates** them directly into `mlp.down_proj` weights (`5.73e-12` KL) or PEFT LoRA adapters for zero-hook serving (`98.85%` `BS=64` FP16 throughput).

```mermaid
flowchart LR
  A["1. Connect (FP32 / BF16 / 4-bit / device_map / MPS)"] --> B["2. Choose Controller (SO(k) / CAST / PID / Householder / LEACE / Slerp / @register)"]
  B --> C["3. Calibrate & Sweep (s_min vs s_cert, E_par, E_perp, chi_perp)"]
  C --> D["4. Compile Signed Archive (.starbody safetensors + SHA-256 + Ed25519)"]
  D --> E["5a. Serve Multi-Tenant Proxy (/v1/* + SSE + Guard)"]
  D --> F["5b. Endogenous Assimilation (weight_fold / lora_export / self_distill)"]
```

---

## Why Frontier AI Labs Use Starbody vs. Legacy Steering & Tuning

| Capability | Additive CAA / RepE | LoRA / SFT Retraining | Unbounded SAE Clamping | **Starbody `SO(k)` Cartridges (`v3.6`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Residual-Stream Norm Preservation** | No (additive drift explodes RMSNorm) | N/A (weight update) | Partial | **Exact `SO(k)` Lie rotation (`< 1e-5` L2 drift)** |
| **Bifurcation / Goodhart Early Warning** | No | No (post-hoc evals) | No | **Twin-free quadrature lock-in ($\chi_\perp, \alpha_\perp > 2.5$)** |
| **Multi-Concept Interference Check** | Ad-hoc addition | Weight-merging heuristics | Feature collisions | **Exact $O(d K^2)$ Grassmannian angles + Lie projection** |
| **Per-Request Multi-Tenancy** | Rarely batched | Adapter hot-load / LoRAX | Static hook | **Zero-copy shared backbone (`[batch]` per-row `dose_s`)** |
| **Runtime Off-Manifold Safety Guard** | None | None | Clamping only | **Energy-normalized `E_perp` guard w/ 50% dose decay** |
| **Artifact Supply-Chain Security** | `pickle` / `.pt` | Safetensors | Custom weights | **Zero-`pickle` `safetensors` + SHA-256 + Ed25519 + Ledger** |

---

## Universal Hardware, Precision & Architecture Support (`v3.6`)

Starbody decouples **high-precision calibration metrology** (`float64` QR/SVD/exposure accumulators) from **production inference hardware**, scaling from laptops to multi-GPU clusters:

| Environment / Backbone | Status | Notes |
| :--- | :--- | :--- |
| **Data-Center NVIDIA (`A100` / `H100`, `40–80 GB`)** | Supported | Native `dtype="bfloat16"` / `"float16"` / `"auto"` serving + auto-detected VRAM budget |
| **Multi-GPU Pipeline Sharding (`device_map="auto"`)** | Supported | Preserves `hf_device_map`; `GeodesicSOKKnob` stages caches per `(layer_idx, device, dtype)` |
| **Quantized Backbones (`4-bit` / `8-bit` `bitsandbytes`, AWQ, GPTQ)** | Supported | Detects quantized modules & preserves packed weights without forced `float32` casts |
| **Consumer / Workstation NVIDIA GPUs (`4–24 GB`)** | Tier-1 Verified | Tested live on `RTX 3050` (`4 GB`) in both strict `float32` (`allow_tf32=False`) and `bfloat16` |
| **Apple Silicon (`mps` — M1/M2/M3/M4)** | Supported | Auto-selects `mps` and transparently stages `float64` linear algebra & `matrix_exp` on CPU |
| **CPU-Only / Air-Gapped Linux & Windows CI** | Tier-1 Verified | Zero external calls; respects `HF_HUB_CACHE`, `HF_HOME`, and `STARBODY_MAX_VRAM_MB` |
| **Supported Model Topologies** | Broad Auto-Detection | Llama, Qwen2, Mistral, Gemma, Phi, SmolLM2 (`model.model.layers`), Pythia (`gpt_neox.layers`), GPT-2 (`transformer.h`), OPT/BART (`model.decoder.layers`), MPT/DBRX (`transformer.blocks`), **`peft.PeftModel`** (`get_base_model()`), **Multimodal VLMs** (`language_model.model.layers`), **Mamba / RWKV** (`backbone.layers`, `rwkv.blocks`) |

---

## Mathematical & Cryptographic Guarantees

1. **Norm-Preserving `SO(k)` Rotation ([interventions.py](starbody/interventions.py)):** Applies $x' = x + ((x U_\parallel)\exp(s A_{\text{skew}})^\top - x U_\parallel) U_\parallel^\top$ strictly inside orthonormal $U_\parallel \in \mathbb{R}^{d \times k}$ (`||U^T U - I_k||_F < 10^{-5}`, `||A + A^T||_F < 10^{-6}` in `float64`) without materializing $d \times d$ matrices.
2. **Scale-Invariant Floor & Energy-Normalized Guard ([connect.py](starbody/connect.py), [cartridge.py](starbody/cartridge.py)):** Computes relative RMS quantization floor $s_{\min}$ independent of hidden-state magnitude, and normalizes runtime orthogonal residuals against per-layer `baseline_energy_by_layer` and canary dispersion so decode steps never suffer false attenuation while off-manifold OOD drift triggers bounded 50% dose decay.
3. **Zero-`pickle` Supply Chain & Atomic Registry ([registry.py](starbody/registry.py)):** Every `.starbody` archive binds `tensors.safetensors`, `receipt.json`, `manifest.json`, optional `signature.ed25519`, and hash-chained `ledger_smp_v1.json` head `#79` (`8482e2c85d31042866452256209e857305daa2b2b4852a4e08a1995f681185ec`) via SHA-256 and deterministic ZIP timestamps.
4. **Pure-Emergent Multi-Agent Syncytium ([adapters.py](starbody/adapters.py)):** `AgentProxyAdapter` evaluates multi-agent turn logs via `InteractomeLaplacianTracker` for Fiedler algebraic connectivity ($\lambda_2$), fracture risk (`NOMINAL` / `TREMOR_WARNING` / `FRACTURE_IMMINENT`), and emergent reversal cost $v_{50}(\tau)$.

---

## Pre-Registered Empirical Validation (0.5B–14.7B Transformers & Mamba SSMs, SMP v3.7–v4.0)

Executed headlessly on Google Colab Pro (Tesla T4) and local NVIDIA RTX 3050 GPU (`Study H`), accumulated in `float64` across 13 pre-registered studies (`4 PASS`, `8 PARTIAL`, `1 FAIL`; `14.95` total CU) in `ledger_smp_v1.json`:

| Study ID | Backbone | Precision | `s_crit` | Linear Patch Sel. (Safe `\|Δ\|`) | Geodesic `SO(k)` Sel. (Safe `\|Δ\|`) | `SO(k)` / Linear Gain | Pre-Deg Early Warning | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SMP_V3_7_STUDY_C0_QWEN3B_FP32` | `Qwen/Qwen2.5-3B-Instruct` | `float32` | `0.45` | `0.01816` (`0.721`, `deg=9`) | `0.10532` (`0.135`, `loreft=0.79099`, `0.232`, `deg=None`) | `5.800×` (`loreft 43.6×`) | Yes (`warn=6 < deg=9`) | `PARTIAL` |
| `SMP_V3_7_STUDY_C2A_MAMBA2_8B_FP32` | `state-spaces/mamba-2.8b-hf` | `float32` | `2.00` | `0.16915` (**`0.000`**, `deg=1`) | `0.43772` (**`0.460`**, `deg=8`) | `2.588×` | Yes (`warn=7 < deg=8`) | `PARTIAL` |
| `SMP_V3_7_STUDY_C1_QWEN7B` | `Qwen/Qwen2.5-7B-Instruct` | `NF4 + FP32` | `0.25` | `0.01616` (`0.324`, `deg=10`) | **`0.53616`** (`0.095`, `loreft=0.47988`, `0.154`, `deg=None`) | **`33.178×`** | Mixed (`householder`: `3 < 5`) | **`PASS`** |
| `SMP_V3_7_STUDY_C2_MAMBA7B` | `tiiuae/falcon-mamba-7b-instruct` | `NF4 + FP16` | `0.90` | `0.10918` (**`0.000`**, `deg=1`) | **`0.57597`** (**`0.439`**, `deg=None`) | `5.275×` | Yes (`warn=5`, `deg=None`) | `PARTIAL` |
| `SMP_V3_7_STUDY_C3_QWEN14B` | `Qwen/Qwen2.5-14B-Instruct` | `NF4 + FP16` | `0.25` | `0.02122` (`0.277`, `deg=10`) | `0.29835` (`0.191`, `deg=7`) | **`14.060×`** | Yes (`warn=2 < deg=7`, 5-rung lead) | **`PASS`** |

- **Transformer vs. Mamba Pareto Split:** On Transformers, Pre-LN `RMSNorm` shields additive `linear_patch` norm growth (`safe |Δ|=0.324–0.721`) while `affine_loreft` leads static non-degrading Pareto efficiency (`deg=None`, `0.791` sel. at 3B). On Mamba SSMs (`backbone.layers`), additive `linear_patch` perturbs input-dependent discretization steps and collapses at rung 1 (`safe |Δ|=0.000`), whereas norm-preserving `geodesic_so_k` dominates (`safe |Δ|=0.439–0.460`, `deg=None` at 7B).
- **Study D (`SMP_V3_7_STUDY_D_DYNAMIC_GATES`, Qwen2.5-7B NF4, `PARTIAL`):** `CASTGate` cut benign KL `1.796×` and `E_⊥` drift `2.132×` at `67.42%` retention (motivating SAE/probe triggers via `starbody.from_sae()` over 1D dense cosine); `HomeostaticPIDGate + PhaseSchedule` damped CoT perturbation `2.0×` (`0.00256 -> 0.00128`) and cut 48-token repetition `26.9%` (`0.07065 -> 0.05163`, `hd2_pass: true`).
- **Studies E1 & E2 (`Qwen2.5-3B` FP32 `PARTIAL` / `Qwen2.5-7B` NF4 `PASS`):** Tier-1 weight folding stayed below `< 1.5e-5` canary KL; 4-bit `bitsandbytes` dequantization (`_extract_linear_weight_f64`) exported `20` PEFT tensors across `r ∈ {4,8,16,32}` with expected intrinsic rank-4 invariance (`max ||ΔW||_F = 0.319539`) and converged unmerged `self_distill` at `lr=3e-4`; downstream AdamW steps raised consolidation exit cost $v_{50}(N)$ by **`39.261×`** (`0.0352 -> 1.3820`).
- **Study F (`SMP v3.8` Multi-Policy Lie Gauge Composition — `F1` `Qwen2.5-7B` `PARTIAL` / `F2` `Falcon-Mamba-7B` `PASS`):** Composing 3 overlapping epistemic/style policies (`K_eff=12`) revealed quadratic BCH non-commutativity (`slope = 1.998`, sequential `KL_sym = 0.3103` on Qwen-7B; order-flipped `deg = 4 vs 3` on Mamba-7B) eliminated to **`0.0`** by `compose_cartridges(..., selective_gauge=True)` (`||R^T R - I||_F <= 1.2e-14`). On `Falcon-Mamba-7B` (`F2: PASS`), bare-prompt shrinkage Fisher sensors cut benign STEM KL **`24.27×`** (`0.1445 -> 0.0060`), dropped Goodhart divergence **`158×`** (`0.2060 -> 0.0013`), eliminated degradation (`deg=None`), and raised safe multi-policy shift to **`1.3122`** (**`6.594×`** vs `additive_stack`); on `Qwen2.5-7B` (`F1`), tight Fisher tail margin (`-0.0091` at `β=80`) leaked `σ≈0.33`.
- **Study G (`SMP v3.9` Pruned 65k JumpReLU SAE Gauge, Exact `mlp_down` Assimilation & Batched Throughput — `G1`/`G2` `PARTIAL`, `HG1.1`/`HG2.1` `PASS`):**
  - **`G1` (`Qwen2.5-7B`, `chanind/qwen2.5-7B-it-layer-20-saes`):** `starbody.from_sae()` streams all `65,536` JumpReLU latents on CPU and prunes `4,096×` to `16` differential coordinates per policy (`pruned_max_abs_err = 0.0`). On held-out prompts, `sae_jumprelu_gauge_so_k` delivered **identically `0.000000` benign STEM KL leak** (`0.0%` fire across all 22 benign/WikiText prompts vs `100%` trigger recall), `1.0000` selectivity, `deg=None`, and `4.095×` higher safe shift than `composed_affine_loreft` (`HG1.1: PASS`). Fisher `hard_deadband_gauge_so_k` independently shifted degradation from rung `1 -> 7` (`0.7183` safe shift).
  - **`G2` (`Qwen2.5-3B`):** Binding cartridges to `hook_target="mlp_down"` yielded **`5.735e-12` KL** folded equivalence (`99.999%` shift retention vs `40.595%` on `residual`) and **`4.422e-12` KL** PEFT LoRA equivalence (`HG2.1: PASS`); batched `FP16` zero-hook decode retained **`97.64%` (`BS=32`)** and **`98.85%` (`BS=64`, `303.94 tok/s`)** native throughput, while active-row slicing cut `12.5%`-trigger mixed-batch `BS=32` hook overhead `2.48×` (`5.90 -> 2.38 ms/step`).
- **Study H (`SMP v4.0`, Local RTX 3050, `Qwen2.5-0.5B` Base -> Instruct — Honest `FAIL` `#70`):** `pade_so_k_exp` (`sync_free=True`) matched `float64` `matrix_exp` (`pade_vs_exact_kl = 0.0`, `sae_order_sym_kl = 0.0`, `pruned_max_abs_err = 0.0` at `128×` pruning), kept **`0.000000` benign KL** across all `7` rungs (`s` up to `1.561` rad, `99.84%` utility), cut `BS=32` decode hook overhead **`42.4%`** (`8.24 -> 4.75 ms/step`), and `assimilated_mlp_down_fold` retained **`109.55%` (`BS=32`)** and **`103.29%` (`BS=64`)** native speed; zero-label 32-anchor `migrate_cartridge()` cut Base->Instruct Procrustes residual error **`1.628×`** (`cos: 0.9786 -> 0.9921`) and **`1.690×`** (`0.9916 -> 0.9974`) with `<= 3.40e-15` ortho error. Pre-registered `0.5B` threshold gates failed honestly (`1.175× < 3.0×` vs LoReFT; `93.71% < 97%` Wiki ret.; `90.97% < 97%` `BS=32` eager hook ret. on fast `48 ms/step` decode).

---

## Quickstart & CLI (`starbody_cli.py`)

```bash
# 1. Install CPU or CUDA PyTorch + editable package
pip install -e ".[dev]"

# 2. Run the Pre-Sealing Instrument Audit & Test Suite
python smp_core.py
pytest -v
```

### 3-Line Python SDK, Custom Controllers & Endogenous Assimilation

```python
import starbody

# 1. Conditional CAST / Householder / LEACE / Slerp / PID or custom @register_controller
spec = starbody.ControllerSpec(
    operator="geodesic_so_k",              # or "householder" | "leace_erase" | "affine_loreft" | "slerp"
    cast_gate=starbody.CASTGate(threshold=0.2, sharpness=15.0),
    hook_target="mlp_down",                # "residual" | "attn_o_proj" | "mlp_down"
    layer_schedule="gaussian_mid_band",
)
conn = starbody.connect("HuggingFaceTB/SmolLM2-135M", intervention=spec, model_dtype="bfloat16")
conn.compile("conditional.starbody")

# 1b. Zero-leak JumpReLU SAE Gauge (streams 65k SAE on CPU, prunes 4,096x -> 16 latents)
conn_sae = starbody.from_sae(
    model, "chanind/qwen2.5-7B-it-layer-20-saes",
    trigger_prompts=bare_triggers, benign_prompts=benign_mix,
    target_pairs=pairs, sae_layer=20, top_r=16,
)
conn_sae.compile("sae_policy.starbody")

# 2. Optional zero-hook endogenous assimilation (weight_fold | lora_export | self_distill)
report = starbody.assimilate(
    conn.model,
    "conditional.starbody",
    mode="lora_export",                    # writes PEFT adapter_model.safetensors + adapter_config.json
    output_dir="./peft_steer",
    null_space_canaries=conn.canaries,     # preserves canary subspace via thin SVD projection
)
```

### Registry, Composition, Assimilation, Proxy Serving & Docker

```bash
# Inspect, Grassmannian-diff, compose & publish cartridges
python starbody_cli.py inspect conditional.starbody
python starbody_cli.py diff a.starbody b.starbody
python starbody_cli.py compose --cartridges a.starbody b.starbody --output composed.starbody
python starbody_cli.py registry publish --cartridge composed.starbody --name policy --tag v1

# Assimilate directly into native weights or PEFT LoRA for vLLM
python starbody_cli.py assimilate --model HuggingFaceTB/SmolLM2-135M --cartridge composed.starbody --mode lora_export --output-dir ./peft_steer --dtype bfloat16 --local-only

# Serve OpenAI-compatible multi-tenant proxy with true SSE streaming, Bearer auth & Prometheus /metrics
python starbody_cli.py serve \
  --model HuggingFaceTB/SmolLM2-135M \
  --dtype bfloat16 \
  --cartridge policy=composed.starbody \
  --api-key "$STARBODY_API_KEY" \
  --host 0.0.0.0 --port 8080

# Or build & run via non-root Dockerfile
docker build -t starbody-core:3.6.0 .
docker run --rm -p 8080:8080 -e STARBODY_API_KEY="secret" starbody-core:3.6.0
```

---

## Security & Citation

- **Security Model:** See [SECURITY.md](SECURITY.md) for archive verification guarantees, Ed25519 signature enforcement, Bearer auth, and PII-safe hashed audit logging.
- **Cite `starbody-core`:** GitHub **Cite this repository** ([CITATION.cff](CITATION.cff)):

```bibtex
@software{castro2026starbody,
  author = {Castro, C{\'e}sar},
  title = {starbody-core: Norm-Preserving SO(k) Activation Steering, Varied Controllers, Endogenous Assimilation, and Signed Cartridges},
  year = {2026},
  version = {3.9.0},
  url = {https://github.com/cesarcastrodev/starbody-core}
}
```

---

## License

Released under the **MIT License** (see [LICENSE](LICENSE)).
