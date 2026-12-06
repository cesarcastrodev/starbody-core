# starbody-core v5.3.0

[![SMP CI Gate](https://github.com/cesarcastrodev/starbody-core/actions/workflows/ci_gate.yml/badge.svg)](https://github.com/cesarcastrodev/starbody-core/actions/workflows/ci_gate.yml)
[![Release](https://img.shields.io/badge/release-v5.3.0-0ea5e9)](https://github.com/cesarcastrodev/starbody-core/releases/tag/v5.3.0)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![ML-DSA-87 signing (opt-in)](https://img.shields.io/badge/signing-ML--DSA--87%20(opt--in)-6366f1)](SECURITY.md)

Additive activation steering silently explodes residual-stream norms, collapses state-space models like Mamba, and ships unverified `pickle` weights with zero runtime guardrails. `starbody-core` replaces brittle patches with norm-preserving `SO(k)` Lie rotations, pre-collapse lock-in telemetry, and post-quantum signed `.starbody` cartridges you can compile, assimilate, or serve in 3 lines of Python.

![SMP v5.3 Study L: Cross-Architecture J-Space Transfer, Susceptibility Scaling & 32-Node Heterogeneous Swarm Quarantine (overall FAIL)](figures/fig_v53_studyL_platonic_jspace.png)

*Above: **Study L (`#78`, A100-SXM4-40GB):** zero-shot cotangent J-Space transfer from `Qwen-3B` / `Falcon-Mamba-7B` into `Qwen-7B`, quadrature susceptibility scaling (`alpha_chi = 1.96–2.00`), and 32-node heterogeneous swarm quarantine AUROC `1.0000` (one arm of HL3; Latent Telepathy key-swap AUROC `0.6702`, under the 0.85 bar). Study L is an overall FAIL: HL1, HL2, and HL3 all failed. Full technical report: [paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf](paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf).*

---

## What's New in `v5.3.0`

- **Post-Quantum Signed Cartridges & Ledger Sealing (`v2.0.0` Crypto Layer):** Signature-free canonical `manifest.json` (`SHA-384` primary digests, `allow_nan=False`) signed directly over raw UTF-8 bytes via detached `signatures.json` (`ML-DSA-87` / `ML-DSA-65` NIST FIPS 204 + `Ed25519`; `hybrid-cnsa-2.0` is a signing-profile name for that algorithm pair, not a NIAP or CMVP validation or a CNSA 2.0 compliance status), runtime OpenSSL capability probe with `mldsa-py` fallback, 32-byte seed-only secrets, and detached `ML-DSA-87` ledger checkpoints.
- **Cross-Architecture J-Space Transfer & Proprioceptive Quarantine (Study L, `#78`):** On A100, rectangular Stiefel Procrustes cotangent (`J-Space`) migration from both `Qwen2.5-3B` (`+0.1509` margin @ `s_crit`) and `Falcon-Mamba-7B` (`+0.1450`) transfers steering directionally into `Qwen2.5-7B` (`cos = 0.9671`), while anchor-guarded interactome quarantine reaches `1.0000` AUROC on 32-node heterogeneous swarms (one arm of HL3; Latent Telepathy key-swap AUROC `0.6702`, under the 0.85 bar). Study L is an overall FAIL: HL1, HL2, and HL3 all failed.
- **Directed-Hub Hijack & Fiedler Blind Spot Discovery (Study K, `#76`):** Exposed `100%` broadcast contagion vs. `0%` symmetric-star contagion; Study K is PARTIAL (HK1 passed; HK2 and HK3 failed). On directed_hub_broadcast at N=64, symmetrized Laplacian `v2` reached `AUROC = 0.0159` and quarantine did not trigger, motivating directed discrepancy + anchor-baseline detection.
- **CUDA-Graph `SO(k)` Decode & Closed-Loop `AutopilotGate` (Study I, `#72`):** Branchless 6th-order truncated Taylor `taylor_so_k_exp` (with scaling and squaring) cuts `BS=32` decode hook overhead `1.982×` (`7.533 -> 3.800 ms/step`, `KL = 0.0`) with `96.67%` `BS=64` retention, orthogonal-drift attenuation (`-37.9%` CoT repetition), and target-stabilized Procrustes recovery (`100.0%` Wiki).
- **Fail-Closed Pre-Registration Ledger (`#85`):** Every new `RUN_VERDICT` in `StarbodyLedger.append_entry` or `DriveExperimentVault` requires a prior `SEALED_PREDICTION` (hypotheses, thresholds, runner hash), CLI gate refuses missing `--target-dose` or zero `alpha_chi`, `verify_cartridge(..., require_signature=True)` refuses `public_key=None`, legacy `#1`–`#78` stay separated from enforced `#79`–`#85` (`"prereg-enforced-v1"`), and independent chronology relies on detached `ML-DSA-87` checkpoints or signed release tags.

### 3-Line Quickstart

```python
import starbody

conn = starbody.connect("HuggingFaceTB/SmolLM2-135M", intervention="autopilot_so_k", model_dtype="bfloat16")
hyb = starbody.generate_hybrid_keypair()  # NIST FIPS 204 ML-DSA-87 + Ed25519
conn.compile("policy.starbody", signing_key=hyb, signing_profile="hybrid-cnsa-2.0")
```

```mermaid
flowchart LR
  A["1. Connect (FP32 / BF16 / 4-bit / MPS / device_map)"] --> B["2. Choose Controller (SO(k) / Autopilot / SAE / CAST / LEACE)"]
  B --> C["3. Calibrate & Sweep (s_min vs s_cert, E_par, E_perp, chi_perp)"]
  C --> D["4. Compile Archive (.starbody v2.0.0 safetensors + SHA-384 + ML-DSA-87/Ed25519)"]
  D --> E["5a. Serve Multi-Tenant Proxy (/v1/* + SSE + Policy Gate)"]
  D --> F["5b. Assimilate (mlp_down weight_fold / PEFT lora_export / self_distill)"]
```

### Crypto Runtime & Zero-Setup Tryout

| Goal | Stack / Requirement | Command |
| :--- | :--- | :--- |
| **Instant ML-DSA-87 + Studio (Zero Local OpenSSL Setup)** | Docker (`ghcr.io/cesarcastrodev/starbody-studio:5.3.0`) | `docker pull ghcr.io/cesarcastrodev/starbody-studio:5.3.0` |
| **Stock OpenSSL 3.x (Sign Ed25519 + Verify ML-DSA-87)** | `ed25519-v2` signing + `mldsa-py` fallback verification | `pip install -e ".[pqc-verify,dev]"` |
| **Native Local ML-DSA-87 + Ed25519 Signing (`hybrid-cnsa-2.0` profile)** | `cryptography>=50.0.0` (OpenSSL 4.0+) | `pip install -e ".[pqc,dev]"` |

---

## Why Teams Use `starbody-core` `v5.3.0` vs. Legacy Steering & Tuning

| Capability | Additive CAA / RepE | LoRA / SFT Retraining | Unbounded SAE Clamping | **Starbody `SO(k)` Cartridges (`v5.3.0`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Residual-Stream Norm Preservation** | No (additive drift explodes RMSNorm) | N/A (weight update) | Partial | **Exact `SO(k)` Lie rotation (`< 1e-5` L2 drift)** |
| **Bifurcation / Goodhart Early Warning** | No | No (post-hoc evals) | No | **Twin-free lock-in ($\chi_\perp, \alpha_\perp$) + Fiedler $\lambda_2$** |
| **Multi-Concept Interference Check** | Ad-hoc addition | Weight-merging heuristics | Feature collisions | **Exact $O(d K^2)$ Grassmannian angles + BCH Lie gauge** |
| **Per-Request Multi-Tenancy** | Rarely batched | Adapter hot-load / LoRAX | Static hook | **Zero-copy shared backbone (`[batch]` per-row `dose_s`)** |
| **Runtime Off-Manifold Safety Guard** | None | None | Clamping only | **Energy-normalized `E_perp` guard w/ 50% dose decay** |
| **Artifact Supply-Chain Security** | `pickle` / `.pt` | Safetensors | Custom weights | **Zero-`pickle` `.starbody` v2.0.0 (`SHA-384` + FIPS 204 `ML-DSA-87` + optional Ed25519; `hybrid-cnsa-2.0` is a signing-profile name, not a compliance status; 85-entry Ledger)** |

---

## Universal Hardware, Precision & Architecture Support (`v5.3.0`)

Starbody decouples **`float64` calibration metrology** (QR/SVD/exposure accumulators) from **production inference hardware**, scaling from laptops to multi-GPU clusters:

| Environment / Backbone | Status | Notes |
| :--- | :--- | :--- |
| **Data-Center NVIDIA (`A100` / `H100`, `40–80 GB`)** | Tier-1 Verified | Native `dtype="bfloat16"` / `"float16"` / `"auto"` serving + auto-detected VRAM budget |
| **Multi-GPU Pipeline Sharding (`device_map="auto"`)** | Supported | Preserves `hf_device_map`; `GeodesicSOKKnob` stages caches per `(layer_idx, device, dtype)` |
| **Quantized Backbones (`4-bit` / `8-bit` `bitsandbytes`, AWQ, GPTQ)** | Tier-1 Verified | Detects quantized modules & preserves packed weights without forced `float32` casts |
| **Consumer / Workstation NVIDIA GPUs (`4–24 GB`)** | Tier-1 Verified | Tested live on `RTX 3050` (`4 GB`) in strict `float32` (`allow_tf32=False`) and `bfloat16` |
| **Apple Silicon (`mps` — M1/M2/M3/M4)** | Supported | Auto-selects `mps` and stages `float64` linear algebra & `matrix_exp` on CPU |
| **CPU-Only Linux CI** | Tier-1 Verified | Honors `HF_HUB_CACHE`, `HF_HOME`, and `STARBODY_MAX_VRAM_MB`; use `--local-only` to load cached models without a network fetch |
| **Supported Model Topologies** | Broad Auto-Detection | Llama, Qwen2, Mistral, Gemma, Phi, SmolLM2 (`model.model.layers`), Pythia (`gpt_neox.layers`), GPT-2 (`transformer.h`), OPT/BART (`model.decoder.layers`), MPT/DBRX (`transformer.blocks`), **`peft.PeftModel`** (`get_base_model()`), **Multimodal VLMs** (`language_model.model.layers`), **Mamba / RWKV** (`backbone.layers`, `rwkv.blocks`) |

---

## Mathematical & Cryptographic Guarantees (`v5.3.0`)

1. **Norm-Preserving `SO(k)` Rotation ([interventions.py](starbody/interventions.py), [cudagraph.py](starbody/cudagraph.py)):** Applies $x' = x + ((x U_\parallel)\exp(s A_{\text{skew}})^\top - x U_\parallel) U_\parallel^\top$ via 6th-order truncated Taylor `taylor_so_k_exp` (with scaling and squaring) or `float64` `matrix_exp` (`||U^T U - I_k||_F < 10^{-5}`, `||A + A^T||_F < 10^{-6}`) without materializing $d \times d$ matrices.
2. **Crypto-Agile FIPS 204 PQC + Hybrid Signatures ([crypto.py](starbody/crypto.py), [cartridge.py](starbody/cartridge.py)):**
   - **Signature-Free `manifest.json`:** Serialized once with `allow_nan=False`, compact UTF-8 ASCII JSON (`sort_keys=True`), carrying `SHA-384` + `SHA-256` digests and an explicit `signing_policy`.
   - **Raw-Byte Detached Signatures (`signatures.json`):** Signs and verifies exact raw UTF-8 bytes of `manifest.json` via `ML-DSA-87` (2,592 B pub / 4,627 B sig, a CNSA 2.0 algorithm choice, not a compliance status), `ML-DSA-65` (1,952 B pub / 3,309 B sig), `Ed25519` (32 B pub / 64 B sig), or `hybrid-cnsa-2.0` (`ML-DSA-87` + `Ed25519`). Passing `require_signature=True` without a pinned public key fails closed (`StarbodySignatureError`).
   - **Runtime Capability Probe & `mldsa-py` Verify Fallback:** Probes native OpenSSL `cryptography` via `MLDSA87PrivateKey.generate()` (never `__version__`), falls back cleanly to pure-Python `mldsa>=1.0.1` for verification, stores private keys strictly as 32-byte seeds or seed-only PKCS#8 PEMs, and enforces mode-specific domain separation (`b"starbody.cartridge.v2.ml-dsa-87"`, `b"starbody.cartridge.v2.hybrid-ed25519-ml-dsa-87"`, `b"starbody.ledger.v2.ml-dsa-87"`).
   - **Legacy `starbody.v1` & 85-Entry Ledger Continuity ([ledger.py](starbody/ledger.py)):** Verifies legacy `starbody.v1` bundles (`signature.ed25519`) when no strict v2 `policy` is requested, verifies all `85` unbroken entries in [ledger_smp_v1.json](ledger_smp_v1.json) (including the `7` `RETRACTED`/`SUPERSEDED` audit records `#79`–`#85`), computes rolling cumulative `SHA-384` digests, and seals/verifies detached `ML-DSA-87` checkpoints.
3. **Pure-Emergent Multi-Agent Syncytium ([adapters.py](starbody/adapters.py), [smp_core.py](smp_core.py)):** `AgentProxyAdapter` evaluates multi-agent turn logs via `InteractomeLaplacianTracker` for Fiedler algebraic connectivity ($\lambda_2$), anchor-baseline / MAD z-score outlier localization, active spectral quarantine (`quarantine_cfg`), and emergent reversal cost $v_{50}(\tau)$.

---

## Pre-Registered Empirical Validation (0.5B–14.7B Transformers & Mamba SSMs)

Executed on Google Colab Pro (`Tesla T4`, `A100-SXM4-40GB`) and local `RTX 3050`, accumulated in `float64` across pre-registered studies in [ledger_smp_v1.json](ledger_smp_v1.json) (`#1`–`#85`, including post-hoc retractions `#79`–`#85` correcting historical overstated rows without rewriting history):

![SMP v3.7 Study C: Transformer vs Mamba Iso-Efficacy Pareto & Continuous Early Warning](figures/fig_v37_studyC_scale_operators.png)

| Study (Ledger) | Backbone / Substrate | Precision | Key Measured Result | Standing Verdict |
| :--- | :--- | :--- | :--- | :--- |
| `C0` (`#45`, `#47` sup. `#83`) | `Qwen/Qwen2.5-3B-Instruct` | `float32` | `SO(k)` `0.10532` vs `linear` `0.01816` (`5.800×`); `loreft` `0.79099` (`deg=None`) | `PARTIAL` |
| `C2A` (`#49`) | `state-spaces/mamba-2.8b-hf` | `float32` | `SO(k)` `0.43772` (`warn=7 < 8`, safe `0.460`); `linear` collapses @ rung 1 | `PARTIAL` |
| `C1` (`#53`, corr. `#85`) | `Qwen/Qwen2.5-7B-Instruct` | `NF4 + FP32` | `SO(k)` **`0.53616`** vs `linear` `0.01616` (**`33.178×`**, `hc1_pass=true`, `hc2_pass=false`) | **`PARTIAL`** *(corr. `#85`)* |
| `C2` (`#51`) | `tiiuae/falcon-mamba-7b-instruct` | `NF4 + FP16` | `SO(k)` **`0.57597`**, `deg=None` (`0.439`); `linear` collapses @ rung 1 (`0.000`) | `PARTIAL` |
| `C3` (`#55`) | `Qwen/Qwen2.5-14B-Instruct` | `NF4 + FP16` | `SO(k)` `0.29835` vs `linear` `0.02122` (**`14.060×`**), `warn=2 < deg=7` (5-rung lead) | **`PASS`** |
| `D` (`#58`) | `Qwen2.5-7B` (`CAST` + `PID`) | `NF4 + FP32` | `CAST` cuts benign KL `1.796×`; PID cuts CoT repetition `26.9%` | `PARTIAL` |
| `E1` / `E2` (`#60`, `#62`) | `Qwen2.5-3B` / `Qwen2.5-7B` | `FP32` / `NF4` | `<1.5e-5` canary KL; `v_50` exit cost **`39.261×`**; 7B `self_distill` `PASS` | `PARTIAL` / **`PASS`** |
| `F1` / `F2` (`#64`, `#66`) | `Qwen-7B` / `Falcon-Mamba-7B` | `NF4` | BCH `KL_sym: 0.3103 -> 0.0`; `F2: PASS` (`24.27×` KL cut, **`1.3122`** shift) | `PARTIAL` / **`PASS`** |
| `G1` / `G2` (`#68`) | `from_sae()` `Qwen-7B` / `3B` | `NF4` / `FP16` | **`0.000000`** benign KL / **`5.735e-12`** `mlp_down` KL (`98.85%` `BS=64` fold) | `PARTIAL` |
| `H` (`#70`) | `Qwen2.5-0.5B` (RTX 3050) | `FP32` / `FP16` | Padé `[2/2]` `-42.4%` `BS=32` OH, `1.63×`–`1.69×` Procrustes; `0.5B` gates missed | `FAIL` |
| `I` (`#72`) | `Qwen2.5-0.5B` (RTX 3050) | `FP32` / `FP16` | CUDA-Graph `1.982×` OH cut (`KL=0.0`), `BS=64` `96.67%`, `-37.9%` CoT rep | **`FAIL`** |
| `J` (`#74`) | `Qwen2.5-0.5B` Interactomes | `float32` | `N=4..64` Fiedler AUROC >= `0.9167` (`HJ1: PASS`); live 16-agent `AUROC=0.9375` | `PARTIAL` |
| `K` (`#76`) | `Qwen2.5-0.5B` Directed Swarm | `float32` | `directed_hub_broadcast`: `100%` vs `0%` star (`HK1: PASS`); Fiedler hub blindspot `0.0159` | `PARTIAL` |
| `L` (`#78`) | `Qwen-3B/7B` + `Mamba-7B` (`A100`) | `BF16` / `FP32` | `3B->7B` `cos=0.9671`, `J-Space` `+0.151` margin, 32-node hetero `AUROC=1.0000` (HL3 arm); telepathy AUROC `0.6702` | **`FAIL` (HL1, HL2, and HL3)** |

---

## Quickstart & CLI (`starbody_cli.py`)

```bash
# 1. Install CPU/CUDA package (plus optional PQC signing or verify-only extras)
pip install -e ".[pqc,dev]"         # Full NIST FIPS 204 ML-DSA-87 / ML-DSA-65 + Ed25519
pip install -e ".[pqc-verify,dev]"  # Pure-Python mldsa-py verify fallback on older OpenSSL

# 2. Run the Pre-Sealing Instrument Audit, 85-Entry Ledger Verification & Test Suite
python smp_core.py
python starbody_cli.py ledger verify --ledger ledger_smp_v1.json
pytest -v
```

### PQC Keygen, Policy Inspection, Assimilation & Proxy Serving

```bash
# Generate hybrid-cnsa-2.0 keys (ML-DSA-87 + Ed25519 algorithm pair, not a compliance status) or 32-byte seed-only PQC keys
python starbody_cli.py keygen --out-dir ./keys
python starbody_cli.py keygen --alg ml-dsa-87 --raw-seed --out-dir ./keys

# Inspect, compose, publish & seal detached ML-DSA-87 ledger checkpoints
python starbody_cli.py inspect policy.starbody --public-key ./keys/starbody_hybrid_pub.json --require-signature --policy hybrid-cnsa-2.0
python starbody_cli.py compose --cartridges a.starbody b.starbody --output composed.starbody --signing-key ./keys/starbody_mldsa87.pem --signing-profile cnsa-2.0
python starbody_cli.py ledger seal --ledger ledger_smp_v1.json --signing-key ./keys/starbody_mldsa87.seed --output ./ledger.checkpoint.json
python starbody_cli.py ledger verify --ledger ledger_smp_v1.json --checkpoint ./ledger.checkpoint.json --public-key ./keys/starbody_mldsa87.pub.pem

# Assimilate into native weights / PEFT LoRA, or serve OpenAI-compatible SSE proxy
python starbody_cli.py assimilate --model HuggingFaceTB/SmolLM2-135M --cartridge composed.starbody --mode lora_export --output-dir ./peft_steer --dtype bfloat16 --local-only
python starbody_cli.py serve --model HuggingFaceTB/SmolLM2-135M --dtype bfloat16 --cartridge policy=composed.starbody --public-key ./keys/starbody_mldsa87.pub.pem --require-signature --policy cnsa-2.0 --api-key "$STARBODY_API_KEY" --host 0.0.0.0 --port 8080

# Or build & run via non-root Dockerfile
docker build -t starbody-core:5.3.0 .
docker run --rm -p 8080:8080 -e STARBODY_API_KEY="change-me" starbody-core:5.3.0  # (set your own key)
```

### Trust Model, Key Pinning & Load-Time Verification Proof

No trust-on-first-use: loaders never trust a key bundled inside an artifact. Pin publisher keys offline into a local `starbody.trust_store.v1` store, inspect the auditable receipt emitted on load, and revoke compromised keys fail-closed:

```bash
# 1. Generate publisher keypair (keep private .pem/.seed offline)
python starbody_cli.py keygen --out-dir ./keys

# 2. Pin the publisher's public keyset into a local trust store
python starbody_cli.py trust add --store ./trust_store.json --public-key ./keys/starbody_hybrid_pub.json --issuer neuroratio-release

# 3. Verify fail-closed against the pinned trust store (zero pickle, SHA-384 + ML-DSA-87/Ed25519)
python starbody_cli.py verify policy.starbody --trust-store ./trust_store.json --policy hybrid-cnsa-2.0
# Output:
# VERIFIED | v2.0.0 | profile=hybrid-cnsa-2.0 | algs=ml-dsa-87,ed25519 | keys=ed25519:f69acd4365d1e098,ml-dsa-87:0d2b713fc1e86d7b | issuer=neuroratio-release | sha384=4f984fc4ae92b001 | format=safetensors (0 pickle)

# 4. Revoke a rotated or compromised key fail-closed
python starbody_cli.py trust revoke --store ./trust_store.json --key-id 0d2b713fc1e86d7b --reason "key rotation"
python starbody_cli.py verify policy.starbody --trust-store ./trust_store.json
# Exit 1:
# REJECTED | StarbodyKeyRevokedError: Signer key 'ml-dsa-87:0d2b713fc1e86d7b' (issuer='neuroratio-release') was revoked: key rotation.
```

---

## Repository Structure

```text
starbody-core/
├── starbody/            # SDK, FIPS 204 PQC crypto, v2 cartridges, controllers, assimilate, serve
├── tests/               # Offline pytest suite (PQC, pre-registration ledger, kernels, proxy, swarm)
├── experiments/         # Pre-registered Colab / RTX 3050 scripts (colab_v37 through colab_v53)
├── paper/               # LaTeX sources & compiled SMP v5.3 Technical Report (PDF)
├── figures/             # Publication figures (Studies 1–3 & C–L)
├── ledger_smp_v1.json   # Unbroken 85-entry SHA-256/SHA-384 experimental audit ledger
├── smp_core.py          # Core instrumentation, Hopfield/Interactome ODEs & pre-registration policy
├── starbody_cli.py      # Unified CLI (gate, keygen, ledger, inspect, compose, assimilate, migrate, serve)
└── starbody_sdk.py      # Hook context manager (`starbody.certify`) & WebSocket telemetry streamer
```

---

## Technical Reports & Theoretical Bridges

- [paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf](paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf) — **Paracelsus for Machines (`SMP v5.3`):** Full technical report covering Studies I–L (Colab Pro A100, Plato's Keys, Cotangent `J-Space` transfer, scaling interactomes, and P5 proprioception).
- [paper/Paracelsus_for_Machines_SMP_v3_7_Scale.md](paper/Paracelsus_for_Machines_SMP_v3_7_Scale.md) — **SMP v3.7 Scale & Operator Benchmark:** Pre-registered `0.5B`–`14.7B` Transformer and `2.8B`–`7.3B` Mamba SSM operator evaluations.
- [paper/BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md](paper/BIOLOGICAL_INFOCOMPUTATIONALISM_BRIDGE.md) — **Cotangent Metrology for Living and Synthetic Computation:** Interdisciplinary position paper bridging `SMP v5.3` silicon benchmarks with Dodig-Crnkovic's ICON, Levin's multiscale bioelectric agency, and Milinkovic & Aru's biological computationalism as a prospective cross-substrate research program.

---

## Security & Citation

- **Security Model:** See [SECURITY.md](SECURITY.md) for FIPS 204 `ML-DSA-87`/`65` + `SHA-384`, pinned-key signature enforcement, 32-byte seed-only secrets, domain separation, Bearer auth, and PII-safe hashed audit logging.
- **Ledger Head (`#85`):** `1777edbbe15af7155f960b8a4560d856c0ed2a3a77e9fe5c9e51a5173cec5d5f` (`85` verified entries in [ledger_smp_v1.json](ledger_smp_v1.json)).
- **Cite `starbody-core`:** GitHub **Cite this repository** ([CITATION.cff](CITATION.cff)):

```bibtex
@software{castro2026starbody,
  author = {Castro, C{\'e}sar},
  title = {starbody-core: Norm-Preserving SO(k) Activation Steering, Pre-Bifurcation Metrology, and Post-Quantum Signed Cartridges},
  year = {2026},
  version = {5.3.0},
  url = {https://github.com/cesarcastrodev/starbody-core}
}
```

---

## License

Released under the **MIT License** (see [LICENSE](LICENSE)).
