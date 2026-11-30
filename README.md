# starbody-core — Synergetic Manifold Pharmacology (SMP v3.6)

> **Norm-preserving `SO(k)` activation steering, pre-bifurcation metrology, Grassmannian multi-vector composition, and cryptographically signed `.starbody` cartridges for transformer, VLM, and SSM backbones.**

`starbody-core` bridges mechanistic interpretability and production inference engineering: instead of brittle additive steering vectors that inflate residual-stream norms or expensive LoRA/SFT retraining runs, Starbody measures pre-bifurcation manifold safety ($E_\parallel, E_\perp, \chi_\perp, v_{50}$), calibrates precision floors ($s_{\min}$ vs. $s_{\text{cert}}$), and compiles **zero-`pickle` Ed25519-signed `.starbody` steering cartridges** deployable behind an OpenAI-compatible multi-tenant proxy with real token-by-token SSE streaming and runtime orthogonal drift guards.

```mermaid
flowchart LR
  A["1. Connect Model (FP32 / BF16 / 4-bit / device_map)"] --> B["2. Calibrate (s_min vs s_cert & Guard Floors)"]
  B --> C["3. Dose & Bifurcation Sweep (E_par, E_perp, chi_perp)"]
  C --> D["4. Compile Signed Archive (.starbody safetensors + SHA-256 + Ed25519)"]
  D --> E["5. Compose & Diff (O(d*K^2) Grassmannian Orthogonalization)"]
  E --> F["6. Multi-Tenant Serving (/v1/chat/completions + /metrics + Hot-Swap)"]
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
3. **Zero-`pickle` Supply Chain & Atomic Registry ([registry.py](starbody/registry.py)):** Every `.starbody` archive binds `tensors.safetensors`, `receipt.json`, `manifest.json`, optional `signature.ed25519`, and hash-chained `ledger_smp_v1.json` head `#37` (`dfcd5c0cc6a56e17d96da51f9722c3c8768cfa4d05bb67bf17ebb05b1aa8bdb8`) via SHA-256 and deterministic ZIP timestamps.
4. **Pure-Emergent Multi-Agent Syncytium ([adapters.py](starbody/adapters.py)):** `AgentProxyAdapter` evaluates multi-agent turn logs via `InteractomeLaplacianTracker` for Fiedler algebraic connectivity ($\lambda_2$), fracture risk (`NOMINAL` / `TREMOR_WARNING` / `FRACTURE_IMMINENT`), and emergent reversal cost $v_{50}(\tau)$.

---

## Quickstart & CLI (`starbody_cli.py`)

```bash
# 1. Install CPU or CUDA PyTorch + editable package
pip install -e ".[dev]"

# 2. Run the Pre-Sealing Instrument Audit & Test Suite
python smp_core.py
pytest -v
```

### 3-Line Python SDK

```python
import starbody

conn = starbody.connect("HuggingFaceTB/SmolLM2-135M", model_dtype="bfloat16", device_map="auto")
cal = conn.calibrate()               # Phase-I gates + normalized guard energy floors
bench = conn.run_benchmarks()        # Baseline vs. steered receipt (starbody_core_v1 / lm-eval)
conn.compile("my_steer.starbody")    # Compiles safetensors + SHA-256 + Ed25519 signed cartridge
```

### Registry, Composition, Proxy Serving & Docker

```bash
# Inspect, Grassmannian-diff, compose & publish cartridges
python starbody_cli.py inspect my_steer.starbody
python starbody_cli.py diff a.starbody b.starbody
python starbody_cli.py compose --cartridges a.starbody b.starbody --output composed.starbody
python starbody_cli.py registry publish --cartridge composed.starbody --name policy --tag v1
python starbody_cli.py registry verify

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
  title = {starbody-core: Norm-Preserving SO(k) Activation Steering, Pre-Bifurcation Metrology, and Signed Steering Cartridges},
  year = {2026},
  version = {3.6.0},
  url = {https://github.com/cesarcastrodev/starbody-core}
}
```

---

## License

Released under the **MIT License** (see [LICENSE](LICENSE)).
