# Security Policy & Cryptographic Supply-Chain Architecture

`starbody` treats steering interventions as **verifiable, fail-closed runtime artifacts** rather than untrusted code execution or mutable weight dumps.

---

## Core Security Guarantees

1. **Zero `pickle` Surface Across Serialization (`starbody/cartridge.py`, `starbody/compose.py`, `starbody/registry.py`)**
   - `.starbody` archives strictly use `safetensors` (`tensors.safetensors`) + canonical UTF-8 JSON (`manifest.json`, `receipt.json`) + deterministic ZIP timestamps (`_FIXED_ZIP_TIME`).
   - `torch.load(..., weights_only=False)` and Python `pickle` are never used anywhere in the package.
2. **Fail-Closed Cryptographic Integrity & Ed25519 Verification**
   - Every `.starbody` cartridge embeds SHA-256 digests of `tensors.safetensors`, `receipt.json`, `manifest.json`, and the hash-chained `ledger_smp_v1.json` head digest.
   - `verify_cartridge(..., public_key=..., require_signature=True)`, `apply_cartridge(..., verify_signature=True)`, `compose_cartridges(..., require_signatures=True)`, and `starbody_cli.py serve --require-signature` verify Ed25519 signatures over the canonical manifest SHA-256 using constant-time `hmac.compare_digest` checks before attaching any forward hooks.
   - Numerical invariants (`||U^T U - I_k||_F < 1e-5` and `||A + A^T||_F < 1e-6`) are re-verified in `float64` at load time.
3. **Runtime Drift Safety & Guaranteed Hook Cleanup**
   - All PyTorch forward hooks (`GeodesicSOKKnob`, `LinearPatchKnob`, `QuantizationStepKnob`, `LoRAAlphaKnob`) are managed inside `try...finally` blocks, ensuring zero leaked hooks even under uncaught exceptions, client SSE disconnects (`GeneratorExit`), or circuit-breaker triggers.
   - Energy-normalized orthogonal drift guarding (`build_normalized_guard_fn`) bounds off-manifold excursions via 50% step-down attenuation down to a 5% floor.
4. **Serving Proxy Authentication & PII-Safe Observability (`starbody/serve.py`)**
   - Optional Bearer / `X-API-Key` authentication (`--api-key` or `STARBODY_API_KEY`) enforces constant-time `hmac.compare_digest` validation across `/v1/*` and `/metrics` while keeping `GET /health` unauthenticated for load-balancer probes.
   - `GET /v1/starbody/audit_log` records only `prompt_sha256_prefix` (12 hex chars of SHA-256) and steering telemetry — raw prompt text is never stored or emitted in audit logs or Prometheus `/metrics`.
5. **Air-Gapped Studio & Non-Root Container Execution**
   - `starbody_studio_v3.html` vendors Three.js `r128` locally with `0` external `https://` network calls.
   - `Dockerfile` runs as an unprivileged non-root UID (`starbody`), excludes secrets/keys/weights/cartridges via `.dockerignore`, and validates health locally against `/health`.

---

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities or cryptographic bypasses. Contact the maintainer directly via GitHub Security Advisories or private channel with reproduction steps, affected version, and minimal PoC.
