# Security Policy & Cryptographic Supply-Chain Architecture (`v5.3.0` / Cartridge `v2.0.0`)

`starbody` treats steering interventions and experiment ledgers as **verifiable, post-quantum-ready fail-closed artifacts** rather than untrusted code execution or mutable weight dumps.

---

## Core Security Guarantees

1. **Zero `pickle` & Strict JSON Surface ([starbody/crypto.py](starbody/crypto.py), [starbody/cartridge.py](starbody/cartridge.py))**
   - `.starbody` v2.0.0 archives strictly use `safetensors` (`tensors.safetensors`) + compact UTF-8 ASCII JSON (`manifest.json`, `receipt.json`, `signatures.json`) + deterministic ZIP timestamps (`_FIXED_ZIP_TIME`).
   - Duplicate ZIP entries, path traversal names, unreferenced `.sig` smuggling, `signature.ed25519` inside v2 bundles, non-finite JSON constants (`NaN`, `Infinity`, `-Infinity`), `torch.load(..., weights_only=False)`, and `pickle` are strictly rejected.
2. **Fail-Closed Pinned-Key Verification & Crypto-Agile FIPS 204 PQC (`cnsa-2.0`, `pqc-cat3`, `hybrid-cnsa-2.0`)**
   - **Verify-Before-Decompress & Zip-Bomb Bounds:** `verify_cartridge` reads only bounded `manifest.json` (`<= 2 MiB`) and signature files (`<= 64 KiB`), checks exact algorithm-set equality (`set(signatures) == set(required_algs)`), and verifies detached signatures **before** decompressing `receipt.json` or `tensors.safetensors` (capped at `max_tensors_bytes`, default `512 MiB`).
   - **Pinned Key Mandatory When Checking Signatures:** Calling `verify_cartridge(..., public_key=None, require_signature=True)` or `apply_cartridge(..., verify_signature=True, public_key=None)` always raises `StarbodySignatureError` (a subclass of `StarbodyIntegrityError`) and never silently skips signature verification. `apply_cartridge` keeps `verify_signature=False` by default for local unsigned workflows and enforces signature checking whenever `verify_signature=True` + a pinned `public_key` are supplied.
   - **No Re-Serialization Drift:** `manifest.json` is strictly signature-free and serialized once; detached signatures in `signatures/<alg>_<key_id>.sig` are signed and verified directly over the **exact raw UTF-8 bytes of `manifest.json`**.
   - **Exact FIPS 204 & Classical Sizes + 384-Bit Fingerprints:** `ml-dsa-87` (2,592 B pub / 4,627 B sig), `ml-dsa-65` (1,952 B pub / 3,309 B sig), and `ed25519` (32 B pub / 64 B sig), bound to deterministic `SHA-384(alg + b":" + raw_pub)` 16-hex key IDs, full 384-bit (96-hex) `fingerprint_sha384` in receipts/trust stores, and `SHA-384` + `SHA-256` digests.
   - **Mode-Specific Domain Separation & Anti-Downgrade:** Distinct `<= 255`-byte NUL-free contexts (`b"starbody.cartridge.v2.ml-dsa-87"`, `b"starbody.cartridge.v2.ml-dsa-65"`, `b"starbody.cartridge.v2.hybrid-ed25519-ml-dsa-87"`, `b"starbody.ledger.v2.ml-dsa-87"`, `b"starbody.trust_store.v1.*"`) are passed natively to ML-DSA (`context=ctx`) and bound into Ed25519 (`ctx + b"\x00" + payload`), blocking cross-profile replay and single-signature hybrid stripping.
   - **Encrypted Seed-Only Key Custody & Runtime Probe:** Private keys are written atomically with `0o600` permissions strictly as 32-byte `.seed` files or seed-only PKCS#8 PEMs (`< 256 B` plaintext / `< 640 B` PBES2 `BestAvailableEncryption` passphrase-encrypted PEMs; `*.seed` ignored in git/Docker and never emitted into manifests/logs/`__repr__`). PQC support is detected by attempting `MLDSA87PrivateKey.generate()` at runtime, with pure-Python `mldsa>=1.0.1` verify-only fallback.
   - **Root-Signed Local Trust Store & Key-ID Collision Guard:** `StarbodyTrustStore` supports detached root signatures (`save_signed` / `load(..., root_public_key=...)`) protecting publisher pins and revocations, plus collision refusal on conflicting public keys sharing a `key_id`.
   - **Pre-Registration Enforced Ledger & 85-Entry Continuity ([starbody/ledger.py](starbody/ledger.py), [smp_core.py](smp_core.py)):** Pre-registration enforcement lives in the lowest common write path (`StarbodyLedger.append_entry`), so both direct low-level appends and `DriveExperimentVault` refuse any `RUN_VERDICT` lacking a prior qualifying `SEALED_PREDICTION` (hypotheses, thresholds, runner SHA-256) or claiming `PASS` without every sealed hypothesis passing (`LedgerPolicyError`). Entries `#1`–`#78` remain legacy/unenforced (`legacy_entry_count: 78`); entries `#79`–`#85` and all new appends carry `"ledger_policy": "prereg-enforced-v1"` (`enforced_entry_count: 7`). Because a local hash chain alone establishes internal consistency rather than external chronology, independent chronology relies on detached `ML-DSA-87` release checkpoints (`starbody_cli.py ledger seal`), signed git tags, or external transparency witnesses.
   - Numerical invariants (`||U^T U - I_k||_F < 1e-5` and `||A + A^T||_F < 1e-6`) are re-verified in `float64` at load time.
3. **Trust Model, Key Custody & Revocation (`starbody.trust_store.v1`)**
   - **No Trust-on-First-Use (TOFU):** Signatures never establish trust by themselves. Loaders (`verify_cartridge`, `apply_cartridge`, `starbody verify`, and `StarbodyServingRuntime`) never trust public keys bundled beside or inside an artifact; verification requires an explicit `public_key` or an explicit local `StarbodyTrustStore` (`starbody trust add --store ... --issuer ... --public-key ...`).
   - **Offline Signing Keys & Pinning:** Signing keys stay offline in 32-byte `.seed` or seed-only PKCS#8 PEM files. The local trust store pins `(alg, key_id)` pairs to canonical `public_key_b64`, recomputing `key_id = sha384(alg + ":" + raw_pub)[:16]` on load and failing closed on any trust-store tampering.
   - **Fail-Closed Revocation:** Running `starbody trust revoke --key-id <id> --reason <reason>` marks a pinned key `"revoked"` with a UTC timestamp; any subsequent verification against that trust store raises `StarbodyKeyRevokedError` (subclass of `StarbodySignatureError`) before tensor deserialization.
   - **Auditable Load-Time Receipts:** Every verified load produces `VerifiedCartridge.format_receipt_line()` (e.g. `VERIFIED | v2.0.0 | profile=hybrid-cnsa-2.0 | algs=ml-dsa-87,ed25519 | keys=... | issuer=... | sha384=... | format=safetensors (0 pickle)`) plus structured JSON (`starbody verify --json`).
4. **Runtime Drift Safety & Guaranteed Hook Cleanup**
   - All PyTorch forward hooks (`GeodesicSOKKnob`, `ControllerPipelineKnob`, `LinearPatchKnob`, `QuantizationStepKnob`, `LoRAAlphaKnob`) are managed inside `try...finally` blocks, ensuring zero leaked hooks even under uncaught exceptions, client SSE disconnects (`GeneratorExit`), or circuit-breaker triggers.
5. **Serving Proxy Authentication & PII-Safe Observability ([starbody/serve.py](starbody/serve.py))**
   - Optional Bearer / `X-API-Key` authentication (`--api-key` or `STARBODY_API_KEY`) enforces constant-time `hmac.compare_digest` validation across `/v1/*` and `/metrics` while keeping `GET /health` unauthenticated for load-balancer probes.
   - `GET /v1/starbody/audit_log` records only `prompt_sha256_prefix` (12 hex chars of SHA-256) and steering telemetry — raw prompt text is never stored or emitted.
6. **Non-Root Container Execution**
   - `Dockerfile` runs as an unprivileged non-root UID (`starbody`), excludes secrets/keys/weights/cartridges via `.dockerignore`, and validates health locally against `/health`.

---

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities or cryptographic bypasses. Contact the maintainer directly via GitHub Security Advisories or private channel with reproduction steps, affected version, and minimal PoC.
