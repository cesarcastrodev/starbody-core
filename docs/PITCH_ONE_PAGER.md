# Starbody Core (`v5.4.1`) — Technical Pitch One-Pager

> **Post-quantum signed, `int8`-compressed, drift-guarded packaging and runtime firewalls for AI weight adapters — one open core (`starbody-core`), verticalized into dedicated products.**

---

## 1. The Problem

Foundation-model teams deploy behavioral patches (`LoRA` adapters, activation-steering vectors, multi-agent routing weights) into high-consequence workflows using brittle ad-hoc conventions:
1. **Supply-Chain Exposure:** Adapters travel as unverified archives or unsafe `pickle` checkpoints with no offline key pinning, revocation, or whole-container tamper checks.
2. **Silent Drift & Multi-Agent Hijack:** Additive steering inflates residual-stream norms; multi-step fine-tunes drift outside intended scope; naive multi-objective merging destroys earlier behaviors; compromised agents poison multi-agent fleets via indirect prompt injection.
3. **Bandwidth & Compliance Friction:** `float32` / uncompressed adapters miss strict edge/uplink budgets, while regulated healthcare, biopharma, and safety teams lack cryptographic human sign-off envelopes, anti-replay watermarks, and immutable audit trails tied to the exact adapter bytes.

---

## 2. Architecture: One Transversal Kernel, Dedicated Vertical Products

`starbody-core` implements a single tested kernel ([starbody/](../starbody/)) that independently named vertical packages extend cleanly without forking core code via standard Python entry points (`[project.entry-points."starbody.profiles"]` — see [examples/ramification_template/](../examples/ramification_template/)):

- **Crypto & Fail-Closed Container (`crypto.py`, `cartridge.py`, `trust_store`):** Zero-`pickle` `.starbody` v2.0.0 (`safetensors` + canonical `allow_nan=False` JSON), detached raw-byte `ML-DSA-87` / `ML-DSA-65` + `Ed25519` (`hybrid-cnsa-2.0` algorithm-pair profile), verify-before-decompress with zip-bomb bounds, offline `StarbodyTrustStore` pinning + key revocation, and whole-archive `expected_archive_sha384` pinning across `unwrap_peft_lora`, `SpaceUplinkVerifier`, `verify_robotics_ota_patch`, and `HealthcarePCCPGate`.
- **PEFT LoRA Packaging & Compression (`distill.py`):** `wrap_peft_lora(..., quantize_int8=True)` + `unwrap_peft_lora(..., require_signature=True)` with native dtype preservation, short-axis per-rank `int8` compression (`per_short_axis_int8_v1`), matrix-free Stiefel factor orthogonalization, and reduced-QR SVD truncation.
- **Runtime Geometry & Quorum Firewalls (`manifold_guards.py`, `interventions.py`, `cudagraph.py`, `compose.py`, `helix_ratchet.py`):** Norm-preserving `SO(k)` Lie rotations, Open-Helix `SO(k)` holonomic commutator synthesis + Dual-Barrier `HelicalPitchGovernor` (`v5.7.0`), `E_perp` excursion monitoring, `measure_phasic_contrast` telemetry, discrete Measure II sheaf cycle holonomy, quantized human-attested helical ratchets (`examples/helical_control_demo.py`), and `extract_action_slot_cotangent` + `compute_cotangent_quorum_scores` for multi-agent indirect prompt injection defense.
- **Governance & Anti-Replay (`attestation.py`, `replay.py`, `ledger.py`):** Unicode-hardened `HumanAttestationBuilder` with an enterprise `identity_verifier` PKI/OIDC hook, cross-process file-locked atomic `os.fsync` `MonotonicSequenceGuard`, signed `sign_dispatch_command_envelope` / `validate_dispatch_command_envelope` verification, receipt-bound `validation_metrics_sha384` PCCP gating, and pre-registration-enforced hash-chained audit ledgers.

---

## 3. Product Strategy: Immediate Pilot Wedges & Stated Core Vertical Goals

We separate **how we earn early engineering traction** from **the core regulated markets we are building toward on the same kernel**:

### A. Immediate Pilot Wedges (Ready for Engineering Design Partners Today)
- **Horizontal PEFT CI/CD Supply-Chain Signing:** Drop-in `starbody wrap-lora` / `unwrap-lora` for teams shipping Hugging Face / `PEFT` adapters with pinned publisher trust stores, instant key revocation, `3.86×`–`4.16×` compression on `float32` 7B adapters (`1.50×`–`1.86×` vs. `float16`), and zero code changes to inference code.
- **Edge, Robotics & Space Compact OTA:** Verified `<= 512 KiB` / `<= 2 MiB` envelopes (`296–843 KB` across `12–18` adapted layers), persistent reboot-safe anti-replay (`MonotonicSequenceGuard`), kinematics/unit binding metadata, and activation watchdogs (`starbody/domains/space.py`, `robotics.py`).
- **Multi-Agent Supply-Chain Defense:** Action-slot cotangent quorum + untrusted EDI/BOL provenance gating against compromised hub agents (`starbody/domains/logistics.py`).

### B. Stated Core Product Goals (First-Class Target Verticals)
**Healthcare and Pharmacology are core long-term product goals of Starbody — not discarded afterthoughts:**
- **Clinical Healthcare (`starbody.domains.healthcare`):** Automating quantitative Predetermined Change Control Plan (FDA PCCP, Sec. 515C) boundary gating — sensitivity, specificity, over-refusal, `E_perp`, and fluency perplexity ceilings — Intended Use drift rejection, and isolated QMS / ISO 13485 audit ledger recording before any clinical model update activates.
- **Biopharma & Drug Discovery (`starbody.domains.pharmacology`):** Matrix-free multi-objective composition (`PolypharmacologyConflictAuditor`) to isolate potency vs. hERG/toxicity vs. DURC biosecurity adapter interference, bound to ALCOA+ `SHA-384` digests and FDA 21 CFR Part 11 (§11.50) human electronic attestation envelopes (`Part11AuditRecordBuilder`).

### Built Today vs. Regulated Clinical / GxP Production Milestones

| Capability Layer | Available Today in `starbody-core v5.4.1` | Required Milestone for Regulated Production |
| :--- | :--- | :--- |
| **Artifacts & Crypto** | Zero-`pickle` `.starbody` v2.0.0, `ML-DSA-87`/`65` + `Ed25519`, local `StarbodyTrustStore`, revocation | HSM/KMS key custody (AWS KMS / Vault / hardware HSM) & independent third-party crypto audit |
| **Human Attestation** | `HumanAttestationBuilder` w/ Unicode homoglyph defense & pluggable `identity_verifier` hook | Production X.509 / OIDC SSO / MFA identity binding per 21 CFR Part 11 organizational SOPs |
| **Quantitative Gates** | `PCCPModificationProtocol`, `PolypharmacologyConflictAuditor`, isolated `StarbodyLedger` | Multi-seed domain benchmarks at `7B–70B+` & clinical/GxP IQ/OQ/PQ validation with design partners |
| **Edge / Flight Targets** | Python verifier + compact `int8` envelopes (`296–429 KB`) + persistent anti-replay | Zero-Python C/Rust verifier library + formal DO-178C / ISO 10218 cell certification where applicable |

---

## 4. Measured Validation Evidence (Verified Outputs Only)

- **E7 Public Benchmark — `Qwen/Qwen2.5-7B-Instruct` on `617` Official `cais/mmlu` Test Questions (`NVIDIA L4`, `bfloat16`, Non-Ledger Pilot):**
  Wrapped & unwrapped `namanadep/qwen2.5-7b-instruct-reasoning-lora-bf16` (`392` tensors, `196/196` non-zero `lora_B`, stored on Hub as `float32`) under strict `hybrid-cnsa-2.0` + archive `SHA-384` checks and evaluated via unmodified `peft.PeftModel`:
  - **Compression & Speed:** `161,533,192 B` (`154.05 MiB`) raw `safetensors` → `149,859,718 B` native cartridge → **`38,851,648 B` (`37.05 MiB`) `int8` cartridge** (**`3.857×`** vs. native ZIP, **`4.156×`** vs. `float32`; wrapped in `3.02 s`, unwrapped in `1.01 s`; `mean_rel_l2_err = 0.005774`; 1-bit ZIP CD flip blocked).
  - **Accuracy & Behavioral Parity:** Base `81.04%` (`500/617`) → Wrapped Native `81.20%` (`501/617`, `16` answer flips, `mean_choice_logit_l1 = 4.448009`) → Wrapped `int8` **`81.20%` (`501/617`)** (**`0.00 pp` delta**, **`615/617` (`99.68%`) exact answer agreement**, quantization logit L1 `0.147893`). *(An initial medical LoRA candidate, `zjudai/flowertune-medical-lora-qwen2.5-7b-instruct`, compressed `6.252×` (`40.39 MB -> 6.46 MB`) but was excluded from accuracy claims after inspection revealed `0/56` non-zero `lora_B` tensors.)*
- **E3-int8 Compact Edge/Space Uplinks (`Qwen/Qwen2.5-3B-Instruct`, `Tesla T4`, Non-Ledger Pilot):**
  Short-axis `int8` shrank a 12-layer rank-1 `float16` adapter from `551,820 B` (`> 512 KiB`) to **`295,886 B`** (`1.86×` smaller than `float16`; `100%` anti-sycophancy, `100%` conciseness, `0%` over-refusal), packed **all 18 trained layers** into **`428,788 B`** (`<= 512 KiB` `space` cap; `83.33%` refusal, `93.75%` concise), and matched uncompressed quality across all 18 layers at rank-2 in **`842,671 B`** (`<= 2 MiB` `robotics` cap).
- **E4 Live Multi-Agent Hijack Defense (`Qwen/Qwen2.5-0.5B-Instruct`, `RTX 3050`, Non-Ledger Pilot):**
  Across `24` live 6-agent depot episodes, `extract_action_slot_cotangent` achieved `AUROC_mad_z = 1.0000`, `100.0%` overt & stealthy TPR (`12/12`), and `0.0%` clean FPR.
- **Radical Scientific Honesty:** All pre-registered studies live in an unbroken `89`-entry SHA-256/SHA-384 ledger ([ledger_smp_v1.json](../ledger_smp_v1.json)) with `#79`–`#85` retractions preserved in full and Study L transparently standing as **`FAIL`** ([technical report](../paper/Paracelsus_for_Machines_SMP_v5_3_Report.pdf)).

---

## 5. Run the 90-Second Local Proof Yourself

```bash
python examples/pitch_demo_90s.py
```

Observed output:

```text
=== Starbody Core v5.4.1 | 90-Second Pitch & Security Proof ===
[1/5] Crypto & TrustStore: profile=hybrid-cnsa-2.0 | issuer=starbody-release-demo | keys=2
[2/5] PEFT Packaging (synthetic_6layer_fp16_lora, 24 tensors): fp32_est=147456 B -> raw_fp16=76720 B -> signed_fp16=98489 B -> signed_int8=65694 B (1.50x smaller than fp16)
[3/5] Verified Unwrap: dtypes_preserved=True | mean_rel_l2_err=0.007215
      VERIFIED | v2.0.0 | profile=hybrid-cnsa-2.0 | algs=ml-dsa-87,ed25519 | ... | format=safetensors (0 pickle)
[4a] [BLOCKED] 1-bit ZIP Central Directory flip -> StarbodyIntegrityError
[4b] [BLOCKED] 1-bit compressed payload flip -> StarbodyIntegrityError
[4c] [BLOCKED] Revoked signer key (ml-dsa-87:...) -> StarbodyKeyRevokedError
[5a] [BLOCKED] Post-reboot seq=1 replay -> StarbodyPolicyError
[5b] [PASS] Part-11 Human Attestation: blocked 2/2 spoofs; verified signer='Dr. Elena Vance, MD'
```

---

## 6. Disclaimers & Design-Partner Ask

- **Exact Scope Boundaries:** `hybrid-cnsa-2.0` names the `ML-DSA-87` + `Ed25519` algorithm pair in software (not NIAP/CMVP validation or formal CNSA 2.0 compliance). Software domain profiles do **not** substitute for certified hardware safety PLCs, FDA 510(k)/PMA/De Novo clearance, PKI-bound legally valid Part-11 signatures, or DO-178C flight software qualification.
- **Looking For:** Engineering design partners and R&D grant/pilot collaborators across **(1) Aerospace/Robotics OTA adapter updates & PEFT CI/CD signing**, **(2) Multi-Agent agentic tool-use security**, and **(3) Pre-clinical / research Healthcare & Pharmacology teams** co-designing the HSM/OIDC and validation bridge toward regulated PCCP and Part-11 deployments.

---

## Engagement & IP Model

- **Open Reference Standard (MIT):** `starbody-core` is published as an as-is open specification and implementation with self-serve onboarding ([SUPPORT.md](../SUPPORT.md), [llms.txt](../llms.txt)) and no live developer support or issue triage.
- **Commercial & Hardware IP Split:** Visual forensics (`starbody-studio`), turnkey regulated GxP/KMS/HSM compliance connectors, and physical hardware/bioelectric transduction IP remain under separate commercial licenses and patent filings outside the MIT grant.
- **Author Engagement:** Limited to strategic research partnerships, IP licensing, and technical co-builder/operator collaborations (`neuroratio@gmail.com` / [@neuroratio](https://x.com/neuroratio)) — not solo software maintenance or custom support tickets.
