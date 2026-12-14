# Contributing (`starbody-core`)

`starbody-core` is maintained as a compact, fail-closed **Reference Implementation & Architectural Standard** under the [MIT License](LICENSE).

---

## Fork-and-Extend Model

Vertical applications should be built outside the core kernel using one of two sanctioned paths:

1. **External Entry-Point Verticals (`starbody.profiles`):**
   Expose a `DomainProfile` (or zero-arg factory callable returning a `DomainProfile`) in an independently named Python package via `[project.entry-points."starbody.profiles"]`, starting from [examples/ramification_template/](examples/ramification_template/). Runtime discovery (`starbody.get_domain_profile()`, `starbody.list_domain_profiles()`, and `starbody_cli.py domain list|audit`) integrates external packages without editing `starbody-core`.
2. **Independent Forks:**
   Fork and customize `starbody-core` independently under the terms of [LICENSE](LICENSE).

---

## Policy on Unsolicited Pull Requests & Feature Requests

**Unsolicited Pull Requests and feature requests are not guaranteed review, feedback, or merge.** Upstream modifications to `starbody-core` are considered only for:

1. **Critical Cryptographic or Security Fixes:** Signature-verification, container-parsing, anti-replay, attestation, or serving-proxy vulnerabilities coordinated privately per [SECURITY.md](SECURITY.md).
2. **Pre-Agreed Institutional or Research Integrations:** Collaborations established in advance under the scope defined in [Governance, Licensing & IP Boundary](README.md#governance-licensing--ip-boundary).

For self-serve onboarding and usage questions, see [SUPPORT.md](SUPPORT.md) and [llms.txt](llms.txt).

---

## Verification Standard (Pre-Agreed & Security PRs Only)

Any coordinated upstream Pull Request must satisfy all baseline invariants before submission:

1. **Offline Kernel, Ledger & Unit Checks Pass:**
   ```bash
   python smp_core.py
   python starbody_cli.py ledger verify --ledger ledger_smp_v1.json
   pytest -q
   ```
2. **Fail-Closed Cryptography Preserved:** Keep `require_signature=True` refusing `public_key=None` (no Trust-on-First-Use), keep `unwrap_peft_lora` signature checks fail-closed by default, and never expose private `.seed`/`.pem` keys or raw tokens in source, tests, or logs.
3. **Pre-Registration Ledger Immutability Preserved:** Never alter historical entries in [ledger_smp_v1.json](ledger_smp_v1.json); any corrections or studies must follow append-only `prereg-enforced-v1` policy via `StarbodyLedger`.
4. **Human Attestation Integrity Preserved:** Preserve Unicode homoglyph rejection and non-human AI-signer blocking in [starbody/attestation.py](starbody/attestation.py) and regulated domain gates.

---

## Licensing & IP Boundary

Accepted contributions to `starbody-core` are licensed under the [MIT License](LICENSE). Commercial software interfaces (`starbody-studio`), turnkey regulated enterprise / GxP / KMS / HSM connectors, managed deployments, and physical hardware or bioelectric transduction IP remain strictly outside this repository and MIT grant (see [Governance, Licensing & IP Boundary](README.md#governance-licensing--ip-boundary)).
