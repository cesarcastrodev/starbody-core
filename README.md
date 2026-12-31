# starbody-core v5.16.0

[![SMP CI Gate](https://github.com/cesarcastrodev/starbody-core/actions/workflows/ci_gate.yml/badge.svg)](https://github.com/cesarcastrodev/starbody-core/actions/workflows/ci_gate.yml)
[![Release](https://img.shields.io/github/v/release/cesarcastrodev/starbody-core)](https://github.com/cesarcastrodev/starbody-core/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![ML-DSA-87 signing (opt-in)](https://img.shields.io/badge/signing-ML--DSA--87%20(opt--in)-6366f1)](SECURITY.md)

`starbody-core` is a Python research toolkit for changing how a model behaves at inference time. It can package an intervention as a signed `.starbody` cartridge, measure how activations change and halt the intervention when the configured safety limits are crossed.

## Run the offline CPU demo

From a checkout with Python 3.10 or later, create a virtual environment and install the development and signing dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[pqc,dev]"
python examples/live_control_plane_plant_demo.py
```

The demo uses a small local model and a simulated operator. Look for a blocked irreversible tool call, an unchanged SQLite row count and a successful signed recovery. A passing demo checks those behaviors under the demo conditions. It does not establish safety for other models or deployments.

## Run the A100 studies

[Study notebooks and protocol](experiments/a100/README.md) cover blind forecasting against drift (X2), monitoring costs and missed cliffs (Z), and the reviewed development-to-serving lifecycle (AA). Archived A100 `dev01` reports for X2 and Z live in [results/dev01/SUMMARY.md](experiments/a100/results/dev01/SUMMARY.md) ([SHA256SUMS.txt](experiments/a100/results/dev01/SHA256SUMS.txt)); both found negative results for passive `LogitSubspaceHorizonProbe` triggers relative to `geom_drift` and always-on sentinels. Study AA remains offline-smoke-only.

[Study AB](experiments/study_ab_morphopotency/README.md) tests whether a model can forecast how prior adaptation affects learning the next trait. Its morphopotency field adds directional plasticity, capability conflict and uncertainty to proprioception. These experimental measurements are advisory. [Open the A100 notebook](experiments/a100/Study_AB_Colab_A100.ipynb).

## Before serving

**Existing clients need to migrate.** Cartridge administration and audit access require a separate admin key. Agents default to calculator access only. Recovery and re-anchoring also require a signed, single-use challenge. See the [operator guide](docs/CONTROL_PLANE.md) for configuration, signing and optional causal checks.

## Reproduce the checks

```bash
python scripts/verify_sha256sums.py
python -m pytest -q
```

The first command verifies recorded file hashes. The second runs the test suite. Reproducing model benchmarks requires the models and hardware described in each study.

## Explore the project

- [Research history and technical reference](REFERENCE.md) covers the architecture, domain profiles, research results, CLI examples and key management.
- [Experiments](experiments/) contains the study runners and recorded results. [Papers](paper/README.md) explains the scope of the reports.
- [Examples](examples/) includes offline demos and model integrations.
- [Security policy](SECURITY.md) explains signature verification, trust stores and reporting.

## Governance, Licensing & IP Boundary

`starbody-core` operates as a self-contained open architectural standard with an explicit separation between open reference software, commercial tooling, and physical-layer IP:

- **Open Reference Core (`starbody-core`, MIT):** Core `SO(k)` interventions, drift and barrier metrology, the `.starbody` v2.0.0 cryptographic container specification (`ML-DSA-87`/`65`, `Ed25519`, `SHA-384`), hash-chained ledger verification, and the `starbody.profiles` entry-point interface. See [LICENSE](LICENSE), [SUPPORT.md](SUPPORT.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [DISTRIBUTION.md](DISTRIBUTION.md).
- **Proprietary / Commercial Layer (Separate License):** Visual forensics interfaces (`starbody-studio`), turnkey regulated enterprise / GxP / KMS / HSM compliance connectors, and managed vertical deployments are governed under separate commercial licenses outside this MIT grant.
- **Hardware & Bioelectric IP (Separate Patents/Filings):** Physical transduction architectures and non-software wetware/hardware systems remain strictly outside this MIT license grant and are governed by separate patents and IP filings.
- **Engagement Model:** Author engagement is limited to strategic research partnerships, IP licensing, or technical co-builder/operator collaborations — not solo software maintenance or custom support tickets. Direct institutional or licensing inquiries to `neuroratio@gmail.com` or [@neuroratio](https://x.com/neuroratio).

---

## Security & Citation

- **Security Model:** See [SECURITY.md](SECURITY.md) for FIPS 204 `ML-DSA-87`/`65` + `SHA-384`, pinned-key signature enforcement, 32-byte seed-only secrets, domain separation, Bearer auth, and PII-safe hashed audit logging.
- **Ledger Head (`#89`) & Isolated Studies:** `c1e82fa76c29d88fec2ba40b24bff74b51634facc9cb7661853411e7a84b12e7` (`89` verified entries in [ledger_smp_v1.json](ledger_smp_v1.json): `78` legacy, `11` `"prereg-enforced-v1"`), plus isolated preregistered ledgers for Study O (`14`), Study P (`6`), Study Q (`5`), Study R (`4`; [SHA256SUMS.txt](experiments/study_r_expressiveness/results/SHA256SUMS.txt)), Study S (`2`; [SHA256SUMS.txt](experiments/study_s_escalation_navigation/results/SHA256SUMS.txt)), Study T Stage T-0 (`2`; [SHA256SUMS.txt](experiments/study_t_sota_shootout/results/smoke_qwen05b/SHA256SUMS.txt)), Study T 3-family A100 (`7` entries across `qwen7b`/`llama8b`/`mistral7b`; [SHA256SUMS.txt](experiments/study_t_sota_shootout/results/SHA256SUMS.txt)), Study U2 (`4` A100 entries across `txgemma9b`/`medgemma4b`; [SHA256SUMS.txt](experiments/study_u2_verticals/results/SHA256SUMS.txt)), Study U v1 (`6` A100 entries across `qwen7b`/`llama8b`/`mistral7b` + `2` smoke entries; [SHA256SUMS.txt](experiments/study_u_prehension/results/SHA256SUMS.txt)), Study U-v2 (`6` A100 entries across `qwen7b`/`llama8b`/`mistral7b` + `2` smoke entries; [results_v2/SHA256SUMS.txt](experiments/study_u_prehension/results_v2/SHA256SUMS.txt)), Study V (`9` A100 folds across `qwen7b`/`llama8b`/`mistral7b` + smoke; [SHA256SUMS.txt](experiments/study_v_temporal_os/results/SHA256SUMS.txt)), Study W live RTX 3050 plant (`4` entries; [SHA256SUMS.txt](experiments/study_w_closed_loop_plant/results/rtx3050_qwen05b/SHA256SUMS.txt)), Study X pilot (`PILOT_ONLY_NO_VERDICT`, `756` witnessed records; [SHA256SUMS.txt](experiments/study_x_blind_cliff_forecast/results/pilot_v1/SHA256SUMS.txt)), Studies X2 & Z (`dev01` A100 exploratory, negative passive horizon-probe result; [SUMMARY.md](experiments/a100/results/dev01/SUMMARY.md), [SHA256SUMS.txt](experiments/a100/results/dev01/SHA256SUMS.txt); Study AA not run on A100), and Study Y (`4` A100 entries across `qwen7b`/`llama8b` + signed atlases; [SHA256SUMS.txt](experiments/study_y_morphospace_calibration/results/SHA256SUMS.txt)), all signed with `ML-DSA-87` + `Ed25519` receipts.
- **Cite `starbody-core`:** GitHub **Cite this repository** ([CITATION.cff](CITATION.cff)):

```bibtex
@software{castro2026starbody,
  author = {Castro, C{\'e}sar},
  title = {starbody-core: Norm-Preserving SO(k) Activation Steering, Pre-Bifurcation Metrology, and Post-Quantum Signed Cartridges},
  year = {2026},
  version = {5.16.0},
  url = {https://github.com/cesarcastrodev/starbody-core}
}
```

---

## License

Released under the **MIT License** (see [LICENSE](LICENSE)).
