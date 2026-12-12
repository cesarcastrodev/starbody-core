## Summary
<!-- Describe what this PR changes and why. -->

## Scope & Verticals
- [ ] Core kernel / math (`starbody/interventions.py`, `cudagraph.py`, `compose.py`, `distill.py`)
- [ ] Allostasis / Closed-Loop Barrier (`starbody/allostasis.py`, `starbody/barrier.py`)
- [ ] Cryptography, Cartridge v2.0.0, Attestation, Ledger, Serving (`crypto.py`, `cartridge.py`, `attestation.py`, `ledger.py`, `serve.py`)
- [ ] Domain Profiles / Entry Points (`starbody/domains/`, `starbody.profiles`)
- [ ] Experiments / Docs / CI

## Local CI Verification
- [ ] Ran `python smp_core.py`
- [ ] Ran `python starbody_cli.py ledger verify --ledger ledger_smp_v1.json`
- [ ] Ran `pytest -q` with zero failures

## Security, Cryptography & Ledger Integrity
- [ ] Preserved fail-closed signature/key checks (`require_signature=True` refuses `public_key=None`, no raw secrets in repo/logs)
- [ ] Preserved canonical `prereg-enforced-v1` ledger immutability (no history edits/rewrites; retractions/corrections append-only)
- [ ] Preserved AI-signer blocking on human attestation and Part-11 paths
