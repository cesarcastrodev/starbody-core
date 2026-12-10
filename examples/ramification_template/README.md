# Starbody Ramification Starter Template

This folder is a minimal, brand-neutral template showing how to build an independently named vertical package on top of `starbody-core` using Python `entry_points`.

## Quick Setup

1. Copy `examples/ramification_template/` into its own repository or package folder.
2. Rename the distribution (`name` in `pyproject.toml`), Python package (`starbody_ramification_template`), `TEMPLATE_DOMAIN_ID`, `TEMPLATE_ATTESTATION_CONTEXT`, and `DomainProfile` limits to match your vertical.
3. Install `starbody-core` and your new package in editable mode:

```bash
pip install -e path/to/starbody-core
pip install -e .
```

4. Confirm automatic discovery in the CLI:

```bash
starbody domain list
```

Your vertical profile ID appears automatically via `[project.entry-points."starbody.profiles"]` without editing `starbody-core`.
