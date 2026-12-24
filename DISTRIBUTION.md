# Distribution (`starbody-core`)

This note describes how the MIT `starbody-core` package is distributed. It covers the public reference kernel only.

## Source

- Repository: https://github.com/cesarcastrodev/starbody-core
- Default branch: `main`
- Package metadata: [`pyproject.toml`](pyproject.toml) (`name = "starbody-core"`)
- License: [MIT](LICENSE)

Install from a checkout:

```bash
pip install -e ".[pqc,dev]"
```

Optional extras:

| Extra | Purpose |
| :--- | :--- |
| `pqc` | Native ML-DSA signing (`cryptography>=50`; base package keeps `cryptography>=42` so `pqc-verify` fallback works on older OpenSSL/cryptography) |
| `pqc-verify` | Verify-only fallback (`mldsa`) |
| `serve` | FastAPI / Transformers / PEFT serving extras |
| `dev` | pytest and HTTP test dependencies |

## GitHub Releases and Pages

Tagged GitHub releases, when published by the owner, are listed at https://github.com/cesarcastrodev/starbody-core/releases.

The project site is served from this repository's `docs/` folder at https://cesarcastrodev.github.io/starbody-core/. Early-access Studio kits hosted there are optional downloads of the separate Studio workbench; they are not required to use the MIT kernel.

## What this repository does not distribute

- Proprietary Studio sources
- License-token minting
- Hosted support

See [SUPPORT.md](SUPPORT.md), [SECURITY.md](SECURITY.md), and [README.md](README.md).
