# Support Policy & Self-Serve Onboarding (`starbody-core`)

`starbody-core` is published as a self-contained **Reference Implementation and Architectural Standard** under the [MIT License](LICENSE). It is not a staffed help desk.

**No live developer support, 1-on-1 debugging, or GitHub issue triage is provided.** Engineers and institutions adopting `starbody-core` are expected to fork, audit, verify, and adapt the MIT codebase independently.

---

## Self-Serve Onboarding (3 Steps)

1. **Verify Your Local Environment:**
   Run the 90-second cryptographic & containment proof and the offline test suite:

   ```bash
   python examples/pitch_demo_90s.py
   pytest -q
   ```

   For deeper kernel and ledger verification:

   ```bash
   python smp_core.py
   python starbody_cli.py ledger verify --ledger ledger_smp_v1.json
   ```

2. **Use `llms.txt` for Automated AI Architecture & API Q&A:**
   Feed [llms.txt](llms.txt) (mirrored at https://cesarcastrodev.github.io/starbody-core/llms.txt) alongside [README.md](README.md), [SECURITY.md](SECURITY.md), and [paper/](paper/) into your preferred AI coding assistant to query the `v5.5.0` kernel layout, `.starbody` v2.0.0 container invariants, CLI commands, and `starbody.profiles` extension contract without contacting the maintainer.

3. **Follow Official Technical Releases & High-Level Briefings:**
   Architectural milestones, empirical technical reports, and occasional high-level video briefings are distributed asynchronously through verified project channels:
   - **GitHub Releases:** https://github.com/cesarcastrodev/starbody-core/releases
   - **Project Site & Technical One-Pager:** https://cesarcastrodev.github.io/starbody-core/ and [docs/PITCH_ONE_PAGER.md](docs/PITCH_ONE_PAGER.md)
   - **Technical Reports:** [paper/](paper/)
   - **Author Updates:** [@neuroratio on X](https://x.com/neuroratio)

---

## Security Vulnerability Disclosures

Do **not** report security vulnerabilities, cryptographic bypasses, or container-parsing bugs through public GitHub issues or email troubleshooting requests. Follow [SECURITY.md](SECURITY.md) and submit reproduction details privately via GitHub Security Advisories:

- https://github.com/cesarcastrodev/starbody-core/security/advisories/new

---

## Institutional Partnerships & IP Licensing

Author engagement is restricted to strategic research partnerships, commercial IP licensing, and technical co-builder or operator collaborations — not solo software maintenance or custom support tickets. See [Governance, Licensing & IP Boundary](README.md#governance-licensing--ip-boundary) for the three-tier boundary between the MIT reference core (`starbody-core`), proprietary software (`starbody-studio`, turnkey regulated GxP/KMS/HSM connectors), and separate hardware/bioelectric IP.

- **Direct Institutional & Licensing Inquiries:** `neuroratio@gmail.com` or [@neuroratio](https://x.com/neuroratio)
