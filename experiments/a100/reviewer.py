"""Run only on the reviewer's workstation. Transfer the public key and approval separately."""

import argparse
import json
from pathlib import Path

from starbody import ensure_default_pqc_signing_key
from starbody.attestation import HumanAttestationBuilder
from starbody.crypto import compute_digests, strict_json_bytes, strict_json_loads
from starbody.helix_ratchet import (
    HELICAL_RATCHET_ATTESTATION_CONTEXT,
    HELICAL_RATCHET_RECORD_FORMAT,
)


def approve(request, sk):
    payload = request["payload"]
    measurements = request["measurements"]
    item = next(r for r in measurements["reviews"] if r["candidate_id"] == payload["candidate_id"])
    if (
        measurements["id"] != "AA_LIFECYCLE_V1"
        or not item["admissible"]
        or payload["domain_metadata"]["intended_use_scope"] != "offline research only"
        or payload["scope_id"] != "dev:healthcare:study"
        or payload["sequence_num"] != 1
        or compute_digests(strict_json_bytes(item))["sha384"] != payload["review_sha384"]
        or any(
            item[k] != payload[k]
            for k in ("sentinel_drop", "zero_exit_diff", "delta_sha384", "shadow_metadata_sha384")
        )
    ):
        raise ValueError("Unexpected study, scope or candidate evidence")
    builder = HumanAttestationBuilder(
        context=HELICAL_RATCHET_ATTESTATION_CONTEXT,
        regulation="Starbody Helical Ratchet Governance (healthcare)",
        record_format=HELICAL_RATCHET_RECORD_FORMAT,
    )
    return builder.build_and_sign_record(
        payload, **request["reviewer"], signing_key=sk, signing_meaning="approval"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vault", type=Path)
    parser.add_argument("--request", type=Path)
    args = parser.parse_args()
    if args.request and not (args.vault / "keys").is_dir():
        parser.error("Use the existing pinned reviewer vault")
    sk, _, _, public = ensure_default_pqc_signing_key(args.vault)
    print("Share only this public key file", public)
    if args.request:
        doc = strict_json_loads(args.request.read_bytes())
        print(json.dumps(doc, indent=2, ensure_ascii=True))
        if (
            input("After review, type the candidate ID to approve or press Enter to decline. ")
            != doc["payload"]["candidate_id"]
        ):
            return
        record = approve(doc, sk)
        with Path("approval.json").open("xb") as f:
            f.write(strict_json_bytes(record))


if __name__ == "__main__":
    main()
