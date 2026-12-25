"""One-use, signed operator approvals. Call under the runtime's state lock."""

from __future__ import annotations

import copy
import math
import secrets
import time
from typing import Any, Collection, Mapping, Optional

from starbody.attestation import HumanAttestationBuilder, is_valid_human_identity
from starbody.crypto import (
    LoadedPublicKey, StarbodyIntegrityError, StarbodyPolicyError,
    load_public_key, strict_json_bytes,
)

CONTROL_CONTEXT = b"starbody.control.approval.v1"
APPROVAL_TTL_SECONDS = 300


def sign_control_approval(artifact: Mapping[str, Any], operator: str, signing_key: Any) -> dict:
    """Sign an independently reviewed challenge on the operator's machine."""
    return HumanAttestationBuilder(context=CONTROL_CONTEXT).build_and_sign_record(
        artifact, human_signer_name=operator, signer_role="operator",
        signing_meaning="approval", signing_key=signing_key,
    )


class ControlApprovals:
    """Pin one operator and one verification key, independent of the runtime's signer."""

    def __init__(self, operator: Optional[str], public_key: Any) -> None:
        self._pending: Optional[bytes] = None
        self._deadline = 0.0
        self.operator = operator
        self.key = None
        if operator is None and public_key is None:
            return
        if not is_valid_human_identity(operator) or public_key is None:
            raise ValueError("Configure both a named operator and a pinned operator public key.")
        self.operator = " ".join(operator.split())
        key = load_public_key(public_key)
        if not isinstance(key, LoadedPublicKey):
            raise ValueError("Pin one operator public key, not a keyset.")
        self.key = key

    def issue(self, scope: Mapping[str, Any]) -> dict:
        if self.key is None:
            raise StarbodyPolicyError("Operator approvals are disabled.")
        artifact = {
            "scope": dict(scope), "operator": self.operator, "key_id": self.key.key_id,
            "nonce": secrets.token_hex(32), "expires_at": int(time.time()) + APPROVAL_TTL_SECONDS,
        }
        self._pending = strict_json_bytes(artifact)
        self._deadline = time.monotonic() + APPROVAL_TTL_SECONDS
        return artifact

    def consume(self, envelope: Mapping[str, Any], scope: Mapping[str, Any]) -> dict:
        """Consume only a valid approval matching the latest challenge and current state."""
        denied = "A fresh signed operator approval for this operation is required."
        if self.key is None or self._pending is None or not isinstance(envelope, Mapping):
            raise StarbodyPolicyError(denied)
        try:
            if set(envelope) != {
                "record_format", "context", "alg", "key_id", "manifestation", "artifact", "signature_b64",
            }:
                raise StarbodyPolicyError(denied)
            envelope = copy.deepcopy(dict(envelope))
            artifact = envelope.get("artifact")
            if (
                not isinstance(artifact, dict)
                or strict_json_bytes(artifact) != self._pending
                or strict_json_bytes(artifact["scope"]) != strict_json_bytes(dict(scope))
                or time.monotonic() >= self._deadline
                or time.time() >= artifact["expires_at"]
                or envelope.get("alg") != self.key.alg
                or envelope.get("key_id") != self.key.key_id
                or envelope.get("context") != CONTROL_CONTEXT.decode("ascii")
            ):
                raise StarbodyPolicyError(denied)
            result = HumanAttestationBuilder(
                context=CONTROL_CONTEXT, valid_meanings={"approval"},
            ).verify_record(envelope, self.key)
            if (result["human_signer_name"] != self.operator
                    or envelope["manifestation"]["signer_role"] != "operator"):
                raise StarbodyPolicyError(denied)
        except (StarbodyIntegrityError, TypeError, ValueError, KeyError, OverflowError) as exc:
            raise StarbodyPolicyError(denied) from exc
        self._pending = None
        return {
            "approver": self.operator, "attestation_sha384": result["artifact_sha384"],
            "approval": dict(envelope),
        }


def approved_dose(value: Any, ceiling: float) -> float:
    if value is None:
        value = ceiling
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Dose must be a number.")
    if not math.isfinite(ceiling) or not 0 <= value <= ceiling:
        raise ValueError("Dose must be finite and within the configured initial dose.")
    return float(value)


class AgentToolPermissions:
    """Resolve server-owned grants. A supplied policy replaces the calculator default."""

    def __init__(
        self, agents: Collection[str], known_tools: Collection[str],
        grants: Optional[Mapping[str, Collection[str]]] = None,
    ) -> None:
        self._agents = frozenset(agents)
        if grants is None:
            grants = {agent: ("calc",) for agent in self._agents}
        self._grants = {}
        for agent, tools in grants.items():
            if agent not in self._agents or isinstance(tools, str):
                raise ValueError("Expected a registered agent and a collection of tool names.")
            enabled = frozenset(tools)
            if not enabled.issubset(known_tools):
                raise ValueError("Unknown tool in agent permissions.")
            self._grants[agent] = enabled

    def allows(self, agent: str, tool: str, contained: Collection[str], dst: Optional[str] = None) -> bool:
        if agent in contained or tool not in self._grants.get(agent, ()):
            return False
        if tool == "dispatch_msg":
            return isinstance(dst, str) and dst != agent and dst in self._agents and dst not in contained
        return True
