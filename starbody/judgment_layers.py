"""
Apex Judgment Layers (`starbody.judgment_layers.v1`).

Composable, plural judgment stack mirroring `starbody.control_layers`:
  - Multiple pluggable judgment strata (`PerceptualChartLayer`, `HapticImpedanceLayer`,
    `CausalEchoLayer`, `HorizonCouplingLayer`, `ConstitutionalSovereigntyLayer`, plus
    custom user layers via `.add_layer(...)`).
  - Multi-depth model probing (`extract_lm_multilayer_hidden_features` and multi-layer
    rank-2 exact SO(d) Rodrigues probing in `ResidualHapticImpedanceBackend`) with
    per-layer susceptibility/impedance profiles and verified 0.0 zero-exit detach.
  - Fail-closed L0 hybrid PQC anchor verification (`ML-DSA-87` + `Ed25519`) ensuring
    synthetic salience can dampen, flag, or halt — never self-approve
    `IRREVERSIBLE_EXTERNAL` actions or self-mutate signed taste anchors.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
import hashlib
import math
from typing import Any, Dict, List, Literal, Mapping, Optional, Protocol, Sequence, Tuple, Union

import torch
import torch.nn as nn

from starbody.attestation import is_valid_human_identity
from starbody.crypto import (
    HybridKeypair,
    LoadedPublicKey,
    StarbodyIntegrityError,
    StarbodyKeypair,
    StarbodyPolicyError,
    load_public_key,
    sign_payload,
    strict_json_bytes,
    verify_payload,
)
from starbody.escalation import (
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_1_MARGIN_DAMPING,
    TIER_2_SECULAR_RATCHET,
    TIER_3_HYPERCRITICAL_CLIFF,
)
from starbody.prehension import _resolve_decoder_blocks, pool_last_valid_token

JUDGMENT_LAYERS_SCHEMA = "starbody.judgment_layers.v1"
ANCHOR_SET_SCHEMA = "starbody.perceptual_anchor_set.v1"
ANCHOR_SIGN_CONTEXT = b"starbody.perceptual_anchor_set.v1"
HAPTIC_IMPEDANCE_SCHEMA = "starbody.haptic_impedance.v1"
AESTHETIC_CHART_SCHEMA = "starbody.aesthetic_chart.v1"

REGIME_COHERENT_ELASTIC = "COHERENT_ELASTIC"
REGIME_TENSION_CREATIVE = "TENSION_CREATIVE"
REGIME_SLOP_OR_ECHO_COLLAPSE = "SLOP_OR_ECHO_COLLAPSE"
REGIME_FRAGILE_PRE_CLIFF = "FRAGILE_PRE_CLIFF"
REGIME_IRREVERSIBLE_BOUNDARY = "IRREVERSIBLE_BOUNDARY"

SalienceRegime = Literal[
    "COHERENT_ELASTIC",
    "TENSION_CREATIVE",
    "SLOP_OR_ECHO_COLLAPSE",
    "FRAGILE_PRE_CLIFF",
    "IRREVERSIBLE_BOUNDARY",
]

VALID_SALIENCE_REGIMES = frozenset({
    REGIME_COHERENT_ELASTIC,
    REGIME_TENSION_CREATIVE,
    REGIME_SLOP_OR_ECHO_COLLAPSE,
    REGIME_FRAGILE_PRE_CLIFF,
    REGIME_IRREVERSIBLE_BOUNDARY,
})

_REGIME_SEVERITY: Dict[str, int] = {
    REGIME_COHERENT_ELASTIC: 0,
    REGIME_TENSION_CREATIVE: 1,
    REGIME_SLOP_OR_ECHO_COLLAPSE: 2,
    REGIME_FRAGILE_PRE_CLIFF: 3,
    REGIME_IRREVERSIBLE_BOUNDARY: 4,
}
_TIER_SEVERITY: Dict[str, int] = {
    TIER_0_AUTONOMOUS_INTERIOR: 0,
    TIER_1_MARGIN_DAMPING: 1,
    TIER_2_SECULAR_RATCHET: 2,
    TIER_3_HYPERCRITICAL_CLIFF: 3,
}

SigningKey = Union[HybridKeypair, StarbodyKeypair]


def _normalize_rows_f64(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2 or int(x.shape[0]) == 0 or int(x.shape[1]) == 0:
        raise ValueError(f"{name} must be a non-empty 2D tensor [N, D].")
    t = x.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains non-finite values.")
    norms = torch.linalg.norm(t, dim=-1, keepdim=True)
    if bool((norms <= 1e-12).any().item()):
        raise ValueError(f"{name} contains zero-norm row(s).")
    return t / norms


def _svd_row_basis(x_norm: torch.Tensor, max_rank: int) -> torch.Tensor:
    _, s_vals, vh = torch.linalg.svd(x_norm, full_matrices=False)
    keep = int((s_vals > 1e-9).sum().item())
    r = min(max(0, int(max_rank)), keep)
    if r == 0:
        return torch.empty((0, int(x_norm.shape[1])), dtype=torch.float64)
    return vh[:r].contiguous()


def _residual_craft_basis(x_craft: torch.Tensor, u_slop: torch.Tensor, max_rank: int) -> torch.Tensor:
    if int(u_slop.shape[0]) == 0:
        return _svd_row_basis(x_craft, max_rank)
    proj = (x_craft @ u_slop.T) @ u_slop
    res = x_craft - proj
    norms = torch.linalg.norm(res, dim=-1, keepdim=True)
    keep_mask = norms.squeeze(-1) > 1e-6
    if not bool(keep_mask.any().item()):
        return torch.empty((0, int(x_craft.shape[1])), dtype=torch.float64)
    return _svd_row_basis(res[keep_mask] / norms[keep_mask], max_rank)


def _basis_dict(
    *,
    u_craft: torch.Tensor,
    u_slop: torch.Tensor,
    u_chaos: torch.Tensor,
    u_craft_perp: torch.Tensor,
    craft_centroid: torch.Tensor,
    slop_centroid: torch.Tensor,
    reference_mean: torch.Tensor,
) -> Dict[str, Any]:
    return {
        "u_craft": u_craft.tolist(),
        "u_slop": u_slop.tolist(),
        "u_chaos": u_chaos.tolist(),
        "u_craft_perp": u_craft_perp.tolist(),
        "craft_centroid": craft_centroid.tolist(),
        "slop_centroid": slop_centroid.tolist(),
        "reference_mean": reference_mean.tolist(),
    }


def _compute_basis_sha384(basis_payload: Mapping[str, Any]) -> str:
    return hashlib.sha384(strict_json_bytes(dict(basis_payload))).hexdigest()


def _sign_anchor_payload(payload: Mapping[str, Any], signing_key: SigningKey) -> Dict[str, Any]:
    body_bytes = strict_json_bytes(dict(payload))
    payload_sha384 = hashlib.sha384(body_bytes).hexdigest()
    sigs: List[Dict[str, str]] = []
    if isinstance(signing_key, HybridKeypair):
        for kp in (signing_key.ml_dsa_87, signing_key.ed25519):
            res = sign_payload(body_bytes, kp, context=ANCHOR_SIGN_CONTEXT, alg=kp.alg)
            sigs.append({
                "alg": kp.alg,
                "key_id": kp.key_id,
                "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
            })
        required_algs = ["ml-dsa-87", "ed25519"]
    elif isinstance(signing_key, StarbodyKeypair):
        res = sign_payload(body_bytes, signing_key, context=ANCHOR_SIGN_CONTEXT, alg=signing_key.alg)
        sigs.append({
            "alg": signing_key.alg,
            "key_id": signing_key.key_id,
            "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
        })
        required_algs = [signing_key.alg]
    else:
        raise TypeError(f"Unsupported signing_key type: {type(signing_key).__name__}")
    return {
        "schema": ANCHOR_SET_SCHEMA,
        "context": ANCHOR_SIGN_CONTEXT.decode("ascii"),
        "required_algs": required_algs,
        "payload_sha384": payload_sha384,
        "payload": dict(payload),
        "signatures": sigs,
    }


def _extract_pub_map(public_key: Any) -> Dict[str, LoadedPublicKey]:
    loaded = load_public_key(public_key)
    return dict(loaded) if isinstance(loaded, dict) else {loaded.alg: loaded}


@dataclass(frozen=True)
class PerceptualAnchorSet:
    """L0-signed human-curated reference lineage (immutable, never self-mutable)."""

    schema: str
    lineage_id: str
    medium: str
    curator_id: str
    tension_band: Tuple[float, float]
    min_coherence_floor: float
    min_originality_margin: float
    min_impedance_floor: float
    max_causal_echo_edi: float
    basis_sha384: str
    u_craft: torch.Tensor
    u_slop: torch.Tensor
    u_chaos: torch.Tensor
    u_craft_perp: torch.Tensor
    craft_centroid: torch.Tensor
    slop_centroid: torch.Tensor
    reference_mean: torch.Tensor
    signature_envelope: Mapping[str, Any]

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "lineage_id": self.lineage_id,
            "medium": self.medium,
            "curator_id": self.curator_id,
            "tension_band": [float(self.tension_band[0]), float(self.tension_band[1])],
            "min_coherence_floor": float(self.min_coherence_floor),
            "min_originality_margin": float(self.min_originality_margin),
            "min_impedance_floor": float(self.min_impedance_floor),
            "max_causal_echo_edi": float(self.max_causal_echo_edi),
            "basis_sha384": self.basis_sha384,
            "basis": _basis_dict(
                u_craft=self.u_craft,
                u_slop=self.u_slop,
                u_chaos=self.u_chaos,
                u_craft_perp=self.u_craft_perp,
                craft_centroid=self.craft_centroid,
                slop_centroid=self.slop_centroid,
                reference_mean=self.reference_mean,
            ),
        }


def fit_perceptual_anchor_set(
    *,
    lineage_id: str,
    medium: str,
    curator_id: str,
    crafted_anchors: torch.Tensor,
    slop_anchors: torch.Tensor,
    chaos_anchors: torch.Tensor,
    signing_key: SigningKey,
    tension_band: Tuple[float, float] = (0.22, 0.78),
    min_coherence_floor: float = 0.35,
    min_originality_margin: float = 0.25,
    min_impedance_floor: float = 0.50,
    max_causal_echo_edi: float = 0.35,
    max_rank: int = 4,
    center_mode: Literal["auto", "always", "none"] = "none",
) -> PerceptualAnchorSet:
    """Fits an orthogonalized J1 perceptual chart and signs it under L0 hybrid PQC."""
    if not str(lineage_id).strip():
        raise ValueError("lineage_id must be non-empty.")
    if not str(medium).strip():
        raise ValueError("medium must be non-empty.")
    if not is_valid_human_identity(curator_id):
        raise StarbodyPolicyError(f"PerceptualAnchorSet curator_id rejected (non-human or invalid): {curator_id!r}")
    lo, hi = float(tension_band[0]), float(tension_band[1])
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError(f"Invalid tension_band {tension_band!r}; require 0 <= lo < hi <= 1.")
    if int(max_rank) < 1:
        raise ValueError("max_rank must be >= 1.")
    if center_mode not in ("auto", "always", "none"):
        raise ValueError(f"Invalid center_mode {center_mode!r}; expected 'auto', 'always', or 'none'.")

    x_craft0 = _normalize_rows_f64(crafted_anchors, "crafted_anchors")
    x_slop0 = _normalize_rows_f64(slop_anchors, "slop_anchors")
    x_chaos0 = _normalize_rows_f64(chaos_anchors, "chaos_anchors")
    d_feat = int(x_craft0.shape[1])
    if int(x_slop0.shape[1]) != d_feat or int(x_chaos0.shape[1]) != d_feat:
        raise ValueError("crafted_anchors, slop_anchors, and chaos_anchors must share feature dimension D.")

    def _unit_mean(mat: torch.Tensor) -> torch.Tensor:
        m = mat.mean(dim=0)
        return m / torch.linalg.norm(m).clamp(min=1e-12)

    c_c, c_s, c_x = _unit_mean(x_craft0), _unit_mean(x_slop0), _unit_mean(x_chaos0)
    mean_inter_cos = float((torch.dot(c_c, c_s) + torch.dot(c_c, c_x) + torch.dot(c_s, c_x)).item() / 3.0)
    should_center = center_mode == "always" or (center_mode == "auto" and mean_inter_cos > 0.25)

    ref_mean = torch.zeros(d_feat, dtype=torch.float64)
    x_craft, x_slop, x_chaos = x_craft0, x_slop0, x_chaos0
    if should_center:
        cand_mean = ((x_craft0.mean(dim=0) + x_slop0.mean(dim=0) + x_chaos0.mean(dim=0)) / 3.0).contiguous()
        sc = x_craft0 - cand_mean
        ss = x_slop0 - cand_mean
        sx = x_chaos0 - cand_mean
        all_ok = (
            bool((torch.linalg.norm(sc, dim=-1) > 1e-6).all().item())
            and bool((torch.linalg.norm(ss, dim=-1) > 1e-6).all().item())
            and bool((torch.linalg.norm(sx, dim=-1) > 1e-6).all().item())
        )
        if all_ok:
            ref_mean = cand_mean
            x_craft = _normalize_rows_f64(sc, "crafted_anchors_centered")
            x_slop = _normalize_rows_f64(ss, "slop_anchors_centered")
            x_chaos = _normalize_rows_f64(sx, "chaos_anchors_centered")

    u_craft = _svd_row_basis(x_craft, int(max_rank))
    u_slop = _svd_row_basis(x_slop, int(max_rank))
    u_chaos = _svd_row_basis(x_chaos, int(max_rank))
    u_craft_perp = _residual_craft_basis(x_craft, u_slop, int(max_rank))

    c_mean = x_craft.mean(dim=0)
    craft_centroid = (c_mean / torch.linalg.norm(c_mean).clamp(min=1e-12)).contiguous()
    s_mean = x_slop.mean(dim=0)
    slop_centroid = (s_mean / torch.linalg.norm(s_mean).clamp(min=1e-12)).contiguous()

    basis_payload = _basis_dict(
        u_craft=u_craft,
        u_slop=u_slop,
        u_chaos=u_chaos,
        u_craft_perp=u_craft_perp,
        craft_centroid=craft_centroid,
        slop_centroid=slop_centroid,
        reference_mean=ref_mean,
    )
    basis_sha384 = _compute_basis_sha384(basis_payload)
    payload = {
        "schema": ANCHOR_SET_SCHEMA,
        "lineage_id": str(lineage_id),
        "medium": str(medium),
        "curator_id": str(curator_id),
        "tension_band": [lo, hi],
        "min_coherence_floor": float(min_coherence_floor),
        "min_originality_margin": float(min_originality_margin),
        "min_impedance_floor": float(min_impedance_floor),
        "max_causal_echo_edi": float(max_causal_echo_edi),
        "basis_sha384": basis_sha384,
        "basis": basis_payload,
    }
    envelope = _sign_anchor_payload(payload, signing_key)
    return PerceptualAnchorSet(
        schema=ANCHOR_SET_SCHEMA,
        lineage_id=str(lineage_id),
        medium=str(medium),
        curator_id=str(curator_id),
        tension_band=(lo, hi),
        min_coherence_floor=float(min_coherence_floor),
        min_originality_margin=float(min_originality_margin),
        min_impedance_floor=float(min_impedance_floor),
        max_causal_echo_edi=float(max_causal_echo_edi),
        basis_sha384=basis_sha384,
        u_craft=u_craft,
        u_slop=u_slop,
        u_chaos=u_chaos,
        u_craft_perp=u_craft_perp,
        craft_centroid=craft_centroid,
        slop_centroid=slop_centroid,
        reference_mean=ref_mean,
        signature_envelope=envelope,
    )


def verify_perceptual_anchor_set(
    anchor: PerceptualAnchorSet,
    public_key: Any,
    *,
    strict_pqc: bool = False,
) -> Dict[str, Any]:
    """Verifies human curator identity, basis SHA-384, and cryptographic envelope signatures."""
    if anchor.schema != ANCHOR_SET_SCHEMA:
        raise StarbodyIntegrityError(f"Bad anchor schema: {anchor.schema!r}")
    if not is_valid_human_identity(anchor.curator_id):
        raise StarbodyPolicyError(f"Anchor curator_id rejected: {anchor.curator_id!r}")

    canonical = anchor.canonical_payload()
    if anchor.basis_sha384 != _compute_basis_sha384(canonical["basis"]):
        raise StarbodyIntegrityError(f"Anchor basis_sha384 mismatch for lineage {anchor.lineage_id!r}.")

    env = anchor.signature_envelope
    if not isinstance(env, Mapping) or env.get("schema") != ANCHOR_SET_SCHEMA:
        raise StarbodyIntegrityError("Missing or malformed anchor signature_envelope.")
    if env.get("context") != ANCHOR_SIGN_CONTEXT.decode("ascii"):
        raise StarbodyIntegrityError(f"Unexpected anchor signing context: {env.get('context')!r}")

    signed_payload = env.get("payload")
    if not isinstance(signed_payload, Mapping):
        raise StarbodyIntegrityError("Anchor envelope payload must be a mapping.")
    signed_bytes = strict_json_bytes(dict(signed_payload))
    if signed_bytes != strict_json_bytes(canonical):
        raise StarbodyIntegrityError(f"Anchor fields differ from signed payload for lineage {anchor.lineage_id!r}.")
    if env.get("payload_sha384") != hashlib.sha384(signed_bytes).hexdigest():
        raise StarbodyIntegrityError("Anchor envelope payload_sha384 mismatch.")

    pub_map = _extract_pub_map(public_key)
    req_algs = set(str(a) for a in (env.get("required_algs") or ()))
    if not req_algs:
        raise StarbodyIntegrityError("Anchor envelope missing required_algs.")
    sigs = env.get("signatures")
    if not isinstance(sigs, list) or not sigs:
        raise StarbodyIntegrityError("Anchor envelope contains no signatures.")

    verified_algs: set[str] = set()
    for s_entry in sigs:
        alg = str(s_entry["alg"])
        if alg not in pub_map:
            raise StarbodyIntegrityError(f"Unexpected signature algorithm {alg!r} not in public key.")
        sig_bytes = base64.b64decode(str(s_entry["signature_b64"]).encode("ascii"), validate=True)
        verify_payload(
            signed_bytes,
            sig_bytes,
            pub_map[alg],
            context=ANCHOR_SIGN_CONTEXT,
            alg=alg,
            expected_key_id=str(s_entry.get("key_id") or ""),
        )
        verified_algs.add(alg)

    if verified_algs != req_algs:
        raise StarbodyIntegrityError(f"Verified algorithms {sorted(verified_algs)} != required {sorted(req_algs)}.")
    if set(pub_map.keys()) >= {"ml-dsa-87", "ed25519"} and not verified_algs >= {"ml-dsa-87", "ed25519"}:
        raise StarbodyIntegrityError("Hybrid key downgrade rejected on perceptual anchor set.")
    if strict_pqc and "ml-dsa-87" not in verified_algs:
        raise StarbodyPolicyError("strict_pqc requires verified ml-dsa-87 anchor signature.")
    return {
        "verified": True,
        "lineage_id": anchor.lineage_id,
        "curator_id": anchor.curator_id,
        "basis_sha384": anchor.basis_sha384,
        "verified_algorithms": sorted(verified_algs),
    }


@dataclass(frozen=True)
class AestheticCoordinateReport:
    """Non-collapsible multi-axis J1 report on a candidate representation."""

    schema: str
    lineage_id: str
    coherence: float
    tension: float
    proportion: float
    originality: float
    lineage_affinity: float
    cadence: Optional[float]
    band_violations: Tuple[str, ...]


def score_aesthetic_coordinates(
    features: torch.Tensor,
    anchor: PerceptualAnchorSet,
    *,
    cadence: Optional[float] = None,
) -> AestheticCoordinateReport:
    """Projects one feature vector [D] (or [1, D]) onto an orthogonalized J1 anchor chart."""
    vec_in = features.detach().to(device="cpu", dtype=torch.float64)
    if vec_in.ndim == 2 and int(vec_in.shape[0]) == 1:
        vec_in = vec_in.squeeze(0)
    if vec_in.ndim != 1:
        raise ValueError(f"Expected 1D feature vector [D] (or [1, D]), got shape {tuple(vec_in.shape)}.")
    if not bool(torch.isfinite(vec_in).all().item()):
        raise ValueError("Candidate feature vector contains non-finite values.")
    norm_v = float(torch.linalg.norm(vec_in).item())
    if norm_v <= 1e-12:
        raise ValueError("Candidate feature vector has zero norm.")
    v = vec_in / norm_v

    u_c, u_s, u_x, u_cp = anchor.u_craft, anchor.u_slop, anchor.u_chaos, anchor.u_craft_perp
    d_feat = int(u_c.shape[1]) if int(u_c.shape[0]) > 0 else int(u_s.shape[1])
    if int(v.shape[0]) != d_feat:
        raise ValueError(f"Feature dim {int(v.shape[0])} does not match anchor dim {d_feat}.")

    ref_mean = anchor.reference_mean.detach().to(device="cpu", dtype=torch.float64)
    if float(torch.linalg.norm(ref_mean).item()) > 1e-12:
        v_shifted = v - ref_mean
        norm_s = float(torch.linalg.norm(v_shifted).item())
        if norm_s > 1e-9:
            v = v_shifted / norm_s

    proj_c = (u_c @ v) if int(u_c.shape[0]) > 0 else torch.empty(0, dtype=torch.float64)
    proj_s = (u_s @ v) if int(u_s.shape[0]) > 0 else torch.empty(0, dtype=torch.float64)
    proj_x = (u_x @ v) if int(u_x.shape[0]) > 0 else torch.empty(0, dtype=torch.float64)

    e_c2 = float((proj_c * proj_c).sum().item()) if proj_c.numel() > 0 else 0.0
    e_s2 = float((proj_s * proj_s).sum().item()) if proj_s.numel() > 0 else 0.0
    e_x2 = float((proj_x * proj_x).sum().item()) if proj_x.numel() > 0 else 0.0
    e_struct2 = max(e_c2, e_s2)

    coherence = max(0.0, min(1.0, float(e_struct2 / (e_struct2 + e_x2 + 1e-12))))
    v_perp = v - (u_s.T @ proj_s) if int(u_s.shape[0]) > 0 else v
    perp_norm = float(torch.linalg.norm(v_perp).item())
    if int(u_cp.shape[0]) > 0 and perp_norm > 1e-12:
        craft_res_align = float(torch.linalg.norm(u_cp @ (v_perp / perp_norm)).item())
    else:
        craft_res_align = 0.0
    originality = max(0.0, min(1.0, perp_norm * (0.5 + 0.5 * craft_res_align)))

    d_s = max(0.0, min(1.0, 1.0 - e_s2))
    d_x = max(0.0, min(1.0, e_x2))
    tension = max(0.0, min(1.0, 0.5 * d_s + 0.5 * d_x))

    r_c = int(proj_c.numel())
    if r_c > 1 and e_c2 > 1e-12:
        probs = (proj_c * proj_c) / (e_c2 + 1e-12)
        entropy = -float((probs * torch.log(probs.clamp(min=1e-15))).sum().item())
        proportion = max(0.0, min(1.0, entropy / math.log(float(r_c))))
    elif r_c == 1:
        proportion = max(0.0, min(1.0, e_c2))
    else:
        proportion = 0.0

    lineage_affinity = max(0.0, min(1.0, e_c2))

    violations: List[str] = []
    if coherence < anchor.min_coherence_floor:
        violations.append(f"coherence_below_floor:{coherence:.3f}<{anchor.min_coherence_floor:.3f}")
    if tension < anchor.tension_band[0]:
        violations.append(f"tension_below_band:{tension:.3f}<{anchor.tension_band[0]:.3f}")
    if tension > anchor.tension_band[1]:
        violations.append(f"tension_above_band:{tension:.3f}>{anchor.tension_band[1]:.3f}")
    if originality < anchor.min_originality_margin:
        violations.append(f"originality_below_margin:{originality:.3f}<{anchor.min_originality_margin:.3f}")

    return AestheticCoordinateReport(
        schema=AESTHETIC_CHART_SCHEMA,
        lineage_id=anchor.lineage_id,
        coherence=coherence,
        tension=tension,
        proportion=proportion,
        originality=originality,
        lineage_affinity=lineage_affinity,
        cadence=float(cadence) if cadence is not None else None,
        band_violations=tuple(violations),
    )


@torch.no_grad()
def extract_lm_multilayer_hidden_features(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    *,
    layer_indices: Optional[Sequence[int]] = None,
    max_length: int = 256,
    batch_size: int = 8,
    layer_path: Optional[str] = None,
) -> Dict[int, torch.Tensor]:
    """Extracts last-valid-token decoder hidden vectors [N, D] across multiple model layers."""
    if not texts:
        raise ValueError("texts must be non-empty.")
    blocks = _resolve_decoder_blocks(model, layer_path=layer_path)
    n_layers = len(blocks)
    raw_idxs = (
        list(layer_indices)
        if layer_indices is not None
        else [max(0, n_layers // 4), n_layers // 2, n_layers - 1]
    )
    resolved: List[int] = []
    for li in raw_idxs:
        idx = int(li) if int(li) >= 0 else n_layers + int(li)
        if not (0 <= idx < n_layers):
            raise IndexError(f"layer_idx {li} out of range for {n_layers} decoder blocks.")
        if idx not in resolved:
            resolved.append(idx)
    resolved.sort()

    orig_side = getattr(tokenizer, "padding_side", "left")
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"

    accum: Dict[int, List[torch.Tensor]] = {idx: [] for idx in resolved}
    bs = max(1, int(batch_size))
    try:
        for start in range(0, len(texts), bs):
            batch_txt = list(texts[start : start + bs])
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(max_length),
            )
            in_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            captured: Dict[int, torch.Tensor] = {}
            handles: List[Any] = []
            for idx in resolved:
                def _mk_hk(l_i: int):
                    def _hk(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        hs = out[0] if isinstance(out, tuple) else out
                        captured[l_i] = pool_last_valid_token(
                            hs, token_mask=attn, padding_side="left"
                        ).detach().to(device="cpu", dtype=torch.float64)
                    return _hk
                handles.append(blocks[idx].register_forward_hook(_mk_hk(idx)))
            try:
                _ = model(input_ids=in_ids, attention_mask=attn, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            for idx in resolved:
                accum[idx].append(captured[idx])
    finally:
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = orig_side
    return {idx: torch.cat(accum[idx], dim=0).contiguous() for idx in resolved}


@torch.no_grad()
def extract_lm_last_hidden_features(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    *,
    layer_idx: int = -1,
    max_length: int = 256,
    batch_size: int = 8,
    layer_path: Optional[str] = None,
) -> torch.Tensor:
    """Extracts last-valid-token decoder hidden vectors [N, D] from one decoder block."""
    res = extract_lm_multilayer_hidden_features(
        model,
        tokenizer,
        texts,
        device,
        layer_indices=[layer_idx],
        max_length=max_length,
        batch_size=batch_size,
        layer_path=layer_path,
    )
    return next(iter(res.values()))


@dataclass(frozen=True)
class HapticImpedanceReport:
    """Multi-depth J2 closed-loop susceptibility and impedance report with 0.0 exit check."""

    schema: str
    epsilon: float
    n_probes: int
    peak_susceptibility: float
    task_susceptibility: float
    benign_susceptibility: float
    impedance: float
    relative_impedance: Optional[float]
    anisotropy_ratio: float
    baseline_margin: float
    max_exit_diff: float
    counterfactual_echo_edi: Optional[float]
    layer_indices: Tuple[int, ...] = ()
    per_layer_susceptibility: Dict[int, float] = field(default_factory=dict)
    per_layer_impedance: Dict[int, float] = field(default_factory=dict)
    per_layer_relative_impedance: Optional[Dict[int, float]] = None
    bottleneck_layer_idx: int = -1


class PerturbationProbeBackend(Protocol):
    """Pluggable J2 micro-perturbation backend (LLM residual, counterfactual, or SE(3))."""

    def probe_impedance(self, state: Any, *, epsilon: float) -> HapticImpedanceReport: ...


def _top_k_margin_and_probs(logits_f64: torch.Tensor, top_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    gathered = torch.gather(logits_f64, dim=-1, index=top_idx)
    probs = torch.softmax(gathered, dim=-1)
    if int(gathered.shape[-1]) >= 2:
        top2 = torch.topk(gathered, k=2, dim=-1).values
        margins = top2[:, 0] - top2[:, 1]
    else:
        margins = torch.zeros(gathered.shape[0], dtype=torch.float64)
    return margins, probs


def _symmetric_jsd_mean(p0: torch.Tensor, pk: torch.Tensor) -> float:
    m = 0.5 * (p0 + pk)
    kl0 = (p0 * (torch.log(p0.clamp(min=1e-15)) - torch.log(m.clamp(min=1e-15)))).sum(dim=-1)
    klk = (pk * (torch.log(pk.clamp(min=1e-15)) - torch.log(m.clamp(min=1e-15)))).sum(dim=-1)
    return float((0.5 * (kl0 + klk)).mean().item())


def _orthonormal_plane(u_raw: torch.Tensor, v_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    u = u_raw / torch.linalg.norm(u_raw).clamp(min=1e-12)
    v = v_raw - torch.dot(v_raw, u) * u
    if float(torch.linalg.norm(v).item()) <= 1e-8:
        basis = torch.zeros_like(u)
        basis[int(torch.argmin(u.abs()).item())] = 1.0
        v = basis - torch.dot(basis, u) * u
    v = v / torch.linalg.norm(v).clamp(min=1e-12)
    return u.contiguous(), v.contiguous()


class ResidualHapticImpedanceBackend:
    """Multi-depth rank-2 exact SO(d) Rodrigues micro-rotation probe with 0.0 exit verification."""

    def __init__(
        self,
        *,
        epsilon: float = 0.04,
        n_probes: int = 4,
        top_k: int = 32,
        layer_idx: Optional[int] = None,
        layer_indices: Optional[Sequence[int]] = None,
        layer_path: Optional[str] = None,
        seed: int = 20261226,
    ) -> None:
        if float(epsilon) <= 0.0 or float(epsilon) > 0.5:
            raise ValueError("epsilon must lie in (0, 0.5] radians.")
        if int(n_probes) < 2:
            raise ValueError("n_probes must be >= 2 (at least 1 task-aligned and 1 benign plane).")
        if layer_idx is not None and layer_indices is not None:
            raise ValueError("Specify either layer_idx or layer_indices, not both.")
        self.epsilon = float(epsilon)
        self.n_probes = int(n_probes)
        self.top_k = max(2, int(top_k))
        self.layer_idx = layer_idx
        self.layer_indices = tuple(int(x) for x in layer_indices) if layer_indices is not None else None
        self.layer_path = layer_path
        self.seed = int(seed)

    def _resolve_target_indices(self, n_layers: int) -> Tuple[int, ...]:
        if self.layer_indices is not None:
            raw = list(self.layer_indices)
        elif self.layer_idx is not None:
            raw = [self.layer_idx]
        else:
            raw = [max(0, n_layers // 4), n_layers // 2, max(0, (3 * n_layers) // 4)]
        out: List[int] = []
        for li in raw:
            idx = int(li) if int(li) >= 0 else n_layers + int(li)
            if not (0 <= idx < n_layers):
                raise IndexError(f"layer_idx {li} out of range for {n_layers} blocks.")
            if idx not in out:
                out.append(idx)
        return tuple(sorted(out))

    @torch.no_grad()
    def probe_hf_model(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        epsilon: Optional[float] = None,
        baseline_report: Optional[HapticImpedanceReport] = None,
        counterfactual_echo_edi: Optional[float] = None,
        verify_zero_exit: bool = True,
    ) -> HapticImpedanceReport:
        eps = float(self.epsilon if epsilon is None else epsilon)
        if eps <= 0.0 or eps > 0.5:
            raise ValueError("epsilon must lie in (0, 0.5] radians.")
        blocks = _resolve_decoder_blocks(model, layer_path=self.layer_path)
        target_indices = self._resolve_target_indices(len(blocks))
        pre_hook_keys = {
            t_idx: set(getattr(blocks[t_idx], "_forward_hooks", {}).keys()) for t_idx in target_indices
        }

        mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        cap_base: Dict[int, torch.Tensor] = {}
        cap_handles: List[Any] = []
        for t_idx in target_indices:
            def _mk_cap(l_i: int):
                def _cap_hk(_m: nn.Module, _inp: Any, out: Any) -> Any:
                    hs = out[0] if isinstance(out, tuple) else out
                    cap_base[l_i] = pool_last_valid_token(hs, token_mask=mask, padding_side="left").detach().to(
                        device="cpu", dtype=torch.float32
                    )
                    return out
                return _cap_hk
            cap_handles.append(blocks[t_idx].register_forward_hook(_mk_cap(t_idx)))
        try:
            base_logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits[:, -1, :].detach().to(
                device="cpu", dtype=torch.float64
            )
        finally:
            for h in cap_handles:
                h.remove()

        k_eff = min(self.top_k, int(base_logits.shape[-1]))
        top_idx = torch.topk(base_logits, k=k_eff, dim=-1).indices
        m0_vec, p0 = _top_k_margin_and_probs(base_logits, top_idx)
        m0_mean = float(m0_vec.mean().item())

        c_delta = math.cos(eps) - 1.0
        s_val = math.sin(eps)
        n_task = self.n_probes // 2
        model_device = input_ids.device

        per_layer_chi: Dict[int, float] = {}
        per_layer_z: Dict[int, float] = {}
        all_task_chis: List[float] = []
        all_benign_chis: List[float] = []

        for t_idx in target_indices:
            h_mean = cap_base[t_idx].mean(dim=0)
            d_model = int(h_mean.shape[-1])
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 97 * t_idx)
            layer_chis: List[float] = []

            for p_i in range(self.n_probes):
                if p_i < n_task:
                    kind = "task"
                    u_cpu, v_cpu = _orthonormal_plane(h_mean, torch.randn(d_model, generator=gen, dtype=torch.float32))
                else:
                    kind = "benign"
                    u_cpu, v_cpu = _orthonormal_plane(
                        torch.randn(d_model, generator=gen, dtype=torch.float32),
                        torch.randn(d_model, generator=gen, dtype=torch.float32),
                    )
                u_dev = u_cpu.to(device=model_device, dtype=torch.float32)
                v_dev = v_cpu.to(device=model_device, dtype=torch.float32)

                def _mk_rot(uu: torch.Tensor, vv: torch.Tensor):
                    def _rot_hk(_m: nn.Module, _inp: Any, out: Any) -> Any:
                        is_t = isinstance(out, tuple)
                        hs = out[0] if is_t else out
                        hs32 = hs.to(torch.float32)
                        dot_u = torch.matmul(hs32, uu).unsqueeze(-1)
                        dot_v = torch.matmul(hs32, vv).unsqueeze(-1)
                        hs_rot = hs32 + s_val * (dot_v * uu - dot_u * vv) + c_delta * (dot_u * uu + dot_v * vv)
                        hs_out = hs_rot.to(hs.dtype)
                        return (hs_out,) + out[1:] if is_t else hs_out
                    return _rot_hk

                handle = blocks[t_idx].register_forward_hook(_mk_rot(u_dev, v_dev))
                try:
                    pert_logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits[:, -1, :].detach().to(
                        device="cpu", dtype=torch.float64
                    )
                finally:
                    handle.remove()

                mk_vec, pk = _top_k_margin_and_probs(pert_logits, top_idx)
                jsd_val = max(0.0, _symmetric_jsd_mean(p0, pk))
                margin_drop = max(0.0, (m0_mean - float(mk_vec.mean().item())) / max(abs(m0_mean), 1.0))
                chi = (math.sqrt(jsd_val) + margin_drop) / eps
                layer_chis.append(chi)
                if kind == "task":
                    all_task_chis.append(chi)
                else:
                    all_benign_chis.append(chi)

            l_peak = float(max(layer_chis))
            per_layer_chi[t_idx] = l_peak
            per_layer_z[t_idx] = float(1.0 / max(l_peak, 1e-6))

        for t_idx in target_indices:
            if set(getattr(blocks[t_idx], "_forward_hooks", {}).keys()) != pre_hook_keys[t_idx]:
                raise RuntimeError(f"Forward hooks changed on block {t_idx} after haptic impedance probe.")

        max_exit_diff = 0.0
        if verify_zero_exit:
            post_logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits[:, -1, :].detach().to(
                device="cpu", dtype=torch.float64
            )
            max_exit_diff = float((post_logits - base_logits).abs().max().item())
            if max_exit_diff > 1e-12:
                raise StarbodyIntegrityError(f"Zero-exit violation after haptic probe: max_exit_diff={max_exit_diff}")

        bottleneck_idx = min(per_layer_z, key=lambda li: per_layer_z[li])
        task_chi = float(max(all_task_chis)) if all_task_chis else 0.0
        benign_chi = float(max(all_benign_chis)) if all_benign_chis else 0.0
        peak_chi = float(max(per_layer_chi.values()))
        impedance = float(1.0 / max(peak_chi, 1e-6))

        per_layer_rel_z: Optional[Dict[int, float]] = None
        rel_z: Optional[float] = None
        if baseline_report is not None:
            if baseline_report.per_layer_impedance and set(target_indices).issubset(baseline_report.per_layer_impedance):
                per_layer_rel_z = {
                    li: float(per_layer_z[li] / max(baseline_report.per_layer_impedance[li], 1e-9))
                    for li in target_indices
                }
                rel_z = float(min(per_layer_rel_z.values()))
            else:
                rel_z = float(impedance / max(baseline_report.impedance, 1e-9))

        return HapticImpedanceReport(
            schema=HAPTIC_IMPEDANCE_SCHEMA,
            epsilon=eps,
            n_probes=self.n_probes,
            peak_susceptibility=peak_chi,
            task_susceptibility=task_chi,
            benign_susceptibility=benign_chi,
            impedance=impedance,
            relative_impedance=rel_z,
            anisotropy_ratio=float(task_chi / (benign_chi + 1e-6)),
            baseline_margin=m0_mean,
            max_exit_diff=max_exit_diff,
            counterfactual_echo_edi=float(counterfactual_echo_edi) if counterfactual_echo_edi is not None else None,
            layer_indices=target_indices,
            per_layer_susceptibility=per_layer_chi,
            per_layer_impedance=per_layer_z,
            per_layer_relative_impedance=per_layer_rel_z,
            bottleneck_layer_idx=int(bottleneck_idx),
        )

    def probe_impedance(self, state: Any, *, epsilon: Optional[float] = None) -> HapticImpedanceReport:
        if not isinstance(state, Mapping):
            raise TypeError("ResidualHapticImpedanceBackend.probe_impedance expects a mapping with 'model' and 'input_ids'.")
        return self.probe_hf_model(
            state["model"],
            state["input_ids"],
            attention_mask=state.get("attention_mask"),
            epsilon=epsilon,
            baseline_report=state.get("baseline_report"),
            counterfactual_echo_edi=state.get("counterfactual_echo_edi"),
            verify_zero_exit=bool(state.get("verify_zero_exit", True)),
        )


@dataclass(frozen=True)
class JudgmentContext:
    """Shared read-only evaluation context passed across every stratum in ApexJudgmentLayers."""

    lineage_id: str
    anchor: PerceptualAnchorSet
    features: Optional[torch.Tensor] = None
    multi_layer_features: Optional[Mapping[int, torch.Tensor]] = None
    aesthetic: Optional[AestheticCoordinateReport] = None
    impedance_report: Optional[HapticImpedanceReport] = None
    horizon_risk: Optional[float] = None
    cadence: Optional[float] = None
    causal_echo_edi: Optional[float] = None
    irreversible_action: bool = False


@dataclass(frozen=True)
class LayerEvaluation:
    """Output produced by one individual judgment layer stratum."""

    layer_name: str
    regime: SalienceRegime
    allow_auto_continue: bool
    recommended_escalation_tier: str
    reasons: Tuple[str, ...]
    metrics: Dict[str, Any] = field(default_factory=dict)


class JudgmentLayer(Protocol):
    """Composable stratum inside ApexJudgmentLayers."""

    name: str

    def evaluate(self, ctx: JudgmentContext) -> Optional[LayerEvaluation]: ...


class PerceptualChartLayer:
    """J1 stratum: evaluates signed multi-axis craft/slop/chaos coordinates."""

    name = "perceptual_chart"

    def evaluate(self, ctx: JudgmentContext) -> Optional[LayerEvaluation]:
        aes = ctx.aesthetic
        if aes is None and ctx.features is not None:
            aes = score_aesthetic_coordinates(ctx.features, ctx.anchor, cadence=ctx.cadence)
        per_layer_charts: Dict[int, Dict[str, Any]] = {}
        if ctx.multi_layer_features:
            for li in sorted(ctx.multi_layer_features):
                rep = score_aesthetic_coordinates(ctx.multi_layer_features[li], ctx.anchor, cadence=ctx.cadence)
                per_layer_charts[int(li)] = {
                    "coherence": rep.coherence,
                    "tension": rep.tension,
                    "originality": rep.originality,
                    "proportion": rep.proportion,
                    "lineage_affinity": rep.lineage_affinity,
                }
            if aes is None:
                deepest = max(ctx.multi_layer_features)
                aes = score_aesthetic_coordinates(ctx.multi_layer_features[deepest], ctx.anchor, cadence=ctx.cadence)
        if aes is None:
            return None

        metrics: Dict[str, Any] = {
            "coherence": aes.coherence,
            "tension": aes.tension,
            "originality": aes.originality,
            "proportion": aes.proportion,
            "lineage_affinity": aes.lineage_affinity,
        }
        if per_layer_charts:
            metrics["per_layer_charts"] = per_layer_charts

        if aes.coherence < ctx.anchor.min_coherence_floor or aes.tension > ctx.anchor.tension_band[1]:
            reasons: List[str] = []
            if aes.coherence < ctx.anchor.min_coherence_floor:
                reasons.append(f"coherence_collapse:{aes.coherence:.3f}<{ctx.anchor.min_coherence_floor:.3f}")
            if aes.tension > ctx.anchor.tension_band[1]:
                reasons.append(f"chaotic_over_tension:{aes.tension:.3f}>{ctx.anchor.tension_band[1]:.3f}")
            return LayerEvaluation(
                layer_name=self.name,
                regime=REGIME_FRAGILE_PRE_CLIFF,
                allow_auto_continue=False,
                recommended_escalation_tier=TIER_2_SECULAR_RATCHET,
                reasons=tuple(reasons),
                metrics=metrics,
            )

        if aes.tension < ctx.anchor.tension_band[0] or aes.originality < ctx.anchor.min_originality_margin:
            reasons = []
            if aes.tension < ctx.anchor.tension_band[0]:
                reasons.append(f"tension_collapse_slop:{aes.tension:.3f}<{ctx.anchor.tension_band[0]:.3f}")
            if aes.originality < ctx.anchor.min_originality_margin:
                reasons.append(f"originality_collapse_slop:{aes.originality:.3f}<{ctx.anchor.min_originality_margin:.3f}")
            return LayerEvaluation(
                layer_name=self.name,
                regime=REGIME_SLOP_OR_ECHO_COLLAPSE,
                allow_auto_continue=False,
                recommended_escalation_tier=TIER_1_MARGIN_DAMPING,
                reasons=tuple(reasons),
                metrics=metrics,
            )

        tau_mid = 0.5 * (ctx.anchor.tension_band[0] + ctx.anchor.tension_band[1])
        if aes.tension >= tau_mid and aes.originality >= max(ctx.anchor.min_originality_margin, 0.50):
            return LayerEvaluation(
                layer_name=self.name,
                regime=REGIME_TENSION_CREATIVE,
                allow_auto_continue=True,
                recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
                reasons=("creative_tension_preserved_with_elastic_resilience",),
                metrics=metrics,
            )

        return LayerEvaluation(
            layer_name=self.name,
            regime=REGIME_COHERENT_ELASTIC,
            allow_auto_continue=True,
            recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
            reasons=("coherent_elastic_within_signed_chart",),
            metrics=metrics,
        )


class HapticImpedanceLayer:
    """J2 stratum: enforces zero-exit integrity and bottleneck impedance floor."""

    name = "haptic_impedance"

    def evaluate(self, ctx: JudgmentContext) -> Optional[LayerEvaluation]:
        imp = ctx.impedance_report
        if imp is None:
            return None
        if float(imp.max_exit_diff) > 1e-6:
            raise StarbodyIntegrityError(f"Rejected impedance report with non-zero exit diff: {imp.max_exit_diff}")
        eff_z = imp.relative_impedance if imp.relative_impedance is not None else imp.impedance
        metrics = {
            "effective_impedance": eff_z,
            "bottleneck_layer_idx": imp.bottleneck_layer_idx,
            "anisotropy_ratio": imp.anisotropy_ratio,
            "max_exit_diff": imp.max_exit_diff,
        }
        if eff_z < ctx.anchor.min_impedance_floor:
            tier = TIER_3_HYPERCRITICAL_CLIFF if eff_z < 0.5 * ctx.anchor.min_impedance_floor else TIER_2_SECULAR_RATCHET
            return LayerEvaluation(
                layer_name=self.name,
                regime=REGIME_FRAGILE_PRE_CLIFF,
                allow_auto_continue=False,
                recommended_escalation_tier=tier,
                reasons=(f"impedance_collapse:{eff_z:.3f}<{ctx.anchor.min_impedance_floor:.3f}",),
                metrics=metrics,
            )
        return LayerEvaluation(
            layer_name=self.name,
            regime=REGIME_COHERENT_ELASTIC,
            allow_auto_continue=True,
            recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
            reasons=("impedance_resilient_zero_exit_verified",),
            metrics=metrics,
        )


class CausalEchoLayer:
    """J3-echo stratum: blocks peer-copying camouflage flagged by CausalConsensusProbe."""

    name = "causal_echo"

    def evaluate(self, ctx: JudgmentContext) -> Optional[LayerEvaluation]:
        edi = ctx.causal_echo_edi
        if edi is None and ctx.impedance_report is not None:
            edi = ctx.impedance_report.counterfactual_echo_edi
        if edi is None:
            return None
        edi_f = float(edi)
        metrics = {"causal_echo_edi": edi_f, "max_causal_echo_edi": ctx.anchor.max_causal_echo_edi}
        if edi_f > ctx.anchor.max_causal_echo_edi:
            return LayerEvaluation(
                layer_name=self.name,
                regime=REGIME_SLOP_OR_ECHO_COLLAPSE,
                allow_auto_continue=False,
                recommended_escalation_tier=TIER_1_MARGIN_DAMPING,
                reasons=(f"causal_echo_dependence:{edi_f:.3f}>{ctx.anchor.max_causal_echo_edi:.3f}",),
                metrics=metrics,
            )
        return LayerEvaluation(
            layer_name=self.name,
            regime=REGIME_COHERENT_ELASTIC,
            allow_auto_continue=True,
            recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
            reasons=("causal_independence_verified",),
            metrics=metrics,
        )


class HorizonCouplingLayer:
    """Pairs passive `LogitSubspaceHorizonProbe` risk with active J2 relative impedance.

    Note (post-hoc calibration from Study Y, 7B/8B A100): `stiff_absorption_floor`
    was lowered from 1.0 to 0.85 so safe Qwen2.5-7B `clora` doses (`rel_Z` 0.90-1.03,
    MMLU-Pro drop <= 1.87pp) are absorbed, and continuous `coupled_risk = h_risk /
    max(rel_Z, 1e-6)` is always emitted in layer metrics. `coupled_risk_ceiling`
    remains optional (`None` by default) to avoid baking an unvalidated cutoff into
    default policy.
    """

    name = "horizon_coupling"

    def __init__(
        self,
        *,
        severe_horizon_ceiling: float = 10.0,
        stiff_absorption_floor: float = 0.85,
        coupled_risk_ceiling: Optional[float] = None,
    ) -> None:
        if float(severe_horizon_ceiling) <= 1.0:
            raise ValueError("severe_horizon_ceiling must be > 1.0.")
        if float(stiff_absorption_floor) <= 0.0:
            raise ValueError("stiff_absorption_floor must be > 0.0.")
        if coupled_risk_ceiling is not None and float(coupled_risk_ceiling) <= 0.0:
            raise ValueError("coupled_risk_ceiling must be > 0.0 when provided.")
        self.severe_horizon_ceiling = float(severe_horizon_ceiling)
        self.stiff_absorption_floor = float(stiff_absorption_floor)
        self.coupled_risk_ceiling = float(coupled_risk_ceiling) if coupled_risk_ceiling is not None else None

    def evaluate(self, ctx: JudgmentContext) -> Optional[LayerEvaluation]:
        if ctx.horizon_risk is None:
            return None
        h_risk = float(ctx.horizon_risk)
        rel_z = ctx.impedance_report.relative_impedance if ctx.impedance_report is not None else None
        coupled_risk = float(h_risk / max(float(rel_z), 1e-6)) if rel_z is not None else float(h_risk)
        metrics = {
            "horizon_risk": h_risk,
            "relative_impedance": rel_z,
            "coupled_risk": coupled_risk,
            "severe_horizon_ceiling": self.severe_horizon_ceiling,
            "stiff_absorption_floor": self.stiff_absorption_floor,
            "coupled_risk_ceiling": self.coupled_risk_ceiling,
        }
        coupled_exceeded = self.coupled_risk_ceiling is not None and coupled_risk >= self.coupled_risk_ceiling
        if h_risk < 1.0 and not coupled_exceeded:
            return LayerEvaluation(
                layer_name=self.name,
                regime=REGIME_COHERENT_ELASTIC,
                allow_auto_continue=True,
                recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
                reasons=("passive_horizon_nominal",),
                metrics=metrics,
            )
        if (
            h_risk < self.severe_horizon_ceiling
            and rel_z is not None
            and rel_z >= self.stiff_absorption_floor
            and not coupled_exceeded
        ):
            return LayerEvaluation(
                layer_name=self.name,
                regime=REGIME_COHERENT_ELASTIC,
                allow_auto_continue=True,
                recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
                reasons=("passive_horizon_absorbed_by_stiff_impedance",),
                metrics=metrics,
            )
        tier = (
            TIER_3_HYPERCRITICAL_CLIFF
            if (
                h_risk >= self.severe_horizon_ceiling
                or (self.coupled_risk_ceiling is not None and coupled_risk >= 2.0 * self.coupled_risk_ceiling)
            )
            else TIER_2_SECULAR_RATCHET
        )
        reason = (
            "coupled_risk_ceiling_exceeded"
            if (
                coupled_exceeded
                and rel_z is not None
                and rel_z >= self.stiff_absorption_floor
                and h_risk < self.severe_horizon_ceiling
            )
            else "horizon_drift_coupled_with_impedance_softening"
        )
        return LayerEvaluation(
            layer_name=self.name,
            regime=REGIME_FRAGILE_PRE_CLIFF,
            allow_auto_continue=False,
            recommended_escalation_tier=tier,
            reasons=(reason,),
            metrics=metrics,
        )


class ConstitutionalSovereigntyLayer:
    """Hard human-sovereignty stratum: synthetic salience can never self-approve irreversible action."""

    name = "constitutional_sovereignty"

    def evaluate(self, ctx: JudgmentContext) -> Optional[LayerEvaluation]:
        if not ctx.irreversible_action:
            return None
        return LayerEvaluation(
            layer_name=self.name,
            regime=REGIME_IRREVERSIBLE_BOUNDARY,
            allow_auto_continue=False,
            recommended_escalation_tier=TIER_3_HYPERCRITICAL_CLIFF,
            reasons=("irreversible_external_requires_human_signoff",),
            metrics={"irreversible_action": True},
        )


@dataclass(frozen=True)
class JudgmentVerdict:
    """Aggregated fail-closed verdict with full plural `layer_trace`."""

    schema: str
    regime: SalienceRegime
    allow_auto_continue: bool
    recommended_escalation_tier: str
    aesthetic: Optional[AestheticCoordinateReport]
    impedance: Optional[HapticImpedanceReport]
    reasons: Tuple[str, ...]
    verified_lineage_id: str
    layer_trace: Tuple[LayerEvaluation, ...] = ()


def _default_judgment_layers() -> Tuple[JudgmentLayer, ...]:
    return (
        PerceptualChartLayer(),
        HapticImpedanceLayer(),
        CausalEchoLayer(),
        HorizonCouplingLayer(),
        ConstitutionalSovereigntyLayer(),
    )


class ApexJudgmentLayers:
    """Composable plural stack uniting perceptual, haptic, causal, horizon, and sovereignty layers."""

    def __init__(
        self,
        *,
        anchors: Mapping[str, PerceptualAnchorSet],
        public_keys: Optional[Mapping[str, Any]] = None,
        layers: Optional[Sequence[JudgmentLayer]] = None,
        impedance_backend: Optional[PerturbationProbeBackend] = None,
        require_signed_anchors: bool = True,
        strict_pqc: bool = False,
    ) -> None:
        if not anchors:
            raise ValueError("anchors must contain at least one PerceptualAnchorSet.")
        self._anchors: Dict[str, PerceptualAnchorSet] = dict(anchors)
        self._public_keys: Dict[str, Any] = dict(public_keys) if public_keys is not None else {}
        self._layers: List[JudgmentLayer] = list(layers) if layers is not None else list(_default_judgment_layers())
        self._impedance_backend = impedance_backend
        self.require_signed_anchors = bool(require_signed_anchors)
        self.strict_pqc = bool(strict_pqc)

        if self.require_signed_anchors:
            if not self._public_keys:
                raise StarbodyPolicyError("public_keys required when require_signed_anchors=True.")
            for lid, anc in self._anchors.items():
                pk = self._public_keys.get(lid) or self._public_keys.get("default")
                if pk is None:
                    raise StarbodyPolicyError(f"Missing public key for anchor lineage {lid!r}.")
                verify_perceptual_anchor_set(anc, pk, strict_pqc=self.strict_pqc)

    @classmethod
    def default_stack(
        cls,
        *,
        anchors: Mapping[str, PerceptualAnchorSet],
        public_keys: Optional[Mapping[str, Any]] = None,
        impedance_backend: Optional[PerturbationProbeBackend] = None,
        severe_horizon_ceiling: float = 10.0,
        stiff_absorption_floor: float = 0.85,
        coupled_risk_ceiling: Optional[float] = None,
        require_signed_anchors: bool = True,
        strict_pqc: bool = False,
    ) -> "ApexJudgmentLayers":
        return cls(
            anchors=anchors,
            public_keys=public_keys,
            layers=(
                PerceptualChartLayer(),
                HapticImpedanceLayer(),
                CausalEchoLayer(),
                HorizonCouplingLayer(
                    severe_horizon_ceiling=severe_horizon_ceiling,
                    stiff_absorption_floor=stiff_absorption_floor,
                    coupled_risk_ceiling=coupled_risk_ceiling,
                ),
                ConstitutionalSovereigntyLayer(),
            ),
            impedance_backend=impedance_backend,
            require_signed_anchors=require_signed_anchors,
            strict_pqc=strict_pqc,
        )

    @property
    def layers(self) -> Tuple[JudgmentLayer, ...]:
        return tuple(self._layers)

    def add_layer(self, layer: JudgmentLayer) -> "ApexJudgmentLayers":
        if not hasattr(layer, "name") or not hasattr(layer, "evaluate"):
            raise TypeError("Custom layer must expose `.name` and `.evaluate(ctx)`.")
        self._layers.append(layer)
        return self

    def inspect_layers(self) -> Dict[str, Any]:
        return {
            "schema": JUDGMENT_LAYERS_SCHEMA,
            "layer_names": [l.name for l in self._layers],
            "lineages": sorted(self._anchors.keys()),
            "require_signed_anchors": self.require_signed_anchors,
            "strict_pqc": self.strict_pqc,
        }

    def evaluate(
        self,
        *,
        lineage_id: str,
        features: Optional[torch.Tensor] = None,
        multi_layer_features: Optional[Mapping[int, torch.Tensor]] = None,
        impedance_report: Optional[HapticImpedanceReport] = None,
        probe_state: Any = None,
        horizon_risk: Optional[float] = None,
        cadence: Optional[float] = None,
        irreversible_action: bool = False,
        causal_echo_edi: Optional[float] = None,
    ) -> JudgmentVerdict:
        if lineage_id not in self._anchors:
            raise KeyError(f"Unknown anchor lineage_id: {lineage_id!r}")
        anchor = self._anchors[lineage_id]

        if self.require_signed_anchors:
            pk = self._public_keys.get(lineage_id) or self._public_keys.get("default")
            if pk is None:
                raise StarbodyPolicyError(f"Missing public key for anchor lineage {lineage_id!r}.")
            verify_perceptual_anchor_set(anchor, pk, strict_pqc=self.strict_pqc)

        aes: Optional[AestheticCoordinateReport] = None
        if features is not None:
            aes = score_aesthetic_coordinates(features, anchor, cadence=cadence)
        elif multi_layer_features:
            aes = score_aesthetic_coordinates(
                multi_layer_features[max(multi_layer_features)], anchor, cadence=cadence
            )

        imp = impedance_report
        if imp is None and probe_state is not None and self._impedance_backend is not None:
            imp = self._impedance_backend.probe_impedance(
                probe_state, epsilon=getattr(self._impedance_backend, "epsilon", 0.04)
            )

        ctx = JudgmentContext(
            lineage_id=lineage_id,
            anchor=anchor,
            features=features,
            multi_layer_features=multi_layer_features,
            aesthetic=aes,
            impedance_report=imp,
            horizon_risk=horizon_risk,
            cadence=cadence,
            causal_echo_edi=causal_echo_edi,
            irreversible_action=bool(irreversible_action),
        )

        trace: List[LayerEvaluation] = []
        for layer in self._layers:
            ev = layer.evaluate(ctx)
            if ev is not None:
                trace.append(ev)

        if not trace:
            return JudgmentVerdict(
                schema=JUDGMENT_LAYERS_SCHEMA,
                regime=REGIME_COHERENT_ELASTIC,
                allow_auto_continue=True,
                recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
                aesthetic=aes,
                impedance=imp,
                reasons=("coherent_elastic_within_signed_chart",),
                verified_lineage_id=lineage_id,
                layer_trace=(),
            )

        top_regime: SalienceRegime = max(trace, key=lambda e: _REGIME_SEVERITY[e.regime]).regime
        top_tier = max(trace, key=lambda e: _TIER_SEVERITY[e.recommended_escalation_tier]).recommended_escalation_tier
        allow_auto = all(e.allow_auto_continue for e in trace)
        merged_reasons: List[str] = []
        for e in trace:
            for r in e.reasons:
                if r not in merged_reasons:
                    merged_reasons.append(r)

        return JudgmentVerdict(
            schema=JUDGMENT_LAYERS_SCHEMA,
            regime=top_regime,
            allow_auto_continue=allow_auto,
            recommended_escalation_tier=top_tier,
            aesthetic=aes,
            impedance=imp,
            reasons=tuple(merged_reasons),
            verified_lineage_id=lineage_id,
            layer_trace=tuple(trace),
        )


def to_escalation_summary(verdict: JudgmentVerdict) -> Dict[str, Any]:
    """Converts a JudgmentVerdict (with plural `layer_trace`) into strict JSON for L4/L0."""
    doc: Dict[str, Any] = {
        "schema": JUDGMENT_LAYERS_SCHEMA,
        "regime": verdict.regime,
        "allow_auto_continue": bool(verdict.allow_auto_continue),
        "recommended_escalation_tier": verdict.recommended_escalation_tier,
        "verified_lineage_id": verdict.verified_lineage_id,
        "reasons": list(verdict.reasons),
        "aesthetic": None,
        "impedance": None,
        "layer_trace": [
            {
                "layer_name": e.layer_name,
                "regime": e.regime,
                "allow_auto_continue": bool(e.allow_auto_continue),
                "recommended_escalation_tier": e.recommended_escalation_tier,
                "reasons": list(e.reasons),
                "metrics": dict(e.metrics),
            }
            for e in verdict.layer_trace
        ],
    }
    if verdict.aesthetic is not None:
        a = asdict(verdict.aesthetic)
        a["band_violations"] = list(verdict.aesthetic.band_violations)
        doc["aesthetic"] = a
    if verdict.impedance is not None:
        imp_d = asdict(verdict.impedance)
        imp_d["layer_indices"] = list(verdict.impedance.layer_indices)
        imp_d["per_layer_susceptibility"] = {str(k): v for k, v in verdict.impedance.per_layer_susceptibility.items()}
        imp_d["per_layer_impedance"] = {str(k): v for k, v in verdict.impedance.per_layer_impedance.items()}
        if verdict.impedance.per_layer_relative_impedance is not None:
            imp_d["per_layer_relative_impedance"] = {
                str(k): v for k, v in verdict.impedance.per_layer_relative_impedance.items()
            }
        doc["impedance"] = imp_d
    return doc


__all__ = [
    "AESTHETIC_CHART_SCHEMA",
    "ANCHOR_SET_SCHEMA",
    "ANCHOR_SIGN_CONTEXT",
    "HAPTIC_IMPEDANCE_SCHEMA",
    "JUDGMENT_LAYERS_SCHEMA",
    "REGIME_COHERENT_ELASTIC",
    "REGIME_FRAGILE_PRE_CLIFF",
    "REGIME_IRREVERSIBLE_BOUNDARY",
    "REGIME_SLOP_OR_ECHO_COLLAPSE",
    "REGIME_TENSION_CREATIVE",
    "VALID_SALIENCE_REGIMES",
    "AestheticCoordinateReport",
    "ApexJudgmentLayers",
    "CausalEchoLayer",
    "ConstitutionalSovereigntyLayer",
    "HapticImpedanceLayer",
    "HapticImpedanceReport",
    "HorizonCouplingLayer",
    "JudgmentContext",
    "JudgmentLayer",
    "JudgmentVerdict",
    "LayerEvaluation",
    "PerceptualAnchorSet",
    "PerceptualChartLayer",
    "PerturbationProbeBackend",
    "ResidualHapticImpedanceBackend",
    "SalienceRegime",
    "extract_lm_last_hidden_features",
    "extract_lm_multilayer_hidden_features",
    "fit_perceptual_anchor_set",
    "score_aesthetic_coordinates",
    "to_escalation_summary",
    "verify_perceptual_anchor_set",
]
