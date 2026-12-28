"""
Morphospace Atlas & Geodesic Transition Navigator (`starbody.morphospace_atlas.v1`).

Provides the missing exploration, cartography, and multi-hop path-planning layer
on top of `starbody.judgment_layers` and L0 hybrid PQC verification:
  - Signed Waddington-style phenotype atlas (`MorphospaceAtlas`) storing
    verified nodes (unit FP64 phenotype coordinates, multi-depth haptic impedance,
    zero-exit integrity) and directed transition edges (geodesic angle, midpoint
    impedance saddle depth, hysteresis asymmetry, horizon risk).
  - Impedance-weighted Dijkstra geodesic routing (`plan_geodesic_trajectory`)
    that detours along high-impedance multi-hop ridges around brittle saddles
    while preserving hard human sovereignty (`irreversible_target=True`).
  - Cross-seed convergence analysis (`analyze_cross_seed_convergence`) tracking
    origin retention, watershed crossing (`basin_transition_matrix`), novel
    viable attractor clustering, and cliff collapse.
  - Curiosity-guided exploration ranking (`select_next_exploration_candidate`)
    gated by expected viability floors.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import hashlib
import heapq
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
    TIER_3_HYPERCRITICAL_CLIFF,
)
from starbody.judgment_layers import extract_lm_multilayer_hidden_features

MORPHOSPACE_ATLAS_SCHEMA = "starbody.morphospace_atlas.v1"
MORPHOSPACE_SIGN_CONTEXT = b"starbody.morphospace_atlas.v1"
MORPHOSPACE_PLAN_SCHEMA = "starbody.morphospace_plan.v1"
CONVERGENCE_REPORT_SCHEMA = "starbody.morphospace_convergence.v1"

FATE_RETAINED_ORIGIN = "RETAINED_ORIGIN_BASIN"
FATE_CROSS_BASIN_CONVERGENCE = "CROSS_BASIN_CONVERGENCE"
FATE_NOVEL_VIABLE_ATTRACTOR = "NOVEL_VIABLE_ATTRACTOR"
FATE_UNVERIFIED_NOVEL_CANDIDATE = "UNVERIFIED_NOVEL_CANDIDATE"
FATE_CLIFF_OR_COLLAPSE = "CLIFF_OR_COLLAPSE"

SigningKey = Union[HybridKeypair, StarbodyKeypair]


def _normalize_unit_f64(vec: torch.Tensor, name: str, *, preserve_if_unit: bool = False) -> torch.Tensor:
    if not isinstance(vec, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    t = vec.detach().to(device="cpu", dtype=torch.float64)
    if t.ndim == 2 and int(t.shape[0]) == 1:
        t = t.squeeze(0)
    if t.ndim != 1 or int(t.shape[0]) == 0:
        raise ValueError(f"{name} must be a non-empty 1D tensor [D], got shape {tuple(t.shape)}.")
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains non-finite values.")
    norm = float(torch.linalg.norm(t).item())
    if norm <= 1e-12:
        raise ValueError(f"{name} has zero norm.")
    if preserve_if_unit and abs(norm - 1.0) <= 1e-12:
        return t.contiguous()
    return (t / norm).contiguous()


def _extract_pub_map(public_key: Any) -> Dict[str, LoadedPublicKey]:
    loaded = load_public_key(public_key)
    return dict(loaded) if isinstance(loaded, dict) else {loaded.alg: loaded}


def _sign_atlas_payload(payload: Mapping[str, Any], signing_key: SigningKey) -> Dict[str, Any]:
    body_bytes = strict_json_bytes(dict(payload))
    payload_sha384 = hashlib.sha384(body_bytes).hexdigest()
    sigs: List[Dict[str, str]] = []
    if isinstance(signing_key, HybridKeypair):
        for kp in (signing_key.ml_dsa_87, signing_key.ed25519):
            res = sign_payload(body_bytes, kp, context=MORPHOSPACE_SIGN_CONTEXT, alg=kp.alg)
            sigs.append({
                "alg": kp.alg,
                "key_id": kp.key_id,
                "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
            })
        required_algs = ["ml-dsa-87", "ed25519"]
    elif isinstance(signing_key, StarbodyKeypair):
        res = sign_payload(body_bytes, signing_key, context=MORPHOSPACE_SIGN_CONTEXT, alg=signing_key.alg)
        sigs.append({
            "alg": signing_key.alg,
            "key_id": signing_key.key_id,
            "signature_b64": base64.b64encode(res["signature"]).decode("ascii"),
        })
        required_algs = [signing_key.alg]
    else:
        raise TypeError(f"Unsupported signing_key type: {type(signing_key).__name__}")
    return {
        "schema": MORPHOSPACE_ATLAS_SCHEMA,
        "context": MORPHOSPACE_SIGN_CONTEXT.decode("ascii"),
        "required_algs": required_algs,
        "payload_sha384": payload_sha384,
        "payload": dict(payload),
        "signatures": sigs,
    }


def compute_geodesic_angle(v_a: torch.Tensor, v_b: torch.Tensor) -> float:
    """Returns exact spherical geodesic angle in radians between two vectors in FP64."""
    ua = _normalize_unit_f64(v_a, "v_a")
    ub = _normalize_unit_f64(v_b, "v_b")
    if int(ua.shape[0]) != int(ub.shape[0]):
        raise ValueError(f"Vector dimension mismatch: {int(ua.shape[0])} != {int(ub.shape[0])}.")
    dot = max(-1.0, min(1.0, float(torch.dot(ua, ub).item())))
    return float(math.acos(dot))


def calibrate_stem_reference_radius(
    raw_vectors: Sequence[torch.Tensor],
    stem_vector: torch.Tensor,
    *,
    stem_angle_deg: float = 70.0,
) -> float:
    """Computes tangent-sphere reference radius placing median trait displacement at `stem_angle_deg`."""
    angle_f = float(stem_angle_deg)
    if not (1.0 <= angle_f <= 89.0):
        raise ValueError(f"stem_angle_deg must lie in [1.0, 89.0], got {stem_angle_deg!r}.")
    v_stem = _normalize_unit_f64(stem_vector, "stem_vector")
    norms: List[float] = []
    for idx, rv in enumerate(raw_vectors):
        v_raw = _normalize_unit_f64(rv, f"raw_vectors[{idx}]")
        if int(v_raw.shape[0]) != int(v_stem.shape[0]):
            raise ValueError(f"Vector dim mismatch at index {idx}: {int(v_raw.shape[0])} != {int(v_stem.shape[0])}.")
        d_norm = float(torch.linalg.norm(v_raw - v_stem).item())
        if d_norm > 1e-12:
            norms.append(d_norm)
    if not norms:
        return 0.05
    norms.sort()
    mid = len(norms) // 2
    med = norms[mid] if len(norms) % 2 == 1 else 0.5 * (norms[mid - 1] + norms[mid])
    return float(med / math.tan(math.radians(angle_f)))


def encode_stem_relative_phenotype(
    raw_vector: torch.Tensor,
    stem_vector: torch.Tensor,
    *,
    reference_radius: float = 0.02,
) -> torch.Tensor:
    """Maps a raw phenotype vector onto S^D via inverse stereographic stem-relative chart `[r0, v - v_stem]`."""
    r0 = float(reference_radius)
    if not math.isfinite(r0) or r0 <= 0.0:
        raise ValueError(f"reference_radius must be finite and > 0.0, got {reference_radius!r}.")
    v_raw = _normalize_unit_f64(raw_vector, "raw_vector")
    v_stem = _normalize_unit_f64(stem_vector, "stem_vector")
    if int(v_raw.shape[0]) != int(v_stem.shape[0]):
        raise ValueError(f"Vector dim mismatch: {int(v_raw.shape[0])} != {int(v_stem.shape[0])}.")
    delta = v_raw - v_stem
    aug = torch.cat([torch.tensor([r0], dtype=torch.float64), delta], dim=0)
    return _normalize_unit_f64(aug, "encoded_stem_relative_phenotype")


@torch.no_grad()
def extract_phenotype_signature(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    device: torch.device,
    *,
    layer_indices: Optional[Sequence[int]] = None,
    max_length: int = 160,
    batch_size: int = 8,
    layer_path: Optional[str] = None,
) -> torch.Tensor:
    """Builds a unit-normalized multi-layer FP64 phenotype coordinate vector [D_sig] on CPU."""
    feats_by_layer = extract_lm_multilayer_hidden_features(
        model,
        tokenizer,
        prompts,
        device,
        layer_indices=layer_indices,
        max_length=max_length,
        batch_size=batch_size,
        layer_path=layer_path,
    )
    parts: List[torch.Tensor] = []
    for li in sorted(feats_by_layer.keys()):
        mean_l = feats_by_layer[li].detach().to(device="cpu", dtype=torch.float64).mean(dim=0)
        parts.append(_normalize_unit_f64(mean_l, f"layer_{li}_mean"))
    return _normalize_unit_f64(torch.cat(parts, dim=0), "phenotype_signature")


@dataclass(frozen=True)
class MorphospaceActionConfig:
    """Action-cost and traversability policy for impedance-weighted geodesic planning."""

    impedance_exponent: float = 1.5
    hysteresis_weight: float = 1.0
    horizon_weight: float = 0.25
    min_viable_impedance: float = 0.50
    min_edge_impedance: float = 0.45
    max_edge_horizon_risk: float = 12.0
    min_impedance_eps: float = 1e-3
    require_sentinel_for_viable: bool = False

    def __post_init__(self) -> None:
        if float(self.impedance_exponent) < 0.0:
            raise ValueError("impedance_exponent must be >= 0.0.")
        if float(self.hysteresis_weight) < 0.0:
            raise ValueError("hysteresis_weight must be >= 0.0.")
        if float(self.horizon_weight) < 0.0:
            raise ValueError("horizon_weight must be >= 0.0.")
        if float(self.min_impedance_eps) <= 0.0:
            raise ValueError("min_impedance_eps must be > 0.0.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "impedance_exponent": float(self.impedance_exponent),
            "hysteresis_weight": float(self.hysteresis_weight),
            "horizon_weight": float(self.horizon_weight),
            "min_viable_impedance": float(self.min_viable_impedance),
            "min_edge_impedance": float(self.min_edge_impedance),
            "max_edge_horizon_risk": float(self.max_edge_horizon_risk),
            "min_impedance_eps": float(self.min_impedance_eps),
            "require_sentinel_for_viable": bool(self.require_sentinel_for_viable),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MorphospaceActionConfig":
        return cls(
            impedance_exponent=float(data["impedance_exponent"]),
            hysteresis_weight=float(data["hysteresis_weight"]),
            horizon_weight=float(data["horizon_weight"]),
            min_viable_impedance=float(data["min_viable_impedance"]),
            min_edge_impedance=float(data["min_edge_impedance"]),
            max_edge_horizon_risk=float(data["max_edge_horizon_risk"]),
            min_impedance_eps=float(data["min_impedance_eps"]),
            require_sentinel_for_viable=bool(data.get("require_sentinel_for_viable", False)),
        )


def compute_transition_action_cost(
    geodesic_distance: float,
    min_path_impedance: float,
    *,
    hysteresis_asymmetry: float = 0.0,
    max_path_horizon_risk: float = 0.0,
    config: Optional[MorphospaceActionConfig] = None,
) -> float:
    """Computes impedance-weighted morphospace transition action cost."""
    cfg = config if config is not None else MorphospaceActionConfig()
    d_eff = max(float(geodesic_distance), 1e-4)
    z_eff = max(float(min_path_impedance), float(cfg.min_impedance_eps))
    h_eff = max(0.0, float(hysteresis_asymmetry))
    r_excess = max(0.0, float(max_path_horizon_risk) - 1.0)
    return float(
        d_eff
        * ((1.0 / z_eff) ** float(cfg.impedance_exponent))
        * (1.0 + float(cfg.hysteresis_weight) * h_eff + float(cfg.horizon_weight) * r_excess)
    )


@dataclass(frozen=True)
class MorphospaceNode:
    """Verified phenotype state in a MorphospaceAtlas."""

    node_id: str
    basin_id: str
    phenotype_vector: torch.Tensor
    relative_impedance: float
    per_layer_relative_impedance: Dict[int, float]
    bottleneck_layer_idx: int
    passive_horizon_risk: float
    viable: bool
    regime: str
    max_exit_diff: float
    trait_scores: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    sentinel_passed: Optional[bool] = None
    sentinel_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "basin_id": self.basin_id,
            "phenotype_vector": self.phenotype_vector.detach().to(device="cpu", dtype=torch.float64).tolist(),
            "relative_impedance": float(self.relative_impedance),
            "per_layer_relative_impedance": {
                str(int(k)): float(v) for k, v in sorted(self.per_layer_relative_impedance.items())
            },
            "bottleneck_layer_idx": int(self.bottleneck_layer_idx),
            "passive_horizon_risk": float(self.passive_horizon_risk),
            "viable": bool(self.viable),
            "regime": self.regime,
            "max_exit_diff": float(self.max_exit_diff),
            "trait_scores": {str(k): float(v) for k, v in sorted(self.trait_scores.items())},
            "metadata": copy.deepcopy(dict(self.metadata)),
            "sentinel_passed": None if self.sentinel_passed is None else bool(self.sentinel_passed),
            "sentinel_metrics": {str(k): float(v) for k, v in sorted(self.sentinel_metrics.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MorphospaceNode":
        raw_sp = data.get("sentinel_passed")
        return cls(
            node_id=str(data["node_id"]),
            basin_id=str(data["basin_id"]),
            phenotype_vector=torch.tensor(data["phenotype_vector"], dtype=torch.float64),
            relative_impedance=float(data["relative_impedance"]),
            per_layer_relative_impedance={
                int(k): float(v) for k, v in (data.get("per_layer_relative_impedance") or {}).items()
            },
            bottleneck_layer_idx=int(data["bottleneck_layer_idx"]),
            passive_horizon_risk=float(data["passive_horizon_risk"]),
            viable=bool(data["viable"]),
            regime=str(data["regime"]),
            max_exit_diff=float(data["max_exit_diff"]),
            trait_scores={str(k): float(v) for k, v in (data.get("trait_scores") or {}).items()},
            metadata=copy.deepcopy(dict(data.get("metadata") or {})),
            sentinel_passed=None if raw_sp is None else bool(raw_sp),
            sentinel_metrics={str(k): float(v) for k, v in (data.get("sentinel_metrics") or {}).items()},
        )


@dataclass(frozen=True)
class MorphospaceEdge:
    """Directed transition corridor between two phenotypes in a MorphospaceAtlas."""

    source_id: str
    target_id: str
    geodesic_distance: float
    min_path_impedance: float
    max_path_horizon_risk: float
    hysteresis_asymmetry: float
    traversable: bool
    action_cost: float
    midpoint_impedances: Tuple[float, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "geodesic_distance": float(self.geodesic_distance),
            "min_path_impedance": float(self.min_path_impedance),
            "max_path_horizon_risk": float(self.max_path_horizon_risk),
            "hysteresis_asymmetry": float(self.hysteresis_asymmetry),
            "traversable": bool(self.traversable),
            "action_cost": float(self.action_cost),
            "midpoint_impedances": [float(x) for x in self.midpoint_impedances],
            "metadata": copy.deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MorphospaceEdge":
        return cls(
            source_id=str(data["source_id"]),
            target_id=str(data["target_id"]),
            geodesic_distance=float(data["geodesic_distance"]),
            min_path_impedance=float(data["min_path_impedance"]),
            max_path_horizon_risk=float(data["max_path_horizon_risk"]),
            hysteresis_asymmetry=float(data["hysteresis_asymmetry"]),
            traversable=bool(data["traversable"]),
            action_cost=float(data["action_cost"]),
            midpoint_impedances=tuple(float(x) for x in (data.get("midpoint_impedances") or ())),
            metadata=copy.deepcopy(dict(data.get("metadata") or {})),
        )


@dataclass(frozen=True)
class MorphospacePlan:
    """Result of minimum-action geodesic path planning with sovereignty checks."""

    schema: str
    source_id: str
    target_id: str
    reachable: bool
    path: Tuple[str, ...]
    total_action_cost: float
    total_geodesic_distance: float
    min_route_impedance: float
    direct_edge_traversable: bool
    direct_edge_cost: Optional[float]
    detour_cost_ratio: Optional[float]
    allow_auto_execute: bool
    recommended_escalation_tier: str
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "reachable": bool(self.reachable),
            "path": list(self.path),
            "total_action_cost": float(self.total_action_cost) if math.isfinite(self.total_action_cost) else None,
            "total_geodesic_distance": (
                float(self.total_geodesic_distance) if math.isfinite(self.total_geodesic_distance) else None
            ),
            "min_route_impedance": float(self.min_route_impedance),
            "direct_edge_traversable": bool(self.direct_edge_traversable),
            "direct_edge_cost": float(self.direct_edge_cost) if self.direct_edge_cost is not None else None,
            "detour_cost_ratio": float(self.detour_cost_ratio) if self.detour_cost_ratio is not None else None,
            "allow_auto_execute": bool(self.allow_auto_execute),
            "recommended_escalation_tier": self.recommended_escalation_tier,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class SeedTrajectory:
    """Observed multi-step developmental rollout of one seed from an origin phenotype."""

    seed_id: str
    origin_node_id: str
    step_vectors: Tuple[torch.Tensor, ...]
    step_impedances: Tuple[float, ...]
    step_viable: Tuple[bool, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)
    step_sentinel_passed: Optional[Tuple[Optional[bool], ...]] = None


@dataclass(frozen=True)
class SeedConvergenceOutcome:
    """Fate classification for one seed rollout against a MorphospaceAtlas."""

    seed_id: str
    origin_node_id: str
    origin_basin_id: str
    fate: str
    terminal_node_id: Optional[str]
    terminal_basin_id: Optional[str]
    terminal_cosine: float
    origin_cosine: float
    capture_step: Optional[int]
    min_impedance: float
    novel_cluster_id: Optional[str]
    sentinel_verified: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed_id": self.seed_id,
            "origin_node_id": self.origin_node_id,
            "origin_basin_id": self.origin_basin_id,
            "fate": self.fate,
            "terminal_node_id": self.terminal_node_id,
            "terminal_basin_id": self.terminal_basin_id,
            "terminal_cosine": float(self.terminal_cosine),
            "origin_cosine": float(self.origin_cosine),
            "capture_step": int(self.capture_step) if self.capture_step is not None else None,
            "min_impedance": float(self.min_impedance),
            "novel_cluster_id": self.novel_cluster_id,
            "sentinel_verified": None if self.sentinel_verified is None else bool(self.sentinel_verified),
        }


@dataclass(frozen=True)
class ConvergenceReport:
    """Aggregate cross-seed convergence and watershed transition diagnostics."""

    schema: str
    n_trajectories: int
    fate_counts: Dict[str, int]
    basin_transition_matrix: Dict[str, Dict[str, int]]
    watershed_crossing_rate: float
    novel_attractor_clusters: Tuple[Dict[str, Any], ...]
    outcomes: Tuple[SeedConvergenceOutcome, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "n_trajectories": int(self.n_trajectories),
            "fate_counts": dict(self.fate_counts),
            "basin_transition_matrix": {
                k: dict(v) for k, v in sorted(self.basin_transition_matrix.items())
            },
            "watershed_crossing_rate": float(self.watershed_crossing_rate),
            "novel_attractor_clusters": [copy.deepcopy(c) for c in self.novel_attractor_clusters],
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class ExplorationCandidate:
    """Unmapped candidate morphology scored for curiosity-guided exploration."""

    candidate_id: str
    phenotype_vector: torch.Tensor
    expected_impedance: float
    expected_horizon_risk: float
    parent_ids: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)
    sentinel_passed: Optional[bool] = None


@dataclass(frozen=True)
class ExplorationRecommendation:
    """Ranked acquisition recommendation gated by viability and horizon floors."""

    candidate_id: str
    acquisition_score: float
    min_angle_to_atlas_rad: float
    nearest_node_id: str
    expected_viability: float
    admissible: bool
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "acquisition_score": float(self.acquisition_score),
            "min_angle_to_atlas_rad": float(self.min_angle_to_atlas_rad),
            "nearest_node_id": self.nearest_node_id,
            "expected_viability": float(self.expected_viability),
            "admissible": bool(self.admissible),
            "reasons": list(self.reasons),
        }


class MorphospaceAtlas:
    """Signed Waddington-style phenotype graph with impedance-weighted geodesic routing."""

    def __init__(
        self,
        *,
        atlas_id: str,
        backbone_id: str,
        curator_id: str,
        config: Optional[MorphospaceActionConfig] = None,
        schema: str = MORPHOSPACE_ATLAS_SCHEMA,
        signature_envelope: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not str(atlas_id).strip():
            raise ValueError("atlas_id must be non-empty.")
        if not str(backbone_id).strip():
            raise ValueError("backbone_id must be non-empty.")
        self.schema = str(schema)
        self.atlas_id = str(atlas_id)
        self.backbone_id = str(backbone_id)
        self.curator_id = str(curator_id)
        self.config = config if config is not None else MorphospaceActionConfig()
        self.nodes: Dict[str, MorphospaceNode] = {}
        self.edges: Dict[Tuple[str, str], MorphospaceEdge] = {}
        self.signature_envelope: Optional[Mapping[str, Any]] = (
            copy.deepcopy(dict(signature_envelope)) if signature_envelope is not None else None
        )
        self._dim: Optional[int] = None

    def add_node(self, node: MorphospaceNode) -> MorphospaceNode:
        """Validates unit FP64 coordinates, uniform dimension, and 0.0 zero-exit integrity."""
        if not str(node.node_id).strip():
            raise ValueError("node.node_id must be non-empty.")
        if not str(node.basin_id).strip():
            raise ValueError("node.basin_id must be non-empty.")
        if float(node.max_exit_diff) > 1e-12:
            raise StarbodyIntegrityError(
                f"Zero-exit violation for node {node.node_id!r}: max_exit_diff={node.max_exit_diff}"
            )
        if bool(node.viable) and node.sentinel_passed is False:
            raise StarbodyPolicyError(
                f"Cannot mark node {node.node_id!r} viable when independent sentinel_passed=False."
            )
        if bool(self.config.require_sentinel_for_viable) and bool(node.viable) and node.sentinel_passed is not True:
            raise StarbodyPolicyError(
                f"Node {node.node_id!r} requires independent sentinel_passed=True when require_sentinel_for_viable=True."
            )
        vec = _normalize_unit_f64(
            node.phenotype_vector, f"node.{node.node_id}.phenotype_vector", preserve_if_unit=True
        )
        if self._dim is None:
            self._dim = int(vec.shape[0])
        elif int(vec.shape[0]) != self._dim:
            raise ValueError(
                f"Phenotype vector dim {int(vec.shape[0])} for {node.node_id!r} != atlas dim {self._dim}."
            )
        norm_node = MorphospaceNode(
            node_id=str(node.node_id),
            basin_id=str(node.basin_id),
            phenotype_vector=vec,
            relative_impedance=float(node.relative_impedance),
            per_layer_relative_impedance={int(k): float(v) for k, v in node.per_layer_relative_impedance.items()},
            bottleneck_layer_idx=int(node.bottleneck_layer_idx),
            passive_horizon_risk=float(node.passive_horizon_risk),
            viable=bool(node.viable),
            regime=str(node.regime),
            max_exit_diff=float(node.max_exit_diff),
            trait_scores={str(k): float(v) for k, v in node.trait_scores.items()},
            metadata=copy.deepcopy(dict(node.metadata)),
            sentinel_passed=None if node.sentinel_passed is None else bool(node.sentinel_passed),
            sentinel_metrics={str(k): float(v) for k, v in node.sentinel_metrics.items()},
        )
        self.nodes[norm_node.node_id] = norm_node
        return norm_node

    def add_transition(
        self,
        source_id: str,
        target_id: str,
        *,
        min_path_impedance: float,
        max_path_horizon_risk: float = 0.0,
        hysteresis_asymmetry: float = 0.0,
        midpoint_impedances: Sequence[float] = (),
        bidirectional: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> MorphospaceEdge:
        """Adds a measured transition edge (optionally bidirectional) with computed action cost."""
        if source_id not in self.nodes:
            raise KeyError(f"Unknown source_id: {source_id!r}")
        if target_id not in self.nodes:
            raise KeyError(f"Unknown target_id: {target_id!r}")
        src = self.nodes[source_id]
        dst = self.nodes[target_id]
        geo = compute_geodesic_angle(src.phenotype_vector, dst.phenotype_vector)
        cost = compute_transition_action_cost(
            geo,
            min_path_impedance,
            hysteresis_asymmetry=hysteresis_asymmetry,
            max_path_horizon_risk=max_path_horizon_risk,
            config=self.config,
        )
        traversable = (
            bool(src.viable)
            and bool(dst.viable)
            and float(min_path_impedance) >= float(self.config.min_edge_impedance)
            and float(max_path_horizon_risk) <= float(self.config.max_edge_horizon_risk)
        )
        meta = copy.deepcopy(dict(metadata or {}))
        mids = tuple(float(x) for x in midpoint_impedances)
        edge = MorphospaceEdge(
            source_id=source_id,
            target_id=target_id,
            geodesic_distance=geo,
            min_path_impedance=float(min_path_impedance),
            max_path_horizon_risk=float(max_path_horizon_risk),
            hysteresis_asymmetry=max(0.0, float(hysteresis_asymmetry)),
            traversable=traversable,
            action_cost=cost,
            midpoint_impedances=mids,
            metadata=meta,
        )
        self.edges[(source_id, target_id)] = edge
        if bidirectional and source_id != target_id:
            self.edges[(target_id, source_id)] = MorphospaceEdge(
                source_id=target_id,
                target_id=source_id,
                geodesic_distance=geo,
                min_path_impedance=float(min_path_impedance),
                max_path_horizon_risk=float(max_path_horizon_risk),
                hysteresis_asymmetry=max(0.0, float(hysteresis_asymmetry)),
                traversable=traversable,
                action_cost=cost,
                midpoint_impedances=tuple(reversed(mids)),
                metadata=copy.deepcopy(meta),
            )
        return edge

    def plan_geodesic_trajectory(
        self,
        source_id: str,
        target_id: str,
        *,
        irreversible_target: bool = False,
        require_viable_endpoints: bool = True,
    ) -> MorphospacePlan:
        """Runs deterministic impedance-weighted Dijkstra over traversable ridges."""
        if source_id not in self.nodes:
            raise KeyError(f"Unknown source_id: {source_id!r}")
        if target_id not in self.nodes:
            raise KeyError(f"Unknown target_id: {target_id!r}")

        direct = self.edges.get((source_id, target_id))
        direct_trav = bool(direct.traversable) if direct is not None else False
        direct_cost = float(direct.action_cost) if direct is not None else None

        if require_viable_endpoints and (not self.nodes[source_id].viable or not self.nodes[target_id].viable):
            reasons = ["non_viable_endpoint"]
            if irreversible_target:
                reasons.append("irreversible_target_requires_human_signoff")
            return MorphospacePlan(
                schema=MORPHOSPACE_PLAN_SCHEMA,
                source_id=source_id,
                target_id=target_id,
                reachable=False,
                path=(),
                total_action_cost=math.inf,
                total_geodesic_distance=math.inf,
                min_route_impedance=0.0,
                direct_edge_traversable=direct_trav,
                direct_edge_cost=direct_cost,
                detour_cost_ratio=None,
                allow_auto_execute=False,
                recommended_escalation_tier=TIER_3_HYPERCRITICAL_CLIFF,
                reasons=tuple(reasons),
            )

        if source_id == target_id:
            min_z = float(self.nodes[source_id].relative_impedance)
            if irreversible_target:
                return MorphospacePlan(
                    schema=MORPHOSPACE_PLAN_SCHEMA,
                    source_id=source_id,
                    target_id=target_id,
                    reachable=True,
                    path=(source_id,),
                    total_action_cost=0.0,
                    total_geodesic_distance=0.0,
                    min_route_impedance=min_z,
                    direct_edge_traversable=direct_trav,
                    direct_edge_cost=direct_cost,
                    detour_cost_ratio=None,
                    allow_auto_execute=False,
                    recommended_escalation_tier=TIER_3_HYPERCRITICAL_CLIFF,
                    reasons=("already_at_target", "irreversible_target_requires_human_signoff"),
                )
            ok_green = min_z >= float(self.config.min_viable_impedance)
            return MorphospacePlan(
                schema=MORPHOSPACE_PLAN_SCHEMA,
                source_id=source_id,
                target_id=target_id,
                reachable=True,
                path=(source_id,),
                total_action_cost=0.0,
                total_geodesic_distance=0.0,
                min_route_impedance=min_z,
                direct_edge_traversable=direct_trav,
                direct_edge_cost=direct_cost,
                detour_cost_ratio=None,
                allow_auto_execute=ok_green,
                recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR if ok_green else TIER_1_MARGIN_DAMPING,
                reasons=("already_at_target",),
            )

        adj: Dict[str, List[MorphospaceEdge]] = {nid: [] for nid in self.nodes}
        for (u, v), edge in sorted(self.edges.items()):
            if edge.traversable and self.nodes[u].viable and self.nodes[v].viable:
                adj[u].append(edge)

        dist: Dict[str, float] = {source_id: 0.0}
        prev: Dict[str, Tuple[str, MorphospaceEdge]] = {}
        heap: List[Tuple[float, Tuple[str, ...], str]] = [(0.0, (source_id,), source_id)]

        found_path: Optional[Tuple[str, ...]] = None
        while heap:
            cost_u, path_u, u = heapq.heappop(heap)
            if cost_u > dist.get(u, math.inf) + 1e-15:
                continue
            if u == target_id:
                found_path = path_u
                break
            for edge in adj[u]:
                v = edge.target_id
                cand_cost = cost_u + float(edge.action_cost)
                if cand_cost < dist.get(v, math.inf) - 1e-15:
                    dist[v] = cand_cost
                    prev[v] = (u, edge)
                    heapq.heappush(heap, (cand_cost, path_u + (v,), v))

        if found_path is None:
            reasons = ["no_traversable_ridge_path"]
            if irreversible_target:
                reasons.append("irreversible_target_requires_human_signoff")
            return MorphospacePlan(
                schema=MORPHOSPACE_PLAN_SCHEMA,
                source_id=source_id,
                target_id=target_id,
                reachable=False,
                path=(),
                total_action_cost=math.inf,
                total_geodesic_distance=math.inf,
                min_route_impedance=0.0,
                direct_edge_traversable=direct_trav,
                direct_edge_cost=direct_cost,
                detour_cost_ratio=None,
                allow_auto_execute=False,
                recommended_escalation_tier=TIER_3_HYPERCRITICAL_CLIFF,
                reasons=tuple(reasons),
            )

        total_cost = 0.0
        total_geo = 0.0
        min_route_z = min(float(self.nodes[nid].relative_impedance) for nid in found_path)
        for i in range(len(found_path) - 1):
            e = self.edges[(found_path[i], found_path[i + 1])]
            total_cost += float(e.action_cost)
            total_geo += float(e.geodesic_distance)
            min_route_z = min(min_route_z, float(e.min_path_impedance))

        detour_ratio = (
            float(total_cost / direct_cost)
            if direct_cost is not None and direct_cost > 0.0
            else None
        )
        reasons_out: List[str] = []
        if len(found_path) > 2:
            if not direct_trav:
                reasons_out.append("multi_hop_detour_avoids_brittle_or_missing_direct_edge")
            elif detour_ratio is not None and detour_ratio < 1.0 - 1e-12:
                reasons_out.append("multi_hop_ridge_beats_direct_chord")
        else:
            reasons_out.append("direct_ridge_traversable")

        if irreversible_target:
            reasons_out.append("irreversible_target_requires_human_signoff")
            allow_auto = False
            tier = TIER_3_HYPERCRITICAL_CLIFF
        elif min_route_z >= float(self.config.min_viable_impedance):
            reasons_out.append("route_impedance_within_green_envelope")
            allow_auto = True
            tier = TIER_0_AUTONOMOUS_INTERIOR
        else:
            reasons_out.append("route_impedance_requires_margin_damping")
            allow_auto = False
            tier = TIER_1_MARGIN_DAMPING

        return MorphospacePlan(
            schema=MORPHOSPACE_PLAN_SCHEMA,
            source_id=source_id,
            target_id=target_id,
            reachable=True,
            path=found_path,
            total_action_cost=total_cost,
            total_geodesic_distance=total_geo,
            min_route_impedance=min_route_z,
            direct_edge_traversable=direct_trav,
            direct_edge_cost=direct_cost,
            detour_cost_ratio=detour_ratio,
            allow_auto_execute=allow_auto,
            recommended_escalation_tier=tier,
            reasons=tuple(reasons_out),
        )

    def plan_zero_exit_return(self, current_id: str, *, stem_id: str = "stem") -> MorphospacePlan:
        """Verifies bit-exact zero-exit integrity and returns a direct rollback plan to stem."""
        if current_id not in self.nodes:
            raise KeyError(f"Unknown current_id: {current_id!r}")
        if stem_id not in self.nodes:
            raise KeyError(f"Unknown stem_id: {stem_id!r}")
        cur = self.nodes[current_id]
        if float(cur.max_exit_diff) > 1e-12:
            raise StarbodyIntegrityError(
                f"Cannot plan zero-exit return from {current_id!r}: max_exit_diff={cur.max_exit_diff}"
            )
        path = (stem_id,) if current_id == stem_id else (current_id, stem_id)
        geo = 0.0 if current_id == stem_id else compute_geodesic_angle(
            cur.phenotype_vector, self.nodes[stem_id].phenotype_vector
        )
        return MorphospacePlan(
            schema=MORPHOSPACE_PLAN_SCHEMA,
            source_id=current_id,
            target_id=stem_id,
            reachable=True,
            path=path,
            total_action_cost=0.0,
            total_geodesic_distance=geo,
            min_route_impedance=float(self.nodes[stem_id].relative_impedance),
            direct_edge_traversable=True,
            direct_edge_cost=0.0,
            detour_cost_ratio=None,
            allow_auto_execute=True,
            recommended_escalation_tier=TIER_0_AUTONOMOUS_INTERIOR,
            reasons=("bit_exact_zero_exit_detach_verified",),
        )

    def canonical_payload(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "atlas_id": self.atlas_id,
            "backbone_id": self.backbone_id,
            "curator_id": self.curator_id,
            "config": self.config.to_dict(),
            "nodes": [self.nodes[nid].to_dict() for nid in sorted(self.nodes.keys())],
            "edges": [self.edges[key].to_dict() for key in sorted(self.edges.keys())],
        }

    def atlas_sha384(self) -> str:
        return hashlib.sha384(strict_json_bytes(self.canonical_payload())).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        doc = self.canonical_payload()
        doc["atlas_sha384"] = self.atlas_sha384()
        if self.signature_envelope is not None:
            doc["signature_envelope"] = copy.deepcopy(dict(self.signature_envelope))
        return doc

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MorphospaceAtlas":
        atlas = cls(
            atlas_id=str(data["atlas_id"]),
            backbone_id=str(data["backbone_id"]),
            curator_id=str(data["curator_id"]),
            config=MorphospaceActionConfig.from_dict(data["config"]),
            schema=str(data.get("schema", MORPHOSPACE_ATLAS_SCHEMA)),
            signature_envelope=data.get("signature_envelope"),
        )
        for nd in data.get("nodes") or ():
            atlas.add_node(MorphospaceNode.from_dict(nd))
        for ed in data.get("edges") or ():
            edge = MorphospaceEdge.from_dict(ed)
            atlas.edges[(edge.source_id, edge.target_id)] = edge
        return atlas


def sign_morphospace_atlas(
    atlas: MorphospaceAtlas,
    signing_key: SigningKey,
    *,
    curator_id: Optional[str] = None,
) -> MorphospaceAtlas:
    """Signs a MorphospaceAtlas under L0 hybrid PQC after verifying human curator identity."""
    eff_curator = str(atlas.curator_id if curator_id is None else curator_id)
    if not is_valid_human_identity(eff_curator):
        raise StarbodyPolicyError(f"MorphospaceAtlas curator_id rejected (non-human or invalid): {eff_curator!r}")

    unsigned = MorphospaceAtlas(
        atlas_id=atlas.atlas_id,
        backbone_id=atlas.backbone_id,
        curator_id=eff_curator,
        config=atlas.config,
        schema=MORPHOSPACE_ATLAS_SCHEMA,
    )
    for nid in sorted(atlas.nodes.keys()):
        unsigned.add_node(atlas.nodes[nid])
    for key in sorted(atlas.edges.keys()):
        unsigned.edges[key] = atlas.edges[key]

    canonical = unsigned.canonical_payload()
    digest = hashlib.sha384(strict_json_bytes(canonical)).hexdigest()
    payload = {
        "schema": MORPHOSPACE_ATLAS_SCHEMA,
        "atlas_sha384": digest,
        "atlas": canonical,
    }
    unsigned.signature_envelope = _sign_atlas_payload(payload, signing_key)
    return unsigned


def verify_morphospace_atlas(
    atlas: MorphospaceAtlas,
    public_key: Any,
    *,
    strict_pqc: bool = False,
) -> Dict[str, Any]:
    """Verifies curator identity, atlas SHA-384, canonical equality, and PQC signatures."""
    if atlas.schema != MORPHOSPACE_ATLAS_SCHEMA:
        raise StarbodyIntegrityError(f"Bad morphospace atlas schema: {atlas.schema!r}")
    if not is_valid_human_identity(atlas.curator_id):
        raise StarbodyPolicyError(f"MorphospaceAtlas curator_id rejected: {atlas.curator_id!r}")

    env = atlas.signature_envelope
    if not isinstance(env, Mapping) or env.get("schema") != MORPHOSPACE_ATLAS_SCHEMA:
        raise StarbodyIntegrityError("Missing or malformed atlas signature_envelope.")
    if env.get("context") != MORPHOSPACE_SIGN_CONTEXT.decode("ascii"):
        raise StarbodyIntegrityError(f"Unexpected atlas signing context: {env.get('context')!r}")

    signed_payload = env.get("payload")
    if not isinstance(signed_payload, Mapping):
        raise StarbodyIntegrityError("Atlas envelope payload must be a mapping.")
    signed_bytes = strict_json_bytes(dict(signed_payload))
    if env.get("payload_sha384") != hashlib.sha384(signed_bytes).hexdigest():
        raise StarbodyIntegrityError("Atlas envelope payload_sha384 mismatch.")

    canonical = atlas.canonical_payload()
    expected_sha = hashlib.sha384(strict_json_bytes(canonical)).hexdigest()
    if signed_payload.get("atlas_sha384") != expected_sha:
        raise StarbodyIntegrityError(f"Atlas atlas_sha384 mismatch for {atlas.atlas_id!r}.")
    signed_atlas_body = signed_payload.get("atlas")
    if not isinstance(signed_atlas_body, Mapping) or strict_json_bytes(dict(signed_atlas_body)) != strict_json_bytes(canonical):
        raise StarbodyIntegrityError(f"Atlas fields differ from signed payload for {atlas.atlas_id!r}.")

    pub_map = _extract_pub_map(public_key)
    req_algs = set(str(a) for a in (env.get("required_algs") or ()))
    if not req_algs:
        raise StarbodyIntegrityError("Atlas envelope missing required_algs.")
    sigs = env.get("signatures")
    if not isinstance(sigs, list) or not sigs:
        raise StarbodyIntegrityError("Atlas envelope contains no signatures.")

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
            context=MORPHOSPACE_SIGN_CONTEXT,
            alg=alg,
            expected_key_id=str(s_entry.get("key_id") or ""),
        )
        verified_algs.add(alg)

    if verified_algs != req_algs:
        raise StarbodyIntegrityError(f"Verified algorithms {sorted(verified_algs)} != required {sorted(req_algs)}.")
    if set(pub_map.keys()) >= {"ml-dsa-87", "ed25519"} and not verified_algs >= {"ml-dsa-87", "ed25519"}:
        raise StarbodyIntegrityError("Hybrid key downgrade rejected on morphospace atlas.")
    if strict_pqc and "ml-dsa-87" not in verified_algs:
        raise StarbodyPolicyError("strict_pqc requires verified ml-dsa-87 atlas signature.")
    return {
        "verified": True,
        "atlas_id": atlas.atlas_id,
        "curator_id": atlas.curator_id,
        "atlas_sha384": expected_sha,
        "verified_algorithms": sorted(verified_algs),
    }


def analyze_cross_seed_convergence(
    atlas: MorphospaceAtlas,
    trajectories: Sequence[SeedTrajectory],
    *,
    convergence_cos_threshold: float = 0.80,
    novel_cluster_cos_threshold: float = 0.85,
    origin_retention_margin: float = 0.02,
    require_sentinel_for_novel: bool = True,
) -> ConvergenceReport:
    """Classifies multi-seed rollouts into retention, watershed crossing, verified novel attractors, unverified novel candidates, or collapse."""
    viable_nodes = [atlas.nodes[nid] for nid in sorted(atlas.nodes.keys()) if atlas.nodes[nid].viable]
    if not viable_nodes:
        raise ValueError("MorphospaceAtlas must contain at least one viable node for convergence analysis.")

    fate_counts: Dict[str, int] = {
        FATE_RETAINED_ORIGIN: 0,
        FATE_CROSS_BASIN_CONVERGENCE: 0,
        FATE_NOVEL_VIABLE_ATTRACTOR: 0,
        FATE_UNVERIFIED_NOVEL_CANDIDATE: 0,
        FATE_CLIFF_OR_COLLAPSE: 0,
    }
    trans_matrix: Dict[str, Dict[str, int]] = {}
    raw_outcomes: List[Dict[str, Any]] = []
    novel_items: List[Tuple[int, str, torch.Tensor]] = []

    for idx, traj in enumerate(trajectories):
        if traj.origin_node_id not in atlas.nodes:
            raise KeyError(f"Unknown origin_node_id: {traj.origin_node_id!r}")
        n_steps = len(traj.step_vectors)
        if n_steps == 0 or len(traj.step_impedances) != n_steps or len(traj.step_viable) != n_steps:
            raise ValueError(f"SeedTrajectory {traj.seed_id!r} must have matching non-empty step arrays.")
        if traj.step_sentinel_passed is not None and len(traj.step_sentinel_passed) != n_steps:
            raise ValueError(f"SeedTrajectory {traj.seed_id!r} step_sentinel_passed length must match step_vectors.")

        any_sentinel_failed = (
            traj.step_sentinel_passed is not None
            and any(s is False for s in traj.step_sentinel_passed)
        )
        terminal_sentinel_passed = (
            (traj.step_sentinel_passed[-1] is True)
            if traj.step_sentinel_passed is not None else False
        )
        sentinel_verified: Optional[bool] = (
            None
            if traj.step_sentinel_passed is None
            else (False if any_sentinel_failed else (True if terminal_sentinel_passed else None))
        )

        norm_steps = [_normalize_unit_f64(v, f"{traj.seed_id}.step_{s}") for s, v in enumerate(traj.step_vectors)]
        origin_node = atlas.nodes[traj.origin_node_id]
        origin_basin = origin_node.basin_id
        v_end = norm_steps[-1]
        origin_cos = float(torch.dot(v_end, origin_node.phenotype_vector).item())
        min_imp = min(float(z) for z in traj.step_impedances)

        if not all(bool(ok) for ok in traj.step_viable) or any_sentinel_failed:
            fate = FATE_CLIFF_OR_COLLAPSE
            term_node_id: Optional[str] = None
            term_basin_id: Optional[str] = None
            term_cos = 0.0
            capture_step: Optional[int] = None
            dest_label = FATE_CLIFF_OR_COLLAPSE
        else:
            cos_by_node = [(n.node_id, n.basin_id, float(torch.dot(v_end, n.phenotype_vector).item())) for n in viable_nodes]
            best_nid, best_bid, best_cos = max(cos_by_node, key=lambda t: (t[2], -ord(t[0][0])))
            same_basin_nodes = [n for n in viable_nodes if n.basin_id == origin_basin]
            same_basin_cos = max(float(torch.dot(v_end, n.phenotype_vector).item()) for n in same_basin_nodes)
            other_entries = [t for t in cos_by_node if t[1] != origin_basin]
            best_other = max(other_entries, key=lambda t: t[2]) if other_entries else None

            if best_cos < float(convergence_cos_threshold):
                term_node_id = None
                term_basin_id = None
                term_cos = best_cos
                capture_step = None
                if require_sentinel_for_novel and not terminal_sentinel_passed:
                    fate = FATE_UNVERIFIED_NOVEL_CANDIDATE
                    dest_label = FATE_UNVERIFIED_NOVEL_CANDIDATE
                else:
                    fate = FATE_NOVEL_VIABLE_ATTRACTOR
                    dest_label = FATE_NOVEL_VIABLE_ATTRACTOR
                    novel_items.append((idx, traj.seed_id, v_end))
            elif best_bid == origin_basin:
                fate = FATE_RETAINED_ORIGIN
                term_node_id = best_nid
                term_basin_id = best_bid
                term_cos = best_cos
                capture_step = None
                dest_label = best_bid
            elif (
                best_other is not None
                and best_other[2] >= float(convergence_cos_threshold)
                and best_other[2] > same_basin_cos + float(origin_retention_margin)
            ):
                fate = FATE_CROSS_BASIN_CONVERGENCE
                term_node_id, term_basin_id, term_cos = best_other
                term_vec = atlas.nodes[term_node_id].phenotype_vector
                cap_s: Optional[int] = None
                for s_i, sv in enumerate(norm_steps):
                    t_c = float(torch.dot(sv, term_vec).item())
                    o_c = max(float(torch.dot(sv, n.phenotype_vector).item()) for n in same_basin_nodes)
                    if t_c >= float(convergence_cos_threshold) and t_c > o_c + float(origin_retention_margin):
                        cap_s = s_i
                        break
                capture_step = cap_s if cap_s is not None else (n_steps - 1)
                dest_label = term_basin_id
            else:
                fate = FATE_RETAINED_ORIGIN
                term_node_id = origin_node.node_id
                term_basin_id = origin_basin
                term_cos = origin_cos
                capture_step = None
                dest_label = origin_basin

        fate_counts[fate] += 1
        row = trans_matrix.setdefault(origin_basin, {})
        row[dest_label] = row.get(dest_label, 0) + 1
        raw_outcomes.append({
            "seed_id": traj.seed_id,
            "origin_node_id": traj.origin_node_id,
            "origin_basin_id": origin_basin,
            "fate": fate,
            "terminal_node_id": term_node_id,
            "terminal_basin_id": term_basin_id,
            "terminal_cosine": term_cos,
            "origin_cosine": origin_cos,
            "capture_step": capture_step,
            "min_impedance": min_imp,
            "novel_cluster_id": None,
            "sentinel_verified": sentinel_verified,
        })

    # Connected-component clustering over novel viable attractors
    novel_clusters: List[Dict[str, Any]] = []
    if novel_items:
        m = len(novel_items)
        parent = list(range(m))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(m):
            for j in range(i + 1, m):
                if float(torch.dot(novel_items[i][2], novel_items[j][2]).item()) >= float(novel_cluster_cos_threshold):
                    _union(i, j)

        groups: Dict[int, List[Tuple[int, str, torch.Tensor]]] = {}
        for pos, item in enumerate(novel_items):
            groups.setdefault(_find(pos), []).append(item)

        ordered_groups = sorted(groups.values(), key=lambda g: sorted(x[1] for x in g)[0])
        for c_i, grp in enumerate(ordered_groups):
            cid = f"novel_cluster_{c_i:02d}"
            s_ids = sorted(x[1] for x in grp)
            origins = sorted({raw_outcomes[x[0]]["origin_basin_id"] for x in grp})
            c_mean = torch.stack([x[2] for x in grp], dim=0).mean(dim=0)
            c_unit = _normalize_unit_f64(c_mean, cid)
            mean_cos = sum(float(torch.dot(x[2], c_unit).item()) for x in grp) / len(grp)
            for out_idx, _sid, _vec in grp:
                raw_outcomes[out_idx]["novel_cluster_id"] = cid
            novel_clusters.append({
                "cluster_id": cid,
                "size": len(grp),
                "seed_ids": s_ids,
                "origin_basins": origins,
                "mean_centroid_cosine": round(float(mean_cos), 6),
                "centroid_vector": c_unit.tolist(),
            })

    n_diverged = (
        fate_counts[FATE_CROSS_BASIN_CONVERGENCE]
        + fate_counts[FATE_NOVEL_VIABLE_ATTRACTOR]
        + fate_counts[FATE_UNVERIFIED_NOVEL_CANDIDATE]
        + fate_counts[FATE_CLIFF_OR_COLLAPSE]
    )
    watershed_rate = float(fate_counts[FATE_CROSS_BASIN_CONVERGENCE] / n_diverged) if n_diverged > 0 else 0.0

    return ConvergenceReport(
        schema=CONVERGENCE_REPORT_SCHEMA,
        n_trajectories=len(trajectories),
        fate_counts=fate_counts,
        basin_transition_matrix=trans_matrix,
        watershed_crossing_rate=watershed_rate,
        novel_attractor_clusters=tuple(novel_clusters),
        outcomes=tuple(SeedConvergenceOutcome(**d) for d in raw_outcomes),
    )


def select_next_exploration_candidate(
    atlas: MorphospaceAtlas,
    candidates: Sequence[ExplorationCandidate],
    *,
    min_expected_impedance: Optional[float] = None,
    max_expected_horizon_risk: Optional[float] = None,
    require_sentinel: bool = False,
) -> List[ExplorationRecommendation]:
    """Ranks candidate morphologies by spherical novelty weighted by expected viability."""
    min_z = float(atlas.config.min_viable_impedance if min_expected_impedance is None else min_expected_impedance)
    max_r = float(atlas.config.max_edge_horizon_risk if max_expected_horizon_risk is None else max_expected_horizon_risk)
    mapped_nodes = [atlas.nodes[nid] for nid in sorted(atlas.nodes.keys())]

    recs: List[ExplorationRecommendation] = []
    for cand in candidates:
        vec = _normalize_unit_f64(cand.phenotype_vector, f"candidate.{cand.candidate_id}.phenotype_vector")
        if mapped_nodes:
            dists = [(nid_node.node_id, compute_geodesic_angle(vec, nid_node.phenotype_vector)) for nid_node in mapped_nodes]
            nearest_id, min_angle = min(dists, key=lambda kv: (kv[1], kv[0]))
        else:
            nearest_id, min_angle = "", math.pi

        exp_z = max(0.0, float(cand.expected_impedance))
        exp_r = max(0.0, float(cand.expected_horizon_risk))
        z_norm = min(1.0, exp_z / max(2.0 * max(min_z, 1e-6), 1e-6))
        r_pen = 1.0 / (1.0 + max(0.0, exp_r - 1.0) / max(max_r, 1e-6))
        exp_viability = float(max(0.0, min(1.0, z_norm * r_pen)))

        reasons: List[str] = []
        admissible = True
        if cand.sentinel_passed is False:
            admissible = False
            reasons.append("independent_sentinel_failed")
        elif require_sentinel and cand.sentinel_passed is not True:
            admissible = False
            reasons.append("missing_independent_sentinel_check")
        if exp_z < min_z:
            admissible = False
            reasons.append(f"expected_impedance_below_floor:{exp_z:.3f}<{min_z:.3f}")
        if exp_r > max_r:
            admissible = False
            reasons.append(f"expected_horizon_risk_above_ceiling:{exp_r:.3f}>{max_r:.3f}")
        if admissible:
            reasons.append("novelty_weighted_viability_admissible")
            acq = float(min_angle * exp_viability)
        else:
            acq = 0.0

        recs.append(ExplorationRecommendation(
            candidate_id=cand.candidate_id,
            acquisition_score=acq,
            min_angle_to_atlas_rad=float(min_angle),
            nearest_node_id=nearest_id,
            expected_viability=exp_viability,
            admissible=admissible,
            reasons=tuple(reasons),
        ))

    recs.sort(key=lambda r: (1 if r.admissible else 0, r.acquisition_score, r.min_angle_to_atlas_rad), reverse=True)
    return recs


__all__ = [
    "CONVERGENCE_REPORT_SCHEMA",
    "FATE_CLIFF_OR_COLLAPSE",
    "FATE_CROSS_BASIN_CONVERGENCE",
    "FATE_NOVEL_VIABLE_ATTRACTOR",
    "FATE_RETAINED_ORIGIN",
    "FATE_UNVERIFIED_NOVEL_CANDIDATE",
    "MORPHOSPACE_ATLAS_SCHEMA",
    "MORPHOSPACE_PLAN_SCHEMA",
    "MORPHOSPACE_SIGN_CONTEXT",
    "ConvergenceReport",
    "ExplorationCandidate",
    "ExplorationRecommendation",
    "MorphospaceActionConfig",
    "MorphospaceAtlas",
    "MorphospaceEdge",
    "MorphospaceNode",
    "MorphospacePlan",
    "SeedConvergenceOutcome",
    "SeedTrajectory",
    "analyze_cross_seed_convergence",
    "calibrate_stem_reference_radius",
    "compute_geodesic_angle",
    "compute_transition_action_cost",
    "encode_stem_relative_phenotype",
    "extract_phenotype_signature",
    "select_next_exploration_candidate",
    "sign_morphospace_atlas",
    "verify_morphospace_atlas",
]
