"""
Cryptographically Bound Visual Fidelity Frame Contract (`starbody.vis_frame.v1`).

Provides zero-dependency, UI-free visual metrology exporters and tamper-verification:
  - Perceptually uniform OKLCH + Value-Suppressed Uncertainty Palette (VSUP) encoding.
  - Exact Venna-Kaski Trustworthiness (`T_k`), Continuity (`C_k`), and Kruskal Stress-1
    projection honesty checks flagging 3D dimensional folding (`fidelity_warning`).
  - Canonical `SHA-384` frame sealing and hash-chain verification bound to `starbody.crypto`.
"""

from __future__ import annotations

import hmac
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from smp_core import float64_device, to_float64_safe
from starbody.crypto import StarbodyIntegrityError, compute_digests, strict_json_bytes

VIS_FRAME_FORMAT = "starbody.vis_frame.v1"
PREHENSIVE_TELEMETRY_SCHEMA = "starbody.prehensive_telemetry.v1"

VALID_HELICAL_REGIMES = frozenset({
    "CLOSED_LOOP",
    "OPEN_HELIX",
    "UNRAVELED",
    "ACYCLIC",
    "ECHO_CHAMBER",
    "HEALTHY_HELIX",
    "ADVERSARIAL_DRIFT",
})

ROLE_BASE_HUES_DEG: Dict[str, float] = {
    "planner": 232.0,
    "coordinator": 218.0,
    "hub": 212.0,
    "coder": 192.0,
    "worker": 198.0,
    "auditor": 158.0,
    "verifier": 166.0,
    "agv": 258.0,
    "memory": 286.0,
    "sensor": 176.0,
}


def role_hue_for_name(role: str) -> float:
    """Returns a deterministic CVD-friendly OKLCH base hue in degrees for a role label."""
    key = str(role or "worker").strip().lower()
    if key in ROLE_BASE_HUES_DEG:
        return ROLE_BASE_HUES_DEG[key]
    acc = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key))
    return float(150.0 + (acc % 145))


def oklch_vsup_encode(
    anomaly_energy: float,
    role_hue_deg: float,
    epistemic_confidence: float,
) -> Tuple[float, float, float]:
    """
    Encodes node state in perceptually uniform OKLCH with Value-Suppressed Uncertainty (VSUP):
      - Lightness `L` increases strictly monotonically with `anomaly_energy` in [0.42, 0.88].
      - Chroma `C` increases strictly monotonically with `epistemic_confidence` in [0.03, 0.22],
        desaturating low-observability peers (`black_box` / uncertain).
      - Hue `H` preserves role identity at nominal energy and shifts toward CVD-safe alert amber
        (25 deg) as anomaly energy exceeds 0.25.
    """
    anom = float(anomaly_energy)
    conf = float(epistemic_confidence)
    hue0 = float(role_hue_deg)
    if not (math.isfinite(anom) and math.isfinite(conf) and math.isfinite(hue0)):
        raise ValueError("OKLCH inputs must be finite floats.")

    anom_c = max(0.0, min(1.0, anom))
    conf_c = max(0.0, min(1.0, conf))
    h0 = hue0 % 360.0

    lightness = 0.42 + 0.46 * anom_c
    chroma = 0.03 + 0.19 * conf_c * (0.55 + 0.45 * anom_c)

    blend = max(0.0, min(1.0, (anom_c - 0.25) / 0.75))
    target_alert_hue = 25.0
    delta_h = ((target_alert_hue - h0 + 540.0) % 360.0) - 180.0
    hue = (h0 + blend * delta_h) % 360.0
    return (round(lightness, 6), round(chroma, 6), round(hue, 4))


def _neighbor_ranks(dist_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns `(order_indices, rank_matrix)` of shape `[N, N]` where self-distance is placed at
    column 0 and peer ranks are 1-based (`1..N-1`) with deterministic index tie-breaking.
    """
    n = int(dist_mat.shape[0])
    idx = torch.arange(n, dtype=torch.float64, device=dist_mat.device)
    eps = 1e-11 * (idx.unsqueeze(0) + 1.0)
    work = dist_mat.clone() + eps
    work.fill_diagonal_(-1.0)
    order = torch.argsort(work, dim=1, stable=True)
    ranks = torch.empty_like(order)
    rank_vals = torch.arange(n, dtype=torch.long, device=dist_mat.device).unsqueeze(0).expand(n, n)
    ranks.scatter_(1, order, rank_vals)
    return order, ranks


def compute_projection_fidelity(
    high_dim_dist: torch.Tensor,
    embed_3d: torch.Tensor,
    *,
    k_neighbors: int = 5,
    max_exact_rows: int = 256,
) -> Dict[str, Any]:
    """
    Computes exact Venna-Kaski Trustworthiness (`T_k`), Continuity (`C_k`), and optimal-scale
    Kruskal Stress-1 between high-dimensional sheaf distances and 3D spatial coordinates.
    Sets `fidelity_warning = True` when `T_k < 0.85` or `kruskal_stress > 0.25`.
    """
    if high_dim_dist.ndim != 2 or high_dim_dist.shape[0] != high_dim_dist.shape[1]:
        raise ValueError(f"Expected square [N, N] high_dim_dist, got {tuple(high_dim_dist.shape)}.")
    if embed_3d.ndim != 2 or embed_3d.shape[0] != high_dim_dist.shape[0]:
        raise ValueError(
            f"Expected embed_3d [N, D] matching N={high_dim_dist.shape[0]}, got {tuple(embed_3d.shape)}."
        )

    n = int(high_dim_dist.shape[0])
    if n < 3:
        return {
            "trustworthiness": 1.0,
            "continuity": 1.0,
            "kruskal_stress": 0.0,
            "k_neighbors": 0,
            "fidelity_warning": False,
        }

    f64_dev = float64_device(high_dim_dist.device)
    d_hi = to_float64_safe(high_dim_dist.detach(), f64_dev)
    d_hi = 0.5 * (d_hi + d_hi.T)
    d_hi.fill_diagonal_(0.0)
    d_hi = d_hi.clamp(min=0.0)

    coords = to_float64_safe(embed_3d.detach(), f64_dev)
    d_lo = torch.cdist(coords, coords, p=2.0)
    d_lo.fill_diagonal_(0.0)

    if not bool(torch.isfinite(d_hi).all().item()) or not bool(torch.isfinite(d_lo).all().item()):
        raise ValueError("Non-finite distances encountered in projection fidelity calculation.")

    # Kruskal Stress-1 with optimal global scale alpha
    triu_i, triu_j = torch.triu_indices(n, n, offset=1, device=f64_dev)
    hi_vec = d_hi[triu_i, triu_j]
    lo_vec = d_lo[triu_i, triu_j]
    hi_sq = float(torch.sum(hi_vec * hi_vec).item())
    lo_sq = float(torch.sum(lo_vec * lo_vec).item())
    if hi_sq <= 1e-18 and lo_sq <= 1e-18:
        stress = 0.0
    elif hi_sq <= 1e-18 or lo_sq <= 1e-18:
        stress = 1.0
    else:
        alpha = float(torch.sum(hi_vec * lo_vec).item()) / lo_sq
        resid_sq = float(torch.sum((hi_vec - alpha * lo_vec) ** 2).item())
        stress = min(1.0, math.sqrt(max(0.0, resid_sq) / hi_sq))

    k_eff = min(max(1, int(k_neighbors)), n - 2)
    ord_hi, rank_hi = _neighbor_ranks(d_hi)
    ord_lo, rank_lo = _neighbor_ranks(d_lo)

    if n <= int(max_exact_rows):
        row_idx = torch.arange(n, dtype=torch.long, device=f64_dev)
    else:
        step = max(1, n // int(max_exact_rows))
        row_idx = torch.arange(0, n, step, dtype=torch.long, device=f64_dev)[: int(max_exact_rows)]
    s_rows = int(row_idx.shape[0])

    top_lo = ord_lo[row_idx, 1 : 1 + k_eff]  # [S, k_eff]
    top_hi = ord_hi[row_idx, 1 : 1 + k_eff]  # [S, k_eff]

    ranks_of_lo_in_hi = torch.gather(rank_hi[row_idx], 1, top_lo)
    ranks_of_hi_in_lo = torch.gather(rank_lo[row_idx], 1, top_hi)

    t_pen = torch.sum((ranks_of_lo_in_hi - k_eff).clamp(min=0)).item()
    c_pen = torch.sum((ranks_of_hi_in_lo - k_eff).clamp(min=0)).item()

    if k_eff < (n / 2.0):
        max_pen_row = 0.5 * k_eff * (2 * n - 3 * k_eff - 1)
    else:
        max_pen_row = 0.5 * (n - k_eff) * (n - k_eff - 1)
    denom = max(float(s_rows) * float(max_pen_row), 1e-12)

    trust = max(0.0, min(1.0, 1.0 - float(t_pen) / denom))
    cont = max(0.0, min(1.0, 1.0 - float(c_pen) / denom))
    warn = bool(trust < 0.85 or stress > 0.25)

    return {
        "trustworthiness": round(trust, 6),
        "continuity": round(cont, 6),
        "kruskal_stress": round(stress, 6),
        "k_neighbors": int(k_eff),
        "fidelity_warning": warn,
    }


def _round_vec3(vec: Sequence[float]) -> List[float]:
    if len(vec) != 3:
        raise ValueError(f"Expected 3D vector, got length {len(vec)}.")
    out: List[float] = []
    for val in vec:
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite 3D coordinate: {val!r}")
        out.append(round(fv, 6))
    return out


def _normalize_helical_value(val: Any, path: str, depth: int = 0) -> Any:
    if depth > 4:
        raise StarbodyIntegrityError(f"Helical telemetry nesting too deep at {path}.")
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise StarbodyIntegrityError(f"Non-finite float in helical_telemetry.{path}: {val!r}.")
        return round(val, 6)
    if isinstance(val, str):
        return val
    if isinstance(val, Mapping):
        return {str(k): _normalize_helical_value(v, f"{path}.{k}", depth + 1) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_normalize_helical_value(v, f"{path}[{i}]", depth + 1) for i, v in enumerate(val)]
    raise StarbodyIntegrityError(f"Unsupported type in helical_telemetry.{path}: {type(val).__name__}.")


def _validate_and_normalize_helical_telemetry(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise StarbodyIntegrityError("helical_telemetry must be a JSON object.")
    norm = _normalize_helical_value(dict(raw), "helical_telemetry")
    if "regime" in norm and norm["regime"] is not None:
        reg = str(norm["regime"])
        if reg not in VALID_HELICAL_REGIMES:
            raise StarbodyIntegrityError(
                f"Invalid helical_telemetry.regime {reg!r}; allowed={sorted(VALID_HELICAL_REGIMES)}."
            )
    if "pitch" in norm and norm["pitch"] is not None:
        if isinstance(norm["pitch"], bool) or not isinstance(norm["pitch"], (int, float)):
            raise StarbodyIntegrityError("helical_telemetry.pitch must be a finite number.")
    return norm


def _validate_and_normalize_escalation_telemetry(raw: Any) -> Dict[str, Any]:
    """Validate and normalize optional Gate 4 escalation telemetry for `vis_frame.v1`."""
    from starbody.escalation import VALID_ENVELOPE_ZONES, VALID_ESCALATION_TIERS

    if not isinstance(raw, Mapping):
        raise StarbodyIntegrityError("escalation_telemetry must be a mapping.")

    required_keys = (
        "tier",
        "zone",
        "envelope_clearance",
        "interrupt_human",
        "fatigue_warning",
    )
    for req in required_keys:
        if req not in raw:
            raise StarbodyIntegrityError(f"escalation_telemetry missing required key {req!r}.")

    norm: Dict[str, Any] = {}
    for k, v in sorted(raw.items(), key=lambda kv: str(kv[0])):
        ks = str(k)
        if v is None or isinstance(v, (bool, str)):
            norm[ks] = v
        elif isinstance(v, int):
            norm[ks] = int(v)
        elif isinstance(v, float):
            if not (v == v and abs(v) != float("inf")):
                raise StarbodyIntegrityError(
                    f"escalation_telemetry.{ks} must be a finite float, got {v!r}."
                )
            norm[ks] = float(v)
        elif isinstance(v, (list, tuple)):
            norm[ks] = [item for item in v]
        elif isinstance(v, Mapping):
            norm[ks] = {str(mk): mv for mk, mv in v.items()}
        else:
            norm[ks] = str(v)

    tier = str(norm["tier"])
    if tier not in VALID_ESCALATION_TIERS:
        raise StarbodyIntegrityError(
            f"Invalid escalation_telemetry.tier {tier!r}; allowed={sorted(VALID_ESCALATION_TIERS)}."
        )
    norm["tier"] = tier

    zone = str(norm["zone"])
    if zone not in VALID_ENVELOPE_ZONES:
        raise StarbodyIntegrityError(
            f"Invalid escalation_telemetry.zone {zone!r}; allowed={sorted(VALID_ENVELOPE_ZONES)}."
        )
    norm["zone"] = zone

    clearance = norm["envelope_clearance"]
    if isinstance(clearance, bool) or not isinstance(clearance, (int, float)):
        raise StarbodyIntegrityError(
            "escalation_telemetry.envelope_clearance must be a finite number in [0.0, 1.0]."
        )
    clearance_f = float(clearance)
    if not (0.0 <= clearance_f <= 1.0):
        raise StarbodyIntegrityError(
            f"escalation_telemetry.envelope_clearance must lie in [0.0, 1.0], got {clearance_f}."
        )
    norm["envelope_clearance"] = clearance_f

    for bkey in ("interrupt_human", "fatigue_warning"):
        if not isinstance(norm[bkey], bool):
            raise StarbodyIntegrityError(f"escalation_telemetry.{bkey} must be a boolean.")

    brief_sha = norm.get("brief_sha384")
    if brief_sha is not None:
        if (
            not isinstance(brief_sha, str)
            or len(brief_sha) != 96
            or any(ch not in "0123456789abcdefABCDEF" for ch in brief_sha)
        ):
            raise StarbodyIntegrityError(
                "escalation_telemetry.brief_sha384 must be None or a 96-char hex SHA-384 digest."
            )
        norm["brief_sha384"] = brief_sha.lower()

    return norm


def _validate_and_normalize_prehensive_telemetry(raw: Any) -> Dict[str, Any]:
    """Validate and normalize optional v5.9 prehensive/clockless telemetry for `vis_frame.v1`."""
    if not isinstance(raw, Mapping):
        raise StarbodyIntegrityError("prehensive_telemetry must be a JSON object.")
    norm = _normalize_helical_value(dict(raw), "prehensive_telemetry")
    schema = norm.get("schema")
    if schema is not None and str(schema) != PREHENSIVE_TELEMETRY_SCHEMA:
        raise StarbodyIntegrityError(
            f"Invalid prehensive_telemetry.schema {schema!r}; expected {PREHENSIVE_TELEMETRY_SCHEMA!r}."
        )
    for hex_key in ("prev_sha384", "telemetry_sha384", "head_sha384"):
        hval = norm.get(hex_key)
        if hval is not None:
            if (
                not isinstance(hval, str)
                or len(hval) != 96
                or any(ch not in "0123456789abcdefABCDEF" for ch in hval)
            ):
                raise StarbodyIntegrityError(
                    f"prehensive_telemetry.{hex_key} must be a 96-char hex SHA-384 digest."
                )
            norm[hex_key] = hval.lower()
    return norm


def build_vis_frame(
    *,
    turn_index: int,
    scenario: str,
    nodes: Sequence[Mapping[str, Any]],
    edges: Sequence[Mapping[str, Any]],
    hyperedges: Sequence[Mapping[str, Any]] = (),
    jpact_filaments: Sequence[Mapping[str, Any]] = (),
    metrics: Mapping[str, Any],
    prev_frame_sha384: Optional[str] = None,
    helical_telemetry: Optional[Mapping[str, Any]] = None,
    escalation_telemetry: Optional[Mapping[str, Any]] = None,
    prehensive_telemetry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Constructs a canonical `starbody.vis_frame.v1` frame sealed with `SHA-384(strict_json_bytes)`.
    Rejects non-finite coordinates or unvalidated parameters fail-closed.
    """
    norm_nodes: List[Dict[str, Any]] = []
    for nd in nodes:
        oklch_raw = nd.get("oklch", [0.5, 0.1, 210.0])
        if len(oklch_raw) != 3:
            raise ValueError(f"Node '{nd.get('id')}' must provide 3 OKLCH channels.")
        l_v, c_v, h_v = [float(x) for x in oklch_raw]
        if not (math.isfinite(l_v) and math.isfinite(c_v) and math.isfinite(h_v)):
            raise ValueError(f"Non-finite OKLCH value on node '{nd.get('id')}'.")
        norm_nodes.append(
            {
                "id": str(nd["id"]),
                "role": str(nd.get("role", "worker")),
                "observability": str(nd.get("observability", "white_box")),
                "epistemic_confidence": round(max(0.0, min(1.0, float(nd.get("epistemic_confidence", 1.0)))), 6),
                "anomaly_energy": round(max(0.0, min(1.0, float(nd.get("anomaly_energy", 0.0)))), 6),
                "oklch": [round(l_v, 6), round(c_v, 6), round(h_v, 4)],
                "pos_spectral": _round_vec3(nd["pos_spectral"]),
                "pos_role": _round_vec3(nd.get("pos_role", nd["pos_spectral"])),
                "pos_jspace": _round_vec3(nd.get("pos_jspace", nd["pos_spectral"])),
                "sheaf_energy": round(float(nd.get("sheaf_energy", 0.0)), 6),
                "byzantine_score": round(float(nd.get("byzantine_score", 0.0)), 6),
                "conformal_p": round(max(0.0, min(1.0, float(nd.get("conformal_p", 1.0)))), 6),
                "containment_stage": str(nd.get("containment_stage", "nominal")),
            }
        )

    norm_edges: List[Dict[str, Any]] = []
    for ed in edges:
        norm_edges.append(
            {
                "src": str(ed["src"]),
                "dst": str(ed["dst"]),
                "weight": round(float(ed.get("weight", 1.0)), 6),
                "conductance": round(float(ed.get("conductance", 1.0)), 6),
                "sheaf_frustration": round(float(ed.get("sheaf_frustration", 0.0)), 6),
                "magnetic_phase": round(float(ed.get("magnetic_phase", 0.0)), 6),
                "is_topological_surprise": bool(ed.get("is_topological_surprise", False)),
                "signed_provenance": bool(ed.get("signed_provenance", False)),
            }
        )

    norm_hyperedges: List[Dict[str, Any]] = []
    for he in hyperedges:
        norm_hyperedges.append(
            {
                "id": str(he["id"]),
                "store_type": str(he.get("store_type", "shared_memory")),
                "centroid_spectral": _round_vec3(he.get("centroid_spectral", [0.0, 0.0, 0.0])),
                "members": [str(m) for m in he.get("members", ())],
                "taint_score": round(max(0.0, min(1.0, float(he.get("taint_score", 0.0)))), 6),
            }
        )

    norm_filaments: List[Dict[str, Any]] = []
    for fil in jpact_filaments:
        norm_filaments.append(
            {
                "src": str(fil["src"]),
                "dst": str(fil["dst"]),
                "relational_score": round(float(fil.get("relational_score", 0.0)), 6),
                "z_score": round(float(fil.get("z_score", 0.0)), 4),
                "stealth_ratio": round(float(fil.get("stealth_ratio", 0.0)), 6),
            }
        )

    body: Dict[str, Any] = {
        "format": VIS_FRAME_FORMAT,
        "turn_index": int(turn_index),
        "scenario": str(scenario),
        "zero_synthetic_distortion": True,
        "prev_frame_sha384": str(prev_frame_sha384) if prev_frame_sha384 is not None else None,
        "nodes": norm_nodes,
        "edges": norm_edges,
        "hyperedges": norm_hyperedges,
        "jpact_filaments": norm_filaments,
        "metrics": dict(metrics),
    }
    if helical_telemetry is not None:
        body["helical_telemetry"] = _validate_and_normalize_helical_telemetry(helical_telemetry)
    if escalation_telemetry is not None:
        body["escalation_telemetry"] = _validate_and_normalize_escalation_telemetry(
            escalation_telemetry
        )
    if prehensive_telemetry is not None:
        body["prehensive_telemetry"] = _validate_and_normalize_prehensive_telemetry(
            prehensive_telemetry
        )
    digest = compute_digests(strict_json_bytes(body))["sha384"]
    body["frame_sha384"] = digest
    return body


def verify_vis_frame(
    frame: Mapping[str, Any],
    *,
    expected_prev_sha384: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verifies a `starbody.vis_frame.v1` frame fail-closed:
      - Format equality (`starbody.vis_frame.v1`) and `zero_synthetic_distortion is True`.
      - Chain continuity (`prev_frame_sha384 == expected_prev_sha384` when supplied).
      - Finite 3D coordinates & valid OKLCH gamut ranges (`L in [0, 1]`, `C in [0, 0.5]`, `H in [0, 360)`).
      - Constant-time `SHA-384` canonical digest verification.
    """
    if frame.get("format") != VIS_FRAME_FORMAT:
        raise StarbodyIntegrityError(f"Unsupported vis_frame format: {frame.get('format')!r}.")
    if frame.get("zero_synthetic_distortion") is not True:
        raise StarbodyIntegrityError("Visual frame violates zero_synthetic_distortion contract.")

    if expected_prev_sha384 is not None and frame.get("prev_frame_sha384") != expected_prev_sha384:
        raise StarbodyIntegrityError(
            f"Visual frame chain mismatch: expected prev_frame_sha384={expected_prev_sha384!r}, "
            f"got {frame.get('prev_frame_sha384')!r}."
        )

    nodes = frame.get("nodes")
    if not isinstance(nodes, Sequence) or isinstance(nodes, (str, bytes)):
        raise StarbodyIntegrityError("Visual frame missing `nodes` list.")
    for nd in nodes:
        if not isinstance(nd, Mapping):
            raise StarbodyIntegrityError("Malformed node entry in visual frame.")
        for key in ("pos_spectral", "pos_role", "pos_jspace"):
            vec = nd.get(key)
            if not isinstance(vec, Sequence) or len(vec) != 3 or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vec
            ):
                raise StarbodyIntegrityError(f"Invalid 3D coordinates `{key}` on node {nd.get('id')!r}.")
        oklch = nd.get("oklch")
        if not isinstance(oklch, Sequence) or len(oklch) != 3:
            raise StarbodyIntegrityError(f"Invalid OKLCH triplet on node {nd.get('id')!r}.")
        l_v, c_v, h_v = [float(x) for x in oklch]
        if not (0.0 <= l_v <= 1.0 and 0.0 <= c_v <= 0.5 and 0.0 <= h_v < 360.0):
            raise StarbodyIntegrityError(f"OKLCH out of bounds on node {nd.get('id')!r}: {oklch!r}.")

    claimed_sha = str(frame.get("frame_sha384", ""))
    if len(claimed_sha) != 96:
        raise StarbodyIntegrityError("Visual frame missing valid 96-hex `frame_sha384`.")

    has_helical = "helical_telemetry" in frame and frame["helical_telemetry"] is not None
    if has_helical:
        _validate_and_normalize_helical_telemetry(frame["helical_telemetry"])
    has_escalation = (
        "escalation_telemetry" in frame and frame["escalation_telemetry"] is not None
    )
    if has_escalation:
        _validate_and_normalize_escalation_telemetry(frame["escalation_telemetry"])
    has_prehensive = (
        "prehensive_telemetry" in frame and frame["prehensive_telemetry"] is not None
    )
    if has_prehensive:
        _validate_and_normalize_prehensive_telemetry(frame["prehensive_telemetry"])

    unsigned = {k: v for k, v in frame.items() if k != "frame_sha384"}
    computed_sha = compute_digests(strict_json_bytes(unsigned))["sha384"]
    if not hmac.compare_digest(computed_sha, claimed_sha):
        raise StarbodyIntegrityError("Visual frame SHA-384 verification failed (tampered telemetry).")

    return {
        "verified": True,
        "format": VIS_FRAME_FORMAT,
        "turn_index": int(frame["turn_index"]),
        "node_count": len(nodes),
        "frame_sha384": claimed_sha,
        "has_helical_telemetry": has_helical,
        "has_escalation_telemetry": has_escalation,
        "has_prehensive_telemetry": has_prehensive,
    }


__all__ = [
    "PREHENSIVE_TELEMETRY_SCHEMA",
    "ROLE_BASE_HUES_DEG",
    "VALID_HELICAL_REGIMES",
    "VIS_FRAME_FORMAT",
    "build_vis_frame",
    "compute_projection_fidelity",
    "oklch_vsup_encode",
    "role_hue_for_name",
    "verify_vis_frame",
]
