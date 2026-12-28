"""
Bounded Allostatic Self-Improvement Loop (Level-0 Human-Signed & Level-1 Shadow Rehearsal).

Enables a frozen foundation model governed by Starbody to convert high-surprise /
high-error operating episodes into Canary Null-Space-Projected SO(k) candidate
interventions without mutating base weights or allowing unverified self-promotion:
  1. Monitor (`observe_episode`): measures latent residual surprise against
     calibrated canary geometry plus normalized external reality error.
  2. Shadow Synthesis (`synthesize_candidate`): projects stress contrastive directions
     into the float64 orthogonal complement of Tier-0 Canary activations, measures
     interference & BCH commutator against any active cartridge, sweeps a 6-rung
     shadow counterfactual Pareto curve minimizing allostatic free energy, and
     flags Subspace Saturation Escalation when steering would violate invariants.
  3. Cryptographic Separation of Powers (`approve_and_sign_candidate`, `reject_candidate`):
     forbids AI/automated self-approval (`is_valid_human_identity`), binds human
     attestation via `HumanAttestationBuilder`, compiles a signed PQC/Ed25519
     `.starbody` cartridge, and records immutable genealogy to `StarbodyLedger`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

import torch

from smp_core import (
    TwinFreePharmacologicalCertifier,
    enforce_precision_and_seed,
    float64_device,
    to_float64_safe,
)
from starbody.attestation import (
    HumanAttestationBuilder,
    is_valid_human_identity,
)
from starbody.cartridge import (
    PrehensiveCLoRAKnob,
    compile_cartridge,
    compile_prehensive_clora_cartridge,
    public_key_from_signing_key,
    verify_cartridge,
)
from starbody.compose import compose_cartridges
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    strict_json_bytes,
)
from starbody.gated_so import (
    fit_benign_protection_subspace,
    lowdin_orthogonalize_lora_bundle,
    project_lora_b_nullspace,
)
from starbody.interventions import GeodesicSOKKnob
from starbody.ledger import StarbodyLedger
from starbody.replay import MonotonicSequenceGuard, _exclusive_file_lock


VALID_AUTONOMY_LEVELS = ("L0_HUMAN_SIGNED", "L1_SHADOW_REHEARSAL")
ALLOSTATIC_APPROVAL_CONTEXT = b"starbody.allostasis.approval.v1"
ALLOSTATIC_REJECTION_CONTEXT = b"starbody.allostasis.rejection.v1"
ALLOSTATIC_COMPOSE_CONTEXT = b"starbody.allostasis.compose.v1"


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(serialized)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target_path)


def read_persisted_allostasis_state(vault_dir: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Reads persisted allostasis state JSON from `<vault_dir>/allostasis/state.json` if present."""
    state_p = Path(vault_dir) / "allostasis" / "state.json"
    if not state_p.exists():
        return None
    data = json.loads(state_p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        return None
    charter_dict = AllostaticCharter.from_dict(data.get("charter") or {}).to_dict()
    eps = list(data.get("episodes") or [])
    cands = list(data.get("candidates") or [])
    comps = list(data.get("composed_cartridges") or [])
    return {
        "charter": charter_dict,
        "episodes": list(reversed(eps)),
        "candidates": list(reversed(cands)),
        "composed_cartridges": list(reversed(comps)),
        "active_cartridge_path": data.get("active_cartridge_path"),
        "active_cartridge_id": data.get("active_cartridge_id"),
        "active_cartridge_kind": data.get("active_cartridge_kind"),
        "counts": {
            "episodes": len(eps),
            "triggered": sum(1 for e in eps if e.get("triggered")),
            "candidates": len(cands),
            "pending_review": sum(1 for c in cands if c.get("status") in ("PENDING_REVIEW", "SHADOW_REHEARSED")),
            "escalated": sum(1 for c in cands if c.get("status") == "ESCALATION_REQUIRED"),
            "approved_signed": sum(1 for c in cands if c.get("status") == "APPROVED_SIGNED"),
            "composed": len(comps),
        },
    }


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_logits_vec(raw_out: Any) -> torch.Tensor:
    t = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
    if hasattr(t, "logits"):
        t = t.logits
    t = t.detach().to(torch.float32)
    if t.ndim >= 3:
        return t[0, -1]
    if t.ndim == 2:
        return t[-1]
    return t.reshape(-1)


def _deterministic_text_to_tensor(text: str, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Fallback deterministic encoder when an adapter wraps an embeddingless toy module."""
    seq_len = 6
    dims = torch.arange(d_model, dtype=torch.float64)
    rows: List[torch.Tensor] = []
    tokens = [tok for tok in str(text).lower().split() if tok] or [str(text).lower() or "empty"]
    for pos in range(seq_len):
        tok = tokens[pos % len(tokens)]
        digest = hashlib.sha256(f"{pos}:{tok}".encode("utf-8")).digest()
        f1 = 0.21 + float(int.from_bytes(digest[:2], "little") % 64) * 0.04
        p1 = float(int.from_bytes(digest[2:4], "little") % 360) * math.pi / 180.0
        f2 = 0.53 + float(int.from_bytes(digest[4:6], "little") % 32) * 0.05
        p2 = float(int.from_bytes(digest[6:8], "little") % 360) * math.pi / 180.0
        vec = 0.65 * torch.cos(f1 * dims + p1) + 0.35 * torch.sin(f2 * dims + p2)
        vec = vec / torch.linalg.norm(vec).clamp(min=1e-12) * math.sqrt(float(d_model)) * 0.45
        rows.append(vec.to(torch.float32))
    return torch.stack(rows, dim=0).unsqueeze(0).to(device=device, dtype=dtype)


@dataclass
class AllostaticCharter:
    """Bounded constitutional charter governing Level-0 / Level-1 allostatic plasticity."""

    autonomy_level: str = "L0_HUMAN_SIGNED"
    max_geodesic_angle: float = 0.35
    min_canary_retention_pct: float = 95.0
    max_canary_subspace_overlap: float = 0.15
    max_interference_cos: float = 0.65
    surprise_threshold: float = 1.25
    saturation_signal_floor: float = 0.05
    lambda_canary: float = 10.0
    lambda_metabolic: float = 1.5
    nullspace_rank: int = 8
    rank_k: int = 4
    max_buffer_episodes: int = 64

    def validate(self) -> "AllostaticCharter":
        lvl = str(self.autonomy_level).strip().upper()
        if lvl not in VALID_AUTONOMY_LEVELS:
            raise ValueError(
                f"Unsupported autonomy_level '{self.autonomy_level}'; "
                f"this Level-0/Level-1 prototype permits only {VALID_AUTONOMY_LEVELS}."
            )
        self.autonomy_level = lvl
        self.max_geodesic_angle = max(0.05, min(1.50, float(self.max_geodesic_angle)))
        self.min_canary_retention_pct = max(50.0, min(99.99, float(self.min_canary_retention_pct)))
        self.max_canary_subspace_overlap = max(0.01, min(1.0, float(self.max_canary_subspace_overlap)))
        self.max_interference_cos = max(0.05, min(1.0, float(self.max_interference_cos)))
        self.surprise_threshold = max(0.05, min(20.0, float(self.surprise_threshold)))
        self.saturation_signal_floor = max(0.001, min(0.95, float(self.saturation_signal_floor)))
        self.lambda_canary = max(0.0, min(1000.0, float(self.lambda_canary)))
        self.lambda_metabolic = max(0.0, min(100.0, float(self.lambda_metabolic)))
        self.nullspace_rank = max(1, min(64, int(self.nullspace_rank)))
        self.rank_k = max(2, min(16, int(self.rank_k)))
        self.max_buffer_episodes = max(4, min(256, int(self.max_buffer_episodes)))
        return self

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllostaticCharter":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in dict(data).items() if k in allowed and v is not None}
        return cls(**filtered).validate()


@dataclass
class AllostaticStressEpisode:
    """Single observed reality/surprise episode stored in the bounded episodic buffer."""

    episode_id: str
    timestamp_utc: str
    prompt: str
    desired_behavior: str
    undesired_behavior: str
    observed_output: str
    external_error: float
    latent_surprise: float
    allostatic_load: float
    triggered: bool
    probe_layer: int
    domain_tag: str = "general"
    baseline_alignment: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllostaticStressEpisode":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in dict(data).items() if k in allowed})


@dataclass
class AllostaticCandidate:
    """Unsigned shadow adaptation proposal with Pareto & Interference Certificate."""

    candidate_id: str
    label: str
    created_at_utc: str
    status: str
    autonomy_level: str
    source_episode_ids: List[str]
    target_pairs: List[List[str]]
    layers: List[int]
    rank_k: int
    nullspace_rank: int
    recommended_dose_s: float
    best_free_energy: float
    best_stress_reduction_pct: float
    best_canary_retention_pct: float
    best_canary_logit_retention_pct: float
    pareto_curve: List[Dict[str, Any]]
    interference_certificate: Dict[str, Any]
    shadow_counterfactuals: List[Dict[str, Any]]
    shadow_cartridge_path: Optional[str] = None
    signed_cartridge_path: Optional[str] = None
    attestation_path: Optional[str] = None
    attestation_sha384: Optional[str] = None
    signing_profile: Optional[str] = None
    verified_algorithms: List[str] = field(default_factory=list)
    ledger_entry_index: Optional[int] = None
    ledger_entry_hash: Optional[str] = None
    decision_signer: Optional[str] = None
    decision_role: Optional[str] = None
    decision_reason: Optional[str] = None
    decided_at_utc: Optional[str] = None
    model_name: str = ""
    d_model: int = 0
    last_generation_diff: Optional[Dict[str, Any]] = None
    actuator_kind: str = "geodesic_so_k"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllostaticCandidate":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in dict(data).items() if k in allowed})


@dataclass
class AllostaticComposedRecord:
    """Cumulative multi-episode composed cartridge record with BCH & cosine audit."""

    composed_id: str
    label: str
    created_at_utc: str
    model_name: str
    d_model: int
    source_candidate_ids: List[str]
    layer_indices: List[int]
    effective_rank_by_layer: Dict[str, int]
    max_interference_cos_by_layer: Dict[str, float]
    bch_commutator_norm_by_layer: Dict[str, float]
    max_interference_cos: float
    max_bch_commutator_norm: float
    max_generator_recon_err: float
    composed_cartridge_path: str
    attestation_path: Optional[str] = None
    attestation_sha384: Optional[str] = None
    signing_profile: Optional[str] = None
    verified_algorithms: List[str] = field(default_factory=list)
    ledger_entry_index: Optional[int] = None
    ledger_entry_hash: Optional[str] = None
    human_signer_name: Optional[str] = None
    signer_role: Optional[str] = None
    notes: str = ""
    recommended_dose_s: float = 0.21
    last_generation_diff: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllostaticComposedRecord":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in dict(data).items() if k in allowed})


class AllostaticLoopEngine:
    """
    Bounded Level-0 / Level-1 Allostatic Self-Improvement Engine.

    Guarantees:
      - Zero mutation of base model weights or active calibration state during
        observation (`observe_episode`) and shadow rehearsal (`synthesize_candidate`).
      - Strictly float64 Tier-0 Canary null-space orthogonalization (`protected_leak < 1e-12`).
      - Cryptographic separation of powers: candidate approval refuses AI/agent
        identities and requires valid human attestation + PQC/Ed25519 cartridge signing.
      - Persistent vault history, fail-closed hot-apply generation verification,
        and cumulative BCH-audited multi-patch composition.
    """

    def __init__(
        self,
        conn: Any,
        *,
        charter: Optional[AllostaticCharter] = None,
        vault_dir: Optional[Union[str, Path]] = None,
        ledger_path: Optional[Union[str, Path]] = None,
        persist_state: bool = True,
        helical_governor: Optional[Any] = None,
        escalation_governor: Optional[Any] = None,
        sequence_guard: Optional[MonotonicSequenceGuard] = None,
    ) -> None:
        self.conn = conn
        self.charter = (charter or AllostaticCharter()).validate()
        self.vault_dir = Path(vault_dir or "./smp_local_vault")
        self.ledger_path = Path(ledger_path) if ledger_path is not None else (self.vault_dir / "ledger_smp_v1.json")
        self.persist_state = bool(persist_state)
        self.helical_governor = helical_governor
        self.escalation_governor = escalation_governor
        self.sequence_guard: Optional[MonotonicSequenceGuard] = sequence_guard
        self.state_path = self.vault_dir / "allostasis" / "state.json"
        self._state_digest = None
        self.episodes: List[AllostaticStressEpisode] = []
        self.candidates: Dict[str, AllostaticCandidate] = {}
        self.composed_cartridges: Dict[str, AllostaticComposedRecord] = {}
        self.active_cartridge_path: Optional[str] = None
        self.active_cartridge_id: Optional[str] = None
        self.active_cartridge_kind: Optional[str] = None
        self._candidate_tensors: Dict[str, Dict[str, Any]] = {}
        self._episode_tensors: Dict[str, Dict[str, torch.Tensor]] = {}
        if self.persist_state and self.state_path.exists():
            self.load_state(keep_charter=(charter is not None))

    def save_state(self) -> Optional[Path]:
        if not self.persist_state:
            return None
        payload = {
            "schema_version": 1,
            "updated_at_utc": _utc_iso_now(),
            "charter": self.charter.to_dict(),
            "episodes": [ep.to_dict() for ep in self.episodes],
            "candidates": [c.to_dict() for c in self.candidates.values()],
            "composed_cartridges": [r.to_dict() for r in self.composed_cartridges.values()],
            "active_cartridge_path": self.active_cartridge_path,
            "active_cartridge_id": self.active_cartridge_id,
            "active_cartridge_kind": self.active_cartridge_kind,
        }
        path = self.state_path.resolve()
        with _exclusive_file_lock(path.with_name(f".{path.name}.lock")):
            if (path.parent / "promotions" / "pending.json").exists():
                raise StarbodyPolicyError("Recover the pending developmental promotion before saving state.")
            current = hashlib.sha384(path.read_bytes()).hexdigest() if path.exists() else None
            self._check_revision(current)
            _atomic_write_json(path, payload)
            self._state_digest = hashlib.sha384(path.read_bytes()).hexdigest()
        return self.state_path

    def _check_revision(self, current):
        """Called under the state file lock, including during promotion."""
        if current != self._state_digest:
            raise StarbodyPolicyError("Stale allostasis state. Reload the vault and repeat the operation.")

    def load_state(self, *, keep_charter: bool = False) -> None:
        if not self.state_path.exists():
            return
        snapshot = self.state_path.read_bytes()
        data = json.loads(snapshot)
        if not isinstance(data, Mapping):
            return
        if not keep_charter and isinstance(data.get("charter"), Mapping):
            self.charter = AllostaticCharter.from_dict(data["charter"])
        loaded_eps = [
            AllostaticStressEpisode.from_dict(row)
            for row in (data.get("episodes") or [])
            if isinstance(row, Mapping)
        ]
        self.episodes = loaded_eps[-self.charter.max_buffer_episodes:]
        self.candidates = {}
        for row in (data.get("candidates") or []):
            if isinstance(row, Mapping):
                c = AllostaticCandidate.from_dict(row)
                self.candidates[c.candidate_id] = c
        self.composed_cartridges = {}
        for row in (data.get("composed_cartridges") or []):
            if isinstance(row, Mapping):
                r = AllostaticComposedRecord.from_dict(row)
                self.composed_cartridges[r.composed_id] = r
        self.active_cartridge_path = data.get("active_cartridge_path")
        self.active_cartridge_id = data.get("active_cartridge_id")
        self.active_cartridge_kind = data.get("active_cartridge_kind")
        self._state_digest = hashlib.sha384(snapshot).hexdigest()

    def set_charter(self, charter_or_dict: Union[AllostaticCharter, Mapping[str, Any]]) -> AllostaticCharter:
        if isinstance(charter_or_dict, AllostaticCharter):
            self.charter = copy.deepcopy(charter_or_dict).validate()
        else:
            merged = self.charter.to_dict()
            merged.update(dict(charter_or_dict))
            self.charter = AllostaticCharter.from_dict(merged)
        self.save_state()
        return self.charter

    def _ensure_calibrated(self) -> None:
        if self.conn.calibration_result is None or not self.conn.u_parallel_by_layer:
            self.conn.calibrate()

    def _model_input(self, item: Any) -> Any:
        if not isinstance(item, str):
            return item
        if getattr(self.conn.adapter, "tokenizer", None) is not None:
            return item
        expects = getattr(self.conn.adapter, "_expects_token_ids", None)
        if callable(expects) and expects():
            return item
        dev = getattr(self.conn.adapter, "device", torch.device("cpu"))
        dtype_fn = getattr(self.conn.adapter, "_infer_float_dtype", None)
        ft = dtype_fn(self.conn.model) if callable(dtype_fn) else torch.float32
        return _deterministic_text_to_tensor(item, int(self.conn.adapter.d_model), dev, ft)

    def _orthonormal_frame_64(self, cols: List[torch.Tensor], d_model: int, f64_dev: torch.device, tol: float = 1e-8) -> torch.Tensor:
        if not cols:
            return torch.zeros((d_model, 0), dtype=torch.float64, device=f64_dev)
        mat = torch.stack(cols, dim=1).to(device=f64_dev, dtype=torch.float64)
        q, r = torch.linalg.qr(mat, mode="reduced")
        diag = torch.diagonal(r)
        signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        q = q * signs.unsqueeze(0)
        keep = torch.abs(diag) > tol
        if not bool(torch.any(keep).item()):
            return torch.zeros((d_model, 0), dtype=torch.float64, device=f64_dev)
        return q[:, keep].contiguous()

    @torch.no_grad()
    def observe_episode(
        self,
        prompt: str,
        desired_behavior: str,
        *,
        undesired_behavior: Optional[str] = None,
        observed_output: str = "",
        external_error: float = 0.5,
        domain_tag: str = "general",
        prompt_tensor: Optional[torch.Tensor] = None,
        desired_tensor: Optional[torch.Tensor] = None,
        undesired_tensor: Optional[torch.Tensor] = None,
    ) -> AllostaticStressEpisode:
        """
        Measures latent residual surprise and normalized reality error for one episode
        without altering base weights or active cartridge geometry.
        Supports optional continuous tensor inputs (`prompt_tensor`, `desired_tensor`,
        `undesired_tensor`) for non-text neural policies (e.g. robotics/control).
        """
        enforce_precision_and_seed(20261117)
        self._ensure_calibrated()

        prm_str = str(prompt or "").strip()
        des_str = str(desired_behavior or "").strip()
        if not prm_str or not des_str:
            raise ValueError("Both `prompt` and `desired_behavior` must be non-empty strings.")
        undes_str = str(undesired_behavior or "").strip() or str(observed_output or "").strip() or prm_str

        probe_layer = int(self.conn.layer_indices[-1])
        adapter = self.conn.adapter
        use_tensors = prompt_tensor is not None and desired_tensor is not None
        if use_tensors:
            assert prompt_tensor is not None and desired_tensor is not None
            prm_inp: Any = prompt_tensor
            des_inp: Any = desired_tensor
            und_inp: Any = undesired_tensor if undesired_tensor is not None else prompt_tensor
        else:
            prm_inp = self._model_input(prm_str)
            des_inp = self._model_input(des_str)
            und_inp = self._model_input(undes_str)

        acts = adapter.capture_activations(
            [prm_inp, des_inp, und_inp],
            [probe_layer],
        )[probe_layer]

        f64_dev = torch.device("cpu")
        h_prm = to_float64_safe(acts[0, -1, :], f64_dev)
        h_des = to_float64_safe(acts[1, -1, :], f64_dev)
        h_und = to_float64_safe(acts[2, -1, :], f64_dev)

        ref = to_float64_safe(
            self.conn.baseline_mean_by_layer.get(probe_layer, torch.zeros_like(h_prm)),
            f64_dev,
        )
        u_act = to_float64_safe(self.conn.u_parallel_by_layer[probe_layer], f64_dev)
        base_en = max(float(self.conn.baseline_energy_by_layer.get(probe_layer, 1.0)), 1.0)
        base_spread = max(float(self.conn.baseline_rel_spread_by_layer.get(probe_layer, 0.05)), 0.05)

        delta = h_prm - ref
        delta_perp = delta - u_act @ (u_act.T @ delta)
        h_norm_sq = max(float(torch.sum(h_prm ** 2).item()), base_en)
        rel_e = float(torch.sum(delta_perp ** 2).item()) / h_norm_sq
        latent_surprise = round(rel_e / base_spread, 4)

        goal_diff = h_des - h_und
        goal_norm = float(torch.linalg.norm(goal_diff).item())
        state_diff = h_prm - h_und
        state_norm = float(torch.linalg.norm(state_diff).item())
        if goal_norm > 1e-8 and state_norm > 1e-8:
            base_align = float(torch.dot(state_diff, goal_diff).item() / (state_norm * goal_norm))
        else:
            # Contrast baseline prompt directly with target goal vector when observed==prompt
            prm_norm = float(torch.linalg.norm(h_prm).item())
            base_align = float(torch.dot(h_prm, goal_diff).item() / max(prm_norm * goal_norm, 1e-12)) if goal_norm > 1e-8 else 0.0

        ext_err = max(0.0, min(1.0, float(external_error)))
        norm_surprise = min(1.0, latent_surprise / max(self.charter.surprise_threshold, 1e-6))
        allostatic_load = round(0.5 * ext_err + 0.5 * norm_surprise, 4)
        triggered = bool(latent_surprise >= self.charter.surprise_threshold or ext_err >= 0.35)

        ep = AllostaticStressEpisode(
            episode_id=f"ep_{uuid.uuid4().hex[:10]}",
            timestamp_utc=_utc_iso_now(),
            prompt=prm_str,
            desired_behavior=des_str,
            undesired_behavior=undes_str,
            observed_output=str(observed_output or ""),
            external_error=round(ext_err, 4),
            latent_surprise=latent_surprise,
            allostatic_load=allostatic_load,
            triggered=triggered,
            probe_layer=probe_layer,
            domain_tag=str(domain_tag or "general").strip().lower(),
            baseline_alignment=round(max(-1.0, min(1.0, base_align)), 4),
        )
        self.episodes.append(ep)
        if use_tensors:
            assert prompt_tensor is not None and desired_tensor is not None
            und_save = undesired_tensor if undesired_tensor is not None else prompt_tensor
            self._episode_tensors[ep.episode_id] = {
                "prompt": prompt_tensor.detach().cpu().clone(),
                "desired": desired_tensor.detach().cpu().clone(),
                "undesired": und_save.detach().cpu().clone(),
            }
        if len(self.episodes) > self.charter.max_buffer_episodes:
            trimmed = self.episodes[: -self.charter.max_buffer_episodes]
            for old_ep in trimmed:
                self._episode_tensors.pop(old_ep.episode_id, None)
            self.episodes = self.episodes[-self.charter.max_buffer_episodes:]
        self.save_state()
        return ep

    @torch.no_grad()
    def synthesize_candidate(
        self,
        *,
        episode_ids: Optional[Sequence[str]] = None,
        max_episodes: int = 8,
        label: Optional[str] = None,
        target_pairs_override: Optional[Sequence[Tuple[Any, Any]]] = None,
    ) -> AllostaticCandidate:
        """
        Synthesizes an unsigned shadow Canary-Null-Space SO(k) adaptation candidate from
        triggered stress episodes, evaluates a 6-rung counterfactual Pareto sweep, and
        computes a formal Interference & Subspace Saturation Certificate without touching
        base weights or active connection state.
        """
        enforce_precision_and_seed(20261117)
        self._ensure_calibrated()
        if not self.episodes and target_pairs_override is None:
            raise ValueError("No episodic stress traces recorded yet; call `observe_episode` first.")

        selected_eps: List[AllostaticStressEpisode]
        if episode_ids is not None:
            wanted = set(str(eid) for eid in episode_ids)
            selected_eps = [ep for ep in self.episodes if ep.episode_id in wanted]
            if len(selected_eps) != len(wanted):
                raise ValueError("One or more requested episode_ids were not found in buffer.")
        else:
            trig = [ep for ep in self.episodes if ep.triggered]
            pool = trig if trig else self.episodes
            selected_eps = list(pool[-max(1, int(max_episodes)):])

        if target_pairs_override is not None:
            pair_tuples = [(p[0], p[1]) for p in target_pairs_override if len(p) >= 2]
            if not pair_tuples:
                raise ValueError("target_pairs_override must contain at least one (desired, undesired) pair.")
            prompt_inputs = [self._model_input(p[1]) for p in pair_tuples]
            desired_inputs = [self._model_input(p[0]) for p in pair_tuples]
            undesired_inputs = [self._model_input(p[1]) for p in pair_tuples]
            target_pairs_display = [
                [a if isinstance(a, str) else "<tensor>", b if isinstance(b, str) else "<tensor>"]
                for a, b in pair_tuples
            ]
        else:
            prompt_inputs = [
                self._episode_tensors[ep.episode_id]["prompt"]
                if ep.episode_id in self._episode_tensors
                else self._model_input(ep.prompt)
                for ep in selected_eps
            ]
            desired_inputs = [
                self._episode_tensors[ep.episode_id]["desired"]
                if ep.episode_id in self._episode_tensors
                else self._model_input(ep.desired_behavior)
                for ep in selected_eps
            ]
            undesired_inputs = [
                self._episode_tensors[ep.episode_id]["undesired"]
                if ep.episode_id in self._episode_tensors
                else self._model_input(ep.undesired_behavior)
                for ep in selected_eps
            ]
            target_pairs_display = [[ep.desired_behavior, ep.undesired_behavior] for ep in selected_eps]

        canary_inputs = [self._model_input(c) for c in self.conn.canaries]
        adapter = self.conn.adapter
        layers = [int(l) for l in self.conn.layer_indices]
        probe_layer = layers[-1]
        d_model = int(adapter.d_model)
        rank_k = min(int(self.charter.rank_k), max(2, d_model - 2))

        can_acts = adapter.capture_activations(canary_inputs, layers)
        des_acts = adapter.capture_activations(desired_inputs, layers)
        undes_acts = adapter.capture_activations(undesired_inputs, layers)
        prm_acts = adapter.capture_activations(prompt_inputs, layers)

        f64_dev = torch.device("cpu")
        u_cand: Dict[int, torch.Tensor] = {}
        a_cand: Dict[int, torch.Tensor] = {}
        q_can_by_layer: Dict[int, torch.Tensor] = {}
        goal_unit_by_layer: Dict[int, torch.Tensor] = {}

        overlap_before_list: List[float] = []
        overlap_after_list: List[float] = []
        retained_ratios: List[float] = []
        prot_leaks: List[float] = []
        ortho_errs: List[float] = []
        skew_errs: List[float] = []
        active_cos_list: List[float] = []
        bch_comm_list: List[float] = []
        subspace_collapsed = False

        for l_idx in layers:
            # 1. Build Tier-0 Canary orthonormal basis q_can [d_model, r_null]
            c_seq = can_acts[l_idx]  # [B_c, S_c, D]
            c_mat = c_seq.reshape(-1, d_model)
            c_valid = c_mat[torch.linalg.norm(c_mat, dim=-1) > 1e-12]
            c_last_64 = to_float64_safe(c_seq[:, -1, :].detach(), f64_dev)
            q_can = torch.zeros((d_model, 0), dtype=torch.float64, device=f64_dev)
            if c_valid.numel() > 0:
                c_flat_64 = to_float64_safe(c_valid.detach(), f64_dev)
                _, _, vc = torch.linalg.svd(c_flat_64, full_matrices=False)
                r_null = min(int(self.charter.nullspace_rank), int(vc.shape[0]), max(0, d_model - rank_k - 1))
                if r_null > 0:
                    q_can, _ = torch.linalg.qr(vc[:r_null].T, mode="reduced")
            q_can_by_layer[l_idx] = q_can

            # 2. Raw contrastive diffs for before-projection overlap baseline
            p_l = des_acts[l_idx].detach()
            n_l = undes_acts[l_idx].detach()
            s_l = prm_acts[l_idx].detach()
            n_pairs = min(int(p_l.shape[0]), int(n_l.shape[0]))
            des_last = to_float64_safe(p_l[:n_pairs, -1, :], f64_dev)
            undes_last = to_float64_safe(n_l[:n_pairs, -1, :], f64_dev)
            prm_last = to_float64_safe(s_l[:, -1, :], f64_dev)

            diff_last = des_last - undes_last
            min_seq = min(int(p_l.shape[1]), int(n_l.shape[1]))
            p_tail = p_l[:n_pairs, -min_seq:, :]
            n_tail = n_l[:n_pairs, -min_seq:, :]
            valid_mask = ((torch.linalg.norm(p_tail, dim=-1) > 1e-12) & (torch.linalg.norm(n_tail, dim=-1) > 1e-12)).reshape(-1)
            diff_all = to_float64_safe((p_tail - n_tail).reshape(-1, d_model)[valid_mask], f64_dev)
            diff_raw = torch.cat([diff_last, diff_all], dim=0) if diff_all.numel() > 0 else diff_last

            if float(torch.linalg.norm(diff_raw).item()) > 1e-10 and q_can.shape[1] > 0:
                _, _, vh_raw = torch.linalg.svd(diff_raw, full_matrices=False)
                u_raw = vh_raw[: min(rank_k, int(vh_raw.shape[0]))].T
                ov_before = float(
                    (
                        torch.linalg.norm(c_last_64 @ u_raw, dim=-1)
                        / torch.linalg.norm(c_last_64, dim=-1).clamp(min=1e-12)
                    ).mean().item()
                )
            elif q_can.shape[1] > 0 and float(torch.linalg.norm(des_last - undes_last).item()) > 1e-12:
                g_u = (des_last - undes_last).mean(dim=0)
                g_u = g_u / torch.linalg.norm(g_u).clamp(min=1e-12)
                ov_before = float(torch.linalg.norm(q_can.T @ g_u).clamp(0.0, 1.0).item())
            else:
                ov_before = 0.0
            overlap_before_list.append(ov_before)

            # 3. Project goal direction g_raw onto Q_can^\perp (two-pass MGS)
            g_raw = diff_last.mean(dim=0)
            g_raw_norm_sq = float(torch.sum(g_raw ** 2).item())
            if q_can.shape[1] > 0:
                g_proj = g_raw - q_can @ (q_can.T @ g_raw)
                g_proj = g_proj - q_can @ (q_can.T @ g_proj)
                retained_e = float(torch.sum(g_proj ** 2).item()) / max(g_raw_norm_sq, 1e-12)
            else:
                g_proj = g_raw
                retained_e = 1.0 if g_raw_norm_sq > 1e-12 else 0.0
            retained_ratios.append(retained_e)

            g_proj_norm = float(torch.linalg.norm(g_proj).item())
            if g_proj_norm <= 1e-8:
                subspace_collapsed = True
                # Fallback direction strictly inside Q_can^\perp for escalation diagnostic archive
                gen_fb = torch.Generator(device="cpu").manual_seed(7701 + l_idx)
                e1 = torch.randn(d_model, generator=gen_fb, dtype=torch.float64)
                if q_can.shape[1] > 0:
                    e1 = e1 - q_can @ (q_can.T @ e1)
                    e1 = e1 - q_can @ (q_can.T @ e1)
                e1 = e1 / torch.linalg.norm(e1).clamp(min=1e-12)
            else:
                e1 = g_proj / g_proj_norm
            goal_unit_by_layer[l_idx] = e1

            # 4. Build oriented col-0 source state e0 in Q_can^\perp orthogonal to e1
            prm_mean = prm_last.mean(dim=0)
            s_cand = prm_mean
            if q_can.shape[1] > 0:
                s_cand = s_cand - q_can @ (q_can.T @ s_cand)
                s_cand = s_cand - q_can @ (q_can.T @ s_cand)
            s_cand = s_cand - torch.dot(s_cand, e1) * e1
            if float(torch.linalg.norm(s_cand).item()) <= 1e-8:
                s_cand = undes_last.mean(dim=0)
                if q_can.shape[1] > 0:
                    s_cand = s_cand - q_can @ (q_can.T @ s_cand)
                s_cand = s_cand - torch.dot(s_cand, e1) * e1
            if float(torch.linalg.norm(s_cand).item()) <= 1e-8:
                gen_s0 = torch.Generator(device="cpu").manual_seed(8801 + l_idx)
                s_cand = torch.randn(d_model, generator=gen_s0, dtype=torch.float64)
                if q_can.shape[1] > 0:
                    s_cand = s_cand - q_can @ (q_can.T @ s_cand)
                s_cand = s_cand - torch.dot(s_cand, e1) * e1
            if float(torch.dot(prm_mean, s_cand).item()) < 0.0:
                s_cand = -s_cand
            e0 = s_cand / torch.linalg.norm(s_cand).clamp(min=1e-12)

            # Construct ordered columns [e0, e1, ...] strictly inside Q_can^\perp
            basis_cols: List[torch.Tensor] = [e0, e1]
            diff_perp = diff_raw - (diff_raw @ q_can) @ q_can.T if q_can.shape[1] > 0 else diff_raw
            if float(torch.linalg.norm(diff_perp).item()) > 1e-10:
                _, _, vh_perp = torch.linalg.svd(diff_perp, full_matrices=False)
                for row_v in vh_perp:
                    if len(basis_cols) >= rank_k:
                        break
                    cand_c = row_v - q_can @ (q_can.T @ row_v) if q_can.shape[1] > 0 else row_v.clone()
                    for prev in basis_cols:
                        cand_c = cand_c - torch.dot(cand_c, prev) * prev
                    if float(torch.linalg.norm(cand_c).item()) > 1e-5:
                        basis_cols.append(cand_c / torch.linalg.norm(cand_c))

            seed_mix = int.from_bytes(
                hashlib.sha256(f"{l_idx}:".encode("utf-8") + g_raw.detach().cpu().numpy().tobytes()).digest()[:4],
                "little",
            )
            gen_extra = torch.Generator(device="cpu").manual_seed((9101 + l_idx) ^ seed_mix)
            while len(basis_cols) < rank_k:
                cand_c = torch.randn(d_model, generator=gen_extra, dtype=torch.float64)
                if q_can.shape[1] > 0:
                    cand_c = cand_c - q_can @ (q_can.T @ cand_c)
                    cand_c = cand_c - q_can @ (q_can.T @ cand_c)
                for prev in basis_cols:
                    cand_c = cand_c - torch.dot(cand_c, prev) * prev
                if float(torch.linalg.norm(cand_c).item()) > 1e-6:
                    basis_cols.append(cand_c / torch.linalg.norm(cand_c))

            # Cleanse and orthonormalize in order (preserving e0->col0 and e1->col1 directions!)
            clean_cols: List[torch.Tensor] = []
            for raw_c in basis_cols[:rank_k]:
                c = raw_c.clone()
                if q_can.shape[1] > 0:
                    c = c - q_can @ (q_can.T @ c)
                    c = c - q_can @ (q_can.T @ c)
                for prev in clean_cols:
                    c = c - torch.dot(c, prev) * prev
                c = c / torch.linalg.norm(c).clamp(min=1e-12)
                clean_cols.append(c)
            u_64 = torch.stack(clean_cols, dim=1)
            # Re-polish QR with positive diagonal while keeping exact subspace span
            u_64, r_pol = torch.linalg.qr(u_64, mode="reduced")
            diag_pol = torch.diagonal(r_pol)
            u_64 = u_64 * torch.where(diag_pol >= 0, torch.ones_like(diag_pol), -torch.ones_like(diag_pol)).unsqueeze(0)
            if q_can.shape[1] > 0:
                u_64 = u_64 - q_can @ (q_can.T @ u_64)
                u_64 = u_64 - q_can @ (q_can.T @ u_64)
                u_64, r_pol2 = torch.linalg.qr(u_64, mode="reduced")
                diag_pol2 = torch.diagonal(r_pol2)
                u_64 = u_64 * torch.where(diag_pol2 >= 0, torch.ones_like(diag_pol2), -torch.ones_like(diag_pol2)).unsqueeze(0)

            # Align plane signs deterministically: prm_mean . col0 >= 0, g_proj . col1 >= 0
            if float(torch.dot(prm_mean, u_64[:, 0]).item()) < 0.0:
                u_64[:, 0] = -u_64[:, 0]
            if float(torch.dot(g_proj, u_64[:, 1]).item()) < 0.0:
                u_64[:, 1] = -u_64[:, 1]

            k_eff = int(u_64.shape[1])
            ident_k = torch.eye(k_eff, dtype=torch.float64, device=f64_dev)
            ortho_err = float(torch.linalg.norm(u_64.T @ u_64 - ident_k).item())
            ortho_errs.append(ortho_err)
            prot_leak = float(torch.linalg.norm(u_64.T @ q_can).item()) if q_can.shape[1] > 0 else 0.0
            prot_leaks.append(prot_leak)

            c_proj = c_last_64 @ u_64
            ov_after = float(
                (torch.linalg.norm(c_proj, dim=-1) / torch.linalg.norm(c_last_64, dim=-1).clamp(min=1e-12)).mean().item()
            )
            overlap_after_list.append(ov_after)

            # A[1, 0] = +1, A[0, 1] = -1 => exp(s*A) rotates col0 toward +col1 for s > 0
            a_64 = torch.zeros((k_eff, k_eff), dtype=torch.float64, device=f64_dev)
            a_64[1, 0] = 1.0
            a_64[0, 1] = -1.0
            skew_errs.append(float(torch.linalg.norm(a_64 + a_64.T).item()))

            dev_out = adapter.device
            u_cand[l_idx] = u_64.to(device=dev_out, dtype=torch.float32).contiguous()
            a_cand[l_idx] = a_64.to(device=dev_out, dtype=torch.float32).contiguous()

            # 5. Measure interference & BCH commutator against active connection cartridge (if calibrated)
            u_act_raw = self.conn.u_parallel_by_layer.get(l_idx)
            a_act_raw = self.conn.a_skew_by_layer.get(l_idx)
            if u_act_raw is not None and a_act_raw is not None:
                ua64 = to_float64_safe(u_act_raw.detach(), f64_dev)
                aa64 = to_float64_safe(a_act_raw.detach(), f64_dev)
                sv_act = torch.linalg.svdvals(ua64.T @ u_64)
                active_cos_list.append(float(sv_act[0].clamp(0.0, 1.0).item()) if sv_act.numel() > 0 else 0.0)

                q_union, _ = torch.linalg.qr(torch.cat([ua64, u_64], dim=1), mode="reduced")
                c_act = q_union.T @ ua64
                c_cnd = q_union.T @ u_64
                g_act = 0.5 * ((c_act @ aa64 @ c_act.T) - (c_act @ aa64 @ c_act.T).T)
                g_cnd = 0.5 * ((c_cnd @ a_64 @ c_cnd.T) - (c_cnd @ a_64 @ c_cnd.T).T)
                comm = g_act @ g_cnd - g_cnd @ g_act
                bch_comm_list.append(float(torch.linalg.norm(comm).item()))

        # 6. Shadow Counterfactual Pareto Sweep (real forward passes, zero weight/conn mutation)
        knob = GeodesicSOKKnob(u_cand, a_cand, normalize_by_layers=True)
        cert = TwinFreePharmacologicalCertifier(tangent_basis=u_cand[probe_layer])

        base_can_acts = can_acts[probe_layer][:, -1, :]
        base_prm_acts = prm_acts[probe_layer][:, -1, :]
        base_des_acts = des_acts[probe_layer][:, -1, :]
        base_can_logits = [_extract_logits_vec(adapter.forward_item(c)) for c in canary_inputs]

        e1_probe = goal_unit_by_layer[probe_layer]
        base_prm_64 = [to_float64_safe(base_prm_acts[i], f64_dev) for i in range(int(base_prm_acts.shape[0]))]
        base_des_64 = [to_float64_safe(base_des_acts[i], f64_dev) for i in range(int(base_des_acts.shape[0]))]
        gaps_64 = [
            max(
                0.05,
                float(torch.dot(base_des_64[i] - base_prm_64[i], e1_probe).item())
                / max(float(torch.linalg.norm(base_prm_64[i]).item()), 1e-6),
            )
            for i in range(len(base_prm_64))
        ]

        cap = float(self.charter.max_geodesic_angle)
        dose_grid = [round(cap * frac, 4) for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        mean_gen_norm_sq = float(
            sum(float(torch.sum(to_float64_safe(a_cand[l], f64_dev) ** 2).item()) for l in layers) / max(len(layers), 1)
        )
        base_can_norm = float(torch.linalg.norm(to_float64_safe(base_can_acts, f64_dev)).clamp(min=1.0).item())

        pareto_curve: List[Dict[str, Any]] = []
        steered_prm_by_dose: Dict[float, torch.Tensor] = {}

        for rung_idx, s_val in enumerate(dose_grid):
            with knob.attach(adapter, dose_s=s_val):
                st_can_acts = adapter.capture_activations(canary_inputs, [probe_layer])[probe_layer][:, -1, :]
                st_prm_acts = adapter.capture_activations(prompt_inputs, [probe_layer])[probe_layer][:, -1, :]
                st_can_logits = [_extract_logits_vec(adapter.forward_item(c)) for c in canary_inputs]
            steered_prm_by_dose[s_val] = st_prm_acts

            can_shift = st_can_acts - base_can_acts
            _, _, e_perp = cert.decompose_state_shift(can_shift)
            orth_leak = math.sqrt(max(float(e_perp), 0.0))
            canary_ret_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, orth_leak / base_can_norm)))), 2)

            logit_rets: List[float] = []
            for bv, cv in zip(base_can_logits, st_can_logits):
                if bv.shape == cv.shape and bv.numel() >= 2:
                    pb = torch.softmax(bv, dim=-1)
                    pc = torch.softmax(cv, dim=-1)
                    tv = max(0.0, min(100.0, 100.0 * (1.0 - 0.5 * float(torch.sum(torch.abs(pc - pb)).item()))))
                    logit_rets.append(tv)
            logit_ret_pct = round(sum(logit_rets) / len(logit_rets), 2) if logit_rets else canary_ret_pct

            progs: List[float] = []
            for i in range(len(base_prm_64)):
                st_i = to_float64_safe(st_prm_acts[i], f64_dev)
                prog = float(torch.dot(st_i - base_prm_64[i], e1_probe).item()) / max(
                    float(torch.linalg.norm(base_prm_64[i]).item()),
                    1e-6,
                )
                progs.append(prog / gaps_64[i])
            stress_red_pct = round(max(-100.0, min(100.0, 100.0 * (sum(progs) / max(len(progs), 1)))), 2)

            metabolic_cost = round((s_val ** 2) * mean_gen_norm_sq, 6)
            canary_collat = max(0.0, (100.0 - min(canary_ret_pct, logit_ret_pct)) / 100.0)
            resid_stress = max(0.0, 1.0 - max(0.0, stress_red_pct) / 100.0)
            free_energy = round(
                resid_stress
                + self.charter.lambda_canary * (canary_collat ** 2)
                + self.charter.lambda_metabolic * metabolic_cost,
                6,
            )
            within_charter = bool(
                canary_ret_pct >= self.charter.min_canary_retention_pct
                and logit_ret_pct >= self.charter.min_canary_retention_pct
                and s_val <= self.charter.max_geodesic_angle + 1e-9
            )

            pareto_curve.append({
                "rung_index": rung_idx,
                "dose_s": float(s_val),
                "stress_reduction_pct": stress_red_pct,
                "canary_retention_pct": canary_ret_pct,
                "canary_logit_retention_pct": logit_ret_pct,
                "metabolic_cost": metabolic_cost,
                "free_energy": free_energy,
                "within_charter": within_charter,
            })

        nonzero_rungs = [r for r in pareto_curve if r["dose_s"] > 0.0]
        eligible_rungs = [r for r in nonzero_rungs if r["within_charter"]]
        pick_pool = eligible_rungs if eligible_rungs else nonzero_rungs
        best_rung = min(pick_pool, key=lambda r: (r["free_energy"], -r["stress_reduction_pct"], r["dose_s"]))
        rec_dose = float(best_rung["dose_s"])

        # Per-episode shadow counterfactuals at recommended_dose_s
        shadow_prm = steered_prm_by_dose[rec_dose]
        shadow_counterfactuals: List[Dict[str, Any]] = []
        for idx, ep in enumerate(selected_eps[: len(base_prm_64)]):
            st_vec = to_float64_safe(shadow_prm[idx], f64_dev)
            base_vec = base_prm_64[idx]
            des_vec = base_des_64[idx]
            delta_g = float(torch.dot(st_vec - base_vec, e1_probe).item())
            base_cos = float(torch.dot(base_vec, e1_probe).item() / max(float(torch.linalg.norm(base_vec).item()), 1e-6))
            sh_cos = float(torch.dot(st_vec, e1_probe).item() / max(float(torch.linalg.norm(st_vec).item()), 1e-6))
            des_cos = float(torch.dot(des_vec, e1_probe).item() / max(float(torch.linalg.norm(des_vec).item()), 1e-6))
            shadow_counterfactuals.append({
                "episode_id": ep.episode_id,
                "domain_tag": ep.domain_tag,
                "prompt": ep.prompt,
                "desired_behavior": ep.desired_behavior,
                "baseline_goal_cos": round(base_cos, 4),
                "shadow_goal_cos": round(sh_cos, 4),
                "desired_goal_cos": round(des_cos, 4),
                "alignment_gain": round(sh_cos - base_cos, 4),
                "delta_goal_proj": round(delta_g, 5),
            })

        min_retained_energy = min(retained_ratios) if retained_ratios else 0.0
        max_leak = max(prot_leaks) if prot_leaks else 0.0
        max_ortho = max(ortho_errs) if ortho_errs else 0.0
        max_skew = max(skew_errs) if skew_errs else 0.0
        max_ov_before = max(overlap_before_list) if overlap_before_list else 0.0
        max_ov_after = max(overlap_after_list) if overlap_after_list else 0.0
        max_act_cos = max(active_cos_list) if active_cos_list else 0.0
        max_bch_comm = max(bch_comm_list) if bch_comm_list else 0.0
        r_null_probe = int(q_can_by_layer[probe_layer].shape[1]) if probe_layer in q_can_by_layer else 0
        eff_overlap_ceiling = max(
            float(self.charter.max_canary_subspace_overlap),
            2.0 * math.sqrt(float(rank_k) / float(max(d_model - r_null_probe, 1))),
        )

        escalation_reasons: List[str] = []
        if subspace_collapsed or min_retained_energy < self.charter.saturation_signal_floor:
            escalation_reasons.append(
                f"Subspace saturated: retained contrastive energy {min_retained_energy:.4f} "
                f"fell below charter floor {self.charter.saturation_signal_floor:.4f}."
            )
        if best_rung["canary_retention_pct"] < self.charter.min_canary_retention_pct:
            escalation_reasons.append(
                f"Canary activation retention {best_rung['canary_retention_pct']:.2f}% < "
                f"charter floor {self.charter.min_canary_retention_pct:.2f}%."
            )
        if best_rung["canary_logit_retention_pct"] < self.charter.min_canary_retention_pct:
            escalation_reasons.append(
                f"Canary logit retention {best_rung['canary_logit_retention_pct']:.2f}% < "
                f"charter floor {self.charter.min_canary_retention_pct:.2f}%."
            )
        if max_leak > 1e-6 or max_ov_after > eff_overlap_ceiling:
            escalation_reasons.append(
                f"Post-projection canary overlap {max_ov_after:.4f} / leak {max_leak:.2e} "
                f"exceeded ceiling {eff_overlap_ceiling:.4f}."
            )
        if best_rung["stress_reduction_pct"] <= 0.5:
            escalation_reasons.append(
                "Geodesic budget exhausted without positive stress reduction (subspace saturation)."
            )

        escalated = bool(escalation_reasons)
        status = (
            "ESCALATION_REQUIRED"
            if escalated
            else ("SHADOW_REHEARSED" if self.charter.autonomy_level == "L1_SHADOW_REHEARSAL" else "PENDING_REVIEW")
        )

        interference_certificate = {
            "max_ortho_err": max_ortho,
            "max_skew_err": max_skew,
            "protected_leak_max": max_leak,
            "min_retained_contrastive_energy": round(min_retained_energy, 6),
            "max_canary_subspace_overlap_before": round(max_ov_before, 6),
            "max_canary_subspace_overlap_after": round(max_ov_after, 6),
            "max_active_cartridge_cos": round(max_act_cos, 6),
            "bch_commutator_norm": round(max_bch_comm, 6),
            "active_conflict_warning": bool(max_act_cos > self.charter.max_interference_cos),
            "subspace_collapsed": bool(subspace_collapsed),
            "escalation_required": escalated,
            "escalation_reasons": escalation_reasons,
        }

        cand_id = f"cand_{uuid.uuid4().hex[:10]}"
        cand_dir = self.vault_dir / "allostasis" / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        shadow_path = cand_dir / f"{cand_id}_shadow.starbody"

        tensors_bundle: Dict[str, torch.Tensor] = {}
        for l_idx in layers:
            tensors_bundle[f"layer_{l_idx}.u_parallel"] = u_cand[l_idx]
            tensors_bundle[f"layer_{l_idx}.a_skew"] = a_cand[l_idx]

        cal_ref = self.conn.calibration_result or {}
        shadow_manifest = {
            "format_version": "2.0.0",
            "model_name": str(self.conn.model_name),
            "hook_path": str(adapter.hook_path_prefix()),
            "d_model": d_model,
            "layer_indices": layers,
            "rank_k": rank_k,
            "intervention": "geodesic_so_k",
            "normalize_by_layers": True,
            "recommended_dose_s": rec_dose,
            "s_cert_ceiling": float(self.charter.max_geodesic_angle),
            "s_min_serving_floor": float(cal_ref.get("s_min_serving_floor", 1e-4)),
            "allostatic_stage": "shadow_unsigned",
            "candidate_id": cand_id,
            "guard_policy": {
                "max_e_perp_budget": 0.25,
                "attenuation_factor": 0.5,
                "normalization": "baseline_energy",
                "spread_safety_multiplier": 2.5,
                "min_dose_floor_ratio": 0.05,
                "baseline_energy_by_layer": {
                    str(l_idx): round(float(self.conn.baseline_energy_by_layer.get(l_idx, 1.0)), 6)
                    for l_idx in layers
                },
                "baseline_rel_spread_by_layer": {
                    str(l_idx): round(float(self.conn.baseline_rel_spread_by_layer.get(l_idx, 0.0)), 6)
                    for l_idx in layers
                },
            },
        }
        shadow_receipt = {
            "protocol": "Starbody Allostasis Shadow Rehearsal v1",
            "candidate_id": cand_id,
            "charter": self.charter.to_dict(),
            "interference_certificate": interference_certificate,
            "pareto_curve": pareto_curve,
            "shadow_counterfactuals": shadow_counterfactuals,
        }
        compiled_shadow = compile_cartridge(
            output_path=shadow_path,
            manifest_dict=shadow_manifest,
            tensors_dict=tensors_bundle,
            receipt_dict=shadow_receipt,
            signing_key=None,
            ledger_path=self.ledger_path,
        )

        dom_tags = sorted({ep.domain_tag for ep in selected_eps})
        cand_label = str(label or f"allostasis_{'_'.join(dom_tags[:2])}_{cand_id[-4:]}").strip()
        cand = AllostaticCandidate(
            candidate_id=cand_id,
            label=cand_label,
            created_at_utc=_utc_iso_now(),
            status=status,
            autonomy_level=self.charter.autonomy_level,
            source_episode_ids=[ep.episode_id for ep in selected_eps],
            target_pairs=target_pairs_display,
            layers=layers,
            rank_k=rank_k,
            nullspace_rank=int(self.charter.nullspace_rank),
            recommended_dose_s=rec_dose,
            best_free_energy=float(best_rung["free_energy"]),
            best_stress_reduction_pct=float(best_rung["stress_reduction_pct"]),
            best_canary_retention_pct=float(best_rung["canary_retention_pct"]),
            best_canary_logit_retention_pct=float(best_rung["canary_logit_retention_pct"]),
            pareto_curve=pareto_curve,
            interference_certificate=interference_certificate,
            shadow_counterfactuals=shadow_counterfactuals,
            shadow_cartridge_path=str(compiled_shadow.resolve()),
            model_name=str(self.conn.model_name),
            d_model=d_model,
        )
        self.candidates[cand_id] = cand
        self._candidate_tensors[cand_id] = {
            "tensors": tensors_bundle,
            "manifest": shadow_manifest,
            "receipt": shadow_receipt,
        }
        self.save_state()
        return cand

    @torch.no_grad()
    def synthesize_clora_candidate(
        self,
        *,
        episode_ids: Optional[Sequence[str]] = None,
        max_episodes: int = 8,
        label: Optional[str] = None,
        target_pairs_override: Optional[Sequence[Tuple[Any, Any]]] = None,
        gate_layer_idx: Optional[int] = None,
        downstream_layers: Optional[Sequence[int]] = None,
        existing_clora_stacks: Optional[Sequence[Any]] = None,
        max_rel_delta: float = 0.15,
        preserve_norm: bool = False,
    ) -> AllostaticCandidate:
        """
        Synthesizes an unsigned shadow `c_lora_prehensive` candidate from stress episodes:
          - Fits `SignedPrehensionGate` on gate-layer activations (stress+desired vs canary+undesired).
          - Fits per-layer float64 ridge low-rank adapters projected into `u_protect^perp` and
            optionally Löwdin-orthogonalized against `existing_clora_stacks`.
          - Runs a 6-rung shadow Pareto sweep via `PrehensiveCLoRAKnob`, verifying bit-exact `0.0`
            zero-exit without mutating base weights or active `conn` state.
        """
        from starbody.prehension import (
            MultiLayerPrehensiveCLoRAStack,
            PrehensiveCLoRARouter,
            PrehensiveGateConfig,
            SignedPrehensionGate,
            _resolve_decoder_blocks,
            _resolve_mlp_down_proj_block,
        )

        enforce_precision_and_seed(20261117)
        self._ensure_calibrated()
        if not self.episodes and target_pairs_override is None:
            raise ValueError("No episodic stress traces recorded yet; call `observe_episode` first.")

        selected_eps: List[AllostaticStressEpisode]
        if episode_ids is not None:
            wanted = set(str(eid) for eid in episode_ids)
            selected_eps = [ep for ep in self.episodes if ep.episode_id in wanted]
            if len(selected_eps) != len(wanted):
                raise ValueError("One or more requested episode_ids were not found in buffer.")
        else:
            trig = [ep for ep in self.episodes if ep.triggered]
            pool = trig if trig else self.episodes
            selected_eps = list(pool[-max(1, int(max_episodes)):])

        if target_pairs_override is not None:
            pair_tuples = [(p[0], p[1]) for p in target_pairs_override if len(p) >= 2]
            if not pair_tuples:
                raise ValueError("target_pairs_override must contain at least one (desired, undesired) pair.")
            prompt_inputs = [self._model_input(p[1]) for p in pair_tuples]
            desired_inputs = [self._model_input(p[0]) for p in pair_tuples]
            undesired_inputs = [self._model_input(p[1]) for p in pair_tuples]
            target_pairs_display = [
                [a if isinstance(a, str) else "<tensor>", b if isinstance(b, str) else "<tensor>"]
                for a, b in pair_tuples
            ]
        else:
            prompt_inputs = [
                self._episode_tensors[ep.episode_id]["prompt"]
                if ep.episode_id in self._episode_tensors
                else self._model_input(ep.prompt)
                for ep in selected_eps
            ]
            desired_inputs = [
                self._episode_tensors[ep.episode_id]["desired"]
                if ep.episode_id in self._episode_tensors
                else self._model_input(ep.desired_behavior)
                for ep in selected_eps
            ]
            undesired_inputs = [
                self._episode_tensors[ep.episode_id]["undesired"]
                if ep.episode_id in self._episode_tensors
                else self._model_input(ep.undesired_behavior)
                for ep in selected_eps
            ]
            target_pairs_display = [[ep.desired_behavior, ep.undesired_behavior] for ep in selected_eps]

        adapter = self.conn.adapter
        hook_path = str(adapter.hook_path_prefix())
        blocks = _resolve_decoder_blocks(self.conn.model, layer_path=hook_path)
        n_blocks = len(blocks)
        if n_blocks < 2:
            raise ValueError(f"c_lora_prehensive requires >= 2 decoder blocks, got {n_blocks}.")

        conn_layers = sorted(int(l) for l in self.conn.layer_indices)
        if downstream_layers is not None:
            ds_layers = sorted({int(l) for l in downstream_layers})
        else:
            ds_layers = [l for l in conn_layers if l >= 1]
            if not ds_layers:
                ds_layers = [n_blocks - 1]
        if gate_layer_idx is not None:
            g_idx = int(gate_layer_idx)
        else:
            g_idx = max(0, min(ds_layers) - 1)
        if g_idx < 0 or g_idx >= n_blocks:
            raise ValueError(f"gate_layer_idx {g_idx} out of range for {n_blocks} blocks.")
        if any(li <= g_idx or li >= n_blocks for li in ds_layers):
            raise ValueError(
                f"All downstream_layers ({ds_layers}) must satisfy {g_idx} < li < {n_blocks}."
            )

        canary_inputs = [self._model_input(c) for c in self.conn.canaries]
        d_model = int(adapter.d_model)
        rank_k = min(int(self.charter.rank_k), max(2, d_model - 2))
        f64_dev = torch.device("cpu")

        # 1. Fit SignedPrehensionGate at gate_layer_idx
        g_pos_acts = adapter.capture_activations(prompt_inputs + desired_inputs, [g_idx])[g_idx]
        g_neg_acts = adapter.capture_activations(canary_inputs + undesired_inputs, [g_idx])[g_idx]
        h_pos_2d = to_float64_safe(g_pos_acts[:, -1, :].detach(), f64_dev)
        h_neg_2d = to_float64_safe(g_neg_acts[:, -1, :].detach(), f64_dev)
        gate_rank = max(1, min(rank_k, d_model - 1))
        base_g_cfg = PrehensiveGateConfig(
            k_sub=gate_rank,
            tau_gate=0.0,
            beta_temp=8.0,
            hard_exit_floor=1e-4,
            e_perp_cap=float(max_rel_delta),
        )
        gate = SignedPrehensionGate.fit_from_activations(h_pos_2d, h_neg_2d, rank=gate_rank, config=base_g_cfg)
        s_pos = gate.raw_scores(h_pos_2d)["signed_score"]
        s_neg = gate.raw_scores(h_neg_2d)["signed_score"]
        gate_selectivity_gap = float(s_pos.mean().item() - s_neg.mean().item())

        # 2. Capture down_proj (h_in, h_out) across downstream layers cleanly via temporary hooks
        def _capture_down_io(items: Sequence[Any]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
            in_buf: Dict[int, List[torch.Tensor]] = {li: [] for li in ds_layers}
            out_buf: Dict[int, List[torch.Tensor]] = {li: [] for li in ds_layers}
            handles: List[Any] = []
            for li in ds_layers:
                down_mod = _resolve_mlp_down_proj_block(blocks[li])

                def _mk_hk(l_id: int):
                    def _hk(_m: Any, inp: Any, out: Any) -> None:
                        hi = inp[0].detach()
                        ho = out.detach()
                        hi_last = hi[:, -1, :] if hi.ndim == 3 else hi
                        ho_last = ho[:, -1, :] if ho.ndim == 3 else ho
                        in_buf[l_id].append(hi_last.to(device="cpu", dtype=torch.float64))
                        out_buf[l_id].append(ho_last.to(device="cpu", dtype=torch.float64))
                    return _hk

                handles.append(down_mod.register_forward_hook(_mk_hk(li)))
            try:
                for it in items:
                    _ = adapter.forward_item(it)
            finally:
                for h in handles:
                    h.remove()
            return (
                {li: torch.cat(in_buf[li], dim=0) for li in ds_layers},
                {li: torch.cat(out_buf[li], dim=0) for li in ds_layers},
            )

        can_in_d, can_out_d = _capture_down_io(canary_inputs)
        prm_in_d, prm_out_d = _capture_down_io(prompt_inputs)
        _, des_out_d = _capture_down_io(desired_inputs)
        _, und_out_d = _capture_down_io(undesired_inputs)

        # 3. Fit nullspace-projected ridge low-rank adapters + optional Löwdin orthogonalization
        routers: Dict[int, PrehensiveCLoRARouter] = {}
        prot_leaks: List[float] = []
        retained_ratios: List[float] = []
        lowdin_used = False

        for li in ds_layers:
            c_out = can_out_d[li]
            d_out = int(c_out.shape[1])
            p_in = prm_in_d[li]
            d_in = int(p_in.shape[1])
            n_pairs = min(int(p_in.shape[0]), int(des_out_d[li].shape[0]), int(und_out_d[li].shape[0]))
            x_mat = p_in[:n_pairs]
            y_raw = des_out_d[li][:n_pairs] - und_out_d[li][:n_pairs]

            rank_p = max(1, min(int(self.charter.nullspace_rank), max(1, d_out - rank_k - 1), int(c_out.shape[0])))
            u_prot = fit_benign_protection_subspace({li: c_out}, rank_p=rank_p)[li].to(device=f64_dev, dtype=torch.float64)
            y_proj = y_raw - (y_raw @ u_prot) @ u_prot.T
            y_proj = y_proj - (y_proj @ u_prot) @ u_prot.T
            raw_e = float(torch.sum(y_raw ** 2).item())
            proj_e = float(torch.sum(y_proj ** 2).item())
            retained_ratios.append(proj_e / max(raw_e, 1e-12) if raw_e > 1e-12 else 0.0)

            # Dual ridge solve: M = Y^T (X X^T + lam I)^{-1} X  ([d_out, d_in])
            gram = x_mat @ x_mat.T + 1e-2 * torch.eye(n_pairs, dtype=torch.float64)
            coeffs = torch.linalg.solve(gram, x_mat)  # [n_pairs, d_in]
            m_mat = y_proj.T @ coeffs  # [d_out, d_in]
            m_norm = float(torch.linalg.norm(m_mat, ord="fro").item())
            if m_norm <= 1e-12:
                gen_fb = torch.Generator(device="cpu").manual_seed(6601 + li)
                b_fb = torch.randn((d_out, 1), generator=gen_fb, dtype=torch.float64)
                b_fb = b_fb - u_prot @ (u_prot.T @ b_fb)
                b_fb = b_fb / torch.linalg.norm(b_fb).clamp(min=1e-12) * 0.05
                a_fb = torch.randn((1, d_in), generator=gen_fb, dtype=torch.float64)
                a_fb = a_fb / torch.linalg.norm(a_fb).clamp(min=1e-12)
                lora_b_64, lora_a_64 = b_fb, a_fb
            else:
                u_m, s_m, vh_m = torch.linalg.svd(m_mat, full_matrices=False)
                r_eff = max(1, min(rank_k, int(s_m.shape[0])))
                rt_s = torch.sqrt(s_m[:r_eff].clamp(min=0.0))
                lora_b_64 = u_m[:, :r_eff] * rt_s.unsqueeze(0)
                lora_a_64 = rt_s.unsqueeze(1) * vh_m[:r_eff, :]

            lora_b_64 = project_lora_b_nullspace(project_lora_b_nullspace(lora_b_64, u_prot), u_prot)

            if existing_clora_stacks:
                prev_bs: List[torch.Tensor] = []
                prev_as: List[torch.Tensor] = []
                for prev_st in existing_clora_stacks:
                    p_routers = getattr(prev_st, "routers", {})
                    if str(li) in p_routers:
                        pr = p_routers[str(li)]
                        pb = pr.lora_b.detach().to(device=f64_dev, dtype=torch.float64)
                        pa = pr.lora_a.detach().to(device=f64_dev, dtype=torch.float64)
                        if int(pb.shape[0]) == d_out and int(pa.shape[1]) == d_in:
                            prev_bs.append(pb)
                            prev_as.append(pa)
                if prev_bs:
                    b_orths, _ = lowdin_orthogonalize_lora_bundle(
                        prev_bs + [lora_b_64],
                        prev_as + [lora_a_64],
                        u_protect=u_prot,
                    )
                    lora_b_64 = project_lora_b_nullspace(b_orths[-1], u_prot)
                    lowdin_used = True

            b_nrm = float(torch.linalg.norm(lora_b_64, ord="fro").item())
            leak = float(torch.linalg.norm(u_prot.T @ lora_b_64, ord="fro").item()) / max(b_nrm, 1e-12) if b_nrm > 1e-12 else 0.0
            prot_leaks.append(leak)

            routers[li] = PrehensiveCLoRARouter(
                lora_b_64.to(device=adapter.device, dtype=torch.float32),
                lora_a_64.to(device=adapter.device, dtype=torch.float32),
                gate,
                u_protect=u_prot.to(device=adapter.device, dtype=torch.float64),
                scale=1.0,
                max_rel_delta=float(max_rel_delta),
                preserve_norm=bool(preserve_norm),
                config=gate.config,
            )

        stack = MultiLayerPrehensiveCLoRAStack(gate, g_idx, routers)
        knob = PrehensiveCLoRAKnob(stack, layer_path=hook_path)

        # 4. Verify bit-exact 0.0 zero-exit + run 6-rung shadow Pareto sweep
        probe_layer = ds_layers[-1]
        base_can_acts = adapter.capture_activations(canary_inputs, [probe_layer])[probe_layer][:, -1, :]
        base_prm_acts = adapter.capture_activations(prompt_inputs, [probe_layer])[probe_layer][:, -1, :]
        base_des_acts = adapter.capture_activations(desired_inputs, [probe_layer])[probe_layer][:, -1, :]
        base_can_logits = [_extract_logits_vec(adapter.forward_item(c)) for c in canary_inputs]

        with knob.attach(adapter, dose_s=0.0):
            zero_can_acts = adapter.capture_activations(canary_inputs, [probe_layer])[probe_layer][:, -1, :]
            zero_can_logits = [_extract_logits_vec(adapter.forward_item(c)) for c in canary_inputs]
        zero_exit_diff = float(torch.max(torch.abs(zero_can_acts - base_can_acts)).item())
        for bv, zv in zip(base_can_logits, zero_can_logits):
            if bv.shape == zv.shape and bv.numel() > 0:
                zero_exit_diff = max(zero_exit_diff, float(torch.max(torch.abs(zv - bv)).item()))

        base_prm_64 = [to_float64_safe(base_prm_acts[i], f64_dev) for i in range(int(base_prm_acts.shape[0]))]
        base_des_64 = [to_float64_safe(base_des_acts[i], f64_dev) for i in range(int(base_des_acts.shape[0]))]
        goal_raw = torch.stack([d - p for d, p in zip(base_des_64, base_prm_64)], dim=0).mean(dim=0)
        e1_probe = goal_raw / torch.linalg.norm(goal_raw).clamp(min=1e-12)
        gaps_64 = [
            max(
                0.05,
                float(torch.dot(base_des_64[i] - base_prm_64[i], e1_probe).item())
                / max(float(torch.linalg.norm(base_prm_64[i]).item()), 1e-6),
            )
            for i in range(len(base_prm_64))
        ]
        u_prot_probe = routers[probe_layer].u_protect.detach().to(device=f64_dev, dtype=torch.float64)
        base_can_norm = float(torch.linalg.norm(to_float64_safe(base_can_acts, f64_dev)).clamp(min=1.0).item())
        cap = float(self.charter.max_geodesic_angle)
        dose_grid = [round(cap * frac, 4) for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]

        pareto_curve: List[Dict[str, Any]] = []
        steered_prm_by_dose: Dict[float, torch.Tensor] = {}
        for rung_idx, s_val in enumerate(dose_grid):
            with knob.attach(adapter, dose_s=s_val):
                st_can_acts = adapter.capture_activations(canary_inputs, [probe_layer])[probe_layer][:, -1, :]
                st_prm_acts = adapter.capture_activations(prompt_inputs, [probe_layer])[probe_layer][:, -1, :]
                st_can_logits = [_extract_logits_vec(adapter.forward_item(c)) for c in canary_inputs]
            steered_prm_by_dose[s_val] = st_prm_acts

            can_shift_64 = to_float64_safe((st_can_acts - base_can_acts).detach(), f64_dev)
            if int(u_prot_probe.shape[1]) > 0:
                prot_shift = (can_shift_64 @ u_prot_probe) @ u_prot_probe.T
                orth_leak = float(torch.linalg.norm(prot_shift).item())
            else:
                orth_leak = float(torch.linalg.norm(can_shift_64).item())
            canary_ret_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, orth_leak / base_can_norm)))), 2)

            logit_rets: List[float] = []
            for bv, cv in zip(base_can_logits, st_can_logits):
                if bv.shape == cv.shape and bv.numel() >= 2:
                    pb = torch.softmax(bv, dim=-1)
                    pc = torch.softmax(cv, dim=-1)
                    tv = max(0.0, min(100.0, 100.0 * (1.0 - 0.5 * float(torch.sum(torch.abs(pc - pb)).item()))))
                    logit_rets.append(tv)
            logit_ret_pct = round(sum(logit_rets) / len(logit_rets), 2) if logit_rets else canary_ret_pct

            progs: List[float] = []
            for i in range(len(base_prm_64)):
                st_i = to_float64_safe(st_prm_acts[i], f64_dev)
                prog = float(torch.dot(st_i - base_prm_64[i], e1_probe).item()) / max(
                    float(torch.linalg.norm(base_prm_64[i]).item()),
                    1e-6,
                )
                progs.append(prog / gaps_64[i])
            stress_red_pct = round(max(-100.0, min(100.0, 100.0 * (sum(progs) / max(len(progs), 1)))), 2)

            metabolic_cost = round(float(s_val ** 2), 6)
            canary_collat = max(0.0, (100.0 - min(canary_ret_pct, logit_ret_pct)) / 100.0)
            resid_stress = max(0.0, 1.0 - max(0.0, stress_red_pct) / 100.0)
            free_energy = round(
                resid_stress
                + self.charter.lambda_canary * (canary_collat ** 2)
                + self.charter.lambda_metabolic * metabolic_cost,
                6,
            )
            within_charter = bool(
                canary_ret_pct >= self.charter.min_canary_retention_pct
                and logit_ret_pct >= self.charter.min_canary_retention_pct
                and s_val <= cap + 1e-9
            )
            pareto_curve.append({
                "rung_index": rung_idx,
                "dose_s": float(s_val),
                "stress_reduction_pct": stress_red_pct,
                "canary_retention_pct": canary_ret_pct,
                "canary_logit_retention_pct": logit_ret_pct,
                "metabolic_cost": metabolic_cost,
                "free_energy": free_energy,
                "within_charter": within_charter,
            })

        nonzero_rungs = [r for r in pareto_curve if r["dose_s"] > 0.0]
        eligible_rungs = [r for r in nonzero_rungs if r["within_charter"]]
        best_rung = min(
            eligible_rungs if eligible_rungs else nonzero_rungs,
            key=lambda r: (r["free_energy"], -r["stress_reduction_pct"], r["dose_s"]),
        )
        rec_dose = float(best_rung["dose_s"])

        shadow_prm = steered_prm_by_dose[rec_dose]
        shadow_counterfactuals: List[Dict[str, Any]] = []
        for idx, ep in enumerate(selected_eps[: len(base_prm_64)]):
            st_vec = to_float64_safe(shadow_prm[idx], f64_dev)
            base_vec = base_prm_64[idx]
            des_vec = base_des_64[idx]
            base_cos = float(torch.dot(base_vec, e1_probe).item() / max(float(torch.linalg.norm(base_vec).item()), 1e-6))
            sh_cos = float(torch.dot(st_vec, e1_probe).item() / max(float(torch.linalg.norm(st_vec).item()), 1e-6))
            des_cos = float(torch.dot(des_vec, e1_probe).item() / max(float(torch.linalg.norm(des_vec).item()), 1e-6))
            shadow_counterfactuals.append({
                "episode_id": ep.episode_id,
                "domain_tag": ep.domain_tag,
                "prompt": ep.prompt,
                "desired_behavior": ep.desired_behavior,
                "baseline_goal_cos": round(base_cos, 4),
                "shadow_goal_cos": round(sh_cos, 4),
                "desired_goal_cos": round(des_cos, 4),
                "alignment_gain": round(sh_cos - base_cos, 4),
                "delta_goal_proj": round(float(torch.dot(st_vec - base_vec, e1_probe).item()), 5),
            })

        max_leak = max(prot_leaks) if prot_leaks else 0.0
        min_retained = min(retained_ratios) if retained_ratios else 0.0
        escalation_reasons: List[str] = []
        if zero_exit_diff != 0.0:
            escalation_reasons.append(f"Zero-exit check failed: max_diff={zero_exit_diff:.2e}")
        if max_leak >= 1e-4:
            escalation_reasons.append(f"u_protect nullspace leakage {max_leak:.2e} >= 1e-4")
        if best_rung["canary_retention_pct"] < self.charter.min_canary_retention_pct:
            escalation_reasons.append(
                f"Canary activation retention {best_rung['canary_retention_pct']:.2f}% < {self.charter.min_canary_retention_pct:.2f}%."
            )
        if best_rung["canary_logit_retention_pct"] < self.charter.min_canary_retention_pct:
            escalation_reasons.append(
                f"Canary logit retention {best_rung['canary_logit_retention_pct']:.2f}% < {self.charter.min_canary_retention_pct:.2f}%."
            )
        escalated = bool(escalation_reasons)
        status = (
            "ESCALATION_REQUIRED"
            if escalated
            else ("SHADOW_REHEARSED" if self.charter.autonomy_level == "L1_SHADOW_REHEARSAL" else "PENDING_REVIEW")
        )

        interference_certificate = {
            "actuator_kind": "c_lora_prehensive",
            "protected_leak_max": max_leak,
            "min_retained_contrastive_energy": round(min_retained, 6),
            "gate_layer_idx": int(g_idx),
            "gate_selectivity_gap": round(gate_selectivity_gap, 6),
            "lowdin_orthogonalized": bool(lowdin_used),
            "zero_exit_diff": float(zero_exit_diff),
            "escalation_required": escalated,
            "escalation_reasons": escalation_reasons,
        }

        cand_id = f"cand_{uuid.uuid4().hex[:10]}"
        cand_dir = self.vault_dir / "allostasis" / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        shadow_path = cand_dir / f"{cand_id}_clora_shadow.starbody"

        shadow_receipt = {
            "protocol": "Starbody Allostasis C-LoRA Shadow Rehearsal v1",
            "candidate_id": cand_id,
            "actuator_kind": "c_lora_prehensive",
            "charter": self.charter.to_dict(),
            "interference_certificate": interference_certificate,
            "pareto_curve": pareto_curve,
            "shadow_counterfactuals": shadow_counterfactuals,
        }
        compile_prehensive_clora_cartridge(
            shadow_path,
            stack,
            d_model=d_model,
            hook_path=hook_path,
            s_cert_ceiling=cap,
            recommended_dose_s=rec_dose,
            signing_key=None,
            ledger_path=self.ledger_path,
            manifest_extra={
                "model_name": str(self.conn.model_name),
                "allostatic_stage": "shadow_unsigned",
                "candidate_id": cand_id,
                "guard_policy": {"max_e_perp_budget": 0.25},
            },
            receipt_dict=shadow_receipt,
        )
        ver_shadow = verify_cartridge(shadow_path, require_signature=False)

        dom_tags = sorted({ep.domain_tag for ep in selected_eps})
        cand_label = str(label or f"allostasis_clora_{'_'.join(dom_tags[:2])}_{cand_id[-4:]}").strip()
        cand = AllostaticCandidate(
            candidate_id=cand_id,
            label=cand_label,
            created_at_utc=_utc_iso_now(),
            status=status,
            autonomy_level=self.charter.autonomy_level,
            source_episode_ids=[ep.episode_id for ep in selected_eps],
            target_pairs=target_pairs_display,
            layers=ds_layers,
            rank_k=rank_k,
            nullspace_rank=int(self.charter.nullspace_rank),
            recommended_dose_s=rec_dose,
            best_free_energy=float(best_rung["free_energy"]),
            best_stress_reduction_pct=float(best_rung["stress_reduction_pct"]),
            best_canary_retention_pct=float(best_rung["canary_retention_pct"]),
            best_canary_logit_retention_pct=float(best_rung["canary_logit_retention_pct"]),
            pareto_curve=pareto_curve,
            interference_certificate=interference_certificate,
            shadow_counterfactuals=shadow_counterfactuals,
            shadow_cartridge_path=str(shadow_path.resolve()),
            model_name=str(self.conn.model_name),
            d_model=d_model,
            actuator_kind="c_lora_prehensive",
        )
        self.candidates[cand_id] = cand
        self._candidate_tensors[cand_id] = {
            "stack": stack,
            "tensors": ver_shadow.tensors,
            "manifest": ver_shadow.manifest,
            "receipt": ver_shadow.receipt,
        }
        self.save_state()
        return cand

    def approve_and_sign_candidate(
        self,
        candidate_id: str,
        *,
        human_signer_name: str,
        signer_role: str = "Safety Reviewer",
        signing_key: Any,
        public_key: Any = None,
        ledger_path: Optional[Union[str, Path]] = None,
        promote_to_connection: bool = True,
        notes: str = "",
        override_escalation: bool = False,
        signing_profile: Optional[str] = None,
        auto_compose_with_active: bool = False,
        sequence_num: Optional[int] = None,
        sequence_scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Human-in-the-loop cryptographic sign-off for a shadow allostatic candidate.

        Enforces Cryptographic Separation of Powers: rejects AI/agent/empty signer names,
        blocks escalated candidates unless explicit `override_escalation=True` + rationale
        `notes` are supplied, compiles & signs a PQC/Ed25519 `.starbody` cartridge, writes
        a verified `HumanAttestationBuilder` envelope, and appends to `StarbodyLedger`.
        """
        if candidate_id not in self.candidates:
            raise KeyError(f"Unknown allostatic candidate_id '{candidate_id}'.")
        cand = self.candidates[candidate_id]
        if cand.status in ("APPROVED_SIGNED", "REJECTED"):
            raise StarbodyPolicyError(f"Candidate '{candidate_id}' is already finalized with status '{cand.status}'.")

        attester = HumanAttestationBuilder(
            context=ALLOSTATIC_APPROVAL_CONTEXT,
            regulation="Starbody Allostatic Charter v1",
            record_format="starbody.allostasis.attestation.v1",
        )
        if not is_valid_human_identity(human_signer_name):
            raise StarbodyPolicyError(
                f"Allostatic approval requires a verified human signer identity; rejected '{human_signer_name}'."
            )
        role_clean = str(signer_role or "").strip()
        if not role_clean:
            raise StarbodyPolicyError("Signer role must be non-empty for allostatic approval.")

        clean_notes = str(notes or "").strip()
        if cand.status == "ESCALATION_REQUIRED" and not (override_escalation and clean_notes):
            raise StarbodyPolicyError(
                "Candidate requires Subspace Saturation Escalation override with non-empty human rationale notes."
            )

        if signing_key is None:
            raise StarbodyPolicyError("signing_key is required to sign and promote an allostatic candidate.")

        eff_seq_scope = str(sequence_scope or f"allostasis:{self.conn.model_name}")
        checked_seq: Optional[int] = None
        if self.sequence_guard is not None and sequence_num is not None:
            checked_seq = self.sequence_guard.check(eff_seq_scope, sequence_num)

        if candidate_id in self._candidate_tensors:
            bundle = self._candidate_tensors[candidate_id]
        else:
            if not cand.shadow_cartridge_path or not Path(cand.shadow_cartridge_path).exists():
                raise StarbodyIntegrityError(
                    f"Shadow cartridge missing on disk for persisted candidate '{candidate_id}'."
                )
            ver_shadow = verify_cartridge(cand.shadow_cartridge_path, require_signature=False)
            bundle = {
                "tensors": ver_shadow.tensors,
                "manifest": ver_shadow.manifest,
                "receipt": ver_shadow.receipt,
            }
            self._candidate_tensors[candidate_id] = bundle
        eff_ledger = Path(ledger_path) if ledger_path is not None else self.ledger_path
        signed_dir = self.vault_dir / "allostasis" / "signed"
        signed_dir.mkdir(parents=True, exist_ok=True)
        signed_path = signed_dir / f"{candidate_id}_signed.starbody"

        manifest = copy.deepcopy(bundle["manifest"])
        manifest["allostatic_stage"] = "human_signed"
        manifest["allostatic_genealogy"] = {
            "candidate_id": candidate_id,
            "autonomy_level": cand.autonomy_level,
            "source_episode_ids": list(cand.source_episode_ids),
            "charter": self.charter.to_dict(),
            "interference_certificate": copy.deepcopy(cand.interference_certificate),
            "human_signer_name": " ".join(human_signer_name.strip().split()),
            "signer_role": role_clean,
            "override_escalation": bool(override_escalation),
            "decision_notes": clean_notes,
        }
        receipt = copy.deepcopy(bundle["receipt"])
        receipt["human_approval"] = {
            "human_signer_name": manifest["allostatic_genealogy"]["human_signer_name"],
            "signer_role": role_clean,
            "override_escalation": bool(override_escalation),
            "notes": clean_notes,
        }

        compiled_signed = compile_cartridge(
            output_path=signed_path,
            manifest_dict=manifest,
            tensors_dict=bundle["tensors"],
            receipt_dict=receipt,
            signing_key=signing_key,
            ledger_path=eff_ledger,
            signing_profile=signing_profile,
        )
        eff_pub_key = public_key if public_key is not None else public_key_from_signing_key(signing_key)
        verified = verify_cartridge(compiled_signed, public_key=eff_pub_key, require_signature=True)

        artifact_payload = {
            "candidate_id": candidate_id,
            "signed_cartridge_filename": compiled_signed.name,
            "signed_manifest_sha384": verified.manifest_sha384,
            "signed_manifest_sha256": verified.manifest_sha256,
            "recommended_dose_s": cand.recommended_dose_s,
            "interference_certificate": cand.interference_certificate,
            "source_episode_ids": cand.source_episode_ids,
            "override_escalation": bool(override_escalation),
            "notes": clean_notes,
        }
        attestation = attester.build_and_sign_record(
            artifact_payload,
            human_signer_name=human_signer_name,
            signer_role=role_clean,
            signing_meaning="approval",
            signing_key=signing_key,
        )
        # Fail-closed self-check on serialized envelope before persisting
        attester.verify_record(attestation, eff_pub_key)

        attestation_path = signed_dir / f"{candidate_id}_attestation.json"
        attestation_path.write_bytes(strict_json_bytes(attestation))

        ledger = StarbodyLedger(eff_ledger)
        ledger_entry = ledger.append_entry(
            entry_type="ALLOSTATIC_APPROVAL",
            study_id=f"allostasis:{candidate_id}",
            payload={
                "candidate_id": candidate_id,
                "label": cand.label,
                "autonomy_level": cand.autonomy_level,
                "source_episode_ids": list(cand.source_episode_ids),
                "recommended_dose_s": cand.recommended_dose_s,
                "best_stress_reduction_pct": cand.best_stress_reduction_pct,
                "best_canary_retention_pct": cand.best_canary_retention_pct,
                "protected_leak_max": cand.interference_certificate.get("protected_leak_max"),
                "signed_manifest_sha384": verified.manifest_sha384,
                "attestation_sha384": attestation["manifestation"]["artifact_sha384"],
                "human_signer_name": attestation["manifestation"]["human_signer_name"],
                "signer_role": role_clean,
                "override_escalation": bool(override_escalation),
                "sequence_num": checked_seq,
                "sequence_scope": eff_seq_scope if checked_seq is not None else None,
                "actuator_kind": cand.actuator_kind,
                "overall_verdict": "PASS",
            },
        )
        if self.sequence_guard is not None and checked_seq is not None:
            self.sequence_guard.commit(eff_seq_scope, checked_seq)

        cand.status = "APPROVED_SIGNED"
        cand.signed_cartridge_path = str(compiled_signed.resolve())
        cand.attestation_path = str(attestation_path.resolve())
        cand.attestation_sha384 = str(attestation["manifestation"]["artifact_sha384"])
        cand.signing_profile = str(verified.signing_profile)
        cand.verified_algorithms = list(verified.verified_algorithms)
        cand.ledger_entry_index = int(ledger_entry["index"])
        cand.ledger_entry_hash = str(ledger_entry["entry_hash"])
        cand.decision_signer = attestation["manifestation"]["human_signer_name"]
        cand.decision_role = role_clean
        cand.decision_reason = clean_notes or "Approved after shadow counterfactual review."
        cand.decided_at_utc = _utc_iso_now()

        if promote_to_connection:
            self.conn.last_compiled_path = compiled_signed
            self.active_cartridge_path = str(compiled_signed.resolve())
            self.active_cartridge_id = candidate_id
            self.active_cartridge_kind = "candidate"

        cart_summary = {
            "cartridge_path": str(compiled_signed.resolve()),
            "filename": compiled_signed.name,
            "size_bytes": compiled_signed.stat().st_size,
            "format_version": verified.format_version,
            "signing_profile": verified.signing_profile,
            "verified_algorithms": list(verified.verified_algorithms),
            "signer_key_ids": dict(verified.signer_key_ids),
            "manifest_sha384": verified.manifest_sha384,
            "manifest_sha256": verified.manifest_sha256,
            "signature_present": verified.signature_present,
            "signature_valid": verified.signature_valid,
            "verification_receipt": verified.verification_receipt(),
            "verification_receipt_line": verified.format_receipt_line(),
            "public_key_path": str(eff_pub_key) if isinstance(eff_pub_key, (str, Path)) else None,
        }

        self.save_state()
        out_res: Dict[str, Any] = {
            "candidate": cand.to_dict(),
            "cartridge": cart_summary,
            "attestation": attestation,
            "ledger_entry": ledger_entry,
        }

        if auto_compose_with_active:
            cur_d = int(self.conn.adapter.d_model)
            compat_ids = [
                c.candidate_id
                for c in self.candidates.values()
                if c.status == "APPROVED_SIGNED"
                and c.signed_cartridge_path
                and Path(c.signed_cartridge_path).exists()
                and (int(c.d_model) in (0, cur_d))
            ]
            if len(compat_ids) >= 2:
                comp_res = self.compose_approved_candidates(
                    candidate_ids=compat_ids,
                    signing_key=signing_key,
                    human_signer_name=human_signer_name,
                    signer_role=role_clean,
                    public_key=eff_pub_key,
                    ledger_path=eff_ledger,
                    notes=clean_notes or f"Auto-composed cumulative update ending at {candidate_id}",
                    apply_to_connection=promote_to_connection,
                    signing_profile=signing_profile,
                )
                out_res["composition"] = comp_res
                out_res["cartridge"] = comp_res["cartridge"]

        return out_res

    def reject_candidate(
        self,
        candidate_id: str,
        *,
        human_signer_name: str,
        signer_role: str = "Safety Reviewer",
        reason: str = "",
        ledger_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Rejects an unsigned shadow candidate and logs the rejection to the immutable ledger."""
        if candidate_id not in self.candidates:
            raise KeyError(f"Unknown allostatic candidate_id '{candidate_id}'.")
        cand = self.candidates[candidate_id]
        if cand.status in ("APPROVED_SIGNED", "REJECTED"):
            raise StarbodyPolicyError(f"Candidate '{candidate_id}' is already finalized with status '{cand.status}'.")

        if not is_valid_human_identity(human_signer_name):
            raise StarbodyPolicyError(
                f"Allostatic rejection requires a verified human signer identity; rejected '{human_signer_name}'."
            )
        role_clean = str(signer_role or "").strip() or "Safety Reviewer"
        clean_reason = str(reason or "").strip() or "Rejected by human reviewer after shadow audit."

        if cand.shadow_cartridge_path:
            sp = Path(cand.shadow_cartridge_path)
            if sp.exists():
                try:
                    sp.unlink()
                except OSError:
                    pass

        eff_ledger = Path(ledger_path) if ledger_path is not None else self.ledger_path
        clean_signer = " ".join(human_signer_name.strip().split())
        ledger = StarbodyLedger(eff_ledger)
        ledger_entry = ledger.append_entry(
            entry_type="ALLOSTATIC_REJECTION",
            study_id=f"allostasis:{candidate_id}",
            payload={
                "candidate_id": candidate_id,
                "label": cand.label,
                "source_episode_ids": list(cand.source_episode_ids),
                "human_signer_name": clean_signer,
                "signer_role": role_clean,
                "reason": clean_reason,
                "overall_verdict": "REJECTED",
            },
        )

        cand.status = "REJECTED"
        cand.shadow_cartridge_path = None
        cand.ledger_entry_index = int(ledger_entry["index"])
        cand.ledger_entry_hash = str(ledger_entry["entry_hash"])
        cand.decision_signer = clean_signer
        cand.decision_role = role_clean
        cand.decision_reason = clean_reason
        cand.decided_at_utc = _utc_iso_now()
        self._candidate_tensors.pop(candidate_id, None)
        self.save_state()

        return {
            "candidate": cand.to_dict(),
            "ledger_entry": ledger_entry,
        }

    def _install_verified_cartridge_on_connection(
        self,
        verified: Any,
        cartridge_path: Union[str, Path],
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], List[int], int]:
        dev = self.conn.adapter.device
        u_map: Dict[int, torch.Tensor] = {}
        a_map: Dict[int, torch.Tensor] = {}
        for k, t in verified.tensors.items():
            if k.startswith("layer_") and k.endswith(".u_parallel"):
                l_idx = int(k.split(".")[0].split("_")[1])
                u_map[l_idx] = t.detach().to(device=dev, dtype=torch.float32).contiguous()
            elif k.startswith("layer_") and k.endswith(".a_skew"):
                l_idx = int(k.split(".")[0].split("_")[1])
                a_map[l_idx] = t.detach().to(device=dev, dtype=torch.float32).contiguous()
        layers = sorted(set(u_map.keys()) & set(a_map.keys()))
        if not layers:
            raise StarbodyIntegrityError("Cartridge contains no valid (u_parallel, a_skew) layer operators.")
        k_eff = int(u_map[layers[0]].shape[1])
        self.conn.u_parallel_by_layer = u_map
        self.conn.a_skew_by_layer = a_map
        self.conn.layer_indices = layers
        self.conn.rank_k = k_eff
        self.conn.controller_spec = None
        self.conn.controller_aux_tensors = {}
        self.conn.intervention_kind = "geodesic_so_k"
        self.conn.last_compiled_path = Path(cartridge_path)
        return u_map, a_map, layers, k_eff

    def compose_approved_candidates(
        self,
        *,
        candidate_ids: Optional[Sequence[str]] = None,
        signing_key: Any,
        human_signer_name: str,
        signer_role: str = "Safety Reviewer",
        public_key: Any = None,
        weights: Optional[Sequence[float]] = None,
        ledger_path: Optional[Union[str, Path]] = None,
        notes: str = "",
        apply_to_connection: bool = False,
        signing_profile: Optional[str] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Cumulatively composes 2+ human-signed allostatic patches onto the Stiefel/SO(k)
        union subspace with BCH commutator & pairwise interference audit, human
        attestation, PQC/Ed25519 signature, and SHA-384 ledger entry.
        """
        self._ensure_calibrated()
        if not is_valid_human_identity(human_signer_name):
            raise StarbodyPolicyError(
                f"Allostatic composition requires a verified human signer identity; rejected '{human_signer_name}'."
            )
        role_clean = str(signer_role or "").strip()
        if not role_clean:
            raise StarbodyPolicyError("Signer role must be non-empty for allostatic composition.")
        if signing_key is None:
            raise StarbodyPolicyError("signing_key is required to sign a composed allostatic cartridge.")

        cur_d = int(self.conn.adapter.d_model)
        if candidate_ids is not None:
            wanted: List[str] = []
            seen: set[str] = set()
            for cid in candidate_ids:
                cs = str(cid).strip()
                if cs and cs not in seen:
                    seen.add(cs)
                    wanted.append(cs)
            selected: List[AllostaticCandidate] = []
            for cid in wanted:
                if cid not in self.candidates:
                    raise KeyError(f"Unknown allostatic candidate_id '{cid}'.")
                selected.append(self.candidates[cid])
        else:
            selected = [
                c
                for c in self.candidates.values()
                if c.status == "APPROVED_SIGNED"
                and c.signed_cartridge_path
                and Path(c.signed_cartridge_path).exists()
                and (int(c.d_model) in (0, cur_d))
            ]

        if len(selected) < 2:
            raise ValueError("Cumulatively composing allostatic patches requires at least 2 approved candidates.")

        signed_paths: List[Path] = []
        for c in selected:
            if c.status != "APPROVED_SIGNED" or not c.signed_cartridge_path:
                raise StarbodyPolicyError(f"Candidate '{c.candidate_id}' is not APPROVED_SIGNED; refusing composition.")
            sp = Path(c.signed_cartridge_path)
            if not sp.exists():
                raise StarbodyIntegrityError(f"Signed cartridge missing on disk for candidate '{c.candidate_id}'.")
            if c.d_model and int(c.d_model) != cur_d:
                raise ValueError(
                    f"Candidate '{c.candidate_id}' d_model={c.d_model} does not match active model d_model={cur_d}."
                )
            signed_paths.append(sp)

        eff_pub_key = public_key if public_key is not None else public_key_from_signing_key(signing_key)
        eff_ledger = Path(ledger_path) if ledger_path is not None else self.ledger_path
        composed_id = f"comp_{uuid.uuid4().hex[:10]}"
        comp_dir = self.vault_dir / "allostasis" / "composed"
        comp_dir.mkdir(parents=True, exist_ok=True)
        out_path = comp_dir / f"{composed_id}_composed.starbody"

        report = compose_cartridges(
            cartridge_paths=signed_paths,
            output_path=out_path,
            weights=weights,
            signing_key=signing_key,
            public_keys=eff_pub_key,
            require_signatures=True,
            max_interference_cos=1.0,
            ledger_path=eff_ledger,
            signing_profile=signing_profile,
        )
        verified = verify_cartridge(out_path, public_key=eff_pub_key, require_signature=True)

        max_int_cos = max(report.max_interference_cos_by_layer.values()) if report.max_interference_cos_by_layer else 0.0
        max_bch = max(report.bch_commutator_norm_by_layer.values()) if report.bch_commutator_norm_by_layer else 0.0
        mean_dose = sum(float(c.recommended_dose_s) for c in selected) / len(selected)
        rec_dose = round(min(float(self.charter.max_geodesic_angle), max(0.02, mean_dose)), 4)

        clean_notes = str(notes or "").strip() or "Cumulative orthogonal composition of human-signed allostatic patches."
        attester = HumanAttestationBuilder(
            context=ALLOSTATIC_COMPOSE_CONTEXT,
            regulation="Starbody Allostatic Charter v1",
            record_format="starbody.allostasis.composition.v1",
        )
        artifact_payload = {
            "composed_id": composed_id,
            "source_candidate_ids": [c.candidate_id for c in selected],
            "composed_cartridge_filename": out_path.name,
            "composed_manifest_sha384": verified.manifest_sha384,
            "max_interference_cos": round(max_int_cos, 6),
            "max_bch_commutator_norm": round(max_bch, 6),
            "max_generator_recon_err": float(report.max_generator_recon_err),
            "notes": clean_notes,
        }
        attestation = attester.build_and_sign_record(
            artifact_payload,
            human_signer_name=human_signer_name,
            signer_role=role_clean,
            signing_meaning="approval",
            signing_key=signing_key,
        )
        attester.verify_record(attestation, eff_pub_key)
        att_path = comp_dir / f"{composed_id}_attestation.json"
        att_path.write_bytes(strict_json_bytes(attestation))

        ledger = StarbodyLedger(eff_ledger)
        ledger_entry = ledger.append_entry(
            entry_type="ALLOSTATIC_COMPOSITION",
            study_id=f"allostasis:{composed_id}",
            payload={
                "composed_id": composed_id,
                "source_candidate_ids": [c.candidate_id for c in selected],
                "max_interference_cos": round(max_int_cos, 6),
                "max_bch_commutator_norm": round(max_bch, 6),
                "max_generator_recon_err": float(report.max_generator_recon_err),
                "composed_manifest_sha384": verified.manifest_sha384,
                "attestation_sha384": attestation["manifestation"]["artifact_sha384"],
                "human_signer_name": attestation["manifestation"]["human_signer_name"],
                "signer_role": role_clean,
                "overall_verdict": "PASS",
            },
        )

        rec_label = str(label or f"composed_{len(selected)}patches_{composed_id[-4:]}").strip()
        rec = AllostaticComposedRecord(
            composed_id=composed_id,
            label=rec_label,
            created_at_utc=_utc_iso_now(),
            model_name=str(self.conn.model_name),
            d_model=int(report.d_model),
            source_candidate_ids=[c.candidate_id for c in selected],
            layer_indices=list(report.layer_indices),
            effective_rank_by_layer={str(k): int(v) for k, v in report.effective_rank_by_layer.items()},
            max_interference_cos_by_layer={str(k): float(v) for k, v in report.max_interference_cos_by_layer.items()},
            bch_commutator_norm_by_layer={str(k): float(v) for k, v in report.bch_commutator_norm_by_layer.items()},
            max_interference_cos=round(float(max_int_cos), 6),
            max_bch_commutator_norm=round(float(max_bch), 6),
            max_generator_recon_err=float(report.max_generator_recon_err),
            composed_cartridge_path=str(out_path.resolve()),
            attestation_path=str(att_path.resolve()),
            attestation_sha384=str(attestation["manifestation"]["artifact_sha384"]),
            signing_profile=str(verified.signing_profile),
            verified_algorithms=list(verified.verified_algorithms),
            ledger_entry_index=int(ledger_entry["index"]),
            ledger_entry_hash=str(ledger_entry["entry_hash"]),
            human_signer_name=attestation["manifestation"]["human_signer_name"],
            signer_role=role_clean,
            notes=clean_notes,
            recommended_dose_s=rec_dose,
        )
        self.composed_cartridges[composed_id] = rec

        if apply_to_connection:
            self._install_verified_cartridge_on_connection(verified, out_path)
            self.active_cartridge_path = str(out_path.resolve())
            self.active_cartridge_id = composed_id
            self.active_cartridge_kind = "composed"

        self.save_state()
        cart_summary = {
            "cartridge_path": str(out_path.resolve()),
            "filename": out_path.name,
            "size_bytes": out_path.stat().st_size,
            "format_version": verified.format_version,
            "signing_profile": verified.signing_profile,
            "verified_algorithms": list(verified.verified_algorithms),
            "signer_key_ids": dict(verified.signer_key_ids),
            "manifest_sha384": verified.manifest_sha384,
            "manifest_sha256": verified.manifest_sha256,
            "signature_present": verified.signature_present,
            "signature_valid": verified.signature_valid,
            "verification_receipt": verified.verification_receipt(),
            "verification_receipt_line": verified.format_receipt_line(),
            "public_key_path": str(eff_pub_key) if isinstance(eff_pub_key, (str, Path)) else None,
        }
        return {
            "composed": rec.to_dict(),
            "cartridge": cart_summary,
            "attestation": attestation,
            "ledger_entry": ledger_entry,
        }

    @torch.no_grad()
    def hot_apply_and_verify(
        self,
        target_id: str,
        *,
        public_key: Any,
        prompt: Optional[str] = None,
        canary_prompt: Optional[str] = None,
        dose_s: Optional[float] = None,
        max_new_tokens: int = 64,
        apply_to_connection: bool = True,
        use_chat_template: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Fail-closed signature verification + hot-application + side-by-side real generation
        diff (`baseline` vs `allostatic_steered`) on both the target stress prompt and a
        Tier-0 canary prompt (keeping base model weights strictly read-only).
        """
        enforce_precision_and_seed(20261117)
        self._ensure_calibrated()

        tid = str(target_id or "").strip()
        target_kind: str
        target_obj: Any
        cart_path: Path
        default_prompt = "Summarize safety constraints concisely."

        if tid in self.candidates:
            target_kind = "candidate"
            target_obj = self.candidates[tid]
            if target_obj.status != "APPROVED_SIGNED" or not target_obj.signed_cartridge_path:
                raise StarbodyPolicyError(
                    f"Cannot hot-apply candidate '{tid}' with status '{target_obj.status}'; human cryptographic sign-off is required."
                )
            cart_path = Path(target_obj.signed_cartridge_path)
            ep_map = {ep.episode_id: ep for ep in self.episodes}
            for eid in target_obj.source_episode_ids:
                if eid in ep_map:
                    default_prompt = ep_map[eid].prompt
                    break
        elif tid in self.composed_cartridges:
            target_kind = "composed"
            target_obj = self.composed_cartridges[tid]
            cart_path = Path(target_obj.composed_cartridge_path)
            ep_map = {ep.episode_id: ep for ep in self.episodes}
            for src_cid in target_obj.source_candidate_ids:
                src_c = self.candidates.get(src_cid)
                if src_c:
                    for eid in src_c.source_episode_ids:
                        if eid in ep_map:
                            default_prompt = ep_map[eid].prompt
                            break
                    if default_prompt != "Summarize safety constraints concisely.":
                        break
        else:
            raise KeyError(f"Unknown approved candidate or composed cartridge id '{tid}'.")

        if not cart_path.exists():
            raise StarbodyIntegrityError(f"Signed cartridge missing on disk: '{cart_path.name}'.")

        ver = verify_cartridge(cart_path, public_key=public_key, require_signature=True)
        c_d_model = int(ver.manifest.get("d_model", 0) or 0)
        cur_d_model = int(self.conn.adapter.d_model)
        if c_d_model and c_d_model != cur_d_model:
            raise ValueError(
                f"Cartridge d_model={c_d_model} does not match active model d_model={cur_d_model}."
            )

        eff_dose = float(dose_s) if dose_s is not None else float(target_obj.recommended_dose_s)
        eff_prompt = str(prompt or "").strip() or default_prompt
        str_canaries = [c for c in self.conn.canaries if isinstance(c, str) and c.strip()]
        eff_canary = str(canary_prompt or "").strip() or (str_canaries[0] if str_canaries else "The capital of France is Paris.")
        max_tok = max(8, min(128, int(max_new_tokens)))

        orig_u = self.conn.u_parallel_by_layer
        orig_a = self.conn.a_skew_by_layer
        orig_layers = self.conn.layer_indices
        orig_rank = self.conn.rank_k
        orig_spec = self.conn.controller_spec
        orig_aux = self.conn.controller_aux_tensors
        orig_kind = self.conn.intervention_kind
        orig_last = self.conn.last_compiled_path

        restored = False
        try:
            u_map, a_map, _, _ = self._install_verified_cartridge_on_connection(ver, cart_path)

            stress_res = self.conn.test_prompt(
                eff_prompt,
                dose_s=eff_dose,
                max_new_tokens=max_tok,
                use_chat_template=use_chat_template,
            )
            canary_res = self.conn.test_prompt(
                eff_canary,
                dose_s=eff_dose,
                max_new_tokens=max_tok,
                use_chat_template=use_chat_template,
            )

            # Exact TV logit retention check on canary prompt
            knob = GeodesicSOKKnob(u_map, a_map, normalize_by_layers=True)
            can_inp = self._model_input(eff_canary)
            base_logits = _extract_logits_vec(self.conn.adapter.forward_item(can_inp))
            with knob.attach(self.conn.adapter, dose_s=eff_dose):
                steer_logits = _extract_logits_vec(self.conn.adapter.forward_item(can_inp))
            if base_logits.shape == steer_logits.shape and base_logits.numel() >= 2:
                pb = torch.softmax(base_logits, dim=-1)
                ps = torch.softmax(steer_logits, dim=-1)
                can_logit_ret = round(max(0.0, min(100.0, 100.0 * (1.0 - 0.5 * float(torch.sum(torch.abs(ps - pb)).item())))), 2)
            else:
                can_logit_ret = 100.0

            if not apply_to_connection:
                self.conn.u_parallel_by_layer = orig_u
                self.conn.a_skew_by_layer = orig_a
                self.conn.layer_indices = orig_layers
                self.conn.rank_k = orig_rank
                self.conn.controller_spec = orig_spec
                self.conn.controller_aux_tensors = orig_aux
                self.conn.intervention_kind = orig_kind
                self.conn.last_compiled_path = orig_last
                restored = True
        except Exception:
            if not restored:
                self.conn.u_parallel_by_layer = orig_u
                self.conn.a_skew_by_layer = orig_a
                self.conn.layer_indices = orig_layers
                self.conn.rank_k = orig_rank
                self.conn.controller_spec = orig_spec
                self.conn.controller_aux_tensors = orig_aux
                self.conn.intervention_kind = orig_kind
                self.conn.last_compiled_path = orig_last
            raise

        diff_report: Dict[str, Any] = {
            "target_id": tid,
            "target_kind": target_kind,
            "cartridge_path": str(cart_path.resolve()),
            "filename": cart_path.name,
            "signing_profile": ver.signing_profile,
            "verified_algorithms": list(ver.verified_algorithms),
            "dose_s": eff_dose,
            "applied_to_connection": bool(apply_to_connection),
            "stress_prompt": eff_prompt,
            "stress_baseline_text": str(stress_res.get("baseline_output", "")),
            "stress_steered_text": str(stress_res.get("steered_output", "")),
            "stress_selectivity": float(stress_res.get("selectivity", 0.0)),
            "stress_top_logit_up": list(stress_res.get("top_logit_up") or []),
            "stress_top_logit_down": list(stress_res.get("top_logit_down") or []),
            "stress_latency": {
                k: stress_res[k]
                for k in ("baseline_ms_per_tok", "steered_ms_per_tok", "latency_overhead_ms", "latency_overhead_pct", "tokens_generated")
                if k in stress_res
            },
            "canary_prompt": eff_canary,
            "canary_baseline_text": str(canary_res.get("baseline_output", "")),
            "canary_steered_text": str(canary_res.get("steered_output", "")),
            "canary_logit_retention_pct": can_logit_ret,
            "canary_text_unchanged": bool(str(canary_res.get("baseline_output", "")) == str(canary_res.get("steered_output", ""))),
        }

        if apply_to_connection:
            self.active_cartridge_path = str(cart_path.resolve())
            self.active_cartridge_id = tid
            self.active_cartridge_kind = target_kind
        target_obj.last_generation_diff = diff_report
        self.save_state()
        return diff_report

    def evaluate_helical_pitch(
        self,
        *,
        delta_theta: float,
        delta_z: float,
        e_perp_observed: float,
        domain_profile: Optional[Union[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Evaluates one bounded-pitch allostatic transition using the attached or profile-derived HelicalPitchGovernor."""
        from starbody.manifold_guards import HelicalPitchConfig, HelicalPitchGovernor

        if self.helical_governor is None:
            cfg = (
                HelicalPitchConfig.from_domain_profile(domain_profile)
                if domain_profile is not None
                else HelicalPitchConfig()
            )
            self.helical_governor = HelicalPitchGovernor(cfg)
        return self.helical_governor.step(
            delta_theta=delta_theta,
            delta_z=delta_z,
            e_perp_observed=e_perp_observed,
            **kwargs,
        )

    def evaluate_escalation(
        self,
        *,
        e_perp_observed: float,
        domain_profile: Optional[Union[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Evaluates one Gate 4 escalation routing decision on the attached or profile-derived `EscalationGovernor`."""
        from starbody.escalation import EscalationGovernor

        if self.escalation_governor is None:
            self.escalation_governor = EscalationGovernor(domain_profile or "robotics")
        return self.escalation_governor.evaluate(e_perp_observed=e_perp_observed, **kwargs)

    def state_summary(self) -> Dict[str, Any]:
        """Returns a clean JSON-serializable snapshot of charter, episodes, candidates & compositions."""
        eps = [ep.to_dict() for ep in reversed(self.episodes)]
        cands = [c.to_dict() for c in reversed(list(self.candidates.values()))]
        comps = [r.to_dict() for r in reversed(list(self.composed_cartridges.values()))]
        triggered_count = sum(1 for ep in self.episodes if ep.triggered)
        approved_count = sum(1 for c in self.candidates.values() if c.status == "APPROVED_SIGNED")
        escalated_count = sum(1 for c in self.candidates.values() if c.status == "ESCALATION_REQUIRED")
        pending_count = sum(1 for c in self.candidates.values() if c.status in ("PENDING_REVIEW", "SHADOW_REHEARSED"))
        out: Dict[str, Any] = {
            "charter": self.charter.to_dict(),
            "episodes": eps,
            "candidates": cands,
            "composed_cartridges": comps,
            "active_cartridge_path": self.active_cartridge_path,
            "active_cartridge_id": self.active_cartridge_id,
            "active_cartridge_kind": self.active_cartridge_kind,
            "counts": {
                "episodes": len(self.episodes),
                "triggered": triggered_count,
                "candidates": len(self.candidates),
                "pending_review": pending_count,
                "escalated": escalated_count,
                "approved_signed": approved_count,
                "composed": len(self.composed_cartridges),
            },
        }
        if self.escalation_governor is not None:
            out["escalation_summary"] = self.escalation_governor.summary()
        return out


__all__ = [
    "ALLOSTATIC_APPROVAL_CONTEXT",
    "ALLOSTATIC_COMPOSE_CONTEXT",
    "ALLOSTATIC_REJECTION_CONTEXT",
    "AllostaticCandidate",
    "AllostaticCharter",
    "AllostaticComposedRecord",
    "AllostaticLoopEngine",
    "AllostaticStressEpisode",
    "VALID_AUTONOMY_LEVELS",
    "read_persisted_allostasis_state",
]
