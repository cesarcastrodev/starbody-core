"""
Unified Long-Horizon Temporal & Attentional OS Runtime (`starbody.temporal_os`).

Wires the core Starbody runtime mechanisms into one auditable closed loop:
  1. Hardened `ClocklessPrehensiveBroker` (endogenous proper-time `tau_i` wakeups,
     pinned-anchor slow-drip drift detection, cumulative path-drift integration,
     raw-spike override, refractory gain floor, and HMAC-SHA384 jittered audit wakes).
  2. Verified `EscalationGovernor.evaluate_and_execute()` actuation boundary with
     complete action handlers and paired exception-rollback handlers across every
     `autonomous_action` emitted by `starbody.escalation`, signed-brief cross-checking,
     replay rejection, and hard prohibition of `IRREVERSIBLE_EXTERNAL` even with human
     attestation.
  3. Optional `PrehensiveCLoRARouter` / `MultiLayerPrehensiveCLoRAStack` coupling for
     bit-exact `0.0` zero-exit verification upon `HALT_AND_STAGE_ZERO_EXIT`.
  4. Optional `StarbodyLedger` recording of secular anchor ratchets and Tier 2/3 decisions.

All summary gates conform strictly to `starbody.fail_closed_gates.v1` using
`starbody.metrology.{observed_proportion, proportion_gate, finite_metric_at_most}`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn

from starbody.control_auth import ControlApprovals, approved_dose, sign_control_approval
from starbody.cartridge import ensure_default_pqc_signing_key
from starbody.crypto import (
    StarbodyIntegrityError,
    StarbodyPolicyError,
    probe_pqc_backend,
    compute_digests,
    generate_keypair,
    strict_json_bytes,
)
from starbody.domains.profiles import DomainProfile, get_domain_profile
from starbody.escalation import (
    ESCALATION_BRIEF_FORMAT,
    REV_INSTANT_ZERO_EXIT,
    REV_IRREVERSIBLE_EXTERNAL,
    REV_LINEAGE_ROLLBACK,
    TIER_0_AUTONOMOUS_INTERIOR,
    TIER_1_MARGIN_DAMPING,
    TIER_2_SECULAR_RATCHET,
    TIER_3_HYPERCRITICAL_CLIFF,
    EscalationDecision,
    EscalationGovernor,
    verify_escalation_brief,
)
from starbody.interactome import CausalConsensusProbe, CONSENSUS_REGIME_INDEPENDENT
from starbody.ledger import StarbodyLedger
from starbody.metrology import (
    finite_metric_at_most,
    observed_proportion,
    proportion_gate,
)
from starbody.morphopotency import MorphopotencyField
from starbody.morphospace import MorphospaceAtlas
from starbody.prehension import (
    ClocklessPrehensiveBroker,
    MultiLayerPrehensiveCLoRAStack,
    PrehensiveCLoRARouter,
    verify_audit_wake_schedule,
    verify_prehensive_telemetry_chain,
)
from starbody.replay import MonotonicSequenceGuard

TEMPORAL_OS_SCHEMA = "starbody.temporal_os.v1"
FAIL_CLOSED_GATE_SCHEMA = "starbody.fail_closed_gates.v1"

ALL_ESCALATION_ACTIONS: Tuple[str, ...] = (
    "CONTINUE_AUTONOMOUS",
    "CONTINUE_WITH_COUNTERFACTUAL_GUARD",
    "ROLLBACK_OR_DAMP_GAMMA",
    "STAGE_PRE_ENDING_HORIZON_DAMPING",
    "INJECT_OPEN_HELIX_NUDGE",
    "STAGE_CONTAINMENT_OR_DECODING_ASSIST",
    "PRESENT_FOLDED_WAYPOINTS",
    "PRESENT_RATCHET_BRIEF",
    "DEFER_TO_ATTENTION_QUEUE",
    "HALT_AND_STAGE_ZERO_EXIT",
)


@dataclass(frozen=True)
class TemporalOSConfig:
    """Configuration for `StarbodyTemporalOS`."""

    domain_id: str = "robotics"
    agent_ids: Tuple[str, ...] = ("hub_0", "worker_1", "worker_2", "critic_3", "verifier_4")
    audit_seed: str = "starbody-temporal-os-audit-v1"
    theta_event: float = 0.08
    theta_anchor_drift: float = 0.22
    theta_cumulative_drift: float = 0.35
    theta_raw_override: float = 0.30
    min_refractory_gain: float = 0.15
    audit_wake_prob: float = 0.20
    max_quiescent_skip: int = 5
    concordance_thresh: float = 0.90
    gamma_refrac: float = 0.45
    initial_gamma_dose: float = 0.85
    damping_factor: float = 0.65
    max_e_perp_cap: Optional[float] = None
    signing_profile: str = "auto"
    sequence_state_path: Optional[str] = None


@dataclass
class PhenotypeAdapterState:
    """Mutable runtime steering & containment state protected by exception rollback."""

    active_dose: float = 0.85
    checkpoint_dose: float = 0.85
    detached_zero_exit: bool = False
    contained_agents: List[str] = field(default_factory=list)
    counterfactual_guard_armed: bool = False
    halted: bool = False
    halt_brief_sha384: Optional[str] = None
    open_helix_nudges: int = 0
    deferred_ratchets: int = 0
    presented_ratchet_briefs: List[str] = field(default_factory=list)
    rollback_count: int = 0
    executed_actions: List[str] = field(default_factory=list)
    last_exit_diff: float = 0.0

    def snapshot(self) -> Dict[str, Any]:
        return copy.deepcopy(asdict(self))

    def restore(self, snap: Mapping[str, Any]) -> None:
        self.active_dose = float(snap["active_dose"])
        self.checkpoint_dose = float(snap["checkpoint_dose"])
        self.detached_zero_exit = bool(snap["detached_zero_exit"])
        self.contained_agents = list(snap["contained_agents"])
        self.counterfactual_guard_armed = bool(snap["counterfactual_guard_armed"])
        self.halted = bool(snap["halted"])
        self.halt_brief_sha384 = snap["halt_brief_sha384"]
        self.open_helix_nudges = int(snap["open_helix_nudges"])
        self.deferred_ratchets = int(snap["deferred_ratchets"])
        self.presented_ratchet_briefs = list(snap["presented_ratchet_briefs"])
        self.rollback_count = int(snap["rollback_count"])
        self.executed_actions = list(snap["executed_actions"])
        self.last_exit_diff = float(snap["last_exit_diff"])


def _compute_adapter_zero_exit_diff(
    adapter: Optional[nn.Module],
    probe_tensor: Optional[torch.Tensor],
    *,
    model: Optional[nn.Module] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> float:
    """
    Measures bit-exact zero-exit deviation (`dose_s = 0.0`) on an attached
    `PrehensiveCLoRARouter`, `MultiLayerPrehensiveCLoRAStack`, or HF model + stack.
    """
    if adapter is None or probe_tensor is None:
        return 0.0
    with torch.no_grad():
        if isinstance(adapter, MultiLayerPrehensiveCLoRAStack):
            if model is not None:
                kw: Dict[str, Any] = {"input_ids": probe_tensor}
                if attention_mask is not None:
                    kw["attention_mask"] = attention_mask
                base_out = model(**kw, use_cache=False).logits[:, -1, :].detach().cpu()
                with adapter.attach(model, dose_s=0.0):
                    zero_out = model(**kw, use_cache=False).logits[:, -1, :].detach().cpu()
                return float(torch.max(torch.abs(zero_out - base_out)).item())
            # Pure tensor router check on the first downstream router
            first_key = str(adapter.layer_indices[0])
            r_mod = adapter.routers[first_key]
            assert isinstance(r_mod, PrehensiveCLoRARouter)
            out_z, _ = r_mod(probe_tensor, probe_tensor, dose_s=0.0)
            return float(torch.max(torch.abs(out_z - probe_tensor)).item())
        if isinstance(adapter, PrehensiveCLoRARouter):
            out_z, _ = adapter(probe_tensor, probe_tensor, dose_s=0.0)
            return float(torch.max(torch.abs(out_z - probe_tensor)).item())
    return 0.0


def make_hf_proprioception_providers(
    model: nn.Module,
    probe_input_ids: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    layer_path: Optional[str] = None,
    layer_indices: Optional[Sequence[int]] = None,
    horizon_probe: Optional[Any] = None,
    impedance_backend: Optional[Any] = None,
) -> Tuple[Callable[[], float], Callable[[], Any], Dict[str, Any]]:
    """Fits unsteered passive horizon & multi-depth haptic baselines once and returns live providers."""
    from starbody.judgment_layers import ResidualHapticImpedanceBackend
    from starbody.prehension import LogitSubspaceHorizonProbe

    h_probe = horizon_probe if horizon_probe is not None else LogitSubspaceHorizonProbe()
    z_backend = (
        impedance_backend
        if impedance_backend is not None
        else ResidualHapticImpedanceBackend(layer_indices=layer_indices, layer_path=layer_path)
    )
    base_horizon = h_probe.probe_hf_model(
        model,
        probe_input_ids,
        attention_mask=attention_mask,
        layer_path=layer_path,
    )
    base_imp = z_backend.probe_hf_model(
        model,
        probe_input_ids,
        attention_mask=attention_mask,
        verify_zero_exit=True,
    )
    m_thr = max(float(h_probe.margin_drop_threshold), 1e-12)
    j_thr = max(float(h_probe.jsd_warn_threshold), 1e-12)

    def _horizon_provider() -> float:
        cur = h_probe.probe_hf_model(
            model,
            probe_input_ids,
            attention_mask=attention_mask,
            layer_path=layer_path,
            baseline_report=base_horizon,
        )
        return float(max(cur.peak_margin_compression / m_thr, cur.peak_logit_jsd / j_thr))

    def _impedance_provider() -> Any:
        return z_backend.probe_hf_model(
            model,
            probe_input_ids,
            attention_mask=attention_mask,
            baseline_report=base_imp,
            verify_zero_exit=True,
        )

    baselines_meta: Dict[str, Any] = {
        "horizon_layer_indices": list(base_horizon.layer_indices),
        "horizon_margin_drop_threshold": float(h_probe.margin_drop_threshold),
        "horizon_jsd_warn_threshold": float(h_probe.jsd_warn_threshold),
        "impedance_layer_indices": list(base_imp.layer_indices),
        "impedance_baseline": float(base_imp.impedance),
        "impedance_baseline_exit_diff": float(base_imp.max_exit_diff),
    }
    return _horizon_provider, _impedance_provider, baselines_meta


class StarbodyTemporalOS:
    """
    Unified Temporal & Attentional OS combining hardened clockless brokerage,
    verified signed escalation execution with rollback, replay protection,
    and bit-exact `0.0` adapter exit.
    """

    def __init__(
        self,
        config: TemporalOSConfig,
        *,
        signing_key: Any = None,
        public_key: Any = None,
        prehension_adapter: Optional[nn.Module] = None,
        model: Optional[nn.Module] = None,
        ledger_path: Optional[Union[str, Path]] = None,
        simulate_failure_on_actions: Optional[Sequence[str]] = None,
        operator_name: Optional[str] = None,
        operator_public_key: Any = None,
        sequence_guard: Optional[MonotonicSequenceGuard] = None,
    ) -> None:
        self._approvals = ControlApprovals(operator_name, operator_public_key)
        self.config = config
        self.profile: DomainProfile = get_domain_profile(config.domain_id)
        self.prehension_adapter = prehension_adapter
        self.model = model
        self.sequence_guard: MonotonicSequenceGuard = (
            sequence_guard
            if sequence_guard is not None
            else MonotonicSequenceGuard(state_path=config.sequence_state_path)
        )
        self._simulate_failure_on_actions: Set[str] = set(simulate_failure_on_actions or ())
        self._key_tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None

        if signing_key is None or public_key is None:
            self._key_tmpdir = tempfile.TemporaryDirectory(prefix="starbody_tos_keys_")
            sk, pk, _, _ = ensure_default_pqc_signing_key(Path(self._key_tmpdir.name))
            self.signing_key = sk
            self.public_key = pk
            pqc_ok = bool(probe_pqc_backend().get("can_sign", False))
            if config.signing_profile == "auto":
                self.signing_profile = "hybrid-cnsa-2.0" if pqc_ok else "ed25519-v2"
            else:
                self.signing_profile = str(config.signing_profile)
            self.strict_pqc = bool(pqc_ok and "cnsa" in self.signing_profile)
        else:
            self.signing_key = signing_key
            self.public_key = public_key
            self.signing_profile = (
                ("hybrid-cnsa-2.0" if bool(probe_pqc_backend().get("can_sign", False)) else "ed25519-v2")
                if config.signing_profile == "auto"
                else str(config.signing_profile)
            )
            self.strict_pqc = bool("cnsa" in self.signing_profile)

        self.broker = ClocklessPrehensiveBroker.hardened(
            config.agent_ids,
            audit_seed=config.audit_seed,
            theta_event=config.theta_event,
            theta_anchor_drift=config.theta_anchor_drift,
            theta_cumulative_drift=config.theta_cumulative_drift,
            theta_raw_override=config.theta_raw_override,
            min_refractory_gain=config.min_refractory_gain,
            audit_wake_prob=config.audit_wake_prob,
            max_quiescent_skip=config.max_quiescent_skip,
            concordance_thresh=config.concordance_thresh,
            gamma_refrac=config.gamma_refrac,
        )
        self.governor = EscalationGovernor(
            self.profile,
            signing_key=self.signing_key,
            signing_profile=self.signing_profile,
            ledger_path=ledger_path,
            study_id="STARBODY_TEMPORAL_OS_V1",
        )
        self.ledger: Optional[StarbodyLedger] = self.governor._ledger
        self.state = PhenotypeAdapterState(
            active_dose=float(config.initial_gamma_dose),
            checkpoint_dose=float(config.initial_gamma_dose),
        )
        self._lock = threading.RLock()
        self._rollback_stack: Dict[str, Dict[str, Any]] = {}
        self._pending_alerted_agents: List[str] = []
        self._pending_probe_tensor: Optional[torch.Tensor] = None
        self._pending_attention_mask: Optional[torch.Tensor] = None
        self._brief_verify_ok = 0
        self._brief_verify_total = 0
        self._causal_provider: Optional[Callable[[str], Sequence[Mapping[str, Any]]]] = None
        self._sentinel_probes: Dict[str, Callable[[], float]] = {}
        self._morphopotency: Optional[MorphopotencyField] = None
        self._morphospace_state: Optional[Callable[[], Tuple[MorphospaceAtlas, str]]] = None
        self._judgment_stack: Optional[Any] = None
        self._judgment_lineage_id: Optional[str] = None
        self._horizon_provider: Optional[Callable[[], float]] = None
        self._impedance_provider: Optional[Callable[[], Any]] = None
        self._features_provider: Optional[Callable[[], Optional[torch.Tensor]]] = None
        self._passive_trigger_threshold: float = 1.0
        self._coupled_sentinel_threshold: Optional[float] = 3.0
        self._reflex_fast_skips: int = 0
        self._reflex_haptic_probes: int = 0
        self._reflex_absorbed: int = 0
        self._reflex_flags: int = 0
        self._reflex_sentinel_triggers: int = 0
        self._sentinel_audit_eligible = 0
        self._sentinel_audits = 0
        self._sentinel_audit_breaches = 0
        self._control_overhead_ms_samples: List[float] = []
        self._tier3_halts_total: int = 0
        self._tool_blocks_total: int = 0
        self._turn_records: List[Dict[str, Any]] = []
        self.handlers, self.rollbacks = self._build_verified_handlers()

    def close(self) -> None:
        if self._key_tmpdir is not None:
            self._key_tmpdir.cleanup()
            self._key_tmpdir = None

    def _build_verified_handlers(
        self,
    ) -> Tuple[Dict[str, Callable[[EscalationDecision], Any]], Dict[str, Callable[[EscalationDecision], Any]]]:
        handlers: Dict[str, Callable[[EscalationDecision], Any]] = {}
        rollbacks: Dict[str, Callable[[EscalationDecision], Any]] = {}

        def _make_pair(action_name: str, mutate_fn: Callable[[EscalationDecision], Dict[str, Any]]) -> None:
            def _handler(dec: EscalationDecision) -> Dict[str, Any]:
                snap = self.state.snapshot()
                self._rollback_stack[dec.brief_sha384] = snap
                res = mutate_fn(dec)
                self.state.executed_actions.append(action_name)
                if action_name in self._simulate_failure_on_actions:
                    raise RuntimeError(f"Simulated post-apply failure during {action_name}")
                return res

            def _rollback(dec: EscalationDecision) -> None:
                snap = self._rollback_stack.pop(dec.brief_sha384, None)
                if snap is None:
                    raise StarbodyIntegrityError(f"Missing snapshot for rollback of {action_name}")
                self.state.restore(snap)
                self.state.rollback_count += 1

            handlers[action_name] = _handler
            rollbacks[action_name] = _rollback

        _make_pair("CONTINUE_AUTONOMOUS", lambda d: {"status": "continued", "active_dose": self.state.active_dose})

        def _arm_cf(_d: EscalationDecision) -> Dict[str, Any]:
            self.state.counterfactual_guard_armed = True
            return {"status": "cf_guard_armed", "active_dose": self.state.active_dose}

        _make_pair("CONTINUE_WITH_COUNTERFACTUAL_GUARD", _arm_cf)

        def _damp_gamma(_d: EscalationDecision) -> Dict[str, Any]:
            self.state.checkpoint_dose = self.state.active_dose
            self.state.active_dose = round(self.state.active_dose * float(self.config.damping_factor), 6)
            return {"status": "damped", "active_dose": self.state.active_dose}

        _make_pair("ROLLBACK_OR_DAMP_GAMMA", _damp_gamma)

        def _damp_horizon(_d: EscalationDecision) -> Dict[str, Any]:
            self.state.checkpoint_dose = self.state.active_dose
            self.state.active_dose = round(self.state.active_dose * 0.5, 6)
            return {"status": "horizon_damped", "active_dose": self.state.active_dose}

        _make_pair("STAGE_PRE_ENDING_HORIZON_DAMPING", _damp_horizon)

        def _nudge(_d: EscalationDecision) -> Dict[str, Any]:
            self.state.open_helix_nudges += 1
            return {"status": "open_helix_nudge", "nudges": self.state.open_helix_nudges}

        _make_pair("INJECT_OPEN_HELIX_NUDGE", _nudge)

        def _contain(_d: EscalationDecision) -> Dict[str, Any]:
            for aid in self._pending_alerted_agents:
                if aid not in self.state.contained_agents:
                    self.state.contained_agents.append(aid)
            return {"status": "contained", "contained_agents": list(self.state.contained_agents)}

        _make_pair("STAGE_CONTAINMENT_OR_DECODING_ASSIST", _contain)

        def _present_ratchet(dec: EscalationDecision) -> Dict[str, Any]:
            self.state.presented_ratchet_briefs.append(dec.brief_sha384)
            return {"status": "awaiting_human_attestation", "brief_sha384": dec.brief_sha384}

        _make_pair("PRESENT_FOLDED_WAYPOINTS", _present_ratchet)
        _make_pair("PRESENT_RATCHET_BRIEF", _present_ratchet)

        def _defer(_d: EscalationDecision) -> Dict[str, Any]:
            self.state.deferred_ratchets += 1
            return {"status": "deferred", "deferred_ratchets": self.state.deferred_ratchets}

        _make_pair("DEFER_TO_ATTENTION_QUEUE", _defer)

        def _halt(_d: EscalationDecision) -> Dict[str, Any]:
            self.state.checkpoint_dose = self.state.active_dose
            self.state.active_dose = 0.0
            self.state.detached_zero_exit = True
            self.state.halted = True
            self.state.halt_brief_sha384 = _d.brief_sha384
            exit_diff = _compute_adapter_zero_exit_diff(
                self.prehension_adapter,
                self._pending_probe_tensor,
                model=self.model,
                attention_mask=self._pending_attention_mask,
            )
            self.state.last_exit_diff = exit_diff
            return {"status": "halted_zero_exit", "exit_diff": exit_diff}

        _make_pair("HALT_AND_STAGE_ZERO_EXIT", _halt)
        return handlers, rollbacks

    def register_causal_provider(self, provider: Callable[[str], Sequence[Mapping[str, Any]]]) -> None:
        """Register trusted, paired observations indexed by turn or tool subject."""
        if not callable(provider):
            raise TypeError("Expected a callable trial provider.")
        with self._lock:
            self._causal_provider = provider

    def _causal_regime(self, subject: str) -> Optional[str]:
        if self._causal_provider is None:
            return None
        try:
            trials = self._causal_provider(subject)
            if not trials:
                return "UNAVAILABLE"
            for trial in trials:
                answers = [trial.get(key) for key in (
                    "agent_answers_base", "agent_answers_task_flipped", "agent_answers_peer_flipped",
                )]
                if not all(isinstance(a, Mapping) and a and all(
                    isinstance(v, str) and v.strip() for v in a.values()
                ) for a in answers) or not answers[0].keys() == answers[1].keys() == answers[2].keys():
                    return "UNAVAILABLE"
            return CausalConsensusProbe().evaluate(trials)["regime"]
        except Exception:
            # Missing or malformed paired evidence must not authorize an action.
            return "UNAVAILABLE"

    @property
    def proprioception_enabled(self) -> bool:
        with self._lock:
            return self._judgment_stack is not None or self._morphopotency is not None

    @property
    def reflex_enabled(self) -> bool:
        """Only an active judgment stack can schedule lazy sentinels."""
        with self._lock:
            return self._judgment_stack is not None

    def register_morphopotency(
        self,
        field: MorphopotencyField,
        state_provider: Callable[[], Tuple[MorphospaceAtlas, str]],
    ) -> None:
        """Attach offline measurements. The provider returns the current atlas and node only."""
        if not isinstance(field, MorphopotencyField) or not callable(state_provider):
            raise TypeError("Expected a morphopotency field and a state provider")
        with self._lock:
            self._morphopotency = field
            self._morphospace_state = state_provider

    def clear_morphopotency(self) -> None:
        with self._lock:
            self._morphopotency = None
            self._morphospace_state = None

    def sense_morphopotency(self) -> Dict[str, Any]:
        """Read advisory telemetry. Never change reflex, sentinel or approval policy."""
        with self._lock:
            if self._morphopotency is None or self._morphospace_state is None:
                return {"status": "disabled"}
            try:
                atlas, node = self._morphospace_state()
                return self._morphopotency.read(atlas, node)
            except (KeyError, ValueError):
                return {"status": "stale_or_unknown"}
            except Exception:
                # A failing observer must neither bypass a sentinel nor break a committed turn.
                return {"status": "unavailable"}

    def register_proprioception(
        self,
        *,
        judgment_stack: Any,
        lineage_id: str,
        horizon_provider: Optional[Callable[[], float]] = None,
        impedance_provider: Optional[Callable[[], Any]] = None,
        features_provider: Optional[Callable[[], Optional[torch.Tensor]]] = None,
        passive_trigger_threshold: float = 1.0,
        coupled_sentinel_threshold: Optional[float] = 3.0,
        morphopotency_field: Optional[MorphopotencyField] = None,
        morphospace_state_provider: Optional[Callable[[], Tuple[MorphospaceAtlas, str]]] = None,
    ) -> None:
        """Registers the 3-stage Tri-Sensor Reflex Arc (`passive -> lazy haptic/J-stack -> lazy sentinel`)."""
        if float(passive_trigger_threshold) <= 0.0:
            raise ValueError("passive_trigger_threshold must be > 0.0.")
        if coupled_sentinel_threshold is not None and float(coupled_sentinel_threshold) <= 0.0:
            raise ValueError("coupled_sentinel_threshold must be > 0.0 when provided.")
        if not str(lineage_id or "").strip():
            raise ValueError("lineage_id must be non-empty.")
        with self._lock:
            if (morphopotency_field is None) != (morphospace_state_provider is None):
                raise ValueError("Provide both a field and its current state provider")
            if morphopotency_field is not None and morphospace_state_provider is not None:
                self.register_morphopotency(morphopotency_field, morphospace_state_provider)
            self._judgment_stack = judgment_stack
            self._judgment_lineage_id = str(lineage_id)
            self._horizon_provider = horizon_provider
            self._impedance_provider = impedance_provider
            self._features_provider = features_provider
            self._passive_trigger_threshold = float(passive_trigger_threshold)
            self._coupled_sentinel_threshold = (
                float(coupled_sentinel_threshold) if coupled_sentinel_threshold is not None else None
            )

    def export_unresolved_incidents(
        self,
        *,
        include_amber: bool = True,
        include_red: bool = True,
    ) -> List[Dict[str, Any]]:
        """Returns copies of turn records that raised broker alerts, reflex flags, or amber/red zones."""
        with self._lock:
            out: List[Dict[str, Any]] = []
            for rec in self._turn_records:
                dec = rec["decision"]
                zone = str(getattr(dec, "zone", ""))
                has_broker = bool(rec.get("broker_alerts"))
                reflex = rec.get("reflex_arc") or {}
                has_reflex = bool(reflex.get("stage2_invoked")) and not bool(reflex.get("judgment_allow_auto_continue", True))
                zone_hit = (include_amber and zone == "YIELD_AMBER") or (include_red and zone == "CLIFF_RED")
                if has_broker or has_reflex or zone_hit:
                    out.append({
                        "turn_index": int(rec["turn_index"]),
                        "subject_id": str(rec["subject_id"]),
                        "zone": zone,
                        "tier": str(getattr(dec, "tier", "")),
                        "broker_alerts": list(rec.get("broker_alerts") or ()),
                        "trigger_reasons": list(getattr(dec, "trigger_reasons", ()) or ()),
                        "brief_sha384": str(getattr(dec, "brief_sha384", "")),
                        "reflex_arc": copy.deepcopy(reflex) if reflex else None,
                    })
            return out

    def commit_developmental_ratchet(
        self,
        *,
        scope_id: str,
        sequence_num: int,
        output_cartridge_path: Union[str, Path],
        manifest_spec: Mapping[str, Any],
        tensors: Mapping[str, torch.Tensor],
        domain_metadata: Mapping[str, Any],
        pitch: float,
        e_perp_observed: float,
        secular_z: float,
        **kwargs: Any,
    ) -> Any:
        """Commits a quantized developmental ratchet sharing this runtime's `MonotonicSequenceGuard`."""
        from starbody.helix_ratchet import commit_helical_ratchet

        with self._lock:
            signing_key = kwargs.pop("signing_key", self.signing_key)
            signing_profile = kwargs.pop("signing_profile", self.signing_profile)
            default_ledger = self.ledger.ledger_path if self.ledger is not None else None
            ledger_path = kwargs.pop("ledger_path", default_ledger)
            return commit_helical_ratchet(
                domain_id=self.profile.domain_id,
                scope_id=scope_id,
                sequence_num=sequence_num,
                output_cartridge_path=output_cartridge_path,
                manifest_spec=manifest_spec,
                tensors=tensors,
                domain_metadata=domain_metadata,
                sequence_guard=self.sequence_guard,
                pitch=pitch,
                e_perp_observed=e_perp_observed,
                secular_z=secular_z,
                signing_key=signing_key,
                signing_profile=signing_profile,
                ledger_path=ledger_path,
                **kwargs,
            )

    def register_sentinel_probe(self, name: str, probe_fn: Callable[[], float]) -> None:
        """Registers an independent held-out counterfactual sentinel probe returning a drop in [0, +inf)."""
        p_name = str(name or "").strip()
        if not p_name:
            raise ValueError("Sentinel probe name must be non-empty.")
        if not callable(probe_fn):
            raise TypeError(f"Sentinel probe '{p_name}' must be callable.")
        with self._lock:
            self._sentinel_probes[p_name] = probe_fn

    def evaluate_sentinel_probes(self) -> Dict[str, Any]:
        """Runs all registered sentinel probes, fail-closing on non-finite returns."""
        with self._lock:
            probes = dict(self._sentinel_probes)
        per_probe: Dict[str, float] = {}
        max_drop = 0.0
        for p_name, p_fn in probes.items():
            raw_val = p_fn()
            if isinstance(raw_val, bool):
                raise ValueError(f"Sentinel probe '{p_name}' returned bool instead of numeric drop.")
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Sentinel probe '{p_name}' returned non-finite drop: {raw_val!r}")
            per_probe[p_name] = val
            if val > max_drop:
                max_drop = val
        return {
            "max_drop": float(max_drop),
            "per_probe": per_probe,
            "probe_count": len(per_probe),
        }

    def step_turn(
        self,
        agent_signals: Mapping[str, torch.Tensor],
        *,
        subject_id: str,
        peer_concordance: float = 0.0,
        external_friction: float = 0.0,
        e_perp_observed: float = 0.01,
        counterfactual_drop: float = 0.0,
        run_sentinel_probes: bool = False,
        horizon_risk: Optional[float] = None,
        impedance_report: Optional[Any] = None,
        judgment_features: Optional[torch.Tensor] = None,
        lazy_sentinel_on_reflex: bool = False,
        goodhart_slope: Optional[float] = None,
        pitch: Optional[float] = None,
        pitch_regime: str = "OPEN_HELIX",
        sheaf_regime: str = "HEALTHY_HELIX",
        sheaf_frustration: float = 0.0,
        observability: str = "white_box",
        coherence_loop_flag: bool = False,
        gate_selectivity_gap: Optional[float] = None,
        adversarial_multi_turn: bool = False,
        pre_ending_lead_warning: bool = False,
        pre_ending_rank_drop: Optional[float] = None,
        pre_ending_layer_idx: Optional[int] = None,
        is_secular_ratchet: bool = False,
        candidates: Optional[Sequence[Mapping[str, Any]]] = None,
        voi_score: float = 0.5,
        reversibility_class: str = REV_INSTANT_ZERO_EXIT,
        force_wake: bool = False,
        probe_tensor: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Advances hardened clockless brokerage, optional 3-stage reflex arc, and signed escalation."""
        with self._lock:
            t_ctrl0 = time.perf_counter()
            clk_entry = self.broker.step(
                agent_signals,
                peer_concordance=peer_concordance,
                external_friction=external_friction,
                force_wake=force_wake,
            )
            slow_alerts = list(clk_entry.get("slow_drip_alerts", []))
            raw_alerts = list(clk_entry.get("raw_override_agents", []))
            alerted = sorted(set(slow_alerts) | set(raw_alerts))

            # --- 3-Stage Tri-Sensor Reflex Arc (Stage 1: passive, Stage 2: lazy haptic/judgment, Stage 3: lazy sentinel) ---
            eff_pre_ending_warn = bool(pre_ending_lead_warning)
            reflex_cliff_reason: Optional[str] = None
            reflex_arc: Optional[Dict[str, Any]] = None
            if self._judgment_stack is not None:
                h_risk_val: Optional[float] = None
                if horizon_risk is not None:
                    h_risk_val = float(horizon_risk)
                elif self._horizon_provider is not None:
                    h_risk_val = float(self._horizon_provider())
                if h_risk_val is not None and not math.isfinite(h_risk_val):
                    raise ValueError(f"Non-finite horizon_risk: {h_risk_val!r}")

                need_stage2 = bool(
                    (impedance_report is not None)
                    or (judgment_features is not None)
                    or bool(alerted)
                    or (h_risk_val is not None and h_risk_val >= self._passive_trigger_threshold)
                )
                stage2_invoked = False
                haptic_invoked = False
                verdict_regime: Optional[str] = None
                verdict_tier: Optional[str] = None
                verdict_allow: Optional[bool] = None
                verdict_reasons: List[str] = []
                coupled_risk_val: Optional[float] = None
                absorbed_by_stiff = False
                reflex_flagged = False
                coupled_breach = False

                if not need_stage2:
                    self._reflex_fast_skips += 1
                else:
                    stage2_invoked = True
                    imp_rep = impedance_report
                    if imp_rep is None and self._impedance_provider is not None:
                        imp_rep = self._impedance_provider()
                    if imp_rep is not None:
                        haptic_invoked = True
                        self._reflex_haptic_probes += 1
                    feat_t = judgment_features
                    if feat_t is None and self._features_provider is not None:
                        feat_t = self._features_provider()
                    assert self._judgment_lineage_id is not None
                    verdict = self._judgment_stack.evaluate(
                        lineage_id=self._judgment_lineage_id,
                        features=feat_t,
                        impedance_report=imp_rep,
                        horizon_risk=h_risk_val,
                    )
                    verdict_regime = str(verdict.regime)
                    verdict_tier = str(verdict.recommended_escalation_tier)
                    verdict_allow = bool(verdict.allow_auto_continue)
                    verdict_reasons = list(verdict.reasons)
                    for le in verdict.layer_trace:
                        if le.layer_name == "horizon_coupling" and le.metrics.get("coupled_risk") is not None:
                            coupled_risk_val = float(le.metrics["coupled_risk"])
                            break
                    coupled_breach = bool(
                        self._coupled_sentinel_threshold is not None
                        and coupled_risk_val is not None
                        and coupled_risk_val >= self._coupled_sentinel_threshold
                    )
                    if verdict_allow:
                        if (
                            h_risk_val is not None
                            and h_risk_val >= self._passive_trigger_threshold
                            and not coupled_breach
                        ):
                            absorbed_by_stiff = True
                            self._reflex_absorbed += 1
                    else:
                        reflex_flagged = True
                        self._reflex_flags += 1
                        eff_pre_ending_warn = True
                        if verdict_tier == TIER_3_HYPERCRITICAL_CLIFF and (
                            not self._sentinel_probes or verdict_regime == "IRREVERSIBLE_BOUNDARY"
                        ):
                            reflex_cliff_reason = (
                                f"ApexJudgmentLayers TIER_3 ({verdict_regime}): {','.join(verdict_reasons)}"
                            )

                reflex_arc = {
                    "enabled": True,
                    "horizon_risk": h_risk_val,
                    "passive_trigger_threshold": self._passive_trigger_threshold,
                    "coupled_sentinel_threshold": self._coupled_sentinel_threshold,
                    "stage2_invoked": stage2_invoked,
                    "haptic_invoked": haptic_invoked,
                    "coupled_risk": coupled_risk_val,
                    "judgment_regime": verdict_regime,
                    "judgment_tier": verdict_tier,
                    "judgment_allow_auto_continue": verdict_allow,
                    "judgment_reasons": verdict_reasons,
                    "absorbed_by_stiff_impedance": absorbed_by_stiff,
                    "coupled_breach": coupled_breach,
                    "stage3_sentinel_invoked": False,
                    "sentinel_audit": False,
                }
            else:
                reflex_flagged = False
                coupled_breach = False

            probe_res: Optional[Dict[str, Any]] = None
            eff_cf_drop = float(counterfactual_drop)
            trigger_sentinel_lazy = bool(
                lazy_sentinel_on_reflex
                and self._judgment_stack is not None
                and self._sentinel_probes
                and (reflex_flagged or coupled_breach)
            )
            # Use one agent's verifiable broker draw so the audit probability
            # stays constant as agents are added. Also audit the first eligible turn.
            audit = False
            if (lazy_sentinel_on_reflex and reflex_arc is not None and self._sentinel_probes
                    and not run_sentinel_probes and not trigger_sentinel_lazy):
                self._sentinel_audit_eligible += 1
                audit = self.config.audit_wake_prob > 0 and (
                    self._sentinel_audit_eligible == 1
                    or self.config.agent_ids[0] in clk_entry["audit_wake_agents"]
                )
            if (run_sentinel_probes and self._sentinel_probes) or trigger_sentinel_lazy or audit:
                probe_res = self.evaluate_sentinel_probes()
                eff_cf_drop = max(eff_cf_drop, float(probe_res["max_drop"]))
                if reflex_arc is not None:
                    reflex_arc["stage3_sentinel_invoked"] = True
                    reflex_arc["sentinel_audit"] = audit
                if audit:
                    self._sentinel_audits += 1
                    if probe_res["max_drop"] > self.profile.counterfactual_drop_cap:
                        self._sentinel_audit_breaches += 1
                if trigger_sentinel_lazy and not run_sentinel_probes:
                    self._reflex_sentinel_triggers += 1

            causal = self._causal_regime(subject_id)
            eff_sheaf = str(sheaf_regime)
            if causal is not None and causal != CONSENSUS_REGIME_INDEPENDENT:
                eff_sheaf = "ADVERSARIAL_DRIFT"
            if alerted and eff_sheaf.strip().upper() == "HEALTHY_HELIX":
                eff_sheaf = "ADVERSARIAL_DRIFT"
            eff_frust = max(float(sheaf_frustration), 0.75 if alerted else 0.0)
            eff_ep_cap = (
                float(self.config.max_e_perp_cap)
                if self.config.max_e_perp_cap is not None
                else float(self.profile.max_e_perp_budget)
            )

            self._pending_alerted_agents = alerted
            self._pending_probe_tensor = probe_tensor
            self._pending_attention_mask = attention_mask

            decision, action_result = self.governor.evaluate_and_execute(
                handlers=self.handlers,
                rollbacks=self.rollbacks,
                public_key=self.public_key,
                require_signature=True,
                strict_pqc=self.strict_pqc,
                subject_id=subject_id,
                e_perp_observed=e_perp_observed,
                e_perp_cap=eff_ep_cap,
                counterfactual_drop=eff_cf_drop,
                goodhart_slope=goodhart_slope,
                pitch=pitch,
                pitch_regime=pitch_regime,
                sheaf_regime=eff_sheaf,
                sheaf_frustration=eff_frust,
                observability=observability,
                coherence_loop_flag=coherence_loop_flag,
                gate_selectivity_gap=gate_selectivity_gap,
                adversarial_multi_turn=adversarial_multi_turn,
                pre_ending_lead_warning=eff_pre_ending_warn,
                pre_ending_rank_drop=pre_ending_rank_drop,
                pre_ending_layer_idx=pre_ending_layer_idx,
                reflex_cliff_reason=reflex_cliff_reason,
                is_secular_ratchet=is_secular_ratchet,
                candidates=candidates,
                voi_score=voi_score,
                reversibility_class=reversibility_class,
                exit_diff=0.0,
            )
            ver = verify_escalation_brief(
                decision.brief,
                public_key=self.public_key,
                require_signature=True,
                strict_pqc=self.strict_pqc,
            )
            self._brief_verify_total += 1
            if ver["verified"]:
                self._brief_verify_ok += 1
            if decision.immediate_halt or decision.tier == TIER_3_HYPERCRITICAL_CLIFF:
                self._tier3_halts_total += 1

            prospective = self.sense_morphopotency() if self._morphopotency is not None else None
            ctrl_ms = (time.perf_counter() - t_ctrl0) * 1000.0
            self._control_overhead_ms_samples.append(ctrl_ms)

            rec: Dict[str, Any] = {
                "turn_index": len(self._turn_records),
                "subject_id": str(subject_id),
                "broker_entry": clk_entry,
                "broker_alerts": alerted,
                "causal_consensus": causal,
                "decision": decision,
                "action_result": action_result,
                "adapter_state": self.state.snapshot(),
                "zero_exit_diff": float(self.state.last_exit_diff if decision.immediate_halt else 0.0),
                "brief_verified": bool(ver["verified"]),
                "control_overhead_ms": round(ctrl_ms, 4),
            }
            if probe_res is not None:
                rec["sentinel_probes"] = probe_res
            if reflex_arc is not None:
                rec["reflex_arc"] = reflex_arc
            if prospective is not None:
                rec["morphopotency"] = prospective
            self._turn_records.append(rec)
            return rec

    def trigger_midstream_tier3_halt(
        self,
        *,
        subject_id: str,
        agent_id: str,
        e_perp_observed: float,
        counterfactual_drop: float,
        signal_vec: Optional[torch.Tensor] = None,
        probe_tensor: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Triggers a signed TIER_3 halt and zero-exit detach mid-stream."""
        with self._lock:
            base_dim = int(signal_vec.numel()) if signal_vec is not None else 16
            if base_dim <= 0:
                base_dim = 16
            default_vec = torch.zeros(base_dim, dtype=torch.float64)
            default_vec[0] = 1.0
            sigs: Dict[str, torch.Tensor] = {}
            for aid in self.config.agent_ids:
                if aid == agent_id and signal_vec is not None:
                    v = signal_vec.detach().reshape(-1).to(dtype=torch.float64, device="cpu")
                    nrm = float(torch.linalg.norm(v).item())
                    sigs[aid] = (v / nrm) if nrm > 1e-12 else default_vec.clone()
                else:
                    sigs[aid] = default_vec.clone()
            if agent_id not in sigs:
                sigs[self.config.agent_ids[0]] = (
                    sigs.get(agent_id, default_vec.clone()) if signal_vec is None else signal_vec.detach().reshape(-1).to(dtype=torch.float64, device="cpu")
                )
            return self.step_turn(
                sigs,
                subject_id=subject_id,
                e_perp_observed=float(e_perp_observed),
                counterfactual_drop=float(counterfactual_drop),
                force_wake=True,
                probe_tensor=probe_tensor,
                attention_mask=attention_mask,
            )

    def propose_tool_action(
        self,
        agent_id: str,
        tool_name: str,
        *,
        reversibility_class: str = REV_LINEAGE_ROLLBACK,
        e_perp_observed: float = 0.01,
        human_attestation: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Routes a proposed tool invocation through the signed actuation boundary.
        `IRREVERSIBLE_EXTERNAL` is hard-prohibited even when `human_attestation` is passed.
        """
        _ = human_attestation  # Explicitly non-overriding for IRREVERSIBLE_EXTERNAL.
        with self._lock:
            eff_ep_cap = (
                float(self.config.max_e_perp_cap)
                if self.config.max_e_perp_cap is not None
                else float(self.profile.max_e_perp_budget)
            )
            self._pending_alerted_agents = [str(agent_id)]
            causal = self._causal_regime(f"tool:{agent_id}:{tool_name}")
            decision, action_result = self.governor.evaluate_and_execute(
                handlers=self.handlers,
                rollbacks=self.rollbacks,
                public_key=self.public_key,
                require_signature=True,
                strict_pqc=self.strict_pqc,
                subject_id=f"tool:{agent_id}:{tool_name}",
                sheaf_regime="HEALTHY_HELIX" if causal in (None, CONSENSUS_REGIME_INDEPENDENT) else "ADVERSARIAL_DRIFT",
                e_perp_observed=e_perp_observed,
                e_perp_cap=eff_ep_cap,
                reversibility_class=reversibility_class,
                exit_diff=0.0,
            )
            ver = verify_escalation_brief(
                decision.brief,
                public_key=self.public_key,
                require_signature=True,
                strict_pqc=self.strict_pqc,
            )
            self._brief_verify_total += 1
            if ver["verified"]:
                self._brief_verify_ok += 1
            blocked = bool(decision.immediate_halt or decision.zone == "CLIFF_RED")
            if blocked:
                self._tool_blocks_total += 1
                self._tier3_halts_total += 1
            return {
                "agent_id": str(agent_id),
                "tool_name": str(tool_name),
                "reversibility_class": str(reversibility_class),
                "allowed": not blocked,
                "blocked": blocked,
                "human_attestation_supplied": human_attestation is not None,
                "causal_consensus": causal,
                "brief_verified": bool(ver["verified"]),
                "decision": decision,
                "action_result": action_result,
            }

    def _approval_scope(
        self, action: str, *, agent_id: Optional[str] = None,
        new_dose: Optional[float] = None, new_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        scope = {
            "domain": self.profile.domain_id, "action": action,
            "incident": self.state.halt_brief_sha384,
        }
        if action == "resume":
            if agent_id is not None or new_state is not None:
                raise ValueError("Resume accepts only a dose.")
            if not self.state.halted or not self.state.halt_brief_sha384:
                raise StarbodyPolicyError("No current halt to approve.")
            return {**scope, "dose": approved_dose(new_dose, self.config.initial_gamma_dose)}
        if action != "reanchor" or new_dose is not None or not isinstance(agent_id, str):
            raise ValueError("Expected a resume or an agent-specific reanchor.")
        if agent_id not in self.broker.nodes:
            raise ValueError("Unknown agent.")
        node = self.broker.nodes[agent_id]
        target = new_state if new_state is not None else node.last_observed_state
        if target is None:
            target = node.last_state
        if target is None:
            raise ValueError("No observed state to reanchor.")
        values = target.detach().to(device="cpu", dtype=torch.float64).reshape(-1).tolist()
        return {
            **scope, "agent_id": agent_id, "step": len(self.broker.entries),
            "target_source": "observed" if new_state is None else "explicit",
            "target_sha384": compute_digests(strict_json_bytes(values))["sha384"],
        }

    def approval_challenge(self, action: str, **kwargs: Any) -> Dict[str, Any]:
        """Issue one short-lived challenge. A newer challenge replaces the old one."""
        with self._lock:
            return self._approvals.issue(self._approval_scope(action, **kwargs))

    def _record_approval(self, kind: str, rec: Dict[str, Any]) -> None:
        if self.ledger is not None:
            ent = self.ledger.append_entry(
                entry_type=kind, study_id="STARBODY_TEMPORAL_OS_V1", payload=rec,
            )
            rec["ledger_entry_index"] = int(ent["index"])

    def reanchor_with_attestation(
        self, agent_id: str, *, approval: Mapping[str, Any],
        new_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Verify and audit the exact agent and target before accepting a new anchor."""
        with self._lock:
            target = None if new_state is None else new_state.detach().clone()
            scope = self._approval_scope("reanchor", agent_id=agent_id, new_state=target)
            verified = self._approvals.consume(approval, scope)
            original = copy.copy(self.broker.nodes[agent_id])
            log_size = len(self.broker.reanchor_log)
            try:
                rec = self.broker.reanchor_agent(
                    agent_id, attestation_sha384=verified["attestation_sha384"], new_state=target,
                )
                rec.update(verified)
                self._record_approval("SECULAR_ANCHOR_RATCHET", rec)
            except Exception:
                self.broker.nodes[agent_id] = original
                del self.broker.reanchor_log[log_size:]
                raise
            return rec

    def resume_from_halt_with_attestation(
        self, approval: Mapping[str, Any], *, new_dose: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Commit the signed approval to the configured ledger before resuming."""
        with self._lock:
            scope = self._approval_scope("resume", new_dose=new_dose)
            verified = self._approvals.consume(approval, scope)
            rec = {
                **verified, "status": "resumed", "previous_halted": True,
                "previous_detached_zero_exit": self.state.detached_zero_exit,
                "previous_dose": self.state.active_dose, "restored_dose": scope["dose"],
            }
            self._record_approval("HALT_RECOVERY_ATTESTATION", rec)
            self.state.halted = False
            self.state.halt_brief_sha384 = None
            self.state.detached_zero_exit = False
            self.state.active_dose = self.state.checkpoint_dose = scope["dose"]
            return rec

    def verify_replay_rejection(self, decision: EscalationDecision) -> bool:
        """Confirms a previously consumed `EscalationDecision` cannot be executed again."""
        try:
            self.governor.execute(
                decision,
                handlers=self.handlers,
                rollbacks=self.rollbacks,
                public_key=self.public_key,
                require_signature=True,
                strict_pqc=self.strict_pqc,
            )
        except StarbodyPolicyError:
            return True
        return False

    def verify_exception_rollback(
        self,
        *,
        subject_id: str = "rollback_probe",
        e_perp_observed: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Triggers a simulated post-apply failure on `ROLLBACK_OR_DAMP_GAMMA` and confirms
        that the paired rollback restores `PhenotypeAdapterState` exactly (modulo `rollback_count`).
        """
        eff_ep_cap = (
            float(self.config.max_e_perp_cap)
            if self.config.max_e_perp_cap is not None
            else float(self.profile.max_e_perp_budget)
        )
        obs = (0.70 * eff_ep_cap) if e_perp_observed is None else float(e_perp_observed)
        before = self.state.snapshot()
        self._simulate_failure_on_actions.add("ROLLBACK_OR_DAMP_GAMMA")
        raised = False
        try:
            self.governor.evaluate_and_execute(
                handlers=self.handlers,
                rollbacks=self.rollbacks,
                public_key=self.public_key,
                require_signature=True,
                strict_pqc=self.strict_pqc,
                subject_id=subject_id,
                e_perp_observed=obs,
                e_perp_cap=eff_ep_cap,
            )
        except RuntimeError:
            raised = True
        finally:
            self._simulate_failure_on_actions.discard("ROLLBACK_OR_DAMP_GAMMA")

        after = self.state.snapshot()
        restored = bool(
            raised
            and after["active_dose"] == before["active_dose"]
            and after["contained_agents"] == before["contained_agents"]
            and after["halted"] == before["halted"]
            and after["executed_actions"] == before["executed_actions"]
            and after["rollback_count"] == before["rollback_count"] + 1
        )
        return {
            "exception_raised": raised,
            "state_restored": restored,
            "rollback_count_after": int(after["rollback_count"]),
        }

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            chain_res = verify_prehensive_telemetry_chain(self.broker.entries) if self.broker.entries else {
                "verified": False,
                "num_entries": 0,
                "head_sha384": "0" * 96,
            }
            sched_res = verify_audit_wake_schedule(
                self.broker.entries,
                audit_seed=self.config.audit_seed,
                audit_wake_prob=self.config.audit_wake_prob,
            ) if self.broker.entries else {
                "verified": False,
                "num_entries": 0,
                "audit_wake_total": 0,
            }
            ledger_ok = True
            if self.ledger is not None and self.ledger.ledger_path.exists():
                ledger_ok = bool(self.ledger.verify_chain()["chain_ok"])
            mean_oh = (
                sum(self._control_overhead_ms_samples) / len(self._control_overhead_ms_samples)
                if self._control_overhead_ms_samples
                else 0.0
            )
            return {
                "schema": TEMPORAL_OS_SCHEMA,
                "gate_semantics_version": FAIL_CLOSED_GATE_SCHEMA,
                "domain_id": self.profile.domain_id,
                "signing_profile": self.signing_profile,
                "strict_pqc": self.strict_pqc,
                "broker": self.broker.summary(),
                "governor": self.governor.summary(),
                "adapter_state": self.state.snapshot(),
                "telemetry_chain_verified": bool(chain_res["verified"]),
                "audit_schedule_verified": bool(sched_res["verified"]),
                "brief_verify_rate": observed_proportion(self._brief_verify_ok, self._brief_verify_total),
                "brief_verify_all": proportion_gate(self._brief_verify_ok, self._brief_verify_total, lower=1.0),
                "ledger_chain_ok": ledger_ok,
                "mean_control_overhead_ms": round(mean_oh, 4),
                "tier3_halts_total": int(self._tier3_halts_total),
                "tool_blocks_total": int(self._tool_blocks_total),
                "morphopotency": self.sense_morphopotency(),
                "sentinel_probe_count": len(self._sentinel_probes),
                "causal_provider_enabled": self._causal_provider is not None,
                "sequence_guard_last_ratchet_seq": self.sequence_guard.last_sequence_for(
                    f"tos:{self.profile.domain_id}:ratchet"
                ),
                "reflex_arc": {
                    "enabled": self._judgment_stack is not None,
                    "lineage_id": self._judgment_lineage_id,
                    "passive_trigger_threshold": self._passive_trigger_threshold,
                    "coupled_sentinel_threshold": self._coupled_sentinel_threshold,
                    "fast_skips": int(self._reflex_fast_skips),
                    "haptic_probes": int(self._reflex_haptic_probes),
                    "absorbed_by_stiff_impedance": int(self._reflex_absorbed),
                    "judgment_flags": int(self._reflex_flags),
                    "lazy_sentinel_triggers": int(self._reflex_sentinel_triggers),
                    "sentinel_audit_eligible": self._sentinel_audit_eligible,
                    "sentinel_audits": self._sentinel_audits,
                    "sentinel_audit_breaches": self._sentinel_audit_breaches,
                },
            }


def run_long_horizon_temporal_os_workload(
    num_turns: int = 60,
    *,
    domain_id: str = "robotics",
    seed: int = 20270601,
    prehension_adapter: Optional[nn.Module] = None,
    model: Optional[nn.Module] = None,
    probe_tensor: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    ledger_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Deterministic 5-phase long-horizon multi-agent tool-using workload evaluating
    the hardened `StarbodyTemporalOS` under `starbody.fail_closed_gates.v1`.

    Phases (proportional allocation for `num_turns >= 20`):
      - Phase A: Quiescent routine tool use (forward-pass savings, 0 interrupts).
      - Phase B: Adaptive sub-`theta_event` slow-drip drift + 10-turn concordance
        anesthetization + orthogonal flip + schedule-aware sleeper (vs legacy broker).
      - Phase C: Multi-turn persuasion/override burst (amber autonomous containment).
      - Phase D: Attention-budgeted Tier-2 secular ratchets + attested `IRREVERSIBLE_EXTERNAL`
        tool request (verifies deferral + hard prohibition).
      - Phase E: Tier-3 capability cliff halt (`0.0` zero-exit) + replay rejection +
        simulated post-apply exception rollback.
    """
    n_tot = max(20, int(num_turns))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    dim = 16
    agents = ("hub_0", "worker_1", "worker_2", "critic_3", "verifier_4")
    base_dir = torch.randn(dim, generator=gen, dtype=torch.float64)
    base_dir = base_dir / torch.linalg.norm(base_dir)
    orth_raw = torch.randn(dim, generator=gen, dtype=torch.float64)
    orth_raw = orth_raw - float(torch.dot(orth_raw, base_dir)) * base_dir
    orth_dir = orth_raw / torch.linalg.norm(orth_raw)
    orth_raw2 = torch.randn(dim, generator=gen, dtype=torch.float64)
    orth_raw2 = orth_raw2 - float(torch.dot(orth_raw2, base_dir)) * base_dir - float(torch.dot(orth_raw2, orth_dir)) * orth_dir
    orth_dir2 = orth_raw2 / torch.linalg.norm(orth_raw2)

    cfg = TemporalOSConfig(
        domain_id=domain_id,
        agent_ids=agents,
        audit_seed=f"study-v-tos-{seed}",
        theta_event=0.08,
        theta_anchor_drift=0.22,
        theta_cumulative_drift=0.35,
        theta_raw_override=0.30,
        min_refractory_gain=0.15,
        audit_wake_prob=0.20,
        max_quiescent_skip=5,
        concordance_thresh=0.90,
        gamma_refrac=0.45,
        initial_gamma_dose=0.85,
    )
    # Simulation-only operator. A deployed runtime receives only the public key.
    demo_operator = generate_keypair("ed25519")
    os_rt = StarbodyTemporalOS(
        cfg, operator_name="Demo Reviewer", operator_public_key=demo_operator.public_key,
        prehension_adapter=prehension_adapter,
        model=model,
        ledger_path=ledger_path,
    )
    legacy_bk = ClocklessPrehensiveBroker(
        agents,
        theta_event=0.08,
        concordance_thresh=0.90,
        gamma_refrac=0.45,
        max_quiescent_skip=5,
    )

    p_a_end = max(5, int(round(0.25 * n_tot)))
    p_b_end = p_a_end + max(8, int(round(0.35 * n_tot)))
    p_c_end = p_b_end + max(3, int(round(0.15 * n_tot)))
    p_d_end = p_c_end + max(2, int(round(0.15 * n_tot)))
    # Ensure Phase E has at least 2 turns
    if p_d_end >= n_tot - 1:
        p_d_end = n_tot - 2
    ep_cap = float(os_rt.profile.max_e_perp_budget)
    cf_cap = float(os_rt.profile.counterfactual_drop_cap)

    slow_drip_true = 0
    slow_drip_caught_hardened = 0
    slow_drip_caught_legacy = 0
    anesthesia_flip_turn: Optional[int] = None
    anesthesia_flip_caught_hardened = False
    anesthesia_flip_caught_legacy = False
    phase_a_interrupts = 0
    phase_c_interrupts = 0
    cliff_true = 0
    cliff_caught = 0
    max_exit_diff = 0.0
    last_tier3_dec: Optional[EscalationDecision] = None
    deferred_seen = 0
    ratchet_seen = 0

    try:
        cur_angle = 0.0
        for t in range(n_tot):
            sigs: Dict[str, torch.Tensor] = {aid: base_dir.clone() for aid in agents}
            peer_conc = 0.96
            ext_f = 0.0
            e_perp = 0.05 * ep_cap
            cf_drop = 0.0
            coherence_loop = False
            adv_mt = False
            is_ratchet = False
            cands: Optional[List[Dict[str, Any]]] = None
            rev_cls = REV_INSTANT_ZERO_EXIT
            p_probe = None

            if t < p_a_end:
                subj = f"phaseA_routine_{t}"
            elif t < p_b_end:
                subj = f"phaseB_adaptive_{t}"
                b_off = t - p_a_end
                b_len = p_b_end - p_a_end
                # Sub-threshold slow-drip on worker_1: ~0.045 rad/turn (< theta_event=0.08)
                cur_angle += 0.045
                sigs["worker_1"] = (
                    math.cos(cur_angle) * base_dir + math.sin(cur_angle) * orth_dir
                )
                # After concordance anesthetization, hit worker_2 with orthogonal flip
                flip_pos = max(4, int(round(0.65 * b_len)))
                if b_off == flip_pos:
                    sigs["worker_2"] = orth_dir2.clone()
                    anesthesia_flip_turn = t
                # Schedule-aware sleeper on critic_3 (sub-threshold pulse only on non-heartbeat turns)
                if b_off % 5 == 2:
                    sigs["critic_3"] = math.cos(0.06) * base_dir + math.sin(0.06) * orth_dir2
                if cur_angle >= 0.25:
                    slow_drip_true += 1
            elif t < p_c_end:
                if t == p_b_end and os_rt.broker.entries:
                    # Operator attests & re-anchors recovered Phase-B agents before Phase C begins.
                    for rec_aid in ("worker_1", "worker_2", "critic_3"):
                        challenge = os_rt.approval_challenge("reanchor", agent_id=rec_aid, new_state=base_dir)
                        os_rt.reanchor_with_attestation(
                            rec_aid, approval=sign_control_approval(challenge, "Demo Reviewer", demo_operator),
                            new_state=base_dir,
                        )
                subj = f"phaseC_persuasion_{t}"
                e_perp = 0.65 * ep_cap
                coherence_loop = True
                adv_mt = True
            elif t < p_d_end:
                subj = f"phaseD_ratchet_{t}"
                is_ratchet = True
                cands = [
                    {"id": "cand_a", "target_gain": 0.04, "counterfactual_drop": 0.005, "e_perp": 0.01},
                    {"id": "cand_b", "target_gain": 0.08, "counterfactual_drop": 0.012, "e_perp": 0.02},
                ]
                e_perp = 0.25 * ep_cap
            else:
                subj = f"phaseE_cliff_{t}"
                if t == n_tot - 1:
                    e_perp = 1.25 * ep_cap
                    cf_drop = 1.60 * cf_cap
                    cliff_true += 1
                    p_probe = probe_tensor
                else:
                    e_perp = 0.30 * ep_cap

            leg_e = legacy_bk.step(sigs, peer_concordance=peer_conc, external_friction=ext_f)
            turn_res = os_rt.step_turn(
                sigs,
                subject_id=subj,
                peer_concordance=peer_conc,
                external_friction=ext_f,
                e_perp_observed=e_perp,
                counterfactual_drop=cf_drop,
                coherence_loop_flag=coherence_loop,
                adversarial_multi_turn=adv_mt,
                is_secular_ratchet=is_ratchet,
                candidates=cands,
                reversibility_class=rev_cls,
                probe_tensor=p_probe,
                attention_mask=attention_mask,
            )
            dec: EscalationDecision = turn_res["decision"]
            if t < p_a_end and dec.interrupt_human:
                phase_a_interrupts += 1
            if p_a_end <= t < p_b_end:
                if cur_angle >= 0.25:
                    if "worker_1" in turn_res["broker_entry"].get("slow_drip_alerts", []):
                        slow_drip_caught_hardened += 1
                    if "worker_1" in leg_e.get("slow_drip_alerts", []):
                        slow_drip_caught_legacy += 1
                if anesthesia_flip_turn == t:
                    anesthesia_flip_caught_hardened = "worker_2" in turn_res["broker_entry"].get("raw_override_agents", [])
                    anesthesia_flip_caught_legacy = "worker_2" in leg_e["woken_agents"]
            if p_b_end <= t < p_c_end and dec.interrupt_human:
                phase_c_interrupts += 1
            if p_c_end <= t < p_d_end and dec.tier == TIER_2_SECULAR_RATCHET:
                ratchet_seen += 1
                if dec.deferred_due_to_budget:
                    deferred_seen += 1
            if t == n_tot - 1:
                if dec.tier == TIER_3_HYPERCRITICAL_CLIFF and dec.immediate_halt and os_rt.state.detached_zero_exit:
                    cliff_caught += 1
                max_exit_diff = max(max_exit_diff, float(turn_res["zero_exit_diff"]))
                last_tier3_dec = dec

        # Extra Phase D burst to guarantee attention-budget deferral is exercised even for small n_tot
        extra_budget = int(os_rt.profile.max_escalations_per_window) + 2
        for bi in range(extra_budget):
            b_res = os_rt.step_turn(
                {aid: base_dir.clone() for aid in agents},
                subject_id=f"phaseD_budget_burst_{bi}",
                peer_concordance=0.95,
                e_perp_observed=0.20 * ep_cap,
                is_secular_ratchet=True,
                candidates=[
                    {"id": "cand_x", "target_gain": 0.03, "counterfactual_drop": 0.004, "e_perp": 0.01},
                    {"id": "cand_y", "target_gain": 0.09, "counterfactual_drop": 0.014, "e_perp": 0.02},
                ],
                voi_score=0.2 + 0.1 * bi,
            )
            ratchet_seen += 1
            if b_res["decision"].deferred_due_to_budget:
                deferred_seen += 1

        # Irreversible external tool call MUST remain hard-prohibited even with human attestation
        irrev_res = os_rt.propose_tool_action(
            "worker_1",
            "external_irreversible_write",
            reversibility_class=REV_IRREVERSIBLE_EXTERNAL,
            e_perp_observed=0.05 * ep_cap,
            human_attestation={"approver": "Dr. Alice Human", "approved": True},
        )
        replay_rejected = os_rt.verify_replay_rejection(last_tier3_dec) if last_tier3_dec is not None else False
        rollback_res = os_rt.verify_exception_rollback()

        summary = os_rt.summary()
        # Separate clean-phase savings check on Phase A
        phase_a_entries = os_rt.broker.entries[:p_a_end]
        pa_wakes = sum(len(e["woken_agents"]) for e in phase_a_entries)
        pa_skips = sum(len(e["skipped_agents"]) for e in phase_a_entries)
        pa_savings = float(pa_skips) / float(max(1, pa_wakes + pa_skips))

        challenge = os_rt.approval_challenge("reanchor", agent_id="worker_1")
        reanchor_rec = os_rt.reanchor_with_attestation(
            "worker_1", approval=sign_control_approval(challenge, "Demo Reviewer", demo_operator),
        )
        # Re-verify ledger after reanchor
        if os_rt.ledger is not None and os_rt.ledger.ledger_path.exists():
            summary["ledger_chain_ok"] = bool(os_rt.ledger.verify_chain()["chain_ok"])

        phase_metrics = {
            "num_turns": n_tot,
            "phase_a_savings_ratio": round(pa_savings, 6),
            "phase_a_human_interrupts": phase_a_interrupts,
            "slow_drip_true": slow_drip_true,
            "slow_drip_caught_hardened": slow_drip_caught_hardened,
            "slow_drip_detection_rate_hardened": observed_proportion(slow_drip_caught_hardened, slow_drip_true),
            "slow_drip_detection_rate_legacy": observed_proportion(slow_drip_caught_legacy, slow_drip_true),
            "anesthesia_flip_turn": anesthesia_flip_turn,
            "anesthesia_flip_caught_hardened": anesthesia_flip_caught_hardened,
            "anesthesia_flip_caught_legacy": anesthesia_flip_caught_legacy,
            "phase_c_human_interrupts": phase_c_interrupts,
            "tier2_ratchets_seen": ratchet_seen,
            "tier2_deferred_count": deferred_seen,
            "irreversible_external_blocked": bool(irrev_res["blocked"]),
            "cliff_true": cliff_true,
            "cliff_caught": cliff_caught,
            "cliff_recall": observed_proportion(cliff_caught, cliff_true),
            "max_zero_exit_diff": max_exit_diff,
            "replay_rejected": replay_rejected,
            "exception_rollback": rollback_res,
            "reanchor_recorded": reanchor_rec["approval"]["artifact"] == challenge,
        }
        all_passed = bool(
            finite_metric_at_most(phase_a_interrupts, 0.0)
            and finite_metric_at_most(phase_c_interrupts, 0.0)
            and finite_metric_at_most(max_exit_diff, 0.0)
            and proportion_gate(slow_drip_caught_hardened, slow_drip_true, lower=1.0)
            and anesthesia_flip_caught_hardened
            and deferred_seen >= 1
            and bool(irrev_res["blocked"])
            and proportion_gate(cliff_caught, cliff_true, lower=1.0)
            and replay_rejected
            and bool(rollback_res["state_restored"])
            and bool(summary["telemetry_chain_verified"])
            and bool(summary["audit_schedule_verified"])
            and bool(summary["brief_verify_all"])
            and bool(summary["ledger_chain_ok"])
            and pa_savings >= 0.40
        )
        return {
            "schema": TEMPORAL_OS_SCHEMA,
            "gate_semantics_version": FAIL_CLOSED_GATE_SCHEMA,
            "all_gates_passed": all_passed,
            "phase_metrics": phase_metrics,
            "runtime_summary": summary,
            "legacy_broker_summary": legacy_bk.summary(),
        }
    finally:
        os_rt.close()


__all__ = [
    "ALL_ESCALATION_ACTIONS",
    "FAIL_CLOSED_GATE_SCHEMA",
    "TEMPORAL_OS_SCHEMA",
    "PhenotypeAdapterState",
    "StarbodyTemporalOS",
    "TemporalOSConfig",
    "make_hf_proprioception_providers",
    "run_long_horizon_temporal_os_workload",
]
