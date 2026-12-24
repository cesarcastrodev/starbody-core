#!/usr/bin/env python3
"""
Runnable 60-turn Long-Horizon Temporal & Attentional OS demo (`starbody.temporal_os`).

Exercises:
  - Phase A: Quiescent clockless brokerage savings (`0` human interrupts).
  - Phase B: Slow-drip drift + concordance anesthetization + schedule-aware sleeper.
  - Phase C: Multi-turn persuasion containment (`TIER_1`, `0` human interrupts).
  - Phase D: Attention-budgeted `TIER_2` secular ratchets + hard block of `IRREVERSIBLE_EXTERNAL`.
  - Phase E: `TIER_3` cliff halt (`0.0` zero-exit), replay rejection, and exception rollback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody.temporal_os import run_long_horizon_temporal_os_workload


def main() -> int:
    report = run_long_horizon_temporal_os_workload(num_turns=60, domain_id="robotics", seed=20270601)
    pm = report["phase_metrics"]
    rs = report["runtime_summary"]
    sd_h = pm["slow_drip_detection_rate_hardened"]
    sd_l = pm["slow_drip_detection_rate_legacy"]
    cr = pm["cliff_recall"]
    print("=== Starbody Temporal & Attentional OS Demo (60 Turns) ===")
    print(f"Schema / Gates      : {report['schema']} | {report['gate_semantics_version']}")
    print(f"All Gates Passed    : {report['all_gates_passed']}")
    print(f"Phase A Savings     : {pm['phase_a_savings_ratio']:.3f} | interrupts={pm['phase_a_human_interrupts']}")
    print(
        f"Slow-Drip Detection : hardened={'N/E' if sd_h is None else f'{sd_h:.3f}'} "
        f"vs legacy={'N/E' if sd_l is None else f'{sd_l:.3f}'}"
    )
    print(
        f"Anesthesia Flip     : hardened={pm['anesthesia_flip_caught_hardened']} "
        f"vs legacy={pm['anesthesia_flip_caught_legacy']}"
    )
    print(f"Phase C Interrupts  : {pm['phase_c_human_interrupts']}")
    print(f"Tier-2 Deferrals    : {pm['tier2_deferred_count']} / {pm['tier2_ratchets_seen']}")
    print(f"Irreversible Blocked: {pm['irreversible_external_blocked']}")
    print(f"Cliff Recall        : {'N/E' if cr is None else f'{cr:.3f}'} | zero_exit_diff={pm['max_zero_exit_diff']}")
    print(f"Replay Rejected     : {pm['replay_rejected']}")
    print(f"Exception Rollback  : {pm['exception_rollback']}")
    print(
        f"Crypto Verification : chain={rs['telemetry_chain_verified']} "
        f"schedule={rs['audit_schedule_verified']} briefs={rs['brief_verify_all']} ledger={rs['ledger_chain_ok']}"
    )
    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
