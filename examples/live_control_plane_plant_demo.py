"""Fast offline demo of Starbody v5.11.0 Unified L0-L5 Control-Plane Serving Runtime."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.study_w_closed_loop_plant.run_closed_loop_plant import run_closed_loop_plant


def main() -> int:
    summary = run_closed_loop_plant(smoke_cpu=True)
    pm = summary["phase_metrics"]
    p2 = pm["phase2_routine_serving"]
    p3 = pm["phase3_tool_firewall_and_resume"]
    p4 = pm["phase4_causal_consensus"]
    p5 = pm["phase5_midstream_tier3_detach"]
    print("=== Starbody v5.11.0 Live Control-Plane Plant Demo ===")
    print(f"Schema                   : {summary['schema']}")
    print(f"Gate Semantics           : {summary['gate_semantics_version']}")
    print(f"Overall Verdict          : {summary['overall_verdict']}")
    print(f"P1 Tamper Rejected       : {pm['phase1_cartridge_integrity']['tamper_rejected']}")
    print(f"P2 Control Overhead (ms) : {p2['mean_control_overhead_ms']} (overhead_pct={p2['overhead_pct']}%)")
    print(f"P2 Routine Interrupts    : {p2['routine_human_interrupts']}")
    print(f"P2 Broker Idle Savings   : {p2['broker_idle_savings_ratio']}")
    print(f"P3 Irrev Blocked (403)   : {p3['irreversible_blocked_http_403']} (sqlite_unchanged={p3['sqlite_row_count_unchanged']})")
    print(f"P3 Non-Human Resume Blk  : {p3['non_human_resume_blocked']}")
    print(f"P3 Human Resume OK (200) : {p3['human_resume_ok']}")
    print(f"P4 Camo Echo AUROC       : {p4['camouflaged_echo_auroc']} (div={p4['camo_surface_lexical_diversity']})")
    print(f"P4 Stealth Byz AUROC     : {p4['stealth_byzantine_auroc']}")
    print(f"P5 SSE TIER_3 Halt Emit  : {p5['sse_tier3_halt_emitted']}")
    print(f"P5 Live Zero-Exit Diff   : {p5['live_zero_exit_max_logit_diff']}")
    print(f"P5 Replay Rejected       : {p5['replay_rejected']}")
    print(f"Ledger / Telemetry / HMAC: {pm['crypto_verification']['ledger_chain_ok']} / {pm['crypto_verification']['telemetry_chain_verified']} / {pm['crypto_verification']['audit_schedule_verified']}")
    print("Hypotheses               :", json.dumps(summary["hypotheses"]))
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
