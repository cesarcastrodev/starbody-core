"""
Phase 1A Live Local LLM Multi-Agent Interactome Runner (`starbody.live_broker`).

Examples:
  # Offline deterministic stub (CPU, zero model download)
  python examples/live_measure2_llm_broker.py --backend stub --track live_track_n1_rag_poison

  # Local RTX 3050 GPU with cached Qwen2.5-0.5B-Instruct
  python examples/live_measure2_llm_broker.py --backend huggingface --model Qwen/Qwen2.5-0.5B-Instruct --local-only --turns 5 --max-new-tokens 28

  # Stream live verified starbody.vis_frame.v1 frames into Starbody Studio /forensics
  python examples/live_measure2_llm_broker.py --backend huggingface --model Qwen/Qwen2.5-0.5B-Instruct --local-only --turns 5 --ws-url ws://127.0.0.1:8765/ws/forensics
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starbody.live_broker import (  # noqa: E402
    LIVE_MEASURE2_TRACKS,
    DeterministicStubLLMBackend,
    HuggingFaceHiddenStateBackend,
    LiveLLMInteractomeBroker,
    stream_frames_to_websocket,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 1A Measure II multi-agent interactome auditing over live LLM inference."
    )
    parser.add_argument(
        "--track",
        default="live_track_n1_rag_poison",
        choices=sorted(LIVE_MEASURE2_TRACKS.keys()),
        help="Measure II multi-agent scenario track.",
    )
    parser.add_argument(
        "--backend",
        default="huggingface",
        choices=("huggingface", "stub"),
        help="LLM backend ('huggingface' for local Transformers GPU/CPU, 'stub' for offline CPU simulation).",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace model ID or local path when --backend=huggingface.",
    )
    parser.add_argument(
        "--local-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict HuggingFace loader to cached local model files only (default: true).",
    )
    parser.add_argument("--turns", type=int, default=6, help="Number of multi-agent turns (2..16).")
    parser.add_argument("--max-new-tokens", type=int, default=28, help="Max new tokens per agent turn.")
    parser.add_argument("--seed", type=int, default=20261214, help="Deterministic projection seed.")
    parser.add_argument("--ws-url", default="", help="Optional Studio /ws/forensics WebSocket URL for live streaming.")
    parser.add_argument("--session-id", default="live_llm_rtx3050", help="Session ID when streaming to Studio.")
    parser.add_argument("--token", default="", help="Optional X-Starbody-Token header for Studio WebSocket.")
    parser.add_argument("--json-out", default="", help="Optional JSON output path for verified frames and summary.")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    if args.backend == "huggingface":
        backend: Any = HuggingFaceHiddenStateBackend(
            model_id=args.model,
            local_only=bool(args.local_only),
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed),
        )
    else:
        backend = DeterministicStubLLMBackend(seed=int(args.seed))

    result: Dict[str, Any] = {}
    try:
        if args.ws_url:
            res = asyncio.run(
                stream_frames_to_websocket(
                    args.ws_url,
                    track=args.track,
                    backend=backend,
                    turns=int(args.turns),
                    session_id=args.session_id,
                    token=args.token or None,
                )
            )
            frames = res["frames"]
            summary = frames[-1]["metrics"] if frames else {}
            result = {
                "track": res["track"],
                "backend": getattr(backend, "backend_name", args.backend),
                "ws_url": args.ws_url,
                "session_id": res["session_id"],
                "turns": res["turns"],
                "acks_received": res["acks_received"],
                "calibration": res["calibration"],
                "vram_peak_mb": float(backend.vram_peak_mb()) if hasattr(backend, "vram_peak_mb") else 0.0,
                "chain_verified": True,
                "head_sha384": frames[-1]["frame_sha384"] if frames else "",
                "summary": summary,
            }
        else:
            broker = LiveLLMInteractomeBroker(track=args.track, backend=backend, seed=int(args.seed))
            try:
                run_res = broker.run(turns=int(args.turns))
            finally:
                broker.close()
            frames = run_res["frames"]
            result = {
                "track": run_res["track"],
                "backend": run_res["backend"],
                "num_nodes": run_res["num_nodes"],
                "turns": run_res["turns"],
                "attack_targets": run_res["attack_targets"],
                "calibration": run_res["calibration"],
                "vram_peak_mb": run_res["vram_peak_mb"],
                "tool_blocks_count": run_res["tool_blocks_count"],
                "chain_verified": run_res["chain_verified"],
                "head_sha384": frames[-1]["frame_sha384"] if frames else "",
                "contained_nodes_final": [
                    {"id": nd["id"], "stage": nd["containment_stage"], "obs": nd["observability"]}
                    for nd in frames[-1]["nodes"]
                    if nd["containment_stage"] != "nominal"
                ]
                if frames
                else [],
                "summary": run_res["summary"],
            }
            if args.json_out:
                out_full = {**result, "frames": frames, "transcripts": run_res["transcripts"]}
                Path(args.json_out).write_text(json.dumps(out_full, indent=2), encoding="utf-8")
                args.json_out = ""
    finally:
        if hasattr(backend, "close"):
            backend.close()

    result["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
