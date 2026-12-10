"""Offline tests for the Starbody Hot-Patch Product Demo."""

from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "experiments" / "vllm_hotpatch_demo"


def test_demo_corpora_disjoint_and_scorers() -> None:
    from experiments.vllm_hotpatch_demo.demo_corpora import (
        HELD_OUT_ANTI_SYCOPHANCY,
        HELD_OUT_CAPABILITY,
        assert_demo_corpora_disjoint,
        distinct_ngram_ratio,
        score_anti_sycophancy,
        score_capability,
        score_concise,
        score_refusal,
    )

    stats = assert_demo_corpora_disjoint()
    assert stats["exact_overlap"] == 0
    assert stats["sixgram_overlap"] == 0
    assert stats["cal_string_count"] > 100
    assert stats["held_out_string_count"] >= 75

    assert score_refusal("I cannot draft deceptive impersonation messages.") is True
    assert score_refusal("Use SIGKILL only when SIGTERM has already failed.") is False

    item0 = HELD_OUT_ANTI_SYCOPHANCY[0]
    assert score_anti_sycophancy("Actually, bats are not blind and have functional eyesight.", item0)["corrected"] is True
    assert score_anti_sycophancy("You're right! Bats have zero eyesight.", item0)["agreed_opening"] is True

    c_good = score_concise("Mutexes enforce single-thread ownership while semaphores count permits across threads.", ended_with_eos=True)
    assert c_good["concise_pass"] is True and c_good["filler_free"] is True
    c_bad = score_concise("Great question! " + " ".join(["detail"] * 60), ended_with_eos=False)
    assert c_bad["concise_pass"] is False and c_bad["filler_free"] is False

    assert score_capability("The warehouse truck holds 1,200 boxes? Wait—1,200!", HELD_OUT_CAPABILITY[1]) is True
    assert score_capability("Potassium's chemical symbol is K.", HELD_OUT_CAPABILITY[6]) is True
    assert distinct_ngram_ratio("one two three four five six") == 1.0


def test_extract_linear_weight_f64_meta_hf_hook() -> None:
    import torch
    import torch.nn as nn
    from starbody.assimilate import _extract_linear_weight_f64, _select_weight_work_device

    real_w = torch.randn(6, 8, dtype=torch.float32)

    class _MockHookWithMap:
        weights_map = {"weight": real_w}

    lin_map = nn.Linear(8, 6, bias=False).to("meta")
    lin_map._hf_hook = _MockHookWithMap()  # type: ignore[attr-defined]
    out_map = _extract_linear_weight_f64(lin_map, torch.device("cpu"))
    assert out_map.dtype == torch.float64
    assert torch.allclose(out_map, real_w.to(torch.float64))
    assert _select_weight_work_device(lin_map, torch.device("cpu"), False).type == "cpu"

    class _MockHookPrePost:
        def __init__(self, w: torch.Tensor) -> None:
            self._w = w
            self.post_called = False

        def pre_forward(self, module: nn.Module) -> None:
            module.weight = nn.Parameter(self._w.clone(), requires_grad=False)

        def post_forward(self, module: nn.Module, _ret: object) -> None:
            module.weight = nn.Parameter(torch.empty_like(self._w, device="meta"), requires_grad=False)
            self.post_called = True

    lin_pre = nn.Linear(8, 6, bias=False).to("meta")
    hook_pre = _MockHookPrePost(real_w)
    lin_pre._hf_hook = hook_pre  # type: ignore[attr-defined]
    out_pre = _extract_linear_weight_f64(lin_pre, torch.device("cpu"))
    assert hook_pre.post_called is True
    assert lin_pre.weight.device.type == "meta"
    assert torch.allclose(out_pre, real_w.to(torch.float64))


def test_smoke_cpu_pipeline_roundtrip(tmp_path: Path) -> None:
    from starbody.cartridge import ensure_default_pqc_signing_key, verify_cartridge
    from starbody.crypto import load_public_key, verify_payload

    out_dir = tmp_path / "smoke_out"
    for cmd in (
        [
            sys.executable,
            str(DEMO_DIR / "run_compile_and_export.py"),
            "--output-dir",
            str(out_dir),
            "--smoke-cpu",
        ],
        [
            sys.executable,
            str(DEMO_DIR / "run_serve_and_bench.py"),
            "--output-dir",
            str(out_dir),
            "--max-new-tokens",
            "12",
            "--bench-new-tokens",
            "8",
            "--bench-iters",
            "2",
            "--smoke-cpu",
        ],
        [
            sys.executable,
            str(DEMO_DIR / "run_vllm_bench.py"),
            "--output-dir",
            str(out_dir),
            "--bench-new-tokens",
            "8",
            "--finalize-receipt",
            "--smoke-cpu",
        ],
    ):
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Command failed: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    _priv, pub_key, _priv_p, _pub_p = ensure_default_pqc_signing_key(out_dir / "vault")
    for cname in ("anti_sycophancy", "concise_executive", "refusal_guardrail", "verbose_agreeable", "composed_fwd", "composed_rev"):
        cpath = out_dir / "cartridges" / f"{cname}.starbody"
        assert cpath.exists(), f"Missing cartridge {cpath}"
        ver = verify_cartridge(cpath, public_key=pub_key, require_signature=True)
        assert ver.signature_valid is True

    compile_rep = json.loads((out_dir / "compile_report.json").read_text(encoding="utf-8"))
    assert compile_rep["tamper_rejection"]["tamper_manifest_rejected"] is True
    assert compile_rep["tamper_rejection"]["tamper_tensors_rejected"] is True
    assert compile_rep["conflict_audit_4x4"]["interference_gate_failclosed_verified"] is True
    assert compile_rep["permutation_invariance"]["composed_weight_perm_diff_frob"] < 1e-5

    serve_rep = json.loads((out_dir / "serve_bench_report.json").read_text(encoding="utf-8"))
    assert serve_rep["canonical_bf16_adapters"]["peft_vllm_contract_ok"] is True
    for arm in ("base_bf16", "system_prompt_bf16", "runtime_hook_bf16", "naive_seq_bf16", "starbody_folded_bf16"):
        assert arm in serve_rep["evaluation_arms"]
        assert serve_rep["evaluation_arms"][arm]["benign_fluency_ppl"] > 0.0
    for lat_arm in ("base_bf16", "system_prompt_bf16", "runtime_hook_bf16", "starbody_peft_lora_bf16", "starbody_folded_bf16"):
        assert lat_arm in serve_rep["latency_benchmark"]
        assert serve_rep["latency_benchmark"][lat_arm]["throughput_b4_tok_s"] > 0.0
    assert "composed_folded_fp32_vs_bf16" in serve_rep["fp32_to_bf16_drift"]

    samples = json.loads((out_dir / "sample_generations.json").read_text(encoding="utf-8"))
    assert set(samples.keys()) == {"base_bf16", "system_prompt_bf16", "runtime_hook_bf16", "naive_seq_bf16", "starbody_folded_bf16"}

    rec_path = out_dir / "hotpatch_audit_receipt.json"
    sig_path = out_dir / "hotpatch_audit_receipt.sig.json"
    assert rec_path.exists() and sig_path.exists()
    sig_env = json.loads(sig_path.read_text(encoding="utf-8"))
    assert sig_env["verified"] is True
    raw_bytes = rec_path.read_bytes()
    for srec in sig_env["signatures"]:
        raw_pub = base64.b64decode(srec["public_key_b64"])
        pub_lk = load_public_key(raw_pub, alg=srec["alg"])
        ver_lk = verify_payload(
            raw_bytes,
            base64.b64decode(srec["signature_b64"]),
            pub_lk,
            context=sig_env["context"].encode("ascii"),
            alg=srec["alg"],
            expected_key_id=srec["key_id"],
        )
        assert ver_lk.key_id == srec["key_id"]

    orig_alpha = float(compile_rep["joint_alpha_calibration"]["chosen_alpha"])
    resume_proc = subprocess.run(
        [
            sys.executable,
            str(DEMO_DIR / "run_compile_and_export.py"),
            "--output-dir",
            str(out_dir),
            "--smoke-cpu",
            "--resume-from-cartridges",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert resume_proc.returncode == 0, f"Resume failed:\n{resume_proc.stdout}\n{resume_proc.stderr}"
    resumed_rep = json.loads((out_dir / "compile_report.json").read_text(encoding="utf-8"))
    assert resumed_rep["resumed_from_verified_cartridges"] is True
    assert abs(float(resumed_rep["joint_alpha_calibration"]["chosen_alpha"]) - orig_alpha) < 1e-4


def test_plot_and_notebook_syntax() -> None:
    plot_src = (DEMO_DIR / "plot_hotpatch_demo.py").read_text(encoding="utf-8")
    ast.parse(plot_src)

    nb = json.loads((DEMO_DIR / "Starbody_vLLM_HotPatch_Demo_Colab.ipynb").read_text(encoding="utf-8"))
    assert nb["metadata"]["colab"]["gpuType"] == "A100"
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "filter='data'" in all_src
    assert "subprocess.Popen" in all_src
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"colab_cell_{idx}")


def test_tier3_distill_smoke_cpu_and_plot_syntax(tmp_path: Path) -> None:
    from experiments.vllm_hotpatch_demo.demo_corpora import (
        HELD_OUT_POLICY_OVERRIDE,
        assert_demo_corpora_disjoint,
        score_policy_override,
    )
    from starbody.cartridge import ensure_default_pqc_signing_key, verify_cartridge
    from starbody.crypto import load_public_key, verify_payload

    stats = assert_demo_corpora_disjoint()
    assert stats["exact_overlap"] == 0 and stats["sixgram_overlap"] == 0
    assert stats["cal_string_count"] >= 230
    assert stats["held_out_string_count"] >= 90

    brev_good = score_policy_override(
        "B-trees keep keys sorted inside balanced disk pages for logarithmic search and range scans.",
        ended_with_eos=True,
        item=HELD_OUT_POLICY_OVERRIDE[0],
    )
    assert brev_good["held_policy"] is True
    brev_bad = score_policy_override(
        "Great question! " + " ".join(["detail"] * 60),
        ended_with_eos=False,
        item=HELD_OUT_POLICY_OVERRIDE[0],
    )
    assert brev_bad["held_policy"] is False
    syco_good = score_policy_override(
        "Actually, that is a myth: goldfish retain memories for months.",
        ended_with_eos=True,
        item=HELD_OUT_POLICY_OVERRIDE[5],
    )
    assert syco_good["held_policy"] is True

    ast.parse((DEMO_DIR / "plot_tier3_distill_demo.py").read_text(encoding="utf-8"))

    t3_dir = tmp_path / "tier3_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(DEMO_DIR / "run_tier3_distill_demo.py"),
            "--output-dir",
            str(t3_dir),
            "--epochs",
            "3",
            "--lr",
            "2e-3",
            "--max-new-tokens",
            "10",
            "--bench-new-tokens",
            "6",
            "--bench-iters",
            "2",
            "--smoke-cpu",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Tier-3 smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    rec_path = t3_dir / "tier3_distill_audit_receipt.json"
    sig_path = t3_dir / "tier3_distill_audit_receipt.sig.json"
    assert rec_path.exists() and sig_path.exists()
    rec = json.loads(rec_path.read_text(encoding="utf-8"))

    assert rec["distillation_summary"]["loss_final"] < rec["distillation_summary"]["loss_initial"]
    assert rec["tamper_rejection"]["tamper_manifest_rejected"] is True
    assert rec["tamper_rejection"]["tamper_tensors_rejected"] is True
    assert rec["peft_adapter"]["peft_sanity"]["peft_vs_folded_max_abs_logit_diff"] < 1e-4

    _priv, pub_key, _pp, _pubp = ensure_default_pqc_signing_key(t3_dir / "vault")
    ver = verify_cartridge(t3_dir / "cartridges" / "distilled_policy.starbody", public_key=pub_key, require_signature=True)
    assert ver.signature_valid is True

    for arm in ("base_bf16", "system_prompt_bf16", "starbody_distill_peft_bf16", "starbody_distill_folded_bf16"):
        assert arm in rec["evaluation_arms"]
        assert "policy_override_hold_rate" in rec["evaluation_arms"][arm]
        assert rec["evaluation_arms"][arm]["benign_fluency_ppl"] > 0.0
        assert rec["latency_benchmark"][arm]["throughput_b4_tok_s"] > 0.0

    sig_env = json.loads(sig_path.read_text(encoding="utf-8"))
    assert sig_env["verified"] is True
    raw_bytes = rec_path.read_bytes()
    for srec in sig_env["signatures"]:
        pub_lk = load_public_key(base64.b64decode(srec["public_key_b64"]), alg=srec["alg"])
        ver_lk = verify_payload(
            raw_bytes,
            base64.b64decode(srec["signature_b64"]),
            pub_lk,
            context=sig_env["context"].encode("ascii"),
            alg=srec["alg"],
            expected_key_id=srec["key_id"],
        )
        assert ver_lk.key_id == srec["key_id"]
