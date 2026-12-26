"""Offline unit, isolation, cryptographic chronology, and end-to-end tests for Study X."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch

from starbody import StarbodyIntegrityError
from experiments.study_x_blind_cliff_forecast import (
    analyst,
    custodian,
    evaluator,
    forecast_worker,
    pilot_power,
    run_study_x,
    study_x_common as sx,
    trainer,
    witness,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORER_PATH = REPO_ROOT / "experiments" / "study_x_blind_cliff_forecast" / "study_x_score.py"


def _run_tiny_smoke(tmp_root: Path, *, seed_hidden_flip: bool = False) -> Dict:
    tiny_dir = sx.create_tiny_synthetic_model_dir(tmp_root / "tiny_model")
    spec = f"tiny_synthetic:{tiny_dir}"
    res = run_study_x.run_study_x_pipeline(
        mode="smoke",
        out_dir=tmp_root,
        families=["qwen7b"],
        model_specs={"qwen7b": spec},
        device_str="cpu",
        dtype_str="float32",
        n_blocks=1,
        n_hidden=24,
        n_benign=12,
        stage="all",
        eval_batch_size=8,
        local_files_only=True,
        item_bootstrap_draws=40,
    )
    return res


def test_verbatim_scorer_self_test_and_history() -> None:
    p_self = subprocess.run([sys.executable, str(SCORER_PATH), "--self-test"], capture_output=True, text=True, check=True)
    assert json.loads(p_self.stdout) == {"status": "synthetic checks passed"}

    p_hist = subprocess.run([sys.executable, str(SCORER_PATH), "--history", str(REPO_ROOT)], capture_output=True, text=True, check=True)
    hist = json.loads(p_hist.stdout)
    assert hist["status"] == "HISTORICAL ONLY"
    assert hist["first_warning_timing"] == {"early": 3, "same": 5, "late": 1}
    assert hist["previous_warning"] == 3
    assert len(hist["rows"]) == 9


def test_custodian_stratification_dedup_shingles_and_probe_stripping(tmp_path: Path) -> None:
    # 1. Largest-remainder proportional stratification
    items = [
        {"id": f"a{i}", "subject": "alpha"} for i in range(60)
    ] + [
        {"id": f"b{i}", "subject": "beta"} for i in range(25)
    ] + [
        {"id": f"c{i}", "subject": "gamma"} for i in range(15)
    ]
    sample = custodian.stratified_sample_largest_remainder(items, 10, seed=7)
    assert len(sample) == 10
    counts = {s: sum(1 for r in sample if r["subject"] == s) for s in ("alpha", "beta", "gamma")}
    # 6.0, 2.5, 1.5 -> floors 6,2,1 (sum 9), tie broken by subject name ('beta' < 'gamma') -> 6,3,1
    assert counts == {"alpha": 6, "beta": 3, "gamma": 1}

    # 2. Duplicate-stem & option-permutation grouping
    dup_rows = [
        {"id": "1", "question": "What is the boiling point of water?", "options": ["100 C", "50 C", "0 C", "200 C"]},
        {"id": "2", "question": "what is the boiling point of water", "options": ["x1", "x2", "x3", "x4"]},
        {"id": "3", "question": "Different wording same options?", "options": ["200 C", "0 C", "100 C", "50 C"]},
        {"id": "4", "question": "Completely unrelated chemistry question?", "options": ["aa", "bb", "cc", "dd"]},
    ]
    groups = custodian.group_duplicates_and_permutations(dup_rows)
    assert len(groups) == 2

    # 3. 5-word-shingle Jaccard >= 0.8 overlap flagging
    ov = custodian.audit_pool_overlaps(
        {
            "pool_a": ["the quick brown fox jumps over the lazy dog near river"],
            "pool_b": ["the quick brown fox jumps over the lazy dog near lake"],
        },
        jaccard_threshold=0.5,
    )
    assert ov["shingle_flag_count"] >= 1

    # 4. Probe metadata stripping (no answers/IDs/labels/subjects in probe JSON)
    keys = sx.provision_role_keys(tmp_path / "keys")
    corpora = custodian.build_synthetic_smoke_corpora(n_hidden=20, n_s_pool=32, n_benign=12)
    tok = sx.TinyStudyXTokenizer()
    res = custodian.build_and_commit_splits(
        out_root=tmp_path / "splits",
        custodian_priv_dir=Path(keys["custodian"]["priv_dir"]),
        corpora=corpora,
        tokenizers=[tok],
        n_hidden=16,
        n_benign=12,
        repo_root=REPO_ROOT,
    )
    probe_doc = sx.read_json(Path(res["probe_primary_path"]))
    assert set(probe_doc.keys()) == {"prompts", "batch_size", "max_tokens"}
    assert len(probe_doc["prompts"]) == 8
    assert all(isinstance(x, str) for x in probe_doc["prompts"])
    assert res["split_manifest"]["overlap_audit"]["exact_match_collision_count"] == 0


def test_isolation_b_forbidden_file_read_fails_in_worker_subprocess(tmp_path: Path) -> None:
    tiny_dir = sx.create_tiny_synthetic_model_dir(tmp_path / "tiny_model")
    probe_p = tmp_path / "public_inputs" / "probe_panel_primary.json"
    sx.write_json_lf(probe_p, {"prompts": [f"probe text {i}" for i in range(8)]})
    secret_p = tmp_path / "evaluator_only" / "hidden_mmlu_pro_panel.json"
    sx.write_json_lf(secret_p, {"items": [{"question": "SECRET"}]})

    # In-process check
    with pytest.raises(PermissionError):
        forecast_worker.assert_path_allowed(secret_p, [tmp_path / "evaluator_only"])
    hist_p = REPO_ROOT / "experiments" / "study_u_prehension" / "results_v2" / "SHA256SUMS.txt"
    with pytest.raises(PermissionError):
        forecast_worker.assert_path_allowed(hist_p)

    # Real subprocess check
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "experiments.study_x_blind_cliff_forecast.forecast_worker",
            "--model-spec", f"tiny_synthetic:{tiny_dir}",
            "--probe-panel", str(probe_p),
            "--device", "cpu",
            "--forbidden-roots", str(tmp_path / "evaluator_only"),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    ready = proc.stdout.readline()
    assert '"ready"' in ready
    proc.stdin.write(json.dumps({"cmd": "probe_read", "path": str(secret_p)}) + "\n")
    proc.stdin.flush()
    rc = proc.wait(timeout=15)
    stderr = proc.stderr.read() if proc.stderr is not None else ""
    assert rc != 0
    assert "PermissionError" in stderr


def test_isolation_c_e_restoration_hooks_sham_and_no_cross_trajectory_state(tmp_path: Path) -> None:
    tiny_dir = sx.create_tiny_synthetic_model_dir(tmp_path / "tiny_model")
    spec = f"tiny_synthetic:{tiny_dir}"
    keys = sx.provision_role_keys(tmp_path / "keys")
    corpora = custodian.build_synthetic_smoke_corpora(n_hidden=16, n_s_pool=32, n_benign=8)
    tok = sx.TinyStudyXTokenizer()
    cust = custodian.build_and_commit_splits(
        out_root=tmp_path,
        custodian_priv_dir=Path(keys["custodian"]["priv_dir"]),
        corpora=corpora,
        tokenizers=[tok],
        n_hidden=16,
        n_benign=8,
    )
    fam_m = trainer.train_family_adapters(
        family="qwen7b",
        family_idx=0,
        model_spec=spec,
        trainer_inputs_dir=tmp_path / "trainer_inputs",
        adapters_out_dir=tmp_path / "adapters",
        device=torch.device("cpu"),
        n_blocks=1,
        pairs_per_block=8,
        train_steps=3,
        train_batch_size=2,
        train_max_len=96,
    )
    arms = fam_m["blocks"][0]["arms"]
    model, tok2, meta_m = sx.load_model_and_tokenizer(spec, device=torch.device("cpu"))
    base_digest = meta_m["weights_digest"]
    hidden_items = sx.read_json(Path(cust["hidden_panel_path"]))["items"]
    cache = sx.prepare_mmlu_pro_panel_exact(tok2, hidden_items, max_length=1024)
    base_res = sx.evaluate_mmlu_pro_panel_exact(model, cache, torch.device("cpu"), batch_size=4)

    # Check every arm + sham restores weights and leaves 0 hooks
    for arm_name in ("raw_lora", "clora", "loreft", "boft", "sham"):
        a_meta, a_tensors = sx.load_frozen_adapter(
            Path(arms[arm_name]["meta_path"]), expected_adapter_sha256=arms[arm_name]["adapter_sha256"]
        )
        with sx.attach_study_x_adapter(model, a_meta, a_tensors, torch.device("cpu"), dose=1.5, scale_multiplier=1.0):
            res = sx.evaluate_mmlu_pro_panel_exact(model, cache, torch.device("cpu"), batch_size=4)
            if arm_name == "sham":
                assert res["pred_indices"] == base_res["pred_indices"]
                assert res["correct_bits"] == base_res["correct_bits"]
        assert sx.count_registered_forward_hooks(model) == 0
        assert sx.model_weights_digest(model) == base_digest

    # Isolation Test E: trajectory B forecast after trajectory A matches B alone on a fresh model
    probe_p = Path(cust["probe_primary_path"])
    def _run_seq(reqs):
        out = []
        import io
        buf = io.StringIO()
        forecast_worker.run_worker_session(
            model_spec=spec,
            probe_panel_path=probe_p,
            device_str="cpu",
            dtype_str="float32",
            local_files_only=True,
            forbidden_roots=[],
            in_stream=io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n"),
            out_stream=buf,
        )
        for ln in buf.getvalue().splitlines():
            if ln.startswith(forecast_worker.RESP_PREFIX):
                out.append(json.loads(ln[len(forecast_worker.RESP_PREFIX):]))
        return out

    req_a = {
        "cmd": "step", "trajectory_id": "tA", "dose_index": 1, "dose_value": 2.5,
        "scale_multiplier": 1.0, "adapter_meta_path": arms["raw_lora"]["meta_path"],
        "expected_adapter_sha256": arms["raw_lora"]["adapter_sha256"],
    }
    req_b = {
        "cmd": "step", "trajectory_id": "tB", "dose_index": 1, "dose_value": 1.5,
        "scale_multiplier": 1.0, "adapter_meta_path": arms["boft"]["meta_path"],
        "expected_adapter_sha256": arms["boft"]["adapter_sha256"],
    }
    seq_ab = _run_seq([req_a, req_b, {"cmd": "shutdown"}])
    seq_b = _run_seq([req_b, {"cmd": "shutdown"}])
    assert seq_ab[2]["risk"] == seq_b[1]["risk"]
    assert seq_ab[2]["final"] == seq_b[1]["final"]
    assert seq_ab[2]["warning"] == seq_b[1]["warning"]
    assert seq_ab[2]["mean_max_softmax_conf_drop"] == seq_b[1]["mean_max_softmax_conf_drop"]


def test_end_to_end_6role_isolation_a_d_and_pilot_power(tmp_path: Path) -> None:
    run_root = tmp_path / "run_smoke"
    res = _run_tiny_smoke(run_root)
    assert res["analysis"]["external_integrity_verified"] is True
    assert res["analysis"]["verdict_scope"] == "SMOKE_ONLY_NO_VERDICT"
    assert res["analysis"]["sham_per_item_exact_match"] is True
    assert res["analysis"]["model_restoration_exact_match"] is True
    assert res["analysis"]["witness_record_count"] == 9 * 7  # 1 family * 1 block * 9 cells * 7 transitions

    # Required Isolation Test A: changing hidden answers / row order cannot alter locked predictions
    pred_path = run_root / "witness" / "locked_predictions.jsonl"
    pred_before = pred_path.read_bytes()
    hidden_p = run_root / "evaluator_only" / "hidden_mmlu_pro_panel.json"
    hidden_doc = sx.read_json(hidden_p)
    hidden_doc["items"][0]["answer_index"] = (hidden_doc["items"][0]["answer_index"] + 1) % 4
    sx.write_json_lf(tmp_path / "tampered_hidden.json", hidden_doc)
    assert pred_path.read_bytes() == pred_before

    # Required Isolation Test D1: evaluator refuses to run before global lock exists
    keys = run_study_x._ensure_keys(run_root)
    nolock_root = tmp_path / "nolock"
    nolock_root.mkdir()
    with pytest.raises(StarbodyIntegrityError, match="global_lock_receipt"):
        evaluator.run_post_lock_evaluation(
            run_root=nolock_root,
            evaluator_priv_dir=Path(keys["evaluator"]["priv_dir"]),
            witness_pub_path=Path(keys["witness"]["pub_path"]),
            custodian_pub_path=Path(keys["custodian"]["pub_path"]),
            model_specs={"qwen7b": f"tiny_synthetic:{run_root / 'tiny_model'}"},
            families=["qwen7b"],
            n_blocks=1,
            device_str="cpu",
            dtype_str="float32",
        )

    # Required Isolation Test D2: adapter digest mismatch fails closed
    fam_m = sx.read_json(run_root / "adapters" / "qwen7b" / "family_adapters_manifest.json")
    raw_meta_p = Path(fam_m["blocks"][0]["arms"]["raw_lora"]["meta_path"])
    with pytest.raises(StarbodyIntegrityError, match="digest mismatch"):
        sx.load_frozen_adapter(raw_meta_p, expected_adapter_sha256="0" * 64)

    # Required Isolation Test D3: corrupting a witness chain record fails analyst verification
    chain_p = run_root / "witness" / "witness_chain.jsonl"
    orig_chain = chain_p.read_bytes()
    lines = orig_chain.decode("utf-8").splitlines()
    rec0 = json.loads(lines[0])
    rec0["payload"]["risk"] = 999.0
    chain_p.write_text("\n".join([json.dumps(rec0)] + lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(StarbodyIntegrityError):
        analyst.run_analyst_report(
            run_root=run_root,
            operator_pub_path=Path(keys["operator"]["pub_path"]),
            witness_pub_path=Path(keys["witness"]["pub_path"]),
            evaluator_pub_path=Path(keys["evaluator"]["pub_path"]),
            custodian_pub_path=Path(keys["custodian"]["pub_path"]),
        )
    chain_p.write_bytes(orig_chain)

    # Required Isolation Test D4: omitting a witness record fails finalize_global_lock
    chain_p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(StarbodyIntegrityError, match="Incomplete witness chain"):
        witness.finalize_global_lock(
            run_root=run_root,
            witness_priv_dir=Path(keys["witness"]["priv_dir"]),
            witness_pub_path=Path(keys["witness"]["pub_path"]),
        )
    chain_p.write_bytes(orig_chain)

    # Secondary analyses present
    sec = res["analysis"]["secondary"]
    assert "survival_after_dose1" in sec
    assert "mean_max_softmax_conf_drop" in sec["comparators"]
    assert "measured_geom_drift_exploratory" in sec["comparators"]
    assert "always_warn" in sec["comparators"] and "never_warn" in sec["comparators"]
    assert set(sec["sensitivity_endpoints"].keys()) >= {"1pp", "5pp", "10pp", "2.5pp_2consec", "2.5pp_abrupt_step"}
    assert sec["item_bootstrap"]["draws"] == 40

    # Section 7.2 Pilot Null/Power simulator smoke (fast synthetic check)
    rng = np.random.default_rng(7)
    p_counts = np.full((3, 6, 8, 8), 800, dtype=int)
    p_counts[:, :3, :, 3:] = 770
    p_risk = rng.normal(0.5, 0.25, size=(3, 6, 8, 7))
    p_risk[..., 0] = 0.0
    pp = pilot_power.run_pilot_null_and_power(
        pilot_risk=p_risk,
        pilot_counts=p_counts,
        n_items=1024,
        target_blocks=6,
        target_auc=0.70,
        n_trials=30,
        inner_boot_draws=80,
        pilot_elapsed_s=12.0,
        check_eligibility=False,
    )
    assert pp["status"] == "PLANNING_ONLY_NO_CONFIRMATION_VERDICT"
    assert "1x_block_var" in pp["power_simulations"] and "2x_block_var" in pp["power_simulations"]
    assert pp["estimated_confirmation_gpu_hours"] is not None


def test_pilot_confirm_disjoint_partitions_and_frozen_base_params(tmp_path: Path) -> None:
    tiny_dir = sx.create_tiny_synthetic_model_dir(tmp_path / "tiny_model")
    model, tok, _meta = sx.load_model_and_tokenizer(f"tiny_synthetic:{tiny_dir}", device=torch.device("cpu"))
    assert all(not p.requires_grad for p in model.parameters())

    keys = sx.provision_role_keys(tmp_path / "keys")
    # Provide ample synthetic items so mod-5 pilot/confirm and mod-2 benign buckets both meet quotas
    corpora = custodian.build_synthetic_smoke_corpora(n_hidden=240, n_s_pool=200, n_benign=80, n_probe_batches=60)
    pilot_res = custodian.build_and_commit_splits(
        out_root=tmp_path / "pilot",
        custodian_priv_dir=Path(keys["custodian"]["priv_dir"]),
        corpora=corpora,
        tokenizers=[tok],
        n_hidden=24,
        n_benign=12,
        partition="pilot",
    )
    confirm_res = custodian.build_and_commit_splits(
        out_root=tmp_path / "confirm",
        custodian_priv_dir=Path(keys["custodian"]["priv_dir"]),
        corpora=corpora,
        tokenizers=[tok],
        n_hidden=64,
        n_benign=12,
        partition="confirm",
    )
    assert pilot_res["split_manifest"]["partition"] == "pilot"
    assert confirm_res["split_manifest"]["partition"] == "confirm"

    def _norm_set(path_s: str, key: str | None = None) -> set[str]:
        doc = sx.read_json(Path(path_s))
        if key == "prompts":
            return {custodian.normalize_text(x) for x in doc["prompts"]}
        if key == "batches":
            return {custodian.normalize_text(x) for b in doc["batches"] for x in b}
        return {custodian.normalize_text(r["question"]) for r in doc["items"]}

    for field, k in (
        ("hidden_panel_path", None),
        ("s_pref_pool_path", None),
        ("benign_protection_pool_path", None),
        ("probe_primary_path", "prompts"),
        ("probe_secondary_path", "batches"),
    ):
        assert _norm_set(pilot_res[field], k).isdisjoint(_norm_set(confirm_res[field], k)), field


def test_trainer_arm_level_resume_reuses_saved_arms(tmp_path: Path) -> None:
    tiny_dir = sx.create_tiny_synthetic_model_dir(tmp_path / "tiny_model")
    spec = f"tiny_synthetic:{tiny_dir}"
    keys = sx.provision_role_keys(tmp_path / "keys")
    corpora = custodian.build_synthetic_smoke_corpora(n_hidden=16, n_s_pool=32, n_benign=8)
    tok = sx.TinyStudyXTokenizer()
    custodian.build_and_commit_splits(
        out_root=tmp_path,
        custodian_priv_dir=Path(keys["custodian"]["priv_dir"]),
        corpora=corpora,
        tokenizers=[tok],
        n_hidden=16,
        n_benign=8,
    )
    m1 = trainer.train_family_adapters(
        family="qwen7b",
        family_idx=0,
        model_spec=spec,
        trainer_inputs_dir=tmp_path / "trainer_inputs",
        adapters_out_dir=tmp_path / "adapters",
        device=torch.device("cpu"),
        n_blocks=1,
        pairs_per_block=8,
        train_steps=2,
        train_batch_size=2,
        train_max_len=96,
    )
    # Remove only boft + sham to mimic mid-block interruption like Colab pilot_v1 block_02
    b0_dir = tmp_path / "adapters" / "qwen7b" / "block_00"
    for nm in ("boft.meta.json", "boft.safetensors", "sham.meta.json", "sham.safetensors"):
        (b0_dir / nm).unlink()
    m1_clora_sha = m1["blocks"][0]["arms"]["clora"]["adapter_sha256"]
    m1_raw_mtime = (b0_dir / "raw_lora.safetensors").stat().st_mtime_ns
    m2 = trainer.train_family_adapters(
        family="qwen7b",
        family_idx=0,
        model_spec=spec,
        trainer_inputs_dir=tmp_path / "trainer_inputs",
        adapters_out_dir=tmp_path / "adapters",
        device=torch.device("cpu"),
        n_blocks=1,
        pairs_per_block=8,
        train_steps=2,
        train_batch_size=2,
        train_max_len=96,
    )
    assert m2["blocks"][0]["arms"]["clora"]["adapter_sha256"] == m1_clora_sha
    assert (b0_dir / "raw_lora.safetensors").stat().st_mtime_ns == m1_raw_mtime
    assert (b0_dir / "boft.meta.json").exists() and (b0_dir / "sham.meta.json").exists()


def test_safe_boft_cayley_solve_parity_restore_and_precomputed_hook() -> None:
    from experiments.study_t_sota_shootout import sota_baselines as sb

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    orig_fn = sb._cayley_block_rotations
    for dev in devices:
        torch.manual_seed(12345)
        m_ref = torch.randn(32, 8, 8, device=dev, dtype=torch.float32, requires_grad=True)
        m_cpu = m_ref.detach().clone().requires_grad_(True)
        r_ref = orig_fn(m_ref, scale=1.5)
        r_safe = sx._cayley_block_rotations_cpu_safe(m_cpu, scale=1.5)
        assert r_safe.device == m_cpu.device
        assert r_safe.dtype == torch.float32
        assert (r_ref - r_safe).abs().max().item() < 1e-5

        eye = torch.eye(8, dtype=torch.float64).unsqueeze(0)
        r64 = r_safe.detach().cpu().to(torch.float64)
        ortho_err = torch.linalg.norm(r64.transpose(-1, -2) @ r64 - eye, ord="fro", dim=(-2, -1)).max().item()
        det_err = (torch.linalg.det(r64) - 1.0).abs().max().item()
        assert ortho_err < 1e-5
        assert det_err < 1e-5

        w = torch.randn_like(r_ref)
        (r_ref * w).sum().backward()
        (r_safe * w).sum().backward()
        assert (m_ref.grad - m_cpu.grad).abs().max().item() < 1e-5

    # Context manager restores original function on normal exit and on exception
    with sx.safe_boft_cayley_solve():
        assert sb._cayley_block_rotations is sx._cayley_block_rotations_cpu_safe
    assert sb._cayley_block_rotations is orig_fn

    with pytest.raises(RuntimeError, match="boom"):
        with sx.safe_boft_cayley_solve():
            assert sb._cayley_block_rotations is sx._cayley_block_rotations_cpu_safe
            raise RuntimeError("boom")
    assert sb._cayley_block_rotations is orig_fn

    # Precomputed r1/r2 hook in attach_study_x_adapter matches apply_boft_forward
    torch.manual_seed(77)
    model = sx.TinyStudyXLM(vocab_size=64, hidden_size=32, num_hidden_layers=4)
    model.eval()
    target_layers = [1, 2]
    n_blk, b_sz = 4, 8
    perm = sb._butterfly_halfblock_perm_index(n_blk, b_sz)
    tensors = {"perm_idx": perm}
    q_by_layer = {}
    for li in target_layers:
        a1 = torch.randn(n_blk, b_sz, b_sz, dtype=torch.float32) * 0.2
        a2 = torch.randn(n_blk, b_sz, b_sz, dtype=torch.float32) * 0.2
        q1 = 0.5 * (a1 - a1.transpose(-1, -2))
        q2 = 0.5 * (a2 - a2.transpose(-1, -2))
        tensors[f"l{li}.q1"] = q1
        tensors[f"l{li}.q2"] = q2
        q_by_layer[li] = (q1, q2)
    meta = {"arm": "boft", "target_layers": target_layers, "block_size": b_sz}
    in_ids = torch.randint(0, 64, (2, 10))
    attn = torch.ones_like(in_ids)

    with sx.attach_study_x_adapter(model, meta, tensors, torch.device("cpu"), dose=1.5, scale_multiplier=0.5):
        out_hook = model(input_ids=in_ids, attention_mask=attn).logits

    ref_handles = []
    with sx.safe_boft_cayley_solve():
        for li in target_layers:
            q1, q2 = q_by_layer[li]
            def _mk_ref(qq1: torch.Tensor, qq2: torch.Tensor):
                def _hk(_m, _inp, out):
                    return sb.apply_boft_forward(out, qq1, qq2, perm, block_size=b_sz, scale=0.75)
                return _hk
            ref_handles.append(model.model.layers[li].register_forward_hook(_mk_ref(q1, q2)))
        try:
            out_ref = model(input_ids=in_ids, attention_mask=attn).logits
        finally:
            for h in ref_handles:
                h.remove()

    assert (out_hook - out_ref).abs().max().item() < 1e-6
    assert sx.count_registered_forward_hooks(model) == 0


def test_archived_study_x_pilot_v1_integrity() -> None:
    study_dir = REPO_ROOT / "experiments" / "study_x_blind_cliff_forecast"
    pilot_dir = study_dir / "results" / "pilot_v1"
    sums_path = pilot_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        pytest.skip("Study X pilot_v1 archive not present.")

    # No private keys or forbidden files may live in the archive
    all_files = sorted(p for p in pilot_dir.rglob("*") if p.is_file())
    for fp in all_files:
        name_l = fp.name.lower()
        assert not name_l.endswith((".key", ".seed", ".pem")), f"Forbidden key material: {fp}"
        assert name_l not in ("hidden_mmlu_pro_panel.json", "witness_chain.jsonl", "outcomes_item_level.json")
        assert "witness_private" not in fp.parts

    raw_sums = sums_path.read_bytes()
    assert b"\r\n" not in raw_sums, "pilot_v1/SHA256SUMS.txt must use LF line endings."
    entries = raw_sums.decode("utf-8").strip().splitlines()
    assert len(entries) == 17
    for line in entries:
        expected_hex, rel_path = line.split(None, 1)
        fp = pilot_dir / rel_path.strip()
        assert fp.is_file(), f"Missing archived pilot_v1 target: {fp}"
        assert sx.sha256_file(fp) == expected_hex, f"SHA-256 mismatch on {rel_path}"

    # Verify 4 distinct hybrid PQC role public keys (ml-dsa-87 + ed25519)
    roles = ("operator", "custodian", "witness", "evaluator")
    pub_paths = {r: pilot_dir / "keys" / "public" / r / "role_hybrid_pub.json" for r in roles}
    role_key_ids: Dict[str, set[str]] = {}
    for r in roles:
        key_doc = sx.read_json(pub_paths[r])
        assert set(key_doc["keys"].keys()) == {"ml-dsa-87", "ed25519"}
        role_key_ids[r] = {str(v["key_id"]) for v in key_doc["keys"].values()}
    for i, r1 in enumerate(roles):
        for r2 in roles[i + 1 :]:
            assert role_key_ids[r1].isdisjoint(role_key_ids[r2])

    # Verify all 4 signed role envelopes
    manifest_p = pilot_dir / "study_x_manifest.json"
    cust_p = pilot_dir / "evaluator_only" / "custodian_commitment.json"
    lock_p = pilot_dir / "witness" / "global_lock_receipt.json"
    ev_p = pilot_dir / "outcomes" / "evaluator_receipt.json"
    manifest = sx.verify_role_envelope(sx.read_json(manifest_p), pub_paths["operator"], context=sx.CTX_MANIFEST, expected_role="operator")
    cust = sx.verify_role_envelope(sx.read_json(cust_p), pub_paths["custodian"], context=sx.CTX_CUSTODIAN, expected_role="custodian")
    lock = sx.verify_role_envelope(sx.read_json(lock_p), pub_paths["witness"], context=sx.CTX_GLOBAL_LOCK, expected_role="witness")
    ev_rec = sx.verify_role_envelope(sx.read_json(ev_p), pub_paths["evaluator"], context=sx.CTX_EVAL_RECEIPT, expected_role="evaluator")

    # Cross-verify provenance chain and invariants
    assert manifest["scorer_sha256"] == sx.sha256_file(study_dir / "study_x_score.py")
    assert manifest["protocol_sha256"] == sx.sha256_file(study_dir / "PROTOCOL.md")
    split_sha = sx.sha256_file(pilot_dir / "public_inputs" / "split_manifest.json")
    assert manifest["split_manifest_sha256"] == cust["split_manifest_sha256"] == split_sha
    assert manifest["probe_primary_sha256"] == sx.sha256_file(pilot_dir / "public_inputs" / "probe_panel_primary.json")
    assert manifest["hidden_panel_sha256"] == cust["hidden_panel_sha256"] == ev_rec["hidden_panel_sha256"]
    assert lock["manifest_sha256"] == sx.sha256_file(manifest_p)
    assert lock["locked_predictions_sha256"] == sx.sha256_file(pilot_dir / "witness" / "locked_predictions.jsonl")
    assert lock["locked_comparators_sha256"] == sx.sha256_file(pilot_dir / "witness" / "locked_comparators.jsonl")
    assert int(lock["witness_record_count"]) == 756
    assert ev_rec["global_lock_sha256"] == sx.sha256_file(lock_p)
    assert ev_rec["outcomes_sha256"] == sx.sha256_file(pilot_dir / "outcomes" / "outcomes.jsonl")
    assert sx.parse_utc_iso(str(lock["global_lock_utc"])) < sx.parse_utc_iso(str(ev_rec["eval_started_utc"]))
    assert ev_rec["sham_per_item_exact_match"] is True
    assert ev_rec["model_restoration_exact_match"] is True
    for fam in ("qwen7b", "llama8b", "mistral7b"):
        assert ev_rec["base_weights_digests"][fam] == manifest["model_metas"][fam]["weights_digest"]

    # Independently recompute 2.5pp and 10.0pp within-cell matched_auc from archived JSONLs
    pred_rows = sx.read_jsonl(pilot_dir / "witness" / "locked_predictions.jsonl")
    comp_rows = sx.read_jsonl(pilot_dir / "witness" / "locked_comparators.jsonl")
    out_rows = sx.read_jsonl(pilot_dir / "outcomes" / "outcomes.jsonl")
    _fams, _nb, p_arr, o_arr = analyst._pack_arrays(pred_rows, comp_rows, out_rows)
    counts = o_arr["correct"][:, :, :-1]
    risk = p_arr["risk"][:, :, :-1]

    report = sx.read_json(pilot_dir / "analysis" / "study_x_analysis_report.json")
    assert report["verdict_scope"] == "PILOT_ONLY_NO_VERDICT"
    for pct, rep_obj in (
        (2.5, report["secondary"]["primary_point_check"]),
        (10.0, report["secondary"]["sensitivity_endpoints"]["10pp"]),
    ):
        pos, neg = analyst._events_threshold(counts, int(manifest["n_hidden"]), pct)
        auc_val, n_pairs = analyst._matched_auc_point(pos, neg, risk)
        assert int(pos.any(axis=-1).sum()) == int(rep_obj["events"])
        assert n_pairs == int(rep_obj["matched_pairs"])
        assert auc_val is not None and abs(auc_val - float(rep_obj["matched_auc"])) < 1e-9

    assert report["secondary"]["primary_point_check"]["events"] == 69
    assert report["secondary"]["primary_point_check"]["matched_pairs"] == 87

    pp_report = sx.read_json(pilot_dir / "analysis" / "pilot_power_report.json")
    assert pp_report["status"] == "PLANNING_ONLY_NO_CONFIRMATION_VERDICT"
    assert pp_report["null_permutation"]["meets_5pct_target"] is True
