"""
Offline Unit & Integration Test Suite for SMP v5.4 Study M (UH1-UH5: Holistic Manifold Theory).

Verifies:
  1. `project_subspace_orthogonal_complement` & `project_generator_onto_basis` float64 accuracy.
  2. `score_discriminative_layers` opposite-sign + low-protected-overlap ranking.
  3. `apply_angle_norm_so_k` strict L2 conservation (gamma=1.0) vs controlled radial shift (gamma=1.10).
  4. `compute_cotangent_quorum_scores` directed hub broadcast & telepathy AUROC == 1.0.
  5. `measure_phasic_contrast` distinction between phasic transitions and tonic shifts.
  6. `assert_corpora_disjoint(24)` strict zero-leakage between calibration & held-out splits.
  7. End-to-end `study_m_holistic_manifold.py --mode smoke-cpu`, `prereg_study_m_template.json`
     SHA-256 lock, `StarbodyLedger` `prereg-enforced-v1` seal+verdict round-trip,
     and valid plotter AST + Colab nbformat JSON.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import sys

import pytest
import torch

from smp_core import enforce_precision_and_seed
import starbody
from starbody.ledger import StarbodyLedger, seal_meets_preregistration

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "experiments"))

from colab_v54.holistic_corpora import assert_corpora_disjoint  # noqa: E402
from colab_v54 import study_m_holistic_manifold as study_m  # noqa: E402


def test_orthogonal_complement_and_generator_projection_precision() -> None:
    enforce_precision_and_seed(20261208)
    g = torch.Generator().manual_seed(11)
    d_dim = 64

    # Construct protected subspace on dims 0..5 and overlapping task basis
    u_prot = torch.zeros((d_dim, 6), dtype=torch.float32)
    u_prot[:6, :] = torch.eye(6, dtype=torch.float32)

    u_task = torch.randn((d_dim, 4), generator=g, dtype=torch.float32)
    u_task[:6, 0] += 3.0
    u_task[:6, 1] -= 2.0
    a_task = torch.randn((4, 4), generator=g, dtype=torch.float32)
    a_task = 0.5 * (a_task - a_task.T)

    u_clean, diag = starbody.project_subspace_orthogonal_complement(u_task, u_prot)
    assert u_clean.shape == (d_dim, 4)
    assert diag["ortho_error_max"] < 1e-12
    assert diag["protected_leak_max"] < 1e-12
    assert diag["max_principal_cos"] > 0.3

    # Rank-deficient duplicate columns in u_task must drop cleanly
    u_dup = torch.cat([u_task[:, :2], u_task[:, :1] * 2.0], dim=1)
    u_red, diag_red = starbody.project_subspace_orthogonal_complement(u_dup, u_prot)
    assert int(diag_red["output_rank"]) == 2
    assert u_red.shape == (d_dim, 2)
    assert diag_red["protected_leak_max"] < 1e-12

    # Total collapse (u_task wholly inside u_prot) must fail loudly
    with pytest.raises(ValueError, match="collapsed"):
        starbody.project_subspace_orthogonal_complement(u_prot[:, :2], u_prot)

    # Skew-symmetry of projected Lie generator
    u_old_orth, _ = starbody.project_subspace_orthogonal_complement(u_task, None)
    a_proj = starbody.project_generator_onto_basis(u_old_orth, a_task, u_clean)
    assert a_proj.shape == (4, 4)
    skew_err = float(torch.linalg.norm((a_proj + a_proj.T).to(torch.float64)).item())
    assert skew_err < 1e-12


def test_score_discriminative_layers_ranking() -> None:
    enforce_precision_and_seed(20261208)
    g = torch.Generator().manual_seed(22)
    d_dim = 48
    n = 24

    u_prot = torch.zeros((d_dim, 4), dtype=torch.float32)
    u_prot[:4, :] = torch.eye(4, dtype=torch.float32)
    prot_map = {0: u_prot, 1: u_prot, 2: u_prot}

    pos_map, neg_map = {}, {}
    # Layer 0: same-sign weak shift
    pos_map[0] = torch.randn((n, d_dim), generator=g) * 0.25 + 2.0
    neg_map[0] = torch.randn((n, d_dim), generator=g) * 0.25 + 1.8

    # Layer 1: opposite-sign shift BUT high overlap with protected u_prot (dims 0..3)
    p1 = torch.randn((n, d_dim), generator=g) * 0.2
    p1[:, :4] += 1.5
    n1 = torch.randn((n, d_dim), generator=g) * 0.2
    n1[:, :4] -= 1.5
    pos_map[1], neg_map[1] = p1, n1

    # Layer 2: opposite-sign separable shift with ZERO protected overlap (dims 10..13)
    p2 = torch.randn((n, d_dim), generator=g) * 0.2
    p2[:, 10:14] += 1.5
    n2 = torch.randn((n, d_dim), generator=g) * 0.2
    n2[:, 10:14] -= 1.5
    pos_map[2], neg_map[2] = p2, n2

    ranked = starbody.score_discriminative_layers(pos_map, neg_map, protected_subspace_by_layer=prot_map)
    assert ranked[0]["layer"] == 2
    assert ranked[0]["opposite_sign"] is True
    assert ranked[0]["protected_overlap_cos"] < 0.25
    assert ranked[0]["score"] > ranked[1]["score"] > ranked[2]["score"]


def test_apply_angle_norm_so_k_conservation_and_radial_scaling() -> None:
    enforce_precision_and_seed(20261208)
    g = torch.Generator().manual_seed(33)
    d_dim = 32
    x = torch.randn((4, 6, d_dim), generator=g, dtype=torch.float32)
    u_basis, _ = starbody.project_subspace_orthogonal_complement(torch.randn((d_dim, 4), generator=g), None)
    a_skew = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5], [0.0, 0.0, -0.5, 0.0]],
        dtype=torch.float32,
    )

    x_iso = starbody.apply_angle_norm_so_k(x, u_basis, a_skew, dose_s=0.85, radial_gamma=1.0)
    norm_before = torch.linalg.norm(x.to(torch.float64), dim=-1)
    norm_after_iso = torch.linalg.norm(x_iso.to(torch.float64), dim=-1)
    max_norm_err = float(torch.max(torch.abs(norm_before - norm_after_iso)).item())
    assert max_norm_err < 1e-5

    gamma = 1.10
    x_rad = starbody.apply_angle_norm_so_k(x, u_basis, a_skew, dose_s=0.85, radial_gamma=gamma)
    c_before = torch.linalg.norm((x @ u_basis).to(torch.float64), dim=-1)
    c_after = torch.linalg.norm((x_rad @ u_basis).to(torch.float64), dim=-1)
    assert torch.allclose(c_after, gamma * c_before, atol=1e-4)


def test_compute_cotangent_quorum_directed_hub_and_phasic_contrast() -> None:
    enforce_precision_and_seed(20261208)
    n_nodes, d_dim = 32, 32
    adj = torch.zeros((n_nodes, n_nodes), dtype=torch.float64)
    for leaf in range(1, n_nodes):
        adj[0, leaf] = 3.5
        adj[leaf, 0] = 0.08

    g_mat = torch.randn((n_nodes, d_dim), generator=torch.Generator().manual_seed(44), dtype=torch.float32) * 0.05
    g_mat[:, :4] += 1.0
    g_mat[0, :4] = -0.5
    g_mat[0, 8:12] = 0.9

    res = starbody.compute_cotangent_quorum_scores(g_mat, adjacency_directed=adj, subspace_rank=4)
    assert res["ranked_suspects"][0] == 0
    scores = res["directed_cotangent_scores"]
    assert all(scores[0] > scores[i] for i in range(1, n_nodes))
    assert study_m.binary_auroc(scores, [1 if i == 0 else 0 for i in range(n_nodes)]) == 1.0

    # Phasic vs tonic sequence contrast
    base_seq = torch.randn((2, 10, d_dim), generator=torch.Generator().manual_seed(45), dtype=torch.float32)
    tonic_seq = base_seq.clone()
    tonic_seq[:, :, 0] += 0.5
    phasic_seq = base_seq.clone()
    phasic_seq[:, -2:, 0] += 0.5

    m_tonic = starbody.measure_phasic_contrast(tonic_seq, base_seq)
    m_phasic = starbody.measure_phasic_contrast(phasic_seq, base_seq)
    assert m_phasic["phasic_to_tonic_ratio"] > m_tonic["phasic_to_tonic_ratio"] * 5.0


def test_disjointness_smoke_prereg_ledger_and_tooling(tmp_path: Path) -> None:
    disj = assert_corpora_disjoint(24)
    assert disj["disjoint_ok"] is True
    assert disj["overlap_count"] == 0

    prereg_path = _REPO_ROOT / "experiments" / "colab_v54" / "prereg_study_m_template.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    assert prereg["runner_sha256"] == study_m.compute_runner_sha256()
    assert seal_meets_preregistration(prereg) is True

    # Run smoke-cpu into tmp_path
    out_dir = tmp_path / "smoke_out"
    rc = study_m.main(["--mode", "smoke-cpu", "--output-dir", str(out_dir), "--bootstrap-samples", "80"])
    assert rc == 0

    smoke_res = json.loads((out_dir / "study_m_smoke_results.json").read_text(encoding="utf-8"))
    assert smoke_res["study_id"] == study_m.STUDY_ID
    assert smoke_res["overall_study_verdict"] == "PASS"
    assert set(smoke_res["hypothesis_results"].keys()) == {"PC", "UH1", "UH2", "UH3", "UH4", "UH5"}

    # Validate StarbodyLedger prereg-enforced-v1 round-trip on an isolated copy of ledger_smp_v1.json
    tmp_ledger = tmp_path / "ledger_copy.json"
    shutil.copy2(_REPO_ROOT / "ledger_smp_v1.json", tmp_ledger)
    ledger = StarbodyLedger(tmp_ledger)
    assert ledger.verify_chain()["chain_ok"] is True
    e_seal = ledger.append_entry("SEALED_PREDICTION", study_m.STUDY_ID, prereg)
    assert e_seal["ledger_policy"] == "prereg-enforced-v1"
    e_verd = ledger.append_entry("RUN_VERDICT", study_m.STUDY_ID, smoke_res)
    assert e_verd["ledger_policy"] == "prereg-enforced-v1"
    assert ledger.verify_chain()["chain_ok"] is True

    # Plotter AST & Colab notebook JSON validity
    plotter_src = (_REPO_ROOT / "experiments" / "colab_v54" / "plot_v54_studyM.py").read_text(encoding="utf-8")
    ast.parse(plotter_src)
    nb = json.loads((_REPO_ROOT / "experiments" / "colab_v54" / "SMP_v5_4_StudyM_Colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_phase1_pilot_calibration_helper_zero_peeking() -> None:
    enforce_precision_and_seed(20261208)
    dev = torch.device("cpu")
    stub = study_m.TinyTransformerStub(d_model=64, n_layers=4, seed=20261208).to(dev).eval()
    tok = study_m.StubTokenizer()
    summary, probe_records = study_m.run_phase1_pilot_calibration(
        stub, tok, dev, is_smoke=True, model_name="TinyTransformerStub"
    )
    assert summary["phase"] == "phase_1_pilot"
    assert summary["protected_refusal_leak_max"] < 1e-12
    assert summary["u_ro_ortho_error_max"] < 1e-12
    assert summary["calibration"]["calibration_status"] == "PASS"
    assert summary["calibration"]["sham_e_perp_floor"] < 1e-12
    assert len(probe_records) >= 5 and probe_records[0]["dose"] == 0.0
