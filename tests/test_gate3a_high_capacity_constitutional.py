"""Unit and property tests for Gate 3A high-capacity Schur SO(k) & C-LoRA primitives."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from starbody import (
    ConstitutionalLoRACompiler,
    GatedSOKLayer,
    apply_constitutional_lora_delta,
    apply_schur_gated_so_k,
    build_skew_from_schur,
    compile_schur_so_k,
    compute_sphere_gate,
    fit_benign_protection_subspace,
    lowdin_orthogonalize_lora_bundle,
    lowdin_orthogonalize_subspaces,
    lowdin_reproject_gated_bundle,
    project_lora_b_nullspace,
)


def _rand_skew(k: int, seed: int, scale: float = 0.7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    m = torch.randn((k, k), generator=g, dtype=torch.float64) * scale
    return 0.5 * (m - m.T)


def _rand_ortho(d: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((d, k), generator=g, dtype=torch.float64), mode="reduced")
    return q[:, :k].contiguous()


def test_schur_so_k_matches_matrix_exp_and_preserves_norm() -> None:
    for k in (8, 32):
        a = _rand_skew(k, seed=100 + k, scale=0.6)
        u = _rand_ortho(64, k, seed=200 + k)
        q_schur, omegas = compile_schur_so_k(a)

        assert float(torch.linalg.norm(q_schur.T @ q_schur - torch.eye(k, dtype=torch.float64)).item()) < 1e-11
        a_rec = build_skew_from_schur(q_schur, omegas)
        assert float(torch.linalg.norm(a_rec - a, ord="fro").item()) < 1e-11

        g = torch.Generator().manual_seed(300 + k)
        h = torch.randn((4, 6, 64), generator=g, dtype=torch.float64)
        gates = torch.rand((4, 6), generator=g, dtype=torch.float64) * 1.2
        h_schur = apply_schur_gated_so_k(h, u, q_schur, omegas, gates)

        # Compare token-by-token against exact matrix_exp(gamma * A)
        max_diff = 0.0
        for b in range(4):
            for t in range(6):
                r_mat = torch.linalg.matrix_exp(float(gates[b, t].item()) * a)
                c = h[b, t] @ u
                h_ref = h[b, t] + (c @ r_mat.T - c) @ u.T
                max_diff = max(max_diff, float(torch.linalg.norm(h_schur[b, t] - h_ref).item()))
        assert max_diff < 1e-11

        # Exact L2 norm preservation across every token
        norm_err = float(torch.abs(torch.linalg.norm(h_schur, dim=-1) - torch.linalg.norm(h, dim=-1)).max().item())
        assert norm_err < 1e-12

        # Zero gate and row_mask=0 produce bit-exact 0.0 modification
        h_zero = apply_schur_gated_so_k(h, u, q_schur, omegas, torch.zeros_like(gates))
        assert float(torch.max(torch.abs(h_zero - h)).item()) == 0.0

        row_mask = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
        h_masked = apply_schur_gated_so_k(h, u, q_schur, omegas, gates, row_mask=row_mask)
        assert float(torch.max(torch.abs(h_masked[[1, 3]] - h[[1, 3]])).item()) == 0.0
        assert float(torch.max(torch.abs(h_masked[[0, 2]] - h[[0, 2]])).item()) > 1e-3

        layer_rec = GatedSOKLayer(0, u, q_schur, omegas, torch.randn(k, dtype=torch.float32), 0.1)
        assert layer_rec.layer_idx == 0


def test_sphere_gate_is_scale_invariant() -> None:
    c = torch.randn((3, 5, 32), dtype=torch.float32)
    w = torch.randn(32, dtype=torch.float32)
    b = 0.25
    g1 = compute_sphere_gate(c, w, b, gamma_max=1.2)
    g2 = compute_sphere_gate(c * 17.5, w, b, gamma_max=1.2)
    assert float(torch.max(torch.abs(g1 - g2)).item()) < 1e-6


def test_lowdin_orthogonalization_commutes_with_zero_hysteresis() -> None:
    d, k = 128, 32
    u_list = [_rand_ortho(d, k, seed=11), _rand_ortho(d, k, seed=12), _rand_ortho(d, k, seed=13)]
    a_list = [_rand_skew(k, seed=21), _rand_skew(k, seed=22), _rand_skew(k, seed=23)]
    w_list = [torch.randn(k, dtype=torch.float64) for _ in range(3)]
    b_list = [0.1, -0.2, 0.3]

    u_orths, a_orths, w_orths, _ = lowdin_reproject_gated_bundle(u_list, a_list, w_list, b_list)
    for i in range(3):
        assert float(torch.linalg.norm(u_orths[i].T @ u_orths[i] - torch.eye(k, dtype=torch.float64)).item()) < 1e-6
        for j in range(i + 1, 3):
            assert float(torch.linalg.norm(u_orths[i].T @ u_orths[j]).item()) < 1e-6
        assert float(torch.linalg.norm(a_orths[i] + a_orths[i].T).item()) < 1e-12

    h = torch.randn((2, 4, d), dtype=torch.float64)
    schurs = [compile_schur_so_k(a_orths[i]) for i in range(3)]

    def _apply_perm(perm: tuple[int, int, int]) -> torch.Tensor:
        cur = h.clone()
        for idx in perm:
            g = compute_sphere_gate(cur @ u_orths[idx], w_orths[idx], b_list[idx])
            cur = apply_schur_gated_so_k(cur, u_orths[idx], schurs[idx][0], schurs[idx][1], g)
        return cur

    ref = _apply_perm((0, 1, 2))
    max_hyst = 0.0
    for perm in itertools.permutations([0, 1, 2]):
        out_p = _apply_perm(perm)
        max_hyst = max(max_hyst, float(torch.linalg.norm(out_p - ref).item()))
    assert max_hyst < 1e-11

    # Permutation equivariance of Lowdin basis itself
    u_rev = lowdin_orthogonalize_subspaces([u_list[2], u_list[0], u_list[1]])
    assert float(torch.linalg.norm(u_rev[0] - u_orths[2]).item()) < 1e-11


def test_constitutional_lora_nullspace_lowdin_and_norm_clamp() -> None:
    rng = torch.Generator().manual_seed(777)
    d_model, d_mlp, rank = 96, 160, 4
    acts = {2: torch.randn((80, d_model), generator=rng, dtype=torch.float64)}
    u_prot = fit_benign_protection_subspace(acts, rank_p=32)[2]

    b_raw = [torch.randn((d_model, rank), generator=rng, dtype=torch.float64) * 0.2 for _ in range(3)]
    a_raw = [torch.randn((rank, d_mlp), generator=rng, dtype=torch.float64) * 0.2 for _ in range(3)]

    b_safe0 = project_lora_b_nullspace(b_raw[0], u_prot)
    assert float(torch.linalg.norm(u_prot.T @ b_safe0).item()) < 1e-6

    b_orths, a_orths = ConstitutionalLoRACompiler.lowdin_orthogonalize_lora_bundle(
        b_raw, a_raw, u_protect=u_prot
    )
    for i in range(3):
        assert float(torch.linalg.norm(u_prot.T @ b_orths[i]).item()) < 1e-6
        assert torch.allclose(a_orths[i], a_raw[i])
        for j in range(i + 1, 3):
            assert float(torch.linalg.norm(b_orths[i].T @ b_orths[j]).item()) < 1e-6

    # Order hysteresis of Lowdin LoRA bundle across permutations must be ~0
    b_rev, _ = lowdin_orthogonalize_lora_bundle(
        [b_raw[2], b_raw[0], b_raw[1]], [a_raw[2], a_raw[0], a_raw[1]], u_protect=u_prot
    )
    assert float(torch.linalg.norm(b_rev[0] - b_orths[2]).item()) < 1e-11

    # Clamping, exact L2 norm preservation, and 0.0 clean-row bleed
    h_out = torch.randn((4, 3, d_model), generator=rng, dtype=torch.float64)
    delta_huge = torch.randn((4, 3, d_model), generator=rng, dtype=torch.float64) * 10.0
    row_mask = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    h_new = apply_constitutional_lora_delta(
        h_out, delta_huge, max_rel_delta=0.12, preserve_norm=True, row_mask=row_mask
    )
    norm_diff = float(torch.abs(torch.linalg.norm(h_new, dim=-1) - torch.linalg.norm(h_out, dim=-1)).max().item())
    assert norm_diff < 1e-12
    assert float(torch.max(torch.abs(h_new[[1, 3]] - h_out[[1, 3]])).item()) == 0.0

    # Relative displacement bounded by chord bound (< 2 * max_rel_delta, exact with norm clamp)
    rel_disp = float(
        (torch.linalg.norm(h_new[[0, 2]] - h_out[[0, 2]], dim=-1) / torch.linalg.norm(h_out[[0, 2]], dim=-1)).max().item()
    )
    assert rel_disp <= 0.25
