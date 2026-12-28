"""Unit tests for token-level Fisher Gram-matrix NNLS merge & scoring."""

from __future__ import annotations

import numpy as np

from teutonic_m1.sync.fisher import nnls_qp, solve_fisher_merge


def test_nnls_kkt_optimality_random_spd() -> None:
    rng = np.random.default_rng(42)
    for m in (1, 2, 5, 12):
        for _ in range(10):
            X = rng.standard_normal((200, m))
            A = (X.T @ X) / 200.0 + 1e-3 * np.eye(m)
            b = rng.standard_normal(m)
            w = nnls_qp(A, b)
            grad = A @ w - b
            assert np.all(w >= -1e-12), f"negative w: {w}"
            assert np.all(grad >= -1e-9), f"KKT dual violation: {grad}"
            assert np.max(np.abs(w * grad)) < 1e-9, f"KKT complementarity violation: {w * grad}"


def test_fisher_single_candidate() -> None:
    v1 = np.array([0.1, 0.2, 0.05, 0.15], dtype=np.float64)
    res = solve_fisher_merge([v1])
    assert res.valid
    np.testing.assert_allclose(res.w_norm, [1.0], atol=1e-12)
    np.testing.assert_allclose(res.share, [1.0], atol=1e-12)


def test_fisher_sybil_invariance_exact_and_ridged() -> None:
    rng = np.random.default_rng(123)
    n_tok = 4096
    # Two distinct positive loss-drop directions (partially correlated)
    common = rng.normal(0.05, 0.2, size=n_tok)
    v1 = common + rng.normal(0.08, 0.3, size=n_tok)
    v2 = 0.3 * common + rng.normal(0.06, 0.25, size=n_tok)

    # 1. Near-zero ridge: exact machine-precision sybil invariance
    base = solve_fisher_merge([v1, v2], rel_ridge=1e-9)
    sybil = solve_fisher_merge([v1, v1.copy(), v2], rel_ridge=1e-9)
    assert base.valid and sybil.valid
    # Clones split miner 1's share 50/50
    np.testing.assert_allclose(sybil.share[0], sybil.share[1], atol=1e-10)
    # Total share of miner 1 and share of miner 2 are invariant
    np.testing.assert_allclose(sybil.share[0] + sybil.share[1], base.share[0], atol=1e-7)
    np.testing.assert_allclose(sybil.share[2], base.share[1], atol=1e-7)
    # Merged direction V @ w_norm is invariant (up to scalar)
    dir_base = np.stack([v1, v2], axis=1) @ base.w_norm
    dir_sybil = np.stack([v1, v1, v2], axis=1) @ sybil.w_norm
    cos_sim = float(np.dot(dir_base, dir_sybil) / (np.linalg.norm(dir_base) * np.linalg.norm(dir_sybil)))
    assert cos_sim > 1.0 - 1e-10, f"merged direction shifted: cos={cos_sim}"

    # 2. Production relative ridge 1e-3: clones split 50/50, miner 1 does not gain, miner 2 preserved
    base_r = solve_fisher_merge([v1, v2], rel_ridge=1e-3)
    sybil_r = solve_fisher_merge([v1, v1.copy(), v2], rel_ridge=1e-3)
    assert base_r.valid and sybil_r.valid
    np.testing.assert_allclose(sybil_r.share[0], sybil_r.share[1], atol=1e-10)
    assert abs((sybil_r.share[0] + sybil_r.share[1]) - base_r.share[0]) < 1e-3
    assert abs(sybil_r.share[2] - base_r.share[1]) < 1e-3
    dir_base_r = np.stack([v1, v2], axis=1) @ base_r.w_norm
    dir_sybil_r = np.stack([v1, v1, v2], axis=1) @ sybil_r.w_norm
    cos_sim_r = float(np.dot(dir_base_r, dir_sybil_r) / (np.linalg.norm(dir_base_r) * np.linalg.norm(dir_sybil_r)))
    assert cos_sim_r > 0.999999, f"ridged merged direction shifted: cos={cos_sim_r}"


if __name__ == "__main__":
    test_nnls_kkt_optimality_random_spd()
    test_fisher_single_candidate()
    test_fisher_sybil_invariance_exact_and_ridged()
    print("ALL FISHER MERGE TESTS PASSED")
