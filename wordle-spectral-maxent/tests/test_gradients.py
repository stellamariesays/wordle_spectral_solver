from __future__ import annotations

import numpy as np

from wordle_algo.bellman import LaplaceBellmanScorer
from wordle_algo.maxent_fit import JointMaxEntOptimizer
from wordle_algo.spectral import SpectralGraphEngine


SAMPLE_WORDS = [
    "ROAST", "TRACE", "SLATE", "CRANE", "TARPS", "SLEET", "IMPLY",
    "COAST", "TOAST", "BOAST", "STARE", "STALE", "SNARE", "SHARE",
    "LIGHT", "NIGHT", "MIGHT", "SIGHT", "FIGHT", "RIGHT", "TIGHT",
]


def test_analytical_spectral_gradient_matches_finite_difference() -> None:
    spec = SpectralGraphEngine(SAMPLE_WORDS, k_trunc=15)
    tau = 0.65
    eps = 1e-6

    _, grad_analytic = spec.energy_and_grad_tau(tau)
    e_plus, _ = spec.energy_and_grad_tau(tau + eps)
    e_minus, _ = spec.energy_and_grad_tau(tau - eps)
    grad_fd = (e_plus - e_minus) / (2.0 * eps)

    np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-6, atol=1e-8)


def test_joint_nll_gradient_matches_finite_difference() -> None:
    spec = SpectralGraphEngine(SAMPLE_WORDS, k_trunc=15)
    opt = JointMaxEntOptimizer(spec)

    rng = np.random.default_rng(123)
    T, N = 12, len(SAMPLE_WORDS)
    E_hmm = rng.normal(0.0, 0.4, size=(T, N))
    E_rec = rng.exponential(0.5, size=(T, N))
    gamma = np.column_stack([np.full(T, 0.6), np.full(T, 0.4)])
    targets = rng.integers(0, N, size=T)

    theta = np.array([1.1, 1.3, 0.9, 1.05, 0.42], dtype=np.float64)
    _, grad_analytic = opt.nll_and_grad(theta, E_hmm, E_rec, gamma, targets)

    eps = 1e-6
    grad_fd = np.zeros_like(theta)
    for j in range(len(theta)):
        step = np.zeros_like(theta)
        step[j] = eps
        f_plus, _ = opt.nll_and_grad(theta + step, E_hmm, E_rec, gamma, targets)
        f_minus, _ = opt.nll_and_grad(theta - step, E_hmm, E_rec, gamma, targets)
        grad_fd[j] = (f_plus - f_minus) / (2.0 * eps)

    np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-6, atol=1e-7)


def test_bellman_ace_code_and_scoring() -> None:
    spec = SpectralGraphEngine(SAMPLE_WORDS, k_trunc=15)
    scorer = LaplaceBellmanScorer(SAMPLE_WORDS, spec)

    codes = scorer._feedback_codes("ROAST")
    roast_idx = SAMPLE_WORDS.index("ROAST")
    assert codes[roast_idx] == 242  # 2*81 + 2*27 + 2*9 + 2*3 + 2

    posterior = np.full(len(SAMPLE_WORDS), 1.0 / len(SAMPLE_WORDS))
    ranking = scorer.score_openers(["ROAST", "LIGHT"], posterior)
    assert len(ranking) == 2
    assert ranking[0]["v_robust"] >= ranking[1]["v_robust"]
