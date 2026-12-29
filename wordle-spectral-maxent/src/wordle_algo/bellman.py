from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
from scipy.special import logsumexp

from .maxent_fit import JointFitResult
from .spectral import SpectralGraphEngine


class LaplaceBellmanScorer:
    """Evaluates openers using Laplace posterior predictive draws and Renyi entropy."""

    def __init__(
        self,
        words: Sequence[str],
        spectrum: SpectralGraphEngine,
        gamma_renyi: float = 0.012,
    ):
        self.words = list(words)
        self.n = len(self.words)
        self.spectrum = spectrum
        self.gamma_renyi = gamma_renyi
        self._pattern_cache: Dict[str, np.ndarray] = {}

    def sample_posterior_predictive(
        self,
        fit: JointFitResult,
        E_hmm_next: np.ndarray,
        E_rec_next: np.ndarray,
        gamma_next: np.ndarray,
        n_samples: int = 64,
        seed: int = 42,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        draws = rng.multivariate_normal(fit.theta_hat, fit.covariance, size=n_samples)
        draws[:, :3] = np.clip(draws[:, :3], 0.0, 5.0)
        draws[:, 3:] = np.clip(draws[:, 3:], 0.05, 3.0)

        p_accum = np.zeros(self.n, dtype=np.float64)
        for b1, b2, b3, t0, t1 in draws:
            tau_next = gamma_next[0] * t0 + gamma_next[1] * t1
            E_spec, _ = self.spectrum.energy_and_grad_tau(tau_next)
            logits = -(b1 * E_hmm_next + b2 * E_spec + b3 * E_rec_next)
            p_accum += np.exp(logits - logsumexp(logits))

        return p_accum / n_samples

    def _feedback_codes(self, guess: str) -> np.ndarray:
        if guess in self._pattern_cache:
            return self._pattern_cache[guess]

        codes = np.zeros(self.n, dtype=np.int16)
        g_chars = list(guess)
        for idx, ans in enumerate(self.words):
            a_chars = list(ans)
            res = [0] * 5
            used = [False] * 5
            for i in range(5):
                if g_chars[i] == a_chars[i]:
                    res[i] = 2
                    used[i] = True
            for i in range(5):
                if res[i] == 0:
                    for j in range(5):
                        if not used[j] and g_chars[i] == a_chars[j]:
                            res[i] = 1
                            used[j] = True
                            break
            codes[idx] = (
                res[0] * 81 + res[1] * 27 + res[2] * 9 + res[3] * 3 + res[4]
            )

        self._pattern_cache[guess] = codes
        return codes

    def score_openers(
        self, candidates: Sequence[str], posterior: np.ndarray
    ) -> List[Dict[str, float]]:
        results: List[Dict[str, float]] = []
        active_idx = np.where(posterior > 1e-9)[0]
        p_active = posterior[active_idx]

        for guess in candidates:
            codes = self._feedback_codes(guess)[active_idx]
            p_solve_2 = 0.0
            exp_renyi = 0.0
            worst_bucket = 0

            for b in np.unique(codes):
                in_b = codes == b
                worst_bucket = max(worst_bucket, int(np.sum(in_b)))
                p_b = float(np.sum(p_active[in_b]))
                if p_b <= 0.0:
                    continue

                if b == 242:
                    p_solve_2 += p_b
                    continue

                p_cond = p_active[in_b] / p_b
                p_solve_2 += p_b * float(np.max(p_cond))
                h2 = -math.log2(max(float(np.sum(p_cond ** 2)), 1e-12))
                exp_renyi += p_b * h2

            results.append(
                {
                    "opener": guess,
                    "p_solve_2": p_solve_2,
                    "exp_renyi_h2": exp_renyi,
                    "worst_bucket": worst_bucket,
                    "v_robust": p_solve_2 - self.gamma_renyi * exp_renyi,
                }
            )

        results.sort(key=lambda r: r["v_robust"], reverse=True)
        return results
