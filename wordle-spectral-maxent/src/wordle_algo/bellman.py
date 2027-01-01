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
        gamma_renyi: float = 0.003,
    ):
        self.words = [w.strip().upper() for w in words]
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
        guess = guess.strip().upper()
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

        for raw_guess in candidates:
            guess = raw_guess.strip().upper()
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

    @staticmethod
    def parse_feedback_string(fb: str) -> int:
        """
        Converts a 5-character feedback string into a base-3 code.
        Accepts digits ('0', '1', '2') or letters ('B'/'X' = gray, 'Y' = yellow, 'G' = green).
        """
        mapping = {"0": 0, "B": 0, "X": 0, "1": 1, "Y": 1, "2": 2, "G": 2}
        cleaned = fb.strip().upper()
        if len(cleaned) != 5 or any(ch not in mapping for ch in cleaned):
            raise ValueError(
                f"Invalid feedback '{fb}'. Use 5 chars from 0/1/2 or B/Y/G (e.g. '00102' or 'BBYBG')."
            )
        vals = [mapping[ch] for ch in cleaned]
        return vals[0] * 81 + vals[1] * 27 + vals[2] * 9 + vals[3] * 3 + vals[4]

    def solve_turn_2(
        self,
        guess: str,
        feedback: str,
        posterior: np.ndarray,
        top_k: int = 5,
    ) -> Dict[str, object]:
        """
        Filters the posterior by the observed Turn-1 feedback pattern and ranks
        all valid Turn-2 guesses (including non-candidate splitter words) by
        Rényi-penalized expected remaining entropy and Turn-2/Turn-3 solve probability.
        """
        guess = guess.strip().upper()
        cleaned_fb = feedback.strip().upper()
        target_code = self.parse_feedback_string(cleaned_fb)
        codes = self._feedback_codes(guess)

        in_bucket = np.where((codes == target_code) & (posterior > 1e-12))[0]
        if len(in_bucket) == 0:
            return {
                "guess": guess,
                "feedback": cleaned_fb,
                "remaining_count": 0,
                "survivors": [],
                "recommended_turn_2": [],
            }

        p_sub = posterior[in_bucket]
        p_sub = p_sub / np.sum(p_sub)

        # Sort surviving answers by posterior probability
        order = np.argsort(p_sub)[::-1]
        survivors = [
            {"word": self.words[in_bucket[idx]], "prob": round(float(p_sub[idx]), 4)}
            for idx in order[:15]
        ]

        # If 1 or 2 words remain, the highest-posterior survivor is strictly optimal
        if len(in_bucket) <= 2:
            recs = [
                {
                    "next_guess": item["word"],
                    "p_solve_now": item["prob"],
                    "p_solve_3": 1.0,
                    "exp_remaining_h2": 0.0,
                    "score": item["prob"],
                }
                for item in survivors
            ]
            return {
                "guess": guess,
                "feedback": cleaned_fb,
                "remaining_count": int(len(in_bucket)),
                "survivors": survivors,
                "recommended_turn_2": recs,
            }

        # Evaluate every word in the lexicon as a potential Turn-2 splitter/solver
        in_bucket_set = set(in_bucket.tolist())
        scored_g2: List[Dict[str, float]] = []

        for g2_idx, g2 in enumerate(self.words):
            g2_codes = self._feedback_codes(g2)[in_bucket]
            p_solve_now = (
                float(p_sub[np.where(in_bucket == g2_idx)[0][0]])
                if g2_idx in in_bucket_set
                else 0.0
            )
            p_solve_3 = 0.0
            exp_h2 = 0.0

            for b in np.unique(g2_codes):
                mask = g2_codes == b
                p_b = float(np.sum(p_sub[mask]))
                if p_b <= 0.0:
                    continue
                if b == 242:
                    p_solve_3 += p_b
                    continue
                p_cond = p_sub[mask] / p_b
                p_solve_3 += p_b * float(np.max(p_cond))
                h2 = -math.log2(max(float(np.sum(p_cond ** 2)), 1e-12))
                exp_h2 += p_b * h2

            # Balance guaranteed Turn-2/Turn-3 solve probability against collision traps
            score = p_solve_3 - self.gamma_renyi * exp_h2
            scored_g2.append(
                {
                    "next_guess": g2,
                    "p_solve_now": round(p_solve_now, 4),
                    "p_solve_3": round(p_solve_3, 4),
                    "exp_remaining_h2": round(exp_h2, 4),
                    "score": round(score, 4),
                }
            )

        scored_g2.sort(key=lambda r: r["score"], reverse=True)
        return {
            "guess": guess,
            "feedback": cleaned_fb,
            "remaining_count": int(len(in_bucket)),
            "survivors": survivors,
            "recommended_turn_2": scored_g2[:top_k],
        }
