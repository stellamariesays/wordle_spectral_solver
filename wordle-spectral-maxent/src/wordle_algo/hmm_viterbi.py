from __future__ import annotations
from typing import Optional
import numpy as np
from scipy.special import logsumexp


class EditorialHMMDecoder:
    """
    Infers daily regime posteriors gamma_{t, z} = P(Z_t = z | H_{1:T})
    where Z_t = 0 is baseline selection and Z_t = 1 is curated streak mode.
    """

    def __init__(self, trans_mat: Optional[np.ndarray] = None):
        self.A = (
            trans_mat
            if trans_mat is not None
            else np.array([[0.82, 0.18], [0.35, 0.65]], dtype=np.float64)
        )
        self.pi = np.array([0.75, 0.25], dtype=np.float64)

    def decode_posteriors(self, log_emit: np.ndarray) -> np.ndarray:
        """Forward-backward smoothing over (T, 2) log-emission matrix."""
        T = log_emit.shape[0]
        log_A = np.log(self.A)
        log_alpha = np.zeros((T, 2), dtype=np.float64)
        log_beta = np.zeros((T, 2), dtype=np.float64)

        log_alpha[0] = np.log(self.pi) + log_emit[0]
        for t in range(1, T):
            for j in range(2):
                log_alpha[t, j] = log_emit[t, j] + logsumexp(log_alpha[t - 1] + log_A[:, j])

        for t in range(T - 2, -1, -1):
            for i in range(2):
                log_beta[t, i] = logsumexp(log_A[i, :] + log_emit[t + 1] + log_beta[t + 1])

        log_gamma = log_alpha + log_beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        return np.exp(log_gamma)
