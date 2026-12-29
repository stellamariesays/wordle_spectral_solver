from __future__ import annotations
from typing import Sequence, Tuple
import numpy as np
from scipy.linalg import eigh


class SpectralGraphEngine:
    """Computes truncated eigendecomposition of L_sym = I - D^{-1/2} A D^{-1/2}."""

    def __init__(self, words: Sequence[str], k_trunc: int = 300):
        self.words = list(words)
        self.n = len(self.words)
        self.k_trunc = min(k_trunc, self.n)
        self.U, self.eigvals, self.c_tilde = self._build_spectrum()

    def _build_spectrum(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.array([[ord(ch) for ch in w] for w in self.words], dtype=np.int16)
        pos_matches = (arr[:, None, :] == arr[None, :, :]).sum(axis=2)
        adj = ((pos_matches >= 3) & (pos_matches < 5)).astype(np.float64)

        deg = adj.sum(axis=1)
        deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
        L_sym = np.eye(self.n) - (deg_inv_sqrt[:, None] * adj) * deg_inv_sqrt[None, :]

        evals, evecs = eigh(L_sym, subset_by_index=[0, self.k_trunc - 1])
        evals = np.clip(evals, 0.0, 2.0)

        seed = np.sqrt(np.maximum(deg, 1.0))
        seed /= np.linalg.norm(seed)
        c_tilde = evecs.T @ seed
        return evecs, evals, c_tilde

    def energy_and_grad_tau(self, tau: float) -> Tuple[np.ndarray, np.ndarray]:
        """Returns E_spec(w_i; tau) and exact analytical derivative dE_spec / dtau."""
        exp_term = np.exp(-tau * self.eigvals)
        weighted_c = self.c_tilde * exp_term
        h = np.maximum(self.U @ weighted_c, 1e-12)
        dh_dtau = -(self.U @ (self.eigvals * weighted_c))

        E_spec = -np.log(h)
        dE_dtau = -dh_dtau / h
        return E_spec, dE_dtau
