from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .spectral import SpectralGraphEngine


@dataclass
class JointFitResult:
    theta_hat: np.ndarray          # [beta1, beta2, beta3, tau0, tau1]
    std_errors: np.ndarray         # sqrt(diag(Sigma))
    covariance: np.ndarray         # Sigma = inv(Hessian)
    hessian_eigvals: np.ndarray    # Curvature diagnostics
    nll: float
    converged: bool
    nit: int


class JointMaxEntOptimizer:
    """Fits theta = [beta1, beta2, beta3, tau0, tau1] via L-BFGS-B + Laplace Hessian."""

    BOUNDS = [
        (0.0, 5.0),    # beta1: HMM editorial energy weight
        (0.0, 5.0),    # beta2: Spectral hub energy weight
        (0.0, 5.0),    # beta3: Recency decay weight
        (0.05, 3.0),   # tau0: Baseline diffusion radius (Z_t = 0)
        (0.05, 3.0),   # tau1: Editorial streak diffusion radius (Z_t = 1)
    ]

    THETA_PRIOR = np.array([0.8, 0.5, 1.0, 0.8, 0.35], dtype=np.float64)
    PRIOR_PREC = np.array([0.05, 0.05, 0.05, 0.5, 0.5], dtype=np.float64)

    def __init__(self, spectrum: SpectralGraphEngine):
        self.spectrum = spectrum

    def nll_and_grad(
        self,
        theta: np.ndarray,
        E_hmm: np.ndarray,
        E_rec: np.ndarray,
        gamma: np.ndarray,
        target_idx: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        beta1, beta2, beta3, tau0, tau1 = theta
        T = E_hmm.shape[0]
        total_nll = 0.0
        grad = np.zeros(5, dtype=np.float64)

        for t in range(T):
            g0, g1 = gamma[t, 0], gamma[t, 1]
            tau_t = g0 * tau0 + g1 * tau1
            E_spec, dE_dtau = self.spectrum.energy_and_grad_tau(tau_t)

            logits = -(beta1 * E_hmm[t] + beta2 * E_spec + beta3 * E_rec[t])
            log_p = logits - logsumexp(logits)
            p = np.exp(log_p)

            w_star = target_idx[t]
            total_nll -= log_p[w_star]

            diff = -p
            diff[w_star] += 1.0

            grad[0] += np.dot(diff, E_hmm[t])
            grad[1] += np.dot(diff, E_spec)
            grad[2] += np.dot(diff, E_rec[t])

            dL_dtau_t = beta2 * np.dot(diff, dE_dtau)
            grad[3] += g0 * dL_dtau_t
            grad[4] += g1 * dL_dtau_t

        delta = theta - self.THETA_PRIOR
        total_nll += 0.5 * float(np.sum(self.PRIOR_PREC * (delta ** 2)))
        grad += self.PRIOR_PREC * delta
        return float(total_nll), grad

    def fit_with_laplace(
        self,
        E_hmm: np.ndarray,
        E_rec: np.ndarray,
        gamma: np.ndarray,
        target_idx: np.ndarray,
        theta_init: Optional[np.ndarray] = None,
    ) -> JointFitResult:
        if theta_init is None:
            theta_init = self.THETA_PRIOR.copy()

        res = minimize(
            fun=self.nll_and_grad,
            x0=theta_init,
            args=(E_hmm, E_rec, gamma, target_idx),
            method="L-BFGS-B",
            jac=True,
            bounds=self.BOUNDS,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200},
        )

        theta_hat = res.x
        hess = self._compute_hessian(theta_hat, E_hmm, E_rec, gamma, target_idx)
        eigvals = np.linalg.eigvalsh(hess)
        hess_pd = hess + np.eye(5) * max(0.0, 1e-6 - np.min(eigvals))
        cov = np.linalg.inv(hess_pd)
        std_errors = np.sqrt(np.diag(cov))

        return JointFitResult(
            theta_hat=theta_hat,
            std_errors=std_errors,
            covariance=cov,
            hessian_eigvals=eigvals,
            nll=float(res.fun),
            converged=bool(res.success),
            nit=int(res.nit),
        )

    def _compute_hessian(
        self,
        theta: np.ndarray,
        E_hmm: np.ndarray,
        E_rec: np.ndarray,
        gamma: np.ndarray,
        target_idx: np.ndarray,
        eps: float = 1e-5,
    ) -> np.ndarray:
        d = len(theta)
        lows = np.array([b[0] for b in self.BOUNDS], dtype=np.float64)
        highs = np.array([b[1] for b in self.BOUNDS], dtype=np.float64)
        H = np.zeros((d, d), dtype=np.float64)

        for j in range(d):
            theta_plus = theta.copy()
            theta_minus = theta.copy()
            theta_plus[j] = min(highs[j], theta[j] + eps)
            theta_minus[j] = max(lows[j], theta[j] - eps)
            width = theta_plus[j] - theta_minus[j]
            if width <= 0.0:
                continue
            _, g_plus = self.nll_and_grad(theta_plus, E_hmm, E_rec, gamma, target_idx)
            _, g_minus = self.nll_and_grad(theta_minus, E_hmm, E_rec, gamma, target_idx)
            H[:, j] = (g_plus - g_minus) / width

        return 0.5 * (H + H.T)
