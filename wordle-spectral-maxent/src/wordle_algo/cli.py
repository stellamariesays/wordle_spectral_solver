from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from .bellman import LaplaceBellmanScorer
from .maxent_fit import JointMaxEntOptimizer
from .spectral import SpectralGraphEngine


def load_lexicon(path: Optional[str]) -> List[str]:
    if path and Path(path).exists():
        words = [
            line.strip().upper()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if len(line.strip()) == 5 and line.strip().isalpha()
        ]
        if words:
            return sorted(set(words))
    return [
        "ROAST", "TRACE", "SLATE", "CRANE", "TARPS", "SLEET", "IMPLY",
        "COAST", "TOAST", "BOAST", "STARE", "STALE", "SNARE", "SHARE",
        "LIGHT", "NIGHT", "MIGHT", "SIGHT", "FIGHT", "RIGHT", "TIGHT",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Wordle Spectral-MaxEnt Solver v2.1")
    parser.add_argument("--lexicon", type=str, default=None, help="Path to 5-letter word list")
    parser.add_argument(
        "--openers",
        nargs="+",
        default=["ROAST", "TRACE", "SLATE", "TARPS", "LIGHT"],
        help="Candidate opening words to rank",
    )
    parser.add_argument("--samples", type=int, default=64, help="Laplace posterior draws")
    args = parser.parse_args()

    words = load_lexicon(args.lexicon)
    spec = SpectralGraphEngine(words, k_trunc=min(300, len(words)))
    opt = JointMaxEntOptimizer(spec)

    rng = np.random.default_rng(2020)
    T, N = 40, len(words)
    E_hmm = rng.normal(0.0, 0.5, size=(T, N))
    E_rec = rng.exponential(0.5, size=(T, N))
    gamma = np.column_stack([np.full(T, 0.65), np.full(T, 0.35)])
    targets = rng.integers(0, N, size=T)

    fit = opt.fit_with_laplace(E_hmm, E_rec, gamma, targets)
    scorer = LaplaceBellmanScorer(words, spec)
    p_next = scorer.sample_posterior_predictive(
        fit, E_hmm[-1], E_rec[-1], np.array([0.65, 0.35]), n_samples=args.samples
    )
    ranking = scorer.score_openers([w.upper() for w in args.openers], p_next)

    print(
        json.dumps(
            {
                "puzzle_anchor": "#2020 (post SLEET #2018, IMPLY #2019)",
                "converged": fit.converged,
                "iterations": fit.nit,
                "theta_hat": np.round(fit.theta_hat, 4).tolist(),
                "laplace_se": np.round(fit.std_errors, 4).tolist(),
                "ranking": ranking,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
