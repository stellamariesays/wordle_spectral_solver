# Wordle Spectral-MaxEnt Solver (`v2.1`)

Probabilistic Wordle modeling pipeline unifying algebraic PRNG state recovery, Hidden Markov editorial regime decoding, normalized graph Laplacian ($L_{\text{sym}}$) heat-kernel diffusion, and Laplace-averaged Bellman look-ahead.

## Modules

- `src/wordle_algo/prng_z3.py`: Xorshift128+ Z3 state recovery and gap imputation.
- `src/wordle_algo/hmm_viterbi.py`: Two-state forward-backward HMM editorial regime decoder ($Z_t \in \{0, 1\}$).
- `src/wordle_algo/spectral.py`: Truncated $L_{\text{sym}}$ eigendecomposition and exact analytical $\partial E_{\text{spec}} / \partial \tau$ gradients.
- `src/wordle_algo/maxent_fit.py`: Box-constrained `L-BFGS-B` joint parameter optimizer and observed Fisher Information Laplace covariance ($\Sigma = H^{-1}$).
- `src/wordle_algo/bellman.py`: Laplace-marginalized 2-step Bellman EV scorer with Rényi collision-entropy trap penalty.
- `src/wordle_algo/cli.py`: Command-line runner for ranking candidate openers.

## Setup & Verification

    pip install -e .
    pytest
    wordle-solve --openers ROAST TRACE SLATE TARPS LIGHT
