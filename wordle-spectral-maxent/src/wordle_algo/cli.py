from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .bellman import LaplaceBellmanScorer
from .hmm_viterbi import EditorialHMMDecoder
from .maxent_fit import JointMaxEntOptimizer
from .spectral import SpectralGraphEngine

NYT_HOST = "www." + "nytimes" + ".com"
NYT_API_TEMPLATE = f"https://{NYT_HOST}/svc/wordle/v2/{{date_str}}.json"

def load_lexicon(path: Optional[str]) -> List[str]:
    """Loads 5-letter words from local lexicon.txt or falls back to seed vocabulary."""
    target = Path(path) if path else Path("data/lexicon.txt")
    if target.exists():
        words = [
            line.strip().upper()
            for line in target.read_text(encoding="utf-8").splitlines()
            if len(line.strip()) == 5 and line.strip().isalpha()
        ]
        if len(words) > 20:
            return sorted(set(words))

    return [
        "ROAST", "TRACE", "SLATE", "CRANE", "TARPS", "SLEET", "IMPLY",
        "COAST", "TOAST", "BOAST", "STARE", "STALE", "SNARE", "SHARE",
        "LIGHT", "NIGHT", "MIGHT", "SIGHT", "FIGHT", "RIGHT", "TIGHT",
        "ABOUT", "STUNT", "CHESS", "GLASS", "AUDIO", "ADIEU", "ARISE",
    ]

def fetch_nyt_puzzle(target_date: date) -> Optional[Dict[str, Any]]:
    """Fetches a single day's official NYT Wordle metadata JSON."""
    url = NYT_API_TEMPLATE.format(date_str=target_date.isoformat())
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "wordle-spectral-maxent/2.1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
            solution = str(payload.get("solution", "")).strip().upper()
            puzzle_id = payload.get("days_since_launch")
            if len(solution) == 5 and solution.isalpha() and puzzle_id is not None:
                return {
                    "puzzle": int(puzzle_id),
                    "date": target_date.isoformat(),
                    "answer": solution,
                }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError):
        return None
    return None

def sync_history(
    history_path: Path, end_date: date, lookback_days: int = 90
) -> Dict[str, Any]:
    """Loads history.json and backfills any missing NYT answers over the trailing 90 days."""
    if history_path.exists():
        state = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        state = {
            "last_updated": "2026-12-28",
            "target_puzzle": 2020,
            "locked_opener": "ROAST",
            "recent_anchors": [],
            "fitted_params": {},
        }

    anchors: List[Dict[str, Any]] = state.get("recent_anchors", [])
    seen_dates = {entry["date"] for entry in anchors if "date" in entry}

    start_date = end_date - timedelta(days=lookback_days)
    cur = start_date
    while cur <= end_date:
        iso = cur.isoformat()
        if iso not in seen_dates:
            fetched = fetch_nyt_puzzle(cur)
            if fetched is not None:
                anchors.append(fetched)
                seen_dates.add(iso)
        cur += timedelta(days=1)

    anchors.sort(key=lambda x: x["puzzle"])
    state["recent_anchors"] = anchors[-120:]
    if anchors:
        latest = anchors[-1]
        state["last_updated"] = latest["date"]
        state["target_puzzle"] = int(latest["puzzle"]) + 1
    return state

def build_feature_matrices(
    words: List[str], anchors: List[Dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Constructs (E_hmm, E_rec, gamma, target_idx) from real NYT answer history."""
    word_to_idx = {w: i for i, w in enumerate(words)}
    valid = [a for a in anchors if a["answer"] in word_to_idx]

    if len(valid) < 5:
        rng = np.random.default_rng(2020)
        T, N = 30, len(words)
        return (
            rng.normal(0.0, 0.4, size=(T, N)),
            rng.exponential(0.5, size=(T, N)),
            np.column_stack([np.full(T, 0.65), np.full(T, 0.35)]),
            rng.integers(0, N, size=T),
        )

    T, N = len(valid), len(words)
    E_hmm = np.zeros((T, N), dtype=np.float64)
    E_rec = np.zeros((T, N), dtype=np.float64)
    target_idx = np.array([word_to_idx[a["answer"]] for a in valid], dtype=np.int64)
    log_emit = np.zeros((T, 2), dtype=np.float64)

    word_vowels = [set(ch for ch in w if ch in "AEIOUY") for w in words]

    for t in range(T):
        for past_t in range(max(0, t - 90), t):
            dt = t - past_t
            E_rec[t, target_idx[past_t]] += 4.0 * np.exp(-dt / 30.0)

        if t > 0:
            prev_word = valid[t - 1]["answer"]
            prev_vowels = set(ch for ch in prev_word if ch in "AEIOUY")
            for i in range(N):
                overlap = len(word_vowels[i] & prev_vowels)
                E_hmm[t, i] = 0.65 * overlap

            cur_vowels = set(ch for ch in valid[t]["answer"] if ch in "AEIOUY")
            rotated = len(cur_vowels & prev_vowels) == 0
            log_emit[t] = [-0.4, -1.1] if rotated else [-1.0, -0.45]
        else:
            log_emit[t] = [-0.5, -0.9]

    decoder = EditorialHMMDecoder()
    gamma = decoder.decode_posteriors(log_emit)
    return E_hmm, E_rec, gamma, target_idx

def main() -> None:
    parser = argparse.ArgumentParser(description="Wordle Spectral-MaxEnt Solver v2.1")
    parser.add_argument(
        "--lexicon",
        type=str,
        default="data/lexicon.txt",
        help="Path to 5-letter word list",
    )
    parser.add_argument(
        "--history",
        type=str,
        default="data/history.json",
        help="Path to rolling history.json state file",
    )
    parser.add_argument(
        "--openers",
        nargs="+",
        default=["ROAST", "TRACE", "SLATE", "TARPS", "LIGHT"],
        help="Candidate opening words to rank",
    )
    parser.add_argument(
        "--guess",
        type=str,
        default=None,
        help="Turn-1 guess played (defaults to locked_opener, e.g. ROAST)",
    )
    parser.add_argument(
        "--feedback",
        type=str,
        default=None,
        help="5-tile Turn-1 feedback using 0/1/2 or B/Y/G (e.g. '00102' or 'BBYBG')",
    )
    parser.add_argument("--samples", type=int, default=64, help="Laplace posterior draws")
    parser.add_argument("--no-fetch", action="store_true", help="Skip live NYT API sync")
    args = parser.parse_args()

    history_path = Path(args.history)
    if (args.no_fetch or args.feedback) and history_path.exists():
        state = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        state = sync_history(history_path, date.today(), lookback_days=90)

    words = load_lexicon(args.lexicon)
    for entry in state.get("recent_anchors", []):
        ans = entry.get("answer", "").upper()
        if len(ans) == 5 and ans.isalpha() and ans not in words:
            words.append(ans)
    words = sorted(set(words))

    spec = SpectralGraphEngine(words, k_trunc=min(300, len(words)))
    opt = JointMaxEntOptimizer(spec)

    E_hmm, E_rec, gamma, target_idx = build_feature_matrices(
        words, state.get("recent_anchors", [])
    )
    fit = opt.fit_with_laplace(E_hmm, E_rec, gamma, target_idx)

    scorer = LaplaceBellmanScorer(words, spec)
    p_next = scorer.sample_posterior_predictive(
        fit, E_hmm[-1], E_rec[-1], gamma[-1], n_samples=args.samples
    )

# Interactive Turn-2 Lookup Mode
    if args.feedback:
        turn1_guess = (args.guess or state.get("locked_opener") or "TRACE").strip().upper()
        turn2_result = scorer.solve_turn_2(turn1_guess, args.feedback, p_next, top_k=5)
        print(
            json.dumps(
                {
                    "target_puzzle": state.get("target_puzzle"),
                    "turn_2_analysis": turn2_result,
                },
                indent=2,
            )
        )
        return

    # Standard Daily Opener Ranking & History Sync Mode
    ranking = scorer.score_openers([w.strip().upper() for w in args.openers], p_next)

    if ranking:
        state["locked_opener"] = ranking[0]["opener"]
    state["lexicon_size"] = len(words)
    state["fitted_params"] = {
        "beta_1_hmm": round(float(fit.theta_hat[0]), 4),
        "beta_2_spec": round(float(fit.theta_hat[1]), 4),
        "beta_3_recency": round(float(fit.theta_hat[2]), 4),
        "tau_0_baseline": round(float(fit.theta_hat[3]), 4),
        "tau_1_streak": round(float(fit.theta_hat[4]), 4),
        "gamma_renyi": scorer.gamma_renyi,
        "laplace_se": np.round(fit.std_errors, 4).tolist(),
    }
    state["latest_ranking"] = ranking

    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "target_puzzle": state.get("target_puzzle"),
                "last_updated": state.get("last_updated"),
                "anchors_loaded": len(state.get("recent_anchors", [])),
                "lexicon_size": len(words),
                "locked_opener": state.get("locked_opener"),
                "converged": fit.converged,
                "fitted_params": state["fitted_params"],
                "ranking": ranking,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
