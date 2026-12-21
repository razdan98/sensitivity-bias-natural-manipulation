"""
Bootstrap (resampling without replacement) estimate of the Type I error rate (T1ER)
of sensitivity measures under a natural bias manipulation.

Input : the per-participant ROC file of one experiment (960 participants x 2 conditions)
        ../Data/Experiment 1 - Mixed/mixed_ROC_for_analysis.csv
        ../Data/Experiment 2 - Blocked/blocked_ROC_for_analysis.csv
Method: in each iteration the 960 participants are shuffled and split into non-overlapping
        groups of size n (n = 24, 48, 96, 192). Within each group, the Negative and Neutral
        conditions are compared with a paired t test (alpha = .05) for each measure.
        The T1ER of a measure is the proportion of significant groups, averaged over iterations.
Usage : python bootstrap_type1_error.py [--iterations 5000] [--seed 1]
Output: ../Results/bootstrap_T1ER_<experiment>.csv
Needs : numpy, pandas, scipy
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "Experiment 1 - Mixed": ROOT / "Data" / "Experiment 1 - Mixed" / "mixed_ROC_for_analysis.csv",
    "Experiment 2 - Blocked": ROOT / "Data" / "Experiment 2 - Blocked" / "blocked_ROC_for_analysis.csv",
}
MEASURES = {                       # column in ROC file -> label
    "hfa": "Pr (H - FA)",
    "d_prime": "d'",
    "a_p": "A'",
    "d_a": "d_a (separate slopes)",
    "d_a_mean_slope": "d_a (mean slope)",
    "d_a_const_slope": "d_a (slope = 0.8)",
    "d_a_dual_slope": "d_a (slope = 0.77 Neut / 0.83 Neg)",
}
SAMPLE_SIZES = [24, 48, 96, 192]
ALPHA = 0.05


def paired_differences(roc):
    """Return {measure: array of Neg - Neut differences, one per participant (same order)}."""
    wide = roc.pivot(index="participant_id", columns="condition", values=list(MEASURES))
    return {m: (wide[(m, "Neg")] - wide[(m, "Neut")]).to_numpy(float) for m in MEASURES}


def t1er(diffs, n, iterations, rng):
    N = len(diffs[next(iter(diffs))])
    assert N % n == 0, "group size must divide N"
    G = N // n
    rates = {m: 0.0 for m in diffs}
    tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
    for _ in range(iterations):
        perm = rng.permutation(N)
        for m, d in diffs.items():
            x = d[perm].reshape(G, n)
            t = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(n))
            rates[m] += np.mean(np.abs(t) > tcrit)
    return {m: r / iterations for m, r in rates.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    (ROOT / "Results").mkdir(exist_ok=True)
    for exp, path in FILES.items():
        roc = pd.read_csv(path)
        diffs = paired_differences(roc)
        rng = np.random.default_rng(args.seed)
        rows = []
        for n in SAMPLE_SIZES:
            r = t1er(diffs, n, args.iterations, rng)
            rows.append({"N": n, **{MEASURES[m]: round(v, 3) for m, v in r.items()}})
        out = pd.DataFrame(rows)
        fn = ROOT / "Results" / f"bootstrap_T1ER_{exp.split(' - ')[1].lower()}.csv"
        out.to_csv(fn, index=False)
        print(exp, "->", fn.name); print(out.to_string(index=False))


if __name__ == "__main__":
    main()
