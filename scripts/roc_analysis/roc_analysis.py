# =============================================================================
# ROC analysis: from trial-level data to per-participant ROC points and measures
# =============================================================================
# OSF NOTE: this is a cleaned version of the lab script "1_Main_Analysis_ROC_and_T1ER.py".
# The formulas are unchanged. Edits relative to the lab version:
#  1. Paths are relative to this repository. The lab version read private raw files.
#  2. The identifier column is `participant_id` (anonymized; the lab version used the
#     recruitment-platform ID).
#  3. The participant-exclusion step (catch trials: finishing the study, writing words,
#     non-word test) is NOT included. The analysis runs on the 960 retained participants
#     of each experiment, listed in the shared ROC file (`*_ROC_for_analysis.csv`).
#     The exclusion rules are reported in the manuscript.
#  4. The slope is the least-squares line of zHR on zFAR, computed with numpy.polyfit
#     (identical to the scikit-learn LinearRegression used in the lab version).
#  5. The g' measure was removed, and the bootstrap and plotting sections were left out
#     (the bootstrap is in ../bootstrap_type1_error.py).
#  6. Experiment 2 (blocked): three participants have two runs under one ID.
#     Only the first run is kept (first occurrence of each trial_index).
#
# Usage:   python roc_analysis.py [mixed|blocked]      (default: both)
# Output:  Results/recomputed_<experiment>_ROC.csv and a comparison with the shared ROC file.
# Note:    the Mann-Whitney AUC (auc_mw_*) adds random noise to break ties, so it is
#          not exactly reproducible. All other columns are deterministic.
# =============================================================================
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy as sp
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {
    "mixed": ROOT / "Data" / "Experiment 1 - Mixed",
    "blocked": ROOT / "Data" / "Experiment 2 - Blocked",
}
measured_responses = [2, 3, 4, 5, 6]


# -----------------------------------------------------------------------------
# Measures
# -----------------------------------------------------------------------------
def get_hits_and_fa_rates_with_correction(hits, misses, fa, cr, loglinear_corr=False, macmillan_corr=False):
    hits_rate = hits / (hits + misses)
    fa_rate = fa / (fa + cr)
    if loglinear_corr:
        if hits_rate == 0 or fa_rate == 0 or hits_rate == 1 or fa_rate == 1:
            hits_rate = (hits + 0.5) / (hits + misses + 1)
            fa_rate = (fa + 0.5) / (fa + cr + 1)
    if macmillan_corr:
        if hits_rate == 1:
            hits_rate = 1 - (1 / (hits + misses))
        if fa_rate == 0:
            fa_rate = 1 / (fa + cr)
    return hits_rate, fa_rate


def d_prime(hits_rate, fa_rate):
    z_hits = np.round(sp.stats.norm.ppf(hits_rate), 5)
    z_fa = np.round(sp.stats.norm.ppf(fa_rate), 5)
    d_prime = np.round(z_hits - z_fa, 5)
    criterion = - (z_hits + z_fa) / 2
    return d_prime, z_hits, z_fa, criterion


def d_a(hits_rate, fa_rate, slope=0.8):
    """d_a and the adjusted criterion c_a of the unequal-variance model, given the zROC slope."""
    if slope == "cant calc slope":
        return "cant calc slope"
    mekadem = np.sqrt(2 / (1 + (slope ** 2)))
    d_p = d_prime(hits_rate, fa_rate)
    zH = d_p[1]
    zF = d_p[2]
    ca = - ((2 ** 0.5) * slope * (zH + zF)) / (((1 + (slope ** 2)) ** 0.5) * (1 + slope))
    da = mekadem * (zH - (slope * zF))
    return da, ca


def get_hfa(hits_rate, fa_rate):
    return hits_rate - fa_rate


def get_a_prime(hits_rate, fa_rate):
    if fa_rate == 1 or hits_rate == 0:
        return None
    return (0.5 + (((hits_rate - fa_rate) * (1 + hits_rate - fa_rate)) / ((4 * hits_rate) * (1 - fa_rate))))


def get_slope_from_zroc(roc_points, minimun_points=3, extended_roc=True):
    """Least-squares slope of zHR on zFAR, or "cant calc slope" if there are too few points
    or no variability. Each point is (HR, FAR, zHR, zFAR)."""
    offset = 2 if extended_roc else 0
    z_hits_idx = 0 + offset
    z_fa_idx = 1 + offset
    xy_set = {(pt[z_fa_idx], pt[z_hits_idx]) for pt in roc_points}
    valid_xy = [(x, y) for x, y in xy_set
                if not (np.isnan(x) or np.isnan(y) or np.isinf(x) or np.isinf(y))]
    if len(valid_xy) < minimun_points:
        return "cant calc slope"
    x_vals, y_vals = zip(*valid_xy)
    if np.allclose(max(x_vals) - min(x_vals), 0) or np.allclose(max(y_vals) - min(y_vals), 0):
        return "cant calc slope"
    return float(np.polyfit(np.array(x_vals, float), np.array(y_vals, float), 1)[0])


def hits_and_fa_from_subject_responses(df, targets_type, lures_type, curr_response_threshold):
    targets = df[df['stimulus_type'] == targets_type]
    lures = df[df['stimulus_type'] == lures_type]
    group_size = len(targets)
    hits = sum(targets['response'].astype('int') >= curr_response_threshold)
    fa = sum(lures['response'].astype('int') >= curr_response_threshold)
    misses = group_size - hits
    cr = group_size - fa
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hits_rate, fa_rate = get_hits_and_fa_rates_with_correction(hits, misses, fa, cr)
        _, z_hr, z_far, _ = d_prime(hits_rate, fa_rate)
        return hits_rate, fa_rate, z_hr, z_far


def expand_ranks(rank_dict):
    result = []
    for key in sorted(rank_dict, key=lambda x: int(x)):
        result.extend([int(key)] * rank_dict[key])
    return np.array(result)


def compute_auc_manual(hit_ranks, fas_ranks):
    """AUC by pairwise comparison; ties count as 0.5."""
    count = 0.0
    for xi in hit_ranks:
        for yi in fas_ranks:
            if xi > yi:
                count += 1
            elif xi == yi:
                count += 0.5
    return count / (len(hit_ranks) * len(fas_ranks))


def compute_auc_corrected_mw(hit_ranks, fas_ranks, epsilon=1e-6):
    """AUC from the Mann-Whitney statistic after adding noise to break ties."""
    x = hit_ranks + np.random.uniform(-epsilon, epsilon, size=hit_ranks.shape)
    y = fas_ranks + np.random.uniform(-epsilon, epsilon, size=fas_ranks.shape)
    stat, _ = mannwhitneyu(x, y, alternative='greater')
    return stat / (len(x) * len(y))


# -----------------------------------------------------------------------------
# Per participant
# -----------------------------------------------------------------------------
def first_run_only(sub_df):
    """Keep the first occurrence of each trial_index (three Experiment 2 participants have two runs)."""
    return sub_df.drop_duplicates(subset="trial_index", keep="first")


def response_counts_by_condition(sub_df):
    """Counts of responses 1-6 per stimulus type, and the proportion of 'old' (>= 4) responses."""
    by_cond = {}
    old_by_cond = {}
    for condition in {x for x in sub_df.stimulus_type if str(x) != 'nan'}:
        cond_df = sub_df[sub_df['stimulus_type'] == condition]
        counter = Counter(cond_df[~cond_df['response'].isna()]['response'].astype(int).astype(str))
        counter = {k: v for k, v in counter.items() if k in ['1', '2', '3', '4', '5', '6']}
        by_cond[condition] = counter
        old_by_cond[condition] = sum(c for r, c in counter.items() if int(r) >= 4)
    neut_trials = sub_df[sub_df['stimulus_type'].isin(['Old_Neut', 'New_Neut'])]
    neg_trials = sub_df[sub_df['stimulus_type'].isin(['Old_Neg', 'New_Neg'])]
    p_old = {
        'Neut': (old_by_cond.get('Old_Neut', 0) + old_by_cond.get('New_Neut', 0)) / (len(neut_trials) or 1),
        'Neg': (old_by_cond.get('Old_Neg', 0) + old_by_cond.get('New_Neg', 0)) / (len(neg_trials) or 1),
    }
    return by_cond, p_old


def participant_measures(sub_df):
    """ROC points and all measures for one participant, in both conditions."""
    by_cond, p_old = response_counts_by_condition(sub_df)
    out = {}
    hr4 = {}
    auc_inputs = {
        'old_neg': by_cond.get('Old_Neg', {}), 'new_neg': by_cond.get('New_Neg', {}),
        'old_neut': by_cond.get('Old_Neut', {}), 'new_neut': by_cond.get('New_Neut', {}),
    }
    auc_manual_neg = compute_auc_manual(expand_ranks(auc_inputs['old_neg']), expand_ranks(auc_inputs['new_neg']))
    auc_manual_neut = compute_auc_manual(expand_ranks(auc_inputs['old_neut']), expand_ranks(auc_inputs['new_neut']))
    auc_mw_neg = compute_auc_corrected_mw(expand_ranks(auc_inputs['old_neg']), expand_ranks(auc_inputs['new_neg']))
    auc_mw_neut = compute_auc_corrected_mw(expand_ranks(auc_inputs['old_neut']), expand_ranks(auc_inputs['new_neut']))
    for condition in ['Neut', 'Neg']:
        roc = {k: hits_and_fa_from_subject_responses(sub_df, 'Old_' + condition, 'New_' + condition, k)
               for k in measured_responses}
        at_chance = ((roc[4][0] - roc[4][1]) <= 0)
        slope = get_slope_from_zroc(roc.values())
        da_sub = d_a(roc[4][0], roc[4][1], slope)
        da_const = d_a(roc[4][0], roc[4][1], slope=0.8)
        da_dual = d_a(roc[4][0], roc[4][1], slope=0.77 if condition == 'Neut' else 0.83)
        d_p, _, _, crit = d_prime(roc[4][0], roc[4][1])
        hr4[condition] = (roc[4][0], roc[4][1])
        out[condition] = {
            'roc': roc, 'slope': slope,
            'd_a': da_sub if slope == "cant calc slope" else da_sub[0],
            'c_a': da_sub if slope == "cant calc slope" else da_sub[1],
            'd_a_const_slope': da_const[0], 'd_a_dual_slope': da_dual[0],
            'at_chance': at_chance, 'd_prime': d_p, 'criterion': crit,
            'hfa': get_hfa(roc[4][0], roc[4][1]), 'a_p': get_a_prime(roc[4][0], roc[4][1]),
            'p_old_Neg': p_old['Neg'], 'p_old_Neut': p_old['Neut'],
            'auc_manual_neg': auc_manual_neg, 'auc_manual_neut': auc_manual_neut,
            'auc_mw_neg': auc_mw_neg, 'auc_mw_neut': auc_mw_neut,
        }
    if out['Neg']['slope'] != 'cant calc slope' and out['Neut']['slope'] != 'cant calc slope':
        out['mean_d_a'] = np.mean([out['Neg']['d_a'], out['Neut']['d_a']])
        out['diff_d_a'] = out['Neut']['d_a'] - out['Neg']['d_a']
        out['diff_c_a'] = out['Neut']['c_a'] - out['Neg']['c_a']
        mean_slope = np.mean([out['Neg']['slope'], out['Neut']['slope']])
        out['Neut']['d_a_mean_slope'] = d_a(*hr4['Neut'], slope=mean_slope)[0]
        out['Neg']['d_a_mean_slope'] = d_a(*hr4['Neg'], slope=mean_slope)[0]
    return out


def to_rows(pid, m):
    rows = []
    for cond in ['Neg', 'Neut']:
        c = m[cond]
        row = {
            'participant_id': pid, 'condition': cond,
            'slope': c['slope'], 'd_a': c['d_a'], 'd_a_const_slope': c['d_a_const_slope'],
            'd_a_dual_slope': c['d_a_dual_slope'], 'd_a_mean_slope': c.get('d_a_mean_slope', ''),
            'at_chance': c['at_chance'], 'd_prime': c['d_prime'], 'criterion': c['criterion'],
            'c_a': c['c_a'], 'hfa': c['hfa'], 'a_p': c['a_p'],
            'p_old_Neg': c['p_old_Neg'], 'p_old_Neut': c['p_old_Neut'],
            'auc_manual_neg': c['auc_manual_neg'], 'auc_manual_neut': c['auc_manual_neut'],
            'auc_mw_neg': c['auc_mw_neg'], 'auc_mw_neut': c['auc_mw_neut'],
            'mean_d_a': m.get('mean_d_a', ''), 'diff_d_a': m.get('diff_d_a', ''), 'diff_c_a': m.get('diff_c_a', ''),
        }
        for k in measured_responses:
            hr, far, zhr, zfar = c['roc'][k]
            row.update({f'hr_{k}': hr, f'far_{k}': far, f'zhr_{k}': zhr, f'zfar_{k}': zfar})
        rows.append(row)
    return rows


def run(name):
    folder = EXPERIMENTS[name]
    trials = pd.read_csv(folder / "full_data_before_filter.csv")
    shared = pd.read_csv(folder / f"{name}_ROC_for_analysis.csv")
    retained = list(dict.fromkeys(shared['participant_id']))   # the retained participants
    trials = trials[trials['participant_id'].isin(retained)]
    rows = []
    np.random.seed(1)
    for pid, sub_df in trials.groupby('participant_id', sort=False):
        m = participant_measures(first_run_only(sub_df))
        rows.extend(to_rows(pid, m))
    out = pd.DataFrame(rows)
    out_dir = ROOT / "Results"
    out_dir.mkdir(exist_ok=True)
    out.to_csv(out_dir / f"recomputed_{name}_ROC.csv", index=False)

    # Comparison with the shared ROC file (all deterministic columns)
    skip = {'participant_id', 'condition', 'auc_mw_neg', 'auc_mw_neut', 'g_p'}
    a = out.set_index(['participant_id', 'condition']).sort_index()
    b = shared.set_index(['participant_id', 'condition']).sort_index()
    worst = {}
    for col in b.columns:
        if col in skip or col not in a.columns:
            continue
        x = pd.to_numeric(a[col], errors='coerce').astype(float)
        y = pd.to_numeric(b[col], errors='coerce').astype(float)
        diff = (x - y).abs()
        worst[col] = float(np.nanmax(diff.values)) if len(diff) else np.nan
    print(f"{name}: {a.index.get_level_values(0).nunique()} participants, "
          f"largest absolute difference from the shared ROC file per column:")
    for col, v in worst.items():
        print(f"   {col:18s} {v:.2e}")


if __name__ == "__main__":
    which = sys.argv[1:] or list(EXPERIMENTS)
    for exp in which:
        run(exp)
