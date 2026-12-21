# =============================================================================
# OSF NOTE: edits relative to the lab version of this script (analysis logic unchanged)
#  0. Last call: `results_df, summary = ...` changed to `results_df = ...` (function returns one DataFrame).
#  1. TRIALS_PER_COND default set to 88 (the true number of old and of new items per condition).
#  2. `clean_neut_and_neg_rocs_for_da` is now loaded from the shared ROC file instead of
#     being created by the main analysis script. Choose the experiment with the environment
#     variable MLE_EXPERIMENT = mixed | blocked (default: mixed). MLE_N_SUBJECTS=k restricts the
#     run to the first k participants (quick test). Run from any folder; paths are relative to this file.
# =============================================================================
import os as _os
from pathlib import Path as _Path
from functools import partial
from scipy.optimize import minimize
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, gumbel_l, chi2
from tqdm import tqdm
import math
from random import seed, shuffle
import pandas as pd


# Module-level default trial count. Must be defined before the function
# definitions below, because it is captured as a default argument at
# definition time. Override per run by passing signal_trials/noise_trials
# explicitly (see the bottom of this file).
TRIALS_PER_COND = 88   # OSF edit: 88 old and 88 new trials per condition in both experiments (was 91)


# =============================================================================
# Data Utilities
# =============================================================================

def convert_roc_format(roc_data, subject_id):
    """Convert ROC data format to the required model format for a single subject."""
    hit_rates = [values[0] for values in roc_data['roc'].values()]
    fa_rates  = [values[1] for values in roc_data['roc'].values()]
    return {"subject": subject_id, "hit_rates": hit_rates, "fa_rates": fa_rates}


def shuffle_paired_rocs(roc1, roc2, seed_val=None):
    assert len(roc1) == len(roc2)
    idx = list(range(len(roc1)))
    if seed_val is not None:
        seed(seed_val)
    shuffle(idx)
    return [roc1[i] for i in idx], [roc2[i] for i in idx]


def cumrates_to_counts(hr_cum, fa_cum, signal_trials, noise_trials):
    """
    Sorts cumulative rates, appends 1.0, converts to non-cumulative probs,
    then multiplies by trial counts and rounds to the nearest integer.
    Returns: hits_count_list (ints), fas_count_list (ints)
    """
    hr_ext = sorted(hr_cum) + [1.0]
    fa_ext = sorted(fa_cum) + [1.0]
    hr_nc = [hr_ext[0]] + [hr_ext[i] - hr_ext[i-1] for i in range(1, len(hr_ext))]
    fa_nc = [fa_ext[0]] + [fa_ext[i] - fa_ext[i-1] for i in range(1, len(fa_ext))]
    hits_count = [int(round(p * signal_trials)) for p in hr_nc]
    fas_count  = [int(round(p * noise_trials))  for p in fa_nc]
    return hits_count, fas_count


def _aggregate_roc(roc_list, signal_trials, noise_trials):
    """Sum non-cumulative counts across subjects, return aggregated ROC dict."""
    agg_h = agg_f = None
    for subj in roc_list:
        h, f = cumrates_to_counts(subj['hit_rates'], subj['fa_rates'], signal_trials, noise_trials)
        agg_h = np.array(h, float) if agg_h is None else agg_h + h
        agg_f = np.array(f, float) if agg_f is None else agg_f + f
    total_sig = signal_trials * len(roc_list)
    total_nse = noise_trials  * len(roc_list)
    hr = (np.cumsum(agg_h)[:-1] / total_sig).tolist()
    fa = (np.cumsum(agg_f)[:-1] / total_nse).tolist()
    return {"subject": "agg", "hit_rates": hr, "fa_rates": fa}, total_sig, total_nse


def _init_criteria(k):
    qs = np.linspace(0.1, 0.9, k)
    return norm.ppf(1 - qs).tolist()[::-1]


def _impute_nans(rates):
    arr = np.array(rates, float)
    idx = np.arange(len(arr))
    if np.any(np.isnan(arr)):
        good = ~np.isnan(arr)
        arr[np.isnan(arr)] = np.interp(idx[np.isnan(arr)], idx[good], arr[good])
    return arr.tolist()


def make_bar(desc):
    p = tqdm(desc=desc, total=0)
    def cb(xk):
        p.update(1)
    return p, cb


# =============================================================================
# Loss Functions
# =============================================================================

def _bin_probs(P_cum):
    """Cumulative survival probs (length k) → non-cumulative bin probs (length k+1).

    Equivalent to the old [P0, P1-P0, ..., 1-P_{k-1}] differencing, vectorized.
    """
    P_cum = np.asarray(P_cum, float)
    return np.diff(np.concatenate(([0.0], P_cum, [1.0])))


def _roc_nll_or_g2(hits_count, fas_count, P_hit_nc, P_fa_nc,
                   signal_trials, noise_trials, use_G2):
    """Vectorized G² (use_G2) or summed log-likelihood for one ROC.

    P_hit_nc / P_fa_nc must already be clipped to (eps, 1-eps).
    For G², bins with observed count 0 are skipped (0·log(0/E)=0), matching
    the original scalar loops exactly.
    """
    O_h = np.asarray(hits_count, float)
    O_f = np.asarray(fas_count,  float)
    if use_G2:
        E_h = signal_trials * P_hit_nc
        E_f = noise_trials  * P_fa_nc
        mh, mf = O_h > 0, O_f > 0
        return 2.0 * (np.sum(O_h[mh] * np.log(O_h[mh] / E_h[mh])) +
                      np.sum(O_f[mf] * np.log(O_f[mf] / E_f[mf])))
    return np.sum(O_h * np.log(P_hit_nc)) + np.sum(O_f * np.log(P_fa_nc))


def GumbelSDT_loss_non_cumulative(
    params, roc_data,
    fix_scale=True,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    use_G2=False
):
    """
    Non-cumulative Gumbel-min SDT loss / G².

    Lure:   X_L ~ Gumbel(0,   beta_n)   [beta_n = 1 fixed]
    Target: X_T ~ Gumbel(mu_s, beta_s)  [beta_s = 1 if fix_scale]

    P_hit(c) = 1 - Gumbel_L.cdf(c, loc=mu_s, scale=beta_s)
    P_fa(c)  = 1 - Gumbel_L.cdf(c, loc=0,    scale=beta_n)
    """
    eps = 1e-8
    if fix_scale:
        mu_s, *criteria = params
        beta_n = beta_s = 1.0
    else:
        mu_s, beta_s, *criteria = params
        beta_n = 1.0

    criteria = sorted(criteria, reverse=True)
    crit = np.asarray(criteria, float)

    # Model predictions depend only on params/criteria, not on the subject —
    # compute once outside the loop.
    P_hit_nc = np.clip(_bin_probs(1.0 - gumbel_l.cdf(crit, loc=mu_s, scale=beta_s)), eps, 1 - eps)
    P_fa_nc  = np.clip(_bin_probs(1.0 - gumbel_l.cdf(crit, loc=0.0,  scale=beta_n)), eps, 1 - eps)

    total = 0.0
    for subj in roc_data:
        hits_count, fas_count = cumrates_to_counts(
            subj["hit_rates"], subj["fa_rates"], signal_trials, noise_trials)
        total += _roc_nll_or_g2(hits_count, fas_count, P_hit_nc, P_fa_nc,
                                signal_trials, noise_trials, use_G2)

    return total if use_G2 else -total


def DPSD_loss_non_cumulative(
    params, roc_data,
    fix_sigma_ratio=True,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    use_G2=False,
    r_is_logit=False
):
    """
    Non-cumulative DPSD loss / G².

    Lure:   X_L ~ N(0, 1)
    Target: X_T ~ N(mu_fam, sigma_s)   sigma_s = 1/sigma_ratio
    Recollection: with prob R, target gets criterion-free 'old' response.

    H(c) = R + (1 - R) * Phi((mu_fam - c) / sigma_s)
    FA(c) = 1 - Phi(c)
    """
    sigma_n = 1.0
    eps = 1e-8

    if fix_sigma_ratio:
        mu_fam, R_raw, *criteria = params
        sigma_ratio = 1.0
    else:
        mu_fam, sigma_ratio, R_raw, *criteria = params

    R = 1.0 / (1.0 + np.exp(-R_raw)) if r_is_logit else float(R_raw)
    R = np.clip(R, eps, 1.0 - eps)
    criteria = sorted(criteria, reverse=True)
    crit = np.asarray(criteria, float)
    sigma_s = sigma_n / sigma_ratio

    # Model predictions depend only on params/criteria — compute once.
    P_fa_cum   = 1.0 - norm.cdf(crit / sigma_n)
    P_hfam_cum = 1.0 - norm.cdf((crit - mu_fam) / sigma_s)
    P_hit_cum  = R + (1.0 - R) * P_hfam_cum
    P_hit_nc = np.clip(_bin_probs(P_hit_cum), eps, 1.0 - eps)
    P_fa_nc  = np.clip(_bin_probs(P_fa_cum),  eps, 1.0 - eps)

    total = 0.0
    for subj in roc_data:
        hits_count, fas_count = cumrates_to_counts(
            subj["hit_rates"], subj["fa_rates"], signal_trials, noise_trials)
        total += _roc_nll_or_g2(hits_count, fas_count, P_hit_nc, P_fa_nc,
                                signal_trials, noise_trials, use_G2)

    return total if use_G2 else -total


def UVSDT_loss_non_cumulative(
    params, roc_data,
    fix_sigma_ratio=False,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    use_G2=False
):
    """
    Non-cumulative UVSDT loss / G².

    Lure:   X_L ~ N(0, 1)
    Target: X_T ~ N(mu_signal, sigma_s)   sigma_s = 1/sigma_ratio

    H(c)  = 1 - Phi((c - mu_signal) / sigma_s)
    FA(c) = 1 - Phi(c)
    """
    sigma_n = 1.0
    eps = 1e-8

    if fix_sigma_ratio:
        mu_signal, *criteria = params
        sigma_ratio = 1.0
    else:
        mu_signal, sigma_ratio, *criteria = params

    criteria = sorted(criteria, reverse=True)
    crit = np.asarray(criteria, float)
    sigma_s = sigma_n / sigma_ratio

    # Model predictions depend only on params/criteria — compute once.
    P_hit_nc = np.clip(_bin_probs(1 - norm.cdf((crit - mu_signal) / sigma_s)), eps, 1 - eps)
    P_fa_nc  = np.clip(_bin_probs(1 - norm.cdf(crit / sigma_n)),               eps, 1 - eps)

    total = 0.0
    for subj in roc_data:
        hits_count, fas_count = cumrates_to_counts(
            subj["hit_rates"], subj["fa_rates"], signal_trials, noise_trials)
        total += _roc_nll_or_g2(hits_count, fas_count, P_hit_nc, P_fa_nc,
                                signal_trials, noise_trials, use_G2)

    return total if use_G2 else -total


# =============================================================================
# Group-Level Fitting
# =============================================================================

def fit_condition_UVSD(roc_data, label, fix_sigma_ratio=False,
                       signal_trials=TRIALS_PER_COND, noise_trials=TRIALS_PER_COND):
    k = max(len(s["hit_rates"]) for s in roc_data)
    init_crit = _init_criteria(k)

    if fix_sigma_ratio:
        x0   = [1.0] + init_crit
        bnds = [(0, 5)] + [(-5, 5)] * k
    else:
        x0   = [1.0, 1.0] + init_crit
        bnds = [(0, 5), (0.1, 3.0)] + [(-5, 5)] * k

    fun = partial(UVSDT_loss_non_cumulative, roc_data=roc_data,
                  fix_sigma_ratio=fix_sigma_ratio,
                  signal_trials=signal_trials, noise_trials=noise_trials, use_G2=False)

    bar, cb = make_bar(f"Fitting {label} (UVSD)")
    res = minimize(fun, x0, method='L-BFGS-B', bounds=bnds, options={'maxls': 50}, callback=cb)
    bar.close()

    if fix_sigma_ratio:
        mu, *crit = res.x;  sr = 1.0
    else:
        mu, sr, *crit = res.x
    crit = sorted(crit, reverse=True)

    print(f"\n--- {label} UVSD (fix_sigma_ratio={fix_sigma_ratio}) ---")
    print(f"μ_signal    = {mu:.3f}")
    print(f"sigma_ratio = {sr:.3f}")
    print(f"criteria    = {[round(c, 3) for c in crit]}")
    print(f"Max Log-L   = {-res.fun:.1f}")
    return res


def fit_condition_DPSD(roc_data, label,
                       signal_trials=TRIALS_PER_COND, noise_trials=TRIALS_PER_COND):
    k = max(len(s["hit_rates"]) for s in roc_data)
    init_crit = _init_criteria(k)

    x0   = [1.0, 0.5] + init_crit
    bnds = [(0, 5), (0.01, 0.99)] + [(-5, 5)] * k

    fun = partial(DPSD_loss_non_cumulative, roc_data=roc_data,
                  signal_trials=signal_trials, noise_trials=noise_trials, use_G2=False)

    bar, cb = make_bar(f"Fitting {label} (DPSD)")
    res = minimize(fun, x0, method='L-BFGS-B', bounds=bnds, options={'maxls': 50}, callback=cb)
    bar.close()

    mu_fam, r_recol, *crit = res.x
    crit = sorted(crit, reverse=True)

    print(f"\n--- {label} DPSD ---")
    print(f"familiarity μ = {mu_fam:.3f}")
    print(f"recollection R = {r_recol:.3f}")
    print(f"criteria       = {[round(c, 3) for c in crit]}")
    print(f"Max Log-L      = {-res.fun:.1f}")
    return res


def fit_condition_Gumbel(roc_data, label, fix_scale=True,
                         signal_trials=TRIALS_PER_COND, noise_trials=TRIALS_PER_COND):
    k = max(len(s["hit_rates"]) for s in roc_data)
    init_crit = _init_criteria(k)

    if fix_scale:
        x0   = [1.0] + init_crit
        bnds = [(0, 5)] + [(-5, 5)] * k
    else:
        x0   = [1.0, 1.0] + init_crit
        bnds = [(0, 5), (0.1, 3.0)] + [(-5, 5)] * k

    fun = partial(GumbelSDT_loss_non_cumulative, roc_data=roc_data,
                  fix_scale=fix_scale,
                  signal_trials=signal_trials, noise_trials=noise_trials, use_G2=False)

    bar, cb = make_bar(f"Fitting {label} (Gumbel-min SDT)")
    res = minimize(fun, x0, method='L-BFGS-B', bounds=bnds, options={'maxls': 50}, callback=cb)
    bar.close()

    if fix_scale:
        mu = res.x[0];  beta_s = 1.0
    else:
        mu, beta_s = res.x[0], res.x[1]
    crit = sorted(res.x[1 if fix_scale else 2:], reverse=True)

    print(f"\n--- {label} Gumbel-min SDT ---")
    print(f"μ_signal  = {mu:.3f}")
    if not fix_scale:
        print(f"β_scale   = {beta_s:.3f}")
    print(f"criteria  = {[round(c, 3) for c in crit]}")
    print(f"Max Log-L = {-res.fun:.2f}")
    return res


def fit_group(roc_data, label, model='uvsd',
              signal_trials=TRIALS_PER_COND, noise_trials=TRIALS_PER_COND, **kwargs):
    """
    Fit a group-level model to pooled ROC data.

    Parameters
    ----------
    model : 'uvsd' | 'dpsd' | 'gumbel'
    signal_trials, noise_trials : int
    **kwargs : passed to the model-specific fitter
               (e.g. fix_sigma_ratio for uvsd/dpsd, fix_scale for gumbel)
    """
    if model == 'uvsd':
        return fit_condition_UVSD(roc_data, label, signal_trials=signal_trials,
                                  noise_trials=noise_trials, **kwargs)
    elif model == 'dpsd':
        return fit_condition_DPSD(roc_data, label, signal_trials=signal_trials,
                                  noise_trials=noise_trials)
    elif model == 'gumbel':
        return fit_condition_Gumbel(roc_data, label, signal_trials=signal_trials,
                                    noise_trials=noise_trials, **kwargs)
    else:
        raise ValueError(f"Unknown model '{model}'. Choose 'uvsd', 'dpsd', or 'gumbel'.")


# =============================================================================
# Per-Subject Fitting
# =============================================================================

def fit_uvsdt_per_subject_by_condition(
    roc_neut, roc_neg,
    fix_sigma_ratio=False,
    use_G2=False,
    joint=False,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    verbose=True
):
    """Fit UVSD model per subject & condition. Returns list of per-subject result dicts.

    joint : bool
        When True, also store a 'joint' key containing the combined GOF across both
        conditions: G²_joint = G²_neut + G²_neg, df_joint = df_neut + df_neg.
        Fitting two independent conditions jointly is equivalent to fitting them
        separately (the optimization separates), so per-condition results are
        identical. The 'joint' key is used by test_constraint_per_subject for a
        symmetric comparison with the constrained model.
    """
    results = []
    for subj_neut, subj_neg in zip(roc_neut, roc_neg):
        sid = subj_neut["subject"]
        assert sid == subj_neg["subject"], f"ID mismatch: {sid}"
        cond_res = {"subject": sid}

        for label, roc in [("neutral", subj_neut), ("negative", subj_neg)]:
            hr_list = _impute_nans(roc["hit_rates"])
            fa_list = _impute_nans(roc["fa_rates"])
            n_criteria = len(hr_list)
            n_bins = n_criteria + 1

            if fix_sigma_ratio:
                x0   = [1.0] + _init_criteria(n_criteria)
                bnds = [(0, 5)] + [(-5, 5)] * n_criteria
            else:
                x0   = [1.0, 1.0] + _init_criteria(n_criteria)
                bnds = [(0, 5), (0.1, 3.0)] + [(-5, 5)] * n_criteria

            fun = partial(UVSDT_loss_non_cumulative,
                          roc_data=[{"hit_rates": hr_list, "fa_rates": fa_list}],
                          fix_sigma_ratio=fix_sigma_ratio,
                          signal_trials=signal_trials, noise_trials=noise_trials, use_G2=use_G2)

            res = minimize(fun, x0, bounds=bnds, method="L-BFGS-B", options={'maxls': 50})
            if not res.success:
                if verbose: print(f"[Warning] Optimization failed: {sid} ({label})")
                continue

            params = res.x
            if use_G2:
                G2   = res.fun
                logL = -UVSDT_loss_non_cumulative(params, [{"hit_rates": hr_list, "fa_rates": fa_list}],
                                                   fix_sigma_ratio, signal_trials, noise_trials, use_G2=False)
            else:
                logL = -res.fun
                G2   = UVSDT_loss_non_cumulative(params, [{"hit_rates": hr_list, "fa_rates": fa_list}],
                                                  fix_sigma_ratio, signal_trials, noise_trials, use_G2=True)

            df    = (n_bins * 2) - 2 - len(params)
            p_val = 1 - chi2.cdf(G2, df)

            if verbose:
                print(f"Subject: {sid}, {label}, G²={G2:.2f}, df={df}, p={p_val:.4f}, LogL={logL:.2f}")

            cond_res[label] = {"params": params, "G2": G2, "df": df, "p": p_val, "logL": logL}

        if joint and "neutral" in cond_res and "negative" in cond_res:
            jG2 = cond_res["neutral"]["G2"] + cond_res["negative"]["G2"]
            jdf = cond_res["neutral"]["df"]  + cond_res["negative"]["df"]
            cond_res["joint"] = {"G2": jG2, "df": jdf, "p": 1 - chi2.cdf(jG2, jdf)}
            if verbose:
                print(f"Subject: {sid}, joint,   G²={jG2:.2f}, df={jdf}, p={cond_res['joint']['p']:.4f}")

        results.append(cond_res)
    return results


def fit_dpsd_per_subject_by_condition(
    roc_neut, roc_neg,
    use_G2=False,
    joint=False,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    verbose=True
):
    """Fit DPSD model per subject & condition. Returns list of per-subject result dicts.

    joint : bool — see fit_uvsdt_per_subject_by_condition for description.
    """
    results = []
    for subj_neut, subj_neg in zip(roc_neut, roc_neg):
        sid = subj_neut["subject"]
        assert sid == subj_neg["subject"], f"ID mismatch: {sid}"
        cond_res = {"subject": sid}

        for label, roc in [("neutral", subj_neut), ("negative", subj_neg)]:
            hr_list = _impute_nans(roc["hit_rates"])
            fa_list = _impute_nans(roc["fa_rates"])
            n_criteria = len(hr_list)
            n_bins = n_criteria + 1

            x0   = [1.0, 0.5] + _init_criteria(n_criteria)
            bnds = [(0, 5), (0.01, 0.99)] + [(-5, 5)] * n_criteria

            fun = partial(DPSD_loss_non_cumulative,
                          roc_data=[{"hit_rates": hr_list, "fa_rates": fa_list}],
                          signal_trials=signal_trials, noise_trials=noise_trials, use_G2=use_G2)

            res = minimize(fun, x0, bounds=bnds, method="L-BFGS-B", options={'maxls': 50})
            if not res.success:
                if verbose: print(f"[Warning] Optimization failed: {sid} ({label})")
                continue

            params = res.x
            if use_G2:
                G2   = res.fun
                logL = -DPSD_loss_non_cumulative(params, [{"hit_rates": hr_list, "fa_rates": fa_list}],
                                                  signal_trials=signal_trials, noise_trials=noise_trials, use_G2=False)
            else:
                logL = -res.fun
                G2   = DPSD_loss_non_cumulative(params, [{"hit_rates": hr_list, "fa_rates": fa_list}],
                                                 signal_trials=signal_trials, noise_trials=noise_trials, use_G2=True)

            df    = (n_bins * 2) - 2 - len(params)
            p_val = 1 - chi2.cdf(G2, df)

            if verbose:
                print(f"Subject: {sid}, {label}, G²={G2:.2f}, df={df}, p={p_val:.4f}, LogL={logL:.2f}")

            cond_res[label] = {"params": params, "G2": G2, "df": df, "p": p_val, "logL": logL}

        if joint and "neutral" in cond_res and "negative" in cond_res:
            jG2 = cond_res["neutral"]["G2"] + cond_res["negative"]["G2"]
            jdf = cond_res["neutral"]["df"]  + cond_res["negative"]["df"]
            cond_res["joint"] = {"G2": jG2, "df": jdf, "p": 1 - chi2.cdf(jG2, jdf)}
            if verbose:
                print(f"Subject: {sid}, joint,   G²={jG2:.2f}, df={jdf}, p={cond_res['joint']['p']:.4f}")

        results.append(cond_res)
    return results


def fit_gumbel_per_subject_by_condition(
    roc_neut, roc_neg,
    fix_scale=True,
    use_G2=False,
    joint=False,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    verbose=True
):
    """Fit Gumbel-min SDT model per subject & condition. Returns list of per-subject result dicts.

    joint : bool — see fit_uvsdt_per_subject_by_condition for description.
    """
    results = []
    for subj_neut, subj_neg in zip(roc_neut, roc_neg):
        sid = subj_neut["subject"]
        assert sid == subj_neg["subject"], f"ID mismatch: {sid}"
        cond_res = {"subject": sid}

        for label, roc in [("neutral", subj_neut), ("negative", subj_neg)]:
            hr_list = _impute_nans(roc["hit_rates"])
            fa_list = _impute_nans(roc["fa_rates"])
            n_criteria = len(hr_list)
            n_bins = n_criteria + 1

            if fix_scale:
                x0   = [1.0] + _init_criteria(n_criteria)
                bnds = [(0, 5)] + [(-5, 5)] * n_criteria
            else:
                x0   = [1.0, 1.0] + _init_criteria(n_criteria)
                bnds = [(0, 5), (0.1, 3.0)] + [(-5, 5)] * n_criteria

            fun = partial(GumbelSDT_loss_non_cumulative,
                          roc_data=[{"hit_rates": hr_list, "fa_rates": fa_list}],
                          fix_scale=fix_scale,
                          signal_trials=signal_trials, noise_trials=noise_trials, use_G2=use_G2)

            res = minimize(fun, x0, bounds=bnds, method="L-BFGS-B", options={'maxls': 50})
            if not res.success:
                if verbose: print(f"[Warning] Optimization failed: {sid} ({label})")
                continue

            params = res.x
            if use_G2:
                G2   = res.fun
                logL = -GumbelSDT_loss_non_cumulative(params, [{"hit_rates": hr_list, "fa_rates": fa_list}],
                                                       fix_scale, signal_trials, noise_trials, use_G2=False)
            else:
                logL = -res.fun
                G2   = GumbelSDT_loss_non_cumulative(params, [{"hit_rates": hr_list, "fa_rates": fa_list}],
                                                      fix_scale, signal_trials, noise_trials, use_G2=True)

            df    = (n_bins * 2) - 2 - len(params)
            p_val = 1 - chi2.cdf(G2, df)

            if verbose:
                print(f"Subject: {sid}, {label}, G²={G2:.2f}, df={df}, p={p_val:.4f}, LogL={logL:.2f}")

            cond_res[label] = {"params": params, "G2": G2, "df": df, "p": p_val, "logL": logL}

        if joint and "neutral" in cond_res and "negative" in cond_res:
            jG2 = cond_res["neutral"]["G2"] + cond_res["negative"]["G2"]
            jdf = cond_res["neutral"]["df"]  + cond_res["negative"]["df"]
            cond_res["joint"] = {"G2": jG2, "df": jdf, "p": 1 - chi2.cdf(jG2, jdf)}
            if verbose:
                print(f"Subject: {sid}, joint,   G²={jG2:.2f}, df={jdf}, p={cond_res['joint']['p']:.4f}")

        results.append(cond_res)
    return results


def fit_per_subject_by_condition(
    roc_neut, roc_neg,
    model='uvsd',
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    **kwargs
):
    """
    Fit a model per subject & condition.

    Parameters
    ----------
    model : 'uvsd' | 'dpsd' | 'gumbel'
    signal_trials, noise_trials : int
    **kwargs : e.g. fix_sigma_ratio (uvsd/dpsd), fix_scale (gumbel), use_G2, verbose
    """
    if model == 'uvsd':
        return fit_uvsdt_per_subject_by_condition(
            roc_neut, roc_neg, signal_trials=signal_trials, noise_trials=noise_trials, **kwargs)
    elif model == 'dpsd':
        return fit_dpsd_per_subject_by_condition(
            roc_neut, roc_neg, signal_trials=signal_trials, noise_trials=noise_trials, **kwargs)
    elif model == 'gumbel':
        return fit_gumbel_per_subject_by_condition(
            roc_neut, roc_neg, signal_trials=signal_trials, noise_trials=noise_trials, **kwargs)
    else:
        raise ValueError(f"Unknown model '{model}'. Choose 'uvsd', 'dpsd', or 'gumbel'.")


# =============================================================================
# Model Comparison — UVSD
# =============================================================================

def compare_shared_vs_full_model_g2(
    roc_data1, roc_data2,
    share_mu=False, share_sigma_ratio=False, share_criteria=False,
    share_da=False,
    full_in_da=False,
    signal_trials=TRIALS_PER_COND, noise_trials=TRIALS_PER_COND,
    use_G2=False,
    verbose=True
):
    """
    Compare a shared vs full UVSD model via G² or likelihood-ratio test.

    share_da : bool
        Iso-sensitivity constraint. Constrains d_a = mu*sqrt(2*sigma²/(1+sigma²)) to be
        equal across conditions while sigma_ratio remains free per condition.
        mu_i is derived as d_a * sqrt((1 + sigma_i²) / (2 * sigma_i²)).  df = 1.
        When True, share_mu / share_sigma_ratio / share_criteria are ignored.

    full_in_da : bool
        Parameterization of the FULL (unconstrained) model. The fit is invariant
        either way (same MLE, same G²/p), so this does not change results — it only
        changes coordinates and bounds:
          False (default) — free (mu_i, sigma_i),   mu bounded (0, 5).
          True            — free (d_a_i, sigma_i),  mu derived, d_a bounded (0.01, 5).
        Set True together with share_da to make the shared-d_a model an exact,
        identically-bounded constraint of the full model. Returned full-model
        vectors are [mu, sigma, crit...] regardless of this flag.

    Returns: stat, df, pval, shared_params, full1_params, full2_params
        When share_da=True, shared_params is a dict with keys:
        d_a, mu1, mu2, sigma1, sigma2, crit1, crit2.
    """
    k1 = max(len(s["hit_rates"]) for s in roc_data1)
    k2 = max(len(s["hit_rates"]) for s in roc_data2)
    assert k1 == k2, "Different number of criteria not supported."
    k = k1

    init_crit = _init_criteria(k)

    def _eval(params_vec, roc_data):
        return UVSDT_loss_non_cumulative(
            params_vec, roc_data, fix_sigma_ratio=False,
            signal_trials=signal_trials, noise_trials=noise_trials, use_G2=use_G2)

    def _fit_full(roc_data):
        """
        Multi-start fit of the full UVSD model to one condition's ROC.

        If full_in_da is True the optimizer works in (d_a, sigma) coordinates
        (mu derived, d_a bounded like the shared-d_a model); otherwise in the
        native (mu, sigma) coordinates. Returned res.x is always [mu, sigma, crit...].
        """
        if full_in_da:
            bnds_full = [(0.01, 5.0), (0.1, 3.0)] + [(-5, 5)] * k
            starts = [[da0, sr0] + init_crit
                      for da0 in [0.8, 1.2, 1.6]
                      for sr0 in [0.65, 0.80, 1.00]]

            def _loss(p, rd):
                da, sr = p[0], p[1]
                mu = da * np.sqrt((1.0 + sr ** 2) / (2.0 * sr ** 2))
                return _eval([mu, sr] + list(p[2:]), rd)
        else:
            bnds_full = [(0, 5), (0.1, 3.0)] + [(-5, 5)] * k
            starts = [[mu0, sr0] + init_crit
                      for mu0 in [0.8, 1.2, 1.6]
                      for sr0 in [0.65, 0.80, 1.00]]

            def _loss(p, rd):
                return _eval(p, rd)

        res = min(
            (minimize(lambda p, rd=roc_data: _loss(p, rd), x0,
                      method='L-BFGS-B', bounds=bnds_full, options={'maxls': 50})
             for x0 in starts),
            key=lambda r: r.fun
        )

        if full_in_da:
            da_hat, sr_hat = res.x[0], res.x[1]
            mu_hat = da_hat * np.sqrt((1.0 + sr_hat ** 2) / (2.0 * sr_hat ** 2))
            res.x = np.concatenate([[mu_hat], res.x[1:]])
        return res

    # ── shared-d_a branch ────────────────────────────────────────────────────
    if share_da:
        bnds = [(0.01, 5.0), (0.1, 3.0), (0.1, 3.0)] + [(-5, 5)] * (2 * k)

        def loss_shared_da(p):
            da, sr1, sr2 = p[0], p[1], p[2]
            mu1 = da * np.sqrt((1.0 + sr1 ** 2) / (2.0 * sr1 ** 2))
            mu2 = da * np.sqrt((1.0 + sr2 ** 2) / (2.0 * sr2 ** 2))
            c1  = sorted(list(p[3:3 + k]),         reverse=True)
            c2  = sorted(list(p[3 + k:3 + 2 * k]), reverse=True)
            return _eval([mu1, sr1] + c1, roc_data1) + _eval([mu2, sr2] + c2, roc_data2)

        # Multi-start: vary d_a and sigma starting points to avoid local minima
        _starts = [
            [da0, sr0, sr0] + init_crit + init_crit
            for da0 in [0.8, 1.2, 1.6]
            for sr0 in [0.65, 0.80, 1.00]
        ]
        res_shared = min(
            (minimize(loss_shared_da, x0, method='L-BFGS-B', bounds=bnds, options={'maxls': 50})
             for x0 in _starts),
            key=lambda r: r.fun
        )

        res1 = _fit_full(roc_data1)
        res2 = _fit_full(roc_data2)

        if use_G2:
            stat        = res_shared.fun - (res1.fun + res2.fun)
            stat_full   = res1.fun + res2.fun
            stat_shared = res_shared.fun
        else:
            stat        = 2 * (res_shared.fun - (res1.fun + res2.fun))
            stat_full   = -(res1.fun + res2.fun)
            stat_shared = -res_shared.fun

        df   = 1
        pval = 1 - chi2.cdf(stat, df)

        if verbose:
            da, sr1, sr2 = res_shared.x[0], res_shared.x[1], res_shared.x[2]
            mu1 = da * np.sqrt((1.0 + sr1 ** 2) / (2.0 * sr1 ** 2))
            mu2 = da * np.sqrt((1.0 + sr2 ** 2) / (2.0 * sr2 ** 2))
            c1  = sorted(res_shared.x[3:3 + k].tolist(),         reverse=True)
            c2  = sorted(res_shared.x[3 + k:3 + 2 * k].tolist(), reverse=True)

            print("\n--- Shared-d_a Model Parameters ---")
            print(f"d_a={da:.3f}")
            print(f"μ1={mu1:.3f} (derived), μ2={mu2:.3f} (derived)")
            print(f"σ1={sr1:.3f}, σ2={sr2:.3f}")
            print(f"crit1={[f'{c:.3f}' for c in c1]}")
            print(f"crit2={[f'{c:.3f}' for c in c2]}")
            da1 = res1.x[0] * np.sqrt(2 * res1.x[1] ** 2 / (1 + res1.x[1] ** 2))
            da2 = res2.x[0] * np.sqrt(2 * res2.x[1] ** 2 / (1 + res2.x[1] ** 2))
            print("\n--- Full Model Parameters ---")
            print(f"[1] μ={res1.x[0]:.3f}, σ={res1.x[1]:.3f}, d_a={da1:.3f}, crit={[round(c, 3) for c in sorted(res1.x[2:], reverse=True)]}")
            print(f"[2] μ={res2.x[0]:.3f}, σ={res2.x[1]:.3f}, d_a={da2:.3f}, crit={[round(c, 3) for c in sorted(res2.x[2:], reverse=True)]}")
            label = "G² Comparison" if use_G2 else "Likelihood-Ratio Test"
            stat_name = "ΔG²" if use_G2 else "LR"
            full_name, shared_name = ("G²_full", "G²_shared") if use_G2 else ("Log-L_full", "Log-L_shared")
            print(f"\n--- {label} (shared d_a, df=1) ---")
            print(f"{full_name}   = {stat_full:.2f}")
            print(f"{shared_name} = {stat_shared:.2f}")
            print(f"{stat_name}   = {stat:.2f}, df={df}, p={pval:.4f}")

        da, sr1, sr2 = res_shared.x[0], res_shared.x[1], res_shared.x[2]
        mu1_derived = da * np.sqrt((1.0 + sr1 ** 2) / (2.0 * sr1 ** 2))
        mu2_derived = da * np.sqrt((1.0 + sr2 ** 2) / (2.0 * sr2 ** 2))
        shared_out = {
            "d_a": da, "mu1": mu1_derived, "mu2": mu2_derived,
            "sigma1": sr1, "sigma2": sr2,
            "crit1": sorted(res_shared.x[3:3 + k].tolist(),         reverse=True),
            "crit2": sorted(res_shared.x[3 + k:3 + 2 * k].tolist(), reverse=True),
        }
        full1_out = list(res1.x[:2]) + sorted(res1.x[2:], reverse=True)
        full2_out = list(res2.x[:2]) + sorted(res2.x[2:], reverse=True)
        return stat, df, pval, shared_out, full1_out, full2_out

    # ── original share_mu / share_sigma_ratio / share_criteria branch ────────
    init_mu    = [1.20] if share_mu else [1.20, 1.20]
    init_sigma = [0.80] if share_sigma_ratio else [0.80, 0.80]
    init_crit2 = init_crit if share_criteria else init_crit + init_crit
    x0_shared  = init_mu + init_sigma + init_crit2

    bnds = []
    bnds += [(0, 5)]   if share_mu         else [(0, 5),    (0, 5)]
    bnds += [(0.1, 3.0)] if share_sigma_ratio else [(0.1, 3.0), (0.1, 3.0)]
    bnds += [(-5, 5)] * (k if share_criteria else 2 * k)

    def loss_shared(p):
        i = 0
        if share_mu:
            mu1 = mu2 = p[i]; i += 1
        else:
            mu1, mu2 = p[i], p[i+1]; i += 2
        if share_sigma_ratio:
            sr1 = sr2 = p[i]; i += 1
        else:
            sr1, sr2 = p[i], p[i+1]; i += 2
        if share_criteria:
            c1 = c2 = list(p[i:i+k]); i += k
        else:
            c1 = list(p[i:i+k]); i += k
            c2 = list(p[i:i+k]); i += k
        c1 = sorted(c1, reverse=True)
        c2 = sorted(c2, reverse=True)
        return _eval([mu1, sr1] + c1, roc_data1) + _eval([mu2, sr2] + c2, roc_data2)

    res_shared = minimize(loss_shared, x0_shared, method='L-BFGS-B', bounds=bnds, options={'maxls': 50})

    res1 = _fit_full(roc_data1)
    res2 = _fit_full(roc_data2)

    if use_G2:
        stat_shared = res_shared.fun
        stat_full   = res1.fun + res2.fun
        stat        = stat_shared - stat_full
    else:
        nll_shared = res_shared.fun
        nll_full   = res1.fun + res2.fun
        stat       = 2 * (nll_shared - nll_full)
        stat_full, stat_shared = -nll_full, -nll_shared

    k_mu    = 1 if share_mu           else 2
    k_sigma = 1 if share_sigma_ratio  else 2
    k_crit  = k if share_criteria     else 2 * k
    df   = (2 + 2 + 2*k) - (k_mu + k_sigma + k_crit)
    pval = 1 - chi2.cdf(stat, df)

    if verbose:
        i = 0
        if share_mu:
            mu1 = mu2 = res_shared.x[i]; i += 1
        else:
            mu1, mu2 = res_shared.x[i:i+2]; i += 2
        if share_sigma_ratio:
            sr1 = sr2 = res_shared.x[i]; i += 1
        else:
            sr1, sr2 = res_shared.x[i:i+2]; i += 2
        if share_criteria:
            c1 = c2 = res_shared.x[i:i+k]
        else:
            c1 = res_shared.x[i:i+k]
            c2 = res_shared.x[i+k:i+2*k]
        c1 = sorted(c1, reverse=True)
        c2 = sorted(c2, reverse=True)

        print("\n--- Shared Model Parameters ---")
        print(f"μ1={mu1:.3f}, μ2={mu2:.3f}")
        print(f"σ1={sr1:.3f}, σ2={sr2:.3f}")
        print(f"crit1={[f'{c:.3f}' for c in c1]}")
        print(f"crit2={[f'{c:.3f}' for c in c2]}")
        da1 = res1.x[0] * np.sqrt(2 * res1.x[1] ** 2 / (1 + res1.x[1] ** 2))
        da2 = res2.x[0] * np.sqrt(2 * res2.x[1] ** 2 / (1 + res2.x[1] ** 2))
        print("\n--- Full Model Parameters ---")
        print(f"[1] μ={res1.x[0]:.3f}, σ={res1.x[1]:.3f}, d_a={da1:.3f}, crit={[round(c, 3) for c in sorted(res1.x[2:], reverse=True)]}")
        print(f"[2] μ={res2.x[0]:.3f}, σ={res2.x[1]:.3f}, d_a={da2:.3f}, crit={[round(c, 3) for c in sorted(res2.x[2:], reverse=True)]}")
        if use_G2:
            print(f"\n--- G² Comparison ---")
            print(f"G²_full   = {stat_full:.2f}")
            print(f"G²_shared = {stat_shared:.2f}")
            print(f"ΔG²       = {stat:.2f}, df={df}, p={pval:.4f}")
        else:
            print(f"\n--- Likelihood-Ratio Test ---")
            print(f"Log-L_full   = {stat_full:.2f}")
            print(f"Log-L_shared = {stat_shared:.2f}")
            print(f"LR           = {stat:.2f}, df={df}, p={pval:.4f}")

    # Return the shared params as a structured dict (keys, not positions) so the
    # analyzer never has to guess the layout. Shared values are expanded to both
    # conditions; criteria are sorted (the loss sorts internally, so res_shared.x
    # may hold them in any permutation).
    p = 0
    if share_mu:
        s_mu1 = s_mu2 = float(res_shared.x[p]); p += 1
    else:
        s_mu1, s_mu2 = float(res_shared.x[p]), float(res_shared.x[p + 1]); p += 2
    if share_sigma_ratio:
        s_sr1 = s_sr2 = float(res_shared.x[p]); p += 1
    else:
        s_sr1, s_sr2 = float(res_shared.x[p]), float(res_shared.x[p + 1]); p += 2
    if share_criteria:
        s_c1 = s_c2 = sorted(res_shared.x[p:p + k], reverse=True)
    else:
        s_c1 = sorted(res_shared.x[p:p + k],         reverse=True)
        s_c2 = sorted(res_shared.x[p + k:p + 2 * k], reverse=True)
    s_da1 = s_mu1 * np.sqrt(2 * s_sr1**2 / (1 + s_sr1**2))
    s_da2 = s_mu2 * np.sqrt(2 * s_sr2**2 / (1 + s_sr2**2))
    shared_out = {
        "mu1": s_mu1, "mu2": s_mu2, "sigma1": s_sr1, "sigma2": s_sr2,
        "da1": s_da1, "da2": s_da2,
        "crit1": [float(x) for x in s_c1], "crit2": [float(x) for x in s_c2],
    }
    full1_sorted = list(res1.x[:2]) + sorted(res1.x[2:], reverse=True)
    full2_sorted = list(res2.x[:2]) + sorted(res2.x[2:], reverse=True)
    return stat, df, pval, shared_out, full1_sorted, full2_sorted


def compare_shared_vs_full_model_g2_aggregated_roc(
    roc_data1, roc_data2,
    share_mu=False, share_sigma_ratio=False, share_criteria=False,
    share_da=False,
    full_in_da=False,
    signal_trials=TRIALS_PER_COND, noise_trials=TRIALS_PER_COND,
    use_G2=False, verbose=True
):
    """
    Aggregate each list into one ROC (summing bin counts), then run
    compare_shared_vs_full_model_g2 on those two aggregated curves.
    Supports all the same constraint options including share_da and full_in_da.
    """
    roc1, total_sig, total_nse = _aggregate_roc(roc_data1, signal_trials, noise_trials)
    roc2, _,         _         = _aggregate_roc(roc_data2, signal_trials, noise_trials)
    roc1["subject"] = "agg1"
    roc2["subject"] = "agg2"

    return compare_shared_vs_full_model_g2(
        [roc1], [roc2],
        share_mu=share_mu,
        share_sigma_ratio=share_sigma_ratio,
        share_criteria=share_criteria,
        share_da=share_da,
        full_in_da=full_in_da,
        signal_trials=total_sig,
        noise_trials=total_nse,
        use_G2=use_G2,
        verbose=verbose
    )


# =============================================================================
# Model Comparison — Gumbel
# =============================================================================

def compare_shared_vs_full_model_g2_aggregated_roc_gumbel(
    roc_data1, roc_data2,
    share_mu=False,
    share_criteria=False,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    use_G2=False,
    verbose=True
):
    """
    Compare shared vs full Gumbel-min SDT models (β fixed = 1)
    on aggregated ROC data.
    """
    roc1, total_sig, total_nse = _aggregate_roc(roc_data1, signal_trials, noise_trials)
    roc2, _,         _         = _aggregate_roc(roc_data2, signal_trials, noise_trials)
    roc1["subject"] = "agg1"
    roc2["subject"] = "agg2"

    k = len(roc1['hit_rates'])
    init_crit = _init_criteria(k)

    init_mu = [1.0] if share_mu else [1.0, 1.0]
    init_crit2 = init_crit if share_criteria else init_crit + init_crit
    x0_shared = init_mu + init_crit2
    bnds = ([(0, 5)] if share_mu else [(0, 5), (0, 5)]) + [(-5, 5)] * len(init_crit2)

    def _eval_g(params_vec, roc):
        return GumbelSDT_loss_non_cumulative(
            params_vec, [roc], fix_scale=True,
            signal_trials=total_sig, noise_trials=total_nse, use_G2=use_G2)

    def loss_shared(p):
        i = 0
        if share_mu:
            mu1 = mu2 = p[i]; i += 1
        else:
            mu1, mu2 = p[i], p[i+1]; i += 2
        if share_criteria:
            c1 = c2 = list(p[i:i+k])
        else:
            c1 = list(p[i:i+k]); i += k
            c2 = list(p[i:i+k])
        c1, c2 = sorted(c1, reverse=True), sorted(c2, reverse=True)
        return _eval_g([mu1] + c1, roc1) + _eval_g([mu2] + c2, roc2)

    res_shared = minimize(loss_shared, x0_shared, method='L-BFGS-B', bounds=bnds, options={'maxls': 50})

    x0_full   = [1.0] + init_crit
    bnds_full = [(0, 5)] + [(-5, 5)] * k
    res1 = minimize(lambda p, r=roc1: _eval_g(p, r), x0_full, method='L-BFGS-B', bounds=bnds_full, options={'maxls': 50})
    res2 = minimize(lambda p, r=roc2: _eval_g(p, r), x0_full, method='L-BFGS-B', bounds=bnds_full, options={'maxls': 50})

    if use_G2:
        stat_shared, stat_full = res_shared.fun, res1.fun + res2.fun
        stat = stat_shared - stat_full
    else:
        nll_shared, nll_full = res_shared.fun, res1.fun + res2.fun
        stat = 2 * (nll_shared - nll_full)
        stat_full, stat_shared = -nll_full, -nll_shared

    k_mu   = 1 if share_mu       else 2
    k_crit = k if share_criteria  else 2 * k
    df   = (2 + 2*k) - (k_mu + k_crit)
    # Note: full model has (1 + k) params per condition = 2 + 2k total;
    #       no sigma param for Gumbel (beta fixed)
    pval = 1 - chi2.cdf(stat, df)

    if verbose:
        i = 0
        if share_mu:
            mu1 = mu2 = res_shared.x[i]; i += 1
        else:
            mu1, mu2 = res_shared.x[i:i+2]; i += 2
        if share_criteria:
            c1 = c2 = res_shared.x[i:i+k]
        else:
            c1 = res_shared.x[i:i+k]
            c2 = res_shared.x[i+k:i+2*k]
        c1, c2 = sorted(c1, reverse=True), sorted(c2, reverse=True)

        print("\n--- Shared Gumbel Model Parameters (β = 1 fixed) ---")
        print(f"μ1={mu1:.3f}, μ2={mu2:.3f}")
        print(f"crit1={[f'{c:.3f}' for c in c1]}")
        print(f"crit2={[f'{c:.3f}' for c in c2]}")
        print("\n--- Full Model Parameters (β = 1 fixed) ---")
        print(f"[1] μ={res1.x[0]:.3f}, crit={[round(c, 3) for c in sorted(res1.x[1:], reverse=True)]}")
        print(f"[2] μ={res2.x[0]:.3f}, crit={[round(c, 3) for c in sorted(res2.x[1:], reverse=True)]}")
        if use_G2:
            print(f"\n--- G² Comparison ---")
            print(f"G²_full   = {stat_full:.2f}")
            print(f"G²_shared = {stat_shared:.2f}")
            print(f"ΔG²       = {stat:.2f}, df={df}, p={pval:.4f}")
        else:
            print(f"\n--- Likelihood-Ratio Test ---")
            print(f"LogL_full   = {stat_full:.2f}")
            print(f"LogL_shared = {stat_shared:.2f}")
            print(f"LR          = {stat:.2f}, df={df}, p={pval:.4f}")

    # Return shared params as a structured dict (no sigma for Gumbel). Shared
    # values expanded to both conditions; criteria sorted.
    p = 0
    if share_mu:
        s_mu1 = s_mu2 = float(res_shared.x[p]); p += 1
    else:
        s_mu1, s_mu2 = float(res_shared.x[p]), float(res_shared.x[p + 1]); p += 2
    if share_criteria:
        s_c1 = s_c2 = sorted(res_shared.x[p:p + k], reverse=True)
    else:
        s_c1 = sorted(res_shared.x[p:p + k],         reverse=True)
        s_c2 = sorted(res_shared.x[p + k:p + 2 * k], reverse=True)
    shared_out = {
        "mu1": s_mu1, "mu2": s_mu2,
        "crit1": [float(x) for x in s_c1], "crit2": [float(x) for x in s_c2],
    }
    full1_out = [res1.x[0]] + sorted(res1.x[1:], reverse=True)
    full2_out = [res2.x[0]] + sorted(res2.x[1:], reverse=True)
    return stat, df, pval, shared_out, full1_out, full2_out


# =============================================================================
# Per-Subject Constraint Adequacy Test
# =============================================================================

def test_constraint_per_subject(
    roc_neut, roc_neg,
    full_model_results,
    share_da=False,
    share_mu=False,
    share_sigma_ratio=False,
    share_criteria=False,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    alpha=0.05,
    verbose=True,
):
    """
    Per-subject constraint adequacy test (UVSD only).

    For each participant, fits the constrained model jointly across both conditions
    and tests its GOF. Compares the pass/fail count to the full model's per-condition
    GOF results (already computed, passed in — no re-fitting).

    Full model: a subject passes if BOTH conditions pass their individual GOF tests
                (p_neut > alpha AND p_neg > alpha).
    Constrained: the joint constrained G² is tested against χ²(df_constrained), where
                 df_constrained = 2*(2*n_bins - 2) - n_constrained_params.

    Parameters
    ----------
    roc_neut, roc_neg   : list of per-subject ROC dicts
    full_model_results  : output of fit_per_subject_by_condition (UVSD full model)
    share_da            : bool — constrain d_a equal across conditions (df=1 vs full)
    share_mu            : bool — constrain μ equal
    share_sigma_ratio   : bool — constrain σ equal
    share_criteria      : bool — constrain criteria equal
    signal_trials, noise_trials : int
    alpha               : float — GOF rejection threshold (default 0.05)
    verbose             : bool

    Returns
    -------
    results_df : DataFrame, one row per subject:
                 subject, full_p_neut, full_p_neg, full_pass,
                 const_G2, const_df, const_p, const_pass
    """
    rows = []
    full_lookup = {r["subject"]: r for r in full_model_results}

    label_parts = []
    if share_da:          label_parts.append("share_da")
    if share_mu:          label_parts.append("share_mu")
    if share_sigma_ratio: label_parts.append("share_sigma")
    if share_criteria:    label_parts.append("share_criteria")
    constraint_label = "+".join(label_parts) if label_parts else "none"

    for subj_neut, subj_neg in zip(roc_neut, roc_neg):
        sid = subj_neut["subject"]
        assert sid == subj_neg["subject"]

        hr1 = _impute_nans(subj_neut["hit_rates"])
        fa1 = _impute_nans(subj_neut["fa_rates"])
        hr2 = _impute_nans(subj_neg["hit_rates"])
        fa2 = _impute_nans(subj_neg["fa_rates"])
        k      = len(hr1)
        n_bins = k + 1

        # ── full-model GOF from pre-computed results ──────────────────────
        # If fit_per_subject_by_condition was called with joint=True the 'joint'
        # key already holds the combined G²/df/p; otherwise sum the per-condition
        # values (χ² additivity — equivalent to a joint fit with no shared params).
        full_res = full_lookup.get(sid)
        if full_res is None or "neutral" not in full_res or "negative" not in full_res:
            if verbose:
                print(f"[Warning] Subject {sid}: missing full-model results, skipping.")
            continue
        if "joint" in full_res:
            full_G2 = full_res["joint"]["G2"]
            full_df = full_res["joint"]["df"]
            full_p  = full_res["joint"]["p"]
        else:
            full_G2 = full_res["neutral"]["G2"] + full_res["negative"]["G2"]
            full_df = full_res["neutral"]["df"]  + full_res["negative"]["df"]
            full_p  = 1 - chi2.cdf(full_G2, full_df)
        full_pass = full_p > alpha

        # ── constrained joint fit ─────────────────────────────────────────
        rd1       = [{"hit_rates": hr1, "fa_rates": fa1}]
        rd2       = [{"hit_rates": hr2, "fa_rates": fa2}]
        init_crit = _init_criteria(k)

        def _nll(params, rd):
            return UVSDT_loss_non_cumulative(params, rd, fix_sigma_ratio=False,
                                             signal_trials=signal_trials,
                                             noise_trials=noise_trials, use_G2=False)

        def _g2(params, rd):
            return UVSDT_loss_non_cumulative(params, rd, fix_sigma_ratio=False,
                                             signal_trials=signal_trials,
                                             noise_trials=noise_trials, use_G2=True)

        if share_da:
            bnds = [(0.01, 5.0), (0.1, 3.0), (0.1, 3.0)] + [(-5, 5)] * (2 * k)
            n_const_params = 3 + 2 * k

            def loss_joint(p):
                da, sr1, sr2 = p[0], p[1], p[2]
                mu1 = da * np.sqrt((1.0 + sr1**2) / (2.0 * sr1**2))
                mu2 = da * np.sqrt((1.0 + sr2**2) / (2.0 * sr2**2))
                c1  = sorted(p[3:3+k].tolist(), reverse=True)
                c2  = sorted(p[3+k:3+2*k].tolist(), reverse=True)
                return _nll([mu1, sr1] + c1, rd1) + _nll([mu2, sr2] + c2, rd2)

            def g2_joint(p):
                da, sr1, sr2 = p[0], p[1], p[2]
                mu1 = da * np.sqrt((1.0 + sr1**2) / (2.0 * sr1**2))
                mu2 = da * np.sqrt((1.0 + sr2**2) / (2.0 * sr2**2))
                c1  = sorted(p[3:3+k].tolist(), reverse=True)
                c2  = sorted(p[3+k:3+2*k].tolist(), reverse=True)
                return _g2([mu1, sr1] + c1, rd1) + _g2([mu2, sr2] + c2, rd2)

            _starts = [[da0, sr0, sr0] + init_crit + init_crit
                       for da0 in [0.8, 1.2, 1.6] for sr0 in [0.65, 0.80, 1.00]]
            res = min(
                (minimize(loss_joint, x0, method='L-BFGS-B', bounds=bnds, options={'maxls': 50})
                 for x0 in _starts),
                key=lambda r: r.fun
            )
            const_G2 = g2_joint(res.x)

        else:
            init_mu_v   = [1.20] if share_mu          else [1.20, 1.20]
            init_sig_v  = [0.80] if share_sigma_ratio else [0.80, 0.80]
            init_crit_v = init_crit if share_criteria else init_crit + init_crit
            x0 = init_mu_v + init_sig_v + init_crit_v

            bmu   = [(0, 5)]      if share_mu          else [(0, 5),     (0, 5)]
            bsig  = [(0.1, 3.0)]  if share_sigma_ratio else [(0.1, 3.0), (0.1, 3.0)]
            bcrit = [(-5, 5)] * (k if share_criteria else 2 * k)
            bnds  = bmu + bsig + bcrit

            k_mu   = 1 if share_mu          else 2
            k_sig  = 1 if share_sigma_ratio else 2
            k_crit = k if share_criteria    else 2 * k
            n_const_params = k_mu + k_sig + k_crit

            def loss_joint(p):
                idx = 0
                if share_mu:          mu1 = mu2 = p[idx]; idx += 1
                else:                 mu1, mu2 = p[idx], p[idx+1]; idx += 2
                if share_sigma_ratio: sr1 = sr2 = p[idx]; idx += 1
                else:                 sr1, sr2 = p[idx], p[idx+1]; idx += 2
                c1 = sorted(p[idx:idx+k].tolist(), reverse=True)
                if share_criteria:    c2 = c1
                else:                 c2 = sorted(p[idx+k:idx+2*k].tolist(), reverse=True)
                return _nll([mu1, sr1] + c1, rd1) + _nll([mu2, sr2] + c2, rd2)

            def g2_joint(p):
                idx = 0
                if share_mu:          mu1 = mu2 = p[idx]; idx += 1
                else:                 mu1, mu2 = p[idx], p[idx+1]; idx += 2
                if share_sigma_ratio: sr1 = sr2 = p[idx]; idx += 1
                else:                 sr1, sr2 = p[idx], p[idx+1]; idx += 2
                c1 = sorted(p[idx:idx+k].tolist(), reverse=True)
                if share_criteria:    c2 = c1
                else:                 c2 = sorted(p[idx+k:idx+2*k].tolist(), reverse=True)
                return _g2([mu1, sr1] + c1, rd1) + _g2([mu2, sr2] + c2, rd2)

            res      = minimize(loss_joint, x0, method='L-BFGS-B', bounds=bnds, options={'maxls': 50})
            const_G2 = g2_joint(res.x)

        # df = total free bins across both conditions minus constrained params
        # per condition: 2*n_bins - 2 free cells; times 2 conditions
        const_df   = 2 * (2 * n_bins - 2) - n_const_params
        const_p    = 1 - chi2.cdf(const_G2, const_df)
        const_pass = const_p > alpha

        if verbose:
            fs = "PASS" if full_pass  else "FAIL"
            cs = "PASS" if const_pass else "FAIL"
            print(f"  {sid}: full={fs}(G²={full_G2:.2f}, df={full_df}, p={full_p:.3f})  "
                  f"const={cs}(G²={const_G2:.2f}, df={const_df}, p={const_p:.3f})")

        rows.append({
            "subject":    sid,
            "full_G2":    full_G2,
            "full_df":    full_df,
            "full_p":     full_p,
            "full_pass":  full_pass,
            "const_G2":   const_G2,
            "const_df":   const_df,
            "const_p":    const_p,
            "const_pass": const_pass,
        })

    df_out = pd.DataFrame(rows)
    if df_out.empty:
        print("[Error] No subjects processed.")
        return df_out

    n            = len(df_out)
    n_full_pass  = int(df_out["full_pass"].sum())
    n_const_pass = int(df_out["const_pass"].sum())
    n_lost       = int(( df_out["full_pass"] & ~df_out["const_pass"]).sum())
    n_gained     = int((~df_out["full_pass"] &  df_out["const_pass"]).sum())

    print(f"\n{'='*60}")
    print(f"CONSTRAINT ADEQUACY: {constraint_label}  (α={alpha})")
    print(f"{'='*60}")
    print(f"  Full model passes (both conditions): {n_full_pass}/{n}")
    print(f"  Constrained model passes (joint)  : {n_const_pass}/{n}")
    print(f"  Newly rejected by constraint      : {n_lost}  "
          f"(passed full, fail constrained)")
    if n_gained:
        print(f"  Newly accepted by constraint      : {n_gained}  "
              f"(failed full, pass constrained — constraint has more df)")
    print(f"{'='*60}")

    return df_out


# =============================================================================
# Cross-Model Comparison
# =============================================================================

def compare_model_fits(model_results_dict,
                       signal_trials=TRIALS_PER_COND, noise_trials=TRIALS_PER_COND,
                       criteria=("G2", "AIC", "BIC"),
                       joint=False):
    """
    Compare several fitted models (e.g. UVSD, DPSD, Gumbel) across participants
    and conditions, using goodness-of-fit (G²) and information criteria (AIC, BIC).

    Parameters
    ----------
    model_results_dict : dict
        {model_name: per_subject_results}, where each value is the output of
        fit_per_subject_by_condition (a list of per-subject dicts, each holding
        'neutral'/'negative' -> {'params','G2','df','p','logL'}).
    signal_trials, noise_trials : int
        Trials per subject per condition. Used only for BIC's sample size
        (n = signal_trials + noise_trials).
    criteria : tuple
        Which metrics to tally winners for. Default ('G2','AIC','BIC').

    Metrics (LOWER = better fit for all three)
    ------------------------------------------
    G2   : deviance vs the saturated model (~chi-square); large G2 => poor absolute fit.
    p    : p-value of the G2 test; p < .05 => model rejected (fits worse than saturated).
    AIC  : 2k - 2*logL           — penalizes the number of parameters k.
    BIC  : k*ln(n) - 2*logL      — heavier, sample-size-scaled complexity penalty.
    A model "wins" a participant when it has the lowest metric for that participant.
    (AIC/BIC are for RELATIVE comparison across models on the same data; the dropped
    multinomial constant is identical across models, so differences are valid.)

    Returns
    -------
    summary          : {metric: {model: #participant-wins}} plus 'failed_fits' and
                       'rejected_fits' counts. Winners are pooled across conditions.
    df_all           : tidy DataFrame, one row per (model, subject, condition), with
                       columns G2/AIC/BIC/p/params/fit_failed/rejected_fit.
    prop_df          : per-model proportion of failed and rejected fits.
    success_summary  : winners counted among successful & non-rejected fits only.
    per_condition    : {condition: {metric: {model: #wins}, 'failed_fits':...,
                       'rejected_fits':...}} — the by-condition breakdown.
    """
    rows = []
    all_models = list(model_results_dict.keys())

    all_subjects, all_conditions = set(), set()
    for results in model_results_dict.values():
        for subj in results:
            all_subjects.add(subj["subject"])
            for cond in ["neutral", "negative"]:
                if cond in subj:
                    all_conditions.add(cond)
    all_conditions = sorted(all_conditions)

    if joint:
        # ---- JOINT MODE: one row per (model, subject); G2/df/p from "joint" key ----
        n_joint = 2 * (signal_trials + noise_trials)   # total obs across both conditions
        for model_name, results in model_results_dict.items():
            for sid in all_subjects:
                subj_data = next((r for r in results if r["subject"] == sid), None)
                if subj_data is None:
                    rows.append({
                        "subject": sid, "model": model_name,
                        "G2": np.nan, "AIC": np.nan, "BIC": np.nan, "p": np.nan,
                        "params": None, "fit_failed": 1, "rejected_fit": 0
                    })
                    continue

                # Use pre-computed joint key if available; otherwise sum conditions
                if "joint" in subj_data:
                    G2 = subj_data["joint"]["G2"]
                    p  = subj_data["joint"]["p"]
                else:
                    G2 = sum(subj_data[c]["G2"] for c in all_conditions if c in subj_data)
                    p  = 1 - chi2.cdf(G2, sum(subj_data[c]["df"] for c in all_conditions if c in subj_data))

                logL = sum(subj_data[c]["logL"] for c in all_conditions if c in subj_data)
                k    = sum(len(subj_data[c]["params"]) for c in all_conditions if c in subj_data)
                AIC  = 2*k - 2*logL
                BIC  = np.log(n_joint)*k - 2*logL

                rows.append({
                    "subject": sid, "model": model_name,
                    "G2": G2, "AIC": AIC, "BIC": BIC, "p": p,
                    "params": k,
                    "fit_failed":   int((not np.isfinite(G2)) or np.isnan(logL)),
                    "rejected_fit": int(p < 0.05)
                })

        df = pd.DataFrame(rows)
        if df.empty:
            print("[Error] No fits found.")
            return {}, pd.DataFrame(), pd.DataFrame(), {}, {}

        total_participants = df["subject"].nunique()
        total_fits         = total_participants   # one joint fit per subject

        # Winners per participant
        summary = {}
        for metric in criteria:
            valid    = df.dropna(subset=[metric])
            best_idx = valid.groupby("subject")[metric].idxmin()
            summary[metric] = (valid.loc[best_idx, "model"]
                               .value_counts().reindex(all_models, fill_value=0).to_dict())

        failed_counts   = df.groupby("model")["fit_failed"].sum().reindex(all_models, fill_value=0).to_dict()
        rejected_counts = df.groupby("model")["rejected_fit"].sum().reindex(all_models, fill_value=0).to_dict()
        summary["failed_fits"]   = failed_counts
        summary["rejected_fits"] = rejected_counts

        proportions = {
            m: {"failed_prop":   failed_counts[m]   / total_fits,
                "rejected_prop": rejected_counts[m] / total_fits}
            for m in all_models
        }

        # Winners among successful & non-rejected fits only
        df_success = df[(df["fit_failed"] == 0) & (df["rejected_fit"] == 0)].copy()
        success_summary = {}
        for metric in criteria:
            if df_success.empty:
                success_summary[metric] = {m: 0 for m in all_models}
            else:
                valid = df_success.dropna(subset=[metric])
                best_idx = valid.groupby("subject")[metric].idxmin()
                success_summary[metric] = (valid.loc[best_idx, "model"]
                                           .value_counts().reindex(all_models, fill_value=0).to_dict())

        # Mean/median G2 per model
        g2_stats = df.groupby("model")["G2"].agg(
            mean_G2=lambda x: np.nanmean(x) if x.notna().any() else np.nan,
            median_G2=lambda x: np.nanmedian(x) if x.notna().any() else np.nan,
        ).reindex(all_models)

        def _wins_table(d):
            return pd.DataFrame({m: d[m] for m in criteria}).reindex(all_models).fillna(0).astype(int)

        print("\n" + "=" * 70)
        print("CROSS-MODEL COMPARISON  (joint GOF across conditions)")
        print("=" * 70)
        print(f"Models       : {', '.join(all_models)}")
        print(f"Participants : {total_participants}  |  Conditions fitted jointly: {', '.join(all_conditions)}")
        print(f"Fits / model : {total_fits}  (1 joint fit per participant)")
        print("\nMetrics (LOWER = better for all three):")
        print("  G2   joint deviance across both conditions; large G2 = poor absolute fit")
        print("  p    p-value of joint G2 test; p < .05  ->  model REJECTED")
        print(f"  AIC  = 2k - 2*logL          (k = #params across both conditions)")
        print(f"  BIC  = k*ln(n) - 2*logL     (n = {n_joint} = total obs across both conditions)")
        print("  Table entries = # participants for which a model had the LOWEST metric ('wins').")

        print("\n--- Best model per participant (joint GOF) ---")
        print(_wins_table(summary).to_string())

        print("\n--- Mean and Median joint G2 per model ---")
        print(g2_stats.round(3).to_string())
        print("  (NaN = all fits failed; lower G2 = better absolute fit)")

        print("\n--- Fit quality per model (joint, over all participants) ---")
        fq = pd.DataFrame({
            "failed":        failed_counts,
            "rejected":      rejected_counts,
            "failed_prop":   {m: proportions[m]["failed_prop"]   for m in all_models},
            "rejected_prop": {m: proportions[m]["rejected_prop"] for m in all_models},
        }).reindex(all_models)
        print(fq.round(3).to_string())

        print("\n--- Best model per participant (successful & non-rejected fits only) ---")
        print(_wins_table(success_summary).to_string())
        print("=" * 70)

        prop_df = pd.DataFrame(proportions).T.round(3)
        return summary, df, prop_df, success_summary, {}

    # ---- STANDARD (per-condition) MODE ----
    for model_name, results in model_results_dict.items():
        for sid in all_subjects:
            subj_data = next((r for r in results if r["subject"] == sid), None)
            for cond in all_conditions:
                if subj_data is None or cond not in subj_data:
                    rows.append({
                        "subject": sid, "condition": cond, "model": model_name,
                        "G2": np.nan, "AIC": np.nan, "BIC": np.nan, "p": np.nan,
                        "params": None, "fit_failed": 1, "rejected_fit": 0
                    })
                    continue

                res  = subj_data[cond]
                G2   = res["G2"]
                k    = len(res["params"])
                logL = res["logL"]
                n    = signal_trials + noise_trials   # total observations for BIC
                AIC  = 2*k - 2*logL
                BIC  = np.log(n)*k - 2*logL
                p    = res["p"]

                rows.append({
                    "subject": sid, "condition": cond, "model": model_name,
                    "G2": G2, "AIC": AIC, "BIC": BIC, "p": p,
                    "params": res["params"],
                    "fit_failed":    int((not np.isfinite(G2)) or np.isnan(logL)),
                    "rejected_fit":  int(p < 0.05)
                })

    df = pd.DataFrame(rows)
    if df.empty:
        print("[Error] No fits found.")
        return {}, pd.DataFrame(), pd.DataFrame(), {}, {}

    # ---- (1) winners per participant, pooled across conditions ----
    df_grouped = (
        df.groupby(["subject", "model"], dropna=False)
          .agg({"G2": "mean", "AIC": "mean", "BIC": "mean",
                "fit_failed": "sum", "rejected_fit": "sum"})
          .reset_index()
    )
    summary = {}
    for metric in criteria:
        valid    = df_grouped.dropna(subset=[metric])
        best_idx = valid.groupby("subject")[metric].idxmin()
        summary[metric] = (valid.loc[best_idx, "model"]
                           .value_counts().reindex(all_models, fill_value=0).to_dict())

    total_participants = df["subject"].nunique()
    total_conditions   = total_participants * len(all_conditions)

    failed_counts   = df.groupby("model")["fit_failed"].sum().reindex(all_models, fill_value=0).to_dict()
    rejected_counts = df.groupby("model")["rejected_fit"].sum().reindex(all_models, fill_value=0).to_dict()
    summary["failed_fits"]   = failed_counts
    summary["rejected_fits"] = rejected_counts

    proportions = {
        m: {"failed_prop":   failed_counts[m]   / total_conditions,
            "rejected_prop": rejected_counts[m] / total_conditions}
        for m in all_models
    }

    # ---- (2) winners per participant WITHIN each condition ----
    per_condition = {}
    for cond in all_conditions:
        dfc = df[df["condition"] == cond]
        cond_out = {}
        for metric in criteria:
            valid = dfc.dropna(subset=[metric])
            if valid.empty:
                cond_out[metric] = {m: 0 for m in all_models}
            else:
                best_idx = valid.groupby("subject")[metric].idxmin()
                cond_out[metric] = (valid.loc[best_idx, "model"]
                                    .value_counts().reindex(all_models, fill_value=0).to_dict())
        cond_out["failed_fits"]   = dfc.groupby("model")["fit_failed"].sum().reindex(all_models, fill_value=0).to_dict()
        cond_out["rejected_fits"] = dfc.groupby("model")["rejected_fit"].sum().reindex(all_models, fill_value=0).to_dict()
        # Mean / median G2 per model (NaN rows excluded — failed fits)
        g2_stats = dfc.groupby("model")["G2"].agg(
            mean_G2=lambda x: np.nanmean(x) if x.notna().any() else np.nan,
            median_G2=lambda x: np.nanmedian(x) if x.notna().any() else np.nan,
        ).reindex(all_models)
        cond_out["mean_G2"]   = g2_stats["mean_G2"].to_dict()
        cond_out["median_G2"] = g2_stats["median_G2"].to_dict()
        per_condition[cond] = cond_out

    # ---- (3) winners among successful & non-rejected fits only ----
    df_success = df[(df["fit_failed"] == 0) & (df["rejected_fit"] == 0)].copy()
    df_success_grouped = (
        df_success.groupby(["subject", "model"])
                  .agg({"G2": "mean", "AIC": "mean", "BIC": "mean"})
                  .reset_index()
    )
    success_summary = {}
    for metric in criteria:
        if df_success_grouped.empty:
            success_summary[metric] = {m: 0 for m in all_models}
        else:
            best_idx = df_success_grouped.groupby("subject")[metric].idxmin()
            success_summary[metric] = (df_success_grouped.loc[best_idx, "model"]
                                       .value_counts().reindex(all_models, fill_value=0).to_dict())

    # ---- printed report ----
    def _wins_table(d):
        return pd.DataFrame({m: d[m] for m in criteria}).reindex(all_models).fillna(0).astype(int)

    print("\n" + "=" * 70)
    print("CROSS-MODEL COMPARISON")
    print("=" * 70)
    print(f"Models       : {', '.join(all_models)}")
    print(f"Participants : {total_participants}    Conditions: {', '.join(all_conditions)}")
    print(f"Fits / model : {total_conditions}  ({total_participants} participants x {len(all_conditions)} conditions)")
    print("\nMetrics (LOWER = better for all three):")
    print("  G2   deviance vs the saturated model (~chi-square); large G2 = poor absolute fit")
    print("  p    p-value of the G2 test; p < .05  ->  model REJECTED (fits worse than saturated)")
    print("  AIC  = 2k - 2*logL          (k = #params); complexity penalty, favors prediction")
    print("  BIC  = k*ln(n) - 2*logL     (n = signal+noise trials); heavier penalty, favors parsimony")
    print("  fit_failed    optimizer did not converge (metric = NaN)")
    print("  rejected_fit  GOF test rejected the model (p < .05)")
    print("  Table entries below = # participants for which a model had the LOWEST metric ('wins').")

    print("\n--- Best model per participant (pooled across conditions) ---")
    print(_wins_table(summary).to_string())

    print("\n--- Best model per participant, BY CONDITION ---")
    for cond in all_conditions:
        print(f"  [{cond}]  (n={total_participants} participants)")
        print("  " + _wins_table(per_condition[cond]).to_string().replace("\n", "\n  "))

    print("\n--- Mean and Median G2 per model per condition ---")
    g2_rows = []
    for cond in all_conditions:
        for m in all_models:
            g2_rows.append({
                "condition": cond,
                "model":     m,
                "mean_G2":   per_condition[cond]["mean_G2"].get(m, np.nan),
                "median_G2": per_condition[cond]["median_G2"].get(m, np.nan),
            })
    g2_df = pd.DataFrame(g2_rows).set_index(["condition", "model"])
    print(g2_df.round(3).to_string())
    print("  (NaN = all fits failed in that cell; lower G2 = better absolute fit)")

    print("\n--- Fit quality per model (over all subject x condition fits) ---")
    fq = pd.DataFrame({
        "failed":        failed_counts,
        "rejected":      rejected_counts,
        "failed_prop":   {m: proportions[m]["failed_prop"]   for m in all_models},
        "rejected_prop": {m: proportions[m]["rejected_prop"] for m in all_models},
    }).reindex(all_models)
    print(fq.round(3).to_string())

    print("\n--- Fit quality per model, BY CONDITION ---")
    for cond in all_conditions:
        dfc = df[df["condition"] == cond]
        n_fits_cond = total_participants
        fc = per_condition[cond]["failed_fits"]
        rc = per_condition[cond]["rejected_fits"]
        fq_cond = pd.DataFrame({
            "failed":        fc,
            "rejected":      rc,
            "failed_prop":   {m: fc[m] / n_fits_cond for m in all_models},
            "rejected_prop": {m: rc[m] / n_fits_cond for m in all_models},
        }).reindex(all_models)
        print(f"  [{cond}]  (n={n_fits_cond} fits)")
        print("  " + fq_cond.round(3).to_string().replace("\n", "\n  "))

    print("\n--- Best model per participant (successful & non-rejected fits only) ---")
    print(_wins_table(success_summary).to_string())
    print("=" * 70)

    prop_df = pd.DataFrame(proportions).T.round(3)
    return summary, df, prop_df, success_summary, per_condition


# =============================================================================
# Comparison Results Analysis
# =============================================================================

def analyze_comparison_results(
    comparison_results,
    model='uvsd',
    alpha=0.05,
    verbose=True
):
    """
    Summarize the output of run_comparison_chunks.

    Parameters
    ----------
    comparison_results : list of dicts
        Output of run_comparison_chunks. Each dict must have:
        'pval', 'stat', 'cond1', 'cond2'  (and optionally 'shared').
    model  : 'uvsd' | 'gumbel'  — determines parameter layout (mu,sigma,crits vs mu,crits)
    alpha  : float  — significance threshold (default 0.05)
    verbose: bool

    Returns
    -------
    dict with keys:
        sig_proportion        — proportion of chunks with pval < alpha
        mean_stat, se_stat    — test statistic (ΔG² or LR) across chunks
        cond1_params          — {param_name: {'mean': ..., 'se': ...}}
        cond2_params          — same for condition 2
        crit_diff             — per-criterion {mean, se} of (cond1 - cond2)
        mean_all_crit_diff    — mean of all per-criterion differences
        se_all_crit_diff      — SE of that overall mean
        middle_crit_diff      — {mean, se} for the middle criterion difference
    """
    if not comparison_results:
        raise ValueError("comparison_results is empty.")

    # ── detect parameter structure ──────────────────────────────────────────
    first_cond1 = comparison_results[0]['cond1']
    n_params = len(first_cond1)

    shared0 = comparison_results[0].get('shared', None)
    if isinstance(shared0, dict) and 'crit1' in shared0:
        # share_da UVSD: shared is a dict with explicit crit1/crit2 lists
        n_crit    = len(shared0['crit1'])
        has_sigma = True
    else:
        has_sigma = (model == 'uvsd')
        n_crit    = n_params - (2 if has_sigma else 1)

    mid_idx = n_crit // 2   # middle criterion index (0-based within criteria slice)

    # ── collect per-chunk arrays ────────────────────────────────────────────
    pvals = np.array([r['pval'] for r in comparison_results])
    stats = np.array([r['stat'] for r in comparison_results])

    def _ms(arr):
        arr = np.asarray(arr, float)
        n   = len(arr)
        m   = float(np.mean(arr))
        se  = float(np.std(arr, ddof=1) / np.sqrt(n))
        t   = float(norm.ppf(1 - alpha / 2)) if n >= 30 else float(__import__('scipy.stats', fromlist=['t']).t.ppf(1 - alpha / 2, df=n - 1))
        return {'mean': m, 'se': se, 'ci_low': m - t * se, 'ci_high': m + t * se}

    # ── full model parameters per condition ─────────────────────────────────
    crit_offset = 2 if has_sigma else 1

    mu1    = np.array([r['cond1'][0]            for r in comparison_results])
    mu2    = np.array([r['cond2'][0]            for r in comparison_results])
    crits1 = np.array([r['cond1'][crit_offset:] for r in comparison_results])
    crits2 = np.array([r['cond2'][crit_offset:] for r in comparison_results])

    param_arrays_c1 = {'mu': mu1}
    param_arrays_c2 = {'mu': mu2}
    if has_sigma:
        param_arrays_c1['sigma'] = np.array([r['cond1'][1] for r in comparison_results])
        param_arrays_c2['sigma'] = np.array([r['cond2'][1] for r in comparison_results])
    for i in range(n_crit):
        param_arrays_c1[f'crit{i+1}'] = crits1[:, i]
        param_arrays_c2[f'crit{i+1}'] = crits2[:, i]

    if has_sigma:
        da1 = mu1 * np.sqrt(2 * param_arrays_c1['sigma'] ** 2 / (1 + param_arrays_c1['sigma'] ** 2))
        da2 = mu2 * np.sqrt(2 * param_arrays_c2['sigma'] ** 2 / (1 + param_arrays_c2['sigma'] ** 2))
        param_arrays_c1['d_a'] = da1
        param_arrays_c2['d_a'] = da2

    cond1_params = {k: _ms(v) for k, v in param_arrays_c1.items()}
    cond2_params = {k: _ms(v) for k, v in param_arrays_c2.items()}

    # ── constrained model parameters ────────────────────────────────────────
    shared_params = {}
    shared0 = comparison_results[0].get('shared', None)

    if isinstance(shared0, dict):
        # All comparison functions now return a structured dict. Keys present
        # depend on the model/constraint: d_a (share_da only), sigma1/sigma2
        # (UVSD only), and always mu1/mu2 + crit1/crit2 lists. Read by key, so
        # the layout is never guessed.
        def _col(key):
            return _ms([r['shared'][key] for r in comparison_results])
        if 'd_a' in shared0:
            shared_params['d_a'] = _col('d_a')
        shared_params['mu1'] = _col('mu1')
        shared_params['mu2'] = _col('mu2')
        if 'sigma1' in shared0:
            shared_params['sigma1'] = _col('sigma1')
            shared_params['sigma2'] = _col('sigma2')
        if 'da1' in shared0:
            shared_params['da1'] = _col('da1')
            shared_params['da2'] = _col('da2')
        n_crit_shared = len(shared0['crit1'])
        for i in range(n_crit_shared):
            shared_params[f'crit1_{i+1}'] = _ms([r['shared']['crit1'][i] for r in comparison_results])
            shared_params[f'crit2_{i+1}'] = _ms([r['shared']['crit2'][i] for r in comparison_results])

    elif isinstance(shared0, (list, np.ndarray)):
        # Fallback for legacy flat-list results: report each shared parameter
        # positionally without guessing which dimension was shared.
        sv = np.array([r['shared'] for r in comparison_results])
        for idx in range(sv.shape[1]):
            shared_params[f'shared_p{idx+1}'] = _ms(sv[:, idx])

    # ── criterion differences (cond1 − cond2, full model) ──────────────────
    crit_diffs          = crits1 - crits2
    crit_diff           = {f'crit{i+1}': _ms(crit_diffs[:, i]) for i in range(n_crit)}
    per_chunk_mean_diff = crit_diffs.mean(axis=1)
    all_crit_diff       = _ms(per_chunk_mean_diff)
    middle_crit_diff    = _ms(crit_diffs[:, mid_idx])

    # d_a differences — full model (cond1 − cond2)
    da_diff_full = _ms(da1 - da2) if has_sigma else None

    # d_a differences for the constrained model when per-condition da is available
    da_diff_shared     = None  # da1_shared − da2_shared  (sensitivity gap under constraint)
    da_model_diff_c1   = None  # da1_shared − da1_full    (how constraint shifts cond1 estimate)
    da_model_diff_c2   = None  # da2_shared − da2_full    (how constraint shifts cond2 estimate)

    if has_sigma and isinstance(shared0, dict) and 'da1' in shared0:
        sda1 = np.array([r['shared']['da1'] for r in comparison_results])
        sda2 = np.array([r['shared']['da2'] for r in comparison_results])
        da_diff_shared   = _ms(sda1 - sda2)
        da_model_diff_c1 = _ms(sda1 - da1)
        da_model_diff_c2 = _ms(sda2 - da2)

    # ── split by preference (sig = prefer full; nonsig = prefer constrained) ──
    sig_mask   = pvals < alpha
    nonsig_mask = ~sig_mask

    def _summarise_subset(mask, rs):
        """Compute the same parameter summaries for a subset of chunks."""
        if mask.sum() == 0:
            return None
        sub = [r for r, m in zip(rs, mask) if m]
        _mu1    = np.array([r['cond1'][0]            for r in sub])
        _mu2    = np.array([r['cond2'][0]            for r in sub])
        _crits1 = np.array([r['cond1'][crit_offset:] for r in sub])
        _crits2 = np.array([r['cond2'][crit_offset:] for r in sub])

        _c1 = {'mu': _mu1}
        _c2 = {'mu': _mu2}
        if has_sigma:
            _c1['sigma'] = np.array([r['cond1'][1] for r in sub])
            _c2['sigma'] = np.array([r['cond2'][1] for r in sub])
        for i in range(n_crit):
            _c1[f'crit{i+1}'] = _crits1[:, i]
            _c2[f'crit{i+1}'] = _crits2[:, i]
        if has_sigma:
            _da1 = _mu1 * np.sqrt(2 * _c1['sigma']**2 / (1 + _c1['sigma']**2))
            _da2 = _mu2 * np.sqrt(2 * _c2['sigma']**2 / (1 + _c2['sigma']**2))
            _c1['d_a'] = _da1
            _c2['d_a'] = _da2

        _cdiffs = _crits1 - _crits2
        out = {
            'n':            int(mask.sum()),
            'cond1_params': {k: _ms(v) for k, v in _c1.items()},
            'cond2_params': {k: _ms(v) for k, v in _c2.items()},
            'crit_diff':    {f'crit{i+1}': _ms(_cdiffs[:, i]) for i in range(n_crit)},
            'all_crit_diff': _ms(_cdiffs.mean(axis=1)),
        }
        if has_sigma:
            out['da_diff_full'] = _ms(_da1 - _da2)
        return out

    by_preference = {
        'prefer_full':        _summarise_subset(sig_mask,    comparison_results),
        'prefer_constrained': _summarise_subset(nonsig_mask, comparison_results),
    }

    result = {
        'sig_proportion':    float(np.mean(pvals < alpha)),
        'n_chunks':          len(comparison_results),
        'stat':              _ms(stats),
        'shared_params':     shared_params,
        'cond1_params':      cond1_params,
        'cond2_params':      cond2_params,
        'da_diff_full':      da_diff_full,
        'da_diff_shared':    da_diff_shared,
        'da_model_diff_c1':  da_model_diff_c1,
        'da_model_diff_c2':  da_model_diff_c2,
        'crit_diff':         crit_diff,
        'all_crit_diff':     all_crit_diff,
        'middle_crit_diff':  middle_crit_diff,
        'by_preference':     by_preference,
    }

    if verbose:
        n = len(comparison_results)
        sig_n = int(round(result['sig_proportion'] * n))
        ci_pct = f"{int((1-alpha)*100)}%"

        def _fmt(ms):
            return (f"mean={ms['mean']:>7.3f}  SE={ms['se']:.3f}  "
                    f"{ci_pct} CI=[{ms['ci_low']:.3f}, {ms['ci_high']:.3f}]")

        def _print_group(label, grp):
            if grp is None:
                print(f"  (no chunks in this group)")
                return
            print(f"  n={grp['n']}")
            print(f"  Cond1 params:")
            for pname, ms in grp['cond1_params'].items():
                print(f"    {pname:<10}  {_fmt(ms)}")
            print(f"  Cond2 params:")
            for pname, ms in grp['cond2_params'].items():
                print(f"    {pname:<10}  {_fmt(ms)}")
            if 'da_diff_full' in grp:
                print(f"  d_a diff (Cond1−Cond2):  {_fmt(grp['da_diff_full'])}")
            print(f"  Criterion diffs (Cond1−Cond2):")
            for cname, ms in grp['crit_diff'].items():
                mid_marker = " ← middle" if cname == f'crit{mid_idx+1}' else ""
                print(f"    {cname:<10}  {_fmt(ms)}{mid_marker}")
            print(f"    {'all_crit':<10}  {_fmt(grp['all_crit_diff'])}")

        print(f"\n{'='*60}")
        print(f"Comparison Analysis  (n_chunks={n}, alpha={alpha})")
        print(f"{'='*60}")
        print(f"Significant chunks : {sig_n}/{n}  ({result['sig_proportion']*100:.1f}%)")
        print(f"Mean test stat     : {_fmt(result['stat'])}")

        if shared_params:
            print(f"\n--- Constrained Model Parameters ---")
            for pname, ms in shared_params.items():
                print(f"  {pname:<16}  {_fmt(ms)}")

        print(f"\n--- Full Model Parameters: Condition 1 ---")
        for pname, ms in cond1_params.items():
            print(f"  {pname:<10}  {_fmt(ms)}")

        print(f"\n--- Full Model Parameters: Condition 2 ---")
        for pname, ms in cond2_params.items():
            print(f"  {pname:<10}  {_fmt(ms)}")

        if result['da_diff_full'] is not None:
            print(f"\n--- d_a Difference (Cond1 − Cond2) ---")
            print(f"  {'full model':<20}  {_fmt(result['da_diff_full'])}")
            if result['da_diff_shared'] is not None:
                print(f"  {'constrained model':<20}  {_fmt(result['da_diff_shared'])}")

        if result['da_model_diff_c1'] is not None:
            print(f"\n--- d_a Shift: Constrained − Full (per condition) ---")
            print(f"  {'cond1 shift':<20}  {_fmt(result['da_model_diff_c1'])}")
            print(f"  {'cond2 shift':<20}  {_fmt(result['da_model_diff_c2'])}")

        print(f"\n--- Criterion Differences (Cond1 − Cond2, Full Model) ---")
        for cname, ms in crit_diff.items():
            mid_marker = " ← middle" if cname == f'crit{mid_idx+1}' else ""
            print(f"  {cname:<10}  {_fmt(ms)}{mid_marker}")
        print(f"  {'all_crit':<10}  {_fmt(result['all_crit_diff'])}  (mean across all criteria)")

        print(f"\n--- By Preference: Prefer Full Model (p < {alpha}, n={sig_n}) ---")
        _print_group('prefer_full', by_preference['prefer_full'])

        nonsig_n = n - sig_n
        print(f"\n--- By Preference: Prefer Constrained Model (p >= {alpha}, n={nonsig_n}) ---")
        _print_group('prefer_constrained', by_preference['prefer_constrained'])

        print(f"{'='*60}")

    return result


# =============================================================================
# Pipeline / High-Level API
# =============================================================================

def run_gof_chunks(
    roc_neut, roc_neg,
    model='uvsd',
    chunk_size=1,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    verbose=True
):
    """
    Run goodness-of-fit tests on aggregated chunks of subjects.

    For chunk_size=1 this is equivalent to per-subject GOF (subject by subject).
    Larger chunk sizes aggregate data within the chunk before fitting.

    Parameters
    ----------
    model         : 'uvsd' | 'dpsd' | 'gumbel'
    chunk_size    : int   — number of subjects per chunk
    signal_trials : int   — trials per subject in the signal condition
    noise_trials  : int   — trials per subject in the noise condition
    verbose       : bool

    Returns
    -------
    list of dicts with keys: chunk, start, end, G2_neut, p_neut, G2_neg, p_neg
    """
    _GOF_CFG = {
        'uvsd': dict(
            loss_fn=UVSDT_loss_non_cumulative,
            loss_kw=dict(fix_sigma_ratio=False),
            get_x0=lambda k: [1.0, 0.8] + _init_criteria(k),
            get_bnds=lambda k: [(0, 5), (0.1, 3.0)] + [(-5, 5)] * k,
        ),
        'dpsd': dict(
            loss_fn=DPSD_loss_non_cumulative,
            loss_kw=dict(fix_sigma_ratio=True),
            get_x0=lambda k: [1.0, 0.5] + _init_criteria(k),
            get_bnds=lambda k: [(0, 5), (0.01, 0.99)] + [(-5, 5)] * k,
        ),
        'gumbel': dict(
            loss_fn=GumbelSDT_loss_non_cumulative,
            loss_kw=dict(fix_scale=True),
            get_x0=lambda k: [1.0] + _init_criteria(k),
            get_bnds=lambda k: [(0, 5)] + [(-5, 5)] * k,
        ),
    }
    if model not in _GOF_CFG:
        raise ValueError(f"Unknown model '{model}'. Choose 'uvsd', 'dpsd', or 'gumbel'.")

    cfg        = _GOF_CFG[model]
    loss_fn    = cfg['loss_fn']
    loss_kw    = cfg['loss_kw']
    get_x0     = cfg['get_x0']
    get_bnds   = cfg['get_bnds']

    n_subjects = len(roc_neut)
    n_chunks   = math.ceil(n_subjects / chunk_size)

    if n_subjects % chunk_size != 0:
        print(f"[Warning] chunk_size={chunk_size} does not evenly divide {n_subjects} subjects. "
              f"Last chunk has {n_subjects % chunk_size} subjects.")

    opt_fail = {'neut': 0, 'neg': 0}
    sig_count = {'neut': 0, 'neg': 0}
    gof_results = []

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end   = min(start + chunk_size, n_subjects)

        chunk_neut = roc_neut[start:end]
        chunk_neg  = roc_neg[start:end]

        total_sig = signal_trials * len(chunk_neut)
        total_nse = noise_trials  * len(chunk_neut)

        roc_agg_neut, _, _ = _aggregate_roc(chunk_neut, signal_trials, noise_trials)
        roc_agg_neg,  _, _ = _aggregate_roc(chunk_neg,  signal_trials, noise_trials)
        roc_agg_neut["subject"] = f"agg_neut_{chunk_idx}"
        roc_agg_neg["subject"]  = f"agg_neg_{chunk_idx}"

        n_crit = len(roc_agg_neut['hit_rates'])
        x0     = get_x0(n_crit)
        bnds   = get_bnds(n_crit)

        chunk_result = {'chunk': chunk_idx, 'start': start, 'end': end}

        for cond_label, roc_agg in [('neut', roc_agg_neut), ('neg', roc_agg_neg)]:
            fun = partial(loss_fn, roc_data=[roc_agg],
                          signal_trials=total_sig, noise_trials=total_nse,
                          use_G2=False, **loss_kw)
            res = minimize(fun, x0, bounds=bnds, method='L-BFGS-B', options={'maxls': 50})

            if not res.success:
                opt_fail[cond_label] += 1
                chunk_result[f'G2_{cond_label}'] = np.nan
                chunk_result[f'p_{cond_label}']  = np.nan
            else:
                G2   = loss_fn(res.x, [roc_agg],
                               signal_trials=total_sig, noise_trials=total_nse,
                               use_G2=True, **loss_kw)
                df_v = ((n_crit + 1) * 2) - 2 - len(res.x)
                p_v  = 1 - chi2.cdf(G2, df_v)
                chunk_result[f'G2_{cond_label}'] = G2
                chunk_result[f'p_{cond_label}']  = p_v
                if p_v < 0.05:
                    sig_count[cond_label] += 1

        gof_results.append(chunk_result)

    if verbose:
        print(f"\n=== GOF Results ({model.upper()}, chunk_size={chunk_size}, "
              f"signal_trials={signal_trials}, noise_trials={noise_trials}) ===")
        print(f"Total chunks : {n_chunks}")
        print(f"Neutral  — opt failures: {opt_fail['neut']}, significant misfits (p<.05): {sig_count['neut']}")
        print(f"Negative — opt failures: {opt_fail['neg']}, significant misfits (p<.05): {sig_count['neg']}")
        for r in gof_results:
            p_n = f"{r['p_neut']:.3f}" if not np.isnan(r['p_neut']) else "NaN"
            p_g = f"{r['p_neg']:.3f}"  if not np.isnan(r['p_neg'])  else "NaN"
            G2_n = f"{r['G2_neut']:.2f}" if not np.isnan(r['G2_neut']) else "NaN"
            G2_g = f"{r['G2_neg']:.2f}"  if not np.isnan(r['G2_neg'])  else "NaN"
            print(f"  Chunk {r['chunk']:>3} [{r['start']:>4}:{r['end']:>4}]: "
                  f"Neu G²={G2_n} (p={p_n}), "
                  f"Neg G²={G2_g} (p={p_g})")

    return gof_results


def run_comparison_chunks(
    roc_neut, roc_neg,
    model='uvsd',
    chunk_size=960,
    aggregated=False,
    share_mu=False,
    share_sigma_ratio=False,
    share_criteria=False,
    share_da=False,
    full_in_da=False,
    joint=False,
    signal_trials=TRIALS_PER_COND,
    noise_trials=TRIALS_PER_COND,
    use_G2=True,
    verbose=True
):
    """
    Run shared-vs-full model comparison across chunks of subjects.

    Parameters
    ----------
    model          : 'uvsd' | 'gumbel'  (DPSD comparison not implemented)
    chunk_size     : int   — subjects per chunk (use len(roc_neut) for one global test)
    aggregated     : bool  — if True, aggregate counts within chunk before fitting
    share_mu       : bool  — constrain μ to be equal across conditions
    share_sigma_ratio : bool — constrain σ_ratio to be equal (UVSD only)
    share_criteria : bool  — constrain criteria to be equal across conditions
    share_da       : bool  — constrain d_a = μ√(2σ²/(1+σ²)) equal; σ free (UVSD only, df=1)
    full_in_da     : bool  — fit the FULL model in (d_a, σ) coords for exact nesting
                             with share_da (UVSD only; invariant, does not change results)
    joint          : bool  — if True, treat the full model as a single joint model across
                             both conditions. Fitting two independent conditions jointly is
                             equivalent to fitting them separately (the optimization separates
                             and ΔG² is identical), so the LRT stat/df/pval are unchanged.
                             When True, the joint full-model GOF (G²_full, df_full, p_full)
                             is stored in each result dict under the 'full_joint' key.
                             Requires use_G2=True.
    signal_trials  : int
    noise_trials   : int
    use_G2         : bool  — use G² statistic (True) or log-likelihood ratio (False)
    verbose        : bool

    Returns
    -------
    list of dicts with keys: chunk, start, end, stat, df, pval, shared, cond1, cond2,
                             and 'full_joint' (dict with G2/df/p) when joint=True.
    """
    if model == 'dpsd':
        raise NotImplementedError("Model comparison for DPSD is not implemented.")
    if model == 'gumbel' and not aggregated:
        raise NotImplementedError("Non-aggregated Gumbel comparison is not implemented. Use aggregated=True.")

    n_subjects = len(roc_neut)
    n_chunks   = math.ceil(n_subjects / chunk_size)

    if n_subjects % chunk_size != 0:
        print(f"[Warning] chunk_size={chunk_size} does not evenly divide {n_subjects} subjects. "
              f"Last chunk has {n_subjects % chunk_size} subjects.")

    results     = []
    sig_chunks  = 0
    sum_stat    = 0.0

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end   = min(start + chunk_size, n_subjects)

        chunk_neut = roc_neut[start:end]
        chunk_neg  = roc_neg[start:end]

        if model == 'uvsd':
            compare_fn = (compare_shared_vs_full_model_g2_aggregated_roc
                          if aggregated else compare_shared_vs_full_model_g2)
            stat, df, pval, res_shared, res1, res2 = compare_fn(
                chunk_neut, chunk_neg,
                share_mu=share_mu,
                share_sigma_ratio=share_sigma_ratio,
                share_criteria=share_criteria,
                share_da=share_da,
                full_in_da=full_in_da,
                signal_trials=signal_trials,
                noise_trials=noise_trials,
                use_G2=use_G2,
                verbose=verbose
            )
        elif model == 'gumbel':
            stat, df, pval, res_shared, res1, res2 = \
                compare_shared_vs_full_model_g2_aggregated_roc_gumbel(
                    chunk_neut, chunk_neg,
                    share_mu=share_mu,
                    share_criteria=share_criteria,
                    signal_trials=signal_trials,
                    noise_trials=noise_trials,
                    use_G2=use_G2,
                    verbose=verbose
                )

        entry = {
            'chunk':  chunk_idx,
            'start':  start,
            'end':    end,
            'stat':   stat,
            'df':     df,
            'pval':   pval,
            'shared': res_shared,
            'cond1':  res1,
            'cond2':  res2,
        }

        if joint:
            if not use_G2:
                print("[Warning] joint=True requires use_G2=True to compute full_joint GOF; skipping.")
            else:
                _fit_fn = {
                    'uvsd':   fit_uvsdt_per_subject_by_condition,
                    'gumbel': fit_gumbel_per_subject_by_condition,
                    'dpsd':   fit_dpsd_per_subject_by_condition,
                }[model]
                if aggregated:
                    # Aggregate chunk into one ROC, fit full model on aggregated data
                    agg1, agg_sig, agg_nse = _aggregate_roc(chunk_neut, signal_trials, noise_trials)
                    agg2, _,       _       = _aggregate_roc(chunk_neg,  signal_trials, noise_trials)
                    agg1["subject"] = agg2["subject"] = "agg"
                    chunk_full = _fit_fn(
                        [agg1], [agg2],
                        joint=True,
                        signal_trials=agg_sig, noise_trials=agg_nse,
                        verbose=False
                    )
                else:
                    # Per-subject fit, sum joint GOF across subjects in the chunk
                    chunk_full = _fit_fn(
                        chunk_neut, chunk_neg,
                        joint=True,
                        signal_trials=signal_trials, noise_trials=noise_trials,
                        verbose=False
                    )
                fj_G2 = sum(r["joint"]["G2"] for r in chunk_full if "joint" in r)
                fj_df = sum(r["joint"]["df"] for r in chunk_full if "joint" in r)
                fj_p  = 1 - chi2.cdf(fj_G2, fj_df)
                entry['full_joint'] = {"G2": fj_G2, "df": fj_df, "p": fj_p}
                if verbose:
                    print(f"  Full model (joint): G²={fj_G2:.2f}, df={fj_df}, p={fj_p:.4f}")

        results.append(entry)
        if pval < 0.05:
            sig_chunks += 1
        sum_stat += stat

    print(f"\n=== Comparison Summary ({model.upper()}, chunk_size={chunk_size}, "
          f"aggregated={aggregated}, signal_trials={signal_trials}, noise_trials={noise_trials}) ===")
    print(f"Total subjects     : {n_subjects}")
    print(f"Number of chunks   : {n_chunks}")
    print(f"Significant (p<.05): {sig_chunks} / {n_chunks}")
    print(f"Mean test statistic: {sum_stat / n_chunks:.2f}")

    return results


# =============================================================================
# Data Preparation
# =============================================================================

_EXP = _os.environ.get("MLE_EXPERIMENT", "mixed")
_ROOT = _Path(__file__).resolve().parents[2]
_FILES = {"mixed": _ROOT / "Data" / "Experiment 1 - Mixed" / "mixed_ROC_for_analysis.csv",
          "blocked": _ROOT / "Data" / "Experiment 2 - Blocked" / "blocked_ROC_for_analysis.csv"}
_df = pd.read_csv(_FILES[_EXP])
clean_neut_and_neg_rocs_for_da = {}
for _pid, _g in _df.groupby("participant_id", sort=False):
    clean_neut_and_neg_rocs_for_da[_pid] = {
        _r["condition"]: {"roc": {k: (_r[f"hr_{k}"], _r[f"far_{k}"]) for k in (2, 3, 4, 5, 6)}}
        for _, _r in _g.iterrows()}
_n = int(_os.environ.get("MLE_N_SUBJECTS", "0"))
if _n > 0:
    clean_neut_and_neg_rocs_for_da = dict(list(clean_neut_and_neg_rocs_for_da.items())[:_n])

roc_neut, roc_neg = [], []

for sub in clean_neut_and_neg_rocs_for_da:
    for cond in ['Neut', 'Neg']:
        entry = convert_roc_format(clean_neut_and_neg_rocs_for_da[sub][cond], sub)
        if cond == 'Neut':
            roc_neut.append(entry)
        else:
            roc_neg.append(entry)

roc_neut, roc_neg = shuffle_paired_rocs(roc_neut, roc_neg, seed_val=123)


# Choose the trial count for this run and pass it through explicitly.
# NOTE: reassigning the module-level TRIALS_PER_COND does NOT change the
# functions' default args (those were bound at definition time), so the
# value must be passed explicitly to every pipeline call below.
n_trials = 88

comparison_results = run_comparison_chunks(
    roc_neut, roc_neg, model='uvsd',
    chunk_size=1, aggregated=True, share_da=True,
    full_in_da=True,   # fit full model in (d_a, σ) too → exact nesting (set False for native μ,σ)
    signal_trials=n_trials, noise_trials=n_trials,
    verbose=True
)

analysis = analyze_comparison_results(comparison_results, model='uvsd', alpha=0.05)


uvsd_res = fit_per_subject_by_condition(roc_neut, roc_neg, model='uvsd', signal_trials=n_trials, noise_trials=n_trials, verbose=False)
dpsd_res = fit_per_subject_by_condition(roc_neut, roc_neg, model='dpsd', signal_trials=n_trials, noise_trials=n_trials)
gumbel_res = fit_per_subject_by_condition(roc_neut, roc_neg, model='gumbel', signal_trials=n_trials, noise_trials=n_trials)
compare_model_fits({'UVSD': uvsd_res, 'DPSD': dpsd_res, 'Gumbel': gumbel_res})

# GOF and comparison chunks
run_gof_chunks(roc_neut, roc_neg, model='uvsd', chunk_size=1, signal_trials=n_trials, noise_trials=n_trials)

full_results = uvsd_res


# New: test whether the share_da constraint still fits each subject adequately
# OSF fix: the function returns a single DataFrame (summary is printed inside); the original two-value unpacking raised ValueError
results_df = test_constraint_per_subject(
    roc_neut, roc_neg,
    full_model_results=full_results,
    share_da=True,
    signal_trials=n_trials, noise_trials=n_trials,
    alpha=0.05
)
