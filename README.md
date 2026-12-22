# Tackling the Sensitivity-Bias Confound in Measures of Recognition Memory: Evidence from a Natural Bias Manipulation

Data, stimuli, experiment code and analysis scripts.

Archived on Zenodo: [10.5281/zenodo.25504862](https://doi.org/10.5281/zenodo.25504862) (concept DOI; always resolves to the latest version). See `CITATION.cff` for the citation.

## Folder structure
| Folder | Content |
|---|---|
| `Data/Experiment 1 - Mixed/` | Experiment 1 (UK sample, mixed design). `full_data_before_filter.csv`: all trial-level data of all participants who started (before exclusions). `mixed_raw_ROC_response_counts.csv`: raw ROC bins (number of responses 1-6 to old and to new items, per participant and condition). `mixed_ROC_for_analysis.csv`: per-participant, per-condition measures of the 960 retained participants. |
| `Data/Experiment 2 - Blocked/` | Experiment 2 (US sample, blocked design). Same three files (`blocked_raw_ROC_response_counts.csv`, `blocked_ROC_for_analysis.csv`). |
| `Stimuli/` | `stimuli_used_in_experiments.csv` (the 704 words per experiment: 176 per cell of Old/New x Negative/Neutral), word statistics (`All-Words-Stats.xlsx`, `Stat tests.csv`), `Negative_words.csv` (candidate negative-word pool). |
| `Experiment_code/` | jsPsych code of the mixed-design experiment (`Mixed_RandPull_Conf.html`), a rebuilt version of the blocked-design experiment (`Blocked_RandPull_Conf.html`), and the instruction images. Requires the jsPsych library. |
| `scripts/bootstrap_type1_error.py` | Reproduces the Type I error rates (Tables / Figures 2 and 4) from the ROC files. |
| `scripts/appendix_A_model_fitting/MLE_non_cumulative.py` | Appendix A model fitting (UVSD and DPSD per-participant fits; G2 tests; UVSD shared-d_a constraint). Reads the ROC file; `MLE_EXPERIMENT=mixed` or `blocked`; `MLE_N_SUBJECTS=5` for a quick test. Full run fits every participant and may take hours. |
| `scripts/stimulus_selection/` | Scripts used to build and match the word lists (word2vec semantic relatedness; random search over list partitions). |
| `scripts/roc_analysis/roc_analysis.py` | From trial-level data to per-participant ROC points and measures (d_a, d', A', Pr, criterion, c_a, AUC). Reproduces `*_ROC_for_analysis.csv`. Usage: `python scripts/roc_analysis/roc_analysis.py [mixed|blocked]`. |
| `Results/` | Output of `bootstrap_type1_error.py` (5,000 iterations, seed 1). |

## Data dictionary
`full_data_before_filter.csv`: `participant_id` (anonymous), `trial_index`, `Block` (block1 or block2), `stimulus_type` (Old_/New_ + Neg/Neut), `subjectType` (counterbalancing version, 1-4), `stimulus` (word), `response` (1-6 confidence scale), `rt` (ms).

`*_ROC_for_analysis.csv`: one row per participant x condition (`Neg`, `Neut`).
`slope` = zROC slope; `d_a` = d_a with the participant's own slope; `d_a_const_slope` = slope fixed at 0.8; `d_a_dual_slope` = 0.77 (Neut) / 0.83 (Neg); `d_prime`, `a_p` (A'), `hfa` (Pr = H - FA), `criterion` (criterion measure, expressed in d' units), `c_a` (adjusted criterion for the unequal-variance signal detection model) (derived from the ROC points); `p_old_Neg`, `p_old_Neut` = proportion of "old" responses per condition; `auc_*` = ROC areas; `hr_k`, `far_k`, `zhr_k`, `zfar_k` = cumulative hit and false-alarm rates (and their z scores) at confidence criterion k (response >= k), k = 2..6; `mean_d_a`, `diff_d_a`, `diff_c_a` = participant-level summaries across conditions.

`*_raw_ROC_response_counts.csv`: one row per participant x condition (`Neg`, `Neut`); `n_old_resp1`..`n_old_resp6` and `n_new_resp1`..`n_new_resp6` = number of old (target) and new (lure) items given each confidence response (1-6); `in_analysis_sample` = participant is one of the 960 retained (rows of the ROC file). Cumulative rates `hr_k`, `far_k` in the ROC file equal the proportion of responses >= k. Participants outside the analysis sample may have incomplete data (a few have fewer than 88 items per cell).
Data cleaning (Experiment 2): three retained participants (`E2_P1496`, `E2_P1737`, `E2_P1795`) had two runs of the study recorded under one ID (the trial index restarts after the first 352 trials; the second run used different random draws of words, with some words repeated). Only the first run (352 trials, 88 per cell) is kept for these participants in all Experiment 2 files, and their ROC measures were recomputed from it with the lab's analysis functions. After this, all 960 retained participants in both experiments have exactly 88 old and 88 new trials per condition. The second-run rows are removed from `full_data_before_filter.csv`. Participants outside the analysis sample were not modified.

## Reproducing the results
```
pip install -r requirements.txt
python scripts/roc_analysis/roc_analysis.py            # optional: recompute the ROC measures from the trial data
python scripts/bootstrap_type1_error.py --iterations 5000 --seed 1
MLE_EXPERIMENT=blocked MLE_N_SUBJECTS=10 python scripts/appendix_A_model_fitting/MLE_non_cumulative.py   # quick subset check (Appendix A)
```
The ROC script takes about 30 seconds per experiment and the bootstrap about 10 seconds. The quick MLE check on 10 participants takes under 2 minutes. These steps were tested from a fresh download in a clean Python environment. The bootstrap reproduces the files in `Results/` exactly. The bootstrap writes `Results/bootstrap_T1ER_mixed.csv` and `Results/bootstrap_T1ER_blocked.csv`. Within-sample resampling is without replacement: the 960 participants are shuffled and split into non-overlapping groups of N = 24, 48, 96, 192; Negative vs Neutral are compared with paired t tests (alpha = .05). Values differ from the manuscript only by Monte Carlo error (about +-.003). Experiment 2 values are those after the cleaning described above.

## Notes
- Participant IDs are anonymous (`E1_P0001` ...); original recruitment IDs are not shared.
- `full_data_before_filter.csv` does not include the non-word catch trials, so the exclusion criteria (non-word miss rate, false alarms to non-words, task completion) cannot be re-applied from this file. The ROC files contain the retained 960 participants of each experiment.
- `scripts/roc_analysis/roc_analysis.py` is a cleaned version of the lab script that computes the measures. Formulas are unchanged. Paths and the identifier column were changed, and the slope uses `numpy.polyfit` in place of scikit-learn. The participant-exclusion step (non-word catch trials, task completion) is not included. The script takes the retained participants from the shared ROC file, then recomputes every measure from the trial data. The Mann-Whitney AUC columns (`auc_mw_*`) add random noise to break ties and so are not exactly reproducible. All other columns are reproduced to within 1e-13. Output goes to `Results/recomputed_<experiment>_ROC.csv`.
- `Mixed_RandPull_Conf.html` is the experiment code of Experiment 1 (mixed design), as run; the Prolific completion code is redacted. `Blocked_RandPull_Conf.html` is the code of Experiment 2 (blocked design). It was rebuilt from the mixed code and the Experiment 2 data: each block holds one valence (subjectNum 1 or 4 = negative block first, 2 or 3 = neutral block first), with 88 old and 88 new words per valence drawn at random from a 176-word pool. Non-words, practice items, instructions and timing are the same as in the mixed code. Both experiments used jsPsych version 7.3. The non-words were the same in both experiments.
- Authors: Raz Danino, Adva Levi, Rani Moran, Caren M. Rotello and Yonatan Goshen-Gottstein. There is no preprint.
- License: data, stimuli and materials are released under CC BY 4.0; code is released under the MIT License (copyright Raz Danino).
