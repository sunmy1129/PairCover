# Ranking by the probability of recurrence

[Locked plan and models](https://github.com/sunmy1129/PairCover/blob/06c4066/multirank/PLAN.md) · [Frozen inputs](https://github.com/sunmy1129/PairCover/blob/2f1e3a5/multirank/inputs.json) · [Tests](results/tests.csv) · [Changes by study](results/effects.csv)

## Main evaluation

The study unit is a source–target cohort pair. In 14 previously unscored GEO comparisons we evaluated 643 source and 919 target profiles. Eleven comparisons change platforms. The outcome is membership in the strongest 5% of measurable pairs by absolute target correlation. H100 counts hits in the first 100 nominations. There were 688 harmful changes among 3,680 matched proposals. The mean study event rate was 18.02%. Resampled panels and proposals within each study share data.

The new method averages two estimates of target hit probability, one based on absolute features and the other on deviations and panel means. The ranking mixes standardized probabilities with 25% fixed score. The harm forecast is a separate mixture of 75% marginal product and 25% refitted joint estimate. Both weights were set before external ranking. This is a retrieval experiment. It does not validate biological mechanisms or clinical use.

| Required comparison | Observed means in method order | Favourable difference | Descriptive 95% paired t interval | Exact one-sided P |
| --- | --- | ---: | ---: | ---: |
| Brier versus reduced refit | 0.14642 vs 0.14864 | 0.00223 | −0.00389 to 0.00834 | 0.22955 |
| Brier versus pooled refit | 0.14642 vs 0.15167 | 0.00525 | −0.00059 to 0.01110 | 0.03314 |
| H100 versus fixed weight | 79.486 vs 79.050 | 0.436 | −0.791 to 1.663 | 0.25836 |
| H100 versus earlier unguarded | 79.486 vs 79.154 | 0.332 | −0.871 to 1.535 | 0.29053 |
| H100 versus ridge | 79.486 vs 78.829 | 0.657 | −1.031 to 2.345 | 0.21002 |

All five criteria required P at most 0.025 under independent project differences symmetric at their null boundary. None passed. The earlier guarded ranking averaged 79.121 hits. Against fixed weighting, the primary ranking changed more pairs (17.97 versus 9.30) and had higher mean positive deficit from ridge (1.164 versus 0.775). Removing the lung fibrosis project changes its mean advantage from +0.436 to −0.012. The mean loss forecast was 14.46%, below the observed 18.02%. The thyroid comparison had the largest excess error relative to the reduced forecast. The 14 studies must now count as development for any subsequent choices.

## What the secondary comparisons show

The secondary list matches the number of changes from ridge made by fixed weighting, panel by panel. It keeps the highest scoring 100−K incumbents and the highest scoring K entrants. These disjoint choices maximize the sum of ranking scores at that count. Any feasible list omitting a higher-scoring candidate from the same stratum can exchange it for a lower-scoring selection without changing K. This also bounds the realized deficit relative to ridge by K. Ranking scores are not expected gains.

This list retrieved 79.739 hits compared with 79.050 for fixed weighting and reduced mean positive deficit from 0.775 to 0.454. Nine studies improved, four declined and one tied. The difference of 0.689 has an unadjusted two-sided sign-flip P of 0.01294. At exactly ten changes for both rules, the difference was 0.300. The matched comparisons were secondary in the locked design. The exploratory 11-pair cross-platform subset gained 0.755 at matched counts, while the primary ranking gained only 0.036 relative to ridge.

The product q(old) times one minus q(new) scored 0.14575 against 0.14642 for the primary mixture. The product omits a separate joint model. Its independence approximation may fail when candidates share measurements. It does not control which pairs enter the matched list. The extra joint term has no demonstrated advantage here.

The --matched option exports these two descriptive alternatives together for convenience. Its use for a new primary claim would need new data. The earlier rules remain available separately. After evaluation we standardized public array layout to the row-contiguous inputs used by the locked extraction code. With column-contiguous references, rounding at a tree split changed the strict top-1% count for one melanoma panel during independent replay. No training weights, archived features, target ranks, decision rules or test results were updated.

## Use the ranking

Install in a clean Python 3.11 environment at the repository root. The predictor needs NumPy, SciPy and pandas. Scikit-learn is only needed to train models. Use ordinary Python with assertions enabled for all audit commands.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
paircover-multirank calibrated/example/source.csv calibrated/example/ref*.csv --out demo_multirank
~~~

The included example is synthetic. Supply one gene-by-sample source matrix with 20 columns of measurements and ten reference matrices, using gene symbols as the first column in each CSV. At least 300 shared, nonconstant genes are needed. An optional --available file lists one measurable gene per line, without a header. Its only function is to define assay support. No target expression should be passed. Use a fresh output path.

* shortlist.csv contains 100 ordered nominations, their scores and estimated probabilities of target recurrence.
* proposal_audit.csv contains the original ridge-to-adaptive proposals with probabilities of losing an incumbent hit. These are evaluated on a common proposal set, including proposals that never enter the final list.
* diagnostics.json identifies model and input hashes and candidate counts. Nothing in the output certifies harm prevention. The full ranking replaces an unconstrained number of pairs.

## Offline audit and training

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest discover -s tests
python multirank/verify.py
python -m pip install scikit-learn==1.9.1
python multirank/refit.py
~~~

The offline audit reconstructs 19 selectors and seven risk forecasts from results/audit.npz. It verifies released summaries, the full proposal ledger and each panel, and checks the five exact tests again with subset sums. The test archive includes anonymous panel-level features, historical forecast inputs, matched positions and true target ranks. Models only receive the features and positions. All rankings and forecasts are computed before target ranks enter scoring.

The compact training archive in results/training.npz contains only training columns used in the two boosted fits, grouped by project and draw. The development proposal ledgers are in conditional/results. Running refit.py without arguments uses only these development data, writes a separate file under multirank/work and checks released bytes. Numerical libraries, CPU architecture and solver versions can change fitted bytes. The released JSON is authoritative for evaluation. Verify the archive checksums before refitting. The release has no sample IDs, individual expression matrices or patient-level clinical outcomes from the new studies.

## Rebuild from public data

Use a separate working copy. Follow [the prior instructions](../conditional/README.md) including the upstream environments and historical reference bank. Retain the same work variables. Scripts write to multirank/results unless MULTI_OUT is set. Rebuilding all external matrices requires downloads. The independent replay uses the installed-source prediction function, variable genes chosen in pandas and target correlations calculated separately using pandas.

~~~sh
export MULTI_WORK="$PWD/multirank/work" MULTI_JOBS=5
python multirank/new_studies.py --download
python multirank/extract_edges.py
python multirank/fit_edges.py
python multirank/refit.py --archive
python multirank/screen.py
python multirank/development.py
python multirank/extract_edges.py --test
python multirank/benchmark_new.py
python multirank/verify.py
python multirank/replay.py
python multirank/replay_matched.py
python multirank/diagnostics.py
python multirank/sensitivity.py
python multirank/figure.py
~~~

The historical 18-study model is held fixed. All subsequent 31 projects are development here, including the previous ten-study holdout. Each contributes 20 panels of 20 source profiles. The development diagnostics used six study-grouped folds to explore feature sets, model families and weights. The reported means for fixed and proposed retrieval were 79.798 and 80.905. Reduced and proposed forecast errors were 0.12665 and 0.12270. No inference is made from this search. The tree implementation exports finite-input node thresholds and leaf values, which the runtime reproduces without a scikit-learn dependency.

The liver target uses the included mapping of 19,425 Entrez IDs to symbols. This subset came from NCBI human gene_info, snapshot SHA-256 901d7a9308d5f1f04dc1eafd3f4c25371eaad7b07a6568afadb1a4a63c7944a4. The input manifest also retains hashes for the excluded stroke pair. Study selection used public data availability and matched tissue. Exact-profile checks cannot identify all possible shared donors. See [eligibility](eligibility.md).

## Reading the output

* tests.csv gives primary flags, interval endpoints, omission ranges, sign counts and both P values. effects.csv gives each paired difference. A positive effect always favours the new method.
* means.csv and performance.csv summarize final lists. The edge_brier column repeats the same candidate-level statistic for all selectors. It is separate from the primary loss forecast.
* forecasts.csv and project_risk.csv give common-proposal errors, discrimination and predicted versus observed event rates. The n and events columns in forecasts.csv are study means. For totals sum project_risk.csv for one model only.
* panels.csv.gz records lists at the level of counts, while proposals.csv.gz records each matched forecast. The no_anchor, same_count, fixed_ten, learned_ten, scores and narrow rows isolate the fixed term, the number of changes, the input evidence and the set of feasible nominations. Neither matched-count control enforces an estimated loss budget.

The file exploratory.csv contains additional post-evaluation contrasts. The descriptive subgroup summaries in sensitivity.csv and project-balanced reliability bins in calibration_bins.csv do not modify the primary claim.
