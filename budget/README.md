# Budget-matched transferable gene-pair ranking

[Protocol and fitted model](https://github.com/sunmy1129/PairCover/blob/7b8bb2f/budget/PLAN.md) · [Input lock](https://github.com/sunmy1129/PairCover/blob/6233781/budget/results/studies.csv) · [Exact tests](results/tests.csv) · [Interactive report in Chinese](results/report.html)

## Study question

Given the same number of changes to a ridge shortlist, which pairs should be retained and which should enter? With K equal to the number of non-ridge pairs among 100 fixed-weight nominations, both methods retain exactly 100−K ridge members and take K others. The fixed comparator uses the previously fitted mixture with constant weight 0.363284. Each list draws from the union of four top-200 rankings. The predictor has no access to the target correlations. Measurability uses the target gene list after preprocessing.

One model learns recurrence from absolute candidate features and the other uses deviations and means from the source panel. The average estimate q and fixed score C are standardized over candidates, with a floor of 0.01 on each sample standard deviation. We mix z(C) into z(q) with weights 0.125 for retained and 0.375 for incoming pairs. Each interval radius is half the disagreement half-width, scaled by the remaining recurrence weight and divided by the floored deviation of q. The fitted settings maximize hits minus shortfall across 900 historical panels, using five study folds. The grid had 405 entries. See [development results](results/development.csv).

Given the fixed membership f and binary decision x, the smallest possible improvement over fixed weighting within a box of centres c and radii u is the sum of (x−f)c − |x−f|u. The maximizing order within each stratum is c+(2f−1)u. This is exact because exchanging a selected item for a higher-scoring candidate within the same stratum preserves both counts. The fixed action is feasible. Its worst-case improvement is zero, so the optimal surrogate improvement cannot be negative. This argument applies only to model scores. The realized hit deficit relative to ridge can be as large as K.

## Prespecified evaluation

Of 15 new GEO comparisons, 14 passed intake before target scoring. These comprised 476 source and 649 target profiles. Twelve pairs changed array platforms. Each panel comprised 20 source profiles and 300 high-variance genes. H counts the 100 nominated pairs falling in the strongest 5% of eligible absolute target Pearson correlations. S is the positive part of ridge hits minus method hits on each panel. Projects are equally weighted after averaging 20 draws per project. Matching held for every panel, with a mean of 10.289 substitutions and a range of 1 to 24.

| Primary endpoint | PairCover | Fixed | Favourable difference | Descriptive 95% paired t interval | One-sided exact P |
|---|---:|---:|---:|---:|---:|
| H, higher is better | 63.357 | 63.064 | +0.293 | −0.201 to 0.787 | 0.11041 |
| S, lower is better | 0.421 | 0.439 | +0.018 | −0.221 to 0.256 | 0.43555 |

The joint criterion required both P values at most 0.025. Neither passed. Complete enumeration yielded 1,809 and 7,136 favourable-tail assignments out of 16,384 under independent study differences symmetric about zero at the null. Eight study pairs gained hits, six lost hits. Seven had less shortfall, four had more and three tied. Omitting melanoma reversed the sign of the shortfall contrast. Shortfall frequency was 20.7% versus 22.9%. The 12 cross-platform comparisons averaged 0.242 additional hits and 0.017 shortfall avoided. Distinct accession and expression fingerprints cannot establish that donors never overlap.

![Fourteen paired comparisons of substitutions, additional hits and shortfall avoided](results/external.png)

## Controls and limitations

| Changes per list | Fixed H | PairCover H | Fixed S | PairCover S |
|---|---:|---:|---:|---:|
| 5 | 62.618 | 62.879 | 0.293 | 0.246 |
| 10 | 62.975 | 63.311 | 0.500 | 0.457 |
| 20 | 63.254 | 63.486 | 0.925 | 0.800 |

These fixed quotas are descriptive. The primary comparison used each panel's natural budget. Ridge alone retrieved 61.811 hits. The unrestricted 45-study recurrence rule retrieved 63.418 with 13.661 changes and 0.639 mean shortfall. Removing the disagreement term gave 63.261 and 0.454. Using the same weight in both strata gave 63.407 and 0.439. The previous 31-study rule at the matched budget scored 63.404 with 0.414 shortfall, slightly better on both measures than the new fit. The earlier 14-pair test is now development. The old and new studies cannot be pooled to claim prospective superiority.

The planned hit decomposition attributed +0.371 to incoming pairs and −0.079 to retained pairs. After inspecting these differences we ran an additional exploratory two-by-two analysis, without fitting any new parameters. Keeping the fixed retained set and using learned incoming pairs gave 63.436 hits and 0.429 shortfall. Changing only the retained set gave 62.986 and 0.439. Deficits depend on the combined list, so the shortfall changes need not add. These four combinations have [separate exploratory outputs](results/exploratory_means.csv), with no primary tests. They require new data before any method selection claim.

## How to use PairCover

Run these commands in a Python 3.11 virtual environment at the repository root. The demonstration matrices are synthetic.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
paircover-budget calibrated/example/source.csv calibrated/example/ref*.csv --out natural
paircover-budget calibrated/example/source.csv calibrated/example/ref*.csv --k 10 --out quota10
~~~

Use CSV files with the first column containing gene identifiers, then numeric expression columns. Supply one source of 20 samples and ten reference matrices. Supply at least 300 shared variable genes. Use the same reference bank as in the manuscript to reproduce that analysis. An optional file passed with --available lists measurable genes one per line without a header. The predictor takes no target correlations. At least 2,000 pairs must be eligible for the research protocol.

* shortlist.csv gives 100 gene pairs with separate ranks for retained and incoming pairs. Comparing the two ranks across strata has no decision meaning.
* candidates.csv gives pool membership in the ridge, fixed and selected sets, the recurrence estimate, model disagreement radius and final ordering score.
* diagnostics.json gives K, differences from the fixed list, the proxy objective, and model and input hashes. At an explicit quota, the fixed list is feasible by construction.

## Verification without access to expression archives

Use Python with assertions enabled. For a full byte-level checksum comparison use a clean checkout or git archive.

~~~sh
shasum -a 256 -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BUDGET_JOBS=5
python -m unittest discover -s tests
python confirmation/test_confirmation.py
python budget/verify.py
python -m pip install scikit-learn==1.9.1
python budget/train_budget.py
python budget/tune.py
python budget/check_fit.py
python budget/figure.py
~~~

The compact training and prior audit archives in multirank/results provide the 45 development comparisons. Five project folds provide predictions for the 405 settings in development.csv. We fit final models on all 45 projects. The check compares all selected tree parameters, all settings and the optimum. Different numerical libraries may affect refitting. The frozen JSON is authoritative. Training does not need the new validation archive.

For external replay, results/design.npz supplies candidate features, pool indices, project and draw offsets, eligible counts and target ranks. Prediction uses only the features. The verifier regenerates panel decisions and the released lists, enforces the quotas, checks the loss bound, and recomputes every exact test by an independent subset-sum calculation. A list index is zero-based in the upper triangle of the sorted 300-gene panel. The compact archive omits patient records, expression matrices and sample identifiers.

## Rebuilding the external study data

Use the historical environment variables and public inputs described in [the previous release](../multirank/README.md), including the reference bank, upstream assay maps and screening inventory. These are needed to check overlap with the prior series. Keep the earlier work directories. Standardize BLAS threads as above. The external run below writes to a separate directory. Downloading from GEO requires curl with byte-range support.

~~~sh
export BUDGET_WORK="$PWD/budget/work" BUDGET_OUT="$PWD/budget/work/recomputed"
python budget/input_pairs.py --download
python budget/validate.py
python budget/verify.py
python budget/replay.py
python budget/figure.py
~~~

The assay eligibility manifest remains fixed in budget/results. The replay script repeats variable-gene selection, calls the public Python predictor from matrices, and compares target correlations obtained independently with pandas. It checks the ridge, fixed and selected memberships and both recurrence cutoffs. The lists were generated with NumPy row correlations. Ties or hardware-dependent rounding near a split or rank boundary can change discrete results. Verification of released decisions against their archived design is separate from re-extraction.

## Files and interpretation

* [The plan](PLAN.md), [eligibility record](eligibility.md), [study roster](results/studies.csv) and [raw checksums](inputs.json) define intake and inference.
* [Panel rows](results/panels.csv.gz) and [natural-budget lists](results/lists.csv.gz) give individual draws. All comparisons share within-study draws and target ranks.
* [Study means](results/performance.csv), [method averages](results/means.csv) and [study differences](results/effects.csv) include the retained and recruited contributions.
* [Tests](results/tests.csv) mark the only two primary contrasts. [Sensitivity analyses](results/sensitivity.csv) do not provide new primary tests. Positive contrasts always favour the proposed method.
* Matching controls turnover relative to ridge. It does not guarantee a common gene set or equal experimental cost. Negative transfer here is a positive deficit in target hits against ridge. Neither a causal interaction nor clinical utility follows from recurrence of an absolute correlation.

## Optional exploratory and reporting commands

~~~sh
python budget/parts.py
python budget/report.py
~~~

Use --write with parts.py to build exploratory tables in a fresh output directory. The public function paircover.budget_parts.components(decision) returns candidate positions for the four decision combinations from a budget.shortlist result. The index map decision["pool"] converts candidate positions to gene-pair indices. The primary API and CLI always use the original locked rule.

Open results/report.html locally to compare the four budgets without network access. Its summaries and differences use unrounded values.
