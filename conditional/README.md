# Joint prediction of two gene-pair outcomes

[Model and analysis freeze](https://github.com/sunmy1129/PairCover/blob/fa3b4db/conditional/PLAN.md) · [Pre-scoring inputs](https://github.com/sunmy1129/PairCover/blob/2bf0220/conditional/inputs.json) · [Ten pairs](results/studies.csv) · [Per-study effects](results/effects.csv)

## What the experiment can establish

The question is whether modelling both hit indicators improves loss prediction on the very same proposals, while preserving retrieval. The first indicator concerns the ridge incumbent. The second concerns its challenger. A hit is membership in the strongest 5% of measurable pairs by absolute target correlation. Each list contains 100 pairs. No target expression is used to construct the list. These scores do not establish biological function or regulation.

The upstream 18-project model is unchanged. The 21 subsequent comparisons supplied 5,420 development proposals. Feature sets, regularization and decision rules were explored on this group. The final seven-fold diagnostics in development.csv are descriptive. The previous eight test comparisons are part of development here. No outcome from the new batch entered those choices.

The ten new pairs include 574 source profiles and 588 target profiles. Nine comparisons involve different array platforms. Only the dilated cardiomyopathy comparison uses an RNA-seq target. The team used accessions, sample IDs and exact raw profiles where available to check for overlap. Donor identity cannot be assured from accessions alone. The studies were chosen by availability. Shared historical training, cohort composition and platform differences limit generalization.

| Required comparison | Effect | Descriptive 95% paired t interval | Exact right-tail P |
| --- | ---: | ---: | ---: |
| Pooled minus joint Brier | 0.00275 | −0.00112 to 0.00661 | 0.06055 |
| Guarded joint minus ridge H100 | 1.030 | 0.096 to 1.964 | 0.01855 |
| Guarded joint minus pooled H100 plus 0.10 | 0.310 | 0.092 to 0.528 | 0.00293 |

The requirement was P at most 0.025 for each contrast. The full claim failed. Both retrieval criteria passed. The unshifted difference against pooled calibration was 0.210 hits, with descriptive interval −0.008 to 0.428. Its two-sided sign-flip P of 0.04297 is a secondary comparison. The exact tests assume independent symmetric project differences at the null boundary. The t intervals and sign-flip tests use different reference distributions. The noninferiority allowance of 0.10 hit per list is a design choice. The 200 overlapping panels and 2,549 proposals are not independent replicates.

Seven comparisons had lower Brier scores under joint prediction. The mean study rate error declined from 9.73 to 8.57 percentage points. The Brier scores were 0.12444 for pooled calibration, 0.12169 for the joint ensemble, 0.12244 for a three-outcome refit and 0.12121 for the reduced model. On the 1,484 proposals accepted by the original rule the joint score was slightly worse than pooled (0.11158 versus 0.11141). AUC was similar. This evidence does not isolate a universal advantage of the full representation.

The pooled expected-gain floor changed the mixture in 65 panels. It added hits in 14, removed hits in 21 and left the count unchanged in 30. The guarded method returned 76.235 hits and 0.395 shortfall. The unguarded joint method returned 76.335 and 0.320. The constant mixture returned 76.560 and 0.320. Full adaptation returned 76.725 and 0.595. These alternatives were not promoted after observing the test data.

## Predict

In a Python 3.11 virtual environment, from the repository root, use a new output folder.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
paircover-conditional calibrated/example/source.csv calibrated/example/ref*.csv --out example_results
~~~

The synthetic input is included in the repository. Use the [same input layout](../risk/README.md) for real inputs. Provide 20 source samples and ten reference matrices. The optional --available file contains one measurable gene symbol per line. Do not pass target expression. The output folder has ridge.csv, pooled.csv, shortlist.csv, exchanges.csv and diagnostics.json. CSV list order does not convey within-list rank. The probabilities in p_loss, p_tie and p_gain are the joint forecasts. The decision columns reflect any backoff.

The four logits for neither, entrant only, incumbent only and both are −M+C, D−C, −D−C and M+C. The fit uses weighted multinomial loss, with equal total weight per project. M uses shared evidence, D uses half-differences and old log probabilities, and C represents outcome concordance. The compact and expanded fits use nine and twenty measurements per edge. The expanded model adds panel context and allows C to vary. The averages are shrunk by 25% toward pooled calibration. See paircover/conditional.py and learn.py for exact arrays, scaling and penalties.

For each mixture weight in 1, 1/2, 1/4, 1/8 and 0, maximize predicted net hits subject to the same rounded cost and ten-change cap. Accept the first solution worth at least 90% of the pooled optimum when evaluated by pooled predictions. The final weight reproduces the pooled solution, guaranteeing a fallback. The floor concerns predicted net gain alone. Observed harmful changes exceeded one in 30 panels. Only the number of replaced pairs deterministically bounds the deficit.

## Offline audit

Run from the repository root before modifying saved results. Use normal Python with assertions enabled.

~~~sh
shasum -a 256 -c SHA256SUMS
PYTHONPATH=code:replication:. python -m unittest discover -s tests
python confirmation/test_confirmation.py
python conditional/verify.py
~~~

The verifier checks the frozen artifacts, reproduces the development coefficients, reconstructs decisions and recomputes exact tests. It uses no raw expression files. To regenerate the summaries in a fresh directory, copy dev_exchanges.csv.gz, dev_panels.csv.gz, test_exchanges.csv.gz, test_panels.csv.gz and studies.csv from conditional/results there. Set COND_OUT to that directory and run the following from the repository root.

~~~sh
python conditional/development.py
python conditional/evaluate.py
python conditional/policy_audit.py
python conditional/figure.py
python conditional/verify.py
~~~

## From public matrices

First rebuild the historical inventories, reference bank and cached panels using [the previous workflow](../calibrated/README.md) and [the three earlier GEO pairs](../risk/README.md). Keep those work-directory variables in the same shell. Run in a separate checkout if refitting. With COND_OUT unset, the scripts write to conditional/results. The optional learn.py run writes paircover/conditional.json and conditional/controls.json. The exact frozen parameters should be retained for verification because numerical solvers can vary across machines.

~~~sh
export COND_WORK="$PWD/conditional/work"
python conditional/studies.py --download
python conditional/collect.py
python conditional/development.py
python conditional/collect.py --test
python conditional/evaluate.py
python conditional/policy_audit.py
python conditional/figure.py
python conditional/verify.py
python conditional/replay.py
~~~

The acquisition script uses the public GEO URLs, file sizes and hashes in inputs.json. The replay runs all 200 panels through the prediction API, selecting source genes and calculating target Pearson correlations independently with pandas. The freeze predates scoring. A CLI export variable was corrected after the freeze. It does not enter the prediction or scoring path.

## Results guide

* tests.csv and effects.csv give contrasts and individual study differences. means.csv and performance.csv preserve the originally locked program output.
* Use **policy_summary.csv** for decision comparisons. The locked uniform row evaluated downside at expected hits. The additional policy audit computes expected downside over random subsets by exact hypergeometric counts. This distinction affects only the uniform control's shortfall and decline frequency. It changes no required test. audit_policy.csv records the per-panel calculation.
* forecasts.csv, risk.csv and bins.csv provide aggregate, study-level and binned loss forecasts. In forecasts.csv the counts are means per study. The accepted subset uses the original rule. audit.csv and decisions.csv record every evaluated proposal and panel. External sample identifiers and raw expression data are excluded.
