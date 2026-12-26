# What does learning which pairs to admit contribute?

[First plan](https://github.com/sunmy1129/PairCover/blob/e8d1073/increment/PLAN.md) · [Intake amendment](https://github.com/sunmy1129/PairCover/blob/660b9c9/increment/PLAN.md) · [First roster](https://github.com/sunmy1129/PairCover/blob/3d59857/increment/results/studies.csv) · [Follow-up protocol](https://github.com/sunmy1129/PairCover/blob/943767a/increment/FOLLOW.md) · [Separate roster](https://github.com/sunmy1129/PairCover/blob/4c6b7e8/increment/results/follow_studies.csv)

## Decision and estimand

Start from the 100 ridge nominations R. Let K be the number of pairs outside R in the top 100 by fixed weighting. Every matched selector keeps 100−K pairs in R and admits K from outside R. Each comparison below also holds the exact retained set fixed. The target assay contributes a measurability mask. No target correlation enters prediction.

Each list uses the union of the top 200 eligible pairs from ridge, fixed weighting, adaptation and the original blend. A hit is a nominated pair in the top floor(eligible/20) by absolute target Pearson correlation. S is the positive part of ridge hits minus method hits in each draw. Repeated panels share samples. For each batch, average 20 draws per direction, then directions per pair, pairs per block and blocks equally. The two muscle pairs share a block in the first batch. The two airway pairs share one in the second. Each batch therefore has 11 units of inference.

With identical retained sets, the difference in hits is the number of hits unique to the first incoming set minus those unique to the other. Replacing the common retained set cannot change this difference. The shortfall difference can change. See [candidate-level list checks](slot_audit.py) and [slot yields](results/slot_means.csv).

## Two separate questions

* **Extra gene measurements.** Two refits share 289,287 candidates from 59 historical comparisons, labels, weights and boosting settings. The simple predictor uses 25 features. The augmented one adds [20 gene measurements](../paircover/endpoint.py) only for admission. A five-fold, 45-entry search selected the incoming order on historical data. All earlier evaluations are development for this test. In 12 new GEO pairs with 1,363 profiles, the augmented arm retrieved 60.209 hits against 60.235 for the simple arm. The gain was −0.026 (descriptive paired 95% interval −0.333 to 0.281, one-sided exact P = 0.57715). The first test failed. S was 0.865 versus 0.820. The small decrease in Brier score concerns all outside candidates. It does not establish protection against harmful changes. [Tests](results/external_tests.csv) · [Controls and quotas](results/external_means.csv) · [Sensitivity](results/external_sensitivity.csv)
* **Learned admission over fixed weighting.** A post hoc [factorial decomposition](results/posthoc_batches.csv) in three completed batches suggested learning only admission. A separately locked evaluation used 12 other pairs and 1,616 profiles. The [fixed-retention rule](../paircover/recruit.py) keeps every pair common to ridge and fixed weighting. It ranks outside candidates by 75% standardized recurrence probability from the existing 31-study fit and 25% standardized fixed score. It recovered 77.547 versus 77.211 hits, +0.335 (0.157 to 0.514) in 10 positive and one negative block. Five of 2,048 sign assignments reached the observed sum (P = 0.00244). The next test against admitting in descending ridge order gave +0.439 hits (P = 0.03027). This exceeded 0.025 and ended the sequence. S of 0.4898 versus 0.6625 for fixed weighting is descriptive (raw P = 0.00488, sequence-adjusted P = 0.03027). [Tests](results/follow_tests.csv) · [Controls](results/follow_means.csv) · [Pair means](results/follow_pairs.csv)
* **Scope.** The fixed-retention rule does not lead all equal-budget alternatives. Learning both decisions with the 31-study fit gave 77.793 hits. The simple 59-study fit gave 77.834, or 77.559 with the fixed retained set. The corresponding augmented values were 77.982 and 77.707. The follow-up difference attributable to the extra measurements was +0.148 (−0.088 to 0.384), descriptive. At fixed quotas of 5, 10 and 20, learned admission gained 0.214, 0.360 and 0.505 over fixed weighting. The [slot calculation](results/slot_means.csv) divides block-averaged incoming hits by block-averaged K, giving 67.19% versus 62.76% at the natural budget.

Both sequences use exact one-sided sign flips at 0.025 under independent, symmetric block differences at the null boundary. Ties count in the tail. Adjusted P is the running maximum within each sequence. The follow-up tests a different hypothesis after seeing the first results. No familywise claim spans the two experiments. Unique accessions and available sample checks cannot exclude shared donors. Co-expression recurrence does not validate regulation, biological function or clinical utility.

![Additional hits against fixed weights and ridge order, and shortfall avoided against fixed weights by follow-up block](results/recruitment.png)

## Use with an expression matrix

In a Python 3.11 virtual environment, run at repository root with assertions enabled. The example matrices are synthetic. Supply exactly 20 source profiles, ten references and at least 300 shared variable genes, one gene per CSV row with gene ID first. Use a fresh output directory. Optionally add --available followed by a file of measurable gene IDs, one per line, and --k for a fixed quota from 0 through 100.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
paircover-recruit calibrated/example/source.csv calibrated/example/ref*.csv --out learned
paircover-admission calibrated/example/source.csv calibrated/example/ref*.csv --out extra --k 10
~~~

shortlist.csv contains 100 selected pairs. Ranks apply within retention or admission. candidates.csv contains membership and scores. differences.csv contains entries unique to either arm. diagnostics.json records quota, counts and hashes. The comparison for paircover-recruit is fixed weighting. For paircover-admission it is the simple refit. No target expression file is needed.

## Offline verification

The shipped arrays contain candidate features, rankings and panel metadata. No need for raw expression downloads to check the decisions. Run the checksum before creating local outputs. To avoid excess CPU use on a small machine, reduce INC_JOBS.

~~~sh
shasum -a 256 -c SHA256SUMS
export INC_JOBS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python increment/verify8.py
python increment/intake_sensitivity.py --verify
python increment/attribution.py --verify
python increment/follow.py --verify
python increment/slot_audit.py --verify
PYTHONPATH=code:replication:. python -m unittest discover -s tests
python confirmation/test_confirmation.py
~~~

The panel replays cover 40,320 and 17,280 method rows. The independent slot audit reads 7,200 lists across 960 draws and recomputes member hits directly from target ranks. The first input manifest is studies.csv and its per-pair metrics are external_studies.csv. For the follow-up, follow_studies.csv is the input manifest and follow_pairs.csv contains results. A filename collision on the initial local export was fixed by renaming the summary and restoring the exact locked manifest. No model, assignment or metric changed.

## Refit and rebuild

The historical feature files are included. The commands below regenerate the fits and verify the released weights and grouped development tables. Use Python 3.11 and the listed package versions for numeric reproduction.

~~~sh
python -m pip install scikit-learn==1.9.1
python increment/fit8.py
python increment/controls.py
python increment/export8.py
python increment/select8.py
python increment/development8.py
python increment/figures.py
python increment/report.py
~~~

Open [report.html](results/report.html) locally for the two Chinese comparison tables and four quotas. The PDFs are vector figures. Figure labels and numbers use the CSV results.

Rebuilding from public source matrices is optional and requires the historical raw data, annotation maps, processed studies and references in the [earlier workflow](../budget/README.md). Use a fresh checkout as the next commands overwrite derived outputs. Keep the same environment variables throughout. INCREMENT_WORK defaults to increment/work. The GEO downloads use the URLs in [inputs.json](inputs.json) and [follow_inputs.json](follow_inputs.json). The screen checks byte hashes. The original overlap audit used a cached inventory, recovering the previous 28 series' sample identifiers from headers. The source rebuild constructs the inventory from earlier files. Raw fingerprints are incomplete in both paths.

~~~sh
python increment/enrich.py
python increment/screen8.py --download
python increment/external8.py
python increment/intake_sensitivity.py
python increment/replay8.py
python increment/screen_follow.py --download
python increment/follow.py
python increment/replay_follow.py
python increment/slot_audit.py --verify
~~~

The two replay scripts use the prediction APIs on processed matrices and independently rank targets with pandas. A changed or unavailable source archive can prevent reconstruction. The candidate-level offline checks remain usable.
