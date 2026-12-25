# Locked evaluation of adaptive gene-pair ranking

The method, ten cohort pairs, data rules and two contrasts are fixed in [the analysis plan](PLAN.md) at [e869b7f](https://github.com/sunmy1129/PairCover/commit/e869b7fd3c8a7e0cc45961bfe4b6089229b61a5c). The [evaluated algorithm](https://github.com/sunmy1129/PairCover/tree/10b3c5be4c65515949d8227ece97b06d2a9e7e9d/paircover) was frozen in the prior release candidate. This study adds no fitted parameters. These cohorts were held out at the study level. The same investigators and reference bank are used throughout.

## Results

In 803 source arrays and 1,811 target participants, adaptive H100 averaged 85.825, compared with 85.075 for ridge and 86.050 for constant weighting. Each project has equal weight. The first 20 draws per project form the primary analysis.

| Adaptive minus comparator | Mean | Descriptive 95% interval | Higher / tied / lower | Exact two-sided P | Holm P | Mean over 100 draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched ridge | +0.750 | −2.672 to +4.172 | 7 / 0 / 3 | 670/1024 | 1.000 | +0.573 |
| Constant weight | −0.225 | −2.091 to +1.641 | 6 / 0 / 4 | 928/1024 | 1.000 | −0.266 |

Neither comparison established superiority. The historical adjusted P of 0.6875 concerned a different rule in six earlier projects. No historical estimates enter these two tests. The prior [study](../crossplatform/README.md) includes the original development decisions.

Eight extra source features improved H100 by 2.850 for the local scorer in aggregate (eight positive projects), and by only 0.040 when added to the transfer scorer in adaptive ranking. Matching weights to panels instead of rotating them gave a change of +0.094. Mean shortfall of adaptive and constant weighting was 1.515 and 1.975 against the local score, and 1.650 and 0.785 against ridge. All these comparisons are descriptive. In PCPG the largest mean stability weight coincided with the largest deficit against ridge (−11.45). Source reproducibility alone did not ensure transfer.

## Study design

Each new GEO series supplies a tumour microarray cohort. Each new TCGA project supplies an independently collected RNA-seq target. The primary score is H100, the number of the top 100 nominated pairs among the top 5% of absolute target Pearson correlations. All methods use the same source-only 300-gene panel and the same target measurement mask. Target values never select the panel, fitted coefficients, blend weight or model. The top 1% definition and all-pair score correlation are secondary.

Each primary contrast has ten paired differences, one per project. Twenty draws estimate each project mean. Eighty further draws check Monte Carlo variation. All 100 draws reuse the same source and target studies. Exact two-sided sign flips under symmetric project differences and Holm adjustment cover the two planned tests. The t intervals are descriptive. Shared training and convenience sampling limit extrapolation.

| File or term | Interpretation |
| --- | --- |
| projects.json | TCGA code, source series, platform, retained source count and source description |
| prior_accessions.txt | Conservative exclusion inventory from project files, code, caches and historical analyses. Inclusion in this screen does not imply prior model fitting. |
| results/cohorts.csv | Source quality control, target size and common measurement support |
| results/draws.csv | 10 projects × 100 repeated panels × 10 methods |
| results/projects.csv | H100 over the first 20 draws, difference estimates and 100-draw sensitivity |
| results/contrasts.csv | Two adjusted tests followed by descriptive comparisons |
| results/estimates.csv and results/summary.csv | Per-project and macro-averaged outcomes including risk against ridge and local scores |
| results/rotations.csv | Within-project cyclic reassignment of the weights, including shift zero for an identity check |
| results/influence.csv | Mean effect when one project at a time is left out |
| results/sensitivity.csv and results/summary_100.csv | Estimates including the 80 additional panels |

The adaptive method uses the original split-half stability rule. Constant uses the arithmetic mean across 280 development panels, holding both score vectors fixed. Fallback uses the normalized ridge and fixed-network blend alone. Protected shrinks a tree and ridge mixture toward a local score. Unprotected omits this shrinkage. Local uses source measurements alone for a fixed panel, with historical supervision during fitting. Local_base removes the eight additional terms from this local model. Adaptive_base removes them only from the transfer model. The alignment contrast compares the original weights to all 19 nonzero rotations within each project. The increment and weight contrasts are the only confirmatory comparisons.

## Offline check

Use a Python 3.11 virtual environment. Run from the repository root. Input files are unnecessary for these checks.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
shasum -a 256 -c confirmation/LOCK.sha256
PYTHONPATH=code:replication:. python -m unittest discover -s tests
python confirmation/test_confirmation.py
python confirmation/verify_new.py
~~~

The offline audit uses exact integer sums over subsets to check the independent sign-flip implementation. For prediction, use the [same rc2 command](../crossplatform/README.md) with the --include-stability flag. The evaluation tests the exploratory_shortlist.csv ranking exactly as frozen. The default shortlist is the historical protected baseline.

## Rebuild from public data

The full workflow requires curl, free space for the archives and intermediate arrays, and a pinned version of scikit-learn for accelerated numeric tree traversal. The prediction API itself does not depend on that package. The working directories are ignored by Git. Preserve the environment variables throughout the run. Use ordinary Python without optimization flags because the audits rely on assertions.

~~~sh
python -m pip install scikit-learn==1.9.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PC_WORK="$PWD/benchmark/work" PC_OUT="$PWD/benchmark/work/rebuilt"
export CROSS_WORK="$PWD/crossplatform/work"
export CONFIRM_WORK="$PWD/confirmation/work"
export CONFIRM_OUT="$CONFIRM_WORK/rebuilt"
python confirmation/fetch_new.py --download
python benchmark/code/prepare.py
python confirmation/audit_history.py
python confirmation/prepare_new.py
python confirmation/evaluate_new.py
python confirmation/inference.py
python confirmation/verify_new.py --raw
python confirmation/plot_new.py
~~~

The new study uses [GEO](https://www.ncbi.nlm.nih.gov/geo/) and [Broad GDAC Firehose](https://gdac.broadinstitute.org/runs/stddata__2016_01_28/) historical expression archives. Public URLs and SHA-256 checks are recorded in inputs.json. GPL8432.soft.gz is the recorded byte prefix of the compressed family SOFT archive, through the full platform table, and is intentionally read as a prefix. Prior manifests are under benchmark/code, crossplatform and replication. If remote archives limit traffic, retain the partial files and rerun after the server permits access. The offline check does not depend on archive availability.

For prior cohorts, the overlap audit conservatively checks every available GSM accession and sorted raw profile, including unused samples. It compares the current target participants with all historical TCGA headers across the 21 earlier projects. Locally stored digests, raw profiles and participant records are excluded from the distributed archive. The audit cannot rule out donors registered under unrelated identifiers or the same tissue measured twice with different processing.

The source and target may differ in histology, tumour mix, sampling and platform. TGCT uses the first specimen per numerical patient code, and that source contains multiple germ-cell histologies. The ability to predict large absolute correlations does not establish direct physical interactions, mechanisms or treatment effects.

## Follow-up after inspecting the results

The [post hoc diagnostic](POSTHOC.md) was specified separately in revision f58b257. After the primary findings were known, we tested one agreement rule on the same projects. It scored 85.515, the development-mean control 85.865, the equal blend 86.255 and the unprotected model 86.340. In PCPG the two predictors largely agreed even though they shared source information. Retrieval changed from 70.45 to 70.70. This diagnostic did not resolve the failure. It remains a separate research script with no confirmatory claim.

To reproduce it after the full workflow above, prepare the development studies and run the following commands. Preparing the development studies is unnecessary for the two primary tests.

~~~sh
python benchmark/code/prepare.py --external
python confirmation/followup.py
python confirmation/verify_new.py
~~~

The files named posthoc_* contain the 280 development weights, 7,000 evaluation rows, project means and summaries for 20 and 100 draws. The column c is the measured local-to-ridge agreement for that panel, stored for all methods including controls. The matched_constant control here uses the development mean of c. It is distinct from the constant split-half weight in the primary study.

Apply the diagnostic to the complete 44,850-row pairs.csv produced by paircover-tail with --include-stability. Its top 100 refer to the full source panel. The cross-study benchmark restricts evaluation to pairs measured in each target after scoring.

~~~sh
python confirmation/agreement.py fitted/pairs.csv --out agreement.csv
~~~
