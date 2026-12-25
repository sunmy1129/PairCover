# Locked evaluation of adaptive gene-pair ranking

The method, ten cohort pairs, data rules and two contrasts are fixed in [the analysis plan](PLAN.md) at [e869b7f](https://github.com/sunmy1129/PairCover/commit/e869b7fd3c8a7e0cc45961bfe4b6089229b61a5c). The [evaluated algorithm](https://github.com/sunmy1129/PairCover/tree/10b3c5be4c65515949d8227ece97b06d2a9e7e9d/paircover) was frozen in the prior release candidate. This study adds no fitted parameters. These cohorts were held out at the study level. The same investigators and reference bank are used throughout.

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
