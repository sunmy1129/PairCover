# Calibration after selecting gene-pair replacements

[Analysis plan at the pre-scoring commit](https://github.com/sunmy1129/PairCover/blob/4033efc/calibrated/PLAN.md) · [Cohorts](results/studies.csv) · [Primary contrast](results/primary.csv) · [All policies](results/retrieval.csv) · [Paired results](results/differences.csv)

## What changed

The original constrained predictor uses historical studies to decide which of 100 ridge nominations to replace. Its training probabilities can underestimate the chance of removing a hit. The new command learns a calibration map on previously accepted changes, then either retains or undoes each of the original decisions. Every forecast is made before inspecting target outcomes. At most ten nominations can change. The expected harm budget is a design choice. Realized harm can exceed one.

The external endpoint uses **exactly the same 1,069 accepted changes** for both forecasts. Within each project we compute the mean squared error of the predicted probability of replacing a hit with a miss. Each project has equal weight. A hit belongs to the top 5% of eligible target absolute Pearson correlations. Eight study pairs provide the eight units of inference. The 160 repeated panels and 1,069 decisions are correlated.

| Forecast on the same offers | Mean predicted harm | Brier score | Mean absolute project-rate error | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.04986 | 0.11684 | 0.07903 | 0.43462 |
| Constant calibration-set prevalence | 0.13768 | 0.11236 | 0.06261 | 0.38461 |
| Calibrated on all proposals | 0.14100 | 0.11057 | 0.05281 | 0.37696 |
| Calibrated on accepted proposals | 0.13537 | 0.11066 | 0.05380 | 0.37723 |

Mean observed harm was 0.12889. The original minus revised Brier difference was 0.00619, descriptive 95% t interval −0.00328 to 0.01565. Five projects improved and three worsened. The prespecified two-sided sign-flip P was 46/256 = 0.1796875 under independent symmetric study differences. A Brier score combines calibration and discrimination. Mean forecast accuracy alone cannot establish calibration at different risk levels. The pooled comparator was marginally better on the primary metric.

After applying the revised decisions, mean positive shortfall against matched ridge decreased from 0.33125 to 0.25000 hits. The list fell below ridge in 27 instead of 35 panels. H100 changed from 82.09375 to 82.05000, versus 81.53750 for ridge, 82.28125 for full adaptation and 82.11250 for the unprotected score. Of 195 reversals, 35 restored a hit, 42 removed a gain, and 118 left the count unchanged. These are secondary outcomes. The results do not establish superiority of the changed decision rule.

## Fit, calibration and testing

* The original upstream ranking and risk models remain frozen. The exchange model had 18 training projects. The ten later projects including PCPG and the three previously reported GEO comparisons contribute 20 panels each to calibration. The new external data never enter these fits.
* Each calibration fit minimizes project-balanced mean log loss after transforming the original probability vector p to softmax(a log p + b), with a nonnegative scalar power a, per-class offsets b, probability floor 1e−12, and penalty 0.005 times the squared distance from the identity. Average 13 sets of probabilities, each obtained by omitting one entire calibration study. This jackknife ensemble limits reliance on a single study. Development diagnostics add an outer project split to avoid in-sample forecasts. All inferential comparisons use the eight separate test pairs.
* The panel model is diagnostic. It estimates whether the entire adaptive list falls below ridge. Only proposals originally selected by rc3 are recalibrated for decision making. The same dynamic program maximizes expected net hits with at most ten changes and a sum of rounded-up predicted loss probabilities no greater than one. No thresholds were optimized on the eight projects.
* The transformation is related to [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) and [Dirichlet calibration](https://proceedings.neurips.cc/paper/2019/hash/8ca01ea920679a0fe3728441494041b9-Abstract.html). The specific question here is calibration conditional on an earlier decision to replace a gene pair. Its incremental benefit over pooled recalibration remains uncertain.

The eight pairs include four RNA-seq and four different-array targets. Psoriasis assesses transfer to a non-cancer setting. The ovarian target is microdissected. Different samples, tissues and assays can all affect transport. Checks used historical series, sample accessions and exact raw profiles where available. Different accessions cannot rule out shared donors. The datasets are an availability sample evaluated by the same team. The public freeze precedes scoring. Commit 8c960fd resolves a module-name collision in macOS spawned workers without changing the model or analysis.

## Install and predict

Use Python 3.11. From a clean checkout in a virtual environment, run the following commands.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
python benchmark/demo.py demo
paircover-calibrated demo/source.csv demo/ref*.csv --out predictions
~~~

The demo is synthetic. The bundled test files in calibrated/example can replace demo in the last command. The [input requirements](../risk/README.md) are unchanged. Provide 20 source samples and ten reference matrices. With --available assay.txt, include one measurable gene per line and retain at least 2,000 eligible pairs. Do not pass target expression to the predictor. Use a new output directory. shortlist.csv is a set in incumbent-then-entrant order. ridge.csv and original.csv contain the two baselines. exchanges.csv lists accepted rc3 changes with raw and revised risks and the retention indicator. diagnostics.json gives counts, probability estimates, hashes and the deterministic upper bound on the deficit against ridge.

## Verify without downloading expression data

~~~sh
shasum -a 256 -c SHA256SUMS
PYTHONPATH=code:replication:. python -m unittest discover -s tests
python confirmation/test_confirmation.py
python confirmation/verify_new.py
python risk/verify.py
python calibrated/verify.py
~~~

Run without Python optimization flags. The last script checks locked artifacts, refits the calibrators, enumerates all feasible subsets independently on every panel, checks decision totals and recomputes the exact study-level test. To regenerate the summaries from the archived ledgers, set CAL_OUT to a new directory, copy results/draws.csv, results/exchanges.csv and results/studies.csv from calibrated into it, then run fit_calibration.py, inference.py, sensitivity.py and figure.py from this directory.

## Recompute from deposited matrices

The earlier raw data inventory is needed for overlap checks. Use the same repository root and environment throughout. Public downloads require curl, disk space and access to NCBI. A download is rejected if the size or hash has changed. Resuming the command can continue a partial download. Rebuilding the reference bank follows the [historical workflow](../confirmation/README.md).

~~~sh
python -m pip install scikit-learn==1.9.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PC_WORK="$PWD/benchmark/work" PC_OUT="$PWD/benchmark/work/rebuilt"
export CROSS_WORK="$PWD/crossplatform/work" CROSS_OUT="$PWD/crossplatform/work/rebuilt"
export CONFIRM_WORK="$PWD/confirmation/work" CONFIRM_OUT="$PWD/confirmation/work/rebuilt"
export RISK_WORK="$PWD/risk/work" RISK_EXTERNAL="$PWD/risk/work/external"
export CAL_WORK="$PWD/calibrated/work" CAL_OUT="$PWD/calibrated/work/rebuilt"
python confirmation/fetch_new.py --download
python benchmark/code/prepare.py
python confirmation/audit_history.py
python confirmation/prepare_new.py
python calibrated/fit_calibration.py
python calibrated/datasets.py --download
python calibrated/evaluate.py
python calibrated/inference.py
python calibrated/sensitivity.py
python calibrated/replay.py
python calibrated/verify.py
python calibrated/figure.py
~~~

The manifest contains the public NCBI URLs, exact sizes and SHA-256 hashes. The file named 78220_0.gz in the download cache is the published XLSX workbook and is read as an Excel archive. symbols.tsv.gz preserves the one-to-one Ensembl ID to symbol lookup used for GSE81089, derived from NCBI [human gene information](https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz) using unique Ensembl cross-references restricted to target IDs. The dated source hash is in PLAN.md. The bundled lookup avoids drift in the rolling NCBI file. replay.py checks all 160 panels through the public estimator with a second correlation implementation at both cutoffs.

## Reading the saved tables

* results/studies.csv gives sample counts, accession pairs, platform labels, transformations and eligible gene counts. results/development.csv is a historical diagnostic.
* results/draws.csv gives panel-level outcomes. results/exchanges.csv contains the original accepted set, the decisions and the outcomes. Results report no raw expression matrices, patient IDs or individual clinical outcomes.
* scores.csv and calibration.csv compare project-level and mean forecast metrics. In aggregated tables n is the mean number per study. bins.csv uses fixed probability bins. counts.csv and risk.csv compare gross harmful exchanges before offsetting gains. primary.csv and differences.csv record the one primary contrast.
* policy.csv and retrieval.csv give project and aggregate ranking metrics. first_k takes the first K proposals, prefix takes the first K accepted changes, uniform averages all size-K subsets of the full proposal pool. pooled reuses the existing selector with calibration fitted to all proposals. sensitivity.csv is a post hoc budget grid and size-matched random control restricted to the original accepted changes. No optimum was selected.
