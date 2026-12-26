# Learning the risk of replacing a gene pair

PairCover includes a separate research command for the risk analysis. [Development plan](PLAN.md) · [External study list and protocol](https://github.com/sunmy1129/PairCover/blob/f51b823/risk/EXTERNAL.md) · [Frozen predictor](https://github.com/sunmy1129/PairCover/tree/f51b823/paircover) · [Per-study results](results/study.csv).

## Question and evidence

Would adopting the adaptive ranking discard gene pairs that matched ridge would recover in another study? For each source panel, H100 counts nominations among the top 5% of eligible gene pairs by absolute Pearson correlation in the target. Positive shortfall is max(0, ridge H100 − method H100) on each draw, averaged within each project and then across projects. A harmful exchange replaces one hit with a miss, even if gains elsewhere offset that loss. Correlation recovery does not demonstrate functional or regulatory effects.

| Evaluation | Projects | Ridge | Adaptive | First K | Constrained | Constant | Unprotected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCPG, design example | 1 | 81.90 | 70.45 | 79.35 | 80.20 | 77.45 | 81.70 |
| Later projects, including PCPG | 10 | 85.075 | 85.825 | 85.725 | 86.030 | 86.050 | 86.340 |
| Additional GEO comparisons | 3 | 61.983 | 62.717 | 62.517 | 62.733 | 63.333 | 64.867 |

PCPG motivated the design. All 28 earlier projects are retrospective for this question. In PCPG, limiting the count and taking proposals in order recovered 8.90 of the 9.75 extra hits. Selecting which exchanges to accept added 0.85. Across the ten projects the mean shortfall dropped from 1.650 for adaptive to 0.525 for constrained and 0.555 for first K. Without PCPG, the constrained list averaged 86.678 versus 87.533 for adaptive. In leave-one-project-out refitting the first ten proposals averaged 89.029 versus 88.920 for constrained.

The model and budgets were frozen at f51b823 before scoring six additional GEO series. Over three study pairs the selector gained 0.750 hits over ridge and 0.217 over first K. It trailed ridge in hepatocellular carcinoma and trailed the unprotected blend on average. Mean shortfall was 0.367 for constrained, 0.467 for first K and 0.133 for unprotected. Predicted harmful exchanges averaged 0.587 per list versus 1.617 observed. The shared reference bank, convenience selection, potential donor overlap and small number of studies limit inference. Repeated panels estimate study means. No superiority test was performed for rc3.

## Predict

Use Python 3.11 in a virtual environment. Run commands from the repository root. Use new directories for the demo inputs and outputs.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
python benchmark/demo.py demo
paircover-risk demo/source.csv demo/ref*.csv --out chosen
~~~

Use one expression CSV with 20 source columns and ten reference CSVs, each with at least eight samples. Give each file a header, unique gene identifiers in column one and finite, normalized expression in the remaining columns. Remove constant genes and duplicate samples. The top 300 source-variance genes among the common genes are used. Optionally supply --available assay.txt with one measurable gene identifier per line and no header. At least 2,000 pairs must be eligible. The command takes no target expression values or outcomes.

* shortlist.csv contains 100 distinct pairs in adaptive score order within the selected set. ridge.csv records the matched baseline.
* exchanges.csv gives entering and displaced gene pairs, probabilities of loss, tie and gain and the decision for every proposal.
* diagnostics.json records input and model hashes, the estimated chance of a full-list decline, expected harmful and helpful changes and the deterministic deficit bound.

The panel logistic model estimates the probability that full adaptation loses hits. This diagnostic does not determine the selected count. A separate multinomial model estimates the three outcomes of each exchange using 42 terms. It matches the strongest adaptive-only entrant to the weakest displaced ridge item, then continues in that order. Predictors use source and reference measurements. Each training project carries equal mass. The fixed upstream scores and fitted heads are distributed in paircover/tail.json and paircover/risk.json.

The dynamic program maximizes summed probability of gain minus probability of loss. At most ten disjoint changes are allowed, and their loss probabilities rounded up to hundredths must sum to at most one. With K accepted changes, the actual H100 deficit against ridge cannot exceed K on the same eligible pairs. One predicted loss is a planning budget only. Neither probability model is reliably calibrated under shift.

## Audit without raw data

~~~sh
shasum -a 256 -c SHA256SUMS
PYTHONPATH=code:replication:. python -m unittest discover -s tests
python confirmation/test_confirmation.py
python confirmation/verify_new.py
python risk/verify.py
~~~

Use ordinary Python with assertions enabled. The risk audit checks project separation, the fitted 18-project coefficients, both held-out ledgers, the rounded budgets, exchange counts, exact uniform controls and project summaries. The tests include exhaustive small decision problems. The 1,620 evaluation records and 23,117 exchanges include repeated panels and overlapping analyses.

| File in results | Use |
| --- | --- |
| study.csv and summary.csv | Per-project and equally weighted H100, shortfall, fraction below ridge and stricter top-1% hits |
| audit.csv and calibration.csv | Observed versus predicted outcomes and probability diagnostics |
| panels.csv, swaps.csv.gz and folds.csv | Historical training features, labels and project membership |
| decisions.csv and exchange_predictions.csv.gz | Retrospective decisions and exchange ledger |
| external_* | Additional GEO cohorts, features, decisions and exchange ledger |
| risk.pdf and risk.png | Project differences and calibration figure |

The later group uses 20 draws and later100 reuses them within 100 draws. The lopo group holds out each of the 28 projects when fitting the risk heads. External uses 20 draws per new study pair. First K takes the first K proposals for the same learned count. Uniform averages over all subsets of that size. First 10 takes up to ten in order. Ranks only uses a reduced feature fit. Cap only removes the probability budget. Unlimited removes both limits while retaining positive predicted net gain. Unprotected is the original score blend, a different comparator.

## Rebuild from public inputs

Use a fresh copy of the repository for raw replay. The extraction step regenerates risk/results/panels.csv and swaps.csv.gz in place. The original draw records are checked during extraction. The [earlier study instructions](../confirmation/README.md) cover rebuilding those records. Keep raw data and sample identifiers in the ignored work directories. Allow sufficient storage for expression matrices and processed arrays. The downloads use curl and SHA-256 checks.

~~~sh
python -m pip install scikit-learn==1.9.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PC_WORK="$PWD/benchmark/work" PC_OUT="$PWD/benchmark/work/rebuilt"
export CROSS_WORK="$PWD/crossplatform/work" CROSS_OUT="$PWD/crossplatform/work/rebuilt"
export CONFIRM_WORK="$PWD/confirmation/work" CONFIRM_OUT="$PWD/confirmation/work/rebuilt"
export RISK_WORK="$PWD/risk/work"
export RISK_OUT="$RISK_WORK/rebuilt" RISK_EXTERNAL="$RISK_WORK/external"
python confirmation/fetch_new.py --download
python benchmark/code/prepare.py
python benchmark/code/prepare.py --external
python crossplatform/cohorts.py
python crossplatform/extra_data.py
python confirmation/audit_history.py
python confirmation/prepare_new.py
unset CONFIRM_OUT
python risk/extract.py
python risk/fit.py
python risk/replay.py
python risk/external.py --download
python risk/replay_external.py
python risk/report.py
python risk/figure.py
python risk/verify.py
~~~

The portable API check covers one archived panel per historical project and all 60 new panels. The external replay recomputes target correlations independently. To use the distributed historical feature tables, omit crossplatform/cohorts.py, crossplatform/extra_data.py, risk/extract.py and risk/replay.py. To refit the historical heads alone, run risk/fit.py with RISK_OUT set to a new directory.

**Preprocessing correction.** The external plan specified removal of constant genes. A floating-point variance test initially retained 143 constant HCC genes. We used an exact range check, retained 14,790 common genes for HCC and reran all three comparisons with the same frozen selector. Nine unusable rows in the HCC workbook were omitted. The validation script checks the final gene counts. The CLI now also rejects constant rows by their range. The pre-evaluation commit records the models and protocol. The final commit includes the corrected evaluation code.
