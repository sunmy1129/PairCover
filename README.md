# PairCover

## Split retention and admission

[Reproduction guide](robustrank/README.md) · [Locked plan](https://github.com/sunmy1129/PairCover/blob/b9c07e0/robustrank/PLAN.md) · [Sample manifest](https://github.com/sunmy1129/PairCover/blob/d2a55c0/robustrank/results/sites.csv) · [Four primary tests](robustrank/results/tests.csv) · [Block effects](robustrank/results/blocks.csv) · [Offline report](robustrank/results/report.html)

The new rule uses neighbourhood agreement to retain ridge pairs and unweighted archive summaries to admit alternatives. On 14 new GEO pairs in 13 blocks, it obtained 68.423 hits per 100, versus 68.043 without the auxiliary archive, 68.318 with one archive mean, 68.304 with nine marginal summaries, and 67.382 with fixed weighting. All changed 9.591 pairs on average. The mean deficit relative to ridge was 0.305 versus 0.391 without the archive. None of the four prespecified comparisons met the one-sided Holm-adjusted 0.025 threshold.

The matched retention comparison holds every incoming pair fixed. Context added 0.119 hits per 100 (adjusted P = 0.25781). It improved seven blocks and reduced retrieval in six. Cross-platform and same-platform differences from the archive-mean refit were +0.277 and −0.170. These subgroup comparisons are descriptive. See the [three matched shuffles](robustrank/results/control_means.csv) and [accounting of changed pairs](robustrank/results/changes.csv).

Run \`paircover-context robustrank/results/new.npz --panel 0 --out nominations.csv\` after installation. The offline verifier regenerates all 560 nomination lists without using outcome arrays for prediction. The command \`python robustrank/verify9.py\` also checks the study-level results from the released labels.

![Paired differences in hit count and positive deficit across 13 study blocks](robustrank/results/blocks.png)

## Supporting studies

The following sections document the experiments and controls used during development. Their original protocols and study records retain their historical identifiers.

### Matched admission under fixed retention

[Methods and reproduction](increment/README.md) · [First test](increment/results/external_tests.csv) · [Separate follow-up](increment/results/follow_tests.csv) · [List audit](increment/results/slot_means.csv) · [Offline comparison](increment/results/report.html)

In a separate follow-up on 12 GEO pairs, learning the order for incoming pairs improved retrieval by 0.335 hits per 100 over fixed weighting at identical turnover and with exactly the same retained pairs (one-sided P = 0.00244). The next comparison with ridge-ordered entrants missed the 0.025 threshold (P = 0.03027). Shortfall remains descriptive. Other learned methods retrieved more hits. An earlier test on 12 different GEO pairs found no gain from adding 20 gene measurements to the same refitted model (−0.026 hits, P = 0.57715).

Use paircover-recruit to isolate the learned admission decision and paircover-admission for the feature augmentation experiment. Both return the paired reference decision. The two studies have separate public protocols and accession manifests.

### Budget-matched transferable gene-pair ranking

[Run and reproduce](budget/README.md) · [Frozen protocol](https://github.com/sunmy1129/PairCover/blob/7b8bb2f/budget/PLAN.md) · [Cohort lock](https://github.com/sunmy1129/PairCover/blob/6233781/budget/results/studies.csv) · [Study differences](budget/results/effects.csv) · [Primary tests](budget/results/tests.csv)

The command paircover-budget gives two selectors exactly the same number of substitutions from a ridge shortlist. In 14 previously unscored study pairs, the new ranking retrieved 63.357 versus 63.064 hits per 100 nominations. Mean positive shortfall from ridge was 0.421 versus 0.439. Both means favoured the new rule, but neither endpoint met the specified one-sided threshold of 0.025 (P = 0.11041 and 0.43555). The earlier matched 31-study rule had slightly better averages than this new fit.

Incoming pairs contributed +0.371 hits while retained pairs contributed −0.079. The released [exploratory decomposition](budget/results/exploratory_means.csv) separates the two decisions without changing the primary analysis. The repository includes training data in compact feature form, exact tests, the independent matrix replay, vector figures and an offline report. See the release-specific guide for commands.

### Ranking candidates by recurrence

[Run and reproduce](multirank/README.md) · [Locked design](https://github.com/sunmy1129/PairCover/blob/06c4066/multirank/PLAN.md) · [Eligible pairs](https://github.com/sunmy1129/PairCover/blob/2f1e3a5/multirank/results/studies.csv) · [Tests](multirank/results/tests.csv)

The new command `paircover-multirank` predicts recurrence for a union of candidate pairs. The same estimates inform a separate forecast of harm on the original matched proposals. In 14 new GEO comparisons no primary contrast met the prespecified one-sided threshold of 0.025. The new method retrieved 79.486 hits versus 79.050 with fixed weights, with more replacements and greater mean shortfall. The study-averaged loss Brier was 0.14642 versus 0.14864 for the reduced refit.

A prespecified secondary control matched the number of replacements from ridge. It recovered 79.739 hits with 0.454 shortfall, compared with 79.050 and 0.775 for fixed weighting. A separate marginal product forecast gave a Brier of 0.14575. Both are available with the optional --matched switch for further study. The original primary evaluation remains unchanged.

![Study-level forecast accuracy, Brier differences and retrieval for 14 study pairs](multirank/results/ranking.png)

### Joint prediction of gene-pair replacement outcomes

[Run the model and reproduce the analysis](conditional/README.md) · [Frozen plan](https://github.com/sunmy1129/PairCover/blob/fa3b4db/conditional/PLAN.md) · [Study pairs](conditional/results/studies.csv) · [Tests](conditional/results/tests.csv) · [Ablations](conditional/results/policy_summary.csv)

The new command `paircover-conditional` estimates whether the old and proposed gene pairs will both recur, neither will recur or just one will recur. It constrains expected gain under a pooled recalibration model. It accepts source and reference profiles without target expression.

Across ten new GEO comparisons, joint and pooled Brier scores were 0.12169 and 0.12444 (two-sided P = 0.1211). Mean hits per 100 nominations were 76.235 for guarded joint selection, 76.025 for pooled calibration and 75.205 for matched ridge. The retrieval criteria passed. The risk criterion did not. The unguarded joint selector and constant-weight control each retrieved more hits with lower average shortfall than the guarded selector. No previously published command was replaced.

![Forecast and observed rates, Brier differences and changes in retrieved hits across ten new study pairs](conditional/results/joint.png)

### Recalibrating the risk of changing a gene-pair shortlist

[Installation, prediction and complete reproduction](calibrated/README.md) · [Locked plan](https://github.com/sunmy1129/PairCover/blob/4033efc/calibrated/PLAN.md) · [External studies](calibrated/results/studies.csv) · [Primary test](calibrated/results/primary.csv)

The new command `paircover-calibrated` recalibrates replacement risks using 13 historical projects. Across eight additional pairs of GEO studies, the mean Brier score was 0.11684 before and 0.11066 after recalibration (two-sided P = 0.1797). Calibrating on all proposals gave 0.11057. With the revised decisions, mean shortfall against ridge fell from 0.331 to 0.250 hits per 100 nominations. Mean retrieval fell from 82.094 to 82.050. These results do not establish superiority. Previous commands remain available.

![Original and revised risk estimates, differences in Brier score and mean shortfall across four RNA-seq and four array targets](calibrated/results/calibration.png)

### Learning when cross-cohort transfer can displace a useful gene pair

[Predict, audit and reproduce](risk/README.md) · [Pre-evaluation record](risk/EXTERNAL.md) · [Project results](risk/results/study.csv) · [Calibration](risk/results/audit.csv)

The new `paircover-risk` command starts with matched ridge and estimates the chance that each proposed change will lose or gain a hit. In PCPG, which prompted the design, retrieval rose from 70.45 with full adaptation to 80.20 with selective replacement. Taking the same number of proposals in order gave 79.35. Ridge retrieved 81.90.

Across three additional GEO comparisons, the frozen selector averaged 62.733 hits per 100 nominations, compared with 61.983 for ridge, 62.517 for the equal-count control and 64.867 for the unprotected blend. The model underestimated harmful changes. These three studies do not establish general superiority. Earlier prediction commands and evaluation records remain available.

![Differences in retrieval relative to ridge and predicted versus observed harmful replacements in ten retrospective projects and three additional GEO comparisons.](risk/results/risk.png)

### Reliability-aware gene-pair ranking under cross-cohort distribution shift

[Independent cohort evaluation](confirmation/README.md) · [Frozen plan](confirmation/PLAN.md) · [Project results](confirmation/results/projects.csv) · [Paired tests](confirmation/results/contrasts.csv)

We locked the rc2 split-half score and two comparisons before evaluating ten additional GEO-to-TCGA projects. Among 100 nominations, the adaptive rule retrieved 85.825 pairs in the target top 5% on average, matched ridge 85.075 and a constant mixture of the same components 86.050. Both Holm-adjusted P values were 1.000. The results do not establish superiority. Adding eight reliability features improved the local score by 2.850 hits and the adaptive score by 0.040 when added only to the transfer component. These are secondary findings. The default estimator and trained weights are unchanged.

![Ten new projects. The mean adaptive difference is plus 0.750 against ridge and minus 0.225 against a constant weight. The largest deficit is in PCPG.](confirmation/results/confirmation.png)

### Cross-platform gene-pair ranking

[Install, predict and reproduce](crossplatform/README.md) · [Analysis plan](crossplatform/PROTOCOL.md) · [Project-level results](crossplatform/results/extra_projects.csv) · [Component refits](crossplatform/results/component_effects.csv)

The new `paircover-tail` command ranks 100 pairs using tail classification, matched ridge and source-dependent shrinkage. Across six primary microarray-to-RNA-seq comparisons the protected score retrieved 91.308 hits versus 89.333 for ridge. It fell behind ridge in the six retrospective comparisons. Only one primary project contributed to the observed fall in mean shortfall against a local predictor. The eight reliability terms helped local ranking more consistently than transfer. An exploratory split-half score is available separately.

![Per-project retrieval, avoided shortfall, and the change in local retrieval after adding reliability features](crossplatform/results/effects.png)

### Reliability-aware pair ranking

Rank 100 candidate gene pairs from a small expression panel and limit replacements of the local shortlist when a reference bank may be unreliable. [Installation, algorithm, calibrated weights, and benchmark](benchmark/README.md). The guard reduced losses under simulated misalignment at a cost in clean-data retrieval. The two final comparisons do not establish superiority over matched ridge or fixed averaging.

![Held-out recovery and shortfall under shared reference gene relabelling](benchmark/results/risk.png)

### Overlapping modules

PairCover learns overlapping gene modules from gene expression data. It fits at most two module memberships per gene and evaluates transfer to other cohorts separately from agreement after refitting.

[Study protocols](replication/README.md) · [Method](METHOD.md) · [Source](paircover/) · [Test data](example/) · [License](LICENSE)

![PairCover transfer and pair reconstruction by tumour type](replication/figures/transfer_and_recovery.png)

The figure reports PairCover minus each comparator for six paired studies. Positive values are violet and negative values are jade. A transfer gain does not imply stronger reconstruction after refitting. See the [secondary membership controls](replication/figures/second_labels.png) and the [results by endpoint](replication/results/).

### Reproduce the module analyses

The Python source is in paircover/. The example/ directory contains small test inputs. For the Python environment, install the dependencies in replication/requirements.txt from the root directory. Installation of the wheel and a command-line demonstration are described below. R and WGCNA are needed to repeat the full analyses.

### Check the supplied results

~~~sh
python3 -m pip install -r replication/requirements.txt
bash replication/run.sh offline
bash replication/run.sh figures
python3 manuscript_analysis/tables.py
~~~

The offline suite checks the implementation, fixed result tables, saved estimates and comparisons. The figures command regenerates Figures 1 and 2 as PDF, SVG and PNG in replication/figures using the saved scores in replication/results. The tables script reads the frozen exports under manuscript_analysis/data and writes the LaTeX table rows. The offline checks do not refit all models.

### Check the coverage analysis

For the 18 combinations of tissue and gene coverage in Table 4, use the six primary TCGA files listed in manuscript_analysis/Supplementary_Table_S1.csv. Store the original compressed files as THCA.gz, PRAD.gz, OV.gz, SKCM.gz, STAD.gz and KIRC.gz. The script checks their SHA-256 digests, rebuilds the mapped panels and compares recalculated quantities with data/common.csv.

~~~sh
python3 manuscript_analysis/recheck.py /path/to/TCGA
~~~

### GEO to TCGA replication

Start with [the cross-platform protocol and run guide](replication/README.md). The original experiment appears below. For the complete set of tests and structural checks, run `bash replication/run.sh offline` from this directory. Use `bash replication/run.sh all` for the GEO to TCGA experiments and follow-up. This latter command uses the frozen historical calibration tables and source memberships included in this archive.

### Command-line interface

Learn an overlapping cover from a source expression study and separate reference studies. A small linear model is calibrated on earlier source–target pairs. It scores gene pairs before the discrete search. This is research software for gene panels.

### Run a small example

From the unzipped directory, use a fresh virtual environment. Python 3.11.15 was used for the study. NumPy, pandas, SciPy and Matplotlib versions are in requirements.txt. The bundled pure Python wheel contains the precomputed deployment coefficients.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install --no-deps packages/paircover-*-py3-none-any.whl
python3 code/demo.py demo
paircover-learn --expression demo/source.csv --reference demo/one.csv --reference demo/two.csv --out fitted
paircover score --membership fitted/membership.csv --target demo/target.csv
bash code/replay.sh offline
```

The demonstration uses simulated data and only two references. The directory named by --out must be new. Each CSV uses a unique gene identifier in the first column, one sample per remaining column and a header. Supply normalized expression with comparable gene IDs, finite values and nonconstant genes. Avoid sample or cohort overlap. Use at least eight samples per study and at least 300 common genes. Set --genes 1000 for the larger model. Repeat --reference once per reference study. At least two are required. The research run uses ten.

The fit returns membership.csv (zero, one or two memberships), audit.json (trace, preprocessing checks, input digests and coefficients) and pairs.csv.gz (learned direction and a separate locally adjusted ranking). A weak source spectrum or an uninformative source seed can prevent fitting. The score command maps the supplied target to the frozen panel and evaluates correlation with absolute Pearson on all mapped unordered pairs. Constant predictions have undefined correlation. The CLI deployment weights use all historical tasks. Reproduce the study with the scripts below, which omit the matching historical tissue before evaluating each direction.

### Reproduce the experiment

1. To verify an untouched archive on macOS, run `shasum -a 256 -c SHA256SUMS`. Linux users can run `sha256sum -c SHA256SUMS`. The offline command above runs the unit tests and checks the included outputs. No raw data or R installation is needed for that check.
2. Use a separate copy for full replay. The script regenerates coefficients, result tables and figures in place. Use R 4.5.3 with WGCNA 1.74 and its dependencies on the Rscript path. Bash and curl are required. Run `bash code/replay.sh all`. The default input cache is .work/inputs. Change the scratch location with `WORK=/absolute/path/to/scratch bash code/replay.sh all`. Use PY to select a Python executable. Keep network access for uncached files and reserve a few GB of disk space.
3. Input URLs, lengths and SHA-256 digests are in code/resources.json, code/history.json and code/downloads.json. Supply exact snapshots in the input cache if a provider changes a live file. GPL13667.head.gz contains the first 28,000,000 bytes of the family SOFT file, including the full platform table. A partial gzip outside the table is expected. The download script terminates on digest mismatch. Public data terms continue to apply. The only supplied historical module inputs are the fixed masks and panel identities in code/historical_candidates.npz for contrast ablations. Raw expression and source protein databases are omitted.
4. To check new output against raw targets, use `PYTHONPATH=.:code python3 code/check.py .work` with the correct cache root. Full replay checks fitted masks against each target and validates source hashes. The offline check verifies the original freeze and expects byte-identical historical moments and coefficients. After a rebuild, use the full check because numerical libraries, timing and binary formats may vary.
5. To rebuild the wheel, install setuptools and wheel and run `bash code/wheel.sh`. Use a clean working directory for rebuilds. To redraw the plots only, run `PYTHONPATH=.:code python3 code/figures.py`.

### Read the exploratory GEO results

| File under results | Contents |
|---|---|
| cohorts.csv, arrays.csv | GEO series, selected arrays and analysis units after within-study aggregation |
| development.csv, selection.csv, weights.csv | Leave-one-historical-tissue-out development, projection penalty check and actual fitted weights |
| memberships.csv.gz, scores.csv, traces.csv | Every gene assignment, mapped panel score and local search diagnostics |
| contrasts.csv, summary.csv, intervals.csv | Pairwise gaps, equal-tissue means and conditional target resampling intervals |
| attribution.csv | Difference after masking to shared coverage, residual and common-only rescore |
| molecular.csv, precision.csv, ranked.csv | Fixed-budget hu.MAP counts, precision and continuous ranking audits |
| huri.csv, secondary.csv | Exploratory HuRI retrieval and target top-5% edge F1 sensitivity |
| filter_draws.csv.gz, filter_effects.csv | Exploratory refits crossing 300-gene selection with method, scored over the mapped 1,000-gene panel |
| simulation.csv | Sixty synthetic replicates under aligned or conflicting reference structures |

In this GEO-only experiment the primary comparison is specified in code/design.json. The cross-platform experiment uses replication/protocol.json. The historical protocol code/old_pairs.json describes an earlier experiment used here for development. The additive projection penalty is zero for Learn. Mean uses half the weight on the source and half on ten equally weighted reference studies, with an absolute similarity power of 1.5 and the source start. MeanMulti uses that fixed direction and the same search as Learn. Transfer uses a lower-tail objective. Hard limits memberships to one. Initial retains the chosen initial assignment. Seed retains the source-only initializer. Two restricts regression to two features. OneStart uses only the source start. See [technical notes in Chinese](METHOD.md).

best3 and bestAll are per-tissue maxima on the evaluation outcome. They are deliberately strong retrospective comparisons. No deployment procedure can select them using unknown outcomes. WGCNA grey genes remain unassigned. At 300 genes the gastric unsigned consensus has no assigned modules. Its score is missing and the expanded summary takes the maximum of the 14 defined configurations for this tissue. The complete flag records the failure. At 1,000 genes the kidney Learn run reached its sweep limit. The primary statistic measures expression transfer. It cannot establish biological function or clinical utility.

The actual transfer estimates are in summary.csv. Only comparisons to Mean and best3 at 300 are primary. The gate column applies the same descriptive rule to each comparator for convenience. It is unrelated to statistical significance. A thousand bootstrap samples condition on the fitted models and resample target columns within each tissue. The addenda code/addendum.json and code/filter_design.json were written after the primary results. Protein evidence is never a fit input.

### Data credit

Use the GEO accessions in the manifests and cite their source studies. The protein checks use [hu.MAP 3.0](https://doi.org/10.1038/s44320-025-00121-5), CORUM, Complex Portal, BioPlex, HGNC and [HuRI](https://doi.org/10.1038/s41586-020-2188-x). The published HuRI file was retrieved from [CCSB](https://interactome-atlas.org/download) on 2026-12-18. Credit the Center for Cancer Systems Biology at Dana-Farber Cancer Institute, NHGRI of NIH, the Ellison Foundation in Boston and the Dana-Farber Cancer Institute Strategic Initiative. The downloaded HuRI file has 52,548 rows. Its pinned content is used in preference to the rounded or differing catalog count. Analyses use annotated pairs only as known positives. Missing interactions may be untested.

Use `PYTHONPATH=.:code python3 code/compare.py results /path/to/replay/results` to compare a second result set, including gene memberships and fitted weights. The comparison omits elapsed seconds. A numerical tolerance is used for floating point columns. Investigate any change in cluster labels or data releases before drawing conclusions.


### Contributors and license

- **Mingyu Sun** — Methodology, Software, Formal analysis, Validation, Visualization.
- **Weixiong Zhang** — Conceptualization, Supervision, Writing – review & editing.

OpenAI Codex assisted with implementation, analysis scripts, test execution, figure rendering and documentation. The statistical figures are drawn from the saved numerical results using Matplotlib.

The project software is available under the [MIT License](LICENSE). External datasets and third-party software retain their respective terms. Raw study expression matrices are not distributed here. See the [expression data manifest](manuscript_analysis/Supplementary_Table_S1.csv) for accessions and checksums.
