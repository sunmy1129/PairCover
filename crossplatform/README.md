# PairCover gene-pair ranking · 0.4.0rc2

The task is to nominate 100 pairs from a small discovery cohort that are among the largest absolute Pearson correlations in a separate cohort. The target is used for evaluation. No target expression, pathways, functional terms or clinical labels are accepted by the prediction command. A high score is an expression association. It carries no claim of direct interaction or causality.

## Run a prediction

Run these commands from the repository root in a Python 3.11 virtual environment.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
python benchmark/demo.py demo
paircover-tail demo/source.csv demo/ref*.csv --out fitted --include-stability
PYTHONPATH=code:replication:. python -m unittest discover -s tests
python crossplatform/verify.py
~~~

Supply one comma-separated discovery matrix of exactly 20 samples and ten aligned reference matrices. Use unique gene symbols in column one and unique sample IDs in the header. Values must be finite, preprocessed and on comparable within-study expression scales. There must be at least 300 common genes. The selected panel uses discovery variance with gene-name tie breaking. The software checks for identical sample profiles. The pretrained model was evaluated with a particular ten-study reference bank. Replacing it changes the problem.

The output directory must be new. `pairs.csv` holds 44,850 pairs with individual scores and ranks. `shortlist.csv` contains the first 100 by protected rank. `diagnostics.json` includes agreement, retention, replacement count and input and model hashes. The optional flag adds a second file, `exploratory_shortlist.csv`, ordered by adaptive rank. The primary ranking stays the same. Split-half partitions are reproducible for a fixed sample order. Preserve the input column order. The earlier replacement cap belongs to `paircover-rank` in [rc1](../benchmark/README.md).

## What changed

* A boosted binary classifier scores membership in the target top 5%. Six earlier study pairs contribute 20 panels each. Within a panel, take the union of the top 640 by source strength, mean absolute reference strength, their standardized sum and signed product. Randomly fill to 4,096 pairs without replacement before reading the target labels. The training rows are dependent and enriched for strong candidates. Outputs are relative scores, not calibrated probabilities.
* Ridge uses the same historical studies, panels and 13 core features with penalty 0.1. The 14 development comparisons choose a 50/50 blend of centred, unit-norm ridge and tree scores. The internal name `no_bank` omits only the 16 extra reference and interaction features. The original reference predictors remain in the model.
* Let U subtract the vector mean and divide by the centred Euclidean norm. Combine the normalized blend T and normalized local score L as wT + (1−w)L. The selected retention w is clip((z−2)/3) × clip(2f−1), with clipping to [0,1]. The alignment z uses the analytic variance for shared gene relabelling. The quantity f is the fraction of positive centred source–bank neighbourhood inner products. No gene labels are changed in these cross-platform experiments. The selected rule maximized development H100 minus twice the shortfall against L.
* The eight source terms include three deletion-based terms and five rank, leverage and relative-strength terms. The local score uses only source measurements on a fixed panel at inference. The training labels and sampling plan are shared with the transfer model. The post hoc local refits change only the feature set.
* The optional [split-half analysis](EXTENSION.md) weights the normalized protected score against U(U(ridge) + U(fixed)). Fixed is a normalized-source network plus the mean normalized reference network after a power of 1.5 on absolute similarities. Constant uses the same fallback and the development mean weight, 0.363284. This differs from the constant transfer retention of 0.712952 in the primary study.

## Evidence and limits

[Study plan](PROTOCOL.md) · [Extension](EXTENSION.md) · [Main contrasts](results/contrasts.csv) · [Feature refits](results/component_effects.csv) · [All 18 project summaries](results/extra_projects.csv) · [GEO development comparisons](results/clean_projects.csv)

The local Git history records the plan and selected fit at `9b66c03` and the original results before the extension at `4fc8cc8`. These are local analysis records. There was no public preregistration. The command deploys the primary model even where another method performed better.

| Six projects per group | Ridge | Unguarded | Protected | Constant fallback weight | Split-half | Local shortfall before → after protection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 89.333 | 90.650 | 91.308 | 90.375 | 90.050 | 1.600 → 0.533 |
| Retrospective | 91.050 | 89.108 | 87.025 | 91.608 | 92.175 | 0.267 → 0.175 |
| Exploratory | 89.742 | 92.267 | 93.058 | 90.700 | 92.308 | 1.492 → 0.817 |

H100 counts hits among 100 nominations against the strongest 5% of measurable pairs. Twenty draws are averaged per project, then projects carry equal weight. Loss is the positive part of local H100 minus method H100, averaged including zeroes. The primary gain of 1.975 hits fell to 0.25 without ACC. Only ACC reduced the primary loss. In retrospective LAML the weak anchor depressed retrieval. Mean shortfall against ridge actually increased with the primary guard in both of the initial groups. Source and target populations, platform and histology change together. A platform-only effect cannot be inferred. Primary Holm-adjusted sign-flip diagnostics were 0.6875, 1.000 and 0.5625 for retrieval, avoided local loss and transfer feature addition.

The eight terms improved the local model in 17 of 18 projects, a post hoc component finding. Adding them to the transfer model with the anchor fixed changed the three means by −0.383, −0.183 and +1.175. The optional split-half rule exceeded ridge on 15 projects with one tie. It underperformed the constant mixture in the primary group. It was motivated by the first 12 comparisons and remains exploratory. The two earlier GEO holdouts now belong to development. On those two unperturbed pairs the protected model scored 49.950, split-half 58.850, ridge 56.425 and rc1 45.525. They cannot provide new independent confirmation.

## Refit and reproduce

Use the system curl command. Training and batch evaluation use a pinned scikit-learn version for numeric tree export and accelerated traversal. The prediction command reads numerical JSON trees with no scikit-learn dependency. The scripts use up to four processes. Set the environment variables before launching Python. These explicit output paths preserve the distributed results.

~~~sh
python -m pip install scikit-learn==1.9.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PC_WORK="$PWD/benchmark/work" PC_OUT="$PWD/benchmark/work/reproduced"
export CROSS_WORK="$PWD/crossplatform/work" CROSS_OUT="$PWD/crossplatform/work/reproduced"
python benchmark/code/download.py
python benchmark/code/prepare.py
python benchmark/code/prepare.py --external
cd crossplatform
python train.py
python develop.py
python calibrate.py
python ablations.py
python cohorts.py --download
python evaluate.py
python stability_dev.py
python extra_data.py --download
python extension.py
python local_fit.py
python components.py
python clean.py
python verify.py --raw
python plot.py
~~~

[Inputs](inputs.json) and [extension inputs](extension_inputs.json) list the archives and SHA-256 digests. The historical and development manifests live under [benchmark/code](../benchmark/code/). GEO provides arrays and platform maps. The six primary TCGA projects use Broad Firehose 2016-01-28 normalized RSEM. Other TCGA projects use UCSC Xena. Remote servers may throttle downloads. Reuse verified files in the corresponding input directory and resume later if needed. Do not substitute a newer matrix without re-evaluating the study. Cache files generated by the GEO preparation script are local to the run.

The offline verifier checks paired summaries and fitted model selection. With prepared inputs, `--raw` also recomputes one draw for every project via public prediction, including the split-half score. The extension files repeat seven controls from the first two groups. Do not add those rows to the original experiment as independent observations. The 280 development draws and post hoc local controls appear separately. The `protected`, `rank`, `guard_base` and `all_base` keys designate the guarded ranker, its unguarded blend, removal of the eight terms from the transfer side, and removal from both sides, respectively. The raw arrays and individual sample identifiers are excluded from the repository.
