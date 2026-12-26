# Reliability-aware gene-pair ranking

This benchmark describes reliability-aware ranking. The module utilities and archived module analyses remain separate. The new endpoint is recovery of a target association shortlist from a small source study. It does not identify physical binding or causality. The ranking code neither uses functional annotations nor fits communities.

## Use a source panel

From the repository root, in a Python 3.11 virtual environment, install with `python -m pip install -r requirements.txt` followed by `python -m pip install .`. The demo requires no data download.

```sh
python benchmark/demo.py demo
paircover-rank demo/source.csv demo/ref*.csv --cap 50 --out fitted
PYTHONPATH=code:replication:. python -m unittest discover -s tests
```

Each CSV contains unique gene identifiers in its first column and one column per sample, with a header. Use preprocessed, finite expression on a consistent gene naming scheme. Remove constant genes, duplicate samples and donor overlaps. The ten references must be separate studies. New banks are outside the calibration setting. The demo is synthetic. The CLI rejects duplicate columns on the selected rows, retains 300 high-variance source genes among common genes and supports 10, 20 or 30 discovery samples. For pre-aligned arrays use `paircover.reliable.rank(source, references)`. Provide rows in the same order in every matrix.

* `pairs.csv` contains continuous gated scores, local scores, unrestricted transfer scores and flags. `shortlist.csv` contains the protected list ordered by gated score. It may differ from the 100 largest unconstrained scores.
* `diagnostics.json` records input and model digests, standardized alignment, the gate, the actual transfer fraction, the allowed replacements and the realized count. Scores are relative within a panel. They are not probabilities.
* A cap of 0 retains the local set. At 100 the agreement factor can still limit replacements. Lower values impose stronger retention. Apply the mask before list selection if a specific assay is required, using `prediction.select(keep=mask, cap=50)` in NumPy strict upper-triangle order. The CLI considers all source pairs.

## Estimator and scope of the bound

In each draw, the 13 legacy predictors use the average of signed Pearson and rank-normal Pearson, a network context cosine, degree summaries, and source-reference interactions. Eight additional columns encode delete-one Pearson variability, between-reference dispersion, sign agreement, the gap from the signed bank mean, and products with local or shared evidence. Each column has zero mean and unit population standard deviation over the whole source panel, or is zero if constant. The local model uses the five source columns and two source-only jackknife terms. All experts receive matched historical supervision. The source-only designation concerns deployment features, conditional on the common gene panel.

Learn three linear functions by minimizing mean log(1 + exp(−margin)) plus 0.005 times the squared coefficient norm. Margin is score of a historical target top-5% pair minus score of a pair outside that set. Contrasts are sampled equally by task and draw. The revised fit uses uniform sampling within both strata. This is a pairwise logistic surrogate, related to [Burges et al.](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/). It need not maximize H100. The pilot also sampled hard negatives. Its weaknesses motivated the revision.

For p genes, center the m = p(p−1)/2 signed off-diagonal edges of the source and mean bank separately. For either resulting vector v let S equal its squared norm, A equal the sum of squared incident edge sums minus 2S, and D equal −S−A. A sums products over ordered adjacent edge pairs and D sums products over disjoint edge pairs. Their three orbit sizes are m, 2m(p−2), and m(p−2)(p−3)/2. Under a uniform common relabelling of bank genes the dot product has mean zero. Its variance is the sum of the source and bank orbit products divided by the respective orbit sizes, since every ordered pair maps uniformly within its orbit. The standardized dot product z is set to zero for degenerate variance. This is a matrix permutation calculation in the tradition of [Mantel](https://pubmed.ncbi.nlm.nih.gov/6018555/). No normal approximation or significance test is used.

Compute f, the fraction of genes with positive centered agreement of their signed neighbour profiles. Set g = clip((z−2)/3) × clip((f−0.55)/0.25), clipping to [0,1]. These cutoffs are heuristics. Interpolate between the centered unit-norm local and full ranking scores with weight g times a historical multiplier. A leave-one-study-pair-out utility penalizes mean positive draw shortfall relative to the local model. Calibration uses unconstrained top-100 retrieval. The final deployment multipliers are 0.75, 0.50 and 0.25 at 10, 20 and 30 samples.

Let L be the local top k on the eligible universe. Scan gated scores from high to low, accepting any member of L and at most B = floor(cap × g) outsiders until k are selected. For each admissible outsider count b, the optimum contains the highest b outsider scores and highest k−b insider scores. The scan implements that optimum by discarding outsiders below the first B. For any fixed target set T and returned set C, |L ∩ T| − |C ∩ T| ≤ |L minus C| ≤ B. This deterministic count bound is elementary. It is conditional on a common universe, k, local anchor and binary target set. It guarantees neither an improvement nor a bound versus raw source, ridge or any different comparator. The tested cap of 50 can still allow large losses.

## Replay

Use only self-generated local caches. Run the commands below from the repository root in a new shell. The download is substantial. The GEO file digests and sizes are pinned in code/*.json. GPL13667 uses a prefix of its SOFT archive. The two prior text files hold the earlier public GEO accession checks and fingerprint exclusions. Raw expression data and private clinical files are not bundled.

```sh
cd benchmark
export PC_WORK="$PWD/work" PC_OUT="$PWD/work/reproduced"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python code/download.py
python code/prepare.py
python code/run.py fit --jobs 4
python code/run.py fit --pilot --jobs 4
python code/prepare.py --external
python code/run.py evaluate --jobs 4
python code/run.py evaluate --pilot --jobs 4
python code/diagnostic.py
python code/verify.py
python plot.py
```

The evaluator always reads the frozen deployment model or the archived pilot. The verifier compares regenerated coefficients to those models. To audit the included tables without downloading data, leave PC_OUT unset and run `python benchmark/code/verify.py` from the repository root. No script writes to a remote service.

## Reading the results

Read [the pilot plan](PILOT.md) and [the revised plan](PROTOCOL.md) in order. The design record was local. Neither round was publicly preregistered. Commit 6cc4d95 froze the revision before final scoring. Commit 37d014e isolated the duplicate failure. Datasets were selected on metadata and feasibility. A new accession does not establish independent donors.

| Set | Pairs | Local | Ungated | Protected | Fixed | Module baseline | Matched ridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous evaluations | 8 | 70.000 | 80.631 | 79.188 | 80.000 | 83.213 | 82.038 |
| Additional pilot comparisons | 3 | 62.450 | 71.950 | 70.350 | 86.100 | 83.717 | 85.033 |
| Final holdout | 2 | 32.750 | 52.600 | 45.525 | 54.600 | 55.250 | 56.425 |
| Ovarian sensitivity | 1 | 67.200 | 95.950 | 89.650 | 99.500 | 97.800 | 98.800 |

Numbers are mean H100 at 20 discovery samples with original gene labels. Two remaining holdouts are too few for population inference. On those two, the protected list lost 7.075 mean hits against ungated transfer with correct alignment. Under partial and full label permutations, mean positive shortfall against the local ranker fell from 5.775 to 0.925 and from 14.425 to zero. The corresponding shortfalls against raw source affinity were 5.275 and 6.025 for the protected list. These artificial perturbations do not establish protection under natural shifts.

The supplementary diagnostic uses the same local anchor, gate, calibrated interpolation and cap with alternative score vectors. It was added for attribution. Guarding the fixed blend recovered 51.075 hits on aligned holdouts, compared with 45.525 for the full ranker. An advantage from the extra learned features remains unproven. The control called constant keeps the multiplier and cap but removes adaptive agreement. The global control uses standardized alignment alone.

* results/screen.csv reports eligibility and duplication. results/calibration.csv contains historical fold scores. results/draws.csv contains one row per method and draw. results/studies.csv averages within a comparison. results/summary.csv weights study pairs equally. results/diagnostic*.csv contains the exploratory controls. The original pilot exports are in results/pilot.
* hits and strict are target top-5% and top-1% counts among 100 nominations. loss is max(local hits − method hits, 0) averaged across all draws, counting zero shortfall on better draws. decline is the fraction strictly below local. source_loss uses raw source as the anchor. worst is the minimum study-average difference versus local. negative counts negative study averages. Correlation is undefined for budgeted lists. Agreement, fallback and guard_fraction describe the same panel-level rule on all comparator rows.
* The two permutation stress levels relabel a subset of 150 or 300 genes with a shared bank permutation, which can have fixed points. Repeated draws and pairs within a study are dependent. At requested n=30, historical kidney uses 29 arrays and osteosarcoma uses 27. The original pilot and revision share no target labels with fitting, but the eleven development comparisons informed the revised design.
