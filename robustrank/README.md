# PairCover 0.4.0rc9

[Locked design](https://github.com/sunmy1129/PairCover/blob/b9c07e0/robustrank/PLAN.md) · [Secondary checks](https://github.com/sunmy1129/PairCover/blob/f1faf92/robustrank/SECONDARY.md) · [Study pairs](results/sites.csv) · [Four primary contrasts](results/tests.csv) · [Block means](results/blocks.csv) · [List accounting](results/changes.csv)

## Intended use

Prioritize pairs of genes for replication in an independent expression study. A hit means membership in the strongest 5% of measurable pairs by absolute target Pearson correlation. Every list has 100 nominations. The number of additions to ridge is kept identical between controls. Within-stratum scores order candidates separately for retention and admission. Do not interpret score differences between strata as calibrated probabilities.

The input is a panel of 300 variable genes from 20 processed profiles. The original ten reference studies supply the base scores. The 48 auxiliary GEO studies in the two earlier evaluation manifests supply extra predictors. They have already influenced development. The new evaluation alone supplies the external scores reported here. No pathway annotation enters the model.

## Run without any downloads of expression data

From the repository root on Python 3.11, install the pinned research dependencies and the wheel or local package. The following commands use released features, ordered pairs and target ranks. Only the evaluation scripts need the ranks.

~~~sh
python -m pip install -r requirements.txt
python -m pip install .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RANK_JOBS=2
paircover-context robustrank/results/new.npz --panel 0 --out shortlist.csv
paircover-context robustrank/results/new.npz --panel 0 --k 10 --out ten.csv
python robustrank/verify9.py
python robustrank/figures9.py
python robustrank/report9.py
PYTHONPATH=code:replication:. python -m unittest discover -s tests
python confirmation/test_confirmation.py
~~~

The feature command reads offsets, features, pool, fixed and optional gene names. No target ranks are required. The pair identifier indexes the upper triangle of a 300-gene panel in row-major order starting at zero. The validation command checks lists without labels, panel totals, two independent implementations of the primary tests, context shuffles and a worked example. Output files in results are checked by default. The flag --write is reserved for intentional regeneration. Keep the release checksums separate from regenerated copies. Open results/report.html locally for a Chinese interactive view.

## Refit from the compressed training features

~~~sh
python -m pip install scikit-learn==1.9.1
export RANK_JOBS=1
python robustrank/fit9.py
python robustrank/validate9.py
python robustrank/verify9.py --fits
python robustrank/controls9.py --fit
~~~

This runs 30 grouped and final fits, each with two heads, then three matched negative-control refits. Each worker holds its own design matrices. Use one worker on machines with limited memory. BLAS, sklearn or CPU variation can affect exact numerical equality. Each training export is tested against sklearn with an absolute probability tolerance of 2e-14. Pretrained trees permit feature replay without sklearn.

## Apply to new source expression

The Python interface accepts aligned numeric matrices with genes as rows. Supply 300 source genes in the same order in each reference and auxiliary study. Select high-variance genes among those available in the original bank, breaking ties by name. Use NaN rows for unmeasured auxiliary genes. An optional Boolean mask of length 44,850 records assay support. Omitting the mask treats all pairs as measurable. The API permits alternative aligned banks for research, but their accuracy is unknown.

~~~python
from paircover.context_rank import shortlist
from paircover.context import I, J
answer = shortlist(source, references, archive, k=10)
pairs = [(genes[I[e]], genes[J[e]]) for e in answer["chosen"]]
~~~

To use the original bank, first rebuild the raw caches below. Then run the following on a processed CSV with a unique gene identifier in the first column and 20 numeric sample columns. Optionally supply --assay with one supported gene per line. The included synthetic data use artificial expression values with real reference-bank symbols.

~~~sh
python robustrank/nominate.py robustrank/synthetic.csv --k 10 --out nominations.csv
~~~

## From GEO series matrices

Follow the [historical matrix reconstruction](../increment/README.md) including its upstream cache prerequisites and both intake scripts. Study matrices stay outside Git. Raw replay needs substantially more disk space than the offline feature path. For custom directories retain INCREMENT_WORK from the previous stage and set ROBUST_WORK for this stage.

~~~sh
python robustrank/enrich9.py
python robustrank/intake9.py --download
python robustrank/external9.py
python robustrank/profiles9.py
~~~

The archive feature columns in results/archive.npz follow the historical row order from increment/fit8.py. The external features follow paircover.context_rank.NAMES. The source gene panel and target measurement mask precede candidate generation. Target expression correlations are joined only after the list is selected. The signed sensitivity counts target Pearson hits with the same sign. The Spearman sensitivity uses ranks computed within each target gene. Fewer hits than ridge and the positive part of the hit deficit measure distinct outcomes.

Study blocks, the development selection rule and the multiplicity family are defined in PLAN.md. The older experiments retain their own protocols and outcomes. Sample identifiers, expression checks and tissue grouping cannot rule out all donor or study dependence. Cross-platform strata contain shifts in population and tissue composition too. The comparison estimates the value of the complete re-fitted feature block. It cannot isolate one cosine, establish physical interaction or validate clinical use.
