# PairCover external comparison

[Original locked protocol](https://github.com/sunmy1129/PairCover/blob/b9c07e057817e6b000ec263189a80c719fd67e5f/robustrank/PLAN.md). The study rules below are unchanged. The heading and historical study label have been shortened.

This file, model weights and analysis scripts precede computation of the new target ranks. The separate intake commit will record the usable rows and input checksums. This is a public analysis lock, not a registry entry. No new study is reserved for tuning.

## Development and data boundaries

* The 59 previous study comparisons supply training labels (1,180 panels). The 48 expression series from the two earlier admission evaluations supply features only in this experiment. Their outcomes informed the direction of this research. They cannot count as new tests.
* Five folds keep the 15 manually grouped study families in fit9.py together. They do not isolate every related tissue. Choice of features, folds, blending and decision roles was exploratory. At fixed blend 0.25 the highest historical mean of hits minus shortfall among the 25 combinations used full retention and marginal admission. No selection-adjusted inference is made on those data.
* The 14 candidate pairs in intake9.py were chosen for compatible tissue or disease annotations, assay mapping and availability. Some headers and mapping counts were known when this plan was made. Use every complete, eligible pair. Exclude only unavailable inputs, duplicate identifiers or profiles, inadequate mapping or sample size and intake failures documented in inputs.json. Allow resumable retrieval of partial downloads. No replacements. Use target gene availability but no target ranking, expression values or covariates in the decision. A measurement mask depends on preprocessing of both assays.
* In each direction sample 20 source profiles without replacement 20 times with the fixed seeds. Choose 300 high-variance source genes and order all measurable pairs by absolute target Pearson correlation across the entire opposite cohort. A hit has rank at most floor(N/20). Ties follow row-major pair index order.
* Order the same candidate pool within and outside the ridge top 100. The fixed mixture determines K as its number of additions to ridge. Select exactly 100 minus K incumbents and K entrants. Every learned score uses 0.75 standardized head average and 0.25 standardized fixed score. The two strata need no common scale. The split rule uses all 66 predictors for retention and 54 predictors for admission. The 12 additional predictors use signed source and study neighbourhoods with the scored link excluded from the two endpoint cosines. These cosines are not independent of the scored link.
* Core, gene, average, mean and full use identical training targets, weights and boosting settings with 25, 45, 46, 54 and 66 predictors respectively. Gene has no new archive. Average adds just the mean absolute archive correlation over available studies. Mean adds nine unweighted summaries to gene. Comparing split with mean holds entrants identical by construction. Comparing split with full holds retained pairs identical. The reverse assignment is descriptive.

## Inference

Average repeated panels within each direction and average directions within a study pair. Average the two liver pairs if both pass. The remaining pairs each form one block. Give blocks equal weight. Define H as hit count and L as max(0, ridge hits minus H), computed before averaging. Test the following four directed contrasts together.

1. H(split) minus H(gene)
2. H(split) minus H(average)
3. H(split) minus H(mean)
4. L(gene) minus L(split)

Enumerate every block sign pattern including ties, with right tail inclusive at the observed paired sum. Holm adjustment over all four, family level 0.025 one-sided. This requires independent blocks with sign symmetry under each null. Report two-sided adjusted values, a sign-only sensitivity check, ordinary paired t intervals and 20,000 whole-block percentile resamples (seed 917253). Intervals are marginal. Also report leave-one-block-out ranges. Insufficient support does not establish equivalence. Only contrast 3 can support incremental retention context over the same marginal evidence. Contrast 4 concerns mean deficit, not every-study protection. No test if fewer than three blocks.

Descriptive checks include cross-platform and same-platform subsets, separate directions, coarser brain, thoracic and melanoma groupings, K equal to 5, 10 and 20, a 1% target tail, absolute Spearman correlation, same-sign Pearson hits, the fraction below ridge, and direct fixed, direct archive average, constrained ridge ordering and previous trained rules. No alternate primary endpoint or model based on external scores.
