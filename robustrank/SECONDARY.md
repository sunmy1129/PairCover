# Additional diagnostics

These checks are descriptive and do not change the four comparisons locked in PLAN.md. The diagnostics were defined before computing target ranks for the new roster.

* In each training and evaluation panel, stratify on membership in the ridge top 100. Inside each stratum sort by mean absolute archive correlation and split into groups of roughly ten. Cyclically permute the twelve context variables jointly in random order within each group. Three seeds give three completely refitted, feature-count-matched retention models. Keep the marginal admission rule fixed. These perturbations preserve feature distributions within bins but need not preserve dependence on the other predictors. They do not yield a formal null distribution.
* As a no-refitting check, blend standardized 45-input predictions with standardized mean absolute archive correlation using 25%, 50% or 75% archive weight before applying the same final mixture with the fixed score. Report all weights.
* Recompute sign patterns by integer subset sums from the draw-level records. Compare nominated sets with two independent stratum sorts. Tabulate newly gained and displaced hits, separating changes among ridge pairs and alternatives.
* Check exact and nearly identical processed profiles between test series and against the auxiliary library on genes retained in the compact caches. The near-identity flag is Pearson correlation at least 0.99999 between profile columns. This is diagnostic only and cannot establish donor independence.
* Use draw zero in the forward CA1 comparison as a worked example regardless of its outcome.
