# Joint outcome forecasts and preservation of retrieval

## Analysis before scoring

All earlier projects are development data. Keep the original 18-study exchange model and upstream scores fixed. Use the next 10 projects including PCPG, then 3 GEO comparisons and the 8 previously scored GEO pairs as 21 development projects. All 5,420 proposed exchanges from their first 20 panels contribute to the fits with equal total weight for every study. A 7-fold project split, alternative feature sets, penalty strengths, blending weights and decision rules informed development. Those diagnostics cannot confirm the new method.

Freeze this document, trained parameters, selectors, scoring and inference before computing any new target ranking. Sampling is by accessibility, usable expression profiles, assay annotation and tissue compatibility. Some series and metadata were previously downloaded during feasibility checks. No scored series from the prior inventory are eligible. Exclude known duplicate sample identifiers and identical raw profiles where available. Study accessions alone do not establish donor independence. Report any construction failures and reasons. No replacement, sample size adaptation or retuning based on performance.

| Project | Source | Target | Population |
| --- | --- | --- | --- |
| Metastasis | GSE8401 | GSE19234 | Metastatic melanoma, omit letter-suffixed repeat lesions |
| Colitis | GSE38713 | GSE59071 | Involved UC mucosa including remission, to UC biopsies |
| Carotid | GSE43292 | GSE28829 | Carotid plaques in surgical and postmortem tissue |
| Lupus | GSE50772 | GSE81622 | SLE peripheral blood mononuclear cells |
| Nigra | GSE7621 | GSE20295 | Substantia nigra including cases and controls |
| Cardiac | GSE5406 | GSE116250 | Dilated cardiomyopathy, array to RNA-seq |
| Urothelial | GSE3167 | GSE32548 | Bladder tumour arrays |
| Renal | GSE15641 | GSE22541 | Primary clear-cell renal carcinoma |
| Gastric | GSE14210 | GSE35809 | Pretreatment gastric cancer to gastric tumours |
| Islets | GSE41762 | GSE76894 | Pancreatic islets, including diabetic and non-diabetic donors |

The other nine comparisons use different array platforms. Freeze the input hash manifest after download and metadata checks, before any test scoring. Use the earlier median probe collapse and transformations in calibrated/datasets.py. For cardiac RPKM, use log2(1+x). Draw 20 source samples without replacement for each of 20 panels per project, seed 26122500 plus zero-based table row. Use 300 variable source genes from the original bank support and common eligible pairs. Generate proposals before observing target correlations. Use absolute target Pearson top 5% with stable tie ordering for hits and top 1% for a secondary check. No inference from repeated panels as independent observations.

## Models and fixed decision rule

Use all proposals for both training and primary scoring. A loss means that a hit would be replaced by a miss. Fit the pooled recalibration comparator as a single project-balanced common nonnegative power plus offsets with penalty 0.005 from identity on the original probabilities. Estimate separate joint probabilities for neither, entrant only, incumbent only and both. The two regularized models use the same development projects and labels, with a compact and an expanded feature set. Mean evidence predicts shared hit status. Differences predict which edge survives. The expanded model allows the concordance term to depend on mean evidence. Fit by weighted multinomial likelihood with penalty 0.015 times squared coefficient norm. Use the fixed average of their forecasts, shrunk 25% toward pooled calibration. Collapse incumbent-only to loss, entrant-only to gain, and the rest to tie.

For each list, maximize estimated net hits with at most 10 substitutions and total cost at most 100, rounding hundredths of predicted loss up for each item. Use the same constraints for pooled calibration. If the chosen set would retain less than 90% of the pooled optimum as valued by the pooled forecast, recompute using joint weights 1/2, 1/4, 1/8, 0 in order on the line from pooled to the shrunk forecast. Use the first passing decision. The selected forecast for budget accounting can differ from the prespecified pre-decision risk forecast. The 90% floor concerns expected value under one model, not actual retrieval. It does not impose a bound of one realized harmful exchange.

## Criteria for a positive result

Use three required contrasts with equal project weights. Positive values support the new method. A claim that risk learning beats simple calibration and preserves retrieval requires all three criteria.

1. Pooled minus joint Brier score on the same full proposal set. Calculate each project score as the mean squared prediction error over its proposals. If a project has no proposals exclude it only from risk evaluation.
2. Guarded joint minus matched ridge mean hits per list.
3. Guarded joint minus pooled mean hits per list plus 0.10. This noninferiority allowance is one hit across ten lists. It is an engineering tolerance below one fifth of the historical pooled gain, not a clinically validated margin.

Use exact right-tailed sign flips at 0.025 for every criterion under independent project differences symmetric at the respective null boundary. Require all three to pass, an intersection-union decision. Show two-sided P values and descriptive 95% paired t intervals. Report unshifted differences and omission ranges. Non-significance alone does not establish noninferiority.

Secondary, descriptive comparisons include the previous accepted-only subset, loss log score, within-project AUC, fixed probability bins, average rate error, positive shortfall, frequency below ridge and stricter retrieval. Compare a direct three-outcome refit with the same inputs, a reduced edge-score model, decisions without the gain floor, the historical rules, proposal order, expected uniform subsets and pooled net-score order matched on the number of changes. The count controls need not satisfy the probability budget. Do not select a replacement model based on these results.
