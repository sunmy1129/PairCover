# Isolated admission experiment

This is the analysis lock before any new target ranks. Prior work found that restricting learning to recruitment looked promising after the fact. All 59 historical comparisons are now development. This experiment tests a new class of measurements while fixing the retained set as well as the replacement count.

## Selection history

The 31-study matched method was a strong control in the last evaluation. Keep it and the 45-study versions. For the isolated test refit two pairs of boosted predictors using identical candidate rows, targets, weights, tree settings and preprocessing. The base model uses the 25 existing inputs. The extra block measures how prominent both genes are in the source and ten references. Each study contributes 20 panels. Of 289,287 historical candidate rows, none comes from a new test accession. We screened weights and models on the 59 comparisons, including a 45-entry grid for the incoming score. Development summaries are descriptive because of selection and overlapping folds.

Use the original 25-input prediction blended with 25% fixed score after standardization to retain the same 100−K ridge candidates in both arms. Use only the respective recurrence estimates to admit the remaining K candidates. The primary count K equals fixed weighting's turnover from ridge. The matched decisions must share their complete retained set and candidate pool. Supplementary counts are 5, 10 and 20. Do not select among them using external labels.

## Intake and sampling

Screen the 12 specified accession pairs in screen8.py without reference to outcomes. Check prior series, sample IDs, duplicate profiles where available and measured genes using the published filters. Require at least 20 eligible profiles in each study, complete probes, more than 1,000 shared mapped genes and at least 2,000 eligible pairs per draw. Archive all inclusion outcomes and file checksums before scoring. Do not replace excluded studies. The salivary comparison is a cross-compartment stress test. The prostate comparison changes disease composition. Two muscle comparisons contribute to one block. Duplicates at the donor level may remain despite sample screening.

Each pair supplies both directions. Use ordered study index i from the eligible manifest starting at zero, seed 2712398 + 2i for the first direction and the next integer for the reverse. For each direction take 20 random permutations of source samples and select the first 20 profiles. Use the top 300 source-variance genes supported by the ten references. Assay availability uses the list of measurable target genes after the established preprocessing. The predictor receives no target correlations. The target is reused across draws and sources of exactly 20 profiles contribute no new sample sets. Count a hit in the strongest floor(eligible/20) absolute target Pearson correlations, with upper-triangle tie order. Let H be hits among 100 and S = max(H_ridge − H, 0) on a draw.

## Confirmatory sequence

Average by draw within direction, direction within pair, pair within block, and finally across blocks with equal weights. Every test uses the same block units. Use a fixed sequence of one-sided tests at 0.025, stopping confirmatory inference at the first failure.

1. Additional H compared with the 25-input matched refit on the same 59 studies, differing only in admission evidence.
2. Additional H compared with the original 31-study matched ranker using its own retained set at the identical K.
3. Reduction in S relative to the 25-input matched refit.
4. Reduction in S relative to the original 31-study matched ranker.

Use complete sign flips of the paired block differences. Include ties. Assume independent differences with symmetric signs under the null boundary. Sequence-adjusted P is the maximum raw P up to each stage. Report descriptive paired t intervals, two-sided tails, sign-only checks excluding ties and leave-one-block-out ranges. No adjustment to training or tests after seeing results. No claim of superior loss protection unless the corresponding stage is reached and passes.

## Descriptive checks

Report H at the 1% cutoff, shortfall frequency, candidate Brier score outside ridge, replacements among entrants and additional hits versus displaced hits. The Brier score concerns candidate recurrence, not the probability of a harmful exchange. Compare fixed weights, the original 31- and 45-study matched rules, the prior disagreement rule, a two-by-two swap of admission and retention, restoring the 25% fixed blend for both sets of incoming scores, and replacing the retained set by the historical one in both arms. Evaluate source level alone, source variability alone, all source measurements, marginal bank measurements, all marginal measurements and the full set. Three equally wide negative controls permute the entire added vector within study, draw and ridge status in training and independently at evaluation. Their average is a descriptive control, not a permutation test. Report platform strata, exclusion of the salivary pair, exclusion of muscle, and both series with at least 25 profiles. These are not alternative primary tests.

## Intake amendment before scoring

Inspection of public metadata after commit e8d1073 exposed two pooled samples and three samples explicitly flagged by the depositors. No target correlations or method comparisons have been computed for these series. Amend the primary screen to omit the tumour mixture in GSE7670, the commercial normal pool in GSE53157 and arrays YT2, YS1 and OT1 in GSE9103. No change to model, studies, seeds, endpoints or tests. Repeat the three affected pairs with the initial rules and report those full-set means as a sensitivity analysis. The original source names and quality-control information are in the GEO series matrix headers.
