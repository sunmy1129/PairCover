# Predicting recurrence on a shared set of candidate pairs

## Timing and scope

This plan replaces no earlier analysis. The previous ten test pairs are now development. The prior comparison missed the Brier threshold, the reduced score model had lower error and removing the pooled value floor improved retrieval. Keep all earlier results and all earlier commands intact.

Use the original 18-project risk model and upstream components unchanged. The 31 subsequent projects (10, 3, 8 and 10 in order) contribute 620 panels, 151,619 candidate rows and 7,969 original matched proposals. Six-fold splits by alphabetical project index modulo six, alternative feature sets, logistic and tree fits, mixtures and ranking weights informed development. These results are exploratory. All fitted parameters and the evaluation implementation are committed before scoring new target expression. Input hashes and final eligibility are recorded separately before computing target rankings.

Consider the 15 study pairs in new_studies.py, in that order. Selection was by availability of tissue-compatible public matrices and identifiers. Some files and metadata had been inspected for feasibility. No previously scored studies. Include all that can be retrieved, mapped and verified before scoring. Require a minimum of 20 profiles per side, over 1,000 source and common mapped genes, unique raw profile fingerprints and no detected overlap in accession or raw fingerprints with the historical inventory where available. Document exclusions. No inference of donor independence from accession IDs. Keep the listed samples after the metadata filters in read(). Retain the historical transformation and median probe collapse. The liver target uses log2(1 + TPM) and the included Entrez lookup. No additions, removals, refits or early stopping in response to observed results.

## Locked measurements

Twenty panels of 20 profiles without replacement per source with seed 4817210 plus the zero-based row of the final list. Retain the 300 most variable genes on the bank support. The measurement mask excludes pairs absent from the processed target. If the source has exactly 20 profiles the draws use the same profiles in different orders. Measured target values only enter the definition of the endpoint after preprocessing. At least 2,000 eligible pairs are required per panel. Hits are the strongest floor(0.05 times the number of eligible pairs) absolute target Pearson correlations, ties in upper-triangle order. Also record 1% as descriptive. H100 counts hits across 100 nominations. Shortfall averages positive deficits to matched ridge.

## Two decisions from the same fitted probabilities

For each panel, union the first 200 eligible pairs by matched ridge, fixed weight, adaptive weight and the original tree blend. Predict target hit probability for every candidate with two binary histogram boosting fits. One uses 25 inputs and the other uses deviations from the candidate mean and panel means. Both use equal project weight, 55 iterations, 9 leaves, minimum 100 rows per leaf, learning rate 0.09 and L2 penalty 12. The 25 features include ranking evidence, reference support, source uncertainty and local neighbourhood agreement. Average the two predictions to obtain q. Score each candidate by 0.75 z(q) plus 0.25 z(fixed weight), using the sample standard deviation in the pool floored at 0.01. Keep the highest 100. This removes the 90% pooled gain floor and both exchange constraints. No worst-case protection is implied.

For a common risk task retain the original ridge-to-adaptive proposals in their original order, including every proposal that either policy declines. Loss means the incumbent hits and the entrant misses. The forecast is 0.75 q(old) [1 − q(new)] plus 0.25 times the refitted joint forecast. The product is a working approximation. Refit pooled calibration, the reduced score-only joint model and the two-head joint model on all 7,969 proposals with their original specifications. Shrink both joint models 25% toward the refitted pooled forecast as before. The probability refers only to the matched proposal. It is not an estimate of failure of the final list. The forecast is diagnostic and has no additional gate.

## Decision criteria

One composite claim. Require superiority on **all five** contrasts with a right-tailed exact paired sign-flip P at most 0.025 for each. No noninferiority allowance. Positive differences favour the proposed approach.

1. Reduced refit minus proposed Brier on all proposals.
2. Pooled refit minus proposed Brier on all proposals.
3. Proposed H100 minus fixed-weight H100.
4. Proposed H100 minus the previous unguarded joint H100 (original frozen 21-project parameters).
5. Proposed H100 minus matched ridge H100.

Average equally over projects, first averaging over proposals within a project for Brier or over its 20 panels for H100. Exclude projects with no proposals from Brier only. Exact sign flips assume independent, symmetric project differences under the corresponding boundary null. Report two-sided values, descriptive paired t intervals and leave-one-project-out ranges. The intersection-union rule controls the composite claim. No individual multiple-comparison claims if the composite fails.

Other results are descriptive. Include the original guarded rule, refits, the pure marginal product, score-input-only boosting, single heads, no fixed anchor, restricted pool and equal-weight standardized consensus. Force the learned ranking to make exactly the fixed-weight number of changes from ridge, keeping the highest ranked incumbents and entrants in each stratum. Separately force both methods to make exactly ten changes. These comparisons match counts, not estimated risks. Report strict hits, shortfall, frequency below ridge, displacement, loss log score, AUC and study-level rate errors. Report both favourable and adverse studies. No selector changes after outcome access.
