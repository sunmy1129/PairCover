# Separate follow-up on new accessions

The endpoint augmentation in PLAN.md failed its primary test. On 11 blocks the gain was −0.0261 hits, one-sided P = 0.57715. No later step in that sequence supports confirmatory inference. This follow-up asks a different question using a new batch. It cannot overturn that result.

## Rationale observed before this follow-up

We recombined historical admissions and retained pairs from the same 31-study ranker and fixed weighting, matched to the natural quota on each panel. Replacing only admissions by the learned order gave +0.421, +0.575 and +0.252 hits in the three batches. Replacing only retention gave +0.268, −0.236 and +0.025. These are post hoc selection results. The two earlier batches comprise 14 pairs each, the third comprises the 12 comparisons in PLAN.md. Never pool these with the new experiment for a test.

## Locked contrast

In a new study, start with the 100 fixed-weight nominations. Preserve every nominated ridge pair. For the K slots outside ridge use the existing 31-study model's mean recurrence estimate p and the score 0.75 z(p) + 0.25 z(fixed). All models and candidate generation are frozen. The question is whether changing this one operation improves retrieval. It tests using the historical score on incoming pairs as a whole. It does not test a new fitting algorithm.

Use the 12 specified pairs and filters of screen_follow.py. Exclude pairs with unavailable files, accession or sample identifier reuse, available exact duplicate raw profiles, insufficient mapping or fewer than 20 usable profiles on either side by the same rules as PLAN.md. Do not replace studies. Record eligibility and checksums publicly before evaluation. No data-dependent tuning or interim scoring. Both directions, 20 draws of 20 profiles each. Seed 819226 + twice the eligible zero-based pair index, plus one for reverse. Group nasal and bronchial comparisons together. Other pairs each have their own block. Average panels, directions, pairs within block and finally blocks with equal weights. Use the original definitions of hit count H and positive shortfall S. No individual-level inference or claim of donor independence.

Use exact one-sided sign flips at 0.025 under independent symmetric block differences including ties. Test in order with a stop at first failure and running maximum adjusted P.

1. Higher H than fixed-weight admission.
2. Higher H than admission by descending ridge score outside the ridge list.
3. Lower S than fixed-weight admission.

All three comparisons hold both K and the exact retained set constant. This is a separate analysis sequence, with no familywise error claim across experiments. The full matched 31-study model, retention alone, 59-study refits including and excluding extra measurements with both original and fixed retention, stricter top 1%, and quotas 5, 10 and 20 are descriptive checks. Report effect estimates against the full learned rule and the simple 59-study comparator irrespective of test outcomes. Treat all future changes as new research.
