# Cross-platform analysis record

This local record fixes the analysis after development on GEO and before scoring the TCGA projects. It is not a public preregistration.

## Data partitions

Six historical study pairs supervise the predictors. Ten different microarray studies provide reference measurements. The same 14 GEO comparisons used in the previous investigation select hyperparameters. No TCGA target provides training labels or a decision threshold. The archive subset and the earlier evaluation series are kept separate.

* Primary group in cohorts.json: ACC, CESC, ESCA, HNSC, UCEC and GBM, using Broad GDAC Firehose normalized RSEM, 2016-01-28. These TCGA projects have not been scored in earlier PairCover analyses in this workspace. GSE50161 was previously used for its medulloblastoma subset. Only the separate glioblastoma samples enter this study. Report a sensitivity result excluding this accession. Histology coverage differs between some sources and targets, particularly squamous cancer vs the whole esophageal and cervical cohorts. These are real joint platform and population shifts, with no identification of a platform-only effect.
* Retrospective replication: six earlier comparisons with the archived UCSC Xena matrices. Keep these estimates separate. For all projects use one target sample per participant, primary code 01 except leukemia 03 or 09. Exclude exact array repeats and GSM overlap with fitting and tuning samples. Separate accessions do not rule out common donors.
* No label permutations. Each panel has 20 source samples and 300 genes, selected by source variance in the intersection with the reference bank. Twenty draws per project use seed 9906270 plus zero-based cohort index. Sort selected genes by symbol. Restrict all predicted score vectors to jointly measurable pairs. Use descending score, stable upper-triangle tie breaking. All statistics are conditional on these assays.

## Locked estimator and contrasts

Deploy the mean of unit-normalized matched ridge and nonlinear tail probability, contracted toward a source-only tail model. The development winner called no_bank keeps the traditional 13 predictors including bank measurements and adds eight source-reliability columns. It omits the additional bank-reliability block. Use the tuned contraction in results/choice.json. All ablation fits share the training studies, sampled examples, tree settings and deployment weights. Keep the original 0.4.0rc1 and 0.3.0 controls. A static guard uses the mean transfer retention on development draws. No changes to this rule after testing.

1. Retrieval: primary protected-list H100 minus matched ridge H100. H100 counts the target top 5% of absolute Pearson associations recovered in 100 nominations. Unprotected retrieval is secondary. Also report top 1% and all-pair correlation as secondary outcomes.
2. Safety: mean positive shortfall against the local trained scorer for unprotected minus protected. Average non-negative losses over all draws, counting a gain as zero loss. Report corresponding declines and raw source-relative losses. Test the guard against static shrinkage to separate adaptivity from simple shrinkage.
3. Added value: protected model minus guard_base, a matched 13-feature transfer model keeping the same local anchor. Compare also to all_base, which removes reliability features in the local anchor. Report deletion-only and robust-only refits. A larger model is not assumed to improve the ranking.

Average within project then across projects. For each contrast publish signs, range, leave-one-project-out means and two-sided sign-flip diagnostics assuming exchangeable signs. No independent replication is claimed for the resampled draws. Treat all effects as descriptive. For the three specified primary contrasts, report Holm-adjusted sign-flip values within the six new projects. Do not pool the earlier projects into primary tests.
