# Additional study-level check after development

Freeze the risk model trained only on the 18 older projects, the ranker, and both budgets before evaluating any of the following comparisons. Model choices used observations from earlier work including PCPG. The new archived studies are selected for access, usable data and tumour type, independently of scores. The same team and reference bank are used. This is an external assessment on three study pairs, with no formal claim of superiority. The tumour types are not required to be new.

| Task | Source microarray | Target RNA-seq |
| --- | --- | --- |
| Lung adenocarcinoma | GSE75037, GPL6884, 83 tumours | GSE40419, 87 tumours |
| Hepatocellular carcinoma | GSE101685, GPL570, 24 tumours | GSE77314, 50 tumours |
| Small-cell lung cancer | GSE43346, GPL570, 23 clinical tumours only | GSE60052, 79 tumour profiles |

Exclude normal tissue, cell lines, duplicate profiles and non-tumour samples. Compare source and target series and sample accessions with the historical inventory and exact source profiles with the earlier data. Use NCBI series matrices, official platform annotations, the published RNA expression matrices and sample labels. Keep the previous source preprocessing. For RNA-seq use the supplied log expression or log2(1+x) for linear abundance, collapse repeated symbols by median and remove non-finite and constant genes. Report any technical deviations or missing projects explicitly without substitutions.

Use seed 9906298 plus the row number starting at zero. Retain the 20-draw protocol and H100 as previously defined. Apply coefficients from 18 projects to each panel with no retraining. Compare the risk-constrained shortlist against ridge, adaptive, constant, unprotected, an equal-count prefix, ten-change prefix and rank-only model. Measure mean hits, positive shortfall against ridge, realized changes, and risk calibration. Report all projects and the equally weighted mean. Three pairs are inadequate for a reliable superiority test. No merging with the prior results or iterative redesign after scoring.
