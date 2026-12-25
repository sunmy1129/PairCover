# Checking whether calibrated probabilities survive a new study

The original predictor is fixed at f51b823. PCPG motivated the original decision rule. All 31 comparisons already examined are development data for this extension. The first 18 trained the existing predictor. The next ten TCGA targets and the three previously reported GEO targets now calibrate the predictions. Keep the first 20 panels per project. No previously seen project contributes to the new test set.

## New evaluation

Select available studies on biological comparability, expression data, platform annotation, sample count and absence from the earlier inventory. This is a convenience sample. Accession details and feasibility checks may precede the freeze. No target correlation ranking or new model performance may be computed before freezing. Keep failures in the report. No replacements or sample size extension based on results.

| Study | Source series | External series | Design |
| --- | --- | --- | --- |
| Prostate | GSE70769 | GSE54460 | Primary tumours to RNA-seq, one profile per external ID |
| Melanoma | GSE22153 | GSE78220 | Metastatic to baseline biopsies, omit on-treatment and second Pt27 sample |
| Lung | GSE43458 | GSE81089 | Lung adenocarcinoma to RNA-seq histology 2 |
| Psoriasis | GSE14905 | GSE54456 | Lesional skin to RNA-seq, omit flagged shared microarrays |
| Kidney | GSE16449 | GSE40435 | Clear cell carcinoma across array platforms |
| Bladder | GSE13507 | GSE48075 | Primary bladder cancer to bladder tumour arrays |
| Ovary | GSE32063 | GSE40595 | Serous carcinoma to microdissected tumour epithelium |
| Colon | GSE74602 | GSE44076 | Primary tumour to colon adenocarcinoma arrays |

Keep the previous pipeline for source arrays, remove constant genes by exact range and use identical support for all methods. Log2(1+x) on linear RNA abundance. Collapse probes by median. Use 20 panels of 20 source samples without replacement within each draw, NumPy default_rng seed 24012700 plus zero-based table row. Retain 300 source-variable genes from the reference intersection. Count nominations in the strongest 5% by absolute target Pearson correlation. Keep the 1% cutoff as a secondary check. Screen series, GEO sample IDs and raw profile matches where possible. No claim that different accessions guarantee different donors. These data include four microarray-to-RNA studies and four different-array studies. The psoriasis study is a deliberate out-of-domain check. Report both strata and the seven cancers separately.

## Methods and inference

Freeze ranking, calibrator and selector before opening the outcomes. Fit a common nonnegative power and class offsets for loss, tie and gain, using only exchanges accepted by the old policy. Use project-equal mean log loss plus 0.005 times squared distance from identity. Average predictions from the 13 fits omitting one calibration project each. The diagnostic binary forecast of full adaptation is recalibrated separately on panels with any proposals. Give a zero forecast when the lists coincide. The new policy may only retain or undo previously accepted changes. Maximize expected net gain with the original integer budgets. Give the same number of changes to a proposal-order control and a uniform subset in expectation.

Primary endpoint is the within-project mean Brier score for losing a hit, on the **same original accepted exchanges** for both models. Compare raw minus recalibrated score, averaging the eight project differences with equal weight. Only one planned test, exact two-sided sign flips under symmetry of independent project differences, alpha 0.05. Give a descriptive paired t interval and leave-one-project-out range. If a project has no accepted changes, report it as non-evaluable for this endpoint. Small samples, shared development and convenience sampling limit inference. No testing at the draw or gene-pair level.

Report observed and estimated rates, absolute error of the project mean, log loss, fixed reliability bins, panel forecasts, pooled calibration over all proposals, and a constant project-balanced prevalence. Performance under the changed policy is secondary. Include H100, positive shortfall and deterioration frequency against ridge, gross harm, strict hits, matched-count controls, adaptive, constant and unprotected scores. No claim that a calibration improvement guarantees higher retrieval, satisfies the loss budget in reality or validates biological function.

Input checks before scoring identified invalid numeric tokens (#NUM!) in the prostate matrix and negative FPKM values (−1) in the lung matrix. These are treated as missing. Remove affected rows before summarizing by symbol. Keep the first profile for repeated prostate identifiers and the first baseline biopsy of Pt27. The gene symbol mapping is a two-column subset of unique Ensembl links in NCBI Homo_sapiens.gene_info.gz (input SHA-256 901d7a9308d5f1f04dc1eafd3f4c25371eaad7b07a6568afadb1a4a63c7944a4). These decisions precede computation of the test endpoint.
