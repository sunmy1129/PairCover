# PairCover • GEO to TCGA replication

This is the additional study of frozen 0.3.0 models. Run from the root of this bundle. The original research software and prior results sit one level above this directory. No TCGA outcomes are used for model selection. No functional labels enter fitting or evaluation in this extension.

## Reproduction

Use the parent installation instructions and Python 3.11 with requirements in this directory. The full run additionally needs Rscript, WGCNA 1.74 and curl.

```bash
python3 -m pip install -r replication/requirements.txt
bash replication/run.sh offline
bash replication/run.sh figures
WORK="$PWD/.replication" bash replication/run.sh all
```

For offline verification the original tables, source masks and coefficients are required. The study-level SHA files are relative to the bundle root. Use a separate copy for full replay. The all command downloads the six source GEO series and ten historical GEO references plus one probe annotation into WORK/inputs. It builds the same source panels as the earlier study. It fetches the six UCSC matrices into WORK/tcga. Set TARGET to relocate that last directory. The all command runs the additional controls, WGCNA, reconstructions, score checks and graphics. It starts from the existing trained masks and weights. To regenerate those prerequisites use the original code/replay.sh in a separate copy and compare to the shipped data. The protocol hashes refer to exact snapshots. A byte mismatch should be inspected before replacing any input. Timing, random libraries and file formats can vary. Cache raw files locally, avoid committing data files, and allow a few GB of scratch space.

## What was frozen

The design in protocol.json and numerical choices in controls.json were saved locally after six previously reported GEO results and before evaluating the TCGA targets. No external timestamping or registration is implied. protocol.sha256 protects the study inputs. analysis.sha256 identifies the scripts and additional frozen comparison masks. The GEO sources and the ten previous references are reused on purpose. Four sources, but no TCGA targets, were new to the prior GEO experiment. The six groups share training priors and a reference resource. They are neither twelve independent experiments nor a population sample of all tissues.

## Three separate tests

1. **Frozen transport.** Retain the exact old gene lists, assignments and learned coefficients. For every mapped pair, correlate a binary co-membership vector with the magnitude of its TCGA Pearson correlation. Multiply assigned pairs enter once. Unassigned rows contribute zeros. The previous study's Hard and Mean are the primary comparisons. Mean assigns half of its weight to the source and half to the ten reference studies. At 300 genes the bootstrap holds all fits and mappings fixed and draws participants jointly across methods. The 1,000-gene check uses the same participants. best3 is a retrospective upper envelope over the three common WGCNA configurations. bestAll adds multi-study controls and, at 300, the previous four extra configurations. Inspect families.csv for undefined variants. Retrospective maxima are diagnostic stress tests.
2. **Separate reconstruction.** Restrict the frozen 300-gene panel to genes available on both sides, refit modules independently in the two expression matrices, and use fixed historical regression coefficients. GEO uses references 1, 3, 5, 7 and 9 in code/history.json while TCGA uses 2, 4, 6, 8 and 10. Then swap the two banks. Average these two directions per tissue. The banks have no shared expression arrays in a comparison. Prior calibration and selected genes remain shared. The primary agreement measure is the Matthews correlation coefficient (MCC) of all binary co-membership decisions. A complementary Jaccard measure averages the best match over modules equally in each direction and averages those two results. Matches need not be one to one. Dual membership MCC compares the two gene-level indicators of belonging to two modules. An all-zero or all-one vector yields undefined MCC. WGCNA and Seed use the single local study. WGCNA uses freshly fitted R models on each side.
3. **Attribution.** Select each gene's first membership by largest mean learned similarity to fellow members of either original module. Ignore self. Tie-break by column order. Pruned retains one assignment per originally covered gene with no refit. This preserves assigned genes, though singleton modules may no longer contribute pairs. For the randomized check, swap secondary labels between two dual genes only if neither collides with its retained primary. The chain preserves exact row and column sums. Its empirical 95% range describes 199 dependent draws, without a uniform mixing claim or a p-value. Release and Continue start at the same Hard solution and allow up to two or one memberships respectively for 20 more sweeps. For specificity the intersection is held fixed over all six targets for each source. The 720 assignments quantify how unusual the matched alignment is for this panel. Shared biology and different tissue heterogeneity limit interpretation.

## Additional projection controls

- Weighted [Leiden](https://doi.org/10.1038/s41598-019-41695-z) optimizes the RB configuration partition on the positive part of the frozen predicted affinity. Resolutions are 0.5, 1 and 2. No minimum community size is imposed.
- The [symmetric NMF](https://doi.org/10.1137/1.9781611972825.10) control is a local implementation using 300 damped multiplicative steps and three seeded initializations. Use the lowest training residual. The rank matches the number of Learn modules. Assign the strongest factor, allow the next above a ratio of 0.5 or 0.8, or match the counts of covered and double-assigned genes. The last option does not force identities. These threshold rules are study choices.
- The kME control ranks absolute source correlations with signed WGCNA module first principal components. A gene can join up to two modules at thresholds 0.5 or 0.7. This is a study control implemented in Python. Native WGCNA fits use R. All variants and their retrospective family maxima are retained.

## Data and provenance

The results are based in part on data generated by the [TCGA Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga). The [UCSC Xena project](https://doi.org/10.1038/s41587-020-0546-8) provides the public HiSeqV2 expression matrices identified in xena.json. [NCI sample codes](https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/sample-type-codes) 01 and 06 identify primary solid tumor and metastatic specimens. SKCM includes both, favoring primary when a participant has both. Other targets use 01 only. No additional log transform of the supplied expression values. Exact, uppercase gene symbols are matched, duplicate symbol rows summarized by the median, nonfinite and constant rows removed. Dropped genes can change the target denominator. No underlying patient crosswalk between TCGA and GEO is available. The reproducibility package omits raw target data and sample barcodes.

## Follow-up extension

All nine TCGA targets were new to this project. The six initial TCGA targets use the original analysis plan. The second study, resampling.json, was defined after inspecting those results. It tests an exploratory consensus estimator on the initial six and three more TCGA targets. These final three use GSE62165, GSE62232 and GSE23878. All three sources are historical and their matching tissue is excluded from coefficient fitting. Additional platform annotations GPL13667 and GPL96 are obtained for preprocessing. The first attempt stopped at platform lookup before evaluation. platform.patch and extension_before_platform.sha256 record the isolated input fix. extension.sha256 covers the code used to run the study. No scoring rule, sample inclusion rule, estimator or decision criterion changed.

The all command above runs both studies. The extra analysis reuses cached inputs and downloads the additional three GEO series, two annotations and three TCGA targets listed in new.json. JOBS sets the number of worker processes for the consensus runs, with a default of 4. Set it to 1 to reduce concurrent memory use. The primary 0.3.0 wheel remains unchanged. The new implementation is in stability.py and is for diagnostics. The full replay reads the unmodified historical coefficient tables and reconstructs the GEO source panels, without using original target measurements to choose a variant. The fixed 300 labels follow the existing high-variance design even though some may have no direct symbol match in TCGA.

**Why the two endpoints differ.** For a binary coassignment vector z and continuous target magnitude vector y, write u(v) for a centered unit vector. Transfer uses the inner product of u(z) and u(y). Reconstruction replaces the latter vector by u(z') from a new fit. High transfer measures alignment with the continuous expression structure. It does not require the second fitting procedure to return the same binary relation. Reproducibility of individual multi-assigned genes is a third question. Comparing these quantities is a check against inferring one from another.

**Resampling calculation.** With B valid fits, let Z be the set of B centered unit vectors of co-membership indicators on a fixed panel. Let m be their arithmetic mean. Maximizing correlation with m ranks candidate covers by their average pair agreement with the B fitted covers whenever m is nonzero. This follows by linearity, since dividing m by its norm multiplies all candidate scores by the same positive number. The average off-diagonal agreement among B fits is (B times the squared norm of m minus one) divided by (B minus one), obtained by expanding the squared sum of all B vectors. The code records this value as mean_pair. In-sample agreement is not a substitute for independent cohort validation. See [Monti et al. on resampling for expression data](https://doi.org/10.1023/A:1023949509487) and [Şenbabaoğlu et al. on consensus clustering limitations](https://www.nature.com/articles/srep06207).

## Files to inspect

| Location under results | Interpretation |
|---|---|
| targets.csv and additional.csv | TCGA sample counts, mapping and snapshot checksums |
| transfer_300.csv and transfer_1000.csv | Frozen transfer by source and comparator |
| transfer_summary.csv and families.csv | Tissue means and available family members. A complete maximum across all six rows can still have an undefined variant. Use the valid and total counts |
| refit_runs.csv and refit_scores.csv | Results for separate fits by split, and tissue means |
| refit_mcc.csv, refit_jaccard.csv and refit_dual_mcc.csv | Pair agreement, module-level similarity, and overlap status agreement |
| release.csv, rewired.csv and swaps.csv | Controlled release, pruning and secondary assignment swaps |
| melanoma_exact.csv | Exploratory enumeration of the ten feasible SKCM second-label configurations. Of 64 dual genes, 54 have forced secondary labels. The remaining ten have nine copies of one label and a single copy of another |
| specificity.csv and match_summary.csv | Tissue alignment check, with the same genes across all six targets within a source |
| diagnostic_* and followup_* | Six exploratory and three later test directions. Learn is the unchanged version, Bag the experimental resampling method and BagHard its cap-one counterpart |
| *_memberships.csv.gz | Label assignments with empty fields for unassigned genes. Module identifiers are local to a fit |

R WGCNA warned that some columns had zero median absolute deviation. Its bicor implementation used Pearson for those columns. Grey labels were left unassigned as in the original study. The gastric frozen unsigned consensus remains undefined. When a group lacks any dual memberships, dual MCC is undefined. Do not replace these cells with zero. Each study's data and decision rules must remain separate. Frozen evaluations use the fitted models with ten reference studies. Separate reconstructions use a shared gene selection and prior learning assets but disjoint contemporaneous reference banks.

To compare a local replay, use `python3 code/compare.py /path/to/original/replication/results replication/results`. A bootstrap interval in conditional.csv does not include estimation uncertainty in training data or model selection. Protein, pathway and disease outcome evidence are outside the replication endpoints.
