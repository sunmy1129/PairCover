# Learning the downside of a change to a shortlist

## Status

Retrospective development record for PairCover. All 28 project outcomes under the old methods were known when this question was posed. The PCPG deficit motivated the design. This is not a new confirmation, even when a project is held out of fitting. Preserve the two previously frozen comparisons unchanged. No threshold search on the ten most recently examined projects.

## Decision and costs

Use the same rc2 scores, 20 source panels per project, gene order and mapping mask as before. In each panel, compare the adaptive top 100 with matched ridge. Keep their intersection. Match each proposed entrant in descending adaptive order to one displaced incumbent in ascending ridge order. The pairs of decisions are disjoint. For a candidate swap let Y be the entrant's binary target top-5% indicator minus the incumbent's. Model the three events loss, neutral and gain by L2-penalized multinomial regression on within-exchange differences, score, replication and panel diagnostics computed from source and reference expression. Train a separate panel-level logistic model for the chance that adopting the entire adaptive list underperforms ridge. The latter is diagnostic only.

Fit scaling and coefficients within training projects. Each project carries equal mass. Use fixed L2 coefficient 0.01 for the exchange model and 0.1 for the panel model in mean log loss, no penalty on intercepts. The higher panel penalty reflects fewer training examples. No project names, target values, platform identities, tumour labels or project-specific thresholds enter prediction. As in the earlier study a gene availability list can restrict the feasible pairs before shortlisting.

Maximize summed predicted gains minus predicted losses with at most ten changes and summed predicted loss probabilities at most 1. Round each cost up to hundredths and solve by dynamic programming. Ten changes limit realized deficit to ten hits for any fixed eligible set. One unit is a design budget on predicted losses, with no calibration or realized-loss guarantee. Both limits are research choices. Keep a full ledger including harmful decisions and panels with no changes.

## Evaluation

1. Fit the new coefficients on the 18 older projects and apply unchanged to the ten later projects. Preserve this fitted model for prediction. Report the first 20 draws and separately the 100-draw sensitivity on the later projects.
2. Refit both heads for each of 28 held-out projects, keeping all its panels out. The earlier score functions remain frozen. Report the pooled out-of-fold results as a development check only.
3. Compare retrieval, decline frequency, mean positive shortfall versus ridge and worst project mean. Include ridge, adaptive, constant, unprotected blend, naive first ten swaps, first K swaps with K equal to the learned count, and exact expected hits under uniform sampling of K. Include a ranking-only refit, no predicted loss constraint, and no cardinality or loss budget. Report the original PCPG project and the aggregate excluding it. Inspect probability calibration, Brier scores versus training prevalences and project variability. Do not treat draws or exchanges as independent studies. No significance or external validation claims.
