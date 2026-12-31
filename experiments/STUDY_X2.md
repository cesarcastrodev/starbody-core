# Incremental predictive value over representation drift

## Reproduce the pilot comparison

From the repository root, run `python -m experiments.study_x2_paired`. This offline analysis checks the archived input hashes and reuses the original matching logic. It reads only the public pilot files. It cannot verify the off-repository witness history or reconstruct item-level uncertainty.

| Drop in percentage points | Pairs | Frozen risk AUC | Drift AUC | Risk minus drift | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 2.5 | 87 | .402 | .586 | −.184 | [−.436, .101] |
| 5 | 58 | .500 | .621 | −.121 | [−.413, .146] |
| 10 | 42 | .690 | .738 | −.048 | [−.286, .333] |

The paired bootstrap resamples whole seed blocks within each family, keeping the same draws for both scores and all arms. It uses 10,000 draws and seed 52. With only four blocks per family and a fixed 128-question panel, treat these intervals as exploratory. Each includes zero. The pilot establishes no advantage for either score. Splitting the original pilot again would reuse development evidence.

## Proposed independent replication

1. Keep the v1 confirmation partition sealed. Register a separate study ID, fresh disjoint seed blocks and new evaluation items. Retain the three families, arm and dose grid, sham controls, separate custodian, witness, evaluator and analyst. Use a larger development panel to estimate paired uncertainty and compute a feasible replication size before registering it.
2. On development data alone, fit a drift-only score and an augmented score with the same fitting procedure plus the Starbody features. Freeze preprocessing, coefficients, operating thresholds and seeds. The primary baseline is the frozen drift-only predictor. Also report raw drift, frozen v1 risk and final-layer risk.
3. Lock next-step predictions before any hidden evaluation. The primary endpoint is the first drop strictly exceeding 2.5 percentage points from the unsteered baseline. Remove each trajectory after its first crossing. Match cases to at-risk controls in the same family, arm, scale and destination step across distinct blocks. Score ties as half a win.
4. After independent integrity and sham checks, call `paired_auc` with integer counts shaped [family, block, active cell, 8] and both locked score arrays shaped [family, block, active cell, 7] in the same order. Freeze the inputs and analysis before unblinding. Report the paired AUC difference, family breakdowns, recall at the locked threshold and fraction of stable trajectories interrupted. Treat 5 and 10 points as sensitivity analyses.
5. Require a positive lower bound for the preregistered primary paired interval to claim incremental discrimination. Report insufficient matches or fewer than 99% valid bootstrap draws as inconclusive. Validate operating utility and cost separately, including sampled and always-on sentinels. The subsequent exploratory A100 `dev01` run ([SUMMARY.md](a100/results/dev01/SUMMARY.md), [x2_report.json](a100/results/dev01/x2_report.json); runner `fd0ebbf3e7c8293cdda597485990142903c209d2`, lock `5120cdf3bb8c0f9f6aeb90036645594ca55a9d0db76a4c0d915febc3c6ff6bd5`) found negative pooled AUC deltas for the `10pp`-fitted augmented model vs `geom_drift` (`−0.0597` at `2.5pp`, `−0.2821` at `5.0pp`, `−0.1389` at `10.0pp`; all 95% CIs span zero).
