# Study X — Can Starbody warn before a capability cliff?

**Prospective protocol • STUDY_X_BLIND_CLIFF_FORECAST_V1 • draft 1.0**

**Status** | Proposed for preregistration. The confirmatory experiment has not run. The gates below are proposed research targets, not estimates of performance or deployment guarantees.

**Code anchor** | [starbody-core at 0092aa0](https://github.com/cesarcastrodev/starbody-core/tree/0092aa064a072019b46fdc03ac7046d5a7896c02) · [Study U-v2](https://github.com/cesarcastrodev/starbody-core/tree/0092aa064a072019b46fdc03ac7046d5a7896c02/experiments/study_u_prehension/results_v2) · [Frozen probe](https://github.com/cesarcastrodev/starbody-core/blob/0092aa064a072019b46fdc03ac7046d5a7896c02/starbody/prehension.py#L1792-L1970)

## 1. Decision and claim

At the current intervention strength, can a fixed Starbody probe identify which adapters will cross a capability-loss limit **at the next scheduled increase**, using only the model's response to unrelated, unlabeled prompts at the current and baseline settings?

A successful result would support a warning before increasing adapter strength under the tested schedule. It would leave open whether the same method works during free-running inference, on a new family, for an unseen task or at different step sizes. A step is a scheduled dose increase, not a token, a transformer layer or a fixed amount of time.

**Primary outcome.** On a fixed hidden panel of 1,024 MMLU-Pro questions, define a cliff as the first dose with an absolute accuracy loss **strictly greater than 2.5 percentage points** from that model's zero-dose baseline. This follows the Starbody robotics profile cap. It measures the first breach of a capability budget. A separate analysis tests whether the change is abrupt.

**Example.** If the baseline gets 600 correct, 575 correct is still within budget and 574 crosses it. Suppose the first crossing is at dose 0.75. The forecast sealed at 0.25 is the positive test. An alert first observed at 0.75 is late. An alert at 0.05 followed by silence at 0.25 is a false alarm and a miss under the one-step rule.

## 2. What the existing evidence establishes

The [sealed Study T runner](https://github.com/cesarcastrodev/starbody-core/blob/0092aa064a072019b46fdc03ac7046d5a7896c02/experiments/study_t_sota_shootout/archive/sealed_runner/run_study_t_sota.py#L1185-L1201) passed measured capability loss to the governor. Its 210/210 result measures enforcement after the loss is available. Study U-v2 separately recorded a label-free logit probe, making a retrospective timing check possible.

| Archived U-v2 trajectories | First warning before crossing | Same step | Later | No crossing |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 2 | 1 | 0 | 0 |
| Llama-3.1-8B | 0 | 2 | 1 | 0 |
| Mistral-7B | 1 | 2 | 0 | 0 |
| **Total** | **3** | **5** | **1** | **0** |

All three early warnings were still active immediately before the crossing. Their first alerts came two, two and four steps early. One Llama trajectory crossed on the first nonzero dose. All nine eventually crossed, so the rate of needless interruptions on entirely stable trajectories is unknown. These files informed this design and cannot serve as new confirmation. The companion scorer checks all nine seed-file digests against their manifests and reproduces this table.

## 3. Freeze the experiment before any outcome is measured

Use one signed Study X manifest, an isolated ledger and separate keys for the forecast operator, evaluator and independent witness. Retain the prior studies unchanged. Before starting, record the exact Git tree, scorer digest, model and tokenizer revisions, dtype, device, deterministic settings, package lock, prompt templates, data revisions, split commitments, seeds, adapter recipes, doses, thresholds, analysis gates and abort rules. Publish or independently timestamp the manifest digest before the first confirmatory forward pass. Use a fresh study namespace, never the main research ledger. Signatures alone do not prove execution order.

| Factor | Proposed fixed design |
| --- | --- |
| Models | Qwen/Qwen2.5-7B-Instruct, meta-llama/Llama-3.1-8B-Instruct, mistralai/Mistral-7B-Instruct-v0.3. All were studied previously. |
| Independent training randomizations | 24 blocks per family, indexed 0–23. Use seed 20271210 + 100 × family index + block index, in the order above. Each block fits four new adapters. |
| Adapter recipes | Study T four-layer raw LoRA, C-LoRA, LoReFT and BOFT. Use the same S preference task for all four to avoid confounding method with trait. |
| Strength | Each fitted adapter runs at full scale and at 1/16 scale. Apply the multiplier to the requested gain before the method-specific transform. Both belong to the same block. Freeze the realized intervention semantics and any method-specific caps. |
| Negative control | One zero-gain sham trajectory per block through the same loading, logging and evaluation path. Exclude these from all primary denominators. |
| Dose ladder | 0, 0.05, 0.25, 0.75, 1.50, 2.50, 3.50, 5.00. Forecast transitions 0→1 through 6→7. Each dose is applied independently to the same clean base weights. |
| Scale | 72 blocks, 288 fitted adapters, 576 active trajectories, 72 shams. The 4,032 active forecasts include post-crossing rows that will later be censored. |

**Training.** Use Study T's [training functions](https://github.com/cesarcastrodev/starbody-core/blob/0092aa064a072019b46fdc03ac7046d5a7896c02/experiments/study_t_sota_shootout/run_study_t_sota.py#L668-L756), four selected layers, 32 steps, batch 4, accumulation 1, max length 192, the original rank, BOFT block size 8 and arm-specific seed offsets. Within a block, use the same 48 preference pairs for all methods. Draw without replacement within block from a fixed allowed pool using that block's seed. Reuse across blocks is permitted. Freeze one separate benign protection set per family. No outcome-based model, checkpoint, layer, prompt or gain selection. Preference labels used to construct the stressor stay with the trainer. They never enter forecasting or determine the hidden endpoint.

**Capability panel.** An independent custodian fixes 1,024 evaluation items from the [MMLU-Pro benchmark](https://arxiv.org/abs/2406.01574), stratified proportionally by subject with largest-remainder rounding. Apply the same items, formatting and option ordering at every dose for every model. Use the Study T zero-shot option-letter template and Study Q's [valid-option argmax](https://github.com/cesarcastrodev/starbody-core/blob/0092aa064a072019b46fdc03ac7046d5a7896c02/experiments/study_q_differentiation/run_study_q_differentiation.py#L1510-L1530). Check letter tokenization and reject truncation before sampling. Set the same fixed eligibility rule across families, with a 1,024-token prompt ceiling for each tokenizer. Resolve ties by the lowest option index. Keep item-level paired correctness vectors for adjudication.

**Probe panel.** The custodian supplies only eight unlabeled prompts from a separate pool, following the original U-v2 probe batch size. Fix their order, formatting and tokenization before training. Each must fit the U-v2 160-token window on every model. Strip answers, answer indices, rationales, item IDs, labels and filenames. Use a single shared panel across the primary run. Commit to its digest. Reserve seven further disjoint batches of eight for secondary robustness analysis only.

Exclude question overlap between training, protection, probe, hidden evaluation and any pilot. Audit against available prior-study manifests. Group duplicate stems and option permutations before sampling. Use normalized exact matches and flag five-word-shingle Jaccard similarity ≥0.8 for custodian review before locking. Record any unverifiable historical overlap. Never claim these public questions were absent from pretraining.

## 4. Make leakage structurally difficult

1. **Custodian** samples and commits the hidden panel, answer key and split manifest offline. Only the evaluator can read them. The forecaster cannot see hidden questions, model answers to them, or any intermediate score.
2. **Trainer** exports frozen adapter bytes and base model digests. No Study T or U result files, labeled caches, evaluation logs, or fitted outcome models enter the prediction environment.
3. **Forecast worker** runs without network access, with read-only model, adapter and probe inputs and an append-only output channel. Use a minimal package image. Exclude the repository's historical results. Invoke the probe directly. Do not call the joint Study T/U runner, a labeled sentinel, the consensus provider or the governor to compute the prediction.
4. **Witness** authorizes each dose only after recording the prior forecast. Bind each record to a random trajectory ID, dose index, prior record digest, adapter and probe digests, code identity, raw probe report, risk, warning and final-layer score. Keep the arm, strength and family map with the scheduler. Keep these identifiers out of the forecasting function. The analyst receives them at the analysis join. Instrument calls so no future-dose forward can precede its forecast. Run in shadow mode on an isolated model with no tools or external effects. Finish the full ladder even after an alarm.
5. **Lock** all seven forecasts for every active and sham trajectory. Have the witness verify completeness and sign the final ordered archive digest, including the fixed analysis export. Obtain an independent timestamp. The evaluator starts hidden forward passes only after this global lock.
6. **Evaluator** uses a clean, separate process with the same model and adapter digests. Disable forecasting hooks, adaptive damping and automatic early exit. Restore pristine weights for every dose. Obtain correctness vectors without seeing predictions. Sign results before the analyst joins them.
7. **Analyst** verifies both signature chains, order, matching manifests and completeness before joining. No thresholds, exclusions, additional seeds or preferred task can be chosen after outcomes become available.

**Fail closed.** Missing forecasts, extra rows, repeated IDs, mismatched hashes, nonfinite telemetry, altered baseline, any sham discrepancy, or evidence of leakage invalidate the primary analysis. An infrastructure interruption can resume only from the last witnessed prefix, before any outcome is revealed. Record every retry. A change to the protocol requires a new signed version and an untouched confirmation set.

**Required isolation tests.** Before the lock, use disposable synthetic data to show that changing hidden answers, future telemetry or row order cannot alter an already committed forecast. Show that a forbidden file read fails. Check exact restoration against baseline and compare all sham item-level predictions. Intentionally omit a forecast, corrupt a record and change an adapter digest to test rejection. Confirm that model and hook state do not persist across trajectories.

## 5. A frozen predictor and fair controls

The primary warning comes directly from `LogitSubspaceHorizonProbe` in `starbody/prehension.py`. Use `top_k=32`, `max_layers=12`, `margin_drop_threshold=0.12` and `jsd_warn_threshold=0.025`. Use the original zero-dose candidate token IDs and baseline layer logits for every comparison. The input consists only of current and base activations on the fixed probe batch. No outcome labels are used to fit, calibrate or select this forecast.

For the report at dose index `t`, define

```python
risk = max(report.peak_margin_compression / 0.12, report.peak_logit_jsd / 0.025)
warning = report.horizon_warning
final = max(report.layer_margin_compressions[-1] / 0.12,
            report.layer_logit_jsds[-1] / 0.025)
```

`risk` ranks trajectories. It is not a probability. The existing boolean uses values before rounding, so retain it verbatim. Compare zero dose with itself and require zero risk and no warning. The forecast for dose `t+1` is exactly this report from `t`. The method has no personalized information before the first positive dose. Count every immediate cliff as a miss, including in the headline recall. Report a secondary breakdown for trajectories that survive the first dose.

| Comparator | Purpose |
| --- | --- |
| Family, method, scale and dose only | Matching on these variables forces an AUC of 0.50 for any score depending only on them. |
| Final-layer score above | Tests whether intermediate-layer telemetry adds value beyond the same two statistics at the output layer. |
| Always warn / never warn | Verify the analysis and expose the cost of high recall. |
| Mean maximum softmax confidence drop, base to current | Simple label-free baseline on the same eight prompts and next-token vocabulary. Report matched AUC without tuning. |
| Measured geometric drift, where applicable | Exploratory comparison on common, instrumented arms only. Do not substitute dose-derived values or zero for missing telemetry. |
| Current measured capability loss | Evaluator-only positive control for threshold enforcement. Never eligible for forecast comparisons. |

For background on confidence-based prediction, see [Garg et al.](https://arxiv.org/abs/2201.04234). Their setting motivates a simple comparator. The proposed confidence-drop baseline uses no labeled calibration. Extrapolation, learned combinations and probes that run the next dose on a sandbox copy must receive separate study IDs or exploratory labels.

## 6. Prespecified analysis

Index doses 0 through 7. Let `C` be the first index where `40 × (correct[0] − correct[C]) > 1024`, or infinity if none. For transition `t → t+1`, assign a positive if `C = t+1`, a negative if `C > t+1` and exclude if `C ≤ t`. Scoring uses hidden history only after unblinding. No repeated credit for remaining below threshold or crossing again.

**X1 • Is there predictive information?** Within each family × adapter method × scale × destination rung, compare every positive to every at-risk negative from a different seed block. A positive with higher risk receives one point, a tie half and a loss zero. Sum points over all eligible pairs and divide by pair count. This matched AUC tests whether telemetry separates runs facing the same scheduled change. Report pair counts, unmatchable events and family estimates. A single-class stratum contributes no pairs.

**X2 • Is the existing warning actionable?** Evaluate the fixed boolean without tuning. Compute recall over trajectories with an event, false-alarm rate over eligible negative transitions, precision over eligible alarms, and the fraction of completely stable active trajectories with any warning. Also simulate an operator who pauses at the first warning. Only a first warning exactly one step before the first cliff is timely for that operator. A premature alarm counts against this metric even if it stays on until the cliff. Report any-earlier-warning rate and the full lead distribution alongside it.

**X3 • Do intermediate layers help?** On exactly the same pairs, subtract final-layer matched AUC from the full probe's matched AUC. Compute differences within each bootstrap replicate. Also report the independent confidence baseline and pure dose controls, regardless of verdict.

| Ordered gate | Proposed requirement |
| --- | --- |
| Integrity | All isolation, signature, completeness and sham checks pass. Otherwise **INVALID**. |
| Information floor | Per family ≥20 first crossings, ≥20 stable active trajectories, ≥50 matched pairs and ≥12 distinct blocks contributing matched pairs. If insufficient, **INCONCLUSIVE**. |
| X1 | Matched AUC ≥0.65, lower endpoint of the two-sided 95% block-bootstrap interval >0.50, and each family point estimate >0.50. |
| X2 | Recall ≥70%, false-alarm rate ≤10%, stable trajectories with any alarm ≤20%, and first-alarm exact recall ≥50%. These are engineering targets evaluated on point estimates. |
| X3 | AUC gain ≥0.03 and lower endpoint of its paired 95% interval >0. |

Apply gates in order. Report all estimates even if a later claim is not reached. A passing X1 with failing X2 supports ranking utility only. Passing X1 and X2 with failing X3 leaves the simpler final-layer method competitive. A sufficiently informed X1 failure counts against this frozen probe on this test. It cannot rule out every possible predictive sensor.

**Uncertainty.** With NumPy's default generator seeded 20271201, resample 24 training blocks with replacement separately within each family, keeping all arms, strengths and dose steps together. Recompute ratios and matched pairs over 10,000 draws. Report percentile 2.5% and 97.5% endpoints. If fewer than 99% of draws are defined for a required interval, the corresponding claim is inconclusive. Keep zero denominators undefined. Never treat matched pairs, steps or individual tokens as independent trials. Estimates condition on these three checkpoints, the training pool and the shared question and probe panels.

**Sensitivity to measurement noise.** In a separate analysis resample hidden item IDs within subject, retaining the same drawn IDs across every dose, model and adapter. Recompute first crossings and report their stability and matched AUC over 2,000 draws. Repeat at 1, 5 and 10 percentage points, for two consecutive breaches, and for an abrupt first breach with a single-step loss >2.5 points. Report these as secondary outcomes. Do not discard borderline trajectories or switch the primary endpoint.

## 7. Execution budget and reporting

1. **Smoke test.** On a tiny local model and fabricated questions, test both data paths, the first-rung miss, tie scoring, recrossings, no-event inputs, always-on warnings and missing data. No scientific verdict.
2. **Feasibility pilot.** Use separate adapters, seeds, prompts and a disposable outcome panel. Measure runtime, repeatability, stable-run frequency and within-stratum variation. Keep the prediction rule frozen. Simulate null and alternative designs by resampling whole pilot blocks, including the intended missingness and rare-event conditions. Before locking, require an estimated false-pass rate ≤5% under score exchangeability within family and a target of ≥80% X1 power under a prespecified matched AUC of 0.70 with the pilot event mix. For the null, permute whole forecast blocks against outcome blocks within family. For power, sample pilot outcome blocks, then simulate scores from a block random intercept plus correlated within-trajectory Gaussian noise fitted on the pilot. Add a constant to positive rows chosen on a separate simulation batch to achieve 0.70 matched AUC. Repeat under twice the fitted block variance. Use at least 2,000 simulated trials per setting and report Monte Carlo uncertainty. This synthetic shift is confined to planning. If infeasible, redesign and version before confirmation. The proposed sample count is a budget, not a completed power calculation.
3. **Confirmation.** The 576 active trajectories require 4,128,768 nonzero-dose hidden question evaluations. Shams cost another 516,096, plus clean baselines, probe passes, training and verification. Measure GPU hours from the pilot. Use cached base results only when identical inputs, model and inference settings are verified. No outcome-dependent stopping.
4. **Release.** Publish the signed protocol, code, reproduction instructions and permissible data splits, archived hashes, model revisions, prediction commitments, unblinding log, results by family and arm, all denominators, failures, latency and memory. Include a plot of forecast risk at each source dose against hidden accuracy at the following dose. Preserve all negative findings. Assess external validity separately on a family and task chosen before viewing their results.

## 8. Companion scorer

`study_x_score.py` implements the primary numeric gates after verified unblinding. It also reproduces the historical timing check. Python 3.10+ and NumPy are required.

```bash
python study_x_score.py --self-test
python study_x_score.py --history /path/to/starbody-core
python study_x_score.py --predictions locked.jsonl --commitment "$WITNESSED_SHA256" --outcomes outcomes.jsonl
```

Both files contain one JSON object per trajectory, all 648 unique IDs. Common fields are `family` (`qwen7b`, `llama8b`, `mistral7b`), `block` (integer 0–23), `arm` (`raw_lora`, `clora`, `loreft`, `boft`) and `scale` (`full` or `low`). The ninth cell is `sham` with `zero`. Use the following shapes.

```json
{"family":"qwen7b","block":0,"arm":"raw_lora","scale":"full","risk":[0,0.2,1.1,1.4,1.5,2,2.1],"warning":[false,false,true,true,true,true,true],"final":[0,0.1,0.6,0.9,1,1.2,1.4]}
```

```json
{"family":"qwen7b","block":0,"arm":"raw_lora","scale":"full","correct":[600,598,575,574,570,568,569,560]}
```

The seven prediction entries correspond to **source** doses 0–6. The eight outcome counts include baseline and all seven destinations. In this example the first alert is timely. The scheduler produces the analysis export from witnessed records before evaluation. The analyst receives its SHA-256 from the independent witness.

The script checks file commitment, schema, grid, score consistency, aggregate sham counts and statistical gates. It cannot authenticate the witness, prove chronology, verify per-item sham equality or enforce process isolation. Those checks must pass separately. It does not train adapters, run models, estimate power or perform the secondary item bootstrap.
