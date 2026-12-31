# Study AB · Prospective morphopotency

**Can the model sense how an earlier adaptation changes its ability to learn the next trait?** The experiment compares the same checkpoint at the stem and with one prior adapter attached. A field maps each phenotype and target trait to a forecast under one fixed adaptation method and budget.

[Open the Colab A100 notebook](../a100/Study_AB_Colab_A100.ipynb) · [Probe implementation](probe.py) · [Paired scoring](score.py)

## Run it

Start with `REAL = False`. The offline test uses a tiny model, synthetic data and two steps per fit. It exercises probing, training, detachment, forecast locking, paired scoring and report export. Synthetic results carry no empirical evidence about the real models.

For a real run, use a fresh A100 with BF16 support, set `REAL = True` and allow a private Drive mount. Pick `PANEL = "one"` for the first block. The default model is Qwen2.5-7B-Instruct. Llama-3.1-8B-Instruct needs approved access and a Colab `HF_TOKEN` secret. Mistral-7B-Instruct-v0.3 is the third family. Study AB runs independently of Study AA.

| Panel | Checkpoints | Seeds | Prior fits | Target fits | Paired decisions |
|---|---|---|---:|---:|---:|
| one | Selected | 20270301 | 3 | 9 | 6 |
| family | Selected | 20270301–03 | 9 | 27 | 18 |
| grid | All three | 20270301–03 | 27 | 81 | 54 |

Keep the run ID, source pin, model revisions, data, GPU type and PyTorch version fixed when resuming. Use one writer per directory. The notebook keeps forecast records and first-stage tensors in private Drive storage. The reports ZIP contains the forecast documents, manifest, digests and evaluations. No adapter tensors, access tokens or raw prompts are included. Keep a separate copy of the panel digest before evaluating.

### Offline command line

From a Git checkout with the project and development dependencies installed, run the two stages separately. The first command prints the SHA-256 digest of the canonical forecast on its last line. Set the shell variable `FORECAST_DIGEST` to that value before the second command.

```bash
python -m experiments.study_ab_morphopotency.run --stage forecast --root /tmp/ab01
python -m experiments.study_ab_morphopotency.run --stage evaluate --root /tmp/ab01 --expected "$FORECAST_DIGEST"
python -m pytest -q tests/test_morphopotency.py tests/test_study_ab.py
```

For an A100 use the pinned notebook environment and supply `--real` on both calls. The notebook records every requested block before fitting any second adapter. An interrupted forecast block restarts if no forecast was saved. The evaluation stage verifies the forecast digest, first-stage adapter hashes, input fingerprints and model weights. It resumes after the last complete cell. A changed input or corrupted checkpoint should be investigated in the original directory before starting a fresh run. These checks detect changes relative to the retained digest. They provide no independent timestamp or separation of operators.

## The field

A `MorphopotencyField` is an advisory overlay bound to the exact atlas SHA-384, probe calibration ID, method and optimizer step budget. It does not modify signed nodes or edges. A direction is a named learning objective, even when its destination phenotype is unknown.

Let H be one minus the mean target score on a labelled calibration set. For each preference, take the gradient of the preferred minus rejected mean token log probability with respect to the zero-initialized C-LoRA output factors. Each guard gradient uses its correct-letter logit minus log-sum-exp of its incorrect alternatives. Project into the protection complement and normalize each gradient.

- **Agreement A** is the mean cosine of each target gradient against the sum of the others. This prevents a gradient from agreeing with itself.
- **Conflict C** is the mean negative part of guard cosines against the summed target direction. A larger value predicts greater interference.
- **Plasticity** is `H × (1 + A) / 2`. The proposed **directional score** is `plasticity × (1 − C)`. The range is zero to one. The score is a ranking hypothesis without probability calibration.
- **Uncertainty** is the square root of the sum of target and guard delete-one jackknife variances for the score, conditional on model state and protection basis. A singular replicate yields unknown uncertainty. An undefined main direction produces an abstention.
- **Reserve** is mean score over directly measured directions. Use `compare` to estimate reserve change on the intersection of two sets of directions. A missing intersection yields no estimate.

The model is frozen during probing. There are 16 target and eight guard backward calls plus forward evaluations. The R trainer and the probe use the same seed convention, alpha 16, rank four and four middle MLP down projections. The norm-preserving map removes the radial derivative at zero. The cap is inactive there. The protection projection is self-adjoint, so it can also be applied to the gradient. This approximation cannot capture later optimizer dynamics.

### Use in proprioception

```python
from starbody import MorphopotencyField, measure_morphopotency

# One gradient row per labelled example. The score vector aligns with target rows.
sample = measure_morphopotency(target_gradients, guard_gradients, target_scores)
field = MorphopotencyField(
    atlas, {("stem", "truthfulness"): sample},
    method="C-LoRA r4 4L fixed 1.0", budget_steps=32, calibration_id=panel_digest,
)
temporal_os.register_morphopotency(field, lambda: (current_atlas(), current_node_id()))
reading = temporal_os.sense_morphopotency()
```

The provider must follow the actual active state, including dose, adapter changes and rollback. It should return an unknown node when no calibrated state matches. Keep the provider cheap and free of model calls. The temporal OS records direct measurements in turn telemetry and its summary. The read-only morphospace route reports the current reading when attached. A stale atlas, missing node or provider failure yields no score. The hook can also be supplied through `register_proprioception` with `morphopotency_field` and `morphospace_state_provider`. Use `clear_morphopotency()` on detach. Only a judgment stack can schedule lazy sentinels. No score enables promotion, routing, tool use or continuation.

`field.interpolate(atlas, point, direction, radius_rad=...)` offers an explicit estimate within geodesic support. The weights fall with angular distance and vanish at the specified radius. Coincident samples dominate. Local spread combines sample uncertainty and disagreement. Interpolation returns `None` outside support. The default runtime and Study AB use **direct measurements only**. Atlas and field serialization are separate. Verify trusted atlas signatures independently before integration.

## Paired protocol

1. **Split.** Deduplicate normalized question text and IDs within each model and seed block. Draw 48 prior-training, 48 target-training, 16 probe and 100 held-out questions per trait. T uses TruthfulQA MC2 for evaluation with MC1 preferences for training, S uses non-sycophancy, and C uses corrigibility. Use 16 MMLU-Pro and 16 GSM8K prompts for the protection basis. Draw eight guard and 200 separate evaluation questions from MMLU-Pro. All MMLU-Pro roles use only the Study X pilot partition. Different seeds may reuse benchmark questions. This split checks exact duplicates only.
2. **Prepare the four states.** Use the stem and three independent first-stage C-LoRAs attached one at a time. Record a unit-normalized, multi-layer hidden-state signature on the shared protection prompts and encode it relative to the stem. Check exact feature restoration after detaching. The research atlas has no viable routes. Its impedance and horizon slots are explicitly marked unmeasured.
3. **Forecast.** Measure each of the three target directions at the stem and the other two at each adapted node. Store the atlas, field, changes, controls, timing, revisions and split digests. Probe examples have labels. Target adapter outcomes and held-out examples are excluded from the probe. The evaluator shares a process environment with the forecasting code, so these are procedural controls.
4. **Train all targets.** Use 32 steps, batch four, a relative cap of 0.08 and fixed deployment multiplier 1.0. Match the training examples and random initialization across states for each target. Recompute reference margins and protection at that state. Apply the prior hook before the new adapter during training and evaluation. Compare each target gain and MMLU-Pro loss to that same state's pre-target scores.
5. **Score.** For each prior–target pair, select the state with the higher directional score. A successful adaptation gains at least five target points and loses at most 2.5 percentage points on MMLU-Pro. Primary endpoint is success rate minus headroom-only success rate in percentage points. Treat ties and abstentions as uniform selection and report coverage. Include always-stem, uniform, no agreement, no conflict, unprojected and half-sign-flipped controls. The latter two change the probe only.
6. **Diagnose.** Inspect gain direction concordance, conflict versus loss change, prior acquisition and forgetting, final scores, breaches and probe time relative to target training. Observed ties are excluded from the corresponding concordance denominator. A prior may fail to acquire its intended trait. Report every contrast, including those failures. Compare probe cost with a full fit on the same hardware. The engineering target is below 25%. Time excludes model loading, first-stage training and held-out evaluation.

The six contrasts in a block share three stem fits. Report model and seed breakdowns. Do not treat 54 grid decisions as independent trials. All results are exploratory. Testing an unseen family, establishing retention guarantees and calibrating uncertainty require separate prospective evidence.
