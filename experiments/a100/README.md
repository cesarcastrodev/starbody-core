# Starbody studies on a Colab A100

These are exploratory research runs. The notebooks default to synthetic smoke mode. Sanitized A100 `dev01` reports for **Study X2** and **Study Z** are archived in [results/dev01/SUMMARY.md](results/dev01/SUMMARY.md) ([SHA256SUMS.txt](results/dev01/SHA256SUMS.txt)): both reported negative results for `LogitSubspaceHorizonProbe` (adding `risk`/`final` lowered matched AUC vs `geom_drift` across all pooled thresholds; `lazy` and `audited` failed the Z pilot screen on all 3 families while `always` caught `40/61` cliffs on time and `55/61` within `+1` step with `0/12` sham halts). **Study AA was not run on A100** (offline smoke only).

| Notebook | Question | Real input | Report |
|---|---|---|---|
| [X2](Study_X2_Colab_A100.ipynb) | Do Starbody features add predictive value over drift alone? | Fresh development grid | x2_report.json |
| [Z](Study_Z_Colab_A100.ipynb) | What does each monitoring policy cost and miss? | Completed X2 grid and original lock digest | z/z_report.json |
| [AA](Study_AA_Colab_A100.ipynb) | Can a reviewed intervention survive restart, serve and detach? | One model and seed per run, independent reviewer | aa_report.json |

## Study AB · Morphopotency

[Study AB notebook](Study_AB_Colab_A100.ipynb) · [Protocol and field API](../study_ab_morphopotency/README.md)

AB runs independently of AA and uses its own pinned runner. Start with the CPU smoke run. For an A100 pilot choose the one-block panel, enable real mode and use a private Drive run ID. The notebook records the full panel of forecasts before target training and exports a reports ZIP. Resume using the same settings. See the protocol for resources, thresholds and limitations.

## First run

1. Open a notebook in Colab. Leave `REAL = False` and run the cells in order. Setup installs packages and checks out the pinned runner commit. The smoke workload makes no Hugging Face requests. A CPU runtime suffices.
2. For a real run, use a fresh A100 runtime with BF16 support. Grant the notebook access to a read-only Colab secret named `HF_TOKEN`. Obtain access to the requested models in advance. X2 and Z use Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3. AA runs one selected family. The notebooks use Colab's PyTorch and a separate environment for the pinned experiment dependencies.
3. Set `REAL = True` and run setup again. Budget roughly 50 GiB of local cache for three BF16 backbones plus working space. The GPU check rejects CPU and other accelerators. Timing and capacity on the actual Colab runtime remain to be measured. A full grid can span sessions.
4. Keep X2 and Z under one private Drive run ID. The path contains signing keys, hidden panels, trainer artifacts and per-item outcomes. Never publish that directory. Use one writer. Keep the same checkout, absolute paths and A100 runtime class/dtype for resume (`A100-40GB` and `A100-80GB` are both accepted under `NVIDIA_A100`, while reports record the exact observed GPU and PyTorch version). When merging updates to `main`, use a merge commit rather than squash-merging (or update `PIN` afterwards) so each notebook's pinned runner commit stays reachable. The reports can be downloaded separately.
5. AA uses local storage for its lock files and vault. Arrange an available reviewer before spending GPU time. Download the report before the runtime is reclaimed. A disconnect during human review requires a fresh run and a new signed proposal.

Run smoke tests outside Colab from a Git checkout with the signing dependencies installed.

```bash
python -m pip install -e '.[pqc,dev]'
python -m pytest -q tests/test_a100_studies.py tests/test_v515_developmental_loop.py
```

## X2 development protocol

Follow [the paired comparison plan](../STUDY_X2.md). Use four fresh blocks per family with a 200000 seed offset, eight active arm/scale cells, a sham, seven transitions and 512 MMLU-Pro questions. This is a feasibility grid. It does not determine the sample size for an independent replication.

- The custodian reconstructs the archived 128-item pilot with its original seeds and checks the hidden panel hash. It removes the pilot duplicate groups and checks exact and near overlap. A changed dataset or tokenizer can prevent reconstruction. Stop for custodian review if this happens. Only the development partition is eligible. The v1 confirmation partition remains unused.
- Fit two standardized logistic regressions on at-risk rows from the hash-checked archived pilot using severe cliffs (`> 10` percentage points, above 2 binomial SE on `n = 128`). Both use unit L2 regularization and an unpenalized intercept. The augmented fit adds frozen risk and final-layer risk to geometric drift. Each operating threshold is the pilot 90th percentile. Freeze the fits, scores, thresholds, input hashes and code before scoring outcomes. Evaluate on the fresh 512-item development panel at `eval_batch_size=16` on A100 (override with `--eval-batch-size` if needed).
- The lock cell runs training and witnessed forecasts. Record the SHA256 of `x2_lock.json` independently with a timestamp before evaluation. The evaluation cell requires this digest. Use the same digest for Z. The previous Study X transport schemas remain unchanged. The separate X2 envelope identifies this run.
- Primary evaluation reports matched AUC differences, next-step recall, stable trajectories interrupted and family-specific results at 2.5, 5 and 10 points (with `x2.json` locking the commit, dtype and `NVIDIA_A100` hardware class for multi-session resume, and `x2_report.json` recording exact GPU and PyTorch provenance). The 10000 paired draws resample blocks within family, holding the panel fixed. No matches or fewer than 99% valid draws are inconclusive. The predeclared criterion for incremental discrimination is a positive lower bound on the preregistered interval in an independent replication.
- The original evaluator checks per-item sham equality and base restoration. The analyst verifies signed receipts, chronology and the witness chain. Separate subprocesses and role keys in one account provide an audit trail. Independent custody, external timestamping, item sampling uncertainty and replication remain open.

On interruption, rerun setup and the same stage. Training resumes verified arms, forecasting resumes its signed prefix, evaluation reuses completed trajectory checkpoints. Keep partial files private and trusted. If damaged or inconsistent, preserve them for inspection and start a fresh run. Never re-lock a run with outcomes.

## Z monitoring replay

Z reuses X2 outcomes as the offline reference for every dose, including doses beyond a simulated halt. The policy receives live horizon and haptic measurements (at default `[25%, 50%, 75%]` mid-depth layers via `layer_indices=None` on real 7B/8B models) and a separate 64-question ARC Challenge validation sentinel (`1/64 = 1.56% <= 2.5%` robotics cap, `2/64 = 3.13% > 2.5%` halt, evaluated at `batch_size=16`). It receives no X2 outcome labels. Replay holds incident signals fixed and rotates policy order across cells. This estimates monitoring overhead on a fixed dose sequence. Closed-loop adaptation and serving latency require separate measurements.

- Run the same Temporal OS stack with calls disabled, always enabled, lazy, and lazy with a 20% broker audit plus the first eligible quiet turn. A registered probe remains present in the disabled arm to hold fallback behavior constant.
- Match the first halt to the first strict 2.5-point crossing. A later or absent halt is a miss. Count halts on stable trajectories, first sentinel alarms, calls, audit calls and the first tier or halt difference from the disabled arm. Counts include the sham control. A concurrent halt can be too late to prevent the current output.
- Compare synchronized monitoring seconds, median and p95 turn cost, throughput, peak allocated memory and calls per family. Timing excludes adapter mounting, offline scoring, calibration and warmup. Early halts shorten exposure. Inspect both total time and per-turn cost.
- The exploratory screen requires fewer calls and less total monitoring time than always-on with no additional misses or stable halts. Zero events are inconclusive. Passing this screen cannot establish noninferiority.

## AA external review and recovery

Use a separate trusted workstation and the pinned runner commit with `.[pqc]` installed. The independent reviewer creates a fresh study-only key pair once.

```bash
python -m experiments.a100.reviewer ./aa-reviewer
sha256sum ./aa-reviewer/keys/starbody_hybrid_pub.json
```

Give the operator only the public JSON and separately confirm its digest. Never transfer the private PEM files. The operator uploads the public file as `/content/reviewer.json` using the Colab Files pane. The notebook requires the reviewer name and expected public-file digest before synthesis.

The operator sends the downloaded `request.json` to the reviewer through a trusted channel. Review the proposed identity, candidate, scope, model revision, data hashes, task and sentinel measurements and signed-artifact digests. The reviewer runs the following from the checkout.

```bash
python -m experiments.a100.reviewer ./aa-reviewer --request request.json
```

Press Enter to decline. To approve, enter the candidate ID after checking the request. Return only the resulting `approval.json`. Use a separate output directory or archive the previous approval before reviewing another run. In Colab, type `approved` and upload the record, or press Enter to record a decline. The role and signer must match. Approval is limited to this simulated research workflow.

Repeat independently per family and prespecified seed, for example 701, 702 and 703. Use the same model revision within each family. Record failed, declined and inadmissible runs. The seed varies the ARC panel and simulated incident. The domain, anchor chart, horizon inputs and live breach injections are fixtures. The model, synthesized adapters, task and sentinel scoring on disjoint 32-item ARC subsets, signatures, publication and serving are exercised directly.

Require an admissible positive dose, external signature, verified restoration of the signed promotion in fresh objects, replay rejection on a copied watermark, matching input tokens and decisions for singles and batches, a halt on the second turn, unsteered continuation and exact final logit and weight restoration. Inspect measured logit change separately to detect ineffective interventions. Timings use warmup followed by ten alternating paired repetitions. No latency SLA or clinical readiness is implied. A fresh object graph tests reload within one process. Abrupt process exit and competing writers are separate CPU regressions.

## Storage boundary

Use a local filesystem with working process locks, atomic rename and durable sync for promotion. A worker holding stale allostasis state must reopen the vault before retrying. Call `recover_promotion` with the pinned public key on startup before serving. The restored promotion count covers committed ratchets in that dedicated scope and ledger through the signed head. Local process tests cover contention, abrupt exit and simulated disk exhaustion. Distributed storage, physical power loss and concurrent inference on a shared model are outside these tests.
