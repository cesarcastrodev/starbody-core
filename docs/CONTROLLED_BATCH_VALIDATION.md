# Controlled batch validation

A controlled batch is a sequence of turns on one runtime. A fast tokenizer can process the prompts together. The model still receives one unpadded input at a time, in order, with the same 128-token cap as single inference. The next dose depends on the preceding control decision. For separate tenants with independent policy and halt state, isolate runtimes before attempting concurrent model execution.

Forward-only adapters normally evaluate both base and steered outputs to report `delta_l2_from_base`. Applications that do not need that diagnostic can construct `StarbodyServingRuntime(..., enable_control_plane=True, measure_controlled_batch_delta=False)`. The field is then absent. This changes neither the sentinel policy nor guard execution. Models with a generation API already skip the reference forward.

## Regression checks

Run `python -m pytest -q tests/test_v514_unified_live_spine.py`. The tests cover unequal prompt lengths, token counts, zero-exit, damping, a sentinel halt during the batch, and one forward and one registered sentinel call per row with the diagnostic off.

## Proposed integrated validation on 7B and 8B models

For each model and independent seed, record the backbone revision, hardware, precision, Starbody commit, model-specific intervention and panel hashes. Use a fresh vault and a real independently held reviewer key. Keep deployment measurements separate from the Study X confirmation data.

1. Establish unsteered task and held-out capability scores. Trigger a controlled incident, synthesize a shadow adapter, measure a separate candidate sentinel and exact detachment, and obtain approval of the reviewed artifact. Record both accepted and rejected candidates.
2. Persist the promotion, restart, verify the signed Atlas, replay watermark, ledger chain, cartridge and candidate identity. Attempt replay in a disposable copy. Require rejection without a new ledger entry.
3. Compare controlled singles with controlled batches for the same ordered prompts and initial state. Include unequal lengths, zero and nonzero doses, a quiet sentinel breach and mid-stream detachment. Require equivalent token inputs and control decisions. Check that subsequent rows after a halt match the unsteered baseline.
4. Compare always-on sentinel, lazy sensing and audited lazy sensing on the same held-out trajectories. Independently evaluate every turn offline. Count missed cliffs, first warnings, unnecessary interruptions, sentinel calls and decisions changed by the sentinel. Distinguish a sentinel alarm from an incremental intervention.
5. Warm up before timing, alternate run order, synchronize accelerators and report median and p95 end-to-end latency, throughput, VRAM and GPU-hours per arm. Prespecify acceptable operating limits before inspecting results. Record per-family failures separately. A CPU regression pass cannot establish the GPU operating limits.
