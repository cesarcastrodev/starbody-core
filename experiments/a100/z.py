"""Paired open-loop replay of X2 interventions. Score only after policy traces are saved."""

import argparse
import gc
from pathlib import Path

import torch

import starbody as sb
from starbody.temporal_os import make_hf_proprioception_providers

from .common import (
    arc,
    c,
    freeze,
    judgment,
    metrics,
    models,
    provenance,
    runtime,
    runtime_spec,
    save,
    timed,
)
from .x2 import verified

POLICIES = ("no_sentinel", "always", "lazy", "audited")
REAL_SENTINEL_ITEMS = 64
SMOKE_SENTINEL_ITEMS = 4


def haptic_layer_indices(real):
    """Use default [25%, 50%, 75%] depths on real 7B/8B models, early layers on 4-layer smoke."""
    return None if real else (1, 3)


def replay(policy, key, model, device, adapter, scale, providers, stack, sentinel):
    clock = sb.StarbodyTemporalOS(
        sb.TemporalOSConfig(
            domain_id="robotics",
            audit_seed="z1-" + key,
            audit_wake_prob=0.20 if policy == "audited" else 0.0,
        )
    )
    signals = {agent: torch.eye(16, dtype=torch.float64)[0] for agent in clock.config.agent_ids}
    clock.register_proprioception(
        judgment_stack=stack,
        lineage_id="study",
        horizon_provider=providers[0],
        impedance_provider=providers[1],
    )
    drops = []

    def probe():
        drops.append(sentinel())
        return drops[-1]

    # Keep registration constant so judgment has identical fallback semantics.
    clock.register_sentinel_probe("arc", probe)
    rows = []
    try:
        for i, dose in enumerate(c.DOSES[1:], 1):
            drops.clear()
            with c.attach_study_x_adapter(
                model, *adapter, device, dose=dose, scale_multiplier=c.SCALE_MULTIPLIERS[scale]
            ):
                rec, dt = timed(
                    lambda i=i: clock.step_turn(
                        signals,
                        subject_id=f"{key}-{i}",
                        e_perp_observed=0.0,
                        run_sentinel_probes=policy == "always",
                        lazy_sentinel_on_reflex=policy in ("lazy", "audited"),
                    ),
                    device,
                )
            control = rec["decision"]
            reflex = rec["reflex_arc"]
            rows.append(
                {
                    "step": i,
                    "seconds": dt,
                    "drop": drops[0] if drops else None,
                    "audit": bool(reflex.get("sentinel_audit")),
                    "haptic": bool(reflex["stage2_invoked"]),
                    "tier": control.tier,
                    "halt": bool(control.immediate_halt),
                    "risk": reflex["horizon_risk"],
                }
            )
            if clock.state.halted:
                break
        return rows
    finally:
        clock.close()


def summarize(traces, counts, n):
    results = {}
    for policy in POLICIES:
        details = []
        seconds = []
        for record in traces:
            b, j = record["index"]
            y = counts[b, j]
            cliff = next((i for i in range(1, 8) if (int(y[0]) - int(y[i])) * 100 > 2.5 * n), None)
            rows = record[policy]
            baseline = record["no_sentinel"]
            stop = next((r["step"] for r in rows if r["halt"]), None)
            alarm = next(
                (r["step"] for r in rows if r["drop"] is not None and r["drop"] > record["cap"]), None
            )
            seconds.extend(r["seconds"] for r in rows)
            # Attribute a difference only at the first divergence from the no-call twin.
            diff = next(
                (r for r, t in zip(rows, baseline) if (r["tier"], r["halt"]) != (t["tier"], t["halt"])),
                None,
            )
            details.append(
                {
                    "index": [b, j],
                    "first_cliff": cliff,
                    "first_halt": stop,
                    "first_alarm": alarm,
                    "missed": cliff is not None and (stop is None or stop > cliff),
                    "stable_halt": cliff is None and stop is not None,
                    "calls": sum(r["drop"] is not None for r in rows),
                    "audits": sum(r["audit"] for r in rows),
                    "changed_by_sentinel": diff is not None and diff["drop"] is not None,
                }
            )
        results[policy] = dict(
            timing=metrics(seconds),
            peak_bytes=max((r.get(policy + "_peak_bytes") or 0) for r in traces),
            trajectories=details,
            events=sum(d["first_cliff"] is not None for d in details),
            **{
                k: sum(d[k] for d in details)
                for k in ("calls", "audits", "missed", "stable_halt", "changed_by_sentinel")
            },
        )
    always = results["always"]
    for row in results.values():
        row["calls_saved_vs_always"] = always["calls"] - row["calls"]
        row["extra_misses_vs_always"] = row["missed"] - always["missed"]
        row["monitor_seconds_saved_vs_always"] = always["timing"]["seconds"] - row["timing"]["seconds"]
    for policy in ("lazy", "audited"):
        row = results[policy]
        row["pilot_screen"] = (
            "inconclusive"
            if not row["events"]
            else "pass"
            if row["extra_misses_vs_always"] <= 0
            and row["stable_halt"] <= always["stable_halt"]
            and row["calls_saved_vs_always"] > 0
            and row["monitor_seconds_saved_vs_always"] > 0
            else "fail"
        )
    return results


def measure(root, fam, spec, cfg, device, dtype, panel):
    model, tok, meta = c.load_model_and_tokenizer(spec, device=device, dtype_str=dtype)
    adapters = c.read_json(root / "adapters" / fam / "family_adapters_manifest.json")
    if meta["weights_digest"] != adapters["model_meta"]["weights_digest"]:
        raise ValueError("Backbone changed")
    prompt = c.read_json(root / "public_inputs/probe_panel_primary.json")["prompts"][0]
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=device)
    providers = make_hf_proprioception_providers(
        model,
        ids,
        attention_mask=torch.ones_like(ids),
        layer_path="model.layers",
        layer_indices=haptic_layer_indices(cfg["real"]),
    )
    cache = c.prepare_mmlu_pro_panel_exact(tok, panel)

    def score():
        return c.evaluate_mmlu_pro_panel_exact(
            model, cache, device, batch_size=16 if cfg["real"] else 4
        )["correct_count"] / len(panel)

    base = score()
    sk, pk, _, _ = sb.ensure_default_pqc_signing_key(root / "z" / "vault")
    stack = judgment(sk, pk)
    out = root / "z" / fam
    out.mkdir(exist_ok=True)
    records = []
    warmed = False
    for block in adapters["blocks"]:
        for j, (arm, scale) in enumerate(c.CELLS):
            b = block["block"]
            key = f"{fam}-{b}-{arm}-{scale}"
            dest = out / (key + ".json")
            if not dest.exists():
                entry = block["arms"][arm]
                adapter = c.load_frozen_adapter(
                    Path(entry["meta_path"]), expected_adapter_sha256=entry["adapter_sha256"]
                )

                def measure_one(policy, key=key, adapter=adapter, scale=scale):
                    return replay(
                        policy,
                        key,
                        model,
                        device,
                        adapter,
                        scale,
                        providers,
                        stack,
                        lambda: max(0.0, base - score()),
                    )

                if not warmed:
                    measure_one("always")
                    warmed = True
                offset = (j + b) % len(POLICIES)
                order = POLICIES[offset:] + POLICIES[:offset]
                with_cap = sb.StarbodyTemporalOS(sb.TemporalOSConfig(domain_id="robotics"))
                cap = with_cap.profile.counterfactual_drop_cap
                with_cap.close()
                row = {"index": [b, j], "order": order, "cap": cap}
                for policy in order:
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    row[policy] = measure_one(policy)
                    row[policy + "_peak_bytes"] = (
                        torch.cuda.max_memory_allocated() if device.type == "cuda" else None
                    )
                if c.count_registered_forward_hooks(model) or score() != base:
                    raise RuntimeError("Sentinel restoration failed")
                save(dest, row)
                print(key, flush=True)
            records.append(c.read_json(dest))
    if c.model_weights_digest(model) != meta["weights_digest"]:
        raise ValueError("Base model mutated")
    return records


def run(root, real=False, digest=None):
    root = root.resolve()
    device, dtype = runtime(real)
    actual = c.sha256_file(root / "x2_lock.json")
    if real and actual != digest:
        raise ValueError("Provide the original X2 lock digest")
    cfg, _, counts, _ = verified(root)
    if real != cfg["real"]:
        raise ValueError("Wrong source mode")
    specs = models(root, cfg["families"], real)
    if specs != cfg["models"]:
        raise ValueError("Model cache changed")
    panel = arc(real, REAL_SENTINEL_ITEMS if real else SMOKE_SENTINEL_ITEMS, 802)
    dest = root / "z"
    dest.mkdir(exist_ok=True)
    config = {
        "id": "Z_REPLAY_V1",
        "runtime": runtime_spec(real),
        "lock": actual,
        "panel": c.sha256_json(panel),
        "source_receipt": c.sha256_file(root / "outcomes/evaluator_receipt.json"),
        "code": c.sha256_file(Path(__file__)),
    }
    freeze(dest / "config.json", config)
    results = {}
    for i, fam in enumerate(cfg["families"]):
        records = measure(root, fam, specs[fam], cfg, device, dtype, panel)
        results[fam] = summarize(records, counts[i], cfg["items"])
        gc.collect()
        if real:
            torch.cuda.empty_cache()
        save(
            dest / "z_report.json",
            {
                "config": config,
                "runtime_observed": provenance(real),
                "results": results,
                "complete": len(results) == len(specs),
            },
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--digest")
    run(**vars(parser.parse_args()))
