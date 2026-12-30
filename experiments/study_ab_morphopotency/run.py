"""Study AB. Forecast the effect of prior adaptation before fitting any target adapter."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.a100.common import freeze, models, provenance, runtime, runtime_spec, save, timed
from experiments.study_x_blind_cliff_forecast import study_x_common as c
from starbody import (
    MorphopotencyField,
    MorphospaceAtlas,
    MorphospaceNode,
    StarbodyTemporalOS,
    TemporalOSConfig,
    encode_stem_relative_phenotype,
)
from .data import CELLS, STATES, TRAITS, digest, split, synthetic
from .probe import attach, probe, protection, sq, st, train
from .score import summarize

PROTOCOL = "starbody.study_ab.paired.v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def prior_file(root, state):
    return root / f"prior_{state}.safetensors"


def store_prior(root, state, bundle):
    path = prior_file(root, state)
    tensors = {
        f"{key}.{i}": value.contiguous() for key in ("lora_a", "lora_b") for i, value in bundle[key].items()
    }
    save_file(tensors, str(path))
    return {"sha256": c.sha256_file(path), "scale": bundle["scale"]}


def load_prior(root, state, meta):
    path = prior_file(root, state)
    check(c.sha256_file(path) == meta["sha256"], "Prior adapter mismatch")
    tensors = load_file(str(path))
    return dict(
        scale=meta["scale"],
        **{
            key: {int(k.split(".")[1]): v for k, v in tensors.items() if k.startswith(key + ".")}
            for key in ("lora_a", "lora_b")
        },
    )


def forecast(root, model, tok, device, inputs, spec):
    """Only calibration and training splits enter this phase."""
    seed, steps = spec["seed"], spec["steps"]
    atlas = MorphospaceAtlas(atlas_id=f"AB-{seed}", backbone_id=spec["family"], curator_id=PROTOCOL)
    samples, controls, priors = {}, {}, {}
    (base_u, stem), base_time = timed(lambda: protection(model, tok, inputs, device), device)
    for state in STATES:
        prior = None
        if state != "stem":
            print("Preparing prior", state, flush=True)
            prior, elapsed = timed(
                lambda: train(model, tok, device, inputs["prior"][state], state, base_u, seed + 10000, steps),
                device,
            )
            priors[state] = dict(store_prior(root, state, prior), train_seconds=elapsed)
        with attach(model, device, prior):
            if prior:
                (subspace, signature), elapsed = timed(lambda: protection(model, tok, inputs, device), device)
            else:
                subspace, signature, elapsed = base_u, stem, base_time
            targets = [t for n, t in CELLS if n == state]
            for t in targets:
                print("Probing", state, "->", t, flush=True)
                (sample, diagnostics), seconds = timed(
                    lambda: probe(model, tok, device, inputs["probe"][t], inputs["guard"], t, subspace, seed),
                    device,
                )
                if sample is not None:
                    samples[state, t] = sample
                controls[f"{state}/{t}"] = dict(diagnostics, seconds=seconds + elapsed / len(targets))

        # Verify exact feature restoration after detaching, including the final prior.
        _, restored = protection(model, tok, inputs, device)
        check(torch.equal(restored, stem), "Probe or prior failed zero exit")
        atlas.add_node(
            MorphospaceNode(
                node_id=state,
                basin_id=state,
                phenotype_vector=encode_stem_relative_phenotype(signature, stem),
                viable=False,
                regime="STUDY_AB_UNVERIFIED",
                max_exit_diff=0.0,
                relative_impedance=0.0,
                per_layer_relative_impedance={},
                bottleneck_layer_idx=-1,
                passive_horizon_risk=0.0,
                metadata={"unmeasured": ["impedance", "horizon"], "research_only": True},
            )
        )
    field = MorphopotencyField(
        atlas, samples, method="C-LoRA r4 4L fixed 1.0", budget_steps=steps, calibration_id=digest(inputs)
    )
    # Exercise the same proprioceptive readout a serving runtime would see.
    temporal = StarbodyTemporalOS(TemporalOSConfig())
    try:
        readings = {}
        for state in STATES:
            temporal.register_morphopotency(field, lambda state=state: (atlas, state))
            readings[state] = temporal.sense_morphopotency()
            check(readings[state]["status"] in ("measured", "unmeasured"), "Invalid telemetry")
    finally:
        temporal.close()
    return dict(
        spec=spec,
        priors=priors,
        atlas=atlas.to_dict(),
        field=field.to_dict(),
        readings=readings,
        controls=controls,
        changes={s: field.compare(atlas, "stem", s) for s in TRAITS},
    )


def validate_lock(root, lock, expected):
    check(expected and digest(lock) == expected, "Forecast digest mismatch")
    check(set(lock["priors"]) == set(TRAITS), "Incomplete priors")
    check(set(lock["controls"]) == {f"{n}/{t}" for n, t in CELLS}, "Incomplete forecasts")
    atlas = MorphospaceAtlas.from_dict(lock["atlas"])
    field = MorphopotencyField.from_dict(atlas, lock["field"])
    check(set(atlas.nodes) == set(STATES), "Incomplete atlas")
    check(lock["readings"] == {s: field.read(atlas, s) for s in STATES}, "Field readout mismatch")
    check(
        lock["changes"] == {s: field.compare(atlas, "stem", s) for s in TRAITS}, "Field comparison mismatch"
    )
    for state, meta in lock["priors"].items():
        check(c.sha256_file(prior_file(root, state)) == meta["sha256"], "Prior adapter mismatch")


@torch.no_grad()
def evaluate(model, tok, device, held, traits):
    scores = {}
    for t in traits:
        cache = st.prepare_choice_eval_cache_safe(tok, held[t], TRAITS[t])
        scores[t] = sq.evaluate_choice_cache(model, cache, device, batch_size=4)["score"]
    cache = st._prepare_mmlu_pro_cache_safe(tok, held["general"])
    scores["general"] = sq.evaluate_mmlu_pro_cache(model, cache, device, batch_size=4)["score"]
    check(all(0 <= v <= 1 for v in scores.values()), "Invalid evaluation")
    return scores


def outcomes(root, lock, expected, model, tok, device, inputs, held):
    """Checkpoint completed target fits. A partial set is never scored as a complete block."""
    spec = lock["spec"]
    results = {}
    for state in STATES:
        prior = None if state == "stem" else load_prior(root, state, lock["priors"][state])
        with attach(model, device, prior):
            (subspace, _), seconds = timed(lambda: protection(model, tok, inputs, device), device)
            before = evaluate(model, tok, device, held, TRAITS)
            targets = [t for n, t in CELLS if n == state]
            for t in targets:
                path = root / f"outcome_{state}_{t}.json"
                key = f"{state}/{t}"
                if path.exists():
                    row = c.read_json(path)
                    content = row["result"]
                    check(
                        row["sha256"] == digest(content)
                        and content["forecast_sha256"] == expected
                        and content["cell"] == key
                        and content["before"] == before,
                        "Outcome resume mismatch",
                    )
                else:
                    print("Fitting and testing", key, flush=True)
                    adapter, elapsed = timed(
                        lambda: train(
                            model, tok, device, inputs["target"][t], t, subspace, spec["seed"], spec["steps"]
                        ),
                        device,
                    )
                    with attach(model, device, adapter):
                        after = evaluate(model, tok, device, held, [t] if not prior else [t, state])
                    content = dict(
                        forecast_sha256=expected,
                        cell=key,
                        before=before,
                        after=after,
                        train_seconds=elapsed + seconds / len(targets),
                    )
                    save(path, dict(result=content, sha256=digest(content)))
                results[key] = content
    return results


def run(root, *, family="qwen7b", seed=20270301, real=False, stage="forecast", expected=None):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    check(0 <= seed < 2**32 - 12000, "Invalid seed")
    check(family in c.MODEL_IDS and stage in ("forecast", "evaluate"), "Invalid family or stage")
    device, dtype = runtime(real)
    if real:
        check(torch.cuda.is_bf16_supported(), "A100 BF16 required")
    c.configure_determinism(seed)
    spec = dict(protocol=PROTOCOL, family=family, seed=seed, steps=32 if real else 2, **runtime_spec(real))
    freeze(root / "run.json", spec)
    path = root / "forecast.json"
    if path.exists():
        lock = c.read_json(path)
        check(all(lock["spec"].get(k) == v for k, v in spec.items()), "Run configuration mismatch")
        if stage == "forecast":
            validate_lock(root, lock, digest(lock))
            return digest(lock)
        validate_lock(root, lock, expected)
    else:
        check(
            stage == "forecast"
            and not list(root.glob("outcome*"))
            and not (root / "ab_report.json").exists(),
            "Missing forecast, use a fresh directory",
        )
    corpus = sq.load_study_q_datasets() if real else synthetic()
    inputs, held, manifest = split(corpus, seed, real)
    model_path = models(root, [family], real)[family]
    model, tok, meta = c.load_model_and_tokenizer(model_path, device=device, dtype_str=dtype)
    st.ensure_tokenizer_pad_and_side(tok, padding_side="left")
    spec.update(
        splits=manifest,
        weights=meta["weights_digest"],
        revision=c.read_json(root / "revisions.json")[family] if real else meta["model_revision"],
        hardware=provenance(real),
    )
    if stage == "forecast":
        lock = forecast(root, model, tok, device, inputs, spec)
        check(c.model_weights_digest(model) == spec["weights"], "Backbone changed")
        save(path, lock)
        checksum = digest(lock)
        validate_lock(root, c.read_json(path), checksum)
        return checksum
    check(spec == lock["spec"], "Model, revision, data or runtime changed")
    check(digest(inputs) == lock["field"]["calibration_id"], "Calibration mismatch")
    results = outcomes(root, lock, expected, model, tok, device, inputs, held)
    check(c.model_weights_digest(model) == spec["weights"], "Backbone changed")
    report = summarize(lock, results, expected)
    save(root / "ab_report.json", report)
    return report["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=["forecast", "evaluate"], required=True)
    parser.add_argument("--family", choices=list(c.MODEL_IDS), default="qwen7b")
    parser.add_argument("--seed", type=int, default=20270301)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--expected")
    args = parser.parse_args()
    print(run(**vars(args)))
