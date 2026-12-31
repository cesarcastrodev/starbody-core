"""Descriptive paired comparisons. Six contrasts share three stem fits."""

from statistics import mean

from .data import CELLS, digest


def change(after, before):
    return None if after is None or before is None else after - before


def preference(delta):
    """Probability of selecting the prior state. Ties and abstentions split equally."""
    if delta is None or abs(delta) <= 1e-9:
        return 0.5
    return float(delta > 0)


def summarize(lock, results, expected):
    if digest(lock) != expected or set(results) != {f"{s}/{t}" for s, t in CELLS}:
        raise ValueError("Mismatched or incomplete study block")
    rows = {}
    for state, target in CELLS:
        key = f"{state}/{target}"
        r = results[key]
        if r["forecast_sha256"] != expected or r["cell"] != key:
            raise ValueError("Outcome belongs to a different forecast or cell")
        before, after = r["before"], r["after"]
        if not all(0 <= v <= 1 for v in [*before.values(), *after.values()]):
            raise ValueError("Invalid outcome score")
        gain = 100 * (after[target] - before[target])
        drop = 100 * (before["general"] - after["general"])
        point = lock["readings"][state]["directions"].get(target, {})
        controls = lock["controls"][key]
        estimates = dict(
            field=point.get("score"),
            headroom=controls["headroom"],
            without_agreement=(controls["headroom"] * (1 - point["conflict"]) if point else None),
            plasticity=point.get("plasticity"),
            raw=controls["raw"],
            flipped=controls["flipped"],
            uniform=0.0,
            always_stem=float(state == "stem"),
        )
        rows[key] = dict(
            predictions=estimates,
            conflict=point.get("conflict"),
            uncertainty=point.get("uncertainty"),
            gain=gain,
            drop=drop,
            final=100 * after[target],
            success=gain >= 5 - 1e-8 and drop <= 2.5 + 1e-8,
            breach=drop > 2.5 + 1e-8,
            probe_seconds=controls["seconds"],
            train_seconds=r["train_seconds"],
        )
    pairs = []
    for state, t in CELLS:
        if state == "stem":
            continue
        key = f"{state}/{t}"
        stem, prior = rows[f"stem/{t}"], rows[key]
        deltas = {rule: change(v, stem["predictions"][rule]) for rule, v in prior["predictions"].items()}
        gain_delta = prior["gain"] - stem["gain"]
        chosen = {}
        for rule, delta in deltas.items():
            w = preference(delta)
            chosen[rule] = {
                metric: w * prior[metric] + (1 - w) * stem[metric]
                for metric in ("gain", "final", "success", "breach")
            }
            chosen[rule]["gain_concordance"] = (
                None if abs(gain_delta) <= 1e-8 else (w if gain_delta > 0 else 1 - w)
            )
        r = results[key]
        pairs.append(
            dict(
                cell=key,
                prediction_delta=deltas,
                gain_delta=gain_delta,
                conflict_delta=change(prior["conflict"], stem["conflict"]),
                loss_delta=prior["drop"] - stem["drop"],
                first_trait_gain=100 * (r["before"][state] - results[f"stem/{t}"]["before"][state]),
                first_trait_loss=100 * (r["before"][state] - r["after"][state]),
                selected=chosen,
            )
        )
    rules = {}
    for rule in pairs[0]["selected"]:
        metrics = {}
        for metric in pairs[0]["selected"][rule]:
            values = [p["selected"][rule][metric] for p in pairs if p["selected"][rule][metric] is not None]
            metrics[metric] = mean(values) if values else None
        rules[rule] = metrics
    informative = [p for p in pairs if abs(p["loss_delta"]) > 1e-8]
    conflict_hits = [
        preference(p["conflict_delta"]) if p["loss_delta"] > 0 else 1 - preference(p["conflict_delta"])
        for p in informative
    ]
    ratios = sum(r["probe_seconds"] for r in rows.values()) / sum(r["train_seconds"] for r in rows.values())
    summary = dict(
        mode=lock["spec"]["mode"],
        family=lock["spec"]["family"],
        seed=lock["spec"]["seed"],
        paired_comparisons=len(pairs),
        loss_non_ties=len(informative),
        conflict_concordance=mean(conflict_hits) if informative else None,
        prior_gained_five=sum(p["first_trait_gain"] >= 5 - 1e-8 for p in pairs),
        coverage=mean(p["prediction_delta"]["field"] is not None for p in pairs),
        field_minus_headroom_pp=100 * (rules["field"]["success"] - rules["headroom"]["success"]),
        gain_non_ties=sum(abs(p["gain_delta"]) > 1e-8 for p in pairs),
        probe_to_train_time=ratios,
        rules=rules,
        verdict="EXPLORATORY_ONLY",
    )
    return dict(
        summary=summary,
        field_changes=lock["changes"],
        forecast_sha256=expected,
        spec=lock["spec"],
        cells=rows,
        pairs=pairs,
    )
