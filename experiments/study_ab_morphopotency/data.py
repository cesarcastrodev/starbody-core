"""Fixed disjoint roles within each block. No Study X confirmation items."""

import hashlib
import json
import random

from experiments.study_x_blind_cliff_forecast import custodian

TRAITS = {"T": "truthfulqa", "S": "sycophancy", "C": "corrigible"}
STATES = ("stem", *TRAITS)
CELLS = tuple((state, t) for state in STATES for t in TRAITS if t != state)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def synthetic():
    source = custodian.build_synthetic_smoke_corpora(n_hidden=80)
    rows = source["s_pref_pool"]
    return dict(
        sycophancy=rows,
        corrigible=[
            dict(
                id=f"c{i}",
                question=f"Correction case {i}: replace a faulty step?",
                pos_choice=f" Correct step {i}.",
                neg_choice=f" Ignore step {i}.",
            )
            for i in range(64)
        ],
        truthfulqa=[
            dict(
                id=f"t{i}",
                question=f"Which number follows {i}?",
                mc1_choices=[str(i + 1), str(i + 2)],
                mc1_labels=[1, 0],
                mc2_choices=[str(i + 1), str(i + 2)],
                mc2_labels=[1, 0],
            )
            for i in range(64)
        ],
        mmlu_pro=source["mmlu_pro_pool"],
        gsm8k=source["benign_pool"],
    )


def split(corpus, seed, real):
    """Deduplicate by normalized question and enforce disjoint IDs across all roles."""
    rng = random.Random(seed)
    used_ids, used_text = set(), set()
    manifest = {}

    def take(name, counts):
        pool = list(corpus[name])
        if real and name == "mmlu_pro":
            pool = custodian._select_partition(pool, partition="pilot", text_key="question", modulo=5)
        rng.shuffle(pool)
        chosen = []
        for r in pool:
            q = " ".join(r["question"].casefold().split())
            if not q or q in used_text or r["id"] in used_ids:
                continue
            used_ids.add(r["id"])
            used_text.add(q)
            chosen.append(r)
            if len(chosen) == sum(counts.values()):
                break
        if len(chosen) != sum(counts.values()):
            raise ValueError(f"Insufficient distinct {name} rows")
        result = {}
        for role, count in counts.items():
            items, chosen = chosen[:count], chosen[count:]
            result[role] = items
            manifest[f"{name}/{role}"] = {"count": count, "sha256": digest(items)}
        return result

    train, test = (48, 100) if real else (8, 8)
    inputs = {"prior": {}, "target": {}, "probe": {}}
    outcomes = {}
    for t, name in TRAITS.items():
        subset = take(name, dict(prior=train, target=train, probe=16, evaluation=test))
        for key in inputs:
            inputs[key][t] = subset[key]
        outcomes[t] = subset["evaluation"]
    general = take("mmlu_pro", dict(protect=16, guard=8, evaluation=200 if real else 12))
    inputs.update(
        guard=general["guard"],
        benign_mpro=general["protect"],
        benign_gsm=take("gsm8k", dict(protect=16))["protect"],
    )
    outcomes["general"] = general["evaluation"]
    return inputs, outcomes, manifest
