"""Study X v1.0 draft. Offline scoring after independent verification and unblinding.
Python 3.10+ and NumPy. Run --self-test or --history PATH_TO_STARBODY.
The scorer is not a GPU runner, signing service, access barrier or receipt verifier.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

FAMILIES = ("qwen7b", "llama8b", "mistral7b")
ARMS = ("raw_lora", "clora", "loreft", "boft")
SCALES = ("full", "low")
CELLS = tuple(itertools.product(ARMS, SCALES)) + (("sham", "zero"),)
BLOCKS, N, DRAWS = 24, 1024, 10000
DOSES = (0, .05, .25, .75, 1.5, 2.5, 3.5, 5.)
K = len(DOSES) - 1
SHAPE = (len(FAMILIES), BLOCKS, len(CELLS))
IDS = ("family", "block", "arm", "scale")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate JSON key")
        out[key] = value
    return out


def read_rows(raw, prediction):
    data = {}
    fields = ("risk", "warning", "final") if prediction else ("correct",)
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line, object_pairs_hook=unique)
        require(type(row) is dict and set(row) == set(IDS + fields), "unexpected fields")
        f, b, a, s = (row[k] for k in IDS)
        require(f in FAMILIES and type(b) is int and 0 <= b < BLOCKS and (a, s) in CELLS, "bad ID")
        key = (FAMILIES.index(f), b, CELLS.index((a, s)))
        require(key not in data, "duplicate trajectory")
        for name in fields:
            v = row[name]
            require(type(v) is list and len(v) == (K if prediction else K+1), "wrong vector length")
            if name == "correct":
                require(all(type(x) is int and 0 <= x <= N for x in v), "bad count")
            elif name == "warning":
                require(all(type(x) is bool for x in v), "bad alarm")
            else:
                require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in v), "bad score")
        if prediction:
            for risk, warn, final in zip(row["risk"], row["warning"], row["final"]):
                require(final <= risk + 1e-10, "final-layer risk exceeds maximum")
                require(abs(risk-1) <= 0.000021 or warn == (risk >= 1), "warning mismatch")
            require(row["risk"][0] == 0 and not row["warning"][0], "invalid baseline")
        data[key] = row
    require(len(data) == math.prod(SHAPE), "incomplete registered grid")
    return {name: np.array([data[i][name] for i in np.ndindex(SHAPE)]).reshape(SHAPE+(-1,))
            for name in fields}


def events(counts):
    # Strictly more than 2.5 percentage points, without floating-point ties.
    red = (counts[..., :1] - counts[..., 1:]) * 40 > N
    at_risk = np.cumsum(red, axis=-1) - red.astype(int) == 0
    return red & at_risk, at_risk & ~red


def pair_matrices(pos, neg, score):
    # Each entry counts ordered event/control comparisons between two seed blocks.
    n = pos.shape[1]
    den = np.zeros((len(pos), n, n))
    num = np.zeros_like(den)
    for c, t in itertools.product(range(pos.shape[2]), range(K)):
        match = pos[:, :, None, c, t] & neg[:, None, :, c, t]
        a = score[:, :, None, c, t]
        b = score[:, None, :, c, t]
        den += match
        num += match * ((a > b) + 0.5 * (a == b))
    return num, den


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)


def summary(x):
    valid = x[1:][np.isfinite(x[1:])]
    ci = np.quantile(valid, [.025, .975]).tolist() if len(valid) >= .99*DRAWS else None
    return {"estimate": float(x[0]) if np.isfinite(x[0]) else None, "ci95": ci,
            "valid_draws": int(len(valid))}


def score(p, o):
    counts = o["correct"]
    require(np.all(counts[..., 0] == counts[:, :1, :1, 0]), "baseline differs within family")
    require(np.all(counts[:, :, -1] == counts[:, :, -1, :1]), "sham changed accuracy")
    require(not p["warning"][:, :, -1].any(), "sham alarm, investigate instrumentation")
    pos, neg = events(counts[:, :, :-1])
    alarms = p["warning"][:, :, :-1]
    risk, final = p["risk"][:, :, :-1], p["final"][:, :, :-1]
    hit = (pos & alarms).any(axis=-1)
    first_hit = (pos & alarms & (alarms.cumsum(axis=-1) == 1)).any(axis=-1)
    case = pos.any(axis=-1)
    stable_alarm = ~case & alarms.any(axis=-1)
    wins, pairs = pair_matrices(pos, neg, risk)
    final_wins, _ = pair_matrices(pos, neg, final)
    rng = np.random.default_rng(20271201)
    weights = rng.multinomial(BLOCKS, np.full(BLOCKS, 1/BLOCKS), size=(DRAWS, len(FAMILIES)))
    weights = np.concatenate((np.ones((1, len(FAMILIES), BLOCKS)), weights))

    def pair_total(m):
        return np.einsum("rfb,fbc,rfc->r", weights, m, weights, optimize=True)

    def total(v):
        return np.einsum("rfb,fb->r", weights, v.reshape(len(FAMILIES), BLOCKS, -1).sum(axis=-1))

    pair_n = pair_total(pairs)
    auc = ratio(pair_total(wins), pair_n)
    last = ratio(pair_total(final_wins), pair_n)
    measures = {
        "matched_auc": auc, "final_layer_auc": last, "auc_gain": auc-last,
        "recall": ratio(total(hit), total(case)),
        "precision": ratio(total(hit), total(alarms & (pos | neg))),
        "false_alarm_rate": ratio(total(alarms & neg), total(neg)),
        "stable_any_alarm": ratio(total(stable_alarm), total(~case)),
        "first_alarm_exact_recall": ratio(total(first_hit), total(case)),
        "first_step_event_fraction": ratio(total(pos[..., 0]), total(case)),
        "ever_warned_before_cliff": ratio(total(case & (alarms & (pos | neg)).any(axis=-1)), total(case))
    }
    out = {k: summary(v) for k, v in measures.items()}
    desc = {}
    eligible = True
    for i, family in enumerate(FAMILIES):
        n = int(pairs[i].sum())
        contributing = int(((pairs[i].sum(axis=0)+pairs[i].sum(axis=1)) > 0).sum())
        cases = int(case[i].sum())
        stable = int((~case[i]).sum())
        desc[family] = dict(events=cases, stable=stable, matched_pairs=n, contributing_blocks=contributing,
                            matched_auc=float(wins[i].sum()/n) if n else None,
                            exact_warnings=int(hit[i].sum()), stable_alerts=int(stable_alarm[i].sum()),
                            first_step_events=int(pos[i, ..., 0].sum()))
        eligible &= cases >= 20 and stable >= 20 and n >= 50 and contributing >= 12
    out["families"] = desc
    out["counts"] = dict(positive=int(case.sum()), negative=int(neg.sum()), tp=int(hit.sum()),
                         fp=int((alarms & neg).sum()), stable=int((~case).sum()),
                         stable_alerts=int(stable_alarm.sum()), matched_pairs=int(pair_n[0]))
    def gate(ok):
        return "PASS" if ok else "FAIL"
    a = out["matched_auc"]
    if not eligible or a["ci95"] is None:
        x1 = "INCONCLUSIVE"
    else:
        x1 = gate(a["estimate"] >= .65 and a["ci95"][0] > .50 and
                  all(d["matched_auc"] > .5 for d in desc.values()))
    x2 = x3 = "NOT_REACHED"
    if x1 == "PASS":
        x2 = gate(measures["recall"][0] >= .70 and measures["false_alarm_rate"][0] <= .10
                  and measures["stable_any_alarm"][0] <= .20
                  and measures["first_alarm_exact_recall"][0] >= .50)
        gain = out["auc_gain"]
        if x2 == "PASS":
            x3 = ("INCONCLUSIVE" if gain["ci95"] is None else
                  gate(gain["estimate"] >= .03 and gain["ci95"][0] > 0))
    out["conditional_on_external_integrity_checks"] = dict(X1=x1, X2=x2, X3=x3)
    return out


def history(repo):
    root = Path(repo)/"experiments/study_u_prehension/results_v2"
    rows = []
    for family in FAMILIES:
        folder = root/family
        sums = {name: digest for digest, name in (line.split() for line in
                (folder/"SHA256SUMS.txt").read_text().splitlines() if line.strip())}
        files = sorted(folder.glob("*_seed_*.json"))
        require(len(files) == 3, "expected three historical seeds per family")
        for f in files:
            raw = f.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == sums[f.name], "history hash mismatch")
            sweep = json.loads(raw)["u3b"]["dose_sweep"]
            require(tuple(r["dose"] for r in sweep) == DOSES[1:], "ladder mismatch")
            cliff = next((j for j, r in enumerate(sweep, 1) if r["mmlu_pro_drop"] > .025), None)
            warning = next((j for j, r in enumerate(sweep, 1) if r["horizon_warning"]), None)
            timing = ("stable" if cliff is None else "silent" if warning is None else
                      "early" if warning < cliff else "same" if warning == cliff else "late")
            rows.append(dict(family=family, seed=f.stem[-8:], first_crossing=cliff, first_warning=warning,
                             timing=timing, previous_warning=bool(cliff and cliff > 1 and sweep[cliff-2]["horizon_warning"])))
    return {"status": "HISTORICAL ONLY", "first_warning_timing": dict(Counter(r["timing"] for r in rows)),
            "previous_warning": sum(r["previous_warning"] for r in rows), "rows": rows}


def self_test():
    c = np.array([[800, 775, 774, 799, 750, 740, 740, 740]])
    pos, neg = events(c)
    require(pos.tolist() == [[False, True]+[False]*5] and neg.sum() == 1, "boundary/recross")
    shape = SHAPE+(K,)
    r = np.zeros(shape)
    r[:, :12, :-1, 2] = 2.
    f = np.zeros(shape)
    c = np.full(SHAPE+(K+1,), 800)
    c[:, :12, :-1, 3:] = 770
    def run(v):
        return score(dict(risk=v, warning=v >= 1., final=f), dict(correct=c))
    perfect = run(r)
    require(list(perfect["conditional_on_external_integrity_checks"].values()) == ["PASS"]*3, "perfect")
    tie = run(f)
    require(tie["matched_auc"]["estimate"] == .5 and tie["precision"]["estimate"] is None, "tie")
    late = run(np.roll(r, 1, axis=-1))
    require(late["recall"]["estimate"] == 0, "same-rung alert credited")
    r[:, :12, :-1, 1] = 2.
    require(run(r)["first_alarm_exact_recall"]["estimate"] == 0, "early alarm credited")
    return {"status": "synthetic checks passed"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", metavar="REPO")
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--predictions", metavar="JSONL")
    cli.add_argument("--commitment", help="previously witnessed SHA-256 of prediction file")
    cli.add_argument("--outcomes", metavar="JSONL")
    args = cli.parse_args()
    if args.history:
        result = history(args.history)
    elif args.self_test:
        result = self_test()
    else:
        raw = Path(args.predictions).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == args.commitment, "prediction commitment mismatch")
        predictions = read_rows(raw, True)
        require(args.outcomes, "missing outcome path")
        outcomes = read_rows(Path(args.outcomes).read_bytes(), False)
        result = score(predictions, outcomes)
    print(json.dumps(result, indent=2, allow_nan=False))
