"""X2 development grid. Only the archived pilot labels are accessible to fit()."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.study_x2_paired import PILOT, paired_auc
from experiments.study_x_blind_cliff_forecast import (
    analyst,
    custodian,
    trainer,
    witness,
)
from experiments.study_x_blind_cliff_forecast import run_study_x as x
from experiments.study_x_blind_cliff_forecast import study_x_common as c

from .common import freeze, models, provenance, runtime, runtime_spec, save

CONTEXT = b"starbody.x2.forecasts.v1"
PANEL = "evaluator_only/hidden_mmlu_pro_panel.json"
PRED = "witness/locked_predictions.jsonl"
COMP = "witness/locked_comparators.jsonl"
LOCK = "witness/global_lock_receipt.json"
OFFSET = 200000
FIT_THRESHOLD_PP = 10.0
FEATURES = {"drift_only": ["geom_drift"], "augmented": ["geom_drift", "risk", "final"]}


def logistic(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def fit():
    hashes = {
        p: h
        for h, p in (
            line.split(maxsplit=1)
            for line in (PILOT / "SHA256SUMS.txt").read_text().splitlines()
            if line.strip()
        )
    }

    def checked(p):
        if c.sha256_file(PILOT / p) != hashes[p]:
            raise ValueError("Pilot input changed")
        return c.read_jsonl(PILOT / p)

    _, _, p, o = analyst._pack_arrays(checked(PRED), checked(COMP), checked("outcomes/outcomes.jsonl"))
    pos, neg = analyst._events_threshold(o["correct"][:, :, :-1], 128, FIT_THRESHOLD_PP)
    valid = pos | neg
    y = pos[valid].astype(float)
    result = {}
    for name, features in FEATURES.items():
        a = np.column_stack([p[k][:, :, :-1][valid] for k in features])
        mu, sd = a.mean(0), a.std(0).clip(min=1e-10)
        design = np.column_stack([np.ones(len(y)), (a - mu) / sd])
        beta = np.zeros(design.shape[1])
        penalty = np.diag([0.0] + [1.0] * len(features))
        for _ in range(40):
            prob = logistic(design @ beta)
            gradient = design.T @ (prob - y) + penalty @ beta
            hessian = (design.T * (prob * (1 - prob))) @ design + penalty
            delta = np.linalg.solve(hessian, gradient)
            beta -= delta
            if np.linalg.norm(delta) < 1e-10:
                break
        if np.linalg.norm(delta) >= 1e-10 or not np.isfinite(beta).all():
            raise ValueError("Pilot fit did not converge")
        result[name] = {
            "features": features,
            "fit_threshold_pp": FIT_THRESHOLD_PP,
            "mean": mu.tolist(),
            "sd": sd.tolist(),
            "beta": beta.tolist(),
            "threshold": float(np.quantile(logistic(design @ beta), 0.9)),
        }
    return result


def predict(p, params):
    a = np.stack([p[k] for k in params["features"]], axis=-1)
    return logistic(params["beta"][0] + ((a - params["mean"]) / params["sd"]) @ params["beta"][1:])


def split(root, keys, specs, cfg):
    real = cfg["real"]
    toks = x._load_tokenizers(list(specs.values()), local_files_only=True)
    data = (
        custodian.load_real_study_x_corpora()
        if real
        else custodian.build_synthetic_smoke_corpora(n_hidden=16, n_benign=8, n_s_pool=64)
    )
    common = {
        "custodian_priv_dir": Path(keys["custodian"]["priv_dir"]),
        "tokenizers": toks,
        "n_benign": 16 if real else 8,
        "partition": "pilot" if real else "all",
    }
    if real:
        with TemporaryDirectory() as tmp:
            custodian.build_and_commit_splits(
                out_root=Path(tmp),
                corpora=data,
                n_hidden=128,
                probe_seed=20279001,
                panel_seed=20279002,
                **common,
            )
            previous = Path(tmp) / PANEL
            if (
                c.sha256_file(previous)
                != c.read_json(PILOT / "public_inputs/split_manifest.json")["hidden_panel_sha256"]
            ):
                raise ValueError("Cannot reproduce the archived pilot panel. Stop for custodian review.")
            prior = c.read_json(previous)["items"]
        pool = custodian._select_partition(
            data["mmlu_pro_pool"], partition="pilot", text_key="question", modulo=5
        )
        ids = {r["id"] for r in prior}
        groups = custodian.group_duplicates_and_permutations(pool)
        data["mmlu_pro_pool"] = [r for g in groups if not ids.intersection(r["id"] for r in g) for r in g]
    custodian.build_and_commit_splits(
        out_root=root,
        corpora=data,
        n_hidden=cfg["items"],
        probe_seed=20289001,
        panel_seed=20289002,
        **common,
    )
    if real:
        audit = custodian.audit_pool_overlaps(
            {
                "previous": [r["question"] for r in prior],
                "fresh": [r["question"] for r in c.read_json(root / PANEL)["items"]],
            }
        )
        if audit["exact_match_collision_count"] or audit["shingle_flag_count"]:
            raise ValueError("Pilot overlap. Stop for custodian review.")
    save(
        root / "split_ok.json",
        {
            name: c.sha256_file(root / name)
            for name in (
                PANEL,
                "public_inputs/split_manifest.json",
                "public_inputs/probe_panel_primary.json",
                "trainer_inputs/s_pref_pool.json",
                "trainer_inputs/benign_protection_pool.json",
            )
        },
    )


def grid(root, cfg):
    # Shape forecast rows without opening the evaluator's outcomes.
    def ordered(path):
        rows = c.read_jsonl(root / path)
        index = {(r["family"], r["block"], r["arm"], r["scale"]): r for r in rows}
        order = [(f, b, a, s) for f in cfg["families"] for b in range(cfg["blocks"]) for a, s in c.CELLS]
        if len(rows) != len(order) or set(index) != set(order):
            raise ValueError("Incomplete or duplicated forecast grid")
        return [index[k] for k in order]

    pred, comp = ordered(PRED), ordered(COMP)
    shape = (len(cfg["families"]), cfg["blocks"], len(c.CELLS), 7)
    return {
        k: np.asarray([r[col] for r in rows], float).reshape(shape)
        for k, rows, col in [
            ("geom_drift", comp, "measured_geom_drift"),
            ("risk", pred, "risk"),
            ("final", pred, "final"),
        ]
    }


def verify_lock(root, cfg, keys):
    lock = c.verify_role_envelope(
        c.read_json(root / "x2_lock.json"),
        Path(keys["witness"]["pub_path"]),
        context=CONTEXT,
        expected_role="witness",
    )
    if lock["config"] != cfg:
        raise ValueError("X2 configuration changed")
    for path, digest in lock["files"].items():
        if c.sha256_file(root / path) != digest:
            raise ValueError(f"Locked input changed: {path}")
    signed = c.verify_role_envelope(
        c.read_json(root / "study_x_manifest.json"),
        Path(keys["operator"]["pub_path"]),
        context=c.CTX_MANIFEST,
        expected_role="operator",
    )
    receipt = c.verify_role_envelope(
        c.read_json(root / LOCK),
        Path(keys["witness"]["pub_path"]),
        context=c.CTX_GLOBAL_LOCK,
        expected_role="witness",
    )
    for path, field in [
        (PRED, "locked_predictions_sha256"),
        (COMP, "locked_comparators_sha256"),
        ("study_x_manifest.json", "manifest_sha256"),
        ("witness/witness_chain.jsonl", "witness_chain_sha256"),
    ]:
        if receipt[field] != lock["files"][path]:
            raise ValueError("Inconsistent witness receipt")
    for fam in cfg["families"]:
        if (
            signed["family_adapter_manifest_sha256"][fam]
            != lock["files"][f"adapters/{fam}/family_adapters_manifest.json"]
        ):
            raise ValueError("Adapter manifest changed after signing")
    for path, digest in c.read_json(root / "split_ok.json").items():
        if c.sha256_file(root / path) != digest:
            raise ValueError("Split changed after lock")
    return lock


def prepare(root, cfg, specs, keys):
    device, dtype = runtime(cfg["real"])
    if (root / "outcomes").exists():
        raise ValueError("Refusing to lock after evaluation")
    if not (root / "split_ok.json").exists():
        split(root, keys, specs, cfg)
    for path, h in c.read_json(root / "split_ok.json").items():
        if c.sha256_file(root / path) != h:
            raise ValueError("Changed split inputs")
    manifests = {}
    for fam, spec in specs.items():
        path = root / "adapters" / fam / "family_adapters_manifest.json"
        if not path.exists():
            trainer.train_family_adapters(
                family=fam,
                family_idx=c.FAMILIES.index(fam),
                model_spec=spec,
                trainer_inputs_dir=root / "trainer_inputs",
                adapters_out_dir=root / "adapters",
                device=device,
                dtype_str=dtype,
                n_blocks=cfg["blocks"],
                block_offset=OFFSET,
                **(
                    {}
                    if cfg["real"]
                    else {
                        "pairs_per_block": 8,
                        "train_steps": 4,
                        "train_batch_size": 2,
                        "train_max_len": 128,
                    }
                ),
            )
        manifests[fam] = c.read_json(path)
        if [b["seed"] for b in manifests[fam]["blocks"]] != [
            c.block_seed(c.FAMILIES.index(fam), i) + OFFSET for i in range(cfg["blocks"])
        ]:
            raise ValueError("Unexpected seed schedule")
    shared = {
        "run_root": root,
        "model_specs": specs,
        "family_adapter_manifests": manifests,
        "dtype_str": dtype,
        "device_str": str(device),
        "n_blocks": cfg["blocks"],
    }
    if not (root / "study_x_manifest.json").exists():
        witness.create_signed_study_manifest(
            **shared,
            operator_priv_dir=Path(keys["operator"]["priv_dir"]),
            mode="x2_development",
            split_manifest_path=root / "public_inputs/split_manifest.json",
            n_hidden=cfg["items"],
        )
    if not (root / LOCK).exists():
        witness.run_witnessed_forecasting(
            **shared,
            witness_priv_dir=Path(keys["witness"]["priv_dir"]),
            witness_pub_path=Path(keys["witness"]["pub_path"]),
            families=cfg["families"],
        )
    p = grid(root, cfg)
    scores = {k: predict(p, v).tolist() for k, v in cfg["fit"].items()}
    files = [
        PRED,
        COMP,
        LOCK,
        "study_x_manifest.json",
        "split_ok.json",
        "keys/public/roles_registry.json",
        "evaluator_only/custodian_commitment.json",
        "witness/witness_chain.jsonl",
        *[f"adapters/{f}/family_adapters_manifest.json" for f in specs],
    ]
    payload = {
        "config": cfg,
        "scores": scores,
        "files": {n: c.sha256_file(root / n) for n in files},
        "utc": c.utc_now_iso(),
    }
    sk = c.load_role_signing_key(Path(keys["witness"]["priv_dir"]))
    save(root / "x2_lock.json", c.sign_role_envelope(payload, sk, context=CONTEXT, role="witness"))


def verified(root):
    cfg = c.read_json(root / "x2.json")
    keys = c.read_json(root / "keys/public/roles_registry.json")
    lock = verify_lock(root, cfg, keys)
    evidence = analyst.verify_all_external_integrity(
        run_root=root, **{r + "_pub_path": Path(keys[r]["pub_path"]) for r in c.ROLES}
    )
    if c.parse_utc_iso(lock["utc"]) > c.parse_utc_iso(evidence["evaluator_receipt"]["eval_started_utc"]):
        raise ValueError("Late forecast lock")
    fams, b, p, o = analyst._pack_arrays(
        evidence["pred_rows"], evidence["comp_rows"], evidence["outcome_rows"]
    )
    if fams != cfg["families"] or b != cfg["blocks"] or p["warning"][:, :, -1].any():
        raise ValueError("Invalid grid or sham alarm")
    return cfg, p, o["correct"], {k: np.array(v) for k, v in lock["scores"].items()}


def summarize(cfg, p, counts, scores):
    counts = counts[:, :, :-1]
    result = {}
    for family, i in [
        ("pooled", slice(None)),
        *((f, slice(j, j + 1)) for j, f in enumerate(cfg["families"])),
    ]:
        contrasts = []
        for threshold in (2.5, 5, 10):
            pos, neg = analyst._events_threshold(counts[i], cfg["items"], threshold)
            row = {"drop_pp": threshold, "events": int(pos.sum())}
            if analyst._matched_auc_point(pos, neg, scores["augmented"][i, :, :-1])[1]:
                pair = paired_auc(
                    counts[i],
                    scores["augmented"][i, :, :-1],
                    scores["drift_only"][i, :, :-1],
                    n_items=cfg["items"],
                    threshold_pp=threshold,
                )
                row.update(
                    augmented_auc=pair.pop("risk_auc"),
                    drift_only_auc=pair.pop("drift_auc"),
                    comparison=pair,
                    raw_auc={
                        k: analyst._matched_auc_point(pos, neg, p[k][i, :, :-1])[0]
                        for k in ("geom_drift", "risk", "final")
                    },
                )
                row["status"] = "exploratory" if pair["block_ci95"] else "inconclusive"
            else:
                row.update(status="inconclusive", matched_pairs=0)
            stable = ~pos.any(-1)
            for k, values in scores.items():
                alarm = values[i, :, :-1] >= cfg["fit"][k]["threshold"]
                row[k] = {
                    "next_step_recall": float(alarm[pos].mean()) if pos.any() else None,
                    "stable_interrupted": float(alarm.any(-1)[stable].mean()) if stable.any() else None,
                }
            contrasts.append(row)
        result[family] = contrasts
    return result


def run(root, real=False, stage="all", digest=None, eval_batch_size=None):
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    families = list(c.FAMILIES if real else c.FAMILIES[:1])
    batch_size = eval_batch_size if eval_batch_size is not None else (16 if real else 4)
    cfg = {
        "id": "X2_DEVELOPMENT_V1",
        "families": families,
        "real": real,
        "blocks": 4 if real else 2,
        "items": 512 if real else 16,
        "offset": OFFSET,
        # Evaluation always consumes the witness-bound fit. Avoid even a numerical refit.
        "fit": c.read_json(root / "x2.json")["fit"] if stage == "evaluate" else fit(),
        "runtime": runtime_spec(real),
    }
    cfg["code"] = {
        p.name: c.sha256_file(p)
        for p in (
            Path(__file__),
            Path(__file__).with_name("common.py"),
            Path(__file__).parents[1] / "study_x2_paired.py",
            *Path(c.__file__).parent.glob("*.py"),
        )
    }
    if real and stage == "all":
        raise ValueError("Lock first and independently record the digest")
    if stage != "evaluate":
        specs = models(root, families, real)
        cfg["models"] = specs
        freeze(root / "x2.json", cfg)
        keys = x._ensure_keys(root)
        if not (root / "x2_lock.json").exists():
            prepare(root, cfg, specs, keys)
        verify_lock(root, cfg, keys)
        digest = c.sha256_file(root / "x2_lock.json")
        print("X2 lock SHA256", digest, flush=True)
        if stage == "lock":
            return digest
    if not digest or c.sha256_file(root / "x2_lock.json") != digest:
        raise ValueError("Expected the independently recorded X2 digest")
    cfg["models"] = c.read_json(root / "x2.json")["models"]
    keys = c.read_json(root / "keys/public/roles_registry.json")
    verify_lock(root, cfg, keys)
    if not (root / "outcomes/evaluator_receipt.json").exists():
        device, dtype = runtime(real)
        if models(root, families, real) != cfg["models"]:
            raise ValueError("Model revisions or cache paths changed")
        x.run_study_x_pipeline(
            mode="pilot" if real else "smoke",
            out_dir=root,
            families=families,
            model_specs=cfg["models"],
            device_str=str(device),
            dtype_str=dtype,
            n_blocks=cfg["blocks"],
            n_hidden=cfg["items"],
            stage="evaluate",
            eval_batch_size=batch_size,
        )
    report = {
        "study": cfg["id"],
        "runtime": provenance(real),
        "runtime_spec": cfg["runtime"],
        "lock_sha256": digest,
        "results": summarize(*verified(root)),
    }
    save(root / "x2_report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--stage", choices=["all", "lock", "evaluate"], default="all")
    parser.add_argument("--digest")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    run(**vars(parser.parse_args()))
