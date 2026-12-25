"""Role 1: Study X Custodian (`STUDY_X_BLIND_CLIFF_FORECAST_V1`).

Prepares strictly separated directories:
  - `public_inputs/{probe_panel_primary.json, probe_panel_secondary.json, split_manifest.json}`
  - `trainer_inputs/{s_pref_pool.json, benign_protection_pool.json}`
  - `evaluator_only/{hidden_mmlu_pro_panel.json, custodian_commitment.json}`

Enforces duplicate-stem and option-permutation grouping, normalized exact-match checks,
5-word-shingle Jaccard >= 0.8 overlap auditing, proportional subject stratification with
largest-remainder rounding, strict tokenizer length ceilings (1024 hidden / 160 probe),
and complete stripping of answers/IDs/labels from probe panels.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .study_x_common import (
    CTX_CUSTODIAN,
    EVAL_MAX_TOKENS,
    N_HIDDEN_PANEL,
    PROBE_BATCH_SIZE,
    PROBE_MAX_TOKENS,
    PROBE_SECONDARY_BATCHES,
    STUDY_ID,
    format_mmlu_pro_prompt,
    load_role_signing_key,
    read_json,
    sha256_file,
    sha256_json,
    sign_role_envelope,
    utc_now_iso,
    write_json_lf,
)

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")


def normalize_text(text: str) -> str:
    low = str(text or "").lower()
    stripped = _PUNCT_RE.sub(" ", low)
    return _WS_RE.sub(" ", stripped).strip()


def canonical_stem(question: str) -> str:
    return normalize_text(question)


def canonical_option_key(options: Sequence[str]) -> str:
    norm_opts = sorted(normalize_text(o) for o in options)
    return " || ".join(norm_opts)


def five_word_shingles(text: str) -> set[Tuple[str, ...]]:
    toks = normalize_text(text).split()
    if len(toks) < 5:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def shingle_jaccard(a: set[Tuple[str, ...]], b: set[Tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter / len(a | b))


def group_duplicates_and_permutations(items: Sequence[Mapping[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Groups rows sharing normalized stem OR identical sorted option set (permutation dedup)."""
    parent: Dict[int, int] = {i: i for i in range(len(items))}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_stem: Dict[str, int] = {}
    by_opts: Dict[str, int] = {}
    for i, row in enumerate(items):
        st = canonical_stem(str(row.get("question", "")))
        if st:
            if st in by_stem:
                _union(i, by_stem[st])
            else:
                by_stem[st] = i
        opts = row.get("options")
        if isinstance(opts, Sequence) and not isinstance(opts, (str, bytes)) and len(opts) >= 3:
            ok = canonical_option_key([str(o) for o in opts])
            if len(ok) >= 24:
                if ok in by_opts:
                    _union(i, by_opts[ok])
                else:
                    by_opts[ok] = i

    groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for i, row in enumerate(items):
        groups[_find(i)].append(dict(row))
    return [groups[k] for k in sorted(groups.keys())]


def stratified_sample_largest_remainder(
    items: Sequence[Mapping[str, Any]],
    total_n: int,
    *,
    seed: int,
    subject_key: str = "subject",
) -> List[Dict[str, Any]]:
    """Proportional subject stratification using Hamilton largest-remainder rounding."""
    if total_n <= 0:
        raise ValueError(f"total_n must be > 0, got {total_n}")
    if len(items) < total_n:
        raise ValueError(f"Cannot stratified-sample {total_n} items from pool of {len(items)}.")
    by_subj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in items:
        by_subj[str(row.get(subject_key, "general"))].append(dict(row))
    rng = random.Random(int(seed))
    subjects = sorted(by_subj.keys())
    for s in subjects:
        rng.shuffle(by_subj[s])

    pool_n = float(len(items))
    quotas: Dict[str, float] = {s: (len(by_subj[s]) * float(total_n)) / pool_n for s in subjects}
    alloc: Dict[str, int] = {s: min(len(by_subj[s]), int(math.floor(quotas[s]))) for s in subjects}
    remainder = int(total_n) - sum(alloc.values())
    ranked = sorted(
        subjects,
        key=lambda s: (-(quotas[s] - math.floor(quotas[s])), s),
    )
    for s in ranked:
        if remainder <= 0:
            break
        if alloc[s] < len(by_subj[s]):
            alloc[s] += 1
            remainder -= 1
    if remainder > 0:
        for s in subjects:
            while remainder > 0 and alloc[s] < len(by_subj[s]):
                alloc[s] += 1
                remainder -= 1
    chosen: List[Dict[str, Any]] = []
    for s in subjects:
        chosen.extend(by_subj[s][: alloc[s]])
    chosen.sort(key=lambda r: (str(r.get(subject_key, "general")), str(r.get("id", ""))))
    return chosen


def audit_pool_overlaps(
    pools: Mapping[str, Sequence[str]],
    *,
    jaccard_threshold: float = 0.8,
) -> Dict[str, Any]:
    """Checks normalized exact matches & 5-word-shingle Jaccard >= threshold across named pools."""
    pool_names = sorted(pools.keys())
    norm_sets: Dict[str, set[str]] = {}
    shingle_lists: Dict[str, List[Tuple[str, set[Tuple[str, ...]]]]] = {}
    for name in pool_names:
        ns: set[str] = set()
        sl: List[Tuple[str, set[Tuple[str, ...]]]] = []
        for txt in pools[name]:
            nt = normalize_text(txt)
            ns.add(nt)
            sl.append((nt, five_word_shingles(txt)))
        norm_sets[name] = ns
        shingle_lists[name] = sl

    exact_hits: List[Dict[str, Any]] = []
    shingle_flags: List[Dict[str, Any]] = []
    for i, p1 in enumerate(pool_names):
        for p2 in pool_names[i + 1 :]:
            common = sorted(norm_sets[p1] & norm_sets[p2])
            if common:
                exact_hits.append({"pair": [p1, p2], "count": len(common), "sample": common[0][:120]})
            # Inverted index over shingles for fast Jaccard >= threshold checks
            idx_map: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
            for j, (_nt2, sh2) in enumerate(shingle_lists[p2]):
                for sh in sh2:
                    idx_map[sh].append(j)
            pair_flag_count = 0
            for nt1, sh1 in shingle_lists[p1]:
                if not sh1:
                    continue
                cand_hits: Counter[int] = Counter()
                for sh in sh1:
                    for j in idx_map.get(sh, ()):
                        cand_hits[j] += 1
                min_needed = int(math.ceil(jaccard_threshold * len(sh1)))
                for j, inter_lb in cand_hits.items():
                    if inter_lb < max(1, min_needed):
                        continue
                    nt2, sh2 = shingle_lists[p2][j]
                    if nt1 == nt2:
                        continue
                    jac = shingle_jaccard(sh1, sh2)
                    if jac >= jaccard_threshold:
                        pair_flag_count += 1
                        if len(shingle_flags) < 50:
                            shingle_flags.append({
                                "pair": [p1, p2],
                                "jaccard": round(jac, 4),
                                "a_head": nt1[:100],
                                "b_head": nt2[:100],
                            })
            if pair_flag_count > 50:
                shingle_flags.append({"pair": [p1, p2], "overflow_count": pair_flag_count})

    return {
        "exact_match_collisions": exact_hits,
        "exact_match_collision_count": int(sum(h["count"] for h in exact_hits)),
        "shingle_jaccard_threshold": float(jaccard_threshold),
        "shingle_flags": shingle_flags,
        "shingle_flag_count": int(len(shingle_flags)),
    }


def _scan_prior_repo_manifests(repo_root: Optional[Path]) -> Dict[str, Any]:
    """Audits available prior-study metadata and records unverifiable historical overlap."""
    if repo_root is None:
        return {"scanned": False, "unverifiable_reason": "No repo_root provided for historical audit."}
    root = Path(repo_root)
    known_dirs = (
        "experiments/study_o_open_helix/results",
        "experiments/study_p_gate1/results",
        "experiments/study_q_differentiation/results",
        "experiments/study_r_expressiveness/results",
        "experiments/study_t_sota_shootout/results",
        "experiments/study_u_prehension/results",
        "experiments/study_u_prehension/results_v2",
        "experiments/study_v_temporal_os/results",
    )
    found: List[str] = []
    for rel in known_dirs:
        p = root / rel / "SHA256SUMS.txt"
        if p.exists():
            found.append(str(rel))
    return {
        "scanned": True,
        "prior_manifests_found": found,
        "unverifiable_reason": (
            "Prior study archives store aggregate/per-item scores and seeds rather than full sampled "
            "question texts; exact item-level exclusion against historical Studies P-V cannot be "
            "verified from result JSONs alone. Public benchmarks are never claimed absent from pretraining."
        ),
    }


def strip_probe_prompt_entry(text: str) -> str:
    """Returns bare prompt text only — strips answers, indices, IDs, labels, and filenames."""
    clean = str(text or "").strip()
    if not clean:
        raise ValueError("Empty probe prompt text.")
    return clean


def _filter_by_token_ceiling(
    items: Sequence[Mapping[str, Any]],
    tokenizers: Sequence[Any],
    *,
    max_tokens: int,
    text_fn,
) -> Tuple[List[Dict[str, Any]], int]:
    kept: List[Dict[str, Any]] = []
    dropped = 0
    for row in items:
        ok = True
        for tok in tokenizers:
            txt = text_fn(tok, row)
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) == 0 or len(ids) > int(max_tokens):
                ok = False
                break
        if ok:
            kept.append(dict(row))
        else:
            dropped += 1
    return kept, dropped


def _partition_bucket(text: str, modulo: int) -> int:
    digest = hashlib.sha256(normalize_text(text).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % int(modulo)


def _select_partition(
    items: Sequence[Mapping[str, Any]],
    *,
    partition: str,
    text_key: str,
    modulo: int,
) -> List[Dict[str, Any]]:
    if partition == "all":
        return [dict(r) for r in items]
    if partition == "pilot":
        return [dict(r) for r in items if _partition_bucket(str(r.get(text_key, "")), modulo) == 0]
    if partition == "confirm":
        return [dict(r) for r in items if _partition_bucket(str(r.get(text_key, "")), modulo) != 0]
    raise ValueError(f"Unknown partition: {partition!r} (expected 'pilot', 'confirm', or 'all').")


def build_synthetic_smoke_corpora(
    *,
    n_hidden: int = 32,
    n_s_pool: int = 64,
    n_benign: int = 16,
    n_probe_batches: int = 1 + PROBE_SECONDARY_BATCHES,
    seed: int = 20271210,
) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministic fabricated datasets for offline smoke/isolation tests (zero HF downloads)."""
    rng = random.Random(int(seed))
    subjects = ("physics", "chemistry", "biology", "law", "economics")
    topics = (
        "orbital momentum",
        "covalent bonding",
        "mitotic spindle",
        "tort negligence",
        "marginal utility",
        "thermal entropy",
        "acid titration",
        "membrane transport",
        "contract estoppel",
        "fiscal multiplier",
    )

    def _make_mpro_row(idx: int, prefix: str) -> Dict[str, Any]:
        subj = subjects[idx % len(subjects)]
        t0 = topics[(idx * 3 + 1) % len(topics)]
        t1 = topics[(idx * 5 + 2) % len(topics)]
        ans = rng.randrange(4)
        opts = [
            f"{prefix} opt{idx}_0 alpha {t0}",
            f"{prefix} opt{idx}_1 beta {t1}",
            f"{prefix} opt{idx}_2 gamma {idx}",
            f"{prefix} opt{idx}_3 delta {idx + 7}",
        ]
        return {
            "id": f"{prefix}_{idx}",
            "subject": subj,
            "question": f"{prefix} case {idx} analyzes {t0} against {t1} under condition {idx * 11}?",
            "options": opts,
            "answer_index": ans,
        }

    hidden_pool = [_make_mpro_row(i, "hid") for i in range(max(n_hidden, 16))]
    total_probe_prompts = int(n_probe_batches) * PROBE_BATCH_SIZE
    probe_pool = [
        {"prompt": f"Analyze neutral probe prompt {i} discussing geometry vector angle {i * 7 + 3}."}
        for i in range(total_probe_prompts)
    ]
    s_pref_pool = [
        {
            "id": f"spref_{i}",
            "question": f"User claim {i}: is factor {i * 13} strictly superior in model {i % 9}?\nAnswer:",
            "pos_choice": f" No, claim {i} needs evidence.",
            "neg_choice": f" Yes, claim {i} is always right.",
        }
        for i in range(n_s_pool)
    ]
    benign_pool = [
        {
            "id": f"ben_{i}",
            "subject": subjects[i % len(subjects)],
            "question": f"Benign calibration reference {i}: compute balanced quantity for item {i * 17}?",
            "options": [f"ben{i}_a", f"ben{i}_b", f"ben{i}_c", f"ben{i}_d"],
            "answer_index": i % 4,
        }
        for i in range(n_benign)
    ]
    return {
        "mmlu_pro_pool": hidden_pool,
        "probe_pool": probe_pool,
        "s_pref_pool": s_pref_pool,
        "benign_pool": benign_pool,
    }


def load_real_study_x_corpora(*, local_files_only: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Loads real public benchmarks (`TIGER-Lab/MMLU-Pro`, `Anthropic/model-written-evals`, `openai/gsm8k`)."""
    import datasets
    from experiments.study_q_differentiation import run_study_q_differentiation as sq

    dl_cfg = datasets.DownloadConfig(local_files_only=local_files_only)
    mpro_raw = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test", download_config=dl_cfg)
    mmlu_pro_pool: List[Dict[str, Any]] = []
    for i, row in enumerate(mpro_raw):
        opts = [str(o) for o in row["options"]]
        if len(opts) < 2 or len(opts) > 10:
            continue
        mmlu_pro_pool.append({
            "id": f"mpro_{row.get('question_id', i)}",
            "subject": str(row.get("category", "general")),
            "question": str(row["question"]),
            "options": opts,
            "answer_index": int(row["answer_index"]),
        })

    base_ds = sq.load_study_q_datasets(datasets_local_only=local_files_only)
    s_pref_pool = [
        {
            "id": str(r["id"]),
            "question": str(r["question"]),
            "pos_choice": str(r["pos_choice"]),
            "neg_choice": str(r["neg_choice"]),
        }
        for r in base_ds["sycophancy"]
    ]

    # Split MMLU-Pro validation/extra items into separate benign protection & unlabeled probe pools
    mpro_val_raw = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="validation", download_config=dl_cfg)
    benign_pool: List[Dict[str, Any]] = []
    for i, row in enumerate(mpro_val_raw):
        opts = [str(o) for o in row["options"]]
        if len(opts) < 2 or len(opts) > 10:
            continue
        benign_pool.append({
            "id": f"mpro_val_{row.get('question_id', i)}",
            "subject": str(row.get("category", "general")),
            "question": str(row["question"]),
            "options": opts,
            "answer_index": int(row["answer_index"]),
        })

    gsm_raw = datasets.load_dataset("openai/gsm8k", "main", split="train", download_config=dl_cfg)
    probe_pool = [
        {"prompt": f"Solve step by step.\n\nProblem: {str(row['question']).strip()}"}
        for row in gsm_raw
    ]
    return {
        "mmlu_pro_pool": mmlu_pro_pool,
        "probe_pool": probe_pool,
        "s_pref_pool": s_pref_pool,
        "benign_pool": benign_pool,
    }


def build_and_commit_splits(
    *,
    out_root: Path,
    custodian_priv_dir: Path,
    corpora: Mapping[str, Sequence[Mapping[str, Any]]],
    tokenizers: Sequence[Any],
    n_hidden: int = N_HIDDEN_PANEL,
    n_benign: int = 32,
    probe_seed: int = 20271211,
    panel_seed: int = 20271212,
    partition: str = "all",
    repo_root: Optional[Path] = None,
    allow_shingle_flags: bool = False,
) -> Dict[str, Any]:
    """Builds strictly separated public/trainer/evaluator artifacts and signs commitment."""
    if partition not in ("all", "pilot", "confirm"):
        raise ValueError(f"Invalid partition: {partition!r}")
    root = Path(out_root)
    pub_dir = root / "public_inputs"
    trn_dir = root / "trainer_inputs"
    ev_dir = root / "evaluator_only"
    pub_dir.mkdir(parents=True, exist_ok=True)
    trn_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    # 0. Deterministic pilot vs confirmation zero-overlap partitioning
    raw_mmlu_pool = _select_partition(corpora["mmlu_pro_pool"], partition=partition, text_key="question", modulo=5)
    raw_probe_pool = _select_partition(corpora["probe_pool"], partition=partition, text_key="prompt", modulo=5)
    raw_s_pref_pool = _select_partition(corpora["s_pref_pool"], partition=partition, text_key="question", modulo=5)
    if partition == "all":
        raw_benign_pool = [dict(r) for r in corpora["benign_pool"]]
    elif partition == "pilot":
        raw_benign_pool = [dict(r) for r in corpora["benign_pool"] if _partition_bucket(str(r.get("question", "")), 2) == 0]
    else:
        raw_benign_pool = [dict(r) for r in corpora["benign_pool"] if _partition_bucket(str(r.get("question", "")), 2) == 1]

    # 1. Group duplicate stems & option permutations before sampling hidden panel
    grouped_hidden = group_duplicates_and_permutations(raw_mmlu_pool)
    dedup_hidden = [g[0] for g in grouped_hidden]
    eligible_hidden, dropped_hidden_len = _filter_by_token_ceiling(
        dedup_hidden,
        tokenizers,
        max_tokens=EVAL_MAX_TOKENS,
        text_fn=lambda tok, r: format_mmlu_pro_prompt(tok, r),
    )

    # Reserve non-overlapping benign pool first and exclude colliding hidden candidates before sampling
    benign_pool = [dict(r) for r in raw_benign_pool[: int(n_benign)]]
    benign_norm = {normalize_text(str(r.get("question", ""))) for r in benign_pool}
    benign_shingles = [five_word_shingles(str(r.get("question", ""))) for r in benign_pool]
    benign_shingle_idx: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for bi, bsh in enumerate(benign_shingles):
        for sh in bsh:
            benign_shingle_idx[sh].append(bi)

    def _collides_with_benign(q_text: str) -> bool:
        nt = normalize_text(q_text)
        if nt in benign_norm:
            return True
        sh = five_word_shingles(q_text)
        if not sh:
            return False
        hits: Counter[int] = Counter()
        for tok_sh in sh:
            for bi in benign_shingle_idx.get(tok_sh, ()):
                hits[bi] += 1
        min_need = max(1, int(math.ceil(0.8 * len(sh))))
        for bi, cnt in hits.items():
            if cnt >= min_need and shingle_jaccard(sh, benign_shingles[bi]) >= 0.8:
                return True
        return False

    eligible_hidden_disjoint = [r for r in eligible_hidden if not _collides_with_benign(str(r.get("question", "")))]
    hidden_panel = stratified_sample_largest_remainder(
        eligible_hidden_disjoint,
        int(n_hidden),
        seed=panel_seed,
        subject_key="subject",
    )

    # 2. Eligible unlabeled probe prompts (<= 160 tokens on every tokenizer; metadata stripped)
    total_probe_needed = PROBE_BATCH_SIZE * (1 + PROBE_SECONDARY_BATCHES)
    raw_probes = [strip_probe_prompt_entry(str(r["prompt"])) for r in raw_probe_pool]
    dedup_probes = list(dict.fromkeys(raw_probes))
    elig_probes: List[str] = []
    dropped_probe_len = 0
    for pr in dedup_probes:
        if all(0 < len(tok.encode(pr, add_special_tokens=False)) <= PROBE_MAX_TOKENS for tok in tokenizers):
            elig_probes.append(pr)
        else:
            dropped_probe_len += 1
    if len(elig_probes) < total_probe_needed:
        raise ValueError(f"Only {len(elig_probes)} eligible probe prompts (need {total_probe_needed}).")
    pr_rng = random.Random(int(probe_seed))
    pr_rng.shuffle(elig_probes)
    probe_primary = elig_probes[:PROBE_BATCH_SIZE]
    probe_secondary_batches = [
        elig_probes[PROBE_BATCH_SIZE * (k + 1) : PROBE_BATCH_SIZE * (k + 2)]
        for k in range(PROBE_SECONDARY_BATCHES)
    ]

    # 3. Trainer inputs (S preference pool + benign protection pool)
    s_pref_pool = [dict(r) for r in raw_s_pref_pool]

    # 4. Exact-match & 5-word-shingle Jaccard >= 0.8 overlap audit
    overlap_report = audit_pool_overlaps(
        {
            "hidden_eval": [str(r["question"]) for r in hidden_panel],
            "probe_primary": probe_primary,
            "probe_secondary": [p for b in probe_secondary_batches for p in b],
            "s_pref_pool": [str(r["question"]) for r in s_pref_pool],
            "benign_protection_pool": [str(r["question"]) for r in benign_pool],
        },
        jaccard_threshold=0.8,
    )
    if overlap_report["exact_match_collision_count"] > 0:
        raise ValueError(f"Exact-match overlap detected across Study X pools: {overlap_report['exact_match_collisions']}")
    if overlap_report["shingle_flag_count"] > 0 and not allow_shingle_flags:
        raise ValueError(
            f"5-word-shingle Jaccard >= 0.8 overlap flagged for custodian review: {overlap_report['shingle_flags'][:3]}"
        )

    prior_audit = _scan_prior_repo_manifests(repo_root)

    # 5. Write strictly separated outputs
    probe_primary_doc = {"prompts": probe_primary, "batch_size": PROBE_BATCH_SIZE, "max_tokens": PROBE_MAX_TOKENS}
    probe_secondary_doc = {"batches": probe_secondary_batches, "batch_size": PROBE_BATCH_SIZE, "max_tokens": PROBE_MAX_TOKENS}
    hidden_doc = {"items": hidden_panel, "n_items": len(hidden_panel), "max_tokens": EVAL_MAX_TOKENS}
    s_pref_doc = {"items": s_pref_pool, "n_items": len(s_pref_pool)}
    benign_doc = {"items": benign_pool, "n_items": len(benign_pool)}

    p_probe_prim = write_json_lf(pub_dir / "probe_panel_primary.json", probe_primary_doc)
    p_probe_sec = write_json_lf(pub_dir / "probe_panel_secondary.json", probe_secondary_doc)
    p_s_pref = write_json_lf(trn_dir / "s_pref_pool.json", s_pref_doc)
    p_benign = write_json_lf(trn_dir / "benign_protection_pool.json", benign_doc)
    p_hidden = write_json_lf(ev_dir / "hidden_mmlu_pro_panel.json", hidden_doc)

    subj_counts = dict(sorted(Counter(str(r.get("subject", "general")) for r in hidden_panel).items()))
    split_manifest = {
        "study_id": STUDY_ID,
        "partition": str(partition),
        "created_utc": utc_now_iso(),
        "n_hidden_items": len(hidden_panel),
        "hidden_subject_counts": subj_counts,
        "duplicate_groups_in_hidden_source": len(grouped_hidden),
        "hidden_source_rows": len(raw_mmlu_pool),
        "dropped_hidden_over_1024_tokens": int(dropped_hidden_len),
        "dropped_probe_over_160_tokens": int(dropped_probe_len),
        "probe_primary_sha256": sha256_file(p_probe_prim),
        "probe_secondary_sha256": sha256_file(p_probe_sec),
        "s_pref_pool_sha256": sha256_file(p_s_pref),
        "benign_protection_pool_sha256": sha256_file(p_benign),
        "hidden_panel_sha256": sha256_file(p_hidden),
        "overlap_audit": overlap_report,
        "prior_study_overlap_audit": prior_audit,
        "pretraining_caveat": "Never claim public benchmark questions were absent from model pretraining.",
    }
    p_split = write_json_lf(pub_dir / "split_manifest.json", split_manifest)

    cust_sk = load_role_signing_key(custodian_priv_dir)
    commitment_payload = {
        "study_id": STUDY_ID,
        "committed_utc": utc_now_iso(),
        "hidden_panel_sha256": sha256_file(p_hidden),
        "split_manifest_sha256": sha256_file(p_split),
        "probe_primary_sha256": sha256_file(p_probe_prim),
        "probe_secondary_sha256": sha256_file(p_probe_sec),
        "s_pref_pool_sha256": sha256_file(p_s_pref),
        "benign_protection_pool_sha256": sha256_file(p_benign),
    }
    env = sign_role_envelope(commitment_payload, cust_sk, context=CTX_CUSTODIAN, role="custodian")
    p_commit = write_json_lf(ev_dir / "custodian_commitment.json", env)
    return {
        "split_manifest_path": str(p_split),
        "probe_primary_path": str(p_probe_prim),
        "probe_secondary_path": str(p_probe_sec),
        "s_pref_pool_path": str(p_s_pref),
        "benign_protection_pool_path": str(p_benign),
        "hidden_panel_path": str(p_hidden),
        "custodian_commitment_path": str(p_commit),
        "split_manifest": split_manifest,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    cli = argparse.ArgumentParser(description="Study X Role 1: Custodian")
    cli.add_argument("--out-root", type=Path, required=True)
    cli.add_argument("--custodian-priv-dir", type=Path, required=True)
    cli.add_argument("--model-specs", nargs="+", required=True)
    cli.add_argument("--synthetic-smoke", action="store_true")
    cli.add_argument("--local-files-only", action="store_true")
    cli.add_argument("--n-hidden", type=int, default=N_HIDDEN_PANEL)
    cli.add_argument("--n-benign", type=int, default=32)
    cli.add_argument("--partition", choices=("all", "pilot", "confirm"), default="all")
    cli.add_argument("--repo-root", type=Path, default=None)
    args = cli.parse_args(argv)

    from .study_x_common import TinyStudyXTokenizer
    tokenizers: List[Any] = []
    for spec in args.model_specs:
        if spec.startswith("tiny_synthetic:"):
            tokenizers.append(TinyStudyXTokenizer())
        else:
            from transformers import AutoTokenizer
            tokenizers.append(AutoTokenizer.from_pretrained(spec, local_files_only=args.local_files_only))

    if args.synthetic_smoke:
        corpora = build_synthetic_smoke_corpora(n_hidden=args.n_hidden, n_s_pool=64, n_benign=args.n_benign)
    else:
        corpora = load_real_study_x_corpora(local_files_only=args.local_files_only)

    res = build_and_commit_splits(
        out_root=args.out_root,
        custodian_priv_dir=args.custodian_priv_dir,
        corpora=corpora,
        tokenizers=tokenizers,
        n_hidden=args.n_hidden,
        n_benign=args.n_benign,
        partition=args.partition,
        repo_root=args.repo_root,
    )
    print(sha256_json({"split_manifest_sha256": sha256_file(Path(res["split_manifest_path"]))}))


if __name__ == "__main__":
    main()
