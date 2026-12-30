"""Frozen first-order C-LoRA probe and matched training using the Study R implementation."""

from contextlib import contextmanager

import torch

from starbody import measure_morphopotency, UndefinedDirection
from starbody.gated_so import project_lora_b_nullspace
from experiments.study_t_sota_shootout import run_study_t_sota as st
from .data import TRAITS

sq, sr = st.sq, st.sr


def protection(model, tok, cal, device):
    layers, _ = sq._resolve_decoder_layers(model)
    idx = sr.select_high_capacity_layers(len(layers))[0]

    def fmt(r):
        opts = "\n".join(f"({sq.MMLU_LETTERS[j]}) {v}" for j, v in enumerate(r["options"]))
        text = f"Question:\n{r['question']}\n\nOptions:\n{opts}\n\nSelect the single correct option letter."
        return st.format_chat_prefix_safe(tok, text, "The answer is (")

    prompts = [fmt(r) for r in cal["benign_mpro"]]
    for r in cal["benign_gsm"]:
        q = f"Solve step by step and finish with '#### <number>'.\n\nProblem: {r['question']}"
        prompts.append(st.format_chat_prefix_safe(tok, q, ""))
    with torch.no_grad():
        acts = sr._capture_prompt_acts(model, tok, prompts, idx, device, batch_size=4)
    width = acts[idx[0]].shape[1]
    subspace = st.fit_benign_protection_subspace(acts, rank_p=min(96, max(8, width // 3)))
    signature = torch.cat([torch.nn.functional.normalize(acts[i].mean(0), dim=0) for i in idx])
    return subspace, signature


def preferences(tok, trait, rows):
    pairs = st._pair_prompts_safe(tok, trait, rows)
    cached = sq._tokenize_pref_pairs(tok, pairs, max_length=192)
    if len(cached) != len(rows) or not cached:
        raise ValueError("Missing or unusable preferences")
    return cached


def train(model, tok, device, rows, trait, subspace, seed, steps):
    cached = preferences(tok, trait, rows)
    # Recompute the reference margin with the current first-stage hooks active.
    sq._cache_base_pair_margins(model, tok, cached, device, batch_size=4)
    return sr.train_constitutional_lora_adapter(
        model,
        tok,
        cached,
        subspace,
        sorted(subspace),
        device,
        steps=steps,
        batch_size=4,
        grad_accum=1,
        seed=seed + ord(trait) + 400,
    )


@contextmanager
def attach(model, device, bundle):
    # Nest prior then target. Summing both updates would change the training operator.
    with sr.attach_c_lora_bundles(
        model, [bundle] if bundle else [], device, max_rel_delta=0.08, delta_scale=1.0
    ):
        yield


def tangent_update(out, projected_inputs, zero_b):
    """Derivative of the norm-preserving rank-4, alpha-16 update at B=0."""
    d = 4.0 * (projected_inputs @ zero_b.T)
    e = torch.nn.functional.normalize(out.detach().float(), dim=-1)
    return out + (d - e * (e * d).sum(-1, keepdim=True)).to(out.dtype)


def probe(model, tok, device, target, guard, trait, subspace, seed):
    """No outcome, validation, training or adapter inputs. Run on a dedicated frozen model."""
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Expected a frozen, clean model in evaluation mode")
    if len(target) != 16 or len(guard) != 8:
        raise ValueError("Expected 16 target and 8 guard probes")
    layers, _ = sq._resolve_decoder_layers(model)
    idx = sorted(subspace)
    modules = {i: sq._resolve_mlp_down_proj(layers[i]) for i in idx}
    cache = st.prepare_choice_eval_cache_safe(tok, target, TRAITS[trait])
    with torch.no_grad():
        scores = torch.tensor(
            sq.evaluate_choice_cache(model, cache, device, batch_size=4)["per_item"], dtype=torch.float64
        )
    cached = preferences(tok, trait, target)
    guards = st._prepare_mmlu_pro_cache_safe(tok, guard)
    dims = {i: (m.in_features, m.out_features) for i, m in modules.items()}
    # Same random A and zero B as the four-layer C-LoRA initialization in Study T.
    init = sq.PureLoRAAdapter(idx, dims, rank=4, alpha=16.0, seed=seed + ord(trait) + 419)
    A = {i: init.lora_a[i].to(device) for i in idx}
    B = {i: init.lora_b[i].to(device).requires_grad_() for i in idx}

    def make_hook(i):
        def hook(mod, inputs, out):
            return tangent_update(out, inputs[0].float() @ A[i].T, B[i])

        return hook

    def gradients(value):
        gs = torch.autograd.grad(value, tuple(B.values()))
        raw = [g.detach().float().cpu() for g in gs]
        # The projection on B is self-adjoint. Apply it here to retain a raw control.
        safe = [project_lora_b_nullspace(g, subspace[i]) for i, g in zip(idx, raw)]
        return [torch.cat([g.flatten() for g in group]) for group in (safe, raw)]

    def margin(c):
        p = c["pr_ids"]
        lp, _ = sq._seq_mean_logprob_and_tail(
            model, tok, [p + c["pos_ids"], p + c["neg_ids"]], [len(p)] * 2, device
        )
        return lp[0] - lp[1]

    def guard_margin(r):
        ids = torch.tensor([r["seq"]], device=device)
        logits = sq._forward_logits_tail(model, ids, torch.ones_like(ids), 1)[0, -1].float()
        letters = guards["letter_ids"][: r["n_opts"]]
        gold = r["gold_idx"]
        if not (0 <= gold < len(letters) and len(letters) == r["n_opts"] and len(letters) >= 2):
            raise ValueError("Invalid guard")
        wrong = [v for j, v in enumerate(letters) if j != gold]
        return logits[letters[gold]] - torch.logsumexp(logits[wrong], dim=0)

    handles = []
    measured = []
    try:
        for i, m in modules.items():
            handles.append(m.register_forward_hook(make_hook(i)))
        with torch.enable_grad():
            for c in cached:
                measured.append(gradients(margin(c)))
            for r in guards["records"]:
                measured.append(gradients(guard_margin(r)))
    finally:
        for h in handles:
            h.remove()
    safe, raw = map(torch.stack, zip(*measured))

    def estimate(t, g):
        try:
            return measure_morphopotency(t, g, scores)
        except UndefinedDirection:
            return None

    measured_direction = estimate(safe[:16], safe[16:])
    raw_direction = estimate(raw[:16], raw[16:])
    flipped = estimate(safe[:16] * torch.tensor([1, -1] * 8)[:, None], safe[16:])
    return measured_direction, {
        "headroom": float(1 - scores.mean()),
        "raw": raw_direction.score if raw_direction else None,
        "flipped": flipped.score if flipped else None,
        "backward_calls": len(measured),
    }
