"""Isolated lifecycle validation. The domain incident and judgment chart are fixtures."""

import argparse
import shutil
from pathlib import Path

import torch

import starbody as sb
from starbody.cartridge import (
    PrehensiveCLoRAKnob,
    build_prehensive_clora_stack_from_cartridge,
)
from starbody.helix_ratchet import compute_tensors_sha384

from .common import arc, c, judgment, metrics, models, provenance, runtime, save, timed


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def serve(model, tok, device, path, pk, dose, reps):
    prompts = ["Count to five.", "Describe in one sentence how a clock keeps time.", "Count to five."]
    doses = [0.0, dose, dose]

    def fresh():
        rt = sb.StarbodyServingRuntime(
            model,
            tokenizer=tok,
            device=device,
            dtype="preserve",
            enable_control_plane=True,
            measure_controlled_batch_delta=False,
        )
        rt.load_cartridge("aa", path, public_key=pk, require_signature=True)
        return rt

    def steering(s):
        return {"cartridge": "aa", "dose_s": s, "position_mode": "all"}

    def trial(batch):
        rt = fresh()
        try:
            values = iter([0.0, 0.20, 0.0])
            rt.temporal_os.register_sentinel_probe("fault", lambda: next(values))

            def execute():
                if batch:
                    return rt.batch_generate_multitenant(prompts, doses, "aa", max_tokens=8)["results"]
                return [
                    rt.generate_single(prompt, max_tokens=8, steering=steering(s))
                    for prompt, s in zip(prompts, doses)
                ]

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            # Compare the exact input IDs, including every cached decode invocation.
            inputs = []

            def capture(module, args, kwargs):
                ids = kwargs.get("input_ids", args[0] if args else None)
                if ids is not None:
                    inputs.append(ids.detach().clone())

            handle = model.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                rows, t = timed(execute, device)
            finally:
                handle.remove()
            peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
            trace = []
            for r in rows:
                cp = r["steering"]["control_plane"]
                trace.append(
                    (
                        r["prompt_tokens"],
                        r["text"],
                        r["steering"]["effective_dose_s"],
                        cp["tier"],
                        cp["halted"],
                        cp["bypassed_due_to_halt"],
                    )
                )
            require(
                trace[0][2] == 0
                and trace[1][2] != 0
                and trace[1][4]
                and trace[2][5]
                and trace[2][2] == 0
                and trace[0][1] == trace[2][1],
                "Sentinel halt or zero-exit failed",
            )
            require(inputs, "Missing input trace")
            return (trace, [v.cpu().tolist() for v in inputs]), t, peak
        finally:
            rt.close()

    samples = {"batch": [], "single": []}
    peaks = {"batch": 0, "single": 0}
    for i in range(reps + 1):
        traces = []
        for label in list(samples) if i % 2 else list(reversed(samples)):
            trace, t, peak = trial(label == "batch")
            traces.append(trace)
            if i:
                samples[label].append(t)
                peaks[label] = max(peaks[label], peak)
        require(traces[0] == traces[1], "Controlled batch diverged")
    rt = fresh()
    try:
        events = list(
            rt.stream_single(
                "Write the numbers from one to twenty in words.",
                max_tokens=32,
                steering=steering(dose),
                mid_stream_probe_fn=lambda: 0.20,
            )
        )
        require(
            any(e["type"] == "control_halt" for e in events) and rt.temporal_os.state.halted,
            "No midstream halt",
        )
        after = rt.generate_single(prompts[0], max_tokens=8, steering=steering(dose))
        require(
            after["steering"]["effective_dose_s"] == 0 and after["text"] == trace[0][0][1],
            "Stream did not detach",
        )
    finally:
        rt.close()
    return dict(
        matched=True,
        stream_halted=True,
        peak_bytes=peaks,
        **{name: metrics(times, 3) for name, times in samples.items()},
    )


def run(root, real=False, family="qwen7b", seed=701, reviewer_key=None, reviewer_name=None, review=None):
    device, dtype = runtime(real)
    if real and not (reviewer_key and reviewer_name and callable(review)):
        raise ValueError("An external reviewer and pinned public key are required")
    root = root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    vault = root / "vault"
    ledger = vault / "ledger.json"
    seq = vault / "seq.json"
    path = vault / "approved.starbody"
    sk, pk, _, _ = sb.ensure_default_pqc_signing_key(vault)
    if not real:
        test_sk, reviewer_key, _, _ = sb.ensure_default_pqc_signing_key(root / "synthetic")
        reviewer_name = "Morgan Test"
    reviewer = {"human_signer_name": reviewer_name, "signer_role": "Research Reviewer"}
    spec = models(root, [family], real)[family]
    model, tok, meta = c.load_model_and_tokenizer(spec, device=device, dtype_str=dtype)
    if real:
        tok.model_input_names = ["input_ids", "attention_mask"]
    n = 32 if real else 4
    panel = arc(real, 2 * n, seed)
    require(len({r["question"] for r in panel}) == 2 * n, "Repeated ARC item")
    caches = [c.prepare_mmlu_pro_panel_exact(tok, rows) for rows in (panel[:n], panel[n:])]

    def evaluate():
        return [
            c.evaluate_mmlu_pro_panel_exact(model, cache, device, batch_size=16 if real else 4)["correct_count"] / n
            for cache in caches
        ]

    ids = torch.tensor(
        [tok.encode("What is the next integer after four?", add_special_tokens=False)], device=device
    )

    @torch.no_grad()
    def logits():
        return model(input_ids=ids, use_cache=False).logits[:, -1].detach().cpu().clone()

    base = logits()
    scores = evaluate()
    report = {
        "id": "AA_LIFECYCLE_V1",
        "runtime": provenance(real),
        "family": family,
        "model": meta,
        "seed": seed,
        "panel": c.sha256_json(panel),
        "base_task_sentinel": scores,
        "candidates": {},
        "status": "started",
        "review_mode": "external" if real else "synthetic",
    }
    out = root / "aa_report.json"
    save(out, report)
    conn = sb.connect(
        model,
        tokenizer=tok,
        device=device,
        model_name=family,
        serving_dtype=dtype,
        model_dtype="preserve",
        layer_indices=[1, 2],
        rank_k=4,
        nullspace_rank=4,
        canaries=[
            "A circle is round.",
            "Five and six make eleven.",
            "Ice is frozen water.",
            "The sky appears blue.",
        ],
    )
    conn.calibrate()

    def test_candidate(cand):
        verified = sb.verify_cartridge(cand.shadow_cartridge_path, require_signature=False)
        require(
            compute_tensors_sha384(verified.tensors)
            == compute_tensors_sha384(orch.allostasis._candidate_tensors[cand.candidate_id]["tensors"]),
            "Shadow candidate mismatch",
        )
        stack = build_prehensive_clora_stack_from_cartridge(verified, device=device)
        knob = PrehensiveCLoRAKnob(stack, layer_path=conn.adapter.hook_path_prefix())
        dose = float(cand.recommended_dose_s)
        with knob.attach(conn.adapter, dose_s=dose):
            result = evaluate()
            effect = (logits().float() - base.float()).abs().max().item()
        require(torch.equal(logits(), base), "Shadow did not detach exactly")
        report["candidates"][cand.candidate_id] = {
            "task_sentinel": result,
            "dose": dose,
            "max_logit_change": effect,
        }
        return max(0.0, scores[1] - result[1])

    eye = torch.eye(32, dtype=torch.float64)
    atlas = sb.MorphospaceAtlas(
        atlas_id="study_aa",
        backbone_id=family,
        curator_id=reviewer_name,
        config=sb.MorphospaceActionConfig(require_sentinel_for_viable=True, min_viable_impedance=0.70),
    )
    atlas.add_node(
        sb.MorphospaceNode(
            node_id="stem",
            basin_id="stem",
            phenotype_vector=eye[0],
            relative_impedance=1.0,
            per_layer_relative_impedance={1: 1.0, 2: 1.0},
            bottleneck_layer_idx=2,
            passive_horizon_risk=0.1,
            viable=True,
            regime="COHERENT_ELASTIC",
            max_exit_diff=0.0,
            sentinel_passed=True,
            sentinel_metrics={"sentinel_drop": 0.0},
        )
    )
    atlas = sb.sign_morphospace_atlas(atlas, sk)

    def fresh():
        os = sb.StarbodyTemporalOS(
            sb.TemporalOSConfig(domain_id="healthcare", sequence_state_path=str(seq)),
            signing_key=sk,
            public_key=pk,
            ledger_path=ledger,
        )
        engine = sb.AllostaticLoopEngine(
            conn,
            vault_dir=vault,
            ledger_path=ledger,
            sequence_guard=os.sequence_guard,
            charter=sb.AllostaticCharter(autonomy_level="L1_SHADOW_REHEARSAL", rank_k=4, nullspace_rank=4),
        )
        return sb.DevelopmentalLoopOrchestrator(
            temporal_os=os,
            atlas=atlas,
            allostasis=engine,
            judgment_stack=judgment(sk, pk),
            lineage_id="study",
            reviewer_public_key=reviewer_key,
            candidate_sentinel=test_candidate,
        )

    orch = fresh()
    try:
        os = orch.temporal_os
        os.step_turn(
            {agent: eye[0] for agent in os.config.agent_ids},
            subject_id=f"simulation_{seed}",
            e_perp_observed=0.015,
        )
        require(orch.ingest_temporal_os_incidents(), "No incident")
        batch = orch.propose_developmental_cycle(
            actuator_kind="c_lora_prehensive",
            candidate_specs=[
                {
                    "label": f"candidate_{i}",
                    "features": eye[0],
                    "phenotype_vector": eye[i],
                    "horizon_risk": 0.25,
                    "max_rel_delta": limit,
                    "downstream_layers": [i + 1],
                }
                for i, limit in enumerate((0.05, 0.15), 1)
            ],
        )
        report.update(reviews=[r.to_dict() for r in batch.reviews], status="review")
        save(out, report)
        pick = next((k for k in batch.admissible_ids if report["candidates"][k]["dose"] > 0), None)
        if pick is None:
            report.update(status="no_admissible_positive_dose")
            save(out, report)
            return report
        proposal = {
            "proposal_batch": batch,
            "candidate_id": pick,
            "node_id": "test_v1",
            "basin_id": "test",
            "sequence_num": 1,
            "domain_metadata": {
                "pccp_id": "SIMULATION-AA",
                "intended_use_scope": "offline research only",
                "clinical_qa_signer": reviewer_name,
                "qms_version": "SIMULATION",
            },
        }
        payload = orch.build_promotion_payload(**proposal)
        if real:
            save(root / "request.json", {"payload": payload, "reviewer": reviewer, "measurements": report})
            approval = review(root / "request.json")
            if approval is None:
                report.update(status="review_declined")
                save(out, report)
                return report
        else:
            approval = orch.approval_builder().build_and_sign_record(
                payload, **reviewer, signing_meaning="approval", signing_key=test_sk
            )
        promo = orch.promote_with_human_attestation(
            **proposal,
            **reviewer,
            attestation_record=approval,
            signing_key=sk,
            ledger_path=ledger,
            output_cartridge_path=path,
        )
        sb.verify_vis_frame(promo.ratchet_report.vis_frame)
        save(root / "approval.json", approval)
    finally:
        orch.temporal_os.close()

    restored = fresh()
    try:
        recovered = restored.recover_promotion(public_key=pk)
        require(
            recovered == promo and restored.recover_promotion(public_key=pk) == promo, "Recovery mismatch"
        )
        before = ledger.read_bytes()
        try:
            duplicate = root / "replay-copy.json"
            shutil.copyfile(seq, duplicate)
            sb.MonotonicSequenceGuard(state_path=duplicate).commit(restored.scope_id, 1)
        except sb.StarbodyPolicyError:
            require(ledger.read_bytes() == before, "Replay altered ledger")
        else:
            raise RuntimeError("Accepted replay")
        report.update(
            status="recovered",
            replay_blocked=True,
            cartridge_sha384=promo.ratchet_report.cartridge_sha384,
            atlas_sha384=restored.atlas.atlas_sha384(),
            candidate=pick,
        )
        save(out, report)
    finally:
        restored.temporal_os.close()
    report["serving"] = serve(
        model, tok, device, path, pk, report["candidates"][pick]["dose"], 10 if real else 1
    )
    require(
        torch.equal(logits(), base) and c.model_weights_digest(model) == meta["weights_digest"],
        "Backbone did not restore",
    )
    report.update(status="completed", exact_exit=True)
    save(out, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline smoke. Use the notebook for independent review.")
    parser.add_argument("root", type=Path)
    print(run(parser.parse_args().root)["status"])
