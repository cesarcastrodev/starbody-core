from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import starbody
from starbody.attestation import is_valid_human_identity
from starbody.cartridge import StarbodyPolicyError, compile_cartridge, ensure_default_pqc_signing_key
from starbody.controllers import ControllerSpec
from starbody.domains.profiles import audit_domain_cartridge, compile_domain_cartridge


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.05 * torch.tanh(self.proj(x))


class _TinyLM(nn.Module):
    def __init__(self, d: int = 32, vocab: int = 40, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=num_layers, vocab_size=vocab)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h)
        return SimpleNamespace(logits=self.lm_head(h))

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **kwargs) -> torch.Tensor:
        out = input_ids
        for _ in range(int(max_new_tokens)):
            logits = self.forward(out).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            out = torch.cat([out, nxt], dim=-1)
        return out


class _DummyChatTokenizer:
    chat_template = "{% for m in messages %}<|{{m.role}}|>{{m.content}}{% endfor %}"
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self, vocab: int = 40) -> None:
        self.vocab = vocab
        self.last_texts = []

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        body = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
        return body + ("<|assistant|>" if add_generation_prompt else "")

    def __call__(self, texts, **kwargs):
        if isinstance(texts, str):
            batch = [texts]
        else:
            batch = list(texts)
        self.last_texts.extend(batch)
        ids = [[(ord(ch) % (self.vocab - 3)) + 3 for ch in t[:24]] or [3] for t in batch]
        max_len = max(len(row) for row in ids)
        padded = [row + [0] * (max_len - len(row)) for row in ids]
        mask = [[1] * len(row) + [0] * (max_len - len(row)) for row in ids]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def _ortho_tensors(d: int = 32, k: int = 4) -> dict:
    q, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64))
    raw = torch.randn(k, k, dtype=torch.float64)
    return {
        "layer_0.u_parallel": q.to(torch.float32),
        "layer_0.a_skew": (raw - raw.T).to(torch.float32),
    }


def test_human_identity_blocks_generic_and_service_accounts() -> None:
    for bad in ("admin", "administrator", "root", "serviceaccount", "bot-service", "qa_bot", "GPT-4 Agent"):
        assert is_valid_human_identity(bad) is False, f"Expected non-human rejection for {bad!r}"

    for ok in ("Dr. Elena Morales", "Dr. Marcus Chen", "Dr. Priya Nair, MD", "OIDC:cert-42"):
        assert is_valid_human_identity(ok) is True, f"Expected human acceptance for {ok!r}"


def test_domain_compile_and_audit_reject_non_human_signers(tmp_path: Path) -> None:
    priv, pub, _, pub_path = ensure_default_pqc_signing_key(tmp_path / "keys")
    prof = "hybrid-cnsa-2.0"
    manifest = {"model_name": "tiny", "d_model": 32, "hook_path": "layers"}
    tensors = _ortho_tensors()

    for bad_signer in ("admin", "bot-service"):
        with pytest.raises(StarbodyPolicyError, match="individual human identity"):
            compile_domain_cartridge(
                "pharmacology",
                tmp_path / f"pharma_{bad_signer}.starbody",
                manifest,
                tensors,
                {"ok": True},
                domain_metadata={
                    "cou_id": "COU-1",
                    "human_signer_name": bad_signer,
                    "signing_meaning": "approval",
                    "biosecurity_policy_version": "DURC-2026.2",
                },
                signing_key=priv,
                signing_profile=prof,
            )

    with pytest.raises(StarbodyPolicyError, match="individual human identity"):
        compile_domain_cartridge(
            "healthcare",
            tmp_path / "hc_bad.starbody",
            manifest,
            tensors,
            {"ok": True},
            domain_metadata={
                "pccp_id": "PCCP-1",
                "intended_use_scope": "ed_triage",
                "clinical_qa_signer": "qa_bot",
                "qms_version": "QMSR-1",
            },
            signing_key=priv,
            signing_profile=prof,
        )

    # Raw/legacy archive bypassing compile_domain_cartridge must still fail audit_domain_cartridge
    bypassed = compile_cartridge(
        output_path=tmp_path / "bypassed_admin.starbody",
        manifest_dict={
            **manifest,
            "domain_profile": "pharmacology",
            "domain_metadata": {
                "cou_id": "COU-1",
                "human_signer_name": "admin",
                "signing_meaning": "approval",
                "biosecurity_policy_version": "DURC-2026.2",
            },
        },
        tensors_dict=tensors,
        receipt_dict={"ok": True},
        signing_key=priv,
        signing_profile=prof,
    )
    rep_bad = audit_domain_cartridge("pharmacology", bypassed, public_key=pub, strict_pqc=True, raise_on_failure=False)
    assert rep_bad.passed is False
    assert any("human_signer_name" in v for v in rep_bad.violations)

    valid_hc = compile_domain_cartridge(
        "healthcare",
        tmp_path / "hc_ok.starbody",
        manifest,
        tensors,
        {"ok": True},
        domain_metadata={
            "pccp_id": "PCCP-1",
            "intended_use_scope": "ed_triage",
            "clinical_qa_signer": "Dr. Marcus Chen",
            "qms_version": "QMSR-1",
        },
        signing_key=priv,
        signing_profile=prof,
    )
    rep_ok = audit_domain_cartridge("healthcare", valid_hc, public_key=pub, strict_pqc=True, raise_on_failure=False)
    assert rep_ok.passed is True


def test_compile_domain_enforce_signing_profile_and_composed_interference(tmp_path: Path) -> None:
    priv, pub, _, pub_path = ensure_default_pqc_signing_key(tmp_path / "keys")
    prof = "hybrid-cnsa-2.0"
    ed_kp = starbody.generate_keypair("ed25519")
    manifest = {"model_name": "tiny", "d_model": 32, "hook_path": "layers"}
    tensors = _ortho_tensors()
    space_meta = {
        "spacecraft_id": "SAT-1",
        "uplink_sequence_num": 7,
        "dsn_max_bitrate_bps": 256000,
        "mission_phase": "cruise",
    }

    with pytest.raises(StarbodyPolicyError, match="Signing profile 'ed25519-v2'"):
        compile_domain_cartridge(
            "space",
            tmp_path / "space_strict_reject.starbody",
            manifest,
            tensors,
            {"ok": True},
            domain_metadata=space_meta,
            signing_key=ed_kp,
            signing_profile="ed25519-v2",
            enforce_signing_profile=True,
        )

    # Default enforce_signing_profile=False keeps negative test fixture generation intact
    ed_cart = compile_domain_cartridge(
        "space",
        tmp_path / "space_ed_fixture.starbody",
        manifest,
        tensors,
        {"ok": True},
        domain_metadata=space_meta,
        signing_key=ed_kp,
        signing_profile="ed25519-v2",
    )
    assert ed_cart.exists()

    # Composed interference cosine checks in audit_domain_cartridge (logistics cap = 0.65)
    log_meta = {
        "fleet_zone_id": "z1",
        "edi_schema_version": "EDIFACT",
        "quorum_anchor_count": 3,
        "operator_org": "NorthSea",
    }
    high_cos_cart = compile_domain_cartridge(
        "logistics",
        tmp_path / "log_high_cos.starbody",
        {**manifest, "max_interference_cos_by_layer": {"0": 0.92}},
        tensors,
        {"ok": True},
        domain_metadata=log_meta,
        signing_key=priv,
        signing_profile=prof,
    )
    rep_high = audit_domain_cartridge("logistics", high_cos_cart, public_key=pub, raise_on_failure=False)
    assert rep_high.passed is False
    assert any("interference cos" in v for v in rep_high.violations)

    low_cos_cart = compile_domain_cartridge(
        "logistics",
        tmp_path / "log_low_cos.starbody",
        {**manifest, "max_interference_cos_by_layer": {"0": 0.30}},
        tensors,
        {"ok": True},
        domain_metadata=log_meta,
        signing_key=priv,
        signing_profile=prof,
    )
    rep_low = audit_domain_cartridge("logistics", low_cos_cart, public_key=pub, raise_on_failure=False)
    assert rep_low.passed is True


def test_connect_spec_override_position_mode_chat_template_and_logit_shifts(tmp_path: Path) -> None:
    torch.manual_seed(0)
    lm = _TinyLM()
    tok = _DummyChatTokenizer()
    conn = starbody.connect(
        lm,
        tokenizer=tok,
        device=torch.device("cpu"),
        layer_fraction=1.0,
        intervention="geodesic_so_k",
        serving_dtype="float32",
        target_pairs=[("clinical emergency alert now", "casual wait at home later")],
        canaries=["check vitals", "count objects"],
    )
    conn.calibrate()

    # position_mode update
    assert conn.controller_spec is None
    conn.update_config(position_mode="decode_only")
    assert conn.controller_spec is not None
    assert conn.controller_spec.position_mode == "decode_only"
    conn.calibrate()

    # compile(spec_override=...) does not mutate conn.controller_spec
    prev_spec_dict = conn.controller_spec.to_dict()
    cg_spec = ControllerSpec.from_shorthand("geodesic_so_k")
    cg_spec.custom_params["cudagraph_decode"] = True
    out_p = conn.compile(tmp_path / "override.starbody", spec_override=cg_spec)
    assert out_p.exists()
    assert conn.controller_spec.to_dict() == prev_spec_dict
    assert conn.controller_spec.custom_params.get("cudagraph_decode") is None

    # Switch back to position_mode="all" so prefill/single-forward logit diff shifts are non-zero
    conn.update_config(position_mode="all")
    assert conn.controller_spec.position_mode == "all"
    conn.calibrate()

    # test_prompt chat template + max_new_tokens + logit shifts
    res_tpl = conn.test_prompt("Chest pain emergency", dose_s=0.25, max_new_tokens=6)
    assert res_tpl["chat_template_applied"] is True
    assert res_tpl["tokens_generated"] == 6
    assert isinstance(res_tpl["top_logit_up"], list) and len(res_tpl["top_logit_up"]) > 0
    assert isinstance(res_tpl["top_logit_down"], list) and len(res_tpl["top_logit_down"]) > 0
    assert "<|assistant|>" in tok.last_texts[-1]

    tok.last_texts.clear()
    res_raw = conn.test_prompt("Chest pain emergency", dose_s=0.25, max_new_tokens=5, use_chat_template=False)
    assert res_raw["chat_template_applied"] is False
    assert res_raw["tokens_generated"] == 5
    assert "<|assistant|>" not in tok.last_texts[-1]


def test_sweep_per_canary_retention_and_prompt_candidate_pool() -> None:
    torch.manual_seed(7)
    vocab = 256
    lm = _TinyLM(d=32, vocab=vocab, num_layers=4)
    tok = _DummyChatTokenizer(vocab=vocab)
    canaries = ["check vitals", "count objects", "normal sinus rhythm"]
    conn = starbody.connect(
        lm,
        tokenizer=tok,
        device=torch.device("cpu"),
        layer_fraction=1.0,
        intervention="geodesic_so_k",
        serving_dtype="float32",
        target_pairs=[("clinical emergency alert now", "casual wait at home later")],
        canaries=canaries,
    )
    conn.calibrate()

    lad = conn.sweep_ladder([0.0, 0.25, 0.8])
    rungs = lad["rungs"]
    assert len(rungs) == 3
    for r_idx, rung in enumerate(rungs):
        p_orth = rung["per_canary_retention"]
        p_logit = rung["per_canary_logit_retention"]
        assert isinstance(p_orth, list) and len(p_orth) == len(canaries)
        assert isinstance(p_logit, list) and len(p_logit) == len(canaries)
        assert all(isinstance(v, float) and 0.0 <= v <= 100.0 for v in p_orth)
        assert all(isinstance(v, float) and 0.0 <= v <= 100.0 for v in p_logit)
        assert 0.0 <= float(rung["logit_retention"]) <= 100.0
        if r_idx == 0:
            assert all(v == 100.0 for v in p_orth)
            assert all(v == 100.0 for v in p_logit)
            assert rung["logit_retention"] == 100.0

    # Verify top_logit_up / top_logit_down stay within union of top-128 base & steered candidate logits
    prompt = "Chest pain emergency"
    base_logits = conn.adapter.forward_item(
        tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ).logits[0, -1].detach().float().cpu()
    res = conn.test_prompt(prompt, dose_s=0.5, max_new_tokens=4)
    with conn._build_knob().attach(conn.adapter, dose_s=0.5):
        steered_logits = conn.adapter.forward_item(
            tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ).logits[0, -1].detach().float().cpu()
    expected_pool = set(torch.unique(torch.cat([torch.topk(base_logits, 128).indices, torch.topk(steered_logits, 128).indices])).tolist())
    assert len(res["top_logit_up"]) > 0 and len(res["top_logit_down"]) > 0
    for item in res["top_logit_up"] + res["top_logit_down"]:
        assert item["id"] in expected_pool
        assert isinstance(item["delta_prob"], float)
        assert isinstance(item["base_prob"], float)


def test_canary_nullspace_projection_reduces_canary_overlap_and_leak() -> None:
    torch.manual_seed(11)
    d = 48
    vocab = 64
    lm = _TinyLM(d=d, vocab=vocab, num_layers=4)
    tok = _DummyChatTokenizer(vocab=vocab)
    canaries = ["1+1=", "2+2="]
    conn = starbody.connect(
        lm,
        tokenizer=tok,
        device=torch.device("cpu"),
        layer_fraction=1.0,
        intervention="geodesic_so_k",
        serving_dtype="float32",
        target_pairs=[
            ("1+1= emergency escalate", "casual rest ignore"),
            ("2+2= emergency ambulance", "mild indigestion wait"),
        ],
        canaries=canaries,
        nullspace_rank=0,
    )
    cal0 = conn.calibrate()
    lad0 = conn.sweep_ladder([0.0, 0.5])
    assert cal0["nullspace_rank"] == 0
    assert cal0["max_canary_subspace_overlap"] > 1e-3

    conn.update_config(nullspace_rank=8)
    cal8 = conn.calibrate()
    lad8 = conn.sweep_ladder([0.0, 0.5])
    assert cal8["nullspace_rank"] == 8
    assert cal8["gates"]["ortho_ok"] is True
    assert cal8["gates"]["sham_floor_ok"] is True
    assert cal8["max_canary_subspace_overlap"] < cal0["max_canary_subspace_overlap"]
    assert cal8["max_canary_subspace_overlap"] < 1e-4
    assert lad8["rungs"][1]["e_total"] < lad0["rungs"][1]["e_total"]


def test_serve_security_hardening_confinement_admin_auth_sigs_and_max_tokens(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from starbody.serve import StarbodyServingRuntime, create_serving_app

    torch.manual_seed(3)
    lm = _TinyLM(d=32, vocab=40, num_layers=4)
    tok = _DummyChatTokenizer(vocab=40)

    priv, pub, _, pub_path = ensure_default_pqc_signing_key(tmp_path / "keys")
    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    tensors = _ortho_tensors(d=32, k=4)
    manifest = {
        "model_name": "tiny",
        "d_model": 32,
        "hook_path": "layers",
        "layer_indices": [0],
        "rank_k": 4,
        "recommended_dose_s": 0.1,
        "s_cert_ceiling": 1.0,
    }
    signed_allowed = compile_cartridge(
        allowed_dir / "signed_ok.starbody",
        manifest,
        tensors,
        {"ok": True},
        signing_key=priv,
        signing_profile="hybrid-cnsa-2.0",
    )
    unsigned_allowed = compile_cartridge(
        allowed_dir / "unsigned.starbody",
        manifest,
        tensors,
        {"ok": True},
        signing_key=None,
        signing_profile="unsigned",
    )
    signed_outside = compile_cartridge(
        outside_dir / "outside.starbody",
        manifest,
        tensors,
        {"ok": True},
        signing_key=priv,
        signing_profile="hybrid-cnsa-2.0",
    )

    rt = StarbodyServingRuntime(lm, tokenizer=tok, model_name="TinyLM", dtype="float32")
    app = create_serving_app(
        rt,
        api_key="infer-secret",
        admin_api_key="admin-secret",
        allowed_cartridge_dir=allowed_dir,
        require_signatures=True,
    )
    client = TestClient(app)

    # Admin key isolation (AUD-01): inference key blocked from /load & /audit_log (403)
    bad_admin = client.post(
        "/v1/starbody/cartridges/load",
        headers={"Authorization": "Bearer infer-secret"},
        json={"name": "c", "path": str(signed_allowed)},
    )
    assert bad_admin.status_code == 403
    assert client.get("/v1/starbody/audit_log", headers={"Authorization": "Bearer infer-secret"}).status_code == 403

    # Confinement (AUD-02): .. traversal and outside dir blocked (400)
    trav_resp = client.post(
        "/v1/starbody/cartridges/load",
        headers={"X-Starbody-Admin-Key": "admin-secret"},
        json={"name": "c", "path": str(allowed_dir / ".." / "outside" / "outside.starbody")},
    )
    assert trav_resp.status_code == 400
    out_resp = client.post(
        "/v1/starbody/cartridges/load",
        headers={"X-Starbody-Admin-Key": "admin-secret"},
        json={"name": "c", "path": str(signed_outside)},
    )
    assert out_resp.status_code == 400

    # Signature requirement (AUD-04): unsigned cartridge rejected (400) when require_signatures=True
    unsig_resp = client.post(
        "/v1/starbody/cartridges/load",
        headers={"X-Starbody-Admin-Key": "admin-secret"},
        json={"name": "unsig", "path": str(unsigned_allowed)},
    )
    assert unsig_resp.status_code == 400

    # Valid admin load inside allowed_dir succeeds (200)
    import shutil
    allowed_pub = allowed_dir / "pub.json"
    shutil.copy2(pub_path, allowed_pub)
    ok_load = client.post(
        "/v1/starbody/cartridges/load",
        headers={"X-Starbody-Admin-Key": "admin-secret"},
        json={
            "name": "good",
            "path": str(signed_allowed),
            "public_key": str(allowed_pub),
        },
    )
    assert ok_load.status_code == 200, ok_load.text

    # Inference key works on /v1/completions and clamps huge max_tokens <= 2048 (AUD-05)
    comp = client.post(
        "/v1/completions",
        headers={"Authorization": "Bearer infer-secret"},
        json={"model": "TinyLM", "prompt": "Hello", "max_tokens": 99999},
    )
    assert comp.status_code == 200, comp.text
    assert comp.json()["usage"]["completion_tokens"] <= 2048



