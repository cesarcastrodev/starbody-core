"""
Verification Suite for SMP v3.6 Sprint 4 — Universal Setup Readiness:
  1. `HF_HUB_CACHE` / `HF_HOME` cache resolution & hardware-aware VRAM auto-budgeting + `STARBODY_MAX_VRAM_MB`.
  2. Preserving 4-bit quantized weights and native `bfloat16` backbones without forced `float32` casts.
  3. Apple Silicon `mps` CPU-fallback `float64` staging (`_FORCE_CPU_FLOAT64_FALLBACK`) & multi-device `hf_device_map` sharding.
  4. Architecture unwrapping: `PeftModel` (`get_base_model()`), Multimodal VLMs (`language_model.model.layers`), and Mamba/SSM (`backbone.layers`).
  5. True token-by-token SSE streaming (`TextIteratorStreamer`, `ttft_ms`), Bearer auth middleware, CLI flags, and `Dockerfile`/`.dockerignore` checks.
  6. Live `HuggingFaceTB/SmolLM2-135M` in `bfloat16` on RTX 3050 (`< 420 MB` VRAM) with true token-by-token SSE streaming, `0` leaked hooks, and `0` false guard attenuations.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch
import torch.nn as nn

try:
    import fastapi  # noqa: F401
    from starlette.testclient import TestClient
except ImportError:
    TestClient = None  # type: ignore[assignment]

try:
    import starbody_studio_server as srv
except ImportError:
    srv = None  # type: ignore[assignment]

import smp_core
from smp_core import enforce_precision_and_seed
import starbody
import starbody_cli


class _Block(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, str]:
        return (x + 0.12 * self.fc2(torch.tanh(self.fc1(self.norm(x)))), "kv")


class _ToyBackbone(nn.Module):
    def __init__(self, d_model: int = 24, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.model.layers:
            h, _ = blk(h)
        return self.lm_head(h)


class _Quantized4BitToyLM(nn.Module):
    """Simulates a `bitsandbytes` 4-bit quantized LM that rejects `.to(dtype=float32)`."""

    def __init__(self, d_model: int = 24, n_layers: int = 2) -> None:
        super().__init__()
        self.is_loaded_in_4bit = True
        self.quantization_method = "bitsandbytes"
        self.config = SimpleNamespace(hidden_size=d_model, quantization_config={"load_in_4bit": True})
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(d_model) for _ in range(n_layers)])
        self.register_parameter("packed_qweight", nn.Parameter(torch.randint(0, 255, (d_model, 1), dtype=torch.uint8), requires_grad=False))
        self.lm_head = nn.Linear(d_model, d_model)

    def to(self, *args: Any, **kwargs: Any) -> "_Quantized4BitToyLM":
        dtype = kwargs.get("dtype")
        for a in args:
            if isinstance(a, torch.dtype):
                dtype = a
        if dtype == torch.float32:
            raise RuntimeError("Quantized 4-bit model cannot be cast to float32!")
        return super().to(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.model.layers:
            h, _ = blk(h)
        return self.lm_head(h)


class _ShardedToyLM(nn.Module):
    """Multi-device pipeline-sharded toy LM (Layer 0 on `dev_a`, Layer 1 + head on `dev_b`)."""

    def __init__(self, dev_a: torch.device, dev_b: torch.device, d_model: int = 24) -> None:
        super().__init__()
        self.layer0 = _Block(d_model).to(dev_a)
        self.layer1 = _Block(d_model).to(dev_b)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([self.layer0, self.layer1])
        self.lm_head = nn.Linear(d_model, d_model).to(dev_b)
        self.dev_a = dev_a
        self.dev_b = dev_b
        self.hf_device_map = {"model.layers.0": str(dev_a), "model.layers.1": str(dev_b), "lm_head": str(dev_b)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.to(self.dev_a)
        h, _ = self.layer0(h)
        h = h.to(self.dev_b)
        h, _ = self.layer1(h)
        return self.lm_head(h)


def test_hf_cache_env_vars_and_auto_vram_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Write a minimal synthetic HF config inside HF_HOME/hub/models--org--tiny-test
    hf_home = tmp_path / "hf_home_custom"
    snap_dir = hf_home / "hub" / "models--org--tiny-test" / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 32000,
        "hidden_size": 1024,
        "num_hidden_layers": 16,
        "intermediate_size": 2816,
        "num_attention_heads": 16,
        "tie_word_embeddings": True,
    }
    (snap_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert starbody.resolve_hf_hub_cache_dir() == hf_home / "hub"

    # Also test HF_HUB_CACHE precedence
    hub_override = tmp_path / "hub_override"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_override))
    assert starbody.resolve_hf_hub_cache_dir() == hub_override
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)

    monkeypatch.setenv("STARBODY_MAX_VRAM_MB", "16384")
    assert starbody.detect_default_vram_budget_mb() == pytest.approx(16384.0)

    cached = starbody.list_cached_hf_models()
    match = next((m for m in cached if m["model_id"] == "org/tiny-test"), None)
    assert match is not None
    assert match["local_cached"] is True

    est_fp32 = starbody.estimate_fp32_vram_mb(str(snap_dir), dtype="float32", budget_mb=5000.0)
    est_bf16 = starbody.estimate_fp32_vram_mb(str(snap_dir), dtype="bfloat16", budget_mb=5000.0)
    est_4bit = starbody.estimate_fp32_vram_mb(str(snap_dir), dtype="4bit", budget_mb=5000.0)
    assert est_bf16["est_model_mb"] == pytest.approx(est_fp32["est_model_mb"] * 0.5, rel=0.02)
    assert est_4bit["est_model_mb"] < est_bf16["est_model_mb"] * 0.35


def test_quantized_and_bf16_models_preserve_weights_without_fp32_cast(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261117)
    gen = torch.Generator().manual_seed(404)
    pairs = [
        (torch.randn(1, 5, 24, generator=gen, dtype=torch.float32) + 0.6, torch.randn(1, 5, 24, generator=gen, dtype=torch.float32) - 0.6)
        for _ in range(4)
    ]
    canaries = [torch.randn(1, 5, 24, generator=gen, dtype=torch.float32) for _ in range(2)]

    # 1. 4-bit quantized model must NOT have `.to(dtype=float32)` called
    q_model = _Quantized4BitToyLM(d_model=24, n_layers=2).eval()
    conn_q = starbody.connect(q_model, target_pairs=pairs, canaries=canaries, layer_fraction=1.0)
    cal_q = conn_q.calibrate()
    assert cal_q["d_model"] == 24
    assert cal_q["gates"]["ortho_ok"] is True
    lad_q = conn_q.sweep_ladder([0.0, 0.05, 0.1414])
    assert len(lad_q["rungs"]) == 3
    q_cart = tmp_path / "q4.starbody"
    conn_q.compile(q_cart)

    with starbody.cartridge_context(q_model, q_cart, dose_s=0.10, guard=True):
        assert len(q_model.model.layers[0]._forward_hooks) == 1
        with torch.no_grad():
            _ = q_model(canaries[0])
    assert len(q_model.model.layers[0]._forward_hooks) == 0

    # 2. Native bfloat16 backbone preserved across connect(model_dtype="preserve") & StarbodyServingRuntime(dtype="bfloat16")
    bf16_model = _ToyBackbone(d_model=24, n_layers=2).to(dtype=torch.bfloat16).eval()
    bf_pairs = [(a.to(torch.bfloat16), b.to(torch.bfloat16)) for a, b in pairs]
    bf_canaries = [c.to(torch.bfloat16) for c in canaries]
    conn_bf = starbody.connect(bf16_model, target_pairs=bf_pairs, canaries=bf_canaries, model_dtype="preserve", layer_fraction=1.0)
    cal_bf = conn_bf.calibrate()
    assert cal_bf["gates"]["ortho_ok"] is True
    assert bf16_model.lm_head.weight.dtype == torch.bfloat16
    bf_cart = tmp_path / "bf16.starbody"
    conn_bf.compile(bf_cart)

    runtime_bf = starbody.StarbodyServingRuntime(bf16_model, dtype="bfloat16", model_name="ToyBF16")
    assert runtime_bf.runtime_dtype == "bfloat16"
    assert runtime_bf.model.lm_head.weight.dtype == torch.bfloat16
    runtime_bf.load_cartridge("bf", bf_cart)
    out_bf = runtime_bf.generate_single("hello", steering={"cartridge": "bf", "dose_s": 0.10, "guard": True})
    assert "starbody[bf" in out_bf["text"]


def test_mps_float64_cpu_fallback_and_sharded_device_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enforce_precision_and_seed(20261117)
    monkeypatch.setattr(smp_core, "_FORCE_CPU_FLOAT64_FALLBACK", True)

    dev_a = torch.device("cpu")
    dev_b = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    sharded = _ShardedToyLM(dev_a=dev_a, dev_b=dev_b, d_model=24).eval()
    gen = torch.Generator().manual_seed(505)
    pairs = [
        (torch.randn(1, 5, 24, generator=gen, dtype=torch.float32) + 0.7, torch.randn(1, 5, 24, generator=gen, dtype=torch.float32) - 0.7)
        for _ in range(4)
    ]
    canaries = [torch.randn(1, 5, 24, generator=gen, dtype=torch.float32) for _ in range(2)]

    conn = starbody.connect(sharded, target_pairs=pairs, canaries=canaries, layer_fraction=1.0, model_name="ShardedToy")
    assert conn.adapter.device == dev_a
    # Sharded device map must NOT be collapsed!
    assert next(sharded.layer0.parameters()).device == dev_a
    assert next(sharded.layer1.parameters()).device == dev_b

    cal = conn.calibrate()
    assert cal["gates"]["ortho_ok"] is True
    lad = conn.sweep_ladder([0.0, 0.05, 0.1414])
    assert len(lad["rungs"]) == 3
    bench = conn.run_benchmarks(suite="starbody_core_v1", dose_s=0.10)
    assert bench["retention_pct"] > 80.0
    cart_p = tmp_path / "sharded.starbody"
    conn.compile(cart_p)

    # Guard + multi-device runtime generation + per-row batch multi-tenancy
    with starbody.cartridge_context(sharded, cart_p, dose_s=0.12, guard=True):
        with torch.no_grad():
            _ = sharded(canaries[0])
    assert len(sharded.layer0._forward_hooks) == 0
    assert len(sharded.layer1._forward_hooks) == 0

    runtime = starbody.StarbodyServingRuntime(sharded, model_name="ShardedToy")
    runtime.load_cartridge("sh", cart_p)
    batch_res = runtime.batch_generate_multitenant(
        prompts=["row0", "row1"],
        doses=[0.0, 0.15],
        cartridge_name="sh",
    )
    assert batch_res["results"][0]["delta_l2_from_base"] < 1e-5
    assert batch_res["results"][1]["delta_l2_from_base"] > 1e-4


def test_architecture_unwrapping_peft_vlm_and_mamba_ssm(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261117)

    # 1. HuggingFace PEFT PeftModelForCausalLM-style wrapper
    class _LoraWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.model = inner
            self.scaling = {"default": 1.0}

    class _PeftToy(nn.Module):
        def __init__(self, d_model: int = 24) -> None:
            super().__init__()
            self.peft_config = {"default": {"r": 4}}
            self.base_model = _LoraWrapper(_ToyBackbone(d_model=d_model, n_layers=2))

        def get_base_model(self) -> nn.Module:
            return self.base_model.model

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base_model.model(x)

    # 2. Multimodal VLM (`language_model.model.layers` + nested `config.text_config`)
    class _VLMToy(nn.Module):
        def __init__(self, d_model: int = 24) -> None:
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=d_model))
            self.vision_tower = nn.Linear(8, 8)
            self.language_model = _ToyBackbone(d_model=d_model, n_layers=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.language_model(x)

    # 3. Mamba / SSM (`backbone.layers`)
    class _MambaToy(nn.Module):
        def __init__(self, d_model: int = 24) -> None:
            super().__init__()
            self.config = SimpleNamespace(d_model=d_model)
            self.backbone = nn.Module()
            self.backbone.layers = nn.ModuleList([_Block(d_model) for _ in range(2)])
            self.lm_head = nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for blk in self.backbone.layers:
                h, _ = blk(h)
            return self.lm_head(h)

    peft_m = _PeftToy(d_model=24).eval()
    vlm_m = _VLMToy(d_model=24).eval()
    ssm_m = _MambaToy(d_model=24).eval()

    a_peft = starbody.HuggingFaceAdapter(peft_m)
    a_vlm = starbody.HuggingFaceAdapter(vlm_m)
    a_ssm = starbody.HuggingFaceAdapter(ssm_m)
    assert a_peft.hook_path_prefix() == "model.layers" and a_peft.d_model == 24
    assert a_vlm.hook_path_prefix() == "language_model.model.layers" and a_vlm.d_model == 24
    assert a_ssm.hook_path_prefix() == "backbone.layers" and a_ssm.d_model == 24

    # Cross-mount a base cartridge onto PEFT wrapper + also test LoRAAlphaKnob on PEFT wrapper
    gen = torch.Generator().manual_seed(606)
    pairs = [
        (torch.randn(1, 4, 24, generator=gen, dtype=torch.float32) + 0.5, torch.randn(1, 4, 24, generator=gen, dtype=torch.float32) - 0.5)
        for _ in range(4)
    ]
    canaries = [torch.randn(1, 4, 24, generator=gen, dtype=torch.float32) for _ in range(2)]

    base_conn = starbody.connect(peft_m.get_base_model(), target_pairs=pairs, canaries=canaries, layer_fraction=1.0)
    base_cart = tmp_path / "base_for_peft.starbody"
    base_conn.compile(base_cart)

    with starbody.cartridge_context(peft_m, base_cart, dose_s=0.10, guard=False):
        with torch.no_grad():
            _ = peft_m(canaries[0])

    with starbody.LoRAAlphaKnob(peft_m).attach(a_peft, dose_s=2.0):
        assert peft_m.base_model.scaling["default"] == pytest.approx(2.0)
    assert peft_m.base_model.scaling["default"] == pytest.approx(1.0)

    # Connect + calibrate Mamba/SSM model
    ssm_conn = starbody.connect(ssm_m, target_pairs=pairs, canaries=canaries, layer_fraction=1.0)
    ssm_cal = ssm_conn.calibrate()
    assert ssm_cal["hook_path"] == "backbone.layers"
    assert ssm_cal["gates"]["ortho_ok"] is True


class _StreamingDummyTok:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 128) -> Dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[1, 5, 6]], dtype=torch.long)}

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        vals = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return " ".join(f"tok{int(v)}" for v in vals if int(v) != 0)

    @property
    def all_special_ids(self) -> List[int]:
        return [0, 2]


class _StreamingDummyGenLM(nn.Module):
    def __init__(self, d_model: int = 24) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model, vocab_size=32)
        self.model = nn.Module()
        self.model.embed = nn.Embedding(32, d_model)
        self.model.layers = nn.ModuleList([_Block(d_model) for _ in range(2)])
        self.lm_head = nn.Linear(d_model, 32)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        h = self.model.embed(input_ids)
        for blk in self.model.layers:
            h, _ = blk(h)
        return SimpleNamespace(logits=self.lm_head(h))

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, streamer: Any = None, **kwargs: Any) -> torch.Tensor:
        out = input_ids.clone()
        if streamer is not None:
            streamer.put(out)
        for step in range(max_new_tokens):
            _ = self.forward(out)
            nxt = torch.tensor([[10 + (step % 15)]], dtype=torch.long, device=out.device)
            if streamer is not None:
                streamer.put(nxt)
            out = torch.cat([out, nxt], dim=1)
        if streamer is not None:
            streamer.end()
        return out


@pytest.mark.skipif(TestClient is None, reason="fastapi/starlette not installed in standalone core")
def test_true_token_streaming_sse_bearer_auth_and_dockerfile(tmp_path: Path) -> None:
    enforce_precision_and_seed(20261117)
    gen_m = _StreamingDummyGenLM(d_model=24).eval()
    tok = _StreamingDummyTok()

    # Compile a tiny cartridge for this dummy LM
    p_in = torch.tensor([[1, 2, 3]], dtype=torch.long)
    n_in = torch.tensor([[1, 8, 9]], dtype=torch.long)
    conn = starbody.connect(
        gen_m,
        tokenizer=tok,
        target_pairs=[(p_in, n_in), (p_in, n_in), (p_in, n_in), (p_in, n_in)],
        canaries=[p_in, n_in],
        layer_fraction=1.0,
        model_name="StreamDummy",
    )
    cart_p = tmp_path / "stream_dummy.starbody"
    conn.compile(cart_p)

    runtime = starbody.StarbodyServingRuntime(gen_m, tokenizer=tok, model_name="StreamDummy", api_key="secret-token-42")
    runtime.load_cartridge("steer", cart_p)
    app = starbody.create_serving_app(runtime)

    with TestClient(app) as client:
        # /health remains public and reports auth_enabled + dtype
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_json = h_resp.json()
        assert h_json["auth_enabled"] is True
        assert h_json["dtype"] == "float32"

        # Unauthenticated requests to /v1/* and /metrics return 401
        assert client.get("/metrics").status_code == 401
        assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 401

        auth_hdr = {"Authorization": "Bearer secret-token-42"}
        assert client.get("/metrics", headers=auth_hdr).status_code == 200

        # True token-by-token SSE streaming on /v1/chat/completions
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=auth_hdr,
            json={
                "model": "StreamDummy:steer",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 5,
                "stream": True,
                "starbody": {"cartridge": "steer", "dose_s": 0.10, "guard": False},
            },
        ) as resp:
            assert resp.status_code == 200
            raw_sse = "".join(resp.iter_text())

        events = [
            json.loads(line[6:])
            for line in raw_sse.splitlines()
            if line.startswith("data: ") and not line.endswith("[DONE]")
        ]
        token_chunks = [e for e in events if e["choices"][0]["finish_reason"] is None]
        final_chunks = [e for e in events if e["choices"][0]["finish_reason"] == "stop"]
        assert len(token_chunks) >= 3
        assert len(final_chunks) == 1
        assert final_chunks[0]["starbody"]["ttft_ms"] is not None
        assert "data: [DONE]" in raw_sse
        assert len(gen_m.model.layers[0]._forward_hooks) == 0

    # Check CLI parser new flags & Dockerfile / .dockerignore invariants
    parser = starbody_cli.build_parser()
    parsed = parser.parse_args([
        "serve", "--model", "sandbox", "--dtype", "bfloat16",
        "--device-map", "auto", "--max-vram-mb", "16384",
        "--load-in-4bit", "--api-key", "k123",
    ])
    assert parsed.dtype == "bfloat16" and parsed.device_map == "auto" and parsed.max_vram_mb == 16384.0
    assert parsed.load_in_4bit is True and parsed.api_key == "k123"

    root_dir = Path(__file__).resolve().parent.parent
    df_text = (root_dir / "Dockerfile").read_text(encoding="utf-8")
    di_text = (root_dir / ".dockerignore").read_text(encoding="utf-8")
    assert "USER starbody" in df_text and "HEALTHCHECK" in df_text and "/health" in df_text
    assert "*.pem" in di_text and "*.starbody" in di_text


@pytest.mark.skipif(TestClient is None, reason="fastapi/starlette not installed in standalone core")
def test_real_smollm2_bf16_serving_and_true_token_streaming(tmp_path: Path) -> None:
    hf_cache = starbody.resolve_hf_hub_cache_dir() / "models--HuggingFaceTB--SmolLM2-135M"
    if not hf_cache.exists():
        pytest.skip("HuggingFaceTB/SmolLM2-135M not cached locally")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for bfloat16/float16 RTX 3050 VRAM comparison")

    bf16_supported = hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    srv_dtype = "bfloat16" if bf16_supported else "float16"

    gc.collect()
    torch.cuda.empty_cache()
    vram_before = float(torch.cuda.memory_allocated(0) / (1024 ** 2))
    torch.cuda.reset_peak_memory_stats(0)
    runtime: Any = None
    try:
        runtime = starbody.StarbodyServingRuntime(
            "HuggingFaceTB/SmolLM2-135M",
            local_files_only=True,
            dtype=srv_dtype,
        )
        assert runtime.runtime_dtype in ("bfloat16", "float16")
        vram_delta = float(torch.cuda.memory_allocated(0) / (1024 ** 2)) - vram_before
        assert vram_delta < 360.0, f"Expected reduced-precision model VRAM delta < 360 MB, got {vram_delta:.1f} MB"

        # Compile quick cartridge on the attached bf16 backbone directly (model_dtype="preserve")
        chat_canaries = [
            "User: What is 2 + 2?\nAssistant: 4, because",
            "User: What is the freezing point of water in Celsius?\nAssistant: Zero degrees",
            "User: Name the capital city of France.\nAssistant: Paris is",
            "User: What is the chemical symbol for oxygen?\nAssistant: The symbol is O",
        ]
        conn = starbody.connect(
            runtime.model,
            tokenizer=runtime.adapter.tokenizer,
            canaries=chat_canaries,
            model_dtype="preserve",
            model_name="HuggingFaceTB/SmolLM2-135M",
        )
        conn.calibrate()
        conn.sweep_ladder([0.0, 0.05, 0.10, 0.20])
        cart_p = tmp_path / "smollm2_bf16.starbody"
        conn.compile(cart_p)

        runtime.load_cartridge("bf16steer", cart_p)
        app = starbody.create_serving_app(runtime)
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "HuggingFaceTB/SmolLM2-135M:bf16steer",
                    "messages": [{"role": "user", "content": "Explain why 2 + 2 equals 4 briefly."}],
                    "max_tokens": 12,
                    "stream": True,
                },
            ) as resp:
                assert resp.status_code == 200
                sse_body = "".join(resp.iter_text())

        events = [
            json.loads(line[6:])
            for line in sse_body.splitlines()
            if line.startswith("data: ") and not line.endswith("[DONE]")
        ]
        token_chunks = [e for e in events if e["choices"][0]["finish_reason"] is None]
        final_chunk = [e for e in events if e["choices"][0]["finish_reason"] == "stop"][0]
        assert len(token_chunks) >= 2
        assert final_chunk["starbody"]["attenuation_count"] == 0
        assert final_chunk["starbody"]["ttft_ms"] > 0.0
        for layer in runtime.adapter.get_layers():
            assert len(layer._forward_hooks) == 0
    finally:
        runtime = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
