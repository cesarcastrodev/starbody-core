"""
Starbody Onboarding & `.starbody` Cartridge Architecture (SMP v3.2).

3-line developer quickstart:
    import starbody
    conn = starbody.connect(model)
    conn.compile("model.starbody")
"""

from __future__ import annotations

__version__ = "5.3.0"

from starbody.crypto import (
    ALG_SPECS,
    LEDGER_CHECKPOINT_CONTEXT,
    SIGNING_PROFILES,
    HybridKeypair,
    LoadedPublicKey,
    StarbodyCryptoBackendError,
    StarbodyIntegrityError,
    StarbodyKeyRevokedError,
    StarbodyKeypair,
    StarbodyPolicyError,
    StarbodySignatureError,
    StarbodyTrustStore,
    TrustedKeyEntry,
    compute_digests,
    compute_key_id,
    derive_public_key,
    generate_hybrid_keypair,
    generate_keypair,
    load_private_key,
    load_public_key,
    load_trust_store,
    probe_pqc_backend,
    save_private_key,
    save_public_key,
    sign_payload,
    strict_json_bytes,
    strict_json_loads,
    verify_payload,
)
from starbody.ledger import (
    StarbodyLedger,
    compute_entry_sha384,
    read_head_summary,
    seal_ledger_checkpoint,
    verify_ledger_checkpoint,
)

from starbody.adapters import (
    AgentProxyAdapter,
    BaseModelAdapter,
    HuggingFaceAdapter,
    is_quantized_or_dispatched,
)
from starbody.autopilot import (
    AutopilotConfig,
    attach_autopilot_calibration,
    trace_autopilot_generation,
)
from starbody.cudagraph import (
    CudaGraphSelectiveHookRunner,
    clamp_skew_spectral_angle,
    taylor_so_k_exp,
)
from starbody.assimilate import (
    AssimilationReport,
    assimilate,
)
from starbody.benchmarks import (
    DEFAULT_CORE_BENCHMARKS,
    benchmark_batched_serving_throughput,
    evaluate_core_benchmarks,
    import_external_benchmark_receipt,
    run_lm_eval_benchmark,
)
from starbody.sae import (
    LoadedSAE,
    calibrate_sae_latent_gate,
    encode_sae_latents,
    from_sae,
    load_sae_checkpoint,
)
from starbody.cartridge import (
    AttachedCartridgeHandle,
    GuardRuntimeState,
    StarbodyIntegrityError,
    VerifiedCartridge,
    apply_cartridge,
    build_normalized_guard_fn,
    cartridge_context,
    compile_cartridge,
    ensure_default_pqc_signing_key,
    ensure_default_signing_key,
    generate_ed25519_keypair,
    load_ed25519_private_key,
    load_ed25519_public_key,
    public_key_from_signing_key,
    verify_cartridge,
)
from starbody.compose import (
    ComposedCartridgeReport,
    compose,
    compose_cartridges,
)
from starbody.connect import (
    StarbodyConnection,
    connect,
    detect_default_vram_budget_mb,
    estimate_fp32_vram_mb,
    list_cached_hf_models,
    resolve_hf_hub_cache_dir,
    select_default_device,
)
from starbody.controllers import (
    AffineSteerKnob,
    BUILTIN_OPERATORS,
    BUILTIN_SHORTHANDS,
    CASTGate,
    ConceptErasureKnob,
    ControllerPipelineKnob,
    ControllerSpec,
    HomeostaticPIDGate,
    HouseholderReflectionKnob,
    PhaseSchedule,
    SphericalSlerpKnob,
    causal_prefix_unit_mean,
    fit_domain_sensor_vectors,
    list_registered_controllers,
    pade_so_k_exp,
    register_controller,
)
from starbody.migrate import (
    MigrationReport,
    migrate_cartridge,
)
from starbody.interventions import (
    AttachedController,
    GeodesicSOKKnob,
    InterventionKnob,
    LinearPatchKnob,
    LoRAAlphaKnob,
    QuantizationStepKnob,
)
from starbody.registry import (
    StarbodyRegistry,
    diff_cartridges,
    inspect_cartridge,
)
from starbody.serve import (
    StarbodyServingRuntime,
    create_serving_app,
)

try:
    from starbody_sdk import (
        StarbodyBifurcationWarning,
        certify,
        extract_tangent_basis_auto,
    )
except ImportError:  # pragma: no cover
    StarbodyBifurcationWarning = None  # type: ignore[assignment,misc]
    certify = None  # type: ignore[assignment]
    extract_tangent_basis_auto = None  # type: ignore[assignment]

__all__ = [
    "AffineSteerKnob",
    "AgentProxyAdapter",
    "AssimilationReport",
    "AttachedCartridgeHandle",
    "AttachedController",
    "BUILTIN_OPERATORS",
    "BUILTIN_SHORTHANDS",
    "BaseModelAdapter",
    "CASTGate",
    "ComposedCartridgeReport",
    "ConceptErasureKnob",
    "ControllerPipelineKnob",
    "ControllerSpec",
    "DEFAULT_CORE_BENCHMARKS",
    "GeodesicSOKKnob",
    "GuardRuntimeState",
    "HomeostaticPIDGate",
    "HouseholderReflectionKnob",
    "HuggingFaceAdapter",
    "InterventionKnob",
    "LinearPatchKnob",
    "LoadedSAE",
    "LoRAAlphaKnob",
    "MigrationReport",
    "PhaseSchedule",
    "QuantizationStepKnob",
    "SphericalSlerpKnob",
    "StarbodyBifurcationWarning",
    "StarbodyConnection",
    "StarbodyCryptoBackendError",
    "StarbodyIntegrityError",
    "StarbodyKeyRevokedError",
    "StarbodyKeypair",
    "StarbodyLedger",
    "StarbodyPolicyError",
    "StarbodyRegistry",
    "StarbodyServingRuntime",
    "StarbodySignatureError",
    "StarbodyTrustStore",
    "TrustedKeyEntry",
    "ALG_SPECS",
    "HybridKeypair",
    "LEDGER_CHECKPOINT_CONTEXT",
    "LoadedPublicKey",
    "SIGNING_PROFILES",
    "VerifiedCartridge",
    "apply_cartridge",
    "assimilate",
    "benchmark_batched_serving_throughput",
    "build_normalized_guard_fn",
    "calibrate_sae_latent_gate",
    "cartridge_context",
    "causal_prefix_unit_mean",
    "certify",
    "compile_cartridge",
    "compose",
    "compose_cartridges",
    "compute_digests",
    "compute_entry_sha384",
    "compute_key_id",
    "connect",
    "create_serving_app",
    "derive_public_key",
    "detect_default_vram_budget_mb",
    "diff_cartridges",
    "encode_sae_latents",
    "ensure_default_pqc_signing_key",
    "ensure_default_signing_key",
    "estimate_fp32_vram_mb",
    "evaluate_core_benchmarks",
    "extract_tangent_basis_auto",
    "fit_domain_sensor_vectors",
    "from_sae",
    "generate_ed25519_keypair",
    "generate_hybrid_keypair",
    "generate_keypair",
    "import_external_benchmark_receipt",
    "inspect_cartridge",
    "is_quantized_or_dispatched",
    "list_cached_hf_models",
    "list_registered_controllers",
    "load_ed25519_private_key",
    "load_ed25519_public_key",
    "load_private_key",
    "load_public_key",
    "load_sae_checkpoint",
    "load_trust_store",
    "migrate_cartridge",
    "pade_so_k_exp",
    "probe_pqc_backend",
    "public_key_from_signing_key",
    "read_head_summary",
    "register_controller",
    "resolve_hf_hub_cache_dir",
    "run_lm_eval_benchmark",
    "save_private_key",
    "save_public_key",
    "seal_ledger_checkpoint",
    "select_default_device",
    "sign_payload",
    "strict_json_bytes",
    "strict_json_loads",
    "taylor_so_k_exp",
    "trace_autopilot_generation",
    "verify_cartridge",
    "verify_ledger_checkpoint",
    "verify_payload",
    "AutopilotConfig",
    "CudaGraphSelectiveHookRunner",
    "attach_autopilot_calibration",
    "clamp_skew_spectral_angle",
]
