import json
import math

import pytest
import torch
from fastapi.testclient import TestClient

from starbody import (
    DirectionalPotency,
    MorphopotencyField,
    MorphospaceAtlas,
    MorphospaceNode,
    StarbodyTemporalOS,
    TemporalOSConfig,
    StarbodyServingRuntime,
    create_serving_app,
    measure_morphopotency,
    UndefinedDirection,
    sign_morphospace_atlas,
    verify_morphospace_atlas,
)


def atlas_fixture():
    atlas = MorphospaceAtlas(atlas_id="test", backbone_id="mini", curator_id="test")
    for n, v in zip(("stem", "prior", "unseen"), torch.eye(3)):
        atlas.add_node(
            MorphospaceNode(
                node_id=n,
                basin_id=n,
                phenotype_vector=v,
                relative_impedance=1.0,
                per_layer_relative_impedance={2: 1.0},
                bottleneck_layer_idx=2,
                passive_horizon_risk=0.0,
                viable=True,
                regime="COHERENT_ELASTIC",
                max_exit_diff=0.0,
            )
        )
    return atlas


def field_fixture(atlas):
    x = DirectionalPotency(0.5, 1.0, 0.0, 0.1, 16, 8)
    y = DirectionalPotency(0.5, 1.0, 0.5, 0.1, 16, 8)
    return MorphopotencyField(
        atlas,
        {("stem", "T"): x, ("prior", "T"): y, ("stem", "S"): y},
        method="clora",
        budget_steps=32,
        calibration_id="cal",
    )


def test_direction_geometry_invariance_and_uncertainty():
    target = torch.tensor([[1.0, 0.0]] * 4)
    guard = torch.tensor([[-1.0, 0.0], [0.0, 1.0]])
    scores = torch.tensor([0.0, 1.0, 0.0, 1.0])
    s = measure_morphopotency(target, guard, scores)
    assert (s.plasticity, s.agreement, s.conflict, s.score) == (0.5, 1.0, 0.5, 0.25)
    assert s.uncertainty == pytest.approx(math.sqrt(1 / 12))
    assert s == measure_morphopotency(target * 3, guard.flip(0) * 2, scores.flip(0))
    assert measure_morphopotency(target, -guard, scores).score == 0.5
    with pytest.raises(UndefinedDirection):
        measure_morphopotency(torch.tensor([[-1.0, 0.0], [1.0, 0.0]]), guard, scores[:2])
    with pytest.raises(UndefinedDirection):
        measure_morphopotency(target, torch.zeros_like(guard), scores)
    with pytest.raises(ValueError):
        measure_morphopotency(target, guard, scores + float("nan"))
    with pytest.raises(ValueError):
        DirectionalPotency(0.3, 0.0, float("nan"), None, 16, 8)


def test_field_geometry_change_staleness_and_serialization():
    atlas = atlas_fixture()
    field = field_fixture(atlas)
    encoded = json.loads(json.dumps(field.to_dict()))
    assert MorphopotencyField.from_dict(atlas, encoded).to_dict() == encoded
    assert field.read(atlas, "unseen")["reserve"] is None
    d = field.compare(atlas, "stem", "prior")
    assert set(d["directions"]) == {"T"}
    assert d["reserve_delta"] == -0.25
    assert field.compare(atlas, "stem", "unseen")["reserve_delta"] is None
    midpoint = torch.tensor([1.0, 1.0, 0.0])
    result = field.interpolate(atlas, midpoint, "T", radius_rad=1.0)
    assert result["score"] == pytest.approx(0.375)
    assert result["local_spread"] > 0.1
    assert field.interpolate(atlas, midpoint, "T", radius_rad=0.3) is None
    assert field.interpolate(atlas, midpoint, "missing", radius_rad=1.0) is None
    assert field.interpolate(atlas, torch.eye(3)[0], "T", radius_rad=2.0)["score"] == 0.5
    with pytest.raises(ValueError):
        field.interpolate(atlas, midpoint, "T", radius_rad=float("nan"))
    encoded["samples"].append(encoded["samples"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        MorphopotencyField.from_dict(atlas, encoded)
    atlas.nodes["stem"].metadata["revision"] = 2
    with pytest.raises(ValueError, match="Stale"):
        field.read(atlas, "stem")
    with pytest.raises(ValueError, match="stale"):
        MorphopotencyField.from_dict(atlas, field.to_dict())


def test_proprioception_binds_current_node_and_preserves_sentinel():
    tos = StarbodyTemporalOS(TemporalOSConfig())
    try:
        atlas = sign_morphospace_atlas(atlas_fixture(), tos.signing_key)
        original = atlas.to_dict()
        field = field_fixture(atlas)
        node = ["stem"]
        state = lambda: (atlas, node[0])
        assert not tos.proprioception_enabled
        with pytest.raises(ValueError):
            tos.register_proprioception(judgment_stack=object(), lineage_id="unit", morphopotency_field=field)
        tos.register_morphopotency(field, state)
        assert tos.proprioception_enabled and not tos.reflex_enabled
        assert tos.summary()["morphopotency"]["node_id"] == "stem"
        node[0] = "prior"
        signals = {a: torch.eye(16, dtype=torch.float64)[0] for a in tos.config.agent_ids}
        tos.register_sentinel_probe("retention", lambda: 0.20)
        turn = tos.step_turn(signals, subject_id="ab", run_sentinel_probes=not tos.reflex_enabled)
        assert turn["decision"].immediate_halt and turn["brief_verified"]
        assert turn["morphopotency"]["directions"]["T"]["score"] == 0.25
        assert atlas.to_dict() == original
        verify_morphospace_atlas(atlas, tos.public_key)
        tos.register_proprioception(
            judgment_stack=object(),
            lineage_id="unit",
            morphopotency_field=field,
            morphospace_state_provider=state,
        )
        assert tos.reflex_enabled
        node[0] = "not-in-atlas"
        assert tos.sense_morphopotency() == {"status": "stale_or_unknown"}
        tos.register_morphopotency(field, lambda: 1 / 0)
        assert tos.sense_morphopotency() == {"status": "unavailable"}
        tos.clear_morphopotency()
        assert tos.sense_morphopotency() == {"status": "disabled"}
    finally:
        tos.close()


def test_read_only_api_rejects_mismatched_runtime_atlas():
    from experiments.study_x_blind_cliff_forecast.study_x_common import TinyStudyXLM

    atlas = atlas_fixture()
    tos = StarbodyTemporalOS(TemporalOSConfig())
    tos.register_morphopotency(field_fixture(atlas), lambda: (atlas, "stem"))
    rt = StarbodyServingRuntime(TinyStudyXLM().eval(), model_name="mini", temporal_os=tos)
    rt.register_morphospace_atlas(atlas)
    try:
        with TestClient(create_serving_app(rt)) as client:
            url = "/v1/starbody/morphospace"
            assert client.get(url).json()["morphopotency"]["status"] == "measured"
            other = atlas_fixture()
            other.nodes["prior"].metadata["new"] = True
            rt.register_morphospace_atlas(other)
            assert client.get(url).json()["morphopotency"] == {"status": "stale_or_unknown"}
    finally:
        rt.close()
