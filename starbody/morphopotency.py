"""Directional adaptability at a phenotype under a fixed intervention budget.

A field is a separate, advisory measurement of an exact atlas revision. Its
values are dimensionless first-order proxies, never probabilities or authority
to traverse an edge. Fitting is offline. Reading a field needs no model access.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Tuple

import torch

from starbody.morphospace import MorphospaceAtlas, compute_geodesic_angle

MORPHOPOTENCY_SCHEMA = "starbody.morphopotency.v1"


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Expected a non-empty, trimmed identifier")
    return value


@dataclass(frozen=True)
class DirectionalPotency:
    """One local measurement. Uncertainty is the delete-one SE of the score."""

    headroom: float
    agreement: float
    conflict: float
    uncertainty: Optional[float]
    target_count: int
    guard_count: int

    def __post_init__(self):
        for value, lower in ((self.headroom, 0), (self.agreement, -1), (self.conflict, 0)):
            if type(value) not in (int, float) or not lower <= value <= 1:
                raise ValueError("Invalid directional measurement")
        if self.uncertainty is not None and (
            type(self.uncertainty) not in (int, float)
            or not math.isfinite(self.uncertainty)
            or self.uncertainty < 0
        ):
            raise ValueError("Invalid uncertainty")
        if (
            type(self.target_count) is not int
            or type(self.guard_count) is not int
            or self.target_count < 2
            or self.guard_count < 1
        ):
            raise ValueError("Insufficient probe support")

    @property
    def plasticity(self) -> float:
        return self.headroom * (1 + self.agreement) / 2

    @property
    def score(self) -> float:
        return self.plasticity * (1 - self.conflict)

    def to_dict(self):
        return dict(asdict(self), plasticity=self.plasticity, score=self.score)


class UndefinedDirection(ValueError):
    """The probe has insufficient directional information to make a forecast."""


def measure_morphopotency(
    target_gradients: torch.Tensor, guard_gradients: torch.Tensor, target_scores: torch.Tensor
) -> DirectionalPotency:
    """Rows are preferred-minus-rejected and correct-minus-foil gradients.

    Each target row must have a matching frozen score. Guards are independent
    of the target examples. Compute jackknife replicates on small Gram matrices
    so no model forwards or large gradient copies are needed for resampling.
    """
    t, g, scores = (
        v.detach().to(device="cpu", dtype=torch.float64)
        for v in (target_gradients, guard_gradients, target_scores)
    )
    if (
        t.ndim != 2
        or g.ndim != 2
        or t.shape[1] != g.shape[1]
        or len(t) < 2
        or not len(g)
        or scores.shape != (len(t),)
    ):
        raise ValueError("Invalid target, guard or score shape")
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Target scores must be in [0, 1]")
    rows = torch.cat((t, g))
    norms = rows.norm(dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 1e-10).any():
        raise UndefinedDirection("Nonfinite or zero gradient")
    unit = rows / norms
    gram = unit @ unit[: len(t)].T

    def estimate(i, j):
        inner = gram[i][:, i]
        sums = inner.sum(1)
        total = sums.sum()
        others = total - 2 * sums + inner.diagonal()
        if total <= 1e-12 or (others <= 1e-12).any():
            raise UndefinedDirection("Target directions cancel")
        agreement = ((sums - inner.diagonal()) / others.sqrt()).mean().clamp(-1, 1)
        guard_cos = gram[len(t) + j][:, i].sum(1) / total.sqrt()
        conflict = (-guard_cos).clamp(0, 1).mean()
        return DirectionalPotency(
            float(1 - scores[i].mean()), float(agreement), float(conflict), None, len(i), len(j)
        )

    ti, gi = torch.arange(len(t)), torch.arange(len(g))
    result = estimate(ti, gi)
    if len(t) < 3 or len(g) < 2:
        return result

    def variance(values):
        n = len(values)
        mean = sum(values) / n
        return (n - 1) / n * sum((v - mean) ** 2 for v in values)

    try:
        var_t = variance([estimate(ti[ti != k], gi).score for k in ti])
        var_g = variance([estimate(ti, gi[gi != k]).score for k in gi])
    except UndefinedDirection:
        # A singular replicate cannot be reported as zero uncertainty.
        return result
    return DirectionalPotency(
        result.headroom, result.agreement, result.conflict, math.sqrt(var_t + var_g), len(t), len(g)
    )


class MorphopotencyField:
    """A sparse field indexed by atlas node and named developmental direction."""

    def __init__(
        self,
        atlas: MorphospaceAtlas,
        samples: Mapping[Tuple[str, str], DirectionalPotency],
        *,
        method: str,
        budget_steps: int,
        calibration_id: str,
    ):
        if type(budget_steps) is not int or budget_steps < 1:
            raise ValueError("Expected a positive step budget")
        self.method = _name(method)
        self.calibration_id = _name(calibration_id)
        self.budget_steps = budget_steps
        self.atlas_sha384 = atlas.atlas_sha384()
        self._samples = {}
        for key, sample in samples.items():
            if not isinstance(key, tuple) or len(key) != 2 or not isinstance(sample, DirectionalPotency):
                raise ValueError("Expected (node, direction) and DirectionalPotency")
            node, direction = map(_name, key)
            if node not in atlas.nodes:
                raise KeyError(node)
            self._samples[node, direction] = sample

    def _context(self):
        return dict(
            schema=MORPHOPOTENCY_SCHEMA,
            atlas_sha384=self.atlas_sha384,
            method=self.method,
            budget_steps=self.budget_steps,
            calibration_id=self.calibration_id,
        )

    def to_dict(self):
        return dict(
            self._context(),
            samples=[
                dict(node_id=n, direction=d, **asdict(s)) for (n, d), s in sorted(self._samples.items())
            ],
        )

    @classmethod
    def from_dict(cls, atlas: MorphospaceAtlas, doc: Mapping[str, Any]) -> "MorphopotencyField":
        if doc["schema"] != MORPHOPOTENCY_SCHEMA or doc["atlas_sha384"] != atlas.atlas_sha384():
            raise ValueError("Wrong field schema or stale atlas")
        samples = {}
        for row in doc["samples"]:
            fields = dict(row)
            key = (fields.pop("node_id"), fields.pop("direction"))
            if key in samples:
                raise ValueError("Duplicate field sample")
            samples[key] = DirectionalPotency(**fields)
        return cls(
            atlas,
            samples,
            method=doc["method"],
            budget_steps=doc["budget_steps"],
            calibration_id=doc["calibration_id"],
        )

    def read(self, atlas: MorphospaceAtlas, node_id: str) -> dict:
        """Return only directly measured directions. Missing data implies abstention."""
        if atlas.atlas_sha384() != self.atlas_sha384:
            raise ValueError("Stale morphopotency field")
        if node_id not in atlas.nodes:
            raise KeyError(node_id)
        readings = {d: s.to_dict() for (n, d), s in sorted(self._samples.items()) if n == node_id}
        return dict(
            self._context(),
            node_id=node_id,
            status="measured" if readings else "unmeasured",
            directions=readings,
            reserve=(sum(r["score"] for r in readings.values()) / len(readings) if readings else None),
        )

    def compare(self, atlas: MorphospaceAtlas, source: str, target: str) -> dict:
        """Estimate developmental interference using only shared directions."""
        a = self.read(atlas, source)["directions"]
        b = self.read(atlas, target)["directions"]
        changes = {
            d: {k: b[d][k] - a[d][k] for k in ("headroom", "plasticity", "conflict", "score")}
            for d in sorted(a.keys() & b.keys())
        }
        return dict(
            source=source,
            target=target,
            directions=changes,
            reserve_delta=(sum(row["score"] for row in changes.values()) / len(changes) if changes else None),
        )

    def interpolate(
        self, atlas: MorphospaceAtlas, point: torch.Tensor, direction: str, *, radius_rad: float
    ) -> Optional[dict]:
        """Opt-in spherical interpolation. Keep estimates separate from direct observations."""
        if atlas.atlas_sha384() != self.atlas_sha384:
            raise ValueError("Stale morphopotency field")
        if not 0 < radius_rad <= math.pi:
            raise ValueError("Expected a geodesic radius in (0, pi]")
        _name(direction)
        nearby = []
        for (node, d), s in sorted(self._samples.items()):
            if d != direction:
                continue
            distance = compute_geodesic_angle(point, atlas.nodes[node].phenotype_vector)
            if distance < radius_rad:
                nearby.append((node, distance, s))
        if not nearby:
            return None
        # A coincident point dominates. Distinct states can share a coordinate.
        support = [item for item in nearby if item[1] < 1e-7] or nearby
        weights = [1.0 if a < 1e-7 else ((radius_rad - a) / a) ** 2 for _, a, _ in support]
        norm = sum(weights)

        def mean(fn):
            return sum(w * fn(s) for w, (_, _, s) in zip(weights, support)) / norm

        score = mean(lambda s: s.score)
        # Within-sample uncertainty plus local disagreement. No extrapolation error model.
        spread = (
            None
            if any(s.uncertainty is None for _, _, s in support)
            else math.sqrt(mean(lambda s: s.uncertainty**2 + (s.score - score) ** 2))
        )
        return dict(
            status="interpolated",
            direction=direction,
            score=score,
            plasticity=mean(lambda s: s.plasticity),
            conflict=mean(lambda s: s.conflict),
            local_spread=spread,
            support=[n for n, _, _ in support],
        )
