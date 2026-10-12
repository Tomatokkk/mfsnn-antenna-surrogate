"""Serializable coupled design domains; no CST, GUI, or PyTorch dependency."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping
import hashlib
import json

import numpy as np


@dataclass
class AffineDomain:
    names: list[str]
    physical_bounds: np.ndarray
    origin: np.ndarray
    matrix: np.ndarray
    latent_bounds: np.ndarray
    lhs: np.ndarray
    rhs: np.ndarray
    anchor: np.ndarray
    context: dict = field(default_factory=dict)

    def __post_init__(self):
        self.names = list(self.names)
        for key in ("physical_bounds", "origin", "matrix", "latent_bounds", "lhs", "rhs", "anchor"):
            setattr(self, key, np.asarray(getattr(self, key), dtype=float))
        n = len(self.names)
        if self.matrix.ndim != 2 or self.matrix.shape[0] != n or not n or len(set(self.names)) != n:
            raise ValueError("Invalid affine parameter names/mapping")
        d = self.matrix.shape[1]
        if not 1 <= d <= n or self.physical_bounds.shape != (n, 2) or self.origin.shape != (n,):
            raise ValueError("Invalid affine dimensions")
        if self.latent_bounds.shape != (d, 2) or self.lhs.ndim != 2 or self.lhs.shape[1] != d or self.rhs.shape != (len(self.lhs),) or self.anchor.shape != (d,):
            raise ValueError("Invalid affine constraints")
        if not all(np.isfinite(getattr(self, key)).all() for key in ("physical_bounds", "origin", "matrix", "latent_bounds", "lhs", "rhs", "anchor")):
            raise ValueError("Affine domain contains non-finite numbers")
        if np.any(np.diff(self.physical_bounds, axis=1) <= 0) or np.any(np.diff(self.latent_bounds, axis=1) <= 0):
            raise ValueError("Affine domain must have nonzero finite widths")
        self._scale = np.diff(self.physical_bounds, axis=1).ravel()
        normalized = self.matrix / self._scale[:, None]
        if np.linalg.matrix_rank(normalized) != d:
            raise ValueError("Affine mapping is rank deficient")
        self._inverse = np.linalg.pinv(normalized)
        if not self.contains_latent(self.anchor):
            raise ValueError("Affine sampler anchor is outside its polytope")

    @property
    def dimensions(self):
        return self.matrix.shape[1]

    def decode(self, latent):
        z = np.asarray(latent, dtype=float)
        if z.shape[-1] != self.dimensions or not np.isfinite(z).all():
            raise ValueError("Invalid reduced coordinates")
        return self.origin + z @ self.matrix.T

    def encode(self, physical, check=True):
        p = np.asarray(physical, dtype=float)
        if p.shape[-1] != len(self.names) or not np.isfinite(p).all():
            raise ValueError("Invalid physical coordinates")
        z = ((p-self.origin)/self._scale) @ self._inverse.T
        if check and not np.all(self.contains(p)):
            raise ValueError("参数组合不在已训练的耦合降维域内；独立上下界合法仍可能不合法")
        return z

    def contains_latent(self, latent, tolerance=2e-8):
        z = np.asarray(latent, dtype=float)
        return (np.isfinite(z).all(axis=-1) & np.all(z >= self.latent_bounds[:, 0]-tolerance, axis=-1)
                & np.all(z <= self.latent_bounds[:, 1]+tolerance, axis=-1)
                & np.all(z @ self.lhs.T <= self.rhs+tolerance, axis=-1))

    def contains(self, physical, tolerance=2e-7):
        p = np.asarray(physical, dtype=float)
        z = self.encode(p, check=False)
        residual = np.max(np.abs((p-self.decode(z))/self._scale), axis=-1)
        return (residual <= tolerance) & self.contains_latent(z) & np.all(
            (p >= self.physical_bounds[:, 0]-tolerance*self._scale)
            & (p <= self.physical_bounds[:, 1]+tolerance*self._scale), axis=-1)

    def parameter_dict(self, latent):
        return dict(zip(self.names, map(float, self.decode(latent))))

    def to_dict(self):
        result = {"schema_version": 1, "kind": "paper_affine", "names": self.names}
        result["context"] = self.context
        for key in ("physical_bounds", "origin", "matrix", "latent_bounds", "lhs", "rhs", "anchor"):
            result[key] = getattr(self, key).tolist()
        result["domain_id"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        return result

    @classmethod
    def from_dict(cls, value):
        if value.get("schema_version") != 1 or value.get("kind") != "paper_affine":
            raise ValueError("Unsupported coupled design-domain version")
        result = cls(**{key: value[key] for key in ("names", "physical_bounds", "origin", "matrix", "latent_bounds", "lhs", "rhs", "anchor")}, context=value.get("context", {}))
        if value.get("domain_id") and value["domain_id"] != result.to_dict()["domain_id"]:
            raise ValueError("Coupled domain checksum does not match its mapping")
        return result

    def restrict_physical_bounds(self, limits):
        low, high = self.physical_bounds[:, 0].copy(), self.physical_bounds[:, 1].copy()
        for i, name in enumerate(self.names):
            if name in limits:
                low[i] = max(low[i], float(limits[name][0]))
                high[i] = min(high[i], float(limits[name][1]))
        if np.any(low >= high):
            raise ValueError("Requested bounds have no overlap with the coupled domain")
        return np.vstack((self.lhs, self.matrix, -self.matrix)), np.r_[self.rhs, high-self.origin, self.origin-low]

    def sample(self, count, seed, validator=None, stop_event=None, extra_limits=None):
        """Hit-and-run in the polytope; nonlinear geometry is rejection-filtered.

        This is NOT independent LHS. It preserves the affine subspace exactly.
        Filtering/disconnected geometry does not imply uniform feasible sampling.
        """
        if int(count) < 1:
            raise ValueError("Sample count must be positive")
        rng = np.random.default_rng(seed)
        lhs, rhs = self.restrict_physical_bounds(extra_limits or {})
        lhs = np.vstack((lhs, np.eye(self.dimensions), -np.eye(self.dimensions)))
        rhs = np.r_[rhs, self.latent_bounds[:, 1], -self.latent_bounds[:, 0]]
        current = self.anchor.copy()
        if np.any(lhs @ current > rhs+2e-8):
            # The requested physical box can cut out the stored anchor while
            # leaving other valid designs. Find a warm start in the original
            # polytope; failure is a sampling limit, not an infeasibility proof.
            candidates, z_candidates = self.sample(1200, seed+7919, validator, stop_event)
            valid = np.all(z_candidates @ lhs.T <= rhs+2e-8, axis=1)
            if not valid.any():
                raise ValueError("当前缩小界限下未找到可行起点；请放宽范围，此结果不等于严格无解证明")
            current = z_candidates[np.flatnonzero(valid)[0]].copy()
        burn = max(30, 10*self.dimensions)
        accepted, coordinates = [], []
        limit = max(10000, int(count)*400)
        for step in range(limit+burn):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("降维域采样已停止")
            direction = rng.normal(size=self.dimensions)
            direction /= np.linalg.norm(direction)
            denominator = lhs @ direction
            slack = rhs-lhs @ current
            positive, negative = denominator > 1e-12, denominator < -1e-12
            upper = np.min(slack[positive]/denominator[positive]) if positive.any() else np.inf
            lower = np.max(slack[negative]/denominator[negative]) if negative.any() else -np.inf
            if not np.isfinite([lower, upper]).all() or upper-lower <= 1e-12:
                continue
            current = current + rng.uniform(lower, upper)*direction
            if step < burn or step % 2:
                continue
            p = self.decode(current)
            if not self.contains(p):
                continue
            if validator is not None and not validator(dict(zip(self.names, map(float, p)))):
                continue
            if coordinates and np.min(np.linalg.norm(np.asarray(coordinates)-current, axis=1)) < 1e-9:
                continue
            accepted.append(p.copy())
            coordinates.append(current.copy())
            if len(accepted) == int(count):
                return np.asarray(accepted), np.asarray(coordinates)
        raise ValueError("当前降维域中无法取得足够合法、不同的样本；请增加保留方向或调整范围")


def domain_from_config(config: Mapping):
    payload = config.get("model_domain")
    if not payload:
        return None
    result = AffineDomain.from_dict(payload)
    variables = config["antenna"]["variables"]
    if list(variables) != result.names:
        raise ValueError("耦合设计域的参数名单已变化，请重新计算降维域")
    limits = [variables[name]["bounds"] if isinstance(variables[name], Mapping) else variables[name] for name in result.names]
    if not np.allclose(limits, result.physical_bounds, rtol=0, atol=1e-9):
        raise ValueError("原始参数上下界已改变，旧耦合设计域已失效，请重新计算")
    if result.context:
        antenna = config["antenna"]
        for key in ("name", "physics_revision", "geometry", "fixed"):
            if result.context.get(key) != antenna.get(key):
                raise ValueError("几何、材料或固定尺寸已改变，旧FGSA/PCA设计域已失效")
    return result
