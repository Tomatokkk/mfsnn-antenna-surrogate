"""Engineering bounds and auditable stopping rules, separate from global search.

Small observed secants alone never justify removing unobserved antenna designs.
The mathematical tail bound needs a genuinely convex, nonincreasing profile;
the S11 power-floor bound needs an explicit bound on HF objective error.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class EngineeringDomain:
    initial_bounds: dict
    hard_bounds: dict
    reasons: dict
    reflected_power_tolerance: float = 0.001
    hf_error_bound_db: Optional[float] = None
    error_bound_basis: str = ""
    geometric_caps: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, initial_bounds: Mapping[str, Sequence[float]], config: Mapping):
        policy = config.get("engineering_domain", {})
        if policy and int(policy.get("schema_version", 0)) != 1:
            raise ValueError("engineering_domain.schema_version 必须为 1")
        supplied = policy.get("hard_bounds", {})
        if set(supplied) - set(initial_bounds):
            raise ValueError("工程边界只能设置已参与第一步的候选参数；新增参数应先参与筛选")
        initial, hard = {}, {}
        reasons = dict(policy.get("bound_reasons", {}))
        for name, limits in initial_bounds.items():
            start = np.asarray(limits, dtype=float)
            cap = np.asarray(supplied.get(name, limits), dtype=float)
            if start.shape != (2,) or cap.shape != (2,) or not np.isfinite(np.r_[start, cap]).all():
                raise ValueError(f"{name} 必须有两个有限工程边界，不能使用无穷大")
            if start[0] >= start[1] or cap[0] >= cap[1] or cap[0] > start[0] or cap[1] < start[1]:
                raise ValueError(f"{name} 的工程硬范围必须包含初始筛选范围")
            initial[name], hard[name] = tuple(map(float, start)), tuple(map(float, cap))
            if not np.array_equal(start, cap) and not str(reasons.get(name, "")).strip():
                raise ValueError(f"扩大 {name} 之前必须记录工程依据 bound_reasons")
            reasons.setdefault(name, "用户提供的有限初始范围作为工程硬范围；未自动外推")
        tolerance = float(policy.get("reflected_power_tolerance", 0.001))
        eta = policy.get("hf_error_bound_db")
        basis = str(policy.get("error_bound_basis", ""))
        if not np.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("允许的剩余反射功率比例必须在 (0,1) 内")
        if eta is not None:
            eta = float(eta)
            if not np.isfinite(eta) or eta < 0 or not basis.strip():
                raise ValueError("HF 误差上界必须非负有限，并记录独立依据 error_bound_basis；未知时省略")
        return cls(initial, hard, reasons, tolerance, eta, basis)

    @property
    def expanded(self):
        return any(self.hard_bounds[name][0] < limits[0] or self.hard_bounds[name][1] > limits[1]
                   for name, limits in self.initial_bounds.items())

    def apply_cpw_envelope(self, config, baseline):
        """Sound interval projection of the CURRENT half-axis CPW recipe.

        Only remove provably infeasible portions, never a merely poor design.
        Coupled inequalities are still checked for every individual sample.
        """
        antenna = config.get("antenna", {})
        ellipse = next((op for op in antenna.get("geometry", {}).get("operations", [])
                        if op.get("name") == "radiator" and op.get("op") == "ellipse"), {})
        if antenna.get("name") != "paper_2024_antenna1_wideband_monopole" or (
            ellipse.get("diameter_x") != "2*Rx" or ellipse.get("diameter_y") != "2*Ry"
        ):
            return self
        from shared.config import parameter_catalog
        fixed = {**{name: float(spec["value"]) for name, spec in parameter_catalog(config).items()},
                 **antenna.get("fixed", {}), **baseline}
        def extreme(name, index):
            return float(self.hard_bounds[name][index]) if name in self.hard_bounds else float(fixed[name])
        w, length = extreme("board_width", 1), extreme("board_length", 1)
        rx, ry, gx, gy, h, feed, gap = [extreme(name, 0) for name in ("Rx", "Ry", "Gx", "Gy", "H1", "w0", "g")]
        caps = {"Rx": w/2, "Ry": (length-gy-h-gap)/2,
                "Gx": w/2-feed/2-gap, "Gy": length-h-gap-2*ry,
                "H1": length-gy-gap-2*ry, "w0": w-2*gap-2*gx,
                "g": min(w/2-feed/2-gx, length-gy-h-2*ry), "w1": extreme("Gx", 1)}
        bounds, reasons, applied = dict(self.hard_bounds), dict(self.reasons), {}
        for name, upper in caps.items():
            if name in bounds and upper < bounds[name][1]:
                if upper <= bounds[name][0]:
                    raise ValueError(f"{name} 的工程范围与基板包络不相容，没有非零可行区间")
                bounds[name] = (bounds[name][0], float(upper))
                reasons[name] += "; 上界由当前半轴配方与基板包络线性不等式投影得到"
                applied[name] = float(upper)
        return replace(self, hard_bounds=bounds, reasons=reasons, geometric_caps=applied)

    def to_dict(self):
        return {
            "initial_bounds": self.initial_bounds, "hard_bounds": self.hard_bounds,
            "bound_reasons": self.reasons, "expanded_before_exploration": self.expanded,
            "reflected_power_tolerance": self.reflected_power_tolerance,
            "hf_error_bound_db": self.hf_error_bound_db, "error_bound_basis": self.error_bound_basis,
            "geometric_caps": self.geometric_caps,
            "scope": "finite engineering design domain, not an unconstrained global optimum",
        }


def s11_power_floor_assessment(worst_s11_db: float, tolerance: float = .001,
                             error_bound_db: Optional[float] = None) -> dict:
    """Bound remaining absolute reflected-power improvement by R >= 0.

    max_f |S11|^2 = 10^(max_f S11_dB/10), so minimizers are unchanged.
    If |measured worst - true worst| <= eta, R_true <= 10^((y+eta)/10).
    The conclusion concerns the evaluated frequency grid unless eta includes
    the error between that grid and the continuous band maximum.
    """
    value, tolerance = float(worst_s11_db), float(tolerance)
    if not np.isfinite([value, tolerance]).all() or not 0 < tolerance < 1:
        raise ValueError("Invalid S11 or power tolerance")
    if value > 0:
        return {"status": "nonpassive_or_invalid_measurement", "stop_supported": False,
                "conditional_power_regret_bound": None, "observed_reflected_fraction": None}
    eta = None if error_bound_db is None else float(error_bound_db)
    if eta is not None and (not np.isfinite(eta) or eta < 0):
        raise ValueError("HF objective error bound must be finite and nonnegative")
    observed = float(10. ** (value / 10.))
    upper = None if eta is None else min(1., float(10. ** (min(0., value + eta) / 10.)))
    supported = upper is not None and upper <= tolerance
    return {
        "status": "conditional_near_ideal_power" if supported else (
            "error_bound_unknown" if eta is None else "further_improvement_not_excluded"),
        "stop_supported": bool(supported),
        "observed_reflected_fraction": observed,
        "conditional_power_regret_bound": upper,
        "tolerance": tolerance,
        "required_worst_db_including_margin": float(10. * np.log10(tolerance)),
        "hf_error_bound_db": eta,
        "scope": "absolute incident-power fraction, not S11 dB regret, efficiency or gain",
    }


def assess_diminishing_returns(positions, objectives, hard_upper: float,
                              improvement_tolerance: float, error_bound: float = 0.,
                              convex_decreasing_tail_basis: str = "", window: int = 3) -> dict:
    """Suggest a finite cap; never certify a sampled plateau without assumptions.

    For a convex nonincreasing scalar profile phi, -phi'(u) is no larger than
    the preceding interval's benefit secant. With |measurement error|<=eta,
    remaining benefit to H is <= ((y_prev-y_u+2eta)/delta_x)*(H-u).
    This is only a 1-D/profile result, not a full multidimensional enclosure.
    """
    x, y = np.asarray(positions, dtype=float), np.asarray(objectives, dtype=float)
    h, eps, eta = map(float, (hard_upper, improvement_tolerance, error_bound))
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2 or not np.isfinite(np.r_[x, y, h, eps, eta]).all():
        raise ValueError("Finite increasing positions and matching objectives are required")
    if not np.all(np.diff(x) > 0) or h < x[-1] or eps < 0 or eta < 0 or window < 1:
        raise ValueError("Invalid ordering, hard boundary or tolerances")
    benefits = y[:-1] - y[1:]
    slope_upper = (benefits + 2 * eta) / np.diff(x)
    observed_plateau = len(benefits) >= window and bool(np.all(np.abs(benefits[-window:]) + 2 * eta <= eps))
    tail_bound = None
    # No assumed trend: a later resonance can invalidate every previous secant.
    if convex_decreasing_tail_basis:
        if np.any(benefits + 2 * eta < -1e-12):
            raise ValueError("Observations contradict the assumed nonincreasing profile")
        slope_lower = (benefits - 2 * eta) / np.diff(x)
        for i in range(len(benefits)):
            if np.any(slope_lower[i + 1:] > slope_upper[i] + 1e-12):
                raise ValueError("Observations contradict decreasing marginal benefit")
        tail_bound = max(0., float(slope_upper[-1])) * max(0., h - float(x[-1]))
    allowed = tail_bound is not None and tail_bound <= eps
    return {
        "candidate_boundary": float(x[-1]), "hard_upper": h,
        "observed_plateau": observed_plateau, "auto_cut_allowed": bool(allowed),
        "remaining_improvement_bound": tail_bound,
        "status": "conditional_tail_bound" if allowed else (
            "hard_boundary_reached" if h == x[-1] else "empirical_plateau_only" if observed_plateau else "keep_exploring"),
        "basis": convex_decreasing_tail_basis or None,
        "scope": "single scalar profile; not a multidimensional optimum enclosure",
    }
