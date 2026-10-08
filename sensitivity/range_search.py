"""Continuous-domain bounds, conditional on a *valid* global Lipschitz bound.

Coordinates are normalized to [0, 1]^d. For a box B and observations y_i
with absolute error at most eta, the true objective satisfies

    min_B f >= max_i (y_i - eta - K * max_{x in B} ||x - x_i||).

This is not an estimate of K from samples. The caller must supply and justify
K and eta. Without them, finite black-box observations cannot certify that an
unobserved narrow optimum does not exist. No GUI or CST dependencies here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def partition_unit_domain(dimensions: int, cells: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic bisection covering the entire cube, including boundaries."""
    if dimensions < 1 or cells < 1:
        raise ValueError("Dimension and partition budget must be positive")
    boxes = [(np.zeros(dimensions), np.ones(dimensions))]
    while len(boxes) < cells:
        index = int(np.argmax([np.prod(hi - lo) for lo, hi in boxes]))
        lo, hi = boxes.pop(index)
        axis = int(np.argmax(hi - lo))
        midpoint = (lo[axis] + hi[axis]) / 2.0
        left_hi, right_lo = hi.copy(), lo.copy()
        left_hi[axis] = right_lo[axis] = midpoint
        boxes.extend(((lo.copy(), left_hi), (right_lo, hi.copy())))
    return np.asarray([lo for lo, _ in boxes]), np.asarray([hi for _, hi in boxes])


@dataclass
class LipschitzRangeResult:
    ranges: pd.DataFrame
    cells: pd.DataFrame
    certificate: dict


def bound_optimum_ranges(
    evaluations: pd.DataFrame,
    bounds: Mapping[str, Sequence[float]],
    lipschitz_constant: float,
    error_bound: float = 0.0,
    tolerance: float = 0.5,
    partition_budget: int = 128,
) -> LipschitzRangeResult:
    """Enclose global minimizers; all guarantees are conditional on assumptions.

    Bounds concern the supplied ORIGINAL domain, not designs outside it.
    For constrained geometry, covering infeasible parts only weakens the bound;
    a box is never removed merely because its center is infeasible.
    """
    names = list(bounds)
    limits = np.asarray([bounds[name] for name in names], dtype=float)
    if limits.shape != (len(names), 2) or not len(names):
        raise ValueError("Invalid parameter bounds")
    if not np.isfinite(limits).all() or np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("Parameter bounds must be finite and increasing")
    k, eta, eps = map(float, (lipschitz_constant, error_bound, tolerance))
    if not np.isfinite([k, eta, eps]).all() or k <= 0 or eta < 0 or eps < 0:
        raise ValueError("K must be positive; error bound and tolerance nonnegative")
    if evaluations.empty:
        raise ValueError("At least one HF observation is required")
    x = evaluations[names].to_numpy(dtype=float)
    y = evaluations["objective"].to_numpy(dtype=float)
    z = (x - limits[:, 0]) / (limits[:, 1] - limits[:, 0])
    if not np.isfinite(z).all() or not np.isfinite(y).all() or np.any((z < 0) | (z > 1)):
        raise ValueError("Observations must be finite and within original bounds")
    # Observed consistency is necessary, never sufficient to validate global K.
    distance = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    if np.any(np.abs(y[:, None] - y[None, :]) > k * distance + 2 * eta + 1e-10):
        raise ValueError("Observed HF values contradict the supplied K/error bound")
    lo, hi = partition_unit_domain(len(names), int(partition_budget))
    farthest = np.maximum(np.abs(lo[:, None, :] - z), np.abs(hi[:, None, :] - z))
    lower_bound = np.max(y - eta - k * np.linalg.norm(farthest, axis=2), axis=1)
    upper_bound = float(np.min(y + eta))
    kept = lower_bound <= upper_bound + eps + 1e-10
    if not kept.any():
        raise ValueError("No retained boxes: supplied assumptions are inconsistent")
    rows = []
    for axis, name in enumerate(names):
        span = limits[axis, 1] - limits[axis, 0]
        rows.append({
            "parameter": name,
            "recommended_lower": float(limits[axis, 0] + np.min(lo[kept, axis]) * span),
            "recommended_upper": float(limits[axis, 0] + np.max(hi[kept, axis]) * span),
        })
    frame = pd.DataFrame({"cell_id": np.arange(len(lo)), "lower_bound": lower_bound, "retained": kept})
    for axis, name in enumerate(names):
        frame[f"{name}_lower_unit"] = lo[:, axis]
        frame[f"{name}_upper_unit"] = hi[:, axis]
    gap = max(0.0, upper_bound - float(lower_bound.min()))
    return LipschitzRangeResult(pd.DataFrame(rows), frame, {
        "claim_type": "conditional_lipschitz_bound",
        "conditional_optimum_enclosure": True,
        "global_optimum_certified": False,
        "epsilon_optimal_under_assumptions": bool(gap <= eps + 1e-10),
        "optimality_gap_bound": gap,
        "incumbent_upper_bound": upper_bound,
        "global_lower_bound": float(lower_bound.min()),
        "lipschitz_constant": k,
        "simulation_error_bound": eta,
        "optimality_tolerance": eps,
        "retained_cells": int(kept.sum()),
        "partition_cells": len(lo),
        "assumptions": "Valid global K in normalized coordinates and absolute HF error <= eta; not verified by finite samples.",
    })


def finalize_range_evidence(result, bounds, hf_evaluations, campaign_complete: bool) -> None:
    """Safety gate between provisional LF ranges and ranges offered for training.

    Modifies the existing discovery result, not CST data. Weak LF/HF evidence
    falls back to the original domain. Empirical narrowing is never a proof.
    """
    settings = result.settings
    report = result.certificate
    report["campaign_complete"] = bool(campaign_complete)
    report["training_ready"] = bool(campaign_complete)
    empirical = bool(
        campaign_complete and report.get("hf_validated")
        and report.get("cv_rmse_to_objective_span", 1.0) <= 0.20
        and report.get("outside_domain_excluded")
        and not report.get("original_boundary_risk")
    )
    conditional = None
    if settings.lipschitz_constant is not None and not hf_evaluations.empty:
        try:
            conditional = bound_optimum_ranges(
                hf_evaluations, bounds, settings.lipschitz_constant,
                settings.simulation_error_bound, settings.optimality_tolerance,
                settings.partition_budget,
            )
        except ValueError as error:
            report["lipschitz_assumption_error"] = str(error)
            empirical = False
    ranges = result.recommended_ranges.set_index("parameter").copy()
    if conditional is not None:
        certified = conditional.ranges.set_index("parameter")
        for name in bounds:
            ranges.loc[name, ["recommended_lower", "recommended_upper"]] = certified.loc[
                name, ["recommended_lower", "recommended_upper"]
            ].to_numpy()
        result.partition_cells = conditional.cells
        report.update(conditional.certificate)
        report["range_status"] = "条件性保留最优解：仅在全域 K 和 HF 误差上界成立时"
    elif not empirical:
        for name, (lower, upper) in bounds.items():
            ranges.loc[name, ["recommended_lower", "recommended_upper"]] = [lower, upper]
        report["claim_type"] = "original_domain_retained"
        report["range_status"] = "证据不足，保留原范围" if campaign_complete else "任务未完成，保留原范围"
    else:
        report["claim_type"] = "hf_supported_empirical_range"
        report["range_status"] = "HF 支持的经验候选范围；未证明包含全局最优解"
    # Never lose the best actual HF witnesses when using empirical intervals.
    if not hf_evaluations.empty:
        best_hf = hf_evaluations.loc[hf_evaluations["objective"].idxmin()].copy()
        report["best_hf_objective"] = float(best_hf["objective"])
        if conditional is None:
            promising = hf_evaluations.loc[
                hf_evaluations["objective"] <= float(best_hf["objective"]) + result.objective_tolerance
            ]
            for name in bounds:
                ranges.loc[name, "recommended_lower"] = min(
                    float(ranges.loc[name, "recommended_lower"]), float(promising[name].min())
                )
                ranges.loc[name, "recommended_upper"] = max(
                    float(ranges.loc[name, "recommended_upper"]), float(promising[name].max())
                )
        result.best_observed = best_hf
        for name in bounds:
            ranges.loc[name, "best_observed_value"] = float(best_hf[name])
    for name, (lower, upper) in bounds.items():
        ranges.loc[name, "range_fraction"] = (
            float(ranges.loc[name, "recommended_upper"]) - float(ranges.loc[name, "recommended_lower"])
        ) / (upper - lower)
        ranges.loc[name, "training_selected"] = True
    result.recommended_ranges = ranges.reset_index()
    assessment = result.parameter_assessment.set_index("parameter").copy()
    for column in ("recommended_lower", "recommended_upper", "range_fraction", "best_observed_value", "training_selected"):
        assessment[column] = ranges[column]
    result.parameter_assessment = assessment.reset_index()
