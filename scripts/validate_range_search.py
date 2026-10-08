"""Repeat conditional range tests; explicitly NOT an antenna/CST validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensitivity.range_search import bound_optimum_ranges


def validate(output: Path) -> dict:
    cases = [
        ("convex_1d", lambda z: (z[:, 0] - .73) ** 2, [.73], 2.),
        ("anisotropic_2d", lambda z: (z[:, 0] - .2) ** 2 + .8 * (z[:, 1] - .8) ** 2, [.2, .8], 2.1),
        ("disconnected_basins", lambda z: np.minimum((z[:, 0] - .15) ** 2 + (z[:, 1] - .75) ** 2,
                                                     .04 + (z[:, 0] - .85) ** 2 + (z[:, 1] - .25) ** 2), [.15, .75], 2.5),
        ("boundary_and_weak_dimension", lambda z: (z[:, 0] - 1.) ** 2 + .002 * (z[:, 1] - .125) ** 2,
         [1., .125], 2.01),
        ("bounded_observation_error", lambda z: (z[:, 0] - .6) ** 2, [.6], 1.2),
    ]
    records = []
    for name, objective, optimum, k in cases:
        for seed in range(10):
            rng = np.random.default_rng(seed)
            dimensions = len(optimum)
            z = rng.uniform(size=(32, dimensions))
            columns = [f"x{i}" for i in range(dimensions)]
            observations = pd.DataFrame(z, columns=columns)
            eta = .03 if name == "bounded_observation_error" else 0.
            observations["objective"] = objective(z) + rng.uniform(-eta, eta, len(z))
            result = bound_optimum_ranges(observations, {key: (0., 1.) for key in columns},
                                         k, error_bound=eta, tolerance=.01, partition_budget=256)
            ranges = result.ranges.set_index("parameter")
            covered = all(ranges.loc[key, "recommended_lower"] <= value <= ranges.loc[key, "recommended_upper"]
                          for key, value in zip(columns, optimum))
            widths = ranges["recommended_upper"] - ranges["recommended_lower"]
            records.append({
                "case": name, "seed": seed, "dimensions": dimensions, "K": k, "eta": eta,
                "optimum_all_coordinates_retained": bool(covered),
                "retained_box_projection_volume_fraction": float(widths.prod()),
                "all_original_ranges_retained": bool(np.allclose(widths, 1.)),
                "retained_cells": result.certificate["retained_cells"],
                "gap_bound": result.certificate["optimality_gap_bound"],
                "epsilon_optimal": result.certificate["epsilon_optimal_under_assumptions"],
            })
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(output / "repeat_results.csv", index=False)
    grouped = frame.groupby("case").agg(
        runs=("seed", "size"), covered=("optimum_all_coordinates_retained", "sum"),
        mean_retained_volume=("retained_box_projection_volume_fraction", "mean"),
        full_domain_runs=("all_original_ranges_retained", "sum"),
        epsilon_optimal_runs=("epsilon_optimal", "sum"),
    ).reset_index()
    grouped.to_csv(output / "summary.csv", index=False)
    report = {
        "validation_type": "analytic functions with independently bounded gradients; not CST",
        "runs": len(frame), "optima_retained": int(frame.optimum_all_coordinates_retained.sum()),
        "conditional_assumptions": "Supplied valid normalized-coordinate global K and absolute observation error bound eta",
        "coverage_probability_claim": None,
        "full_domain_retained_runs": int(frame.all_original_ranges_retained.sum()),
        "epsilon_optimal_runs": int(frame.epsilon_optimal.sum()),
        "cases": grouped.to_dict("records"),
        "warning": "Retaining the optimum is not equivalent to finding it; wide intervals and nonzero gaps are reported explicitly.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/range_search_validation")
    args = parser.parse_args()
    report = validate(args.output)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["optima_retained"] == report["runs"] else 1)
