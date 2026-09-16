"""Repeated mathematical and fake-EM validation for design-domain discovery.

The report distinguishes analytical ground-truth tests from the nonlinear
multi-fidelity FakeSimulator test.  It does not label either as CST evidence.
Run from the repository root:

    python scripts/validate_domain_discovery.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mfsnn.sampling import latin_hypercube_sampling
from mfsnn.simulators import FakeSimulator
from sensitivity.domain_discovery import DomainDiscoverySettings, run_adaptive_discovery


OUTPUT = ROOT / "outputs" / "domain_discovery_validation"


ANALYTIC_CASES = (
    {
        "name": "anisotropic_convex",
        "bounds": {name: (0.0, 1.0) for name in ("x", "y", "z", "q")},
        "objective": lambda p: (p["x"] - 0.22) ** 2
        + 0.8 * (p["y"] - 0.72) ** 2
        + 0.002 * (p["z"] - 0.50) ** 2
        + 0.001 * (p["q"] - 0.50) ** 2,
        "expected": ("x", "y"),
        "optimum": {"x": 0.22, "y": 0.72},
        "global_objective": 0.0,
        "regret_limit": 0.012,
    },
    {
        "name": "rotated_interaction_valley",
        "bounds": {name: (0.0, 1.0) for name in ("x", "y", "z")},
        "objective": lambda p: (p["x"] + p["y"] - 1.15) ** 2
        + 0.4 * (p["x"] - p["y"] + 0.10) ** 2
        + 0.001 * (p["z"] - 0.4) ** 2,
        "expected": ("x", "y"),
        "optimum": {"x": 0.525, "y": 0.625},
        "global_objective": 0.0,
        "regret_limit": 0.012,
    },
    {
        "name": "two_disconnected_basins",
        "bounds": {name: (0.0, 1.0) for name in ("x", "y", "z")},
        "objective": lambda p: min(
            (p["x"] - 0.20) ** 2 + 0.8 * (p["y"] - 0.75) ** 2,
            0.025 + 0.7 * (p["x"] - 0.80) ** 2 + (p["y"] - 0.25) ** 2,
        )
        + 0.001 * (p["z"] - 0.5) ** 2,
        "expected": ("x", "y"),
        "optimum": {"x": 0.20, "y": 0.75},
        "global_objective": 0.0,
        "regret_limit": 0.015,
    },
)


def _analytic_validation() -> list[dict]:
    records = []
    for case in ANALYTIC_CASES:
        for seed in (3, 11, 29, 47, 71):
            settings = DomainDiscoverySettings(
                initial_samples=max(30, 9 * len(case["bounds"])),
                adaptive_rounds=2,
                challenges_per_round=6,
                hf_validation_samples=0,
                candidate_pool_size=2200,
                ensemble_size=10,
                random_seed=seed,
            )
            result, evaluations, _ = run_adaptive_discovery(
                case["objective"], case["bounds"], settings
            )
            selected = set(
                result.parameter_assessment.loc[
                    result.parameter_assessment["selected"], "parameter"
                ]
            )
            ranges = result.recommended_ranges.set_index("parameter")
            covered = all(
                float(ranges.loc[name, "recommended_lower"])
                <= float(value)
                <= float(ranges.loc[name, "recommended_upper"])
                for name, value in case["optimum"].items()
            )
            regret = float(evaluations["objective"].min() - case["global_objective"])
            records.append(
                {
                    "evidence_type": "analytical_ground_truth",
                    "benchmark": case["name"],
                    "seed": seed,
                    "expected_sensitive": ",".join(case["expected"]),
                    "selected_sensitive": ",".join(
                        result.parameter_assessment.loc[
                            result.parameter_assessment["selected"], "parameter"
                        ]
                    ),
                    "sensitive_recall": len(set(case["expected"]).intersection(selected))
                    / len(case["expected"]),
                    "known_optimum_covered": bool(covered),
                    "best_observed_objective": float(evaluations["objective"].min()),
                    "reference_objective": float(case["global_objective"]),
                    "objective_regret": regret,
                    "regret_limit": float(case["regret_limit"]),
                    "performance_equivalent": bool(regret <= case["regret_limit"]),
                    "certificate_level": result.certificate["level"],
                    "certificate_score": result.certificate["score"],
                    "cv_rmse": result.cross_validation_rmse,
                }
            )
    return records


def _fake_objective(simulator, frequency, parameters, fidelity):
    function = (
        simulator.simulate_high_fidelity
        if fidelity == "hf"
        else simulator.simulate_low_fidelity
    )
    real, imaginary = function({**parameters, "frequency": frequency})
    s11_db = 20.0 * np.log10(np.maximum(np.hypot(real, imaginary), 1e-12))
    return float(np.mean(np.maximum(s11_db + 10.0, 0.0) ** 2))


def _search_fake_hf(simulator, frequency, bounds, samples, seed):
    designs = latin_hypercube_sampling(samples, bounds, seed)
    best_value = float("inf")
    best_parameters = None
    for _, row in designs.iterrows():
        parameters = {name: float(row[name]) for name in bounds}
        value = _fake_objective(simulator, frequency, parameters, "hf")
        if value < best_value:
            best_value, best_parameters = value, parameters
    return best_value, best_parameters


def _fake_multifidelity_validation() -> list[dict]:
    simulator = FakeSimulator()
    frequency = np.linspace(2.0, 6.0, 81)
    bounds = {"Rx": (5.0, 15.5), "Ry": (5.0, 15.5), "Gx": (6.0, 11.0), "Gy": (6.0, 11.0)}
    reference, reference_parameters = _search_fake_hf(
        simulator, frequency, bounds, 16000, 2026
    )
    records = []
    for seed in (3, 17, 41):
        settings = DomainDiscoverySettings(
            initial_samples=48,
            adaptive_rounds=2,
            challenges_per_round=6,
            hf_validation_samples=0,
            candidate_pool_size=3200,
            ensemble_size=12,
            random_seed=seed,
        )
        lf_evaluator = lambda p: _fake_objective(simulator, frequency, p, "lf")
        result, evaluations, _ = run_adaptive_discovery(lf_evaluator, bounds, settings)
        ranges = result.recommended_ranges.set_index("parameter")
        restricted = {}
        for name in bounds:
            row = ranges.loc[name]
            if bool(row["selected"]):
                restricted[name] = (
                    float(row["recommended_lower"]),
                    float(row["recommended_upper"]),
                )
            else:
                center = float(row["best_observed_value"])
                tiny = 1e-8 * (bounds[name][1] - bounds[name][0])
                restricted[name] = (center - tiny, center + tiny)
        restricted_best, restricted_parameters = _search_fake_hf(
            simulator, frequency, restricted, 6000, seed + 1000
        )
        # ``reference`` is a finite full-domain LHS search, not an exact
        # analytical optimum.  A restricted search can occasionally find a
        # slightly better point, in which case reported regret is zero.
        regret = max(0.0, float(restricted_best - reference))
        tolerance = max(0.75, 0.03 * abs(reference))
        records.append(
            {
                "evidence_type": "nonlinear_multifidelity_fake_em",
                "benchmark": "correlated_LF_HF_CPW",
                "seed": seed,
                "expected_sensitive": "not_assumed",
                "selected_sensitive": ",".join(
                    result.parameter_assessment.loc[
                        result.parameter_assessment["selected"], "parameter"
                    ]
                ),
                "sensitive_recall": np.nan,
                "known_optimum_covered": np.nan,
                "best_observed_objective": float(evaluations["objective"].min()),
                "reference_objective": reference,
                "objective_regret": regret,
                "regret_limit": tolerance,
                "performance_equivalent": bool(regret <= tolerance),
                "certificate_level": result.certificate["level"],
                "certificate_score": result.certificate["score"],
                "cv_rmse": result.cross_validation_rmse,
                "reference_parameters": json.dumps(reference_parameters, sort_keys=True),
                "restricted_hf_parameters": json.dumps(restricted_parameters, sort_keys=True),
            }
        )
    return records


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(_analytic_validation() + _fake_multifidelity_validation())
    report.to_csv(OUTPUT / "repeated_validation.csv", index=False)
    summary = {
        "runs": int(len(report)),
        "analytical_runs": int((report["evidence_type"] == "analytical_ground_truth").sum()),
        "fake_multifidelity_runs": int((report["evidence_type"] == "nonlinear_multifidelity_fake_em").sum()),
        "sensitive_recall_mean": float(report["sensitive_recall"].dropna().mean()),
        "known_optimum_coverage_rate": float(
            report["known_optimum_covered"].dropna().astype(float).mean()
        ),
        "performance_equivalent_rate": float(report["performance_equivalent"].mean()),
        "all_passed": bool(
            (report["sensitive_recall"].dropna() >= 1.0).all()
            and report["known_optimum_covered"].dropna().astype(bool).all()
            and report["performance_equivalent"].all()
        ),
        "scope": (
            "Analytical ground truth and deterministic nonlinear LF/HF fake-EM evidence. "
            "Real CST evidence must be produced by the GUI workflow for each antenna recipe."
        ),
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    grouped = report.groupby("benchmark", sort=False)["objective_regret"].agg(["mean", "max"])
    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(grouped))
    axis.bar(x, grouped["mean"], color="#1261a0", label="Mean regret")
    axis.scatter(x, grouped["max"], color="#d1495b", zorder=3, label="Worst run")
    axis.set_xticks(x, grouped.index, rotation=15, ha="right")
    axis.set_ylabel("Objective regret (lower is better)")
    axis.set_title("Repeated design-domain discovery validation")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(OUTPUT / "validation_regret.png", dpi=180)
    plt.close(figure)

    print(report.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
