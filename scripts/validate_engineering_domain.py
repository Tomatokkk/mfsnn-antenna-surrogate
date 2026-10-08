"""Reproducible engineering bounds, saturation and adverse-case validation."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mfsnn.sampling import latin_hypercube_sampling
from sensitivity.benchmarks import validate_benchmarks
from sensitivity.engineering_domain import EngineeringDomain, assess_diminishing_returns, s11_power_floor_assessment
from sensitivity.range_search import bound_optimum_ranges
from scripts.validate_range_search import validate as validate_conditional


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/engineering_domain_validation")
    parser.add_argument("--cst-pilot", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in range(20):
        initial = {"x": (0., .3)}
        policy = {"engineering_domain": {"schema_version": 1, "hard_bounds": {"x": [0., 1.]},
                                         "bound_reasons": {"x": "Analytical fixture: physical budget [0,1]"}}}
        domain = EngineeringDomain.from_config(initial, policy)
        evaluations = latin_hypercube_sampling(24, domain.hard_bounds, seed)
        evaluations["objective"] = (evaluations.x - .82) ** 2
        bounded = bound_optimum_ranges(evaluations, domain.hard_bounds, 1.64, tolerance=.001, partition_budget=256)
        ranges = bounded.ranges.iloc[0]
        records.append({"case": "optimum_outside_initial_range", "seed": seed,
                        "initial_contains_optimum": False, "range_contains_optimum": bool(ranges.recommended_lower <= .82 <= ranges.recommended_upper),
                        "best_x": float(evaluations.loc[evaluations.objective.idxmin(), "x"]),
                        "best_regret": float(evaluations.objective.min()),
                        "range_lower": ranges.recommended_lower, "range_upper": ranges.recommended_upper,
                        "claim": "conditional K bound over explicitly allowed larger domain"})
    expanded = pd.DataFrame(records)
    expanded.to_csv(output / "outside_initial_repeats.csv", index=False)
    positions = np.arange(0., 51., 4.)
    power = np.exp(-.2 * positions)
    accepted = [float(x) for x, r in zip(positions, power) if s11_power_floor_assessment(10*np.log10(r), error_bound_db=0.)["stop_supported"]]
    boundary = accepted[0]
    saturation = {
        "physical_power_profile": "exp(-0.2*length)", "hard_upper": 50., "power_tolerance": .001,
        "first_verified_power_boundary": boundary, "remaining_improvement_to_zero": float(np.exp(-.2*boundary)),
        "finite_domain_exact_optimum": 50., "exact_optimum_excluded_by_practical_cap": boundary < 50.,
        "scope": "epsilon-engineering design, not exact-optimum enclosure",
    }
    tail = assess_diminishing_returns(positions[:12], power[:12], 50., .001,
                                     convex_decreasing_tail_basis="Analytically convex nonincreasing exp(-0.2 L)")
    delayed_x = np.array([5., 10., 15., 20.])
    delayed_y = .2 - 1e-6 * delayed_x - .15*np.exp(-(delayed_x-45.)**2)
    delayed = assess_diminishing_returns(delayed_x, delayed_y, 50., .001)
    slow_y = np.exp(-.0001*delayed_x)
    slow = assess_diminishing_returns(delayed_x, slow_y, 50., .001)
    slow["power_floor"] = s11_power_floor_assessment(10*np.log10(slow_y[-1]), error_bound_db=0.)
    benchmarks = validate_benchmarks()
    benchmarks.to_csv(output / "analytical_antenna_screening.csv", index=False)
    conditional = validate_conditional(output / "conditional_ranges")
    report = {
        "evidence_type": "analytical and deterministic fixture; not CST unless cst_pilot is separately attached",
        "outside_initial": {"runs": len(expanded), "optima_retained": int(expanded.range_contains_optimum.sum()),
                            "mean_best_regret": float(expanded.best_regret.mean()), "max_best_regret": float(expanded.best_regret.max()),
                            "mean_range_width": float((expanded.range_upper-expanded.range_lower).mean())},
        "saturation": saturation, "convex_finite_tail": tail,
        "delayed_resonance_counterexample": delayed, "slow_non_saturating_counterexample": slow,
        "conditional_range_repeats": conditional, "antenna_scaling_benchmarks": benchmarks.to_dict("records"),
    }
    if args.cst_pilot:
        pilot = json.loads((args.cst_pilot / "pilot_report.json").read_text(encoding="utf-8"))
        curves = []
        for directory in args.cst_pilot.iterdir():
            if not (directory / "s11.csv").exists():
                continue
            frame = pd.read_csv(directory / "s11.csv")
            job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
            frame["s11_db"] = 20*np.log10(np.maximum(np.hypot(frame.ReS11, frame.ImS11), 1e-15))
            frame["g"], frame["fidelity"] = job["design"]["g"], job["fidelity"]
            curves.append(frame[["frequency", "g", "fidelity", "s11_db"]])
        data = pd.concat(curves, ignore_index=True)
        data.to_csv(output / "actual_cst_curves.csv", index=False)
        cases = pd.DataFrame([{key: value for key, value in case.items() if key != "design"} for case in pilot["cases"]])
        cases.to_csv(output / "actual_cst_metrics.csv", index=False)
        pairs = cases.pivot(index="g", columns="fidelity", values="worst_s11_db").dropna()
        report["actual_cst"] = {"source": str(args.cst_pilot), "runs": len(cases), "pairs": len(pairs),
                               "objective_lf_hf_rmse_db": float(np.sqrt(np.mean((pairs.hf-pairs.lf)**2))),
                               "cases": cases.to_dict("records"), "training_approved": False,
                               "unknown_hf_error_bound": True,
                               "power_floor": s11_power_floor_assessment(float(cases.loc[cases.fidelity == "hf", "worst_s11_db"].min()))}
        fig, ax = plt.subplots(figsize=(9, 5))
        for (gap, fidelity), curve in data.groupby(["g", "fidelity"]):
            ax.plot(curve.frequency, curve.s11_db, "--" if fidelity == "lf" else "-", label=f"{fidelity.upper()}, gap={gap:g} mm")
        ax.axhline(-10, color="black", linestyle=":", label="-10 dB target")
        ax.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", xlim=(3.1, 10.6), title="Actual CST pilot; mesh convergence NOT certified")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / "actual_cst_comparison.png", dpi=170)
        plt.close(fig)
    x = np.linspace(0, 50, 401)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].semilogy(x, np.exp(-.2*x), label="Reflected fraction exp(-0.2 L)")
    axes[0].axhline(.001, color="black", linestyle="--", label="0.1% incident-power tolerance")
    axes[0].axvline(boundary, color="#1261a0", label=f"Practical boundary {boundary:g}")
    axes[0].set(xlabel="Engineering size coordinate", ylabel="Reflected power fraction", title="Near-ideal is not exact global optimality")
    axes[1].plot(x, .2-1e-6*x-.15*np.exp(-(x-45)**2), label="Delayed improvement")
    axes[1].scatter(delayed_x, delayed_y, color="red", label="Observed small gains")
    axes[1].axvline(20, color="red", linestyle="--", label="Unsafe empirical cutoff")
    axes[1].set(xlabel="Engineering size coordinate", ylabel="Objective", title="A sampled plateau cannot exclude a later basin")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "engineering_stopping_rules.png", dpi=170)
    plt.close(fig)
    (output / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, indent=2, default=float))
    ok = expanded.range_contains_optimum.all() and not delayed["auto_cut_allowed"] and not slow["auto_cut_allowed"] and benchmarks.passed.all()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
