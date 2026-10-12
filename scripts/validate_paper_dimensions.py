"""Dimension-support diagnostics for FGSA/PCA; analytic functions, NOT CST.

All physical variables are mixed into five joint response directions. The
estimated retained dimension is measured, not prescribed as five or as the
paper's antenna result. A threshold=1 diagnostic also exercises full-dimensional
PCA and sampling, to detect any hidden cap on the number of joint coordinates.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mfsnn.sampling import latin_hypercube_sampling
from sensitivity.fgsa import analyze_fgsa
from sensitivity.performance_domain import confine_domain
from shared.affine_domain import AffineDomain


def analytic_fixture(dimensions):
    """Return heterogeneous bounds and a dense, nonlinear vector response."""
    if dimensions < 5:
        raise ValueError("This diagnostic fixture needs at least five variables")
    bounds = {f"p{j+1}": (float(j), float(j)+1+j % 4)
              for j in range(dimensions)}
    limits = np.asarray(list(bounds.values()))
    basis, _ = np.linalg.qr(np.random.default_rng(743+dimensions).normal(
        size=(dimensions, 5)))
    frequency = np.linspace(3.1, 10.6, 41)

    def response(physical):
        unit = (np.asarray(physical)-limits[:, 0])/np.diff(limits, axis=1).ravel()
        z = (unit-.5) @ basis
        return (-18+4*z[:, 0, None]**2
                + 2*z[:, 1, None]*np.sin(frequency)
                + 1.5*z[:, 2, None]*np.cos(frequency)
                + z[:, 3, None]*np.sin(2*frequency)
                + .8*z[:, 4, None]*np.cos(2*frequency))

    return bounds, response


def check_case(dimensions, seed, threshold=.9):
    bounds, response = analytic_fixture(dimensions)
    started = time.perf_counter()
    designs = latin_hypercube_sampling(50, bounds, seed)[list(bounds)].to_numpy()
    first = analyze_fgsa(designs, response(designs), bounds, threshold=threshold)
    reduced = first.space()
    prescreen, _ = reduced.sample(50, seed+1000)
    second = confine_domain(reduced, prescreen, response(prescreen).max(axis=1),
                            target=-16.)
    fresh, latent = second.space.sample(120, seed+2000)
    selected = prescreen[second.samples.selected]
    clone = AffineDomain.from_dict(second.space.to_dict())
    restored = clone.decode(clone.encode(fresh))
    no_target = confine_domain(reduced, prescreen, np.full(50, -5.), target=-10.)
    lo, hi = first.bounds[:, 0], first.bounds[:, 1]
    previous_ratio = (float(first.spectrum.spectral_ratio.iloc[first.retained-2])
                      if first.retained > 1 else 0.)
    checks = {
        "full_parameter_basis": first.basis.shape == (dimensions, dimensions),
        "all_physical_parameters_preserved": (
            second.space.names == list(bounds)
            and fresh.shape == (120, dimensions)
            and second.space.matrix.shape == (dimensions, first.retained)
            and np.all(np.linalg.norm(second.space.matrix, axis=1) > 1e-10)),
        "all_selected_points_retained": bool(second.space.contains(selected).all()),
        "fresh_points_in_reduced_domain": bool(reduced.contains(fresh).all()),
        "fresh_points_in_constrained_domain": bool(second.space.contains(fresh).all()),
        "original_physical_bounds_respected": bool(
            ((fresh >= lo-1e-8) & (fresh <= hi+1e-8)).all()),
        "inverse_mapping_ok": bool(np.allclose(restored, fresh, rtol=0, atol=1e-10)),
        "serialized_coordinates_unchanged": bool(
            np.allclose(clone.encode(fresh), latent, rtol=0, atol=1e-10)),
        "no_target_keeps_reduced_domain": no_target.space.to_dict() == reduced.to_dict(),
        "spectral_selection_is_minimal": (
            float(first.spectrum.spectral_ratio.iloc[first.retained-1]) >= threshold-1e-12
            and previous_ratio < threshold-1e-12),
    }
    return {
        "original_dimensions": dimensions, "seed": seed, "threshold": threshold,
        "fgsa_samples": 50, "prescreen_samples": 50,
        "retained_dimensions": first.retained,
        "pca_applied": second.report["confinement_applied"],
        "pca_fallback": second.report.get("fallback_reason"),
        "selected_samples": int(second.samples.selected.sum()),
        "inverse_max_absolute_error": float(np.max(abs(restored-fresh))),
        "elapsed_seconds": time.perf_counter()-started,
        **checks, "all_invariants_passed": bool(all(checks.values())),
    }


def run(output, dimensions=(9, 15), repeats=20):
    if repeats < 1:
        raise ValueError("Repeat count must be positive")
    records = [check_case(n, seed) for n in dimensions for seed in range(repeats)]
    # Keep ALL directions via the actual threshold rule, not a test-only mapping.
    # These cases exercise PCA/sampling in >3 intrinsic dimensions as well.
    records.extend(check_case(n, 4, threshold=1.) for n in dimensions)
    table = pd.DataFrame(records)
    summary = []
    for n in dimensions:
        automatic = table[(table.original_dimensions == n) & (table.threshold == .9)]
        full = table[(table.original_dimensions == n) & (table.threshold == 1.)]
        summary.append({
            "original_dimensions": n, "automatic_runs": len(automatic),
            "retained_dimension_counts": {
                str(int(k)): int(v) for k, v in automatic.retained_dimensions.value_counts().sort_index().items()},
            "pca_successful_runs": int(automatic.pca_applied.sum()),
            "automatic_invariants_passed": int(automatic.all_invariants_passed.sum()),
            "maximum_inverse_error": float(automatic.inverse_max_absolute_error.max()),
            "full_dimension_diagnostic_retained": int(full.retained_dimensions.iloc[0]),
            "full_dimension_diagnostic_passed": bool(
                full.all_invariants_passed.all() and full.pca_applied.all()
                and (full.retained_dimensions == n).all()),
        })
    report = {
        "scope": "Analytic coupled-response dimension-support diagnostics; NOT CST, NOT paper antenna replication",
        "fixture_joint_directions": 5,
        "note": "The fixture has five known response directions; nearest-neighbor FGSA need not recover exactly five from 50 samples. Invariant success is not sensitivity-accuracy evidence.",
        "runs": len(table), "invariants_passed": int(table.all_invariants_passed.sum()),
        "summaries": summary, "global_optimum_guaranteed": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output/"dimension_results.csv", index=False)
    (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT/"outputs/paper_dimension_validation_20261010")
    parser.add_argument("--dimensions", nargs="+", type=int, default=[9, 15])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    result = run(args.output, args.dimensions, args.repeats)
    complete = result["invariants_passed"] == result["runs"]
    complete &= all(item["full_dimension_diagnostic_passed"] for item in result["summaries"])
    raise SystemExit(0 if complete else 1)
