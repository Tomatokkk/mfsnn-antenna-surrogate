"""Repeated mathematical validation of the two paper stages; NOT CST evidence."""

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
from sensitivity.fgsa import analyze_fgsa
from sensitivity.performance_domain import confine_domain
from shared.affine_domain import AffineDomain


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    bounds = {"a": (0., 1.), "b": (0., 1.), "c": (0., 1.)}
    w = np.array([.6, .7, .3])
    frequency = np.linspace(3.1, 10.6, 41)
    records = []
    example = None
    for seed in range(20):
        x = latin_hypercube_sampling(50, bounds, seed)[list(bounds)].to_numpy()
        response = -16+10*((x @ w)-.8)[:, None]**2+.1*np.sin(frequency)
        first = analyze_fgsa(x, response, bounds)
        reduced = first.space()
        points, _ = reduced.sample(50, seed+1000)
        scores = (-16+10*((points @ w)-.8)[:, None]**2+.1*np.sin(frequency)).max(axis=1)
        second = confine_domain(reduced, points, scores, target=-15.)
        fresh, _ = second.space.sample(120, seed+2000)
        selected = points[second.samples.selected]
        retained = bool(second.space.contains(selected).all())
        constraints_ok = bool(reduced.contains(fresh).all())
        encoding_ok = bool(np.allclose(second.space.decode(second.space.encode(fresh)), fresh))
        poor = confine_domain(reduced, points, np.full(50, -5.), target=-10.)
        records.append({"seed": seed, "original_dimensions": 3, "retained_dimensions": first.retained,
                        "largest_direction_alignment": float(abs(first.basis[:, 0] @ (w/np.linalg.norm(w)))),
                        "target_passed_samples": int(second.samples.target_passed.sum()),
                        "pca_applied": second.report["confinement_applied"],
                        "all_selected_points_retained": retained,
                        "fresh_points_in_original_reduced_domain": constraints_ok,
                        "inverse_mapping_ok": encoding_ok,
                        "no_target_keeps_reduced_domain": poor.space.to_dict() == reduced.to_dict()})
        if seed == 0:
            example = (first, points, second, fresh)
    table = pd.DataFrame(records)
    table.to_csv(output/"repeated_results.csv", index=False)
    report = {"scope": "Analytic coupled response, 50 FGSA + 50 prescreen samples per seed; not CST",
              "runs": len(table), "invariants_passed": int((table.all_selected_points_retained & table.fresh_points_in_original_reduced_domain & table.inverse_mapping_ok & table.no_target_keeps_reduced_domain).sum()),
              "dimension_counts": {str(key): int(value) for key, value in table.retained_dimensions.value_counts().items()},
              "direction_alignment_mean": float(table.largest_direction_alignment.mean()),
              "direction_alignment_minimum": float(table.largest_direction_alignment.min()),
              "pca_successful_runs": int(table.pca_applied.sum()),
              "global_optimum_guaranteed": False,
              "warning": "Selected-sample enclosure and valid coordinate mapping do not prove preservation of every unseen optimum."}
    (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    first, points, second, fresh = example
    (output/"example_model_domain.json").write_text(json.dumps(second.space.to_dict(), indent=2), encoding="utf-8")
    first.loadings.to_csv(output/"example_loadings.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(first.spectrum.direction, first.spectrum.spectral_ratio, "o-")
    axes[0].axhline(.9, color="black", linestyle="--", label="Cmin=0.9")
    axes[0].set(xlabel="Number of joint directions", ylabel="Spectral factor", title="Nearest-neighbor FGSA")
    axes[0].legend()
    axes[1].scatter(points[:, 0], points[:, 1], color="gray", s=15, label="Reduced-domain prescreen")
    chosen = points[second.samples.selected]
    axes[1].scatter(chosen[:, 0], chosen[:, 1], color="green", s=20, label="Selected quality samples")
    axes[1].scatter(fresh[:, 0], fresh[:, 1], color="#1261a0", s=5, alpha=.5, label="Constrained new designs")
    axes[1].set(xlabel="Physical parameter a", ylabel="Physical parameter b", title="Coupled-domain projection; not independent boxes")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle("Analytic fixture only, not a CST antenna result")
    fig.tight_layout()
    fig.savefig(output/"paper_domain_validation.png", dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/paper_domain_validation_20261010")
    args = parser.parse_args()
    result = run(args.output)
    raise SystemExit(0 if result["invariants_passed"] == result["runs"] else 1)
