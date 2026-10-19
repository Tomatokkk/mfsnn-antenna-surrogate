"""Performance filtering + centered PCA envelope, Xs = Xd intersection Xb."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from shared.affine_domain import AffineDomain


@dataclass
class PerformanceDomainResult:
    space: AffineDomain
    samples: pd.DataFrame
    pca_basis: np.ndarray
    pca_center: np.ndarray
    report: dict


def confine_domain(reduced, physical, scores, target=-10., selection="threshold", fraction=.3, padding=0., protected=None):
    x, scores = np.asarray(physical, dtype=float), np.asarray(scores, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(reduced.names) or scores.shape != (len(x),) or len(x) < 2:
        raise ValueError("Performance screening needs matching designs and scalar scores")
    if not np.isfinite(scores).all() or not np.isfinite([target, fraction, padding]).all() or not 0 < fraction <= 1 or padding < 0:
        raise ValueError("Invalid quality settings")
    coordinates = reduced.encode(x)
    passed = scores <= target
    if selection == "threshold":
        selected = passed.copy()
    elif selection == "top_fraction":
        selected = np.zeros(len(x), dtype=bool)
        selected[np.argsort(scores)[:max(1, int(np.ceil(len(x)*fraction)))]] = True
    else:
        raise ValueError("Quality selection must be threshold or top_fraction")
    quality_selected = selected.copy()
    protected = np.zeros(len(x), dtype=bool) if protected is None else np.asarray(protected, dtype=bool)
    if protected.shape != (len(x),):
        raise ValueError("Protected observation mask must match the screening designs")
    selected |= protected
    frame = pd.DataFrame(x, columns=reduced.names)
    frame["objective"], frame["target_passed"], frame["selected"] = scores, passed, selected
    frame["selected_by_quality"], frame["protected"] = quality_selected, protected
    report = {"target": float(target), "selection": selection, "sample_count": len(x),
              "target_passed_count": int(passed.sum()), "selected_count": int(selected.sum()),
              "dimensions": reduced.dimensions, "confinement_applied": False,
              "quality_selected_count": int(quality_selected.sum()), "protected_count": int(protected.sum()),
              "global_optimum_guaranteed": False,
              "quality_is_target_feasible": bool(selected.any() and passed[selected].all())}
    chosen = coordinates[selected]
    reason = None
    if not quality_selected.any():
        reason = "no_target_samples"
    elif len(chosen) < reduced.dimensions+1:
        reason = "no_target_samples" if not selected.any() else "too_few_quality_samples"
    elif np.linalg.matrix_rank(chosen-chosen.mean(axis=0)) < reduced.dimensions:
        reason = "quality_samples_rank_deficient"
    if reason:
        report["fallback_reason"] = reason
        report["status"] = "保留整个降维域；优良样本不足，未作PCA缩域"
        return PerformanceDomainResult(reduced, frame, np.eye(reduced.dimensions), np.zeros(reduced.dimensions), report)
    center = chosen.mean(axis=0)
    centered = chosen-center
    covariance = centered.T @ centered/(len(chosen)-1)
    values, vectors = np.linalg.eigh(covariance)
    basis = vectors[:, np.argsort(values)[::-1]]
    for j in range(reduced.dimensions):
        if basis[np.argmax(np.abs(basis[:, j])), j] < 0:
            basis[:, j] *= -1
    beta = centered @ basis
    low, high = beta.min(axis=0), beta.max(axis=0)
    widths = high-low
    if np.any(widths < 1e-10):
        report.update(fallback_reason="collapsed_pca_width", status="PCA范围退化，保留整个降维域")
        return PerformanceDomainResult(reduced, frame, basis, center, report)
    low, high = low-padding*widths, high+padding*widths
    midpoint = (low+high)/2
    shift = center+basis @ midpoint
    origin = reduced.decode(shift)
    mapping = reduced.matrix @ basis
    # Re-express ALL original constraints in new beta coordinates. Taking only
    # PCA min/max would permit invalid corners outside Xd.
    lhs = np.vstack((reduced.lhs @ basis, basis, -basis))
    rhs = np.r_[reduced.rhs-reduced.lhs @ shift,
                reduced.latent_bounds[:, 1]-shift, shift-reduced.latent_bounds[:, 0]]
    anchor = basis.T @ (chosen[0]-shift)
    space = AffineDomain(reduced.names, reduced.physical_bounds, origin, mapping,
                         np.column_stack((low-midpoint, high-midpoint)), lhs, rhs, anchor)
    if not np.all(space.contains(x[selected])):
        raise RuntimeError("PCA envelope lost a selected observation")
    report.update(confinement_applied=True, fallback_reason=None,
                  status="PCA优良样本耦合域；只保证包住已选样本，不保证全局最优")
    return PerformanceDomainResult(space, frame, basis, center, report)
