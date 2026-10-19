"""Nearest-neighbor FGSA relocation spectrum, following the paper's Fig. 4.

Vector-response differences use their Euclidean norm as the scalar weighting.
Right singular vectors of the rectangular relocation matrix implement its
parameter-space spectral analysis (eigenvalues of S.T @ S). No trained model.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from shared.affine_domain import AffineDomain


@dataclass
class FGSAResult:
    names: list
    bounds: np.ndarray
    basis: np.ndarray
    eigenvalues: np.ndarray
    retained: int
    spectrum: pd.DataFrame
    loadings: pd.DataFrame
    neighbors: np.ndarray
    relocation: np.ndarray
    informative: bool
    scaling: str

    def space(self, dimensions=None, protected_points=None):
        d = self.retained if dimensions is None else int(dimensions)
        if not 1 <= d <= len(self.names):
            raise ValueError("Invalid retained dimension")
        scale = np.diff(self.bounds, axis=1).ravel()
        origin = self.bounds.mean(axis=1)
        metric_scale = scale if self.scaling == "bounds" else np.ones(len(scale))
        basis = self.basis[:, :d].copy()
        if protected_points is not None:
            points = np.asarray(protected_points, dtype=float)
            if points.ndim != 2 or points.shape[1] != len(self.names) or not np.isfinite(points).all():
                raise ValueError("Invalid protected FGSA observations")
            if np.any(points < self.bounds[:, 0]-1e-9*scale) or np.any(points > self.bounds[:, 1]+1e-9*scale):
                raise ValueError("Protected observations exceed original bounds")
            if len(points):
                offsets = (points-origin)/metric_scale
                residual = offsets-(offsets @ basis) @ basis.T
                _, singular, vt = np.linalg.svd(residual, full_matrices=False)
                rank = min(len(self.names)-d, int(np.count_nonzero(singular > 1e-10)))
                if rank:
                    extra = vt[:rank].T
                    # Remove roundoff in the residual SVD before extending the
                    # original FGSA directions. Never project an observed design.
                    extra -= basis @ (basis.T @ extra)
                    extra, _ = np.linalg.qr(extra, mode="reduced")
                    basis = np.column_stack((basis, extra))
        mapping = metric_scale[:, None]*basis
        d = mapping.shape[1]
        # Coordinate projection bounds enclose the intersection, not a claim
        # that the whole coordinate box is feasible.
        normalized = mapping/scale[:, None]
        half = .5*np.sum(np.abs(np.linalg.pinv(normalized)), axis=1)
        lhs = np.vstack((mapping, -mapping))
        rhs = np.r_[self.bounds[:, 1]-origin, origin-self.bounds[:, 0]]
        space = AffineDomain(self.names, self.bounds, origin, mapping,
                             np.column_stack((-half, half)), lhs, rhs, np.zeros(d))
        if protected_points is not None and not space.contains(points).all():
            raise RuntimeError("Extended FGSA plane lost a protected observation")
        return space


def analyze_fgsa(designs, responses, bounds, threshold=.9, scaling="bounds"):
    names = list(bounds)
    limits = np.asarray([bounds[name] for name in names], dtype=float)
    x, y = np.asarray(designs, dtype=float), np.asarray(responses, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    n = len(names)
    if not n or limits.shape != (n, 2) or x.ndim != 2 or x.shape[1] != n or y.ndim != 2 or y.shape[1] < 1 or len(y) != len(x) or len(x) < max(3, n+1):
        raise ValueError("FGSA requires at least max(3,n+1) distinct designs and matching response vectors")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(limits).all() or np.any(np.diff(limits, axis=1) <= 0):
        raise ValueError("Invalid finite FGSA data/bounds")
    if not 0 < threshold <= 1 or scaling not in ("bounds", "physical"):
        raise ValueError("FGSA threshold/scaling invalid")
    unit = (x-limits[:, 0])/np.diff(limits, axis=1).ravel()
    if np.any((unit < -1e-9) | (unit > 1+1e-9)):
        raise ValueError("FGSA designs exceed original bounds")
    coordinates = unit if scaling == "bounds" else x
    if len(np.unique(coordinates, axis=0)) != len(coordinates):
        raise ValueError("FGSA contains duplicate designs")
    norm2 = np.sum(coordinates**2, axis=1)
    distance = np.sqrt(np.maximum(norm2[:, None]+norm2[None, :]-2*coordinates @ coordinates.T, 0.))
    np.fill_diagonal(distance, np.inf)
    if np.any(distance <= 1e-12):
        raise ValueError("FGSA contains duplicate designs; nearest-neighbor division would be singular")
    neighbors = np.argmin(distance, axis=1)
    delta = coordinates[neighbors]-coordinates
    norm = np.linalg.norm(delta, axis=1)
    variability = np.linalg.norm(y[neighbors]-y, axis=1)/norm
    relocation = variability[:, None]*delta/norm[:, None]
    _, singular, vt = np.linalg.svd(relocation, full_matrices=True)
    eigen = np.zeros(n)
    eigen[:len(singular)] = singular**2/len(x)
    basis = vt.T
    for j in range(n):
        if basis[np.argmax(np.abs(basis[:, j])), j] < 0:
            basis[:, j] *= -1
    denominator = np.linalg.norm(eigen)
    informative = bool(np.ptp(y, axis=0).max() > 1e-9 and denominator > 1e-18)
    cumulative = np.sqrt(np.cumsum(eigen**2))/denominator if informative else np.zeros(n)
    retained = min(n, int(np.searchsorted(cumulative, threshold-1e-12))+1) if informative else n
    spectrum = pd.DataFrame({"direction": np.arange(1, n+1), "eigenvalue": eigen,
                             "spectral_ratio": cumulative, "retained": np.arange(n) < retained})
    loadings = pd.DataFrame(basis, index=names, columns=[f"z{j+1}" for j in range(n)])
    loadings.index.name = "parameter"
    return FGSAResult(names, limits, basis, eigen, retained, spectrum, loadings,
                      neighbors, relocation, informative, scaling)
