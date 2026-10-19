"""Numerical evidence for CST diagnostics, independent of solver exit status."""
from pathlib import Path
import re
import numpy as np
from .cst_evidence import mesh_stop_evidence


def read_network(path, reference_ohm=50.0):
    """Read diagnostic one/two-mode RI Touchstone; fail on ambiguous data."""
    path = Path(path)
    match = re.fullmatch(r"\.s([12])p", path.suffix.lower())
    if not match:
        raise ValueError("Only one/two-mode diagnostic networks are supported")
    ports = int(match[1])
    header, rows = None, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            if header is not None or rows:
                raise ValueError("Unexpected Touchstone option line")
            header = line[1:].upper().split()
        else:
            values = [float(v) for v in line.split()]
            if len(values) != 1+2*ports*ports:
                raise ValueError("Unexpected Touchstone row width")
            rows.append(values)
    if header is None or len(header) != 5 or header[1:4] != ["S", "RI", "R"]:
        raise ValueError("Expected explicit S RI R reference normalization")
    if not np.isclose(float(header[4]), reference_ohm, rtol=0, atol=1e-9):
        raise ValueError("Touchstone reference impedance differs from requested normalization")
    scale = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}.get(header[0])
    data = np.asarray(rows, dtype=float)
    if scale is None or len(data) < 3 or not np.isfinite(data).all():
        raise ValueError("Invalid finite network data")
    f = data[:, 0]*scale
    if np.any(np.diff(f) <= 0):
        raise ValueError("Network frequencies must strictly increase")
    network = data[:, 1::2]+1j*data[:, 2::2]
    return f, network


def band_curve(f, s, band=(3.1, 10.6)):
    f, s = np.asarray(f), np.asarray(s)
    low, high = band
    if f[0] > low+1e-9 or f[-1] < high-1e-9:
        raise ValueError("Network does not cover the complete target band")
    selected = f[(f > low) & (f < high)]
    grid = np.r_[low, selected, high]
    values = np.interp(grid, f, s.real)+1j*np.interp(grid, f, s.imag)
    return grid, values


def renormalize_oneport(s, reference, target=50.0):
    """Real positive reference impedances; reject other wave conventions."""
    s = np.asarray(s, dtype=complex)
    reference = np.broadcast_to(np.asarray(reference, dtype=complex), s.shape)
    if not np.isfinite(s).all() or not np.isfinite(reference).all() or np.any(abs(reference.imag) > 1e-9) or np.any(reference.real <= 0) or not target > 0:
        raise ValueError("Renormalization requires finite data and real positive references")
    z = reference.real
    return ((z-target)+(z+target)*s)/((z+target)+(z-target)*s)


def response_metrics(f, s, target_db=-30.0):
    grid, values = band_curve(f, s)
    db = 20*np.log10(np.maximum(np.abs(values), 1e-15))
    index = int(np.argmax(db))
    return {"worst_s11_db": float(db[index]), "worst_frequency_ghz": float(grid[index]),
            "minimum_s11_db": float(db.min()), "target_db": target_db,
            "meets_target_on_evaluated_grid": bool(db.max() <= target_db),
            "maximum_frequency_step_ghz": float(np.diff(grid).max()),
            "continuous_band_certified": False}


def compare_responses(first, second):
    f1, s1 = first
    f2, s2 = second
    grid = np.unique(np.r_[band_curve(f1, s1)[0], band_curve(f2, s2)[0]])
    a = np.interp(grid, f1, s1.real)+1j*np.interp(grid, f1, s1.imag)
    b = np.interp(grid, f2, s2.real)+1j*np.interp(grid, f2, s2.imag)
    dba = 20*np.log10(np.maximum(np.abs(a), 1e-15))
    dbb = 20*np.log10(np.maximum(np.abs(b), 1e-15))
    return {"max_complex_delta": float(np.abs(a-b).max()),
            "complex_rmse": float(np.sqrt(np.mean(np.abs(a-b)**2))),
            "s11_db_rmse": float(np.sqrt(np.mean((dba-dbb)**2))),
            "worst_s11_delta_db": float(dbb.max()-dba.max())}


def assess_mesh(delta_s, threshold=.001, consecutive=2, maximum_passes_reached=False, independent_delta_s=None):
    delta = np.asarray(delta_s, dtype=float)
    valid = delta.ndim == 1 and np.isfinite(delta).all() and np.all(delta >= 0)
    meets = valid and len(delta) >= consecutive and bool(np.all(delta[-consecutive:] <= threshold))
    independent = np.asarray(independent_delta_s if independent_delta_s is not None else [], dtype=float)
    independent_meets = independent.ndim == 1 and len(independent) >= consecutive and np.isfinite(independent).all() and bool(np.all((independent[-consecutive:] >= 0) & (independent[-consecutive:] <= threshold)))
    return {"native_delta_s": delta.tolist(), "threshold": threshold,
            "consecutive_required": consecutive, "maximum_passes_reached": maximum_passes_reached,
            "native_criterion_met": bool(meets), "independent_complex_delta_s": independent.tolist(),
            "independent_criterion_met": bool(independent_meets),
            "convergence_demonstrated": bool(meets and independent_meets and not maximum_passes_reached)}


def target_with_error_bound(max_abs_s11, error_bound, target_db=-30.0):
    """Conservative amplitude margin; supplied numerical error must be justified."""
    if not np.isfinite([max_abs_s11, error_bound, target_db]).all() or min(max_abs_s11, error_bound) < 0:
        raise ValueError("Invalid amplitude/error bound")
    return bool(max_abs_s11+error_bound <= 10**(target_db/20))
