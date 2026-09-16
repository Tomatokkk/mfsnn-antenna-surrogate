"""Transparent antenna sensitivity benchmarks based on textbook scaling laws.

These are not CST substitutes.  They are deterministic verification problems
whose expected dominant parameters follow directly from half-/quarter-wave and
rectangular-patch resonance relations.  They test whether the Morris workflow
recovers physically interpretable rankings before expensive CST validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Sequence

import numpy as np
import pandas as pd

from optimization.candidate import build_s11_response
from .analyzer import TARGET_VIOLATION
from .morris import (
    RESONANCE_FREQUENCY_ERROR,
    MorrisResult,
    MorrisSettings,
    analyze_morris_results,
    generate_morris_design,
)


@dataclass(frozen=True)
class AntennaBenchmark:
    name: str
    description: str
    parameter_bounds: Dict[str, tuple[float, float]]
    frequency: np.ndarray
    response: Callable[[Mapping[str, float], np.ndarray], Mapping]
    expected_dominant: tuple[str, ...]
    settings: MorrisSettings


def _notch_response(frequency, resonance, bandwidth, depth, floor=-1.5):
    frequency = np.asarray(frequency, dtype=float)
    db = float(floor) - float(depth) * np.exp(-((frequency - resonance) / bandwidth) ** 2)
    linear = 10.0 ** (db / 20.0)
    return build_s11_response(frequency, linear, np.zeros_like(linear))


def _dipole(parameters, frequency):
    length = float(parameters["total_length_m"])
    radius = float(parameters["wire_radius_mm"])
    gap = float(parameters["feed_gap_mm"])
    resonance = 0.95 * 0.299792458 / (2.0 * length) * (1.0 - 0.002 * (radius - 1.0))
    bandwidth = 0.025 + 0.006 * radius
    depth = 24.0 - 0.5 * abs(gap - 1.5)
    return _notch_response(frequency, resonance, bandwidth, depth)


def _monopole(parameters, frequency):
    length = float(parameters["radiator_length_m"])
    ground = float(parameters["ground_radius_m"])
    radius = float(parameters["wire_radius_mm"])
    resonance = 0.95 * 0.299792458 / (4.0 * length) * (1.0 + 0.015 * (ground - 0.08) / 0.02)
    bandwidth = 0.025 + 0.004 * radius + 0.03 * (ground - 0.06)
    return _notch_response(frequency, resonance, bandwidth, 23.0)


def _patch(parameters, frequency):
    length = float(parameters["patch_length_mm"])
    width = float(parameters["patch_width_mm"])
    height = float(parameters["substrate_height_mm"])
    epsilon_r = float(parameters["epsilon_r"])
    feed_offset = float(parameters["feed_offset_mm"])
    epsilon_eff = (epsilon_r + 1.0) / 2.0 + (epsilon_r - 1.0) / 2.0 / np.sqrt(
        1.0 + 12.0 * height / width
    )
    extension = 0.412 * height * (
        (epsilon_eff + 0.3) * (width / height + 0.264)
    ) / ((epsilon_eff - 0.258) * (width / height + 0.8))
    resonance = 299.792458 / (2.0 * (length + 2.0 * extension) * np.sqrt(epsilon_eff))
    bandwidth = 0.035 + 0.012 * height
    depth = 8.0 + 17.0 * np.exp(-((feed_offset - 7.0) / 2.5) ** 2)
    return _notch_response(frequency, resonance, bandwidth, depth)


def _cpw(parameters, frequency):
    # Two smooth modes emulate the wideband current paths: radiator axes move
    # modal frequencies, while ground dimensions govern matching/overlap.
    rx = float(parameters["Rx"])
    ry = float(parameters["Ry"])
    gx = float(parameters["Gx"])
    gy = float(parameters["Gy"])
    gap = float(parameters["g"])
    h1 = float(parameters["H1"])
    w1 = float(parameters["w1"])
    w0 = float(parameters["w0"])
    f1 = 4.0 + 0.20 * (10.25 - ry) + 0.05 * (10.25 - rx)
    f2 = 7.8 + 0.22 * (10.25 - rx) + 0.06 * (10.25 - ry)
    match = 1.0 + 0.10 * (gx - 8.5) ** 2 + 0.08 * (gy - 8.5) ** 2
    feed = 0.7 * (gap - 0.3) ** 2 + 0.08 * (w0 - 1.6) ** 2
    detail = 0.015 * (h1 - 7.0) ** 2 + 0.02 * (w1 - 3.0) ** 2
    db = (
        -2.0
        - 13.0 / match * np.exp(-((frequency - f1) / 1.6) ** 2)
        - 12.0 / match * np.exp(-((frequency - f2) / 1.8) ** 2)
        + 10.0 * feed
        + detail
    )
    linear = 10.0 ** (db / 20.0)
    return build_s11_response(frequency, linear, np.zeros_like(linear))


def antenna_benchmarks(seed: int = 17) -> list[AntennaBenchmark]:
    return [
        AntennaBenchmark(
            "half_wave_dipole",
            "Half-wave dipole: total electrical length controls resonance.",
            {
                "total_length_m": (0.13, 0.16),
                "wire_radius_mm": (0.5, 2.0),
                "feed_gap_mm": (0.5, 3.0),
            },
            np.linspace(0.80, 1.20, 161),
            _dipole,
            ("total_length_m",),
            MorrisSettings(
                trajectories=10, levels=6, candidate_trajectories=100,
                random_seed=seed, metric=RESONANCE_FREQUENCY_ERROR,
                start_ghz=0.80, stop_ghz=1.20, target_frequency_ghz=1.0,
            ),
        ),
        AntennaBenchmark(
            "quarter_wave_monopole",
            "Quarter-wave monopole: radiator length dominates resonance; finite ground is secondary.",
            {
                "radiator_length_m": (0.062, 0.082),
                "ground_radius_m": (0.06, 0.10),
                "wire_radius_mm": (0.5, 2.0),
            },
            np.linspace(0.82, 1.18, 145),
            _monopole,
            ("radiator_length_m", "ground_radius_m"),
            MorrisSettings(
                trajectories=10, levels=6, candidate_trajectories=100,
                random_seed=seed + 1, metric=RESONANCE_FREQUENCY_ERROR,
                start_ghz=0.82, stop_ghz=1.18, target_frequency_ghz=1.0,
            ),
        ),
        AntennaBenchmark(
            "rectangular_microstrip_patch",
            "TM10 rectangular patch: patch length and effective permittivity control resonance.",
            {
                "patch_length_mm": (26.0, 34.0),
                "patch_width_mm": (34.0, 44.0),
                "substrate_height_mm": (1.0, 2.2),
                "epsilon_r": (3.8, 4.8),
                "feed_offset_mm": (4.0, 10.0),
            },
            np.linspace(2.0, 3.0, 201),
            _patch,
            ("patch_length_mm", "epsilon_r"),
            MorrisSettings(
                trajectories=12, levels=6, candidate_trajectories=120,
                random_seed=seed + 2, metric=RESONANCE_FREQUENCY_ERROR,
                start_ghz=2.0, stop_ghz=3.0, target_frequency_ghz=2.45,
            ),
        ),
        AntennaBenchmark(
            "wideband_cpw_monopole",
            "Physics-informed CPW reference with radiator and ground modes plus feed perturbations.",
            {
                "Rx": (5.0, 15.5), "Ry": (5.0, 15.5),
                "Gx": (6.0, 11.0), "Gy": (6.0, 11.0),
                "H1": (5.5, 8.5), "w1": (2.0, 4.0),
                "w0": (1.2, 2.0), "g": (0.15, 0.55),
            },
            np.linspace(3.1, 10.0, 139),
            _cpw,
            ("Rx", "Ry", "Gx", "Gy"),
            MorrisSettings(
                trajectories=12, levels=6, candidate_trajectories=120,
                random_seed=seed + 3, metric=TARGET_VIOLATION,
                start_ghz=3.1, stop_ghz=10.0, target_s11_db=-10.0,
                target_frequency_ghz=6.0,
            ),
        ),
    ]


def run_benchmark(benchmark: AntennaBenchmark) -> MorrisResult:
    manifest = generate_morris_design(benchmark.parameter_bounds, benchmark.settings)
    frames = []
    for task in manifest.to_dict("records"):
        response = benchmark.response(task, benchmark.frequency)
        frames.append(
            pd.DataFrame(
                {
                    "design_id": task["design_id"],
                    "frequency": response["frequency"],
                    "ReS11": response["re_s11"],
                    "ImS11": response["im_s11"],
                }
            )
        )
    curves = pd.concat(frames, ignore_index=True)
    return analyze_morris_results(
        manifest, curves, list(benchmark.parameter_bounds), benchmark.settings
    )


def validate_benchmarks() -> pd.DataFrame:
    records = []
    for benchmark in antenna_benchmarks():
        result = run_benchmark(benchmark)
        top_count = len(benchmark.expected_dominant)
        found = tuple(result.parameter_sensitivity.head(top_count)["parameter"])
        expected = set(benchmark.expected_dominant)
        overlap = len(expected.intersection(found)) / len(expected)
        records.append(
            {
                "benchmark": benchmark.name,
                "expected_dominant": ",".join(benchmark.expected_dominant),
                "found_top": ",".join(found),
                "overlap": overlap,
                "passed": overlap >= 1.0,
            }
        )
    return pd.DataFrame(records)
