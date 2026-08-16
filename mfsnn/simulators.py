"""Simulator interfaces and a deterministic nonlinear EM surrogate.

Replace ``FakeSimulator`` with an implementation of ``CSTSimulator.run`` when
the CST 2025 automation layer is available. Dataset code depends only on this
small interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, Mapping, Tuple, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]


class CSTSimulator(ABC):
    """Interface expected from a future CST 2025 automation adapter."""

    @abstractmethod
    def run(self, parameter: Mapping[str, ArrayLike]) -> Tuple[ArrayLike, ArrayLike]:
        """Return ``(ReS11, ImS11)`` for one design and one/many frequencies."""
        raise NotImplementedError


class FakeSimulator(CSTSimulator):
    """Fast analytic stand-in with correlated LF and HF responses.

    The formulas combine two geometry-dependent complex resonances, phase
    delay and coupling. The LF response introduces smooth mesh-like frequency,
    Q-factor and amplitude errors; it is therefore correlated with, but not a
    trivial affine copy of, the HF response.
    """

    required_keys = ("Rx", "Ry", "Gx", "Gy", "frequency")

    @staticmethod
    def _arrays(parameter: Mapping[str, ArrayLike]) -> Dict[str, np.ndarray]:
        missing = [key for key in FakeSimulator.required_keys if key not in parameter]
        if missing:
            raise KeyError(f"Missing simulator parameter(s): {', '.join(missing)}")
        return {
            key: np.asarray(parameter[key], dtype=np.float64)
            for key in FakeSimulator.required_keys
        }

    @staticmethod
    def _normalise_geometry(p: Mapping[str, np.ndarray]):
        rx = (p["Rx"] - 10.25) / 5.25
        ry = (p["Ry"] - 10.25) / 5.25
        gx = (p["Gx"] - 8.5) / 2.5
        gy = (p["Gy"] - 8.5) / 2.5
        return rx, ry, gx, gy

    @staticmethod
    def _response(
        f: np.ndarray,
        f1: np.ndarray,
        f2: np.ndarray,
        q1: np.ndarray,
        q2: np.ndarray,
        a1: np.ndarray,
        a2: np.ndarray,
        phase: np.ndarray,
        coupling: np.ndarray,
    ) -> np.ndarray:
        # Lorentzian complex resonance terms, similar to two overlapping modes.
        mode1 = a1 / (1.0 + 1j * q1 * (f / f1 - f1 / f))
        mode2 = a2 / (1.0 + 1j * q2 * (f / f2 - f2 / f))
        background = (0.78 + 0.035 * np.cos(1.3 * f)) * np.exp(-1j * phase)
        gamma = background - mode1 - mode2 + coupling * mode1 * mode2

        # Passive projection prevents the synthetic reflection magnitude > 1.
        magnitude = np.abs(gamma)
        gamma = gamma / np.maximum(1.0, magnitude / 0.985)
        return gamma

    def simulate_high_fidelity(
        self, parameter: Mapping[str, ArrayLike]
    ) -> Tuple[ArrayLike, ArrayLike]:
        p = self._arrays(parameter)
        rx, ry, gx, gy = self._normalise_geometry(p)
        f = p["frequency"]

        f1 = 3.05 + 0.38 * rx - 0.27 * ry + 0.12 * gx * gy + 0.08 * np.sin(np.pi * rx * gy)
        f2 = 4.75 - 0.31 * rx + 0.24 * ry + 0.16 * gx - 0.09 * gy**2
        q1 = 5.5 + 1.2 * (1.0 + gy) + 0.7 * np.cos(np.pi * rx)
        q2 = 7.0 + 1.4 * (1.0 - gx) + 0.6 * np.sin(np.pi * ry * gy)
        a1 = 0.58 + 0.10 * np.sin(1.4 * rx - 0.8 * gy) + 0.035 * ry * gx
        a2 = 0.42 + 0.09 * np.cos(1.1 * ry + gx) - 0.025 * rx * gy
        phase = 0.32 * f + 0.15 * rx - 0.10 * gy + 0.035 * f * gx
        coupling = 0.18 + 0.06 * np.sin(rx + ry + gx * gy)
        gamma = self._response(f, f1, f2, q1, q2, a1, a2, phase, coupling)
        return self._restore_type(gamma.real, parameter["frequency"]), self._restore_type(
            gamma.imag, parameter["frequency"]
        )

    def simulate_low_fidelity(
        self, parameter: Mapping[str, ArrayLike]
    ) -> Tuple[ArrayLike, ArrayLike]:
        p = self._arrays(parameter)
        rx, ry, gx, gy = self._normalise_geometry(p)
        f = p["frequency"]

        # Smooth, geometry-dependent coarse-mesh discrepancies.
        shift1 = 0.045 + 0.025 * np.sin(1.7 * gx + ry)
        shift2 = -0.035 + 0.020 * rx * gy
        f1 = 3.05 + 0.38 * rx - 0.27 * ry + 0.12 * gx * gy + shift1
        f2 = 4.75 - 0.31 * rx + 0.24 * ry + 0.16 * gx - 0.09 * gy**2 + shift2
        q1 = 0.84 * (5.5 + 1.2 * (1.0 + gy) + 0.7 * np.cos(np.pi * rx))
        q2 = 0.88 * (7.0 + 1.4 * (1.0 - gx) + 0.6 * np.sin(np.pi * ry * gy))
        a1 = 0.94 * (0.58 + 0.10 * np.sin(1.4 * rx - 0.8 * gy)) + 0.025 * ry
        a2 = 1.05 * (0.42 + 0.09 * np.cos(1.1 * ry + gx)) - 0.018 * rx * gy
        phase = 0.315 * f + 0.13 * rx - 0.075 * gy + 0.028 * f * gx
        coupling = 0.13 + 0.04 * np.sin(rx + ry) + 0.015 * gx * gy
        gamma = self._response(f, f1, f2, q1, q2, a1, a2, phase, coupling)

        # A small nonlinear numerical-dispersion ripple, deterministic by design.
        ripple = 0.012 * np.sin(2.8 * f + 1.2 * rx - 0.7 * gy)
        gamma = gamma + ripple * np.exp(1j * (0.6 * f + gx))
        magnitude = np.abs(gamma)
        gamma = gamma / np.maximum(1.0, magnitude / 0.99)
        return self._restore_type(gamma.real, parameter["frequency"]), self._restore_type(
            gamma.imag, parameter["frequency"]
        )

    def run(self, parameter: Mapping[str, ArrayLike]) -> Tuple[ArrayLike, ArrayLike]:
        """CST-compatible default: run the high-fidelity fake simulation."""
        return self.simulate_high_fidelity(parameter)

    @staticmethod
    def _restore_type(value: np.ndarray, original_frequency: ArrayLike) -> ArrayLike:
        if np.isscalar(original_frequency):
            return float(np.asarray(value))
        return value


_DEFAULT_FAKE_SIMULATOR = FakeSimulator()


def simulate_low_fidelity(parameter: Mapping[str, ArrayLike]):
    """Convenience interface backed by :class:`FakeSimulator`."""
    return _DEFAULT_FAKE_SIMULATOR.simulate_low_fidelity(parameter)


def simulate_high_fidelity(parameter: Mapping[str, ArrayLike]):
    """Convenience interface backed by :class:`FakeSimulator`."""
    return _DEFAULT_FAKE_SIMULATOR.simulate_high_fidelity(parameter)
