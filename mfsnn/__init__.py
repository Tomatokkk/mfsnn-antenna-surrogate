"""Minimal multifidelity stacked neural-network antenna surrogate."""

from .sampling import latin_hypercube_sampling
from .simulators import CSTSimulator, FakeSimulator

__all__ = ["CSTSimulator", "FakeSimulator", "MFSNN", "latin_hypercube_sampling"]


def __getattr__(name):
    # Sampling/CST and the Windows UI do not need PyTorch. Keep the public
    # `from mfsnn import MFSNN` API while loading the network only on demand.
    if name == "MFSNN":
        from .models import MFSNN

        globals()[name] = MFSNN
        return MFSNN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
