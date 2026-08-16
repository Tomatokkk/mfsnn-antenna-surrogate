"""PyTorch implementation of the paper-inspired MFSNN architecture."""

from typing import Sequence

import torch
from torch import nn


def _mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    layers = []
    previous = input_dim
    for width in hidden_dims:
        layers.extend([nn.Linear(previous, width), nn.Tanh()])
        previous = width
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)


class LFNN(nn.Module):
    """Low-fidelity response network: (geometry, frequency) -> complex S11."""

    def __init__(self, input_dim: int = 5, hidden_dims: Sequence[int] = (64, 64, 32)):
        super().__init__()
        self.network = _mlp(input_dim, hidden_dims, output_dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class NonlinearHFNN(nn.Module):
    """HFNN1: nonlinear correction from HF input and LFNN prediction."""

    def __init__(self, input_dim: int = 7, hidden_dims: Sequence[int] = (64, 32)):
        super().__init__()
        self.network = _mlp(input_dim, hidden_dims, output_dim=2)

    def forward(self, stacked_input: torch.Tensor) -> torch.Tensor:
        return self.network(stacked_input)


class LinearHFNN(nn.Module):
    """HFNN2: strictly linear mapping from HF input and LFNN prediction."""

    def __init__(self, input_dim: int = 7):
        super().__init__()
        self.linear = nn.Linear(input_dim, 2)

    def forward(self, stacked_input: torch.Tensor) -> torch.Tensor:
        return self.linear(stacked_input)


class MFSNN(nn.Module):
    """Stacked model whose HF output is HFNN1 + HFNN2."""

    def __init__(
        self,
        input_dim: int = 5,
        lf_hidden: Sequence[int] = (64, 64, 32),
        hf_hidden: Sequence[int] = (64, 32),
    ):
        super().__init__()
        self.lfnn = LFNN(input_dim, lf_hidden)
        stacked_dim = input_dim + 2
        self.hfnn1 = NonlinearHFNN(stacked_dim, hf_hidden)
        self.hfnn2 = LinearHFNN(stacked_dim)

    def freeze_lfnn(self) -> None:
        self.lfnn.eval()
        for parameter in self.lfnn.parameters():
            parameter.requires_grad = False

    def unfreeze_lfnn(self) -> None:
        for parameter in self.lfnn.parameters():
            parameter.requires_grad = True

    def forward_lf(self, x: torch.Tensor) -> torch.Tensor:
        return self.lfnn(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # no_grad avoids constructing an LF graph after the Step-2 freeze.
        if all(not p.requires_grad for p in self.lfnn.parameters()):
            with torch.no_grad():
                lf_prediction = self.lfnn(x)
        else:
            lf_prediction = self.lfnn(x)
        stacked_input = torch.cat((x, lf_prediction), dim=1)
        nonlinear_part = self.hfnn1(stacked_input)
        linear_part = self.hfnn2(stacked_input)
        return nonlinear_part + linear_part
