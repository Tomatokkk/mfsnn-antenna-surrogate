"""PyTorch implementation of the paper-inspired MFSNN architecture."""

import math
from numbers import Real
from typing import Sequence

import torch
from torch import nn


def _validate_options(activation: str, negative_slope: float, initialization: str) -> None:
    if activation not in ("tanh", "leaky_relu"):
        raise ValueError("activation must be 'tanh' or 'leaky_relu'")
    if (not isinstance(negative_slope, Real) or isinstance(negative_slope, bool)
            or not math.isfinite(negative_slope) or negative_slope < 0):
        raise ValueError("negative_slope must be a finite nonnegative number")
    if initialization not in ("default", "xavier"):
        raise ValueError("initialization must be 'default' or 'xavier'")


def _mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    *,
    activation: str = "tanh",
    negative_slope: float = 0.01,
    initialization: str = "default",
) -> nn.Sequential:
    _validate_options(activation, negative_slope, initialization)
    layers = []
    previous = input_dim
    for width in hidden_dims:
        nonlinearity = (nn.Tanh() if activation == "tanh"
                        else nn.LeakyReLU(negative_slope=float(negative_slope)))
        layers.extend([nn.Linear(previous, width), nonlinearity])
        previous = width
    layers.append(nn.Linear(previous, output_dim))
    network = nn.Sequential(*layers)
    if initialization == "xavier":
        gain = nn.init.calculate_gain(activation, negative_slope)
        for layer in network:
            if isinstance(layer, nn.Linear):
                # The output is linear; hidden-layer gains match their activation.
                nn.init.xavier_uniform_(layer.weight, gain=1.0 if layer is layers[-1] else gain)
                nn.init.zeros_(layer.bias)
    return network


class _FrequencyEmbedding(nn.Module):
    """Fixed Fourier features of the final, already standardized frequency column."""

    def __init__(self, coefficients: Sequence[float]):
        super().__init__()
        # Persistence makes an incompatible legacy loader fail explicitly.
        values = torch.tensor(coefficients, dtype=torch.float32)
        if not torch.isfinite(values).all() or not (values > 0).all():
            raise ValueError("frequency_features must remain finite and positive in float32")
        self.register_buffer("coefficients", values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = (2.0 * math.pi) * x[:, -1:] * self.coefficients
        features = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(start_dim=1)
        return torch.cat((x, features), dim=1)


class LFNN(nn.Module):
    """Low-fidelity response network: (geometry, frequency) -> complex S11."""

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dims: Sequence[int] = (64, 64, 32),
        *,
        activation: str = "tanh",
        negative_slope: float = 0.01,
        initialization: str = "default",
    ):
        super().__init__()
        self.network = _mlp(input_dim, hidden_dims, output_dim=2, activation=activation,
                            negative_slope=negative_slope, initialization=initialization)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class NonlinearHFNN(nn.Module):
    """HFNN1: nonlinear correction from HF input and LFNN prediction."""

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dims: Sequence[int] = (64, 32),
        *,
        activation: str = "tanh",
        negative_slope: float = 0.01,
        initialization: str = "default",
    ):
        super().__init__()
        self.network = _mlp(input_dim, hidden_dims, output_dim=2, activation=activation,
                            negative_slope=negative_slope, initialization=initialization)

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
        *,
        activation: str = "tanh",
        negative_slope: float = 0.01,
        initialization: str = "default",
        frequency_features: Sequence[float] = (),
    ):
        super().__init__()
        if isinstance(frequency_features, (str, bytes)):
            raise ValueError("frequency_features must be a sequence of finite positive coefficients")
        try:
            coefficients = tuple(frequency_features)
        except TypeError as exc:
            raise ValueError("frequency_features must be a sequence of finite positive coefficients") from exc
        if any(not isinstance(value, Real) or isinstance(value, bool)
               or not math.isfinite(value) or value <= 0 for value in coefficients):
            raise ValueError("frequency_features must contain only finite positive coefficients")
        self.frequency_embedding = (_FrequencyEmbedding(coefficients) if coefficients else nn.Identity())
        feature_dim = input_dim + 2 * len(coefficients)
        self.lfnn = LFNN(feature_dim, lf_hidden, activation=activation,
                         negative_slope=negative_slope, initialization=initialization)
        stacked_dim = feature_dim + 2
        self.hfnn1 = NonlinearHFNN(stacked_dim, hf_hidden, activation=activation,
                                  negative_slope=negative_slope, initialization=initialization)
        self.hfnn2 = LinearHFNN(stacked_dim)
        if initialization == "xavier":
            nn.init.xavier_uniform_(self.hfnn2.linear.weight, gain=1.0)
            nn.init.zeros_(self.hfnn2.linear.bias)

    def freeze_lfnn(self) -> None:
        self.lfnn.eval()
        for parameter in self.lfnn.parameters():
            parameter.requires_grad = False

    def unfreeze_lfnn(self) -> None:
        for parameter in self.lfnn.parameters():
            parameter.requires_grad = True

    def forward_lf(self, x: torch.Tensor) -> torch.Tensor:
        return self.lfnn(self.frequency_embedding(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.frequency_embedding(x)
        # no_grad avoids constructing an LF graph after the Step-2 freeze.
        if all(not p.requires_grad for p in self.lfnn.parameters()):
            with torch.no_grad():
                lf_prediction = self.lfnn(features)
        else:
            lf_prediction = self.lfnn(features)
        stacked_input = torch.cat((features, lf_prediction), dim=1)
        nonlinear_part = self.hfnn1(stacked_input)
        linear_part = self.hfnn2(stacked_input)
        return nonlinear_part + linear_part
