"""Two-stage training, early stopping, evaluation and reproducibility helpers."""

import copy
import random
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .models import MFSNN


@dataclass
class TrainingResult:
    train_loss: list
    validation_loss: list
    best_epoch: int
    best_validation_loss: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _mean_loss(model, loader: DataLoader, loss_fn, device, lf_only: bool) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            prediction = model.forward_lf(x_batch) if lf_only else model(x_batch)
            loss = loss_fn(prediction, y_batch)
            total += loss.item() * len(x_batch)
            count += len(x_batch)
    return total / max(count, 1)


def train_stage(
    model: MFSNN,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    max_epochs: int,
    patience: int,
    min_delta: float,
    device: torch.device,
    lf_only: bool,
    label: str,
) -> TrainingResult:
    loss_fn = nn.MSELoss()
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    train_history, validation_history = [], []

    for epoch in range(1, max_epochs + 1):
        model.train()
        if not lf_only:
            model.lfnn.eval()
        running_loss = 0.0
        sample_count = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model.forward_lf(x_batch) if lf_only else model(x_batch)
            loss = loss_fn(prediction, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(x_batch)
            sample_count += len(x_batch)

        train_loss = running_loss / max(sample_count, 1)
        validation_loss = _mean_loss(model, validation_loader, loss_fn, device, lf_only)
        train_history.append(train_loss)
        validation_history.append(validation_loss)

        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"  {label} epoch {epoch:4d}/{max_epochs}: "
                f"train={train_loss:.6f}, val={validation_loss:.6f}"
            )
        if stale_epochs >= patience:
            print(f"  {label} early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    if best_state is None:
        raise RuntimeError(f"{label} did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    return TrainingResult(train_history, validation_history, best_epoch, best_loss)


def train_lfnn(
    model: MFSNN,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    min_delta: float,
    device: torch.device,
) -> TrainingResult:
    model.unfreeze_lfnn()
    optimizer = torch.optim.Adam(
        model.lfnn.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    return train_stage(
        model,
        train_loader,
        validation_loader,
        optimizer,
        max_epochs,
        patience,
        min_delta,
        device,
        lf_only=True,
        label="LFNN",
    )


def train_hf_branches(
    model: MFSNN,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    min_delta: float,
    device: torch.device,
) -> TrainingResult:
    model.freeze_lfnn()
    hf_parameters: Iterable[torch.nn.Parameter] = list(model.hfnn1.parameters()) + list(
        model.hfnn2.parameters()
    )
    optimizer = torch.optim.Adam(
        hf_parameters, lr=learning_rate, weight_decay=weight_decay
    )
    return train_stage(
        model,
        train_loader,
        validation_loader,
        optimizer,
        max_epochs,
        patience,
        min_delta,
        device,
        lf_only=False,
        label="HFNN",
    )


def predict(model: MFSNN, x: np.ndarray, device: torch.device, batch_size: int = 2048):
    model.eval()
    chunks = []
    tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            chunks.append(model(tensor[start : start + batch_size].to(device)).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def regression_metrics(y_true: np.ndarray, y_prediction: np.ndarray) -> Dict[str, object]:
    error = np.asarray(y_prediction) - np.asarray(y_true)
    per_output_rmse = np.sqrt(np.mean(error**2, axis=0))
    per_output_mae = np.mean(np.abs(error), axis=0)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "rmse_per_output": per_output_rmse.tolist(),
        "mae_per_output": per_output_mae.tolist(),
    }
