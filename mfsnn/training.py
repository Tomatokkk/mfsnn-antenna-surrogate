"""Two-stage training, early stopping, evaluation and reproducibility helpers."""

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Tuple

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
    learning_rates: list = field(default_factory=list)
    stages: list = field(default_factory=list)
    best_stage: str = "adam"
    stop_reason: str = "epoch_budget"
    objective_kind: str = "complex_mse"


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


def _prepare_band_peak_data(curve_data, device, dtype) -> dict:
    """Validate whole-design tensors for the optional engineering HF objective."""
    if not isinstance(curve_data, Mapping):
        raise ValueError("Positive hf_band_peak_weight requires curve_data")
    names = ("train_x", "train_y", "validation_x", "validation_y",
             "target_mean", "target_scale", "mse_indices")
    missing = [name for name in names if name not in curve_data]
    if missing:
        raise ValueError(f"HF band-peak curve_data is missing {missing}")
    prepared = {}
    for name in names[:-1]:
        try:
            value = torch.as_tensor(curve_data[name], dtype=dtype, device=device).detach()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"HF band-peak {name} must be a finite numeric tensor") from exc
        if not torch.isfinite(value).all():
            raise ValueError(f"HF band-peak {name} contains non-finite values")
        prepared[name] = value
    for split in ("train", "validation"):
        x, y = prepared[f"{split}_x"], prepared[f"{split}_y"]
        if (x.ndim != 3 or y.ndim != 3 or not all(x.shape)
                or y.shape[-1] != 2 or x.shape[:2] != y.shape[:2]):
            raise ValueError(f"HF band-peak {split} requires nonempty (design, frequency, features/2) tensors")
    if prepared["train_x"].shape[1:] != prepared["validation_x"].shape[1:]:
        raise ValueError("HF band-peak training and validation must share frequency and feature dimensions")
    if prepared["target_mean"].shape != (2,) or prepared["target_scale"].shape != (2,):
        raise ValueError("HF band-peak target_mean and target_scale must have shape (2,)")
    if not (prepared["target_scale"] > 0).all():
        raise ValueError("HF band-peak target_scale must be strictly positive")
    try:
        indices = torch.as_tensor(curve_data["mse_indices"], device=device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("HF band-peak mse_indices must be integer frequency indices") from exc
    if (indices.ndim != 1 or not len(indices) or indices.dtype == torch.bool
            or indices.is_floating_point() or indices.is_complex()):
        raise ValueError("HF band-peak mse_indices must be a nonempty integer vector")
    indices = indices.to(dtype=torch.long)
    if (indices < 0).any() or (indices >= prepared["train_x"].shape[1]).any():
        raise ValueError("HF band-peak mse_indices are outside the native frequency grid")
    if len(torch.unique(indices)) != len(indices):
        raise ValueError("HF band-peak mse_indices must be unique")
    prepared["mse_indices"] = indices
    return prepared


def _band_peak_loss(prediction, truth, target_mean, target_scale, mse_indices,
                    weight: float, db_scale: float) -> torch.Tensor:
    """Complex fit plus full-band peak error, preserving physical normalization.

    This optional engineering objective is not presented as the paper's loss.
    Curves retain their design dimension; a shuffled row batch has no band peak.
    """
    complex_mse = (prediction.index_select(1, mse_indices)
                   - truth.index_select(1, mse_indices)).square().mean()
    physical_prediction = prediction * target_scale + target_mean
    physical_truth = truth * target_scale + target_mean
    prediction_peak_db = 10.0 * torch.log10(
        physical_prediction.square().sum(dim=-1).amax(dim=1).clamp_min(1e-12))
    truth_peak_db = 10.0 * torch.log10(
        physical_truth.square().sum(dim=-1).amax(dim=1).clamp_min(1e-12))
    return complex_mse + weight * ((prediction_peak_db - truth_peak_db) / db_scale).square().mean()


def _curve_objective(model, curves, split: str, weight: float, db_scale: float):
    x, truth = curves[f"{split}_x"], curves[f"{split}_y"]
    prediction = model(x.reshape(-1, x.shape[-1])).reshape(truth.shape)
    return _band_peak_loss(prediction, truth, curves["target_mean"], curves["target_scale"],
                           curves["mse_indices"], weight, db_scale)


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
    options: Optional[Mapping] = None,
    curve_data=None,
) -> TrainingResult:
    options = dict(options or {})
    loss_fn = nn.MSELoss()
    peak_weight = 0.0
    peak_db_scale = 6.0
    curves = None
    if not lf_only:
        try:
            raw_weight = options.get("hf_band_peak_weight", 0.0)
            peak_weight = float(raw_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError("hf_band_peak_weight must be finite and nonnegative") from exc
        if isinstance(raw_weight, bool) or not np.isfinite(peak_weight) or peak_weight < 0:
            raise ValueError("hf_band_peak_weight must be finite and nonnegative")
        if peak_weight > 0:
            try:
                raw_scale = options.get("hf_peak_db_scale", 6.0)
                peak_db_scale = float(raw_scale)
            except (TypeError, ValueError) as exc:
                raise ValueError("hf_peak_db_scale must be finite and strictly positive") from exc
            if isinstance(raw_scale, bool) or not np.isfinite(peak_db_scale) or peak_db_scale <= 0:
                raise ValueError("hf_peak_db_scale must be finite and strictly positive")
            curves = _prepare_band_peak_data(curve_data, device, next(model.parameters()).dtype)
            print(f"  {label} combined objective: standardized complex MSE on "
                  f"{len(curves['mse_indices'])} frequencies + {peak_weight:g} * "
                  f"(full-band peak error / {peak_db_scale:g} dB)^2 on "
                  f"{curves['train_x'].shape[1]} native frequencies; "
                  "whole-design training batches and the same validation score")
    objective_kind = "complex_mse_plus_band_peak" if curves is not None else "complex_mse"
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    train_history, validation_history = [], []
    learning_rates, stages = [], []
    min_epochs = int(options.get("min_epochs", 0))
    scheduler_patience = int(options.get("lr_scheduler_patience", 0))
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(options.get("lr_scheduler_factor", .5)),
        patience=scheduler_patience, threshold=min_delta, threshold_mode="abs",
        min_lr=float(options.get("min_learning_rate", 1e-6)),
    ) if scheduler_patience else None)
    best_stage, stop_reason = "adam", "epoch_budget"

    for epoch in range(1, max_epochs + 1):
        model.train()
        if not lf_only:
            model.lfnn.eval()
        if curves is not None:
            optimizer.zero_grad(set_to_none=True)
            loss = _curve_objective(model, curves, "train", peak_weight, peak_db_scale)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{label} non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            train_loss = loss.item()
            model.eval()
            with torch.no_grad():
                validation_loss = float(_curve_objective(
                    model, curves, "validation", peak_weight, peak_db_scale))
        else:
            running_loss = 0.0
            sample_count = 0
            for x_batch, y_batch in train_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model.forward_lf(x_batch) if lf_only else model(x_batch)
                loss = loss_fn(prediction, y_batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{label} non-finite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(x_batch)
                sample_count += len(x_batch)

            train_loss = running_loss / max(sample_count, 1)
            validation_loss = _mean_loss(model, validation_loader, loss_fn, device, lf_only)
        if not np.isfinite(validation_loss):
            raise FloatingPointError(f"{label} non-finite validation loss at epoch {epoch}")
        train_history.append(train_loss)
        validation_history.append(validation_loss)
        learning_rates.append(float(optimizer.param_groups[0]["lr"]))
        stages.append("adam")

        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if scheduler is not None:
            previous_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step(validation_loss)
            if float(optimizer.param_groups[0]["lr"]) < previous_lr:
                # Give a reduced learning rate a chance before declaring a plateau.
                stale_epochs = 0
                print(f"  {label} learning rate reduced to {optimizer.param_groups[0]['lr']:.6g}")

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"  {label} epoch {epoch:4d}/{max_epochs}: "
                f"train={train_loss:.6f}, val={validation_loss:.6f}"
            )
        if stale_epochs >= patience and epoch >= min_epochs:
            print(f"  {label} early stopping at epoch {epoch}; best epoch={best_epoch}")
            stop_reason = "adam_early_stopping"
            break

    if best_state is None:
        raise RuntimeError(f"{label} did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    lbfgs_steps = int(options.get("lbfgs_max_iter", 0))
    if lbfgs_steps:
        # Use training rows only. Validation is consulted after each accepted
        # optimizer step, never inside the objective or line search.
        if curves is None:
            tensors = getattr(train_loader.dataset, "tensors", None)
            if tensors is None or len(tensors) != 2:
                raise ValueError("L-BFGS requires the training TensorDataset")
            train_x, train_y = (value.to(device) for value in tensors)
            if not len(train_x):
                raise ValueError("L-BFGS received no training rows")
        parameters = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
        regularized = [(p, float(group.get("weight_decay", 0.)))
                       for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
        local = torch.optim.LBFGS(parameters,
            lr=float(options.get("lbfgs_learning_rate", .5)), max_iter=1,
            history_size=int(options.get("lbfgs_history_size", 20)), line_search_fn="strong_wolfe")
        stale_local = 0
        print(f"  {label} L-BFGS refinement: at most {lbfgs_steps} steps from best Adam weights")
        for step in range(1, lbfgs_steps + 1):
            model.train()
            if not lf_only:
                model.lfnn.eval()

            def closure():
                local.zero_grad(set_to_none=True)
                if curves is not None:
                    objective = _curve_objective(model, curves, "train", peak_weight, peak_db_scale)
                else:
                    prediction = model.forward_lf(train_x) if lf_only else model(train_x)
                    objective = loss_fn(prediction, train_y)
                # Coupled L2 is the objective corresponding to Adam's existing
                # weight_decay convention, including the same parameter set.
                for parameter, decay in regularized:
                    if decay:
                        objective = objective + .5 * decay * parameter.square().sum()
                if not torch.isfinite(objective):
                    raise FloatingPointError(f"{label} non-finite L-BFGS objective")
                objective.backward()
                return objective

            local.step(closure)
            model.eval()
            with torch.no_grad():
                if curves is not None:
                    training_loss = float(_curve_objective(model, curves, "train", peak_weight, peak_db_scale))
                    validation_loss = float(_curve_objective(model, curves, "validation", peak_weight, peak_db_scale))
                else:
                    prediction = model.forward_lf(train_x) if lf_only else model(train_x)
                    training_loss = float(loss_fn(prediction, train_y))
            if curves is None:
                validation_loss = _mean_loss(model, validation_loader, loss_fn, device, lf_only)
            if not np.isfinite([training_loss, validation_loss]).all():
                raise FloatingPointError(f"{label} non-finite L-BFGS metrics")
            train_history.append(training_loss)
            validation_history.append(validation_loss)
            learning_rates.append(float(local.param_groups[0]["lr"]))
            stages.append("lbfgs")
            if validation_loss < best_loss - min_delta:
                best_loss, best_epoch, best_stage = validation_loss, len(validation_history), "lbfgs"
                best_state = copy.deepcopy(model.state_dict())
                stale_local = 0
            else:
                stale_local += 1
            if step == 1 or step % 25 == 0:
                print(f"  {label} L-BFGS step {step}/{lbfgs_steps}: train={training_loss:.6f}, val={validation_loss:.6f}")
            if stale_local >= patience:
                stop_reason = "lbfgs_early_stopping"
                break
        else:
            stop_reason = "lbfgs_budget"
        model.load_state_dict(best_state)
    return TrainingResult(train_history, validation_history, best_epoch, best_loss,
                          learning_rates, stages, best_stage, stop_reason, objective_kind)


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
    options: Optional[Mapping] = None,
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
        options=options,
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
    options: Optional[Mapping] = None,
    curve_data=None,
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
        options=options,
        curve_data=curve_data,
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
