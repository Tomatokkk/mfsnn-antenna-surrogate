"""Configuration-driven two-stage MFSNN training for CST campaign data."""

from __future__ import annotations

import json
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Union

import numpy as np
import pandas as pd
import torch

from mfsnn.data import StandardScaler, make_loader
from mfsnn.models import MFSNN
from mfsnn.plotting import plot_prediction_curve, plot_training_history
from mfsnn.training import (
    choose_device,
    predict,
    regression_metrics,
    set_seed,
    train_hf_branches,
    train_lfnn,
)
from shared.config import (
    initialize_workspace, variable_names, antenna_content_fingerprint, independent_test_required,
)


# Backward-compatible public constant for the paper's first antenna.  Training
# itself derives these columns from the selected antenna recipe.
INPUT_COLUMNS = ["Rx", "Ry", "Gx", "Gy", "frequency"]
TARGET_COLUMNS = ["ReS11", "ImS11"]

MODEL_OPTION_DEFAULTS = {
    "activation": "tanh", "negative_slope": 0.01, "initialization": "default",
    "frequency_features": [],
}
TRAINING_OPTION_DEFAULTS = {
    **MODEL_OPTION_DEFAULTS,
    "lr_scheduler_patience": 0, "lr_scheduler_factor": 0.5,
    "min_learning_rate": 1e-6, "min_epochs": 0,
    "lbfgs_max_iter": 0, "lbfgs_history_size": 20, "lbfgs_learning_rate": 0.5,
    "hf_band_peak_weight": 0.0, "hf_peak_db_scale": 6.0,
}


def _model_options(settings: Mapping) -> dict:
    options = {key: settings.get(key, value) for key, value in MODEL_OPTION_DEFAULTS.items()}
    features = options["frequency_features"]
    if not isinstance(features, (list, tuple)) or any(
        isinstance(value, bool) or not isinstance(value, (float, int))
        or not np.isfinite(value) or value <= 0 for value in features
    ):
        raise ValueError("model_options.frequency_features must contain finite positive numbers")
    options["frequency_features"] = [float(value) for value in features]
    return options


def curve_quality_metrics(frame: pd.DataFrame, prediction: np.ndarray) -> dict:
    """Full-native-curve diagnostics, including the actual optimization target.

    The complex RMSE is sqrt(mean(|S_prediction - S_truth|**2)), so it is
    sqrt(2) times the component-averaged RMSE reported by regression_metrics.
    A negative worst-S11 error denotes an optimistically low prediction.
    """
    truth = frame[TARGET_COLUMNS].to_numpy(float)
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("Curve-quality prediction must match all finite native target rows")
    truth_db = 20 * np.log10(np.maximum(np.linalg.norm(truth, axis=1), 1e-12))
    prediction_db = 20 * np.log10(np.maximum(np.linalg.norm(prediction, axis=1), 1e-12))
    rows = []
    for design_id, indices in frame.groupby("design_id", sort=False).indices.items():
        indices = np.asarray(indices)
        frequencies = frame.iloc[indices].frequency.to_numpy(float)
        true_max = int(np.argmax(truth_db[indices]))
        predicted_max = int(np.argmax(prediction_db[indices]))
        true_worst, predicted_worst = float(truth_db[indices][true_max]), float(prediction_db[indices][predicted_max])
        rows.append({
            "design_id": str(design_id), "frequency_points": len(indices),
            "true_worst_s11_db": true_worst, "predicted_worst_s11_db": predicted_worst,
            "worst_s11_error_db": predicted_worst - true_worst,
            "true_worst_frequency_ghz": float(frequencies[true_max]),
            "predicted_worst_frequency_ghz": float(frequencies[predicted_max]),
        })
    errors = np.asarray([row["worst_s11_error_db"] for row in rows])
    return {
        "designs": len(rows), "rows": len(frame),
        "complex_rmse": float(np.sqrt(np.mean(np.sum((prediction - truth) ** 2, axis=1)))),
        "component_rmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
        "s11_db_rmse": float(np.sqrt(np.mean((prediction_db - truth_db) ** 2))),
        "worst_s11_mae_db": float(np.mean(np.abs(errors))),
        "worst_s11_max_abs_error_db": float(np.max(np.abs(errors))),
        "worst_s11_mean_error_db": float(np.mean(errors)),
        "per_design": rows,
    }


def _full_curve_quality(model, frame, design_ids, input_columns, x_scaler, y_scaler, device, lf_only=False):
    selected = frame[frame.design_id.isin(design_ids)].reset_index(drop=True)
    x = x_scaler.transform(selected[input_columns].to_numpy())
    if lf_only:
        model.eval()
        with torch.no_grad():
            batches = [model.forward_lf(torch.as_tensor(batch, dtype=torch.float32, device=device)).cpu().numpy()
                       for batch in np.array_split(x, max(1, int(np.ceil(len(x) / 8192))))]
        scaled = np.concatenate(batches)
    else:
        scaled = predict(model, x, device)
    prediction = y_scaler.inverse_transform(scaled)
    return curve_quality_metrics(selected, prediction)


def inspect_model_checkpoint(checkpoint_path: Union[str, Path]) -> dict:
    """Return JSON-safe model metadata without constructing the network."""
    source = Path(checkpoint_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    required = {
        "model_state_dict",
        "input_scaler",
        "hf_target_scaler",
        "input_columns",
        "frequency",
        "antenna",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Invalid MFSNN checkpoint; missing keys: {sorted(missing)}")
    design_columns = [name for name in checkpoint["input_columns"] if name != "frequency"]
    bounds = {}
    for name in design_columns:
        supplied = checkpoint["antenna"].get("variables", {}).get(name)
        limits = supplied.get("bounds") if isinstance(supplied, Mapping) else supplied
        if limits:
            bounds[name] = [float(limits[0]), float(limits[1])]
    antenna_payload = json.dumps(
        checkpoint["antenna"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    metrics = {}
    metrics_path = source.with_name("metrics.json")
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            metrics = {}
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    training_summary = dict(checkpoint.get("training_summary", {}))
    for source_key, target_key in (
        ("lf_train_designs", "lf_designs"),
        ("hf_train_designs", "hf_designs"),
        ("test_designs", "test_designs"),
    ):
        if target_key not in training_summary and source_key in metrics:
            training_summary[target_key] = metrics[source_key]
    dataset_dir = source.parents[2] / "data" / "datasets" if len(source.parents) > 2 else None
    if dataset_dir is not None:
        for filename, key in (
            ("lf_dataset.csv", "lf_designs"),
            ("hf_dataset.csv", "hf_designs"),
            ("test_dataset.csv", "test_designs"),
        ):
            if key == "test_designs" and checkpoint.get("evaluation", {}).get("mode") == "internal_validation_only":
                continue
            path = dataset_dir / filename
            if path.exists():
                try:
                    training_summary[key] = int(
                        pd.read_csv(path, usecols=["design_id"])["design_id"].nunique()
                    )
                except (OSError, ValueError, KeyError):
                    pass
    return {
        "schema_version": 1,
        "model_path": str(source),
        "design_columns": design_columns,
        "input_columns": list(checkpoint["input_columns"]),
        "target_columns": list(checkpoint.get("target_columns", TARGET_COLUMNS)),
        "bounds": bounds,
        "frequency": dict(checkpoint["frequency"]),
        "lf_hidden": list(checkpoint["lf_hidden"]),
        "hf_hidden": list(checkpoint["hf_hidden"]),
        "model_options": _model_options(checkpoint.get("model_options", {})),
        "training_settings": checkpoint.get("training_settings"),
        "hf_loss_recipe": checkpoint.get("hf_loss_recipe"),
        "antenna_fingerprint": hashlib.sha256(antenna_payload).hexdigest(),
        "antenna_content_fingerprint": antenna_content_fingerprint(checkpoint['antenna']),
        "model_version": digest.hexdigest(),
        "trained_at": datetime.fromtimestamp(
            source.stat().st_mtime, tz=timezone.utc
        ).astimezone().isoformat(timespec="seconds"),
        "validation_rmse": metrics.get("rmse"),
        "validation_mae": metrics.get("mae"),
        "training_summary": training_summary,
        "model_domain": checkpoint.get("model_domain"),
        "fidelity": checkpoint.get("fidelity"),
        "dataset_versions": checkpoint.get("dataset_versions"),
        "evaluation": checkpoint.get("evaluation"),
    }


def _split_designs(frame: pd.DataFrame, validation_fraction: float, seed: int):
    ids = frame["design_id"].drop_duplicates().to_numpy()
    if len(ids) == 0:
        raise ValueError("Dataset contains no designs")
    if len(ids) == 1:
        return frame.reset_index(drop=True), frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    ids = rng.permutation(ids)
    n_validation = max(1, int(round(len(ids) * validation_fraction)))
    n_validation = min(n_validation, len(ids) - 1)
    validation_ids = ids[:n_validation]
    return (
        frame[~frame.design_id.isin(validation_ids)].reset_index(drop=True),
        frame[frame.design_id.isin(validation_ids)].reset_index(drop=True),
    )


def _arrays(frame, input_columns, x_scaler, y_scaler):
    return (
        x_scaler.transform(frame[input_columns].to_numpy()),
        y_scaler.transform(frame[TARGET_COLUMNS].to_numpy()),
    )


def _validate_frame(frame: pd.DataFrame, label: str, input_columns) -> None:
    required = {"design_id", *input_columns, *TARGET_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} dataset is missing columns: {sorted(missing)}")
    if frame.empty or frame.design_id.isna().any():
        raise ValueError(f"{label} dataset contains missing design identifiers")
    if not np.isfinite(frame[list(required - {"design_id"})].to_numpy(float)).all():
        raise ValueError(f"{label} dataset contains non-finite values")
    design_columns = [name for name in input_columns if name != "frequency"]
    for _, curve in frame.groupby("design_id", sort=False):
        if curve[design_columns].nunique().gt(1).any():
            raise ValueError(f"{label} dataset changes physical parameters within one design")
        f = np.sort(curve.frequency.to_numpy(float))
        if len(f) < 3 or np.any(np.diff(f) <= 0):
            raise ValueError(f"{label} dataset contains an incomplete or duplicated frequency curve")


def _validate_design_count(frame: pd.DataFrame, label: str, expected: int) -> None:
    actual = int(frame["design_id"].nunique())
    if actual != int(expected):
        raise ValueError(
            f"{label} dataset contains {actual} designs, but configuration requires {int(expected)}"
        )


def _uniform_frequency_subset(frame: pd.DataFrame, n_points: int) -> pd.DataFrame:
    """Keep an equal-position subset of every complete frequency curve."""
    curves = []
    for _, curve in frame.groupby("design_id", sort=False):
        curve = curve.sort_values("frequency").reset_index(drop=True)
        if n_points >= len(curve):
            curves.append(curve)
            continue
        indices = np.rint(np.linspace(0, len(curve) - 1, n_points)).astype(int)
        curves.append(curve.iloc[np.unique(indices)])
    return pd.concat(curves, ignore_index=True)


def build_hf_curve_context(
    full_frame: pd.DataFrame, train_design_ids, validation_design_ids,
    input_columns, x_scaler, hf_y_scaler, training_points: int,
) -> dict:
    """Preserve complete HF curves for a per-design full-band peak objective.

    The base complex MSE still uses the same equal-position frequency subset
    as the legacy point-wise loader. Validation curves remain a separate tensor;
    they are never included in the training objective or its gradients.
    """
    _validate_frame(full_frame, "HF peak-objective", input_columns)
    train_ids, validation_ids = list(train_design_ids), list(validation_design_ids)
    if not train_ids or not validation_ids:
        raise ValueError("HF peak objective requires nonempty fit and validation design groups")
    if len(set(train_ids)) != len(train_ids) or len(set(validation_ids)) != len(validation_ids):
        raise ValueError("HF peak objective design groups contain duplicated identifiers")
    if set(train_ids) & set(validation_ids):
        raise ValueError("HF peak objective fit and validation design groups overlap")
    if isinstance(training_points, bool) or int(training_points) != training_points or training_points < 1:
        raise ValueError("HF peak objective training_points must be a positive integer")
    reference_grid = None
    tensors = {}
    for label, design_ids in (("train", train_ids), ("validation", validation_ids)):
        inputs, targets = [], []
        for design_id in design_ids:
            curve = full_frame.loc[full_frame.design_id == design_id].sort_values("frequency")
            if curve.empty:
                raise ValueError(f"HF peak objective is missing design {design_id!r}")
            grid = curve.frequency.to_numpy(float)
            if reference_grid is None:
                reference_grid = grid
            elif not np.array_equal(grid, reference_grid):
                raise ValueError("HF peak objective requires one identical complete frequency grid per design")
            x, y = _arrays(curve, input_columns, x_scaler, hf_y_scaler)
            inputs.append(x)
            targets.append(y)
        tensors[f"{label}_x"] = np.stack(inputs).astype(np.float32)
        tensors[f"{label}_y"] = np.stack(targets).astype(np.float32)
    n_points = len(reference_grid)
    mse_indices = np.arange(n_points) if training_points >= n_points else np.unique(
        np.rint(np.linspace(0, n_points - 1, int(training_points))).astype(int))
    tensors.update({
        "target_mean": np.asarray(hf_y_scaler.mean, dtype=np.float32).copy(),
        "target_scale": np.asarray(hf_y_scaler.scale, dtype=np.float32).copy(),
        "mse_indices": mse_indices,
        "frequency_grid": reference_grid.copy(),
        "train_design_ids": train_ids, "validation_design_ids": validation_ids,
    })
    return tensors


def train_campaign(config: Mapping) -> dict:
    test_required = independent_test_required(config)
    input_columns = [*variable_names(config), "frequency"]
    layout = initialize_workspace(config)
    dataset_dir = layout["datasets"]
    lf_path = dataset_dir / "lf_dataset.csv"
    hf_path = dataset_dir / "hf_dataset.csv"
    test_path = dataset_dir / "test_dataset.csv"
    dataset_paths = [lf_path, hf_path]
    if test_required:
        dataset_paths.append(test_path)
    for path in dataset_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required CST dataset not found: {path}")

    lf_frame = pd.read_csv(lf_path)
    hf_frame = pd.read_csv(hf_path)
    test_frame = pd.read_csv(test_path) if test_required else None
    _validate_frame(lf_frame, "LF", input_columns)
    _validate_frame(hf_frame, "HF", input_columns)
    if test_required:
        _validate_frame(test_frame, "test", input_columns)
    physical_columns = [name for name in input_columns if name != "frequency"]
    def designs(frame):
        return {tuple(row) for row in np.round(frame[physical_columns].drop_duplicates().to_numpy(float), 12)}
    if test_required and designs(test_frame) & (designs(lf_frame) | designs(hf_frame)):
        raise ValueError("Independent HF test structures overlap training structures")
    dataset_versions = {}
    for path in dataset_paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b""):
                digest.update(chunk)
        dataset_versions[path.name] = digest.hexdigest()
    if config.get("model_domain"):
        from shared.affine_domain import domain_from_config
        domain = domain_from_config(config)
        domain_frames = [("LF", lf_frame), ("HF", hf_frame)]
        if test_required:
            domain_frames.append(("test", test_frame))
        for label, frame in domain_frames:
            if not domain.contains(frame[domain.names].to_numpy(float)).all():
                raise ValueError(f"{label} 数据包含耦合域以外的结构，不能混入该降维模型")
    _validate_design_count(lf_frame, "LF", config["sampling"]["lf_designs"])
    _validate_design_count(hf_frame, "HF", config["sampling"]["hf_designs"])
    if test_required:
        _validate_design_count(test_frame, "test", config["sampling"]["test_designs"])
    lf_full_frame, hf_full_frame = lf_frame, hf_frame
    training_points = int(config["frequency"]["training_points"])
    lf_frame = _uniform_frequency_subset(lf_frame, training_points)
    hf_frame = _uniform_frequency_subset(hf_frame, training_points)
    settings = config["training"]
    training_settings = {**TRAINING_OPTION_DEFAULTS, **dict(settings)}
    model_options = _model_options(settings)
    seed = int(config["project"]["seed"])
    set_seed(seed)

    lf_train, lf_validation = _split_designs(
        lf_frame, float(settings["validation_fraction"]), seed + 11
    )
    hf_train, hf_validation = _split_designs(
        hf_frame, float(settings["validation_fraction"]), seed + 23
    )
    x_scaler = StandardScaler.fit(lf_train[input_columns].to_numpy())
    lf_y_scaler = StandardScaler.fit(lf_train[TARGET_COLUMNS].to_numpy())
    hf_y_scaler = StandardScaler.fit(hf_train[TARGET_COLUMNS].to_numpy())

    lf_train_x, lf_train_y = _arrays(lf_train, input_columns, x_scaler, lf_y_scaler)
    lf_val_x, lf_val_y = _arrays(lf_validation, input_columns, x_scaler, lf_y_scaler)
    hf_train_x, hf_train_y = _arrays(hf_train, input_columns, x_scaler, hf_y_scaler)
    hf_val_x, hf_val_y = _arrays(hf_validation, input_columns, x_scaler, hf_y_scaler)
    curve_context = None
    hf_peak_weight = float(settings.get("hf_band_peak_weight", 0.0))
    if hf_peak_weight > 0:
        curve_context = build_hf_curve_context(
            hf_full_frame, hf_train.design_id.drop_duplicates(), hf_validation.design_id.drop_duplicates(),
            input_columns, x_scaler, hf_y_scaler, training_points)
    hf_loss_recipe = {
        "name": "standardized_complex_mse_plus_band_peak_db" if curve_context is not None else "standardized_complex_mse",
        "base_mse": "mean squared error of standardized ReS11/ImS11 on the configured uniform frequency subset",
        "peak_term": ("weight * mean(((max_f predicted S11_dB - max_f true S11_dB) / db_scale)^2)"
                      if curve_context is not None else "disabled"),
        "hf_band_peak_weight": hf_peak_weight,
        "hf_peak_db_scale": float(settings.get("hf_peak_db_scale", 6.0)),
        "peak_squared_magnitude_floor": 1e-12,
        "base_mse_frequency_points": len(hf_train[hf_train.design_id == hf_train.design_id.iloc[0]]),
        "peak_frequency_points": int(curve_context["train_x"].shape[1]) if curve_context is not None else 0,
        "hf_training_peak_rows": int(np.prod(curve_context["train_x"].shape[:2])) if curve_context is not None else 0,
        "hf_validation_peak_rows": int(np.prod(curve_context["validation_x"].shape[:2])) if curve_context is not None else 0,
        "validation_role": "early-stopping score only; no validation gradients",
        "paper_loss_reproduction": False,
    }
    batch_size = int(settings["batch_size"])
    loaders = {
        "lf_train": make_loader(lf_train_x, lf_train_y, batch_size, True, seed),
        "lf_val": make_loader(lf_val_x, lf_val_y, batch_size, False, seed),
        "hf_train": make_loader(hf_train_x, hf_train_y, batch_size, True, seed + 1),
        "hf_val": make_loader(hf_val_x, hf_val_y, batch_size, False, seed),
    }

    device = choose_device()
    model = MFSNN(
        input_dim=len(input_columns),
        lf_hidden=tuple(settings["lf_hidden"]),
        hf_hidden=tuple(settings["hf_hidden"]),
        **model_options,
    ).to(device)
    print(f"Step 1/4: train LFNN on {lf_train.design_id.nunique()} designs ({device})")
    lf_result = train_lfnn(
        model,
        loaders["lf_train"],
        loaders["lf_val"],
        float(settings["lf_learning_rate"]),
        float(settings["weight_decay"]),
        int(settings["lf_epochs"]),
        int(settings["patience"]),
        float(settings["min_delta"]),
        device,
        options=settings,
    )
    print("Step 2/4: freeze LFNN")
    model.freeze_lfnn()
    print(f"Step 3/4: train HFNN1 + HFNN2 on {hf_train.design_id.nunique()} HF designs")
    hf_result = train_hf_branches(
        model,
        loaders["hf_train"],
        loaders["hf_val"],
        float(settings["hf_learning_rate"]),
        float(settings["weight_decay"]),
        int(settings["hf_epochs"]),
        int(settings["patience"]),
        float(settings["min_delta"]),
        device,
        options=settings,
        curve_data=curve_context,
    )
    evaluation = {
        "mode": "independent_test" if test_required else "internal_validation_only",
        "independent_test_required": test_required,
        "independent_test_performed": test_required,
        # Running an evaluation does not certify its accuracy against a threshold.
        "independent_accuracy_certified": False,
    }
    if test_required:
        evaluation_frame = test_frame
        print("Step 4/4: evaluate independent HF test designs")
    else:
        # These same HF validation geometries selected the early-stopping epoch.
        # Evaluate their full exported curves, without calling them an independent test.
        evaluation_frame = hf_full_frame[hf_full_frame.design_id.isin(
            hf_validation.design_id.unique())].reset_index(drop=True)
        print("Step 4/4: report internal HF validation only; no independent test performed")
    evaluation_x = x_scaler.transform(evaluation_frame[input_columns].to_numpy())
    prediction_scaled = predict(model, evaluation_x, device)
    prediction = hf_y_scaler.inverse_transform(prediction_scaled)
    truth = evaluation_frame[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    metrics = regression_metrics(truth, prediction)
    metrics.update(
        {
            "lf_train_designs": int(lf_train.design_id.nunique()),
            "hf_train_designs": int(hf_train.design_id.nunique()),
            "lf_validation_designs": int(lf_validation.design_id.nunique()),
            "hf_validation_designs": int(hf_validation.design_id.nunique()),
            "test_designs": int(test_frame.design_id.nunique()) if test_required else 0,
            "test_rows": len(test_frame) if test_required else 0,
            "evaluation_designs": int(evaluation_frame.design_id.nunique()),
            "evaluation_rows": len(evaluation_frame),
            "evaluation_mode": evaluation["mode"],
            "independent_test_performed": test_required,
            "independent_accuracy_certified": False,
            "lf_best_epoch": lf_result.best_epoch,
            "hf_best_epoch": hf_result.best_epoch,
            "device": str(device),
        }
    )

    output_dir = layout["training"]
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = evaluation_frame[["design_id", *input_columns, *TARGET_COLUMNS]].copy()
    predictions[["PredReS11", "PredImS11"]] = prediction
    predictions_filename = "test_predictions.csv" if test_required else "internal_validation_predictions.csv"
    curves_filename = "hf_prediction_curves.png" if test_required else "internal_validation_curves.png"
    predictions.to_csv(output_dir / predictions_filename, index=False)
    if test_required:
        plotted_id = plot_prediction_curve(evaluation_frame, prediction, output_dir / curves_filename)
    else:
        plotted_id = plot_prediction_curve(
            evaluation_frame, prediction, output_dir / curves_filename,
            title_prefix="Internal HF validation (used for early stopping)",
        )
    metrics["plotted_design_id"] = str(plotted_id)
    plot_training_history(lf_result, hf_result, output_dir / "training_history.png")
    training_history = {"lf": asdict(lf_result), "hf": asdict(hf_result)}
    (output_dir / "training_history.json").write_text(
        json.dumps(training_history, indent=2, ensure_ascii=False), encoding="utf-8")
    training_quality = {
        "schema_version": 1,
        "frequency_grid": "all native exported points in the configured band",
        "internal_validation_used_for_early_stopping": True,
        "independent_test_performed": test_required,
        "independent_accuracy_certified": False,
        "worst_error_sign": "prediction_minus_truth; negative means optimistic",
        "hf_loss_recipe": hf_loss_recipe,
        "splits": {},
    }
    for label, full_frame, split, target_scaler, lf_only in (
        ("lf_fit", lf_full_frame, lf_train, lf_y_scaler, True),
        ("lf_internal_validation", lf_full_frame, lf_validation, lf_y_scaler, True),
        ("hf_fit", hf_full_frame, hf_train, hf_y_scaler, False),
        ("hf_internal_validation", hf_full_frame, hf_validation, hf_y_scaler, False),
    ):
        training_quality["splits"][label] = _full_curve_quality(
            model, full_frame, split.design_id.unique(), input_columns,
            x_scaler, target_scaler, device, lf_only=lf_only)
    (output_dir / "training_quality.json").write_text(
        json.dumps(training_quality, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics["training_quality_file"] = "training_quality.json"

    checkpoint = {
        "model_domain": config.get("model_domain"),
        "fidelity": config["fidelity"],
        "dataset_versions": dataset_versions,
        "evaluation": evaluation,
        "model_state_dict": model.state_dict(),
        "input_scaler": x_scaler.state_dict(),
        "lf_target_scaler": lf_y_scaler.state_dict(),
        "hf_target_scaler": hf_y_scaler.state_dict(),
        "input_columns": input_columns,
        "target_columns": TARGET_COLUMNS,
        "lf_hidden": list(settings["lf_hidden"]),
        "hf_hidden": list(settings["hf_hidden"]),
        "model_options": model_options,
        "training_settings": training_settings,
        "hf_loss_recipe": hf_loss_recipe,
        "frequency": config["frequency"],
        "antenna": config["antenna"],
        "training_summary": {
            "lf_designs": int(lf_frame.design_id.nunique()),
            "hf_designs": int(hf_frame.design_id.nunique()),
            "test_designs": int(test_frame.design_id.nunique()) if test_required else 0,
            "lf_train_designs": int(lf_train.design_id.nunique()),
            "lf_validation_designs": int(lf_validation.design_id.nunique()),
            "hf_train_designs": int(hf_train.design_id.nunique()),
            "hf_validation_designs": int(hf_validation.design_id.nunique()),
            "lf_rows_used": int(len(lf_frame)),
            "hf_rows_used": int(len(hf_frame)),
            "test_rows": int(len(test_frame)) if test_required else 0,
            "evaluation_mode": evaluation["mode"],
            "independent_test_performed": test_required,
            "hf_loss_recipe": hf_loss_recipe,
        },
        "design_splits": {
            "lf_train": lf_train.design_id.drop_duplicates().tolist(),
            "lf_validation": lf_validation.design_id.drop_duplicates().tolist(),
            "hf_train": hf_train.design_id.drop_duplicates().tolist(),
            "hf_validation": hf_validation.design_id.drop_duplicates().tolist(),
        },
    }
    torch.save(checkpoint, output_dir / "mfsnn_model.pt")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    _write_html_report(metrics, output_dir)
    print(f"RMSE={metrics['rmse']:.6f}, MAE={metrics['mae']:.6f}")
    print(f"Artifacts: {output_dir}")
    return metrics


def _write_html_report(metrics: Mapping, output_dir: Path) -> None:
    internal_only = metrics.get("evaluation_mode") == "internal_validation_only"
    evaluation_label = "HF 内部验证结构" if internal_only else "HF 测试结构"
    evaluation_count = metrics.get("evaluation_designs", metrics["test_designs"])
    evaluation_note = ("内部验证数据用于选择早停轮次；本报告未进行独立测试，不能认证独立预测精度。"
                       if internal_only else "独立 HF 测试结构上的预测结果。")
    curves_filename = "internal_validation_curves.png" if internal_only else "hf_prediction_curves.png"
    curve_title = "内部 HF 验证与 MFSNN 预测" if internal_only else "真实 HF 与 MFSNN 预测"
    html = f"""<!doctype html>
<html lang=\"zh-CN\"><meta charset=\"utf-8\"><title>MFSNN 训练报告</title>
<style>body{{font:16px system-ui;max-width:1050px;margin:40px auto;color:#18212b}}
.cards{{display:flex;gap:18px}}.card{{background:#f4f7fb;padding:18px 25px;border-radius:12px}}
img{{max-width:100%;border:1px solid #dde3ea;border-radius:10px;margin-top:20px}}</style>
<h1>MFSNN 天线模型训练报告</h1><div class=\"cards\">
<div class=\"card\"><b>RMSE</b><br>{metrics['rmse']:.6f}</div>
<div class=\"card\"><b>MAE</b><br>{metrics['mae']:.6f}</div>
<div class=\"card\"><b>{evaluation_label}</b><br>{evaluation_count}</div></div>
<p>{evaluation_note}</p>
<h2>{curve_title}</h2><img src=\"{curves_filename}\">
<h2>训练过程</h2><img src=\"training_history.png\"></html>"""
    (output_dir / "report.html").write_text(html, encoding="utf-8")


def load_model(checkpoint_path: Union[str, Path], device=None):
    device = device or choose_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MFSNN(
        input_dim=len(checkpoint["input_columns"]),
        lf_hidden=checkpoint["lf_hidden"],
        hf_hidden=checkpoint["hf_hidden"],
        **_model_options(checkpoint.get("model_options", {})),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.freeze_lfnn()
    return model, checkpoint, device


def predict_curve(
    checkpoint_path: Union[str, Path],
    parameters: Mapping[str, float],
    output_path: Union[str, Path],
):
    model, checkpoint, device = load_model(checkpoint_path)
    frequency_settings = checkpoint["frequency"]
    frequency = np.linspace(
        float(frequency_settings["start_ghz"]),
        float(frequency_settings["stop_ghz"]),
        int(frequency_settings["export_points"]),
    )
    design_columns = [name for name in checkpoint["input_columns"] if name != "frequency"]
    missing = [name for name in design_columns if name not in parameters]
    extra = [name for name in parameters if name not in design_columns]
    if missing or extra:
        raise ValueError(
            "Prediction parameters do not match the model; missing={}, extra={}".format(
                missing, extra
            )
        )
    if checkpoint.get("model_domain"):
        from shared.affine_domain import AffineDomain
        domain = AffineDomain.from_dict(checkpoint["model_domain"])
        domain.encode([float(parameters[name]) for name in domain.names])
    bounds = checkpoint.get("antenna", {}).get("variables", {})
    for name in design_columns:
        supplied = bounds.get(name)
        limits = supplied.get("bounds") if isinstance(supplied, Mapping) else supplied
        if limits and not float(limits[0]) <= float(parameters[name]) <= float(limits[1]):
            raise ValueError(
                f"{name}={parameters[name]} is outside the training range {limits}"
            )
    columns = []
    for name in checkpoint["input_columns"]:
        if name == "frequency":
            columns.append(frequency)
        else:
            columns.append(np.full_like(frequency, float(parameters[name])))
    x = np.column_stack(columns)
    x_state = checkpoint["input_scaler"]
    y_state = checkpoint["hf_target_scaler"]
    x_scaled = (x - np.asarray(x_state["mean"])) / np.asarray(x_state["scale"])
    y_scaled = predict(model, x_scaled.astype(np.float32), device)
    y = y_scaled * np.asarray(y_state["scale"]) + np.asarray(y_state["mean"])
    result = {name: float(parameters[name]) for name in design_columns}
    result.update(
        {"frequency": frequency, "PredReS11": y[:, 0], "PredImS11": y[:, 1]}
    )
    frame = pd.DataFrame(result)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame
