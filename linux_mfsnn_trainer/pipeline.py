"""Configuration-driven two-stage MFSNN training for CST campaign data."""

from __future__ import annotations

import json
import hashlib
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
from shared.config import initialize_workspace, variable_names


# Backward-compatible public constant for the paper's first antenna.  Training
# itself derives these columns from the selected antenna recipe.
INPUT_COLUMNS = ["Rx", "Ry", "Gx", "Gy", "frequency"]
TARGET_COLUMNS = ["ReS11", "ImS11"]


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
        "antenna_fingerprint": hashlib.sha256(antenna_payload).hexdigest(),
        "model_version": digest.hexdigest(),
        "trained_at": datetime.fromtimestamp(
            source.stat().st_mtime, tz=timezone.utc
        ).astimezone().isoformat(timespec="seconds"),
        "validation_rmse": metrics.get("rmse"),
        "validation_mae": metrics.get("mae"),
        "training_summary": training_summary,
        "model_domain": checkpoint.get("model_domain"),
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
    if frame[list(required - {"design_id"})].isna().any().any():
        raise ValueError(f"{label} dataset contains NaN values")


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


def train_campaign(config: Mapping) -> dict:
    input_columns = [*variable_names(config), "frequency"]
    layout = initialize_workspace(config)
    dataset_dir = layout["datasets"]
    lf_path = dataset_dir / "lf_dataset.csv"
    hf_path = dataset_dir / "hf_dataset.csv"
    test_path = dataset_dir / "test_dataset.csv"
    for path in (lf_path, hf_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"Required CST dataset not found: {path}")

    lf_frame = pd.read_csv(lf_path)
    hf_frame = pd.read_csv(hf_path)
    test_frame = pd.read_csv(test_path)
    _validate_frame(lf_frame, "LF", input_columns)
    _validate_frame(hf_frame, "HF", input_columns)
    _validate_frame(test_frame, "test", input_columns)
    if config.get("model_domain"):
        from shared.affine_domain import domain_from_config
        domain = domain_from_config(config)
        for label, frame in (("LF", lf_frame), ("HF", hf_frame), ("test", test_frame)):
            if not domain.contains(frame[domain.names].to_numpy(float)).all():
                raise ValueError(f"{label} 数据包含耦合域以外的结构，不能混入该降维模型")
    _validate_design_count(lf_frame, "LF", config["sampling"]["lf_designs"])
    _validate_design_count(hf_frame, "HF", config["sampling"]["hf_designs"])
    _validate_design_count(test_frame, "test", config["sampling"]["test_designs"])
    training_points = int(config["frequency"]["training_points"])
    lf_frame = _uniform_frequency_subset(lf_frame, training_points)
    hf_frame = _uniform_frequency_subset(hf_frame, training_points)
    settings = config["training"]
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
    )
    print("Step 4/4: evaluate independent HF test designs")
    test_x = x_scaler.transform(test_frame[input_columns].to_numpy())
    prediction_scaled = predict(model, test_x, device)
    prediction = hf_y_scaler.inverse_transform(prediction_scaled)
    truth = test_frame[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    metrics = regression_metrics(truth, prediction)
    metrics.update(
        {
            "lf_train_designs": int(lf_train.design_id.nunique()),
            "hf_train_designs": int(hf_train.design_id.nunique()),
            "test_designs": int(test_frame.design_id.nunique()),
            "test_rows": len(test_frame),
            "lf_best_epoch": lf_result.best_epoch,
            "hf_best_epoch": hf_result.best_epoch,
            "device": str(device),
        }
    )

    output_dir = layout["training"]
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = test_frame[["design_id", *input_columns, *TARGET_COLUMNS]].copy()
    predictions[["PredReS11", "PredImS11"]] = prediction
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    plotted_id = plot_prediction_curve(test_frame, prediction, output_dir / "hf_prediction_curves.png")
    metrics["plotted_design_id"] = str(plotted_id)
    plot_training_history(lf_result, hf_result, output_dir / "training_history.png")

    checkpoint = {
        "model_domain": config.get("model_domain"),
        "model_state_dict": model.state_dict(),
        "input_scaler": x_scaler.state_dict(),
        "lf_target_scaler": lf_y_scaler.state_dict(),
        "hf_target_scaler": hf_y_scaler.state_dict(),
        "input_columns": input_columns,
        "target_columns": TARGET_COLUMNS,
        "lf_hidden": list(settings["lf_hidden"]),
        "hf_hidden": list(settings["hf_hidden"]),
        "frequency": config["frequency"],
        "antenna": config["antenna"],
        "training_summary": {
            "lf_designs": int(lf_frame.design_id.nunique()),
            "hf_designs": int(hf_frame.design_id.nunique()),
            "test_designs": int(test_frame.design_id.nunique()),
            "lf_rows_used": int(len(lf_frame)),
            "hf_rows_used": int(len(hf_frame)),
            "test_rows": int(len(test_frame)),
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
    html = f"""<!doctype html>
<html lang=\"zh-CN\"><meta charset=\"utf-8\"><title>MFSNN 训练报告</title>
<style>body{{font:16px system-ui;max-width:1050px;margin:40px auto;color:#18212b}}
.cards{{display:flex;gap:18px}}.card{{background:#f4f7fb;padding:18px 25px;border-radius:12px}}
img{{max-width:100%;border:1px solid #dde3ea;border-radius:10px;margin-top:20px}}</style>
<h1>MFSNN 天线模型训练报告</h1><div class=\"cards\">
<div class=\"card\"><b>RMSE</b><br>{metrics['rmse']:.6f}</div>
<div class=\"card\"><b>MAE</b><br>{metrics['mae']:.6f}</div>
<div class=\"card\"><b>HF 测试结构</b><br>{metrics['test_designs']}</div></div>
<h2>真实 HF 与 MFSNN 预测</h2><img src=\"hf_prediction_curves.png\">
<h2>训练过程</h2><img src=\"training_history.png\"></html>"""
    (output_dir / "report.html").write_text(html, encoding="utf-8")


def load_model(checkpoint_path: Union[str, Path], device=None):
    device = device or choose_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MFSNN(
        input_dim=len(checkpoint["input_columns"]),
        lf_hidden=checkpoint["lf_hidden"],
        hf_hidden=checkpoint["hf_hidden"],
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
