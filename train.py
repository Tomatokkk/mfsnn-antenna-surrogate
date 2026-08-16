"""Run the complete fake-simulator MFSNN workflow.

Usage:
    python train.py
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mfsnn.config import ExperimentConfig
from mfsnn.data import (
    INPUT_COLUMNS,
    TARGET_COLUMNS,
    StandardScaler,
    make_loader,
    save_datasets,
    select_designs,
    split_design_ids,
)
from mfsnn.models import MFSNN
from mfsnn.plotting import plot_prediction_curve, plot_training_history
from mfsnn.sampling import generate_and_save_design_points
from mfsnn.simulators import FakeSimulator
from mfsnn.training import (
    choose_device,
    predict,
    regression_metrics,
    set_seed,
    train_hf_branches,
    train_lfnn,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the minimal MFSNN antenna surrogate")
    parser.add_argument("--n-designs", type=int, default=120, help="number of LF LHS designs")
    parser.add_argument("--n-hf-designs", type=int, default=40, help="nested HF design count")
    parser.add_argument("--lf-epochs", type=int, default=300)
    parser.add_argument("--hf-epochs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def frame_arrays(frame: pd.DataFrame, x_scaler: StandardScaler, y_scaler: StandardScaler):
    x = x_scaler.transform(frame[INPUT_COLUMNS].to_numpy())
    y = y_scaler.transform(frame[TARGET_COLUMNS].to_numpy())
    return x, y


def serializable_config(config: ExperimentConfig):
    state = asdict(config)
    for key in ("data_dir", "samples_dir", "output_dir"):
        state[key] = str(state[key])
    return state


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        seed=args.seed,
        n_designs=args.n_designs,
        n_hf_designs=args.n_hf_designs,
        lf_epochs=args.lf_epochs,
        hf_epochs=args.hf_epochs,
    )
    config.validate()
    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Latin hypercube sampling")
    designs = generate_and_save_design_points(
        config.n_designs,
        config.design_bounds,
        config.samples_dir / "design_points.csv",
        config.seed,
    )

    # HF points are a nested, space-filling subset of the LF LHS points.
    rng = np.random.default_rng(config.seed + 1)
    hf_design_ids = np.sort(rng.choice(designs.design_id, config.n_hf_designs, replace=False))
    frequencies = np.linspace(*config.frequency_range_ghz, config.n_frequencies)

    print("[2/6] Generating correlated LF/HF datasets with FakeSimulator")
    lf_frame, hf_frame = save_datasets(
        designs, hf_design_ids, frequencies, FakeSimulator(), config.data_dir
    )

    # HF split is grouped by complete antenna designs. The LF model excludes HF
    # test designs too, making the reported result a genuine unseen-design test.
    split = split_design_ids(
        hf_design_ids, config.train_fraction, config.validation_fraction, config.seed + 2
    )
    hf_train = select_designs(hf_frame, split["train"])
    hf_validation = select_designs(hf_frame, split["validation"])
    hf_test = select_designs(hf_frame, split["test"])

    hf_holdout_ids = np.concatenate((split["validation"], split["test"]))
    lf_train_pool = lf_frame[~lf_frame.design_id.isin(hf_holdout_ids)]
    lf_validation_ids = rng.choice(
        lf_train_pool.design_id.unique(),
        max(2, int(0.12 * lf_train_pool.design_id.nunique())),
        replace=False,
    )
    lf_train = lf_train_pool[~lf_train_pool.design_id.isin(lf_validation_ids)].reset_index(drop=True)
    lf_validation = select_designs(lf_train_pool, lf_validation_ids)

    x_scaler = StandardScaler.fit(lf_train[INPUT_COLUMNS].to_numpy())
    lf_y_scaler = StandardScaler.fit(lf_train[TARGET_COLUMNS].to_numpy())
    hf_y_scaler = StandardScaler.fit(hf_train[TARGET_COLUMNS].to_numpy())

    lf_train_x, lf_train_y = frame_arrays(lf_train, x_scaler, lf_y_scaler)
    lf_val_x, lf_val_y = frame_arrays(lf_validation, x_scaler, lf_y_scaler)
    hf_train_x, hf_train_y = frame_arrays(hf_train, x_scaler, hf_y_scaler)
    hf_val_x, hf_val_y = frame_arrays(hf_validation, x_scaler, hf_y_scaler)

    lf_train_loader = make_loader(
        lf_train_x, lf_train_y, config.batch_size, True, config.seed
    )
    lf_val_loader = make_loader(lf_val_x, lf_val_y, config.batch_size, False, config.seed)
    hf_train_loader = make_loader(
        hf_train_x, hf_train_y, config.batch_size, True, config.seed + 1
    )
    hf_val_loader = make_loader(hf_val_x, hf_val_y, config.batch_size, False, config.seed)

    device = choose_device()
    model = MFSNN(lf_hidden=config.lf_hidden, hf_hidden=config.hf_hidden).to(device)
    print(f"[3/6] Step 1 - training LFNN on {len(lf_train):,} rows ({device})")
    lf_result = train_lfnn(
        model,
        lf_train_loader,
        lf_val_loader,
        config.lf_learning_rate,
        config.weight_decay,
        config.lf_epochs,
        config.patience,
        config.min_delta,
        device,
    )

    print("[4/6] Step 2 - freezing LFNN")
    model.freeze_lfnn()
    assert all(not parameter.requires_grad for parameter in model.lfnn.parameters())

    print(f"[5/6] Step 3 - training nonlinear HFNN1 + linear HFNN2 on {len(hf_train):,} rows")
    hf_result = train_hf_branches(
        model,
        hf_train_loader,
        hf_val_loader,
        config.hf_learning_rate,
        config.weight_decay,
        config.hf_epochs,
        config.patience,
        config.min_delta,
        device,
    )

    print("[6/6] Step 4 - evaluating the combined MFSNN")
    hf_test_x = x_scaler.transform(hf_test[INPUT_COLUMNS].to_numpy())
    prediction_standardized = predict(model, hf_test_x, device)
    prediction = hf_y_scaler.inverse_transform(prediction_standardized)
    truth = hf_test[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    metrics = regression_metrics(truth, prediction)
    metrics.update(
        {
            "test_design_ids": split["test"].tolist(),
            "test_rows": len(hf_test),
            "lf_best_epoch": lf_result.best_epoch,
            "hf_best_epoch": hf_result.best_epoch,
        }
    )

    prediction_frame = hf_test[["design_id", *INPUT_COLUMNS, *TARGET_COLUMNS]].copy()
    prediction_frame[["PredReS11", "PredImS11"]] = prediction
    prediction_frame.to_csv(config.output_dir / "test_predictions.csv", index=False)
    plotted_design_id = plot_prediction_curve(
        hf_test, prediction, config.output_dir / "hf_prediction_curves.png"
    )
    metrics["plotted_design_id"] = plotted_design_id
    plot_training_history(
        lf_result, hf_result, config.output_dir / "training_history.png"
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_scaler": x_scaler.state_dict(),
        "lf_target_scaler": lf_y_scaler.state_dict(),
        "hf_target_scaler": hf_y_scaler.state_dict(),
        "config": serializable_config(config),
        "input_columns": INPUT_COLUMNS,
        "target_columns": TARGET_COLUMNS,
    }
    torch.save(checkpoint, config.output_dir / "mfsnn_model.pt")
    with (config.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print("\nTest metrics (physical Re/Im S11 units)")
    print(f"  RMSE overall : {metrics['rmse']:.6f}")
    print(f"  MAE overall  : {metrics['mae']:.6f}")
    print(f"  RMSE Re/Im   : {metrics['rmse_per_output'][0]:.6f} / {metrics['rmse_per_output'][1]:.6f}")
    print(f"  MAE  Re/Im   : {metrics['mae_per_output'][0]:.6f} / {metrics['mae_per_output'][1]:.6f}")
    print(f"Artifacts saved in: {config.output_dir.resolve()}")


if __name__ == "__main__":
    main()
