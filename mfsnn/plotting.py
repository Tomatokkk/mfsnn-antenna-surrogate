"""Non-interactive plots for test curves and training histories."""

import os
from pathlib import Path

# Keep Matplotlib's cache inside the repository. This works in restricted
# containers and avoids relying on a writable desktop home directory.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_prediction_curve(
    test_frame: pd.DataFrame,
    prediction: np.ndarray,
    output_path: Path,
    title_prefix: str = "Held-out HF response",
) -> object:
    """Plot one complete held-out frequency sweep and return its design id."""
    design_id = test_frame["design_id"].iloc[0]
    mask = test_frame["design_id"].to_numpy() == design_id
    curve = test_frame.loc[mask].sort_values("frequency")
    curve_prediction = prediction[mask][np.argsort(test_frame.loc[mask, "frequency"].to_numpy())]

    figure, axes = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True)
    labels = (("ReS11", "Re(S11)"), ("ImS11", "Im(S11)"))
    for index, (column, ylabel) in enumerate(labels):
        axes[index].plot(
            curve["frequency"], curve[column], color="black", linewidth=2, label="True HF"
        )
        axes[index].plot(
            curve["frequency"],
            curve_prediction[:, index],
            color="#d62728",
            linestyle="--",
            linewidth=1.8,
            label="MFSNN prediction",
        )
        axes[index].set_ylabel(ylabel)
        axes[index].grid(alpha=0.25)
        axes[index].legend()
    axes[-1].set_xlabel("Frequency (GHz)")
    figure.suptitle(f"{title_prefix} — design {design_id}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return design_id


def plot_training_history(lf_result, hf_result, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, result, title in zip(axes, (lf_result, hf_result), ("Step 1: LFNN", "Step 3: HFNNs")):
        axis.semilogy(result.train_loss, label="Train")
        axis.semilogy(result.validation_loss, label="Validation")
        axis.axvline(result.best_epoch - 1, color="gray", linestyle=":", label="Best epoch")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Training objective")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
