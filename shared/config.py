"""JSON configuration loader shared by the CST collector and trainer."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Union


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "antenna1_cpw_slot",
        "workspace": "runs/antenna1_smoke",
        "seed": 42,
    },
    "cst": {
        "install_dir": "D:\\cst2025",
        "keep_projects": True,
        "visible": True,
    },
    "antenna": {
        "type": "cpw_slot_dipole",
        "variables": {
            "W": [5.0, 10.0],
            "L": [28.0, 50.0],
        },
        "fixed": {
            "feed_width": 0.5,
            "feed_gap": 4.0,
            "substrate_thickness": 1.6,
            "epsilon_r": 4.4,
            "loss_tangent": 0.02,
            "board_width": 130.0,
            "board_length": 80.0,
            "metal_thickness": 0.035,
            "port_ground_margin": 4.0,
        },
    },
    "frequency": {
        "start_ghz": 2.0,
        "stop_ghz": 2.7,
        "export_points": 71,
        "training_points": 10,
    },
    "sampling": {
        "lf_designs": 6,
        "hf_designs": 2,
        "test_designs": 2,
    },
    "fidelity": {
        "lf": {
            "lines_per_wavelength": 8,
            "minimum_step_number": 8,
            "ratio_limit": 20,
            "steady_state_db": -25,
            "mesh_adaptation": False,
            "lossy_material": False,
        },
        "hf": {
            "lines_per_wavelength": 25,
            "minimum_step_number": 20,
            "ratio_limit": 10,
            "steady_state_db": -40,
            "mesh_adaptation": False,
            "lossy_material": True,
        },
    },
    "transfer": {
        "mode": "none",
        "shared_directory": "C:\\mfsnn-exchange",
        "scp": {
            "host": "",
            "port": 22,
            "username": "",
            "remote_directory": "/data/mfsnn/incoming",
            "identity_file": "",
        },
    },
    "training": {
        "lf_hidden": [64, 64, 32],
        "hf_hidden": [64, 32],
        "batch_size": 256,
        "lf_learning_rate": 0.001,
        "hf_learning_rate": 0.0008,
        "weight_decay": 0.00001,
        "lf_epochs": 300,
        "hf_epochs": 400,
        "patience": 35,
        "min_delta": 0.000001,
        "train_fraction": 0.7,
        "validation_fraction": 0.15,
    },
}


def _merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(dict(result[key]), value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        supplied = json.load(handle)
    config = _merge(DEFAULT_CONFIG, supplied)
    config["_config_path"] = str(path)
    config["_project_root"] = str(path.parent.parent.resolve())
    validate_config(config)
    return config


def save_config(config: Mapping[str, Any], path: Union[str, Path]) -> None:
    clean = {key: value for key, value in config.items() if not key.startswith("_")}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(clean, handle, indent=2, ensure_ascii=False)


def workspace_path(config: Mapping[str, Any]) -> Path:
    workspace = Path(config["project"]["workspace"])
    if not workspace.is_absolute():
        workspace = Path(config["_project_root"]) / workspace
    return workspace.resolve()


def validate_config(config: Mapping[str, Any]) -> None:
    variables = config["antenna"]["variables"]
    if set(variables) != {"W", "L"}:
        raise ValueError("Antenna 1 requires exactly the W and L design variables")
    for name, bounds in variables.items():
        if len(bounds) != 2 or float(bounds[0]) >= float(bounds[1]):
            raise ValueError(f"Invalid bounds for {name}: {bounds}")
    frequency = config["frequency"]
    if float(frequency["start_ghz"]) >= float(frequency["stop_ghz"]):
        raise ValueError("frequency.start_ghz must be smaller than stop_ghz")
    if int(frequency["export_points"]) < 3:
        raise ValueError("At least 3 exported frequency points are required")
    if int(frequency["training_points"]) > int(frequency["export_points"]):
        raise ValueError("training_points cannot exceed export_points")
    sampling = config["sampling"]
    for key in ("lf_designs", "hf_designs", "test_designs"):
        if int(sampling[key]) < 1:
            raise ValueError(f"sampling.{key} must be positive")
    if config["transfer"]["mode"] not in {"none", "shared_folder", "scp"}:
        raise ValueError("transfer.mode must be none, shared_folder, or scp")
