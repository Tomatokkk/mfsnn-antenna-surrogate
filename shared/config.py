"""JSON configuration loader shared by the CST collector and trainer."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Union


SUPPORTED_CONFIG_SCHEMA_VERSION = 3
SUPPORTED_RECIPE_SCHEMA_VERSION = 2
PAPER_ANTENNA1_NAME = "paper_2024_antenna1_wideband_monopole"
PAPER_ANTENNA1_PHYSICS_REVISION = 2


DEFAULT_CONFIG: Dict[str, Any] = {
    "schema_version": 2,
    "project": {
        "name": "antenna1_wideband_monopole",
        "workspace": "",
        "seed": 42,
    },
    "cst": {
        "install_dir": "D:\\cst2025",
        "keep_projects": True,
        "visible": True,
    },
    "antenna": {
        "schema_version": 2,
        "name": PAPER_ANTENNA1_NAME,
        "physics_revision": PAPER_ANTENNA1_PHYSICS_REVISION,
        "type": "wideband_cpw_monopole",
        "variables": {
            "Rx": {
                "bounds": [5.0, 15.5],
                "unit": "mm",
                "description": "horizontal semi-axis of the elliptical radiator",
            },
            "Ry": {
                "bounds": [5.0, 15.5],
                "unit": "mm",
                "description": "vertical semi-axis of the elliptical radiator",
            },
            "Gx": {
                "bounds": [6.0, 11.0],
                "unit": "mm",
                "description": "width of each CPW ground section",
            },
            "Gy": {
                "bounds": [6.0, 11.0],
                "unit": "mm",
                "description": "height of the straight CPW ground section",
            },
        },
        "fixed": {
            "substrate_thickness": 1.6,
            "epsilon_r": 4.2,
            "loss_tangent": 0.02,
            "board_width": 31.0,
            "board_length": 44.3,
            "H1": 7.0,
            "w1": 3.0,
            "w0": 1.6,
            "g": 0.3,
            "metal_thickness": 0.035,
            "connection_overlap": 0.15,
            "port_air_margin_factor": 4.0,
        },
        "screening": {
            "constraints": [
                "w0/2 + g + Gx <= board_width/2",
                "Gy + H1 + g + 2*Ry <= board_length",
                "w1 <= Gx",
            ]
        },
        "geometry": {
            "schema_version": 2,
            "description": "Paper Fig. 2 CPW-fed elliptical wideband monopole",
            "materials": [
                {
                    "name": "MFSNN_Substrate",
                    "kind": "dielectric",
                    "epsilon_r": "epsilon_r",
                    "loss_tangent": "loss_tangent",
                }
            ],
            "operations": [
                {
                    "op": "brick",
                    "name": "substrate",
                    "component": "antenna",
                    "material": "MFSNN_Substrate",
                    "x": ["-board_width/2", "board_width/2"],
                    "y": [0, "board_length"],
                    "z": [0, "substrate_thickness"],
                },
                {
                    "op": "polygon",
                    "name": "left_ground",
                    "component": "antenna",
                    "material": "PEC",
                    "points": [
                        ["-(w0/2+g+Gx)", 0],
                        ["-(w0/2+g)", 0],
                        ["-(w0/2+g)", "Gy+H1"],
                        ["-(w0/2+g+Gx-w1)", "Gy+H1"],
                        ["-(w0/2+g+Gx)", "Gy"],
                    ],
                    "z": ["substrate_thickness", "substrate_thickness+metal_thickness"],
                },
                {
                    "op": "polygon",
                    "name": "right_ground",
                    "component": "antenna",
                    "material": "PEC",
                    "points": [
                        ["w0/2+g", 0],
                        ["w0/2+g+Gx", 0],
                        ["w0/2+g+Gx", "Gy"],
                        ["w0/2+g+Gx-w1", "Gy+H1"],
                        ["w0/2+g", "Gy+H1"],
                    ],
                    "z": ["substrate_thickness", "substrate_thickness+metal_thickness"],
                },
                {
                    "op": "brick",
                    "name": "feed_strip",
                    "component": "antenna",
                    "material": "PEC",
                    "x": ["-w0/2", "w0/2"],
                    "y": [0, "Gy+H1+g+connection_overlap"],
                    "z": ["substrate_thickness", "substrate_thickness+metal_thickness"],
                },
                {
                    "op": "ellipse",
                    "name": "radiator",
                    "component": "antenna",
                    "material": "PEC",
                    "center": [0, "Gy+H1+g+Ry"],
                    "diameter_x": "2*Rx",
                    "diameter_y": "2*Ry",
                    "segments": 96,
                    "z": ["substrate_thickness", "substrate_thickness+metal_thickness"],
                },
                {
                    "op": "add",
                    "target": "antenna:feed_strip",
                    "tool": "antenna:radiator",
                },
            ],
            "boundaries": {
                "xmin": "expanded open",
                "xmax": "expanded open",
                "ymin": "expanded open",
                "ymax": "expanded open",
                "zmin": "expanded open",
                "zmax": "expanded open",
            },
            "ports": [
                {
                    "kind": "waveguide",
                    "number": 1,
                    "orientation": "ymin",
                    "modes": 1,
                    "x": ["-board_width/2", "board_width/2"],
                    "y": [0, 0],
                    "z": ["-port_air_margin_factor*substrate_thickness", "(1+port_air_margin_factor)*substrate_thickness+metal_thickness"],
                }
            ],
        },
    },
    "frequency": {
        "start_ghz": 2.0,
        "stop_ghz": 10.0,
        "export_points": 121,
        "training_points": 50,
    },
    "sampling": {
        "lf_designs": 6,
        "hf_designs": 2,
        "test_designs": 2,
    },
    "evaluation": {
        "independent_test_required": True,
    },
    "fidelity": {
        "lf": {
            "lines_per_wavelength": 14,
            "minimum_step_number": 12,
            "ratio_limit": 15,
            "steady_state_db": -30,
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
    "calibration": {
        "require_before_large_batch": True,
        "large_batch_threshold": 4,
        "min_mesh_ratio": 2.0,
        "min_time_ratio": 1.2,
        "min_correlation": 0.80,
        "max_lf_abs_s11": 1.06,
        "max_hf_abs_s11": 1.02,
        "max_hf_resonance_db": -10.0,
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


def antenna_content_fingerprint(antenna: Mapping[str, Any]) -> str:
    """Recipe file location is provenance, not antenna geometry/materials."""
    content = {key: value for key, value in antenna.items() if key != 'recipe'}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def variable_specs(config: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return normalized design-variable metadata in configuration order.

    The original configs used ``"W": [5, 10]``.  Schema v2 also accepts
    ``"W": {"bounds": [5, 10], "unit": "mm", ...}`` so a paper-derived
    recipe can retain human-readable metadata without changing the sampler.
    """
    normalized: Dict[str, Dict[str, Any]] = {}
    for name, supplied in config["antenna"]["variables"].items():
        if isinstance(supplied, Mapping):
            spec = copy.deepcopy(dict(supplied))
            bounds = spec.get("bounds")
        else:
            spec = {}
            bounds = supplied
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"Invalid bounds for {name}: {bounds}")
        spec["bounds"] = [float(bounds[0]), float(bounds[1])]
        spec.setdefault("unit", "mm")
        normalized[str(name)] = spec
    return normalized


def variable_bounds(config: Mapping[str, Any]) -> Dict[str, tuple[float, float]]:
    return {
        name: (float(spec["bounds"][0]), float(spec["bounds"][1]))
        for name, spec in variable_specs(config).items()
    }


def variable_names(config: Mapping[str, Any]) -> list[str]:
    return list(variable_specs(config))


def independent_test_required(config: Mapping[str, Any]) -> bool:
    """Independent HF testing is required unless explicitly disabled.

    Collection-only experiments can reserve their HF budget for an internal
    train/validation split.  Missing fields preserve the historical test-set
    requirement; strings and integers must not silently disable it.
    """
    evaluation = config.get("evaluation", {})
    if not isinstance(evaluation, Mapping):
        raise ValueError("evaluation must be an object")
    required = evaluation.get("independent_test_required", True)
    if not isinstance(required, bool):
        raise ValueError("evaluation.independent_test_required must be a boolean")
    return required


def parameter_catalog(config: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return all paper and engineering parameters with their current roles."""
    antenna = config["antenna"]
    active = variable_specs(config)
    catalog: Dict[str, Dict[str, Any]] = copy.deepcopy(antenna.get("parameters", {}))
    for name, spec in active.items():
        item = catalog.setdefault(name, {})
        item.update({key: value for key, value in spec.items() if key != "bounds"})
        item["bounds"] = list(spec["bounds"])
        item.setdefault("value", sum(spec["bounds"]) / 2.0)
    for name, value in antenna.get("fixed", {}).items():
        item = catalog.setdefault(name, {})
        item.setdefault("value", float(value))
        item.setdefault("unit", "")
    for name, item in catalog.items():
        item["selected"] = name in active
        item.setdefault("tunable", True)
        item.setdefault("source", "engineering_assumption")
        item["design_variable_allowed"] = name != "port_air_margin_factor"
        item["role"] = "physical" if item["design_variable_allowed"] else "numerical"
    return catalog


def apply_parameter_selection(
    config: Dict[str, Any], selections: Mapping[str, Mapping[str, Any]]
) -> None:
    """Apply GUI parameter roles to the canonical variables/fixed split."""
    catalog = parameter_catalog(config)
    variables: Dict[str, Dict[str, Any]] = {}
    fixed: Dict[str, float] = {}
    for name, current in catalog.items():
        supplied = selections.get(name, {})
        selected = bool(supplied.get("selected", current.get("selected", False)))
        value = float(supplied.get("value", current.get("value")))
        bounds = supplied.get("bounds", current.get("bounds"))
        current["selected"] = selected
        current["value"] = value
        if selected:
            if not current.get("design_variable_allowed", True):
                raise ValueError(f"{name}属于端口数值设置，校准后固定，不能作为实体设计变量")
            if not bounds or len(bounds) != 2:
                raise ValueError(f"Selected parameter {name} requires lower and upper bounds")
            lower, upper = float(bounds[0]), float(bounds[1])
            if lower >= upper:
                raise ValueError(f"Invalid bounds for selected parameter {name}: {bounds}")
            current["bounds"] = [lower, upper]
            variables[name] = {
                "bounds": [lower, upper],
                "unit": current.get("unit", ""),
                "description": current.get("description", ""),
            }
        else:
            fixed[name] = value
    if not variables:
        raise ValueError("Select at least one parameter as a design variable")
    config["antenna"]["parameters"] = catalog
    config["antenna"]["variables"] = variables
    config["antenna"]["fixed"] = fixed
    validate_config(config)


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
    if "antenna" not in supplied and (
        "geometry" in supplied or "variables" in supplied or "parameters" in supplied
    ):
        raise ValueError(
            "所选文件是天线配方，不是实验配置。请打开 configs 目录中的实验 JSON。"
        )
    supplied_version = int(supplied.get("schema_version", 1))
    if supplied_version > SUPPORTED_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"Config schema v{supplied_version} requires a newer program; "
            f"this version supports up to v{SUPPORTED_CONFIG_SCHEMA_VERSION}"
        )
    antenna_override = supplied.get("antenna", {})
    recipe_name = antenna_override.get("recipe") if isinstance(antenna_override, Mapping) else None
    recipe_path = None
    if recipe_name:
        if "schema_version" not in supplied:
            raise ValueError("A recipe-based config must declare top-level schema_version")
        recipe_path = (path.parent / str(recipe_name)).resolve()
        with recipe_path.open("r", encoding="utf-8") as handle:
            recipe_payload = json.load(handle)
        recipe_antenna = recipe_payload.get("antenna", recipe_payload)
        recipe_version = int(recipe_antenna.get("schema_version", 1))
        if recipe_version != SUPPORTED_RECIPE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported antenna recipe schema v{recipe_version}; "
                f"this program requires v{SUPPORTED_RECIPE_SCHEMA_VERSION}"
            )
        inline = {key: value for key, value in antenna_override.items() if key != "recipe"}
        supplied["antenna"] = _merge(dict(recipe_antenna), inline)
        supplied["antenna"]["recipe"] = str(recipe_name)
    supplied_antenna = supplied.pop("antenna", None)
    config = _merge(DEFAULT_CONFIG, supplied)
    if supplied_antenna is not None:
        if int(supplied_antenna.get("schema_version", 1)) >= 2:
            # A schema-v2 recipe is self-contained; silently inheriting geometry
            # from Antenna 1 would create a plausible-looking but wrong model.
            config["antenna"] = copy.deepcopy(supplied_antenna)
        else:
            config["antenna"] = _merge(DEFAULT_CONFIG["antenna"], supplied_antenna)
    config["_config_path"] = str(path)
    config["_project_root"] = str(path.parent.parent.resolve())
    if recipe_path is not None:
        config["_recipe_path"] = str(recipe_path)
    validate_config(config)
    return config


def save_config(config: Mapping[str, Any], path: Union[str, Path]) -> None:
    clean = {key: value for key, value in config.items() if not key.startswith("_")}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(clean, handle, indent=2, ensure_ascii=False)


def workspace_layout(config: Mapping[str, Any]) -> Dict[str, Path]:
    """Return the standard external-workspace directory layout."""
    root = workspace_path(config)
    return {
        "root": root,
        "configs": root / "configs",
        "recipes": root / "configs" / "antennas",
        "campaign": root / "data" / "campaign",
        "cst": root / "cst",
        "cst_jobs": root / "cst" / "jobs",
        "datasets": root / "data" / "datasets",
        "calibration": root / "data" / "calibration",
        "predictions": root / "data" / "predictions",
        "validation": root / "data" / "validation",
        "optimization": root / "results" / "optimization",
        "sensitivity": root / "results" / "sensitivity",
        "packages": root / "data" / "packages",
        "training": root / "training" / "outputs",
        "logs": root / "logs",
    }


def initialize_workspace(config: Mapping[str, Any]) -> Dict[str, Path]:
    """Create every standard workspace subdirectory and return their paths."""
    layout = workspace_layout(config)
    for key, directory in layout.items():
        if key != "root":
            directory.mkdir(parents=True, exist_ok=True)
    return layout


def save_workspace_bundle(
    config: Mapping[str, Any],
    workspace: Union[str, Path],
    config_filename: str = "active_experiment.json",
) -> Path:
    """Materialize an editable experiment and antenna recipe outside the app.

    The in-memory config contains the expanded recipe.  Saving it directly over
    a source recipe is both confusing and destructive, so the workspace always
    receives a separate recipe plus a small experiment file that references it.
    """
    root = Path(workspace).expanduser().resolve()
    if not str(workspace).strip():
        raise ValueError("请先选择工作目录")
    prepared = copy.deepcopy(dict(config))
    prepared.setdefault("project", {})["workspace"] = str(root)
    prepared["_project_root"] = str(root)
    layout = initialize_workspace(prepared)

    antenna = copy.deepcopy(dict(prepared["antenna"]))
    recipe_hint = str(antenna.pop("recipe", "")).strip()
    recipe_name = Path(recipe_hint).name if recipe_hint else ""
    if not recipe_name:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(antenna.get("name", "antenna")))
        recipe_name = f"{safe_name or 'antenna'}.json"
    if not recipe_name.lower().endswith(".json"):
        recipe_name += ".json"
    recipe_path = layout["recipes"] / recipe_name
    with recipe_path.open("w", encoding="utf-8") as handle:
        json.dump(antenna, handle, indent=2, ensure_ascii=False)

    experiment = {
        key: copy.deepcopy(value)
        for key, value in prepared.items()
        if not str(key).startswith("_") and key != "antenna"
    }
    experiment["antenna"] = {"recipe": f"antennas/{recipe_name}"}
    target = layout["configs"] / Path(config_filename).name
    with target.open("w", encoding="utf-8") as handle:
        json.dump(experiment, handle, indent=2, ensure_ascii=False)
    return target


def workspace_path(config: Mapping[str, Any]) -> Path:
    supplied = str(config["project"].get("workspace", "")).strip()
    if not supplied:
        raise ValueError("尚未选择工作目录")
    workspace = Path(supplied).expanduser()
    if not workspace.is_absolute():
        workspace = Path(config["_project_root"]) / workspace
    return workspace.resolve()


def _validate_training_settings(settings: Mapping[str, Any]) -> None:
    if not isinstance(settings, Mapping):
        raise ValueError("training must be an object")
    activation = settings.get("activation", "tanh")
    if not isinstance(activation, str) or activation not in {"tanh", "leaky_relu"}:
        raise ValueError("training.activation must be tanh or leaky_relu")
    initialization = settings.get("initialization", "default")
    if not isinstance(initialization, str) or initialization not in {"default", "xavier"}:
        raise ValueError("training.initialization must be default or xavier")
    frequency_features = settings.get("frequency_features", [])
    if not isinstance(frequency_features, (list, tuple)):
        raise ValueError("training.frequency_features must be a sequence of finite positive numbers")
    if any(isinstance(value, bool) or not isinstance(value, (float, int))
           or not math.isfinite(value) or value <= 0 for value in frequency_features):
        raise ValueError("training.frequency_features must contain finite positive numbers")
    for key, default in (("lr_scheduler_patience", 0), ("min_epochs", 0),
                         ("lbfgs_max_iter", 0), ("lbfgs_history_size", 20)):
        value = settings.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == "lbfgs_history_size" else 0):
            raise ValueError(f"training.{key} must be {'positive' if key == 'lbfgs_history_size' else 'non-negative'} integer")
    for key, default, allow_zero in (
        ("negative_slope", .01, True), ("min_learning_rate", 1e-6, False),
        ("lbfgs_learning_rate", .5, False), ("lr_scheduler_factor", .5, False),
        ("hf_band_peak_weight", 0.0, True), ("hf_peak_db_scale", 6.0, False),
    ):
        value = settings.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            raise ValueError(f"training.{key} must be finite and {'non-negative' if allow_zero else 'positive'}")
    if float(settings.get("lr_scheduler_factor", .5)) >= 1:
        raise ValueError("training.lr_scheduler_factor must be smaller than 1")


def validate_config(config: Mapping[str, Any]) -> None:
    version = int(config.get("schema_version", 1))
    if version > SUPPORTED_CONFIG_SCHEMA_VERSION:
        raise ValueError(f"Unsupported config schema version: {version}")
    antenna = config["antenna"]
    if antenna.get("name") == PAPER_ANTENNA1_NAME and int(
        antenna.get("physics_revision", 0)
    ) < PAPER_ANTENNA1_PHYSICS_REVISION:
        raise ValueError(
            "检测到论文 Antenna 1 的旧物理配方：旧版本错误地把 Rx/Ry 当作完整轴长，"
            "且波导端口缺少空气区域。请使用 v2.5.1 或更新版本的内置论文配置重新保存工作目录。"
        )
    variables = variable_specs(config)
    if not variables:
        raise ValueError("antenna.variables must contain at least one design variable")
    for name, spec in variables.items():
        bounds = spec["bounds"]
        if float(bounds[0]) >= float(bounds[1]):
            raise ValueError(f"Invalid bounds for {name}: {bounds}")
    if config.get("model_domain"):
        if version < 3:
            raise ValueError("含耦合降维域的实验配置必须使用schema_version=3，防止旧版本独立采样")
        from .affine_domain import domain_from_config
        domain_from_config(config)
    geometry = antenna.get("geometry")
    if geometry is not None:
        if not isinstance(geometry.get("operations"), list) or not geometry["operations"]:
            raise ValueError("antenna.geometry.operations must be a non-empty list")
        supported = {
            "brick",
            "cylinder",
            "polygon",
            "ellipse",
            "subtract",
            "add",
            "intersect",
            "delete",
        }
        for index, operation in enumerate(geometry["operations"]):
            kind = operation.get("op")
            if kind not in supported:
                raise ValueError(
                    f"Unsupported antenna.geometry.operations[{index}].op: {kind!r}"
                )
    frequency = config["frequency"]
    if float(frequency["start_ghz"]) >= float(frequency["stop_ghz"]):
        raise ValueError("frequency.start_ghz must be smaller than stop_ghz")
    if int(frequency["export_points"]) < 3:
        raise ValueError("At least 3 exported frequency points are required")
    if int(frequency["training_points"]) > int(frequency["export_points"]):
        raise ValueError("training_points cannot exceed export_points")
    sampling = config["sampling"]
    for key in ("lf_designs", "hf_designs"):
        if int(sampling[key]) < 1:
            raise ValueError(f"sampling.{key} must be positive")
    test_count = int(sampling["test_designs"])
    required = independent_test_required(config)
    if test_count < 0 or (required and test_count == 0):
        minimum = "positive" if required else "non-negative"
        raise ValueError(f"sampling.test_designs must be {minimum}; "
                         "zero requires evaluation.independent_test_required=false")
    calibration = config["calibration"]
    if int(calibration["large_batch_threshold"]) < 1:
        raise ValueError("calibration.large_batch_threshold must be positive")
    for key in ("min_mesh_ratio", "min_time_ratio", "min_correlation"):
        if float(calibration[key]) <= 0:
            raise ValueError(f"calibration.{key} must be positive")
    if float(calibration["max_hf_resonance_db"]) >= 0:
        raise ValueError("calibration.max_hf_resonance_db must be negative")
    if config["transfer"]["mode"] not in {"none", "shared_folder", "scp"}:
        raise ValueError("transfer.mode must be none, shared_folder, or scp")
    _validate_training_settings(config["training"])
