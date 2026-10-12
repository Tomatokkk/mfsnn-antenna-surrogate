"""Campaign manifests and the cross-platform CSV data contract."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import pandas as pd

from .config import initialize_workspace, variable_bounds, variable_names
from .constraints import design_validator
from .sampling import latin_hypercube_sampling
from .affine_domain import domain_from_config


BASE_DATA_COLUMNS = ["design_id", "fidelity"]
TARGET_COLUMNS = ["frequency", "ReS11", "ImS11"]


def data_columns(config: Mapping[str, Any]) -> list[str]:
    return [*BASE_DATA_COLUMNS, *variable_names(config), *TARGET_COLUMNS]


def _stable_id(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _campaign_fingerprint(config: Mapping[str, Any]) -> str:
    payload = {
        "seed": int(config["project"]["seed"]),
        "variables": variable_bounds(config),
        "sampling": config["sampling"],
        "antenna": config["antenna"],
        "frequency": config["frequency"],
        "fidelity": config["fidelity"],
    }
    if config.get("model_domain"):
        payload["model_domain"] = config["model_domain"]
    return _stable_id(payload)


def _sample_feasible_designs(count, bounds, seed, validator):
    if validator is None:
        return latin_hypercube_sampling(count, bounds, seed)
    accepted = []
    attempt = 0
    while len(accepted) < count and attempt < 50:
        remaining = count - len(accepted)
        batch = latin_hypercube_sampling(max(16, 2 * remaining), bounds, seed + 7919 * attempt)
        for record in batch.to_dict("records"):
            design = {name: float(record[name]) for name in bounds}
            if validator(design):
                accepted.append(design)
                if len(accepted) == count:
                    break
        attempt += 1
    if len(accepted) < count:
        raise ValueError("几何约束下无法生成足够的正式仿真样本，请调整参数范围")
    frame = pd.DataFrame(accepted)
    frame.insert(0, "design_id", range(count))
    return frame


def build_campaign(config: Mapping[str, Any], overwrite: bool = False) -> pd.DataFrame:
    if config.get("paper_domain_required") and not config.get("model_domain"):
        raise ValueError("请先完成FGSA降维和性能PCA约束，并采用耦合设计域后再生成正式训练任务")
    """Create deterministic LF/HF/test design tasks and save the manifest."""
    layout = initialize_workspace(config)
    manifest_path = layout["campaign"] / "manifest.csv"
    snapshot = {key: value for key, value in config.items() if not str(key).startswith("_")}
    if manifest_path.exists() and not overwrite:
        campaign_path = layout["campaign"] / "campaign.json"
        if not campaign_path.exists():
            raise ValueError("现有任务清单缺少版本信息，请重新点击“生成任务”")
        with campaign_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("campaign_fingerprint") != _campaign_fingerprint(config):
            raise ValueError("天线、频段、保真度或采样设置已变化，请重新点击“生成任务”")
        return pd.read_csv(manifest_path)

    bounds = variable_bounds(config)
    names = list(bounds)
    seed = int(config["project"]["seed"])
    counts = config["sampling"]
    validator = design_validator(config)
    rows = []
    offset = 0
    for index, (split, fidelity, count) in enumerate(
        (
            ("train", "lf", int(counts["lf_designs"])),
            ("train", "hf", int(counts["hf_designs"])),
            ("test", "hf", int(counts["test_designs"])),
        )
    ):
        domain = domain_from_config(config)
        if domain is None:
            frame = _sample_feasible_designs(count, bounds, seed + index * 997, validator)
        else:
            physical, _ = domain.sample(count, seed+index*997, validator)
            frame = pd.DataFrame(physical, columns=domain.names)
            frame.insert(0, "design_id", range(count))
        for item in frame.to_dict("records"):
            design_id = f"{split}_{fidelity}_{offset + int(item['design_id']):05d}"
            design = {name: float(item[name]) for name in names}
            payload = {"design_id": design_id, "fidelity": fidelity, **design}
            rows.append(
                {
                    **payload,
                    "split": split,
                    "task_id": _stable_id(
                        {"campaign": _campaign_fingerprint(config), **payload}
                    ),
                    "status": "pending",
                    "error": "",
                    "elapsed_seconds": "",
                }
            )
        offset += count
    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project": config["project"]["name"],
        "config_path": config.get("_config_path", ""),
        "design_variables": names,
        "data_columns": data_columns(config),
        "campaign_fingerprint": _campaign_fingerprint(config),
        "sampling_method": "affine_hit_and_run" if config.get("model_domain") else "feasible_lhs",
        "model_domain": config.get("model_domain"),
    }
    with (layout["campaign"] / "campaign.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    with (layout["configs"] / "config.snapshot.json").open("w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=2, ensure_ascii=False)
    return manifest


def combine_results(config: Mapping[str, Any], tasks: Iterable[Mapping[str, Any]]) -> Dict[str, Path]:
    layout = initialize_workspace(config)
    grouped: Dict[str, list[pd.DataFrame]] = {"lf": [], "hf": [], "test": []}
    for task in tasks:
        result_path = layout["cst_jobs"] / str(task["task_id"]) / "s11.csv"
        if not result_path.exists():
            continue
        frame = pd.read_csv(result_path)
        key = "test" if task["split"] == "test" else str(task["fidelity"])
        grouped[key].append(frame)
    dataset_dir = layout["datasets"]
    dataset_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, frames in grouped.items():
        if not frames:
            continue
        output = dataset_dir / f"{name}_dataset.csv"
        pd.concat(frames, ignore_index=True).to_csv(output, index=False)
        outputs[name] = output
    return outputs
