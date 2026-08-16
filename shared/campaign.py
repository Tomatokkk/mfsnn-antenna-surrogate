"""Campaign manifests and the cross-platform CSV data contract."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import pandas as pd

from .config import workspace_path
from .sampling import latin_hypercube_sampling


DATA_COLUMNS = ["design_id", "fidelity", "W", "L", "frequency", "ReS11", "ImS11"]


def _stable_id(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_campaign(config: Mapping[str, Any], overwrite: bool = False) -> pd.DataFrame:
    """Create deterministic LF/HF/test design tasks and save the manifest."""
    root = workspace_path(config)
    manifest_path = root / "manifest.csv"
    snapshot = {key: value for key, value in config.items() if not str(key).startswith("_")}
    if manifest_path.exists() and not overwrite:
        with (root / "config.snapshot.json").open("w", encoding="utf-8") as handle:
            json.dump(snapshot, handle, indent=2, ensure_ascii=False)
        return pd.read_csv(manifest_path)

    root.mkdir(parents=True, exist_ok=True)
    bounds = {key: tuple(value) for key, value in config["antenna"]["variables"].items()}
    seed = int(config["project"]["seed"])
    counts = config["sampling"]
    rows = []
    offset = 0
    for index, (split, fidelity, count) in enumerate(
        (
            ("train", "lf", int(counts["lf_designs"])),
            ("train", "hf", int(counts["hf_designs"])),
            ("test", "hf", int(counts["test_designs"])),
        )
    ):
        frame = latin_hypercube_sampling(count, bounds, seed + index * 997)
        for item in frame.to_dict("records"):
            design_id = f"{split}_{fidelity}_{offset + int(item['design_id']):05d}"
            payload = {"design_id": design_id, "fidelity": fidelity, "W": item["W"], "L": item["L"]}
            rows.append(
                {
                    **payload,
                    "split": split,
                    "task_id": _stable_id(payload),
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
        "data_columns": DATA_COLUMNS,
    }
    with (root / "campaign.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    with (root / "config.snapshot.json").open("w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=2, ensure_ascii=False)
    return manifest


def combine_results(config: Mapping[str, Any], tasks: Iterable[Mapping[str, Any]]) -> Dict[str, Path]:
    root = workspace_path(config)
    grouped: Dict[str, list[pd.DataFrame]] = {"lf": [], "hf": [], "test": []}
    for task in tasks:
        result_path = root / "raw" / str(task["task_id"]) / "s11.csv"
        if not result_path.exists():
            continue
        frame = pd.read_csv(result_path)
        key = "test" if task["split"] == "test" else str(task["fidelity"])
        grouped[key].append(frame)
    dataset_dir = root / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, frames in grouped.items():
        if not frames:
            continue
        output = dataset_dir / f"{name}_dataset.csv"
        pd.concat(frames, ignore_index=True).to_csv(output, index=False)
        outputs[name] = output
    return outputs
