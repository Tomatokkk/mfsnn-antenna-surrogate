"""Morris elementary-effects screening without a trained surrogate model."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from optimization.candidate import build_s11_response
from .analyzer import (
    MEAN_S11_DB,
    NEGATIVE_MATCHED_BANDWIDTH,
    TARGET_VIOLATION,
    WORST_S11_DB,
)


RESONANCE_FREQUENCY_ERROR = "resonance_frequency_error"
MORRIS_METRICS = (
    WORST_S11_DB,
    TARGET_VIOLATION,
    MEAN_S11_DB,
    NEGATIVE_MATCHED_BANDWIDTH,
    RESONANCE_FREQUENCY_ERROR,
)


@dataclass(frozen=True)
class MorrisSettings:
    trajectories: int = 8
    levels: int = 6
    candidate_trajectories: int = 80
    random_seed: int = 42
    metric: str = WORST_S11_DB
    start_ghz: float = 3.1
    stop_ghz: float = 10.6
    target_s11_db: float = -10.0
    target_frequency_ghz: float = 5.0
    minimum_complete_trajectories: int = 3

    def validate(self, parameter_bounds: Mapping[str, Sequence[float]]) -> None:
        if not parameter_bounds:
            raise ValueError("至少选择一个候选参数")
        if int(self.trajectories) < 3:
            raise ValueError("Morris 轨迹数至少为 3")
        if int(self.levels) < 4 or int(self.levels) % 2:
            raise ValueError("Morris levels 必须是不小于 4 的偶数")
        if int(self.candidate_trajectories) < int(self.trajectories):
            raise ValueError("候选轨迹数不能少于最终轨迹数")
        if self.metric not in MORRIS_METRICS:
            raise ValueError(f"Unsupported Morris metric: {self.metric}")
        if not float(self.start_ghz) < float(self.stop_ghz):
            raise ValueError("起始频率必须小于终止频率")
        if not self.start_ghz <= self.target_frequency_ghz <= self.stop_ghz:
            raise ValueError("目标共振频率必须位于分析频段内")
        for name, limits in parameter_bounds.items():
            if len(limits) != 2 or float(limits[0]) >= float(limits[1]):
                raise ValueError(f"{name} 的候选范围无效：{limits}")

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class MorrisResult:
    settings: MorrisSettings
    parameter_sensitivity: pd.DataFrame
    elementary_effects: pd.DataFrame
    frequency_sensitivity: pd.DataFrame
    completed_trajectories: int
    analyzed_designs: int


def _stable_id(payload: Mapping) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _candidate_trajectory(
    dimensions: int, levels: int, rng: np.random.Generator
) -> tuple[np.ndarray, list[Optional[int]], list[float]]:
    delta = levels / (2.0 * (levels - 1.0))
    grid = np.arange(levels // 2, dtype=float) / (levels - 1.0)
    low = rng.choice(grid, size=dimensions, replace=True)
    directions = rng.choice(np.asarray([-1.0, 1.0]), size=dimensions)
    point = np.where(directions > 0, low, low + delta)
    order = rng.permutation(dimensions)
    points = [point.copy()]
    changed: list[Optional[int]] = [None]
    steps = [0.0]
    for dimension in order:
        next_point = points[-1].copy()
        step = float(directions[dimension] * delta)
        next_point[dimension] += step
        points.append(next_point)
        changed.append(int(dimension))
        steps.append(step)
    return np.asarray(points), changed, steps


def _trajectory_distance(left: np.ndarray, right: np.ndarray) -> float:
    # Order-independent cloud distance is robust to different Morris step orders.
    distances = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
    return float(np.mean(np.min(distances, axis=1)) + np.mean(np.min(distances, axis=0)))


def generate_morris_design(
    parameter_bounds: Mapping[str, Sequence[float]],
    settings: MorrisSettings,
    validator: Optional[Callable[[Mapping[str, float]], bool]] = None,
) -> pd.DataFrame:
    """Generate deterministic, space-filling Morris trajectories.

    ``validator`` may reject geometrically invalid physical designs.  Entire
    trajectories are rejected so every retained elementary effect remains a
    valid one-at-a-time comparison.
    """

    settings.validate(parameter_bounds)
    names = list(parameter_bounds)
    bounds = np.asarray([parameter_bounds[name] for name in names], dtype=float)
    spans = bounds[:, 1] - bounds[:, 0]
    rng = np.random.default_rng(int(settings.random_seed))
    candidates = []
    attempts = 0
    maximum_attempts = max(int(settings.candidate_trajectories) * 50, 500)
    while len(candidates) < int(settings.candidate_trajectories) and attempts < maximum_attempts:
        attempts += 1
        points, changed, steps = _candidate_trajectory(len(names), int(settings.levels), rng)
        physical = bounds[:, 0] + points * spans
        if validator is not None:
            if not all(
                bool(validator({name: float(value) for name, value in zip(names, row)}))
                for row in physical
            ):
                continue
        candidates.append((points, changed, steps, physical))
    if len(candidates) < int(settings.trajectories):
        raise ValueError(
            "几何约束下无法生成足够的完整 Morris 轨迹；请放宽约束或缩小候选参数范围"
        )

    selected = [int(rng.integers(0, len(candidates)))]
    while len(selected) < int(settings.trajectories):
        best_index = None
        best_distance = -1.0
        for index, candidate in enumerate(candidates):
            if index in selected:
                continue
            distance = min(
                _trajectory_distance(candidate[0], candidates[chosen][0])
                for chosen in selected
            )
            if distance > best_distance:
                best_index, best_distance = index, distance
        selected.append(int(best_index))

    fingerprint = _stable_id(
        {"bounds": {name: list(map(float, parameter_bounds[name])) for name in names}, **settings.to_dict()}
    )
    rows = []
    for trajectory_id, candidate_index in enumerate(selected):
        points, changed, steps, physical = candidates[candidate_index]
        for point_index, row in enumerate(physical):
            changed_index = changed[point_index]
            design_id = f"morris_t{trajectory_id:03d}_p{point_index:03d}"
            payload = {
                "design_id": design_id,
                "fidelity": "lf",
                **{name: float(value) for name, value in zip(names, row)},
            }
            rows.append(
                {
                    **payload,
                    "split": "sensitivity_screening",
                    "task_id": _stable_id({"morris": fingerprint, **payload}),
                    "trajectory_id": trajectory_id,
                    "point_index": point_index,
                    "changed_parameter": "" if changed_index is None else names[changed_index],
                    "delta_normalized": float(steps[point_index]),
                    "status": "pending",
                    "error": "",
                    "elapsed_seconds": "",
                }
            )
    return pd.DataFrame(rows)


def _metric(response: Mapping, settings: MorrisSettings) -> float:
    frequency = np.asarray(response["frequency"], dtype=float)
    values = np.asarray(response["s11_db"], dtype=float)
    mask = (
        np.isfinite(frequency)
        & np.isfinite(values)
        & (frequency >= float(settings.start_ghz) - 1e-12)
        & (frequency <= float(settings.stop_ghz) + 1e-12)
    )
    if not np.any(mask):
        return float("nan")
    frequency = frequency[mask]
    values = values[mask]
    if settings.metric == WORST_S11_DB:
        return float(np.max(values))
    if settings.metric == TARGET_VIOLATION:
        return float(np.mean(np.maximum(values - float(settings.target_s11_db), 0.0) ** 2))
    if settings.metric == MEAN_S11_DB:
        return float(np.mean(values))
    if settings.metric == RESONANCE_FREQUENCY_ERROR:
        resonance = float(frequency[int(np.argmin(values))])
        return abs(resonance - float(settings.target_frequency_ghz))
    scaled = np.clip((values - float(settings.target_s11_db)) / 0.5, -60.0, 60.0)
    matched = 1.0 / (1.0 + np.exp(scaled))
    return -float(np.trapz(matched, frequency))


def analyze_morris_results(
    manifest: pd.DataFrame,
    curves: pd.DataFrame,
    parameter_names: Sequence[str],
    settings: MorrisSettings,
) -> MorrisResult:
    required_curve = {"design_id", "frequency", "ReS11", "ImS11"}
    missing = required_curve.difference(curves.columns)
    if missing:
        raise ValueError(f"Morris 曲线缺少列：{sorted(missing)}")
    response_by_design = {}
    metric_by_design = {}
    for design_id, frame in curves.groupby("design_id"):
        frame = frame.sort_values("frequency")
        response = build_s11_response(frame["frequency"], frame["ReS11"], frame["ImS11"])
        response_by_design[str(design_id)] = response
        metric_by_design[str(design_id)] = _metric(response, settings)

    effects = []
    frequency_effects: Dict[str, list[np.ndarray]] = {name: [] for name in parameter_names}
    reference_frequency = None
    completed = 0
    for trajectory_id, trajectory in manifest.groupby("trajectory_id", sort=True):
        trajectory = trajectory.sort_values("point_index")
        ids = trajectory["design_id"].astype(str).tolist()
        if any(design_id not in response_by_design for design_id in ids):
            continue
        completed += 1
        previous = trajectory.iloc[0]
        previous_id = str(previous["design_id"])
        for index in range(1, len(trajectory)):
            current = trajectory.iloc[index]
            current_id = str(current["design_id"])
            name = str(current["changed_parameter"])
            delta = float(current["delta_normalized"])
            if name not in parameter_names or abs(delta) < 1e-12:
                raise ValueError(f"轨迹 {trajectory_id} 的 Morris 步信息无效")
            effect = (metric_by_design[current_id] - metric_by_design[previous_id]) / delta
            effects.append(
                {
                    "trajectory_id": int(trajectory_id),
                    "parameter": name,
                    "from_design_id": previous_id,
                    "to_design_id": current_id,
                    "delta_normalized": delta,
                    "elementary_effect": float(effect),
                }
            )
            before = response_by_design[previous_id]
            after = response_by_design[current_id]
            if reference_frequency is None:
                reference_frequency = np.asarray(before["frequency"], dtype=float)
            if not np.allclose(before["frequency"], after["frequency"]):
                raise ValueError("Morris 仿真频率网格不一致")
            frequency_effects[name].append(
                (np.asarray(after["s11_db"]) - np.asarray(before["s11_db"])) / delta
            )
            previous, previous_id = current, current_id

    if completed < int(settings.minimum_complete_trajectories):
        raise ValueError(
            f"只有 {completed} 条完整轨迹，至少需要 {settings.minimum_complete_trajectories} 条"
        )
    effects_frame = pd.DataFrame(effects)
    records = []
    for name in parameter_names:
        values = effects_frame.loc[
            effects_frame["parameter"] == name, "elementary_effect"
        ].to_numpy(dtype=float)
        records.append(
            {
                "parameter": name,
                "mu": float(np.mean(values)),
                "mu_star": float(np.mean(np.abs(values))),
                "sigma": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "elementary_effect_count": int(len(values)),
            }
        )
    sensitivity = pd.DataFrame(records).sort_values("mu_star", ascending=False).reset_index(drop=True)
    total = float(sensitivity["mu_star"].sum())
    sensitivity["importance"] = sensitivity["mu_star"] / total if total > 1e-24 else 0.0
    sensitivity["importance_percent"] = 100.0 * sensitivity["importance"]
    sensitivity["rank"] = np.arange(1, len(sensitivity) + 1)
    sensitivity["cumulative_importance"] = sensitivity["importance"].cumsum()
    levels = []
    for index, row in sensitivity.iterrows():
        previous = float(sensitivity.iloc[:index]["importance"].sum())
        if total <= 1e-24:
            levels.append("无法区分")
        elif previous < 0.80 or float(row["sigma"]) > float(row["mu_star"]):
            levels.append("高/保留")
        elif previous < 0.95:
            levels.append("中/复核")
        else:
            levels.append("低/可固定")
    sensitivity["recommendation"] = levels

    frequency_data: Dict[str, np.ndarray] = {"frequency_ghz": reference_frequency}
    absolute = []
    for name in parameter_names:
        values = np.mean(np.abs(np.vstack(frequency_effects[name])), axis=0)
        frequency_data[f"{name}_mean_abs_ee_db"] = values
        absolute.append(values)
    absolute_array = np.vstack(absolute)
    totals = absolute_array.sum(axis=0)
    for index, name in enumerate(parameter_names):
        frequency_data[f"{name}_share"] = np.divide(
            absolute_array[index], totals, out=np.zeros_like(totals), where=totals > 1e-24
        )
    return MorrisResult(
        settings=settings,
        parameter_sensitivity=sensitivity,
        elementary_effects=effects_frame,
        frequency_sensitivity=pd.DataFrame(frequency_data),
        completed_trajectories=completed,
        analyzed_designs=completed * (len(parameter_names) + 1),
    )
