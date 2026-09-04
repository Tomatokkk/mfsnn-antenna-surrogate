"""Model-agnostic global sensitivity and active-subspace analysis.

The analyzer treats the surrogate as a black box.  It estimates derivatives in
normalized design coordinates, so parameters expressed in different physical
units can be compared fairly.  A scalar S11 performance metric is used for the
parameter ranking and active directions, while the full predicted curve is used
for frequency-dependent sensitivity.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from optimization.surrogate import SurrogateInterface


WORST_S11_DB = "worst_s11_db"
TARGET_VIOLATION = "target_violation"
MEAN_S11_DB = "mean_s11_db"
NEGATIVE_MATCHED_BANDWIDTH = "negative_matched_bandwidth"
SUPPORTED_METRICS = (
    WORST_S11_DB,
    TARGET_VIOLATION,
    MEAN_S11_DB,
    NEGATIVE_MATCHED_BANDWIDTH,
)


ProgressCallback = Callable[[str, int, int, str], None]


@dataclass
class SensitivitySettings:
    performance: str = "s11"
    metric: str = WORST_S11_DB
    start_ghz: float = 3.1
    stop_ghz: float = 10.6
    target_s11_db: float = -10.0
    parameter_bounds: Optional[Dict[str, tuple[float, float]]] = None
    baseline_parameters: Optional[Dict[str, float]] = None
    base_samples: int = 96
    screening_samples: int = 512
    evaluation_points: int = 121
    finite_difference_fraction: float = 0.02
    elite_fraction: float = 0.10
    active_energy_threshold: float = 0.90
    batch_size: int = 64
    random_seed: int = 42

    def validate(self, metadata: Mapping) -> None:
        if self.performance.lower() != "s11":
            raise ValueError(
                "当前 MFSNN 仅输出 Re(S11)/Im(S11)，尚不能计算轴比或增益敏感度。"
                "请先为该性能采集 CST 数据并训练相应代理模型。"
            )
        if self.metric not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported sensitivity metric: {self.metric}")
        if not float(self.start_ghz) < float(self.stop_ghz):
            raise ValueError("敏感度分析的起始频率必须小于终止频率")
        frequency = metadata.get("frequency", {})
        model_start = float(frequency.get("start_ghz", self.start_ghz))
        model_stop = float(frequency.get("stop_ghz", self.stop_ghz))
        if self.start_ghz < model_start - 1e-12 or self.stop_ghz > model_stop + 1e-12:
            raise ValueError(
                f"分析频段 {self.start_ghz:g}–{self.stop_ghz:g} GHz 超出模型频段 "
                f"{model_start:g}–{model_stop:g} GHz"
            )
        if int(self.base_samples) < 8:
            raise ValueError("全局梯度样本数至少为 8")
        if int(self.screening_samples) < 10:
            raise ValueError("区间筛选样本数至少为 10")
        if int(self.evaluation_points) < 3:
            raise ValueError("频点数至少为 3")
        if not 0.001 <= float(self.finite_difference_fraction) <= 0.25:
            raise ValueError("有限差分步长比例必须在 0.001–0.25 之间")
        if not 0.01 <= float(self.elite_fraction) <= 0.5:
            raise ValueError("优良样本比例必须在 0.01–0.5 之间")
        if not 0.5 <= float(self.active_energy_threshold) <= 0.999:
            raise ValueError("关键方向累计能量阈值必须在 0.5–0.999 之间")
        if int(self.batch_size) < 1:
            raise ValueError("模型批大小必须为正整数")

        names = list(metadata.get("design_columns", []))
        training_bounds = metadata.get("bounds", {})
        bounds = self.parameter_bounds or {}
        if not bounds:
            raise ValueError("至少选择一个参与敏感度分析的参数")
        unknown = [name for name in bounds if name not in names]
        if unknown:
            raise ValueError("模型不包含参数：" + ", ".join(unknown))
        for name, limits in bounds.items():
            lower, upper = map(float, limits)
            if not lower < upper:
                raise ValueError(f"{name} 的下界必须小于上界")
            trained = training_bounds.get(name)
            if trained and (lower < float(trained[0]) - 1e-12 or upper > float(trained[1]) + 1e-12):
                raise ValueError(
                    f"{name} 分析范围 [{lower:g}, {upper:g}] 超出模型训练域 "
                    f"[{float(trained[0]):g}, {float(trained[1]):g}]"
                )
        baseline = self.baseline_parameters or {}
        missing = [name for name in names if name not in bounds and name not in baseline]
        if missing:
            raise ValueError("未分析参数缺少固定值：" + ", ".join(missing))

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class SensitivityResult:
    settings: SensitivitySettings
    parameter_sensitivity: pd.DataFrame
    active_directions: pd.DataFrame
    frequency_sensitivity: pd.DataFrame
    elite_ranges: pd.DataFrame
    elite_candidates: pd.DataFrame
    model_batch_requests: int
    design_curves_predicted: int
    elapsed_seconds: float


def _unit_lhs(samples: int, dimensions: int, rng: np.random.Generator) -> np.ndarray:
    result = np.empty((samples, dimensions), dtype=float)
    for column in range(dimensions):
        values = (np.arange(samples) + rng.random(samples)) / samples
        result[:, column] = values[rng.permutation(samples)]
    return result


class SensitivityAnalyzer:
    def __init__(self, surrogate: SurrogateInterface, settings: SensitivitySettings):
        self.surrogate = surrogate
        self.settings = settings
        settings.validate(surrogate.metadata)
        self.names = list(settings.parameter_bounds or {})
        self.bounds = np.asarray([settings.parameter_bounds[name] for name in self.names], dtype=float)
        self.spans = self.bounds[:, 1] - self.bounds[:, 0]
        self.frequencies = np.linspace(
            float(settings.start_ghz),
            float(settings.stop_ghz),
            int(settings.evaluation_points),
        )
        self.batch_requests = 0
        self.curves_predicted = 0

    def _check_stop(self, stop_event: Optional[threading.Event]) -> None:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("敏感度分析已由用户停止")

    def _designs(self, unit: np.ndarray) -> list[Dict[str, float]]:
        physical = self.bounds[:, 0] + np.asarray(unit, dtype=float) * self.spans
        baseline = dict(self.settings.baseline_parameters or {})
        return [
            {**baseline, **{name: float(value) for name, value in zip(self.names, row)}}
            for row in physical
        ]

    def _predict(
        self,
        designs: Sequence[Mapping[str, float]],
        stage: str,
        progress_callback: Optional[ProgressCallback],
        stop_event: Optional[threading.Event],
    ) -> list[Mapping]:
        responses = []
        total = len(designs)
        batch_size = int(self.settings.batch_size)
        for start in range(0, total, batch_size):
            self._check_stop(stop_event)
            batch = designs[start : start + batch_size]
            responses.extend(self.surrogate.predict_batch(batch, self.frequencies))
            self.batch_requests += 1
            self.curves_predicted += len(batch)
            if progress_callback:
                progress_callback(
                    stage,
                    min(start + len(batch), total),
                    total,
                    f"{stage}：已预测 {min(start + len(batch), total)}/{total} 条曲线",
                )
        return responses

    def _metric(self, response: Mapping) -> float:
        values = np.asarray(response["s11_db"], dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            return float("inf")
        if self.settings.metric == WORST_S11_DB:
            return float(np.max(values))
        if self.settings.metric == TARGET_VIOLATION:
            excess = np.maximum(values - float(self.settings.target_s11_db), 0.0)
            return float(np.mean(excess**2))
        if self.settings.metric == MEAN_S11_DB:
            return float(np.mean(values))
        # Smooth approximation of matched bandwidth.  An exact thresholded
        # contiguous width is piecewise constant on a discrete frequency grid
        # and therefore unsuitable for finite-difference sensitivity.
        scaled = np.clip(
            (values - float(self.settings.target_s11_db)) / 0.5, -60.0, 60.0
        )
        matched = 1.0 / (1.0 + np.exp(scaled))
        return -float(np.trapz(matched, self.frequencies))

    def run(
        self,
        progress_callback: Optional[ProgressCallback] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> SensitivityResult:
        started = time.perf_counter()
        rng = np.random.default_rng(int(self.settings.random_seed))
        n = int(self.settings.base_samples)
        dimensions = len(self.names)
        unit = _unit_lhs(n, dimensions, rng)
        step = float(self.settings.finite_difference_fraction)

        perturbations = []
        deltas = np.empty((n, dimensions), dtype=float)
        for dimension in range(dimensions):
            lower = unit.copy()
            upper = unit.copy()
            lower[:, dimension] = np.maximum(0.0, unit[:, dimension] - step)
            upper[:, dimension] = np.minimum(1.0, unit[:, dimension] + step)
            deltas[:, dimension] = upper[:, dimension] - lower[:, dimension]
            perturbations.extend((lower, upper))
        all_unit = np.vstack(perturbations)
        responses = self._predict(
            self._designs(all_unit), "全局梯度", progress_callback, stop_event
        )

        gradients = np.empty((n, dimensions), dtype=float)
        curve_gradients = np.empty((n, dimensions, len(self.frequencies)), dtype=float)
        offset = 0
        for dimension in range(dimensions):
            lower_responses = responses[offset : offset + n]
            upper_responses = responses[offset + n : offset + 2 * n]
            offset += 2 * n
            lower_metric = np.asarray([self._metric(item) for item in lower_responses])
            upper_metric = np.asarray([self._metric(item) for item in upper_responses])
            gradients[:, dimension] = (upper_metric - lower_metric) / deltas[:, dimension]
            lower_db = np.vstack([item["s11_db"] for item in lower_responses])
            upper_db = np.vstack([item["s11_db"] for item in upper_responses])
            curve_gradients[:, dimension, :] = (
                (upper_db - lower_db) / deltas[:, dimension, None]
            )

        parameter_frame = self._parameter_frame(gradients)
        active_frame = self._active_directions(gradients)
        frequency_frame = self._frequency_frame(curve_gradients)

        self._check_stop(stop_event)
        screening_unit = _unit_lhs(int(self.settings.screening_samples), dimensions, rng)
        screening_designs = self._designs(screening_unit)
        screening_responses = self._predict(
            screening_designs, "优良区域筛选", progress_callback, stop_event
        )
        metrics = np.asarray([self._metric(item) for item in screening_responses])
        elite_ranges, elite_candidates = self._elite_outputs(
            screening_unit, screening_designs, metrics
        )
        if progress_callback:
            progress_callback("完成", 1, 1, "敏感度分析完成，正在保存结果")
        return SensitivityResult(
            settings=self.settings,
            parameter_sensitivity=parameter_frame,
            active_directions=active_frame,
            frequency_sensitivity=frequency_frame,
            elite_ranges=elite_ranges,
            elite_candidates=elite_candidates,
            model_batch_requests=self.batch_requests,
            design_curves_predicted=self.curves_predicted,
            elapsed_seconds=time.perf_counter() - started,
        )

    def _parameter_frame(self, gradients: np.ndarray) -> pd.DataFrame:
        dgsm = np.mean(np.square(gradients), axis=0)
        total = float(np.sum(dgsm))
        importance = dgsm / total if total > 1e-24 else np.zeros_like(dgsm)
        order = np.argsort(-importance)
        cumulative = np.cumsum(importance[order])
        records = []
        for rank, index in enumerate(order, start=1):
            cum = float(cumulative[rank - 1])
            previous = float(cumulative[rank - 2]) if rank > 1 else 0.0
            if total <= 1e-24:
                level = "无法区分"
            elif previous < 0.80:
                level = "高"
            elif previous < 0.95:
                level = "中"
            else:
                level = "低"
            records.append(
                {
                    "rank": rank,
                    "parameter": self.names[index],
                    "importance": float(importance[index]),
                    "importance_percent": float(100.0 * importance[index]),
                    "cumulative_importance": cum,
                    "mean_abs_gradient": float(np.mean(np.abs(gradients[:, index]))),
                    "rms_gradient": float(math.sqrt(max(dgsm[index], 0.0))),
                    "signed_mean_gradient": float(np.mean(gradients[:, index])),
                    "gradient_std": float(np.std(gradients[:, index])),
                    "sensitivity_level": level,
                }
            )
        return pd.DataFrame(records)

    def _active_directions(self, gradients: np.ndarray) -> pd.DataFrame:
        covariance = gradients.T @ gradients / max(len(gradients), 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        eigenvectors = eigenvectors[:, order]
        squared = eigenvalues**2
        denominator = float(np.sum(squared))
        ratios = squared / denominator if denominator > 1e-24 else np.zeros_like(squared)
        cumulative = np.cumsum(ratios)
        selected_count = 1
        if denominator > 1e-24:
            selected_count = int(np.searchsorted(cumulative, self.settings.active_energy_threshold) + 1)
        records = []
        for index in range(len(eigenvalues)):
            vector = eigenvectors[:, index]
            # Eigenvector signs are arbitrary; stabilize them for reproducible reports.
            pivot = int(np.argmax(np.abs(vector)))
            if vector[pivot] < 0:
                vector = -vector
            record = {
                "direction": index + 1,
                "eigenvalue": float(eigenvalues[index]),
                "energy_ratio": float(ratios[index]),
                "cumulative_energy": float(cumulative[index]),
                "selected": bool(index < selected_count),
            }
            record.update({f"coefficient_{name}": float(value) for name, value in zip(self.names, vector)})
            records.append(record)
        return pd.DataFrame(records)

    def _frequency_frame(self, curve_gradients: np.ndarray) -> pd.DataFrame:
        mean_abs = np.mean(np.abs(curve_gradients), axis=0)
        totals = np.sum(mean_abs, axis=0)
        shares = np.divide(
            mean_abs,
            totals[None, :],
            out=np.zeros_like(mean_abs),
            where=totals[None, :] > 1e-24,
        )
        values: Dict[str, np.ndarray] = {"frequency_ghz": self.frequencies}
        for index, name in enumerate(self.names):
            values[f"{name}_mean_abs_gradient_db"] = mean_abs[index]
            values[f"{name}_share"] = shares[index]
        return pd.DataFrame(values)

    def _elite_outputs(self, unit, designs, metrics):
        order = np.argsort(np.nan_to_num(metrics, nan=np.inf, posinf=np.inf))
        elite_count = max(3, int(math.ceil(len(order) * float(self.settings.elite_fraction))))
        elite_indices = order[:elite_count]
        physical = self.bounds[:, 0] + unit * self.spans
        records = []
        for rank, index in enumerate(elite_indices, start=1):
            records.append({"rank": rank, **designs[index], "metric": float(metrics[index])})
        candidates = pd.DataFrame(records)

        ranges = []
        for dimension, name in enumerate(self.names):
            values = physical[elite_indices, dimension]
            q05, q50, q95 = np.quantile(values, [0.05, 0.50, 0.95])
            original_lower, original_upper = self.bounds[dimension]
            margin = 0.05 * self.spans[dimension]
            suggested_lower = max(original_lower, float(q05) - margin)
            suggested_upper = min(original_upper, float(q95) + margin)
            minimum_width = 0.15 * self.spans[dimension]
            if suggested_upper - suggested_lower < minimum_width:
                center = float(q50)
                suggested_lower = max(original_lower, center - minimum_width / 2.0)
                suggested_upper = min(original_upper, center + minimum_width / 2.0)
            ranges.append(
                {
                    "parameter": name,
                    "original_lower": float(original_lower),
                    "original_upper": float(original_upper),
                    "elite_q05": float(q05),
                    "elite_median": float(q50),
                    "elite_q95": float(q95),
                    "suggested_lower": float(suggested_lower),
                    "suggested_upper": float(suggested_upper),
                    "elite_sample_count": elite_count,
                    "note": "建议区间来自代理模型优良样本分布，需经 CST 验证，不构成最优解保证",
                }
            )
        return pd.DataFrame(ranges), candidates
