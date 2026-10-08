"""Adaptive sensitivity screening and conservative optimum-domain discovery.

The module deliberately does not depend on CST, Tk, or PyTorch.  It receives
evaluated scalar objectives and returns (1) a normalized global sensitivity
ranking, (2) conservative ranges for the influential variables, and (3)
challenge designs that try to falsify the proposed ranges.

Mathematical outline
--------------------
Inputs are mapped to the unit hypercube.  A bootstrap ensemble of Gaussian
radial-basis kernel-ridge regressors estimates ``mu(x)`` and epistemic spread
``sigma(x)``.  Standardized finite differences of the ensemble mean estimate
the derivative-based global sensitivity measure

    nu_j = E[(d mu / d z_j)^2],  z_j in [0, 1].

For a minimization objective, the plausible-optimum set is conservatively
approximated by

    P = {x: mu(x) - kappa*sigma(x) <= f_best + epsilon}.

The returned parameter intervals enclose ALL sampled points in P with padding,
including competitive observations. Low-sensitivity dimensions stay open.
Points outside those intervals having the smallest lower confidence bound are
returned as challenges.  Consequently, repeated evaluation of challenge
points is an explicit attempt to disprove, rather than merely confirm, the
range hypothesis.  The resulting report is empirical; it is
not represented as a mathematical proof of the continuous black-box optimum.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from mfsnn.sampling import latin_hypercube_sampling
from .range_search import partition_unit_domain


@dataclass(frozen=True)
class DomainDiscoverySettings:
    initial_samples: int = 64
    adaptive_rounds: int = 2
    challenges_per_round: int = 8
    hf_validation_samples: int = 8
    candidate_pool_size: int = 12000
    ensemble_size: int = 24
    confidence_kappa: float = 2.0
    objective_tolerance_fraction: float = 0.05
    minimum_range_fraction: float = 0.10
    potential_quantile: float = 0.01
    sensitivity_coverage: float = 0.90
    minimum_sensitive_parameters: int = 2
    random_seed: int = 42
    partition_budget: int = 128
    lipschitz_constant: Optional[float] = None
    simulation_error_bound: float = 0.0
    optimality_tolerance: float = 0.5

    def validate(self, bounds: Mapping[str, Sequence[float]]) -> None:
        if not bounds:
            raise ValueError("设计域发现至少需要一个候选参数")
        for name, limits in bounds.items():
            if len(limits) != 2 or not np.isfinite(limits).all() or float(limits[0]) >= float(limits[1]):
                raise ValueError(f"{name} 的参数范围无效：{limits}")
        if self.initial_samples < max(12, 3 * len(bounds)):
            raise ValueError("初始探索样本过少；至少需要 max(12, 3×参数数)")
        if self.adaptive_rounds < 0 or self.challenges_per_round < 1:
            raise ValueError("自适应轮数不能为负，每轮挑战点必须大于零")
        if self.hf_validation_samples < 0:
            raise ValueError("HF 验证点数不能为负")
        if self.candidate_pool_size < 1000:
            raise ValueError("候选池至少需要 1000 点")
        if self.ensemble_size < 8:
            raise ValueError("不确定度集成至少需要 8 个模型")
        if not np.isfinite(self.confidence_kappa) or self.confidence_kappa <= 0:
            raise ValueError("confidence_kappa 必须大于零")
        if not 0 < self.objective_tolerance_fraction < 1:
            raise ValueError("objective_tolerance_fraction 必须在 (0, 1) 内")
        if not 0 < self.minimum_range_fraction <= 1:
            raise ValueError("minimum_range_fraction 必须在 (0, 1] 内")
        if not 0 <= self.potential_quantile < 0.5:
            raise ValueError("potential_quantile 必须在 [0, 0.5) 内")
        if not 0 < self.sensitivity_coverage <= 1:
            raise ValueError("sensitivity_coverage 必须在 (0, 1] 内")
        if self.minimum_sensitive_parameters < 1:
            raise ValueError("minimum_sensitive_parameters 至少为 1")
        if not 2 <= self.partition_budget <= 8192:
            raise ValueError("区域划分数必须在 2～8192 内")
        if self.lipschitz_constant is not None and (
            not np.isfinite(self.lipschitz_constant) or self.lipschitz_constant <= 0
        ):
            raise ValueError("全域 Lipschitz 上界 K 必须为有限正数，未知时留空")
        if not np.isfinite([self.simulation_error_bound, self.optimality_tolerance]).all() or (
            self.simulation_error_bound < 0 or self.optimality_tolerance < 0
        ):
            raise ValueError("仿真误差上界和最优容差必须为有限非负数")

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DomainDiscoveryResult:
    settings: DomainDiscoverySettings
    parameter_assessment: pd.DataFrame
    recommended_ranges: pd.DataFrame
    candidate_predictions: pd.DataFrame
    challenge_points: pd.DataFrame
    infill_points: pd.DataFrame
    best_observed: pd.Series
    cross_validation_rmse: float
    objective_tolerance: float
    certificate: Dict[str, object]
    partition_cells: pd.DataFrame = field(default_factory=pd.DataFrame)


def _stable_id(payload: Mapping) -> str:
    value = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def generate_exploration_design(
    bounds: Mapping[str, Sequence[float]],
    count: int,
    seed: int,
    validator: Optional[Callable[[Mapping[str, float]], bool]] = None,
) -> pd.DataFrame:
    """Generate a constraint-aware LHS exploration design.

    Rejected designs are replenished from independently seeded LHS batches.
    This preserves broad stratified coverage without silently accepting
    geometrically invalid antenna models.
    """

    normalized = {name: (float(v[0]), float(v[1])) for name, v in bounds.items()}
    if count <= 0:
        raise ValueError("count must be positive")
    accepted: list[dict] = []
    attempt = 0
    maximum_attempts = 50
    while len(accepted) < count and attempt < maximum_attempts:
        remaining = count - len(accepted)
        batch_size = max(remaining * 2, 16)
        batch = latin_hypercube_sampling(batch_size, normalized, seed + 7919 * attempt)
        for record in batch.to_dict("records"):
            design = {name: float(record[name]) for name in normalized}
            if validator is None or bool(validator(design)):
                accepted.append(design)
                if len(accepted) == count:
                    break
        attempt += 1
    if len(accepted) < count:
        raise ValueError("几何约束下无法生成足够的全域探索样本，请检查初始范围或约束")
    frame = pd.DataFrame(accepted)
    frame.insert(0, "design_id", [f"domain_lf_{index:04d}" for index in range(len(frame))])
    return frame


class _RBFEnsemble:
    """Bootstrap Gaussian-kernel ridge ensemble with deterministic tuning."""

    def __init__(self, ensemble_size: int, seed: int):
        self.ensemble_size = int(ensemble_size)
        self.seed = int(seed)
        self.models: list[tuple[np.ndarray, np.ndarray, float]] = []
        self.y_mean = 0.0
        self.y_scale = 1.0
        self.length_scale = 0.35
        self.cv_rmse = float("inf")

    @staticmethod
    def _kernel(left: np.ndarray, right: np.ndarray, length_scale: float) -> np.ndarray:
        distance = np.sum((left[:, None, :] - right[None, :, :]) ** 2, axis=2)
        return np.exp(-0.5 * distance / max(length_scale**2, 1e-12))

    @classmethod
    def _solve(cls, x: np.ndarray, y: np.ndarray, length_scale: float, ridge: float):
        kernel = cls._kernel(x, x, length_scale)
        kernel.flat[:: len(kernel) + 1] += ridge
        try:
            weights = np.linalg.solve(kernel, y)
        except np.linalg.LinAlgError:
            weights = np.linalg.lstsq(kernel, y, rcond=1e-10)[0]
        return weights

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_RBFEnsemble":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(x) != len(y) or len(x) < 8:
            raise ValueError("RBF design and objective must contain at least eight equal-length rows")
        self.y_mean = float(np.mean(y))
        self.y_scale = max(float(np.std(y)), 1e-9)
        target = (y - self.y_mean) / self.y_scale
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(x))
        validation_count = max(2, int(round(0.2 * len(x))))
        validation = order[:validation_count]
        training = order[validation_count:]
        if len(training) < 6:
            training, validation = order[:-2], order[-2:]
        best = None
        for length_scale in (0.16, 0.24, 0.35, 0.50, 0.72, 1.0):
            for ridge in (1e-6, 1e-4, 3e-3, 3e-2):
                weights = self._solve(x[training], target[training], length_scale, ridge)
                prediction = self._kernel(x[validation], x[training], length_scale) @ weights
                rmse = float(np.sqrt(np.mean((prediction - target[validation]) ** 2)))
                if best is None or rmse < best[0]:
                    best = (rmse, length_scale, ridge)
        assert best is not None
        _, self.length_scale, selected_ridge = best

        # A deterministic five-fold-like repeated holdout estimate is used as
        # the irreducible uncertainty floor of the bootstrap spread.
        errors = []
        fold_count = min(5, max(2, len(x) // 8))
        folds = np.array_split(order, fold_count)
        for held_out in folds:
            keep = np.setdiff1d(order, held_out, assume_unique=False)
            weights = self._solve(x[keep], target[keep], self.length_scale, selected_ridge)
            prediction = self._kernel(x[held_out], x[keep], self.length_scale) @ weights
            errors.extend((prediction - target[held_out]).tolist())
        self.cv_rmse = float(np.sqrt(np.mean(np.square(errors))) * self.y_scale)

        self.models.clear()
        sample_count = len(x)
        for model_index in range(self.ensemble_size):
            model_rng = np.random.default_rng(self.seed + 104729 * (model_index + 1))
            indices = model_rng.integers(0, sample_count, size=sample_count)
            # Small scale/ridge jitter avoids an unrealistically identical bag.
            length_scale = self.length_scale * float(np.exp(model_rng.normal(0.0, 0.10)))
            ridge = selected_ridge * float(np.exp(model_rng.normal(0.0, 0.35)))
            centers = x[indices]
            weights = self._solve(centers, target[indices], length_scale, ridge)
            self.models.append((centers, weights, length_scale))
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        matrix = np.column_stack(
            [
                self._kernel(x, centers, length_scale) @ weights
                for centers, weights, length_scale in self.models
            ]
        )
        matrix = self.y_mean + self.y_scale * matrix
        mean = np.mean(matrix, axis=1)
        spread = np.std(matrix, axis=1, ddof=1)
        # The validation residual is a conservative floor; ensemble spread
        # alone tends to vanish near duplicated bootstrap centers.
        uncertainty = np.sqrt(spread**2 + self.cv_rmse**2)
        return mean, uncertainty


def _normalize(
    frame: pd.DataFrame, bounds: Mapping[str, Sequence[float]]
) -> np.ndarray:
    names = list(bounds)
    lower = np.asarray([float(bounds[name][0]) for name in names])
    upper = np.asarray([float(bounds[name][1]) for name in names])
    return (frame[names].to_numpy(dtype=float) - lower) / (upper - lower)


def _physical(unit: np.ndarray, bounds: Mapping[str, Sequence[float]]) -> np.ndarray:
    names = list(bounds)
    lower = np.asarray([float(bounds[name][0]) for name in names])
    upper = np.asarray([float(bounds[name][1]) for name in names])
    return lower + np.asarray(unit, dtype=float) * (upper - lower)


def _rank_importance(
    model: _RBFEnsemble,
    probe: np.ndarray,
    names: Sequence[str],
    morris_assessment: Optional[pd.DataFrame],
) -> pd.DataFrame:
    step = 0.015
    measures = []
    for dimension, name in enumerate(names):
        lower = probe.copy()
        upper = probe.copy()
        lower[:, dimension] = np.clip(lower[:, dimension] - step, 0.0, 1.0)
        upper[:, dimension] = np.clip(upper[:, dimension] + step, 0.0, 1.0)
        before, _ = model.predict(lower)
        after, _ = model.predict(upper)
        denominator = np.maximum(upper[:, dimension] - lower[:, dimension], 1e-12)
        derivative = (after - before) / denominator
        measures.append(float(np.mean(derivative**2)))
    dgsm = np.asarray(measures, dtype=float)
    dgsm_share = dgsm / max(float(np.sum(dgsm)), 1e-24)

    prior = np.zeros(len(names), dtype=float)
    interaction = np.zeros(len(names), dtype=float)
    if morris_assessment is not None and not morris_assessment.empty:
        indexed = morris_assessment.set_index("parameter")
        prior_column = "combined_importance" if "combined_importance" in indexed else "importance"
        for index, name in enumerate(names):
            if name in indexed.index:
                prior[index] = float(indexed.loc[name, prior_column])
                mu_star = abs(float(indexed.loc[name, "mu_star"]))
                sigma = abs(float(indexed.loc[name, "sigma"]))
                interaction[index] = sigma / max(mu_star, 1e-12)
        if prior.sum() > 0:
            prior /= prior.sum()
    combined = dgsm_share if prior.sum() <= 0 else 0.60 * dgsm_share + 0.40 * prior
    combined /= max(float(combined.sum()), 1e-24)
    frame = pd.DataFrame(
        {
            "parameter": list(names),
            "dgsm": dgsm,
            "dgsm_importance": dgsm_share,
            "morris_importance": prior,
            "interaction_ratio": interaction,
            "combined_importance": combined,
        }
    ).sort_values("combined_importance", ascending=False).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    frame["cumulative_importance"] = frame["combined_importance"].cumsum()
    return frame


def _select_sensitive(
    frame: pd.DataFrame,
    settings: DomainDiscoverySettings,
    forced_parameters: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    frame = frame.copy()
    selected = []
    minimum = min(int(settings.minimum_sensitive_parameters), len(frame))
    forced = set(forced_parameters or ())
    for index, row in frame.iterrows():
        before = float(frame.iloc[:index]["combined_importance"].sum())
        keep = index < minimum or before < float(settings.sensitivity_coverage)
        # Strong Morris dispersion protects parameters involved in nonlinear
        # or interaction effects from being prematurely fixed.
        keep = keep or float(row["interaction_ratio"]) >= 1.0
        selected.append(bool(keep or str(row["parameter"]) in forced))
    frame["selected"] = selected
    frame["classification"] = np.where(
        frame["selected"],
        np.where(frame["interaction_ratio"] >= 1.0, "敏感/交互保护", "敏感/保留"),
        "低敏感/保留范围复查",
    )
    return frame


def _padded_interval(
    values: np.ndarray,
    original_lower: float,
    original_upper: float,
    quantile: float,
    minimum_fraction: float,
) -> tuple[float, float]:
    span = original_upper - original_lower
    # A quantile can silently discard a small, disconnected optimum basin.
    # Keep the legacy argument for config compatibility, but never trim tails.
    lower = float(np.min(values))
    upper = float(np.max(values))
    padding = 0.05 * span
    lower, upper = max(original_lower, lower - padding), min(original_upper, upper + padding)
    minimum_width = minimum_fraction * span
    if upper - lower < minimum_width:
        center = 0.5 * (lower + upper)
        lower = max(original_lower, center - minimum_width / 2.0)
        upper = min(original_upper, center + minimum_width / 2.0)
        if upper - lower < minimum_width:
            if lower <= original_lower + 1e-12:
                upper = min(original_upper, original_lower + minimum_width)
            else:
                lower = max(original_lower, original_upper - minimum_width)
    return float(lower), float(upper)


def discover_parameter_domain(
    evaluations: pd.DataFrame,
    bounds: Mapping[str, Sequence[float]],
    settings: DomainDiscoverySettings,
    morris_assessment: Optional[pd.DataFrame] = None,
    forced_parameters: Optional[Sequence[str]] = None,
    validator: Optional[Callable[[Mapping[str, float]], bool]] = None,
) -> DomainDiscoveryResult:
    """Infer sensitive parameters and conservative ranges from evaluations.

    ``evaluations`` must contain every parameter column and a finite
    ``objective`` column.  Lower objective values are assumed better.
    """

    settings.validate(bounds)
    names = list(bounds)
    missing = set(names + ["objective"]).difference(evaluations.columns)
    if missing:
        raise ValueError(f"设计域发现数据缺少列：{sorted(missing)}")
    clean = evaluations.replace([np.inf, -np.inf], np.nan).dropna(subset=names + ["objective"])
    if len(clean) < max(8, 2 * len(names)):
        raise ValueError("有效探索样本不足，无法建立设计域模型")
    unit = _normalize(clean, bounds)
    if np.any((unit < -1e-10) | (unit > 1.0 + 1e-10)):
        raise ValueError("探索样本超出原始范围，不能混用不同设计域的数据")
    objective = clean["objective"].to_numpy(dtype=float)
    model = _RBFEnsemble(settings.ensemble_size, settings.random_seed).fit(unit, objective)

    pool_frame = latin_hypercube_sampling(
        int(settings.candidate_pool_size),
        {name: (0.0, 1.0) for name in names},
        int(settings.random_seed) + 1709,
    )
    pool_unit = pool_frame[names].to_numpy(dtype=float)
    boxes_low, boxes_high = partition_unit_domain(len(names), settings.partition_budget)
    pool_unit = np.vstack((pool_unit, (boxes_low + boxes_high) / 2.0))
    if validator is not None:
        pool_physical = _physical(pool_unit, bounds)
        feasible = np.asarray(
            [
                bool(validator({name: float(value) for name, value in zip(names, row)}))
                for row in pool_physical
            ],
            dtype=bool,
        )
        pool_unit = pool_unit[feasible]
        if len(pool_unit) < max(100, 10 * len(names)):
            raise ValueError(
                "参数约束使设计域候选池过小；请放宽初始范围或提高候选池数量"
            )
    pool_mean, pool_std = model.predict(pool_unit)
    lower_confidence = pool_mean - float(settings.confidence_kappa) * pool_std
    physical = _physical(pool_unit, bounds)

    assessment = _rank_importance(
        model,
        pool_unit[: min(1500, len(pool_unit))],
        names,
        morris_assessment,
    )
    assessment = _select_sensitive(assessment, settings, forced_parameters)
    selected_names = set(assessment.loc[assessment["selected"], "parameter"])

    best_index = int(np.argmin(objective))
    best = clean.iloc[best_index].copy()
    objective_span = max(float(np.ptp(objective)), abs(float(best["objective"])) * 0.05, 1e-6)
    tolerance = max(
        float(settings.objective_tolerance_fraction) * objective_span,
        1.5 * float(model.cv_rmse),
    )
    threshold = float(best["objective"]) + tolerance
    potential = lower_confidence <= threshold
    minimum_potential = max(50, int(round(0.01 * len(pool_unit))))
    if int(np.sum(potential)) < minimum_potential:
        potential_indices = np.argsort(lower_confidence)[:minimum_potential]
        potential = np.zeros(len(pool_unit), dtype=bool)
        potential[potential_indices] = True

    range_records = []
    range_lookup = {}
    competitive = clean.loc[clean["objective"] <= threshold, names].to_numpy(dtype=float)
    for dimension, name in enumerate(names):
        original_lower, original_upper = map(float, bounds[name])
        if name in selected_names:
            lower, upper = _padded_interval(
                np.concatenate((physical[potential, dimension], competitive[:, dimension])),
                original_lower,
                original_upper,
                float(settings.potential_quantile),
                float(settings.minimum_range_fraction),
            )
        else:
            # Low importance is not proof that freezing this dimension is safe.
            lower, upper = original_lower, original_upper
        range_lookup[name] = (lower, upper)
        range_records.append(
            {
                "parameter": name,
                "selected": name in selected_names,
                "training_selected": True,
                "original_lower": original_lower,
                "original_upper": original_upper,
                "recommended_lower": lower,
                "recommended_upper": upper,
                "range_fraction": (upper - lower) / (original_upper - original_lower),
                "best_observed_value": float(best[name]),
            }
        )
    ranges = pd.DataFrame(range_records)

    inside = np.ones(len(pool_unit), dtype=bool)
    for dimension, name in enumerate(names):
        if name not in selected_names:
            continue
        lower, upper = range_lookup[name]
        inside &= (physical[:, dimension] >= lower) & (physical[:, dimension] <= upper)
    outside = ~inside
    outside_indices = np.where(outside)[0]
    if len(outside_indices):
        ordered_outside = outside_indices[np.argsort(lower_confidence[outside_indices])]
    else:
        ordered_outside = np.asarray([], dtype=int)

    # Greedy maximin selection prevents all challenges collapsing into one
    # local pocket with the same optimistic prediction.
    challenge_indices: list[int] = []
    target_challenges = int(settings.challenges_per_round)
    for index in ordered_outside:
        if not challenge_indices:
            challenge_indices.append(int(index))
        else:
            distance = np.min(
                np.linalg.norm(pool_unit[index] - pool_unit[challenge_indices], axis=1)
            )
            if distance >= 0.12 or len(ordered_outside) <= target_challenges:
                challenge_indices.append(int(index))
        if len(challenge_indices) >= target_challenges:
            break
    if len(challenge_indices) < target_challenges:
        for index in ordered_outside:
            if int(index) not in challenge_indices:
                challenge_indices.append(int(index))
            if len(challenge_indices) >= target_challenges:
                break

    candidates = pd.DataFrame(physical, columns=names)
    candidates.insert(0, "candidate_id", [f"candidate_{i:05d}" for i in range(len(candidates))])
    candidates["predicted_objective"] = pool_mean
    candidates["uncertainty"] = pool_std
    candidates["lower_confidence_bound"] = lower_confidence
    candidates["potential_optimum"] = potential
    candidates["inside_recommended_domain"] = inside
    challenges = candidates.iloc[challenge_indices].copy().reset_index(drop=True)
    challenges.insert(0, "challenge_rank", np.arange(1, len(challenges) + 1))
    if len(challenges):
        challenges["design_id"] = [
            f"domain_challenge_{_stable_id({name: float(row[name]) for name in names})}"
            for _, row in challenges.iterrows()
        ]

    exploit_count = max(2, int(settings.challenges_per_round) // 2)
    exploit_indices: list[int] = []
    for index in np.argsort(pool_mean):
        if exploit_indices:
            distance = np.min(
                np.linalg.norm(pool_unit[index] - pool_unit[exploit_indices], axis=1)
            )
            if distance < 0.08:
                continue
        exploit_indices.append(int(index))
        if len(exploit_indices) >= exploit_count:
            break
    exploitation = candidates.iloc[exploit_indices].copy().reset_index(drop=True)
    exploitation["purpose"] = "predicted_optimum"
    if len(exploitation):
        exploitation["design_id"] = [
            f"domain_exploit_{_stable_id({name: float(row[name]) for name in names})}"
            for _, row in exploitation.iterrows()
        ]
    challenge_infill = challenges.copy()
    challenge_infill["purpose"] = "outside_range_challenge"
    infill = pd.concat([exploitation, challenge_infill], ignore_index=True)

    outside_optimistic = float(np.min(lower_confidence[outside])) if np.any(outside) else None
    outside_excluded = bool(outside_optimistic is None or outside_optimistic > threshold)
    best_unit = unit[best_index]
    original_boundary_risk = bool(np.any((best_unit < 0.03) | (best_unit > 0.97)))
    rmse_ratio = float(model.cv_rmse / max(objective_span, 1e-12))
    score = 0
    score += 30 if rmse_ratio <= 0.10 else 15 if rmse_ratio <= 0.20 else 0
    score += 30 if outside_excluded else 0
    score += 20 if not original_boundary_risk else 0
    score += 10 if len(clean) >= 8 * len(names) else 5 if len(clean) >= 5 * len(names) else 0
    # HF and fixed-variable perturbation evidence are added by the controller.
    level = "Medium" if score >= 55 else "Low"
    certificate = {
        "level": level,
        "score": int(score),
        "scope": "finite candidate-pool empirical evidence, not a coverage probability",
        "claim_type": "empirical_proposal",
        "global_optimum_certified": False,
        "conditional_optimum_enclosure": False,
        "range_status": "等待 HF 验证；仅为候选范围",
        "sample_count": int(len(clean)),
        "candidate_pool_size": int(len(candidates)),
        "cv_rmse": float(model.cv_rmse),
        "cv_rmse_to_objective_span": rmse_ratio,
        "outside_optimistic_objective": outside_optimistic,
        "outside_domain_excluded": outside_excluded,
        "original_boundary_risk": original_boundary_risk,
        "hf_validated": False,
        "fixed_parameters_rechecked": False,
        "warning": (
            "This certificate is statistical evidence over the supplied original bounds; "
            "it is not a proof of a continuous global optimum."
        ),
    }
    assessment = assessment.merge(
        ranges.drop(columns=["selected"]), on="parameter", how="left"
    )
    return DomainDiscoveryResult(
        settings=settings,
        parameter_assessment=assessment,
        recommended_ranges=ranges,
        candidate_predictions=candidates,
        challenge_points=challenges,
        infill_points=infill,
        best_observed=best,
        cross_validation_rmse=float(model.cv_rmse),
        objective_tolerance=float(tolerance),
        certificate=certificate,
    )


def run_adaptive_discovery(
    evaluator: Callable[[Mapping[str, float]], float],
    bounds: Mapping[str, Sequence[float]],
    settings: DomainDiscoverySettings,
    morris_assessment: Optional[pd.DataFrame] = None,
    validator: Optional[Callable[[Mapping[str, float]], bool]] = None,
) -> tuple[DomainDiscoveryResult, pd.DataFrame, pd.DataFrame]:
    """Run the complete LF-like adaptive loop for deterministic validation.

    This helper is also useful for fake-simulator and analytical benchmarks.
    Real CST execution uses the same ``discover_parameter_domain`` function but
    evaluates the emitted designs through ``CampaignController``.
    """

    settings.validate(bounds)
    names = list(bounds)
    design = generate_exploration_design(
        bounds, int(settings.initial_samples), int(settings.random_seed), validator=validator
    )
    evaluations = design.copy()
    evaluations["objective"] = [
        float(evaluator({name: float(row[name]) for name in names}))
        for _, row in evaluations.iterrows()
    ]
    history = []
    result = None
    for round_index in range(int(settings.adaptive_rounds) + 1):
        result = discover_parameter_domain(
            evaluations,
            bounds,
            settings,
            morris_assessment=morris_assessment,
            validator=validator,
        )
        history.append(
            {
                "round": round_index,
                "sample_count": len(evaluations),
                "best_objective": float(evaluations["objective"].min()),
                "cv_rmse": result.cross_validation_rmse,
                "certificate_score": result.certificate["score"],
                "outside_domain_excluded": result.certificate["outside_domain_excluded"],
            }
        )
        if round_index >= int(settings.adaptive_rounds) or result.infill_points.empty:
            break
        challenges = result.infill_points.copy()
        new_rows = []
        for _, row in challenges.iterrows():
            parameters = {name: float(row[name]) for name in names}
            candidate_unit = _normalize(pd.DataFrame([parameters]), bounds)[0]
            existing_unit = _normalize(evaluations, bounds)
            if float(np.min(np.linalg.norm(existing_unit - candidate_unit, axis=1))) < 1e-7:
                continue
            new_rows.append(
                {
                    "design_id": str(row["design_id"]),
                    **parameters,
                    "objective": float(evaluator(parameters)),
                }
            )
        if not new_rows:
            break
        evaluations = pd.concat([evaluations, pd.DataFrame(new_rows)], ignore_index=True)
    assert result is not None

    # One-at-a-time boundary perturbations of provisionally fixed parameters
    # test the assumption that freezing them cannot yield a practically
    # relevant improvement.  A disproved parameter is forced back into the
    # active set before final ranges are reported.
    fixed = result.parameter_assessment.loc[
        ~result.parameter_assessment["selected"], "parameter"
    ].tolist()
    recheck_rows = []
    forced = []
    incumbent = float(evaluations["objective"].min())
    base = evaluations.loc[evaluations["objective"].idxmin()]
    for name in fixed:
        lower, upper = map(float, bounds[name])
        for fraction in (0.0, 0.25, 0.75, 1.0):
            parameters = {key: float(base[key]) for key in names}
            parameters[name] = lower + fraction * (upper - lower)
            if validator is not None and not bool(validator(parameters)):
                continue
            objective = float(evaluator(parameters))
            recheck_rows.append(
                {
                    "design_id": f"fixed_recheck_{name}_{fraction:.2f}",
                    **parameters,
                    "objective": objective,
                }
            )
            if objective < incumbent - float(result.objective_tolerance):
                forced.append(name)
    if recheck_rows:
        evaluations = pd.concat([evaluations, pd.DataFrame(recheck_rows)], ignore_index=True)
        result = discover_parameter_domain(
            evaluations,
            bounds,
            settings,
            morris_assessment=morris_assessment,
            forced_parameters=forced,
            validator=validator,
        )
    result.certificate["fixed_parameters_rechecked"] = True
    result.certificate["fixed_parameter_recheck_count"] = len(recheck_rows)
    result.certificate["parameters_reactivated_by_recheck"] = sorted(set(forced))
    result.certificate["score"] = min(100, int(result.certificate["score"]) + 10)
    if int(result.certificate["score"]) >= 80:
        result.certificate["level"] = "Medium"
    return result, evaluations, pd.DataFrame(history)
