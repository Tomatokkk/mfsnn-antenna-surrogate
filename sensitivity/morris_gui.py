"""GUI for pre-model CST + Morris parameter screening."""

from __future__ import annotations

import os
import json
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

from shared.config import parameter_catalog
from windows_cst_runner.workflow import AdvancedSection

from .analyzer import (
    MEAN_S11_DB,
    NEGATIVE_MATCHED_BANDWIDTH,
    TARGET_VIOLATION,
    WORST_S11_DB,
)
from .cst_screening import CSTMorrisController
from .domain_controller import CSTDomainDiscoveryController
from .domain_discovery import DomainDiscoverySettings
from .morris import RESONANCE_FREQUENCY_ERROR, MorrisSettings
from .engineering_domain import EngineeringDomain


MORRIS_METRIC_LABELS = {
    "目标频段最差 S11": WORST_S11_DB,
    "高于目标值的超限惩罚": TARGET_VIOLATION,
    "目标频段平均 S11": MEAN_S11_DB,
    "低于目标值的有效带宽（平滑）": NEGATIVE_MATCHED_BANDWIDTH,
    "共振频率与目标值的偏差": RESONANCE_FREQUENCY_ERROR,
}

CPW_SCREENING_BOUNDS = {
    "Rx": (5.0, 15.5),
    "Ry": (5.0, 15.5),
    "Gx": (6.0, 11.0),
    "Gy": (6.0, 11.0),
    "H1": (5.5, 8.5),
    "w1": (2.0, 4.0),
    "w0": (1.2, 2.0),
    "g": (0.15, 0.55),
}


class MorrisScreeningTab:
    def __init__(self, parent, app):
        self.parent = parent
        self.app = app
        self.controller = None
        self.screening_controller = None
        self.range_controller = None
        self.result = None
        self.domain_result = None
        self.screening_signature = None
        self.domain_signature = None
        self.operation_signature = None
        self.active_operation = ""
        self.training_choices = {}
        self.parameter_rows = {}
        frequency = app.config_data.get("frequency", {})
        self.variables = {
            "metric": tk.StringVar(value="目标频段最差 S11"),
            "start_ghz": tk.StringVar(value=str(frequency.get("start_ghz", 2.0))),
            "stop_ghz": tk.StringVar(value=str(frequency.get("stop_ghz", 10.0))),
            "target_s11_db": tk.StringVar(value="-10"),
            "target_frequency_ghz": tk.StringVar(
                value=str((float(frequency.get("start_ghz", 2.0)) + float(frequency.get("stop_ghz", 10.0))) / 2)
            ),
            "trajectories": tk.StringVar(value="8"),
            "levels": tk.StringVar(value="6"),
            "candidate_trajectories": tk.StringVar(value="80"),
            "random_seed": tk.StringVar(value="42"),
            "domain_initial_samples": tk.StringVar(value="64"),
            "domain_rounds": tk.StringVar(value="2"),
            "domain_infill": tk.StringVar(value="8"),
            "domain_hf_samples": tk.StringVar(value="8"),
            "domain_candidate_pool": tk.StringVar(value="12000"),
            "domain_ensemble": tk.StringVar(value="24"),
            "domain_kappa": tk.StringVar(value="2.0"),
            "domain_partition": tk.StringVar(value="128"),
            "domain_lipschitz": tk.StringVar(value=""),
            "domain_error_bound": tk.StringVar(value="0.0"),
            "domain_tolerance": tk.StringVar(value="0.5"),
        }
        self._build()
        for variable in self.variables.values():
            variable.trace_add("write", self._inputs_changed)
        for row in self.parameter_rows.values():
            for variable in row.values():
                variable.trace_add("write", self._inputs_changed)

    def _build(self):
        self.steps = ttk.Notebook(self.parent)
        self.steps.pack(fill="both", expand=True)
        self.screening_page = ttk.Frame(self.steps, padding=8)
        self.range_page = ttk.Frame(self.steps, padding=8)
        self.steps.add(self.screening_page, text="① 找敏感参数")
        self.steps.add(self.range_page, text="② 搜索并验证范围")
        self.app.workflow.groups["screening"] = self.steps
        self.app.workflow.pages["sensitive_parameters"] = ("screening", self.screening_page)
        self.app.workflow.pages["range_search"] = ("screening", self.range_page)
        self._build_screening_page()
        self._build_range_page()

    def _build_screening_page(self):
        ttk.Label(
            self.screening_page,
            text=(
                "无需代理模型：先让候选参数沿 Morris 轨迹逐个变化，直接运行少量 CST LF，"
                "用 μ* 识别总体影响、用 σ 识别非线性和交互，再决定正式 MFSNN 的输入。"
                "筛选只评估给定范围，不保证范围包含全局最优解。"
            ),
            foreground="#1261a0",
            wraplength=1100,
        ).pack(anchor="w", pady=(0, 6))
        body = ttk.Panedwindow(self.screening_page, orient="horizontal")
        body.pack(fill="both", expand=True)
        setup = ttk.Frame(body, padding=(0, 0, 6, 0))
        results = ttk.Frame(body, padding=(6, 0, 0, 0))
        body.add(setup, weight=3)
        body.add(results, weight=2)

        candidate_box = ttk.LabelFrame(setup, text="候选结构参数与初始范围", padding=6)
        candidate_box.pack(fill="both", expand=True, pady=(0, 6))
        host = ttk.Frame(candidate_box)
        host.pack(fill="both", expand=True)
        canvas = tk.Canvas(host, highlightthickness=0, height=300)
        scrollbar = ttk.Scrollbar(host, orient="vertical", command=canvas.yview)
        self.parameter_host = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=self.parameter_host, anchor="nw")
        self.parameter_host.bind(
            "<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._render_parameters()

        settings = ttk.LabelFrame(setup, text="Morris 与目标性能", padding=7)
        settings.pack(fill="x", pady=(0, 6))
        fields = (
            ("性能指标", "metric"),
            ("起始频率 (GHz)", "start_ghz"),
            ("终止频率 (GHz)", "stop_ghz"),
            ("目标 S11 (dB)", "target_s11_db"),
            ("目标共振频率 (GHz)", "target_frequency_ghz"),
            ("轨迹数 r", "trajectories"),
            ("离散层级 p（偶数）", "levels"),
            ("候选轨迹数", "candidate_trajectories"),
            ("随机种子", "random_seed"),
        )
        for index, (label, key) in enumerate(fields):
            row, group = divmod(index, 2)
            column = group * 2
            ttk.Label(settings, text=label).grid(row=row, column=column, sticky="w", pady=2)
            if key == "metric":
                widget = ttk.Combobox(
                    settings,
                    textvariable=self.variables[key],
                    values=list(MORRIS_METRIC_LABELS),
                    state="readonly",
                    width=20,
                )
            else:
                widget = ttk.Entry(settings, textvariable=self.variables[key], width=16)
            widget.grid(row=row, column=column + 1, sticky="ew", padx=(8, 8), pady=2)
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=1)

        actions = ttk.Frame(setup)
        actions.pack(fill="x")
        for index, (label, command) in enumerate((
            ("1. 生成筛选任务", lambda: self._start("prepare")),
            ("2. 构建预览模型", lambda: self._start("preview")),
            ("3. 确认模型正确", lambda: self._start("approve")),
            ("4. 开始/续跑 LF", lambda: self._start("run")),
            ("分析已有结果", lambda: self._start("analyze")),
        )):
            ttk.Button(actions, text=label, command=command).grid(row=index // 3, column=index % 3, sticky="ew", padx=(0, 4), pady=2)
        for column in range(3):
            actions.columnconfigure(column, weight=1)
        self.stop_button = ttk.Button(actions, text="停止", command=self.stop, state="disabled")
        self.stop_button.grid(row=1, column=2, sticky="ew", pady=2)
        self.status = ttk.Label(setup, text="先选择候选参数和范围", foreground="#1261a0")
        self.status.pack(fill="x", pady=(6, 2))
        self.progress = ttk.Progressbar(setup, mode="determinate")
        self.progress.pack(fill="x")

        toolbar = ttk.Frame(results)
        toolbar.pack(fill="x", pady=(0, 5))
        self.next_button = ttk.Button(
            toolbar, text="进入第二步：搜索范围 →", command=self.enter_range_search, state="disabled"
        )
        self.next_button.pack(side="left")
        ttk.Button(toolbar, text="打开结果目录", command=self.open_results).pack(
            side="left", padx=6
        )
        columns = ("rank", "parameter", "importance", "mu_star", "sigma", "range", "recommendation")
        self.tree = ttk.Treeview(results, columns=columns, show="headings", height=12)
        headings = {
            "rank": "排名",
            "parameter": "参数",
            "importance": "重要度",
            "mu_star": "μ*",
            "sigma": "σ",
            "range": "原始筛选范围",
            "recommendation": "建议",
        }
        for name in columns:
            self.tree.heading(name, text=headings[name])
            width = 128 if name == "range" else 100 if name == "recommendation" else 68
            self.tree.column(name, width=width, anchor="center")
        self.tree.pack(fill="x")
        ttk.Label(
            results,
            text="μ* 高表示总体影响强；σ 高表示非线性或交互强，不能仅因 μ* 中等就删除。",
            foreground="#52606d",
            wraplength=520,
        ).pack(anchor="w", pady=5)
        log_box = ttk.LabelFrame(results, text="CST Morris Log", padding=4)
        log_box.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_box, wrap="word", font=("Consolas", 8), state="disabled")
        log_scroll = ttk.Scrollbar(log_box, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    def _build_range_page(self):
        ttk.Label(self.range_page, text=(
            "在原始设计域中继续探索：全域 LHS → 候选范围 → 范围外反证与低敏感参数复查 → HF 配对验证。\n"
            "经验范围不是全局最优保证；证据不足时保留原范围。不能发现原始允许范围以外的最优解。"
        ), foreground="#1261a0", wraplength=1100).pack(anchor="w", pady=(0, 6))
        body = ttk.Panedwindow(self.range_page, orient="horizontal")
        body.pack(fill="both", expand=True)
        setup_host, results = ttk.Frame(body, padding=(0, 0, 8, 0)), ttk.Frame(body)
        body.add(setup_host, weight=2)
        body.add(results, weight=3)
        self.range_canvas = tk.Canvas(setup_host, highlightthickness=0, width=450)
        scroll_setup = ttk.Scrollbar(setup_host, orient="vertical", command=self.range_canvas.yview)
        self.range_canvas.configure(yscrollcommand=scroll_setup.set)
        scroll_setup.pack(side="right", fill="y")
        self.range_canvas.pack(side="left", fill="both", expand=True)
        setup = ttk.Frame(self.range_canvas)
        self.range_setup = setup
        setup_id = self.range_canvas.create_window((0, 0), window=setup, anchor="nw")
        self.range_canvas.bind("<Configure>", lambda event: self.range_canvas.itemconfigure(setup_id, width=event.width))
        setup.bind("<Configure>", lambda _event: self.range_canvas.configure(scrollregion=self.range_canvas.bbox("all")))
        self.inherited_summary = ttk.Label(setup, text="请先完成第一步 Morris 分析，再点击“进入第二步”。", wraplength=450)
        self.inherited_summary.pack(fill="x", pady=(0, 8))
        settings = ttk.LabelFrame(setup, text="补充仿真预算", padding=8)
        settings.pack(fill="x")
        for index, (label, key) in enumerate((
            ("初始全域 LF 样本", "domain_initial_samples"),
            ("补充探索轮数", "domain_rounds"),
            ("每轮范围外反证点", "domain_infill"),
            ("HF 配对验证样本", "domain_hf_samples"),
        )):
            ttk.Label(settings, text=label).grid(row=index, column=0, sticky="w", pady=3)
            ttk.Entry(settings, textvariable=self.variables[key], width=12).grid(row=index, column=1, sticky="ew", padx=8)
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text="每轮还会补充范围内预测较优点；实际任务数会略多于反证点预算。", wraplength=420, foreground="#52606d").grid(row=4, column=0, columnspan=2, sticky="w", pady=5)
        self.advanced_section = AdvancedSection(setup, "高级设置与条件性数学界")
        self.advanced_section.pack(fill="x", pady=8)
        for index, (label, key) in enumerate((
            ("候选池大小", "domain_candidate_pool"),
            ("集成模型数", "domain_ensemble"),
            ("经验保守系数 κ（非置信概率）", "domain_kappa"),
            ("区域划分数", "domain_partition"),
            ("全域 Lipschitz 上界 K（未知留空）", "domain_lipschitz"),
            ("HF 指标绝对误差上界 η", "domain_error_bound"),
            ("最优性容差 ε（指标单位）", "domain_tolerance"),
        )):
            ttk.Label(self.advanced_section.body, text=label).grid(row=index, column=0, sticky="w", pady=2)
            ttk.Entry(self.advanced_section.body, textvariable=self.variables[key], width=10).grid(row=index, column=1, sticky="ew", padx=6)
        ttk.Label(self.advanced_section.body, text=(
            "只有独立论证的全域 K 与 HF 误差上界才能支持条件性数学结论；不能用样本斜率估计代替。K 基于归一化坐标。"
        ), wraplength=450, foreground="#52606d").grid(row=7, column=0, columnspan=2, sticky="w", pady=6)
        actions = ttk.Frame(setup)
        actions.pack(fill="x")
        for index, (label, operation) in enumerate((
            ("1. 生成范围搜索任务", "domain_prepare"),
            ("2. 构建预览模型", "domain_preview"),
            ("3. 确认模型正确", "domain_approve"),
            ("4. 开始/续跑 LF + HF", "domain_run"),
            ("分析已有范围结果", "domain_analyze"),
        )):
            ttk.Button(actions, text=label, command=lambda op=operation: self._start(op)).grid(
                row=index // 2, column=index % 2, sticky="ew", padx=(0, 4), pady=3
            )
        self.domain_stop_button = ttk.Button(actions, text="停止", command=self.stop, state="disabled")
        self.domain_stop_button.grid(row=2, column=1, sticky="ew", pady=3)
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        self.domain_status = ttk.Label(setup, text="等待第一步筛选结果", foreground="#1261a0", wraplength=460)
        self.domain_status.pack(fill="x", pady=8)
        self.domain_progress = ttk.Progressbar(setup, mode="determinate")
        self.domain_progress.pack(fill="x")
        self.evidence_text = ttk.Label(setup, text="", wraplength=460, foreground="#52606d")
        self.evidence_text.pack(fill="x", pady=8)
        self.choice_box = ttk.LabelFrame(setup, text="训练变量（默认不直接固定低敏感参数）", padding=6)
        self.choice_box.pack(fill="x")
        toolbar = ttk.Frame(results)
        toolbar.pack(fill="x", pady=(0, 6))
        self.apply_button = ttk.Button(toolbar, text="确认范围 → 训练代理模型", command=self.apply_recommendation, state="disabled")
        self.apply_button.pack(side="left")
        ttk.Button(toolbar, text="打开结果目录", command=self.open_results).pack(side="left", padx=6)
        columns = ("parameter", "sensitivity", "original", "range", "evidence")
        self.domain_tree = ttk.Treeview(results, columns=columns, show="headings", height=12)
        for key, title, width in (("parameter", "参数", 75), ("sensitivity", "敏感性", 125),
                                  ("original", "工程硬范围", 120), ("range", "建议训练范围", 130),
                                  ("evidence", "范围性质", 170)):
            self.domain_tree.heading(key, text=title)
            self.domain_tree.column(key, width=width, anchor="center")
        self.domain_tree.pack(fill="x")
        log_box = ttk.LabelFrame(results, text="范围搜索与 HF 验证日志", padding=4)
        log_box.pack(fill="both", expand=True, pady=(8, 0))
        self.domain_log_text = tk.Text(log_box, wrap="word", font=("Consolas", 8), state="disabled")
        scroll = ttk.Scrollbar(log_box, command=self.domain_log_text.yview)
        self.domain_log_text.configure(yscrollcommand=scroll.set)
        self.domain_log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self._bind_range_scroll(setup)

    def _bind_range_scroll(self, widget):
        widget.bind("<MouseWheel>", lambda event: self.range_canvas.yview_scroll(-int(event.delta / 120), "units"), add="+")
        for child in widget.winfo_children():
            self._bind_range_scroll(child)

    def _input_signature(self):
        bounds, baseline, settings = self._arguments()
        return json.dumps({"bounds": bounds, "baseline": baseline, "objective": settings.to_dict(),
                           "antenna": self.app.config_data.get("antenna"),
                           "frequency": self.app.config_data.get("frequency"),
                           "fidelity": self.app.config_data.get("fidelity"),
                           "engineering_domain": self.app.config_data.get("engineering_domain", {})}, sort_keys=True)

    def _range_signature(self):
        return self._input_signature() + json.dumps(self._domain_settings().to_dict(), sort_keys=True)

    def _screening_complete(self):
        return self.result is not None and self.result.completed_trajectories >= self.result.settings.trajectories

    def _inputs_changed(self, *_args):
        # Traces do not run model fitting or rebuild widgets while dragging.
        self.next_button.configure(state="disabled")
        self.apply_button.configure(state="disabled")
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            return
        try:
            if self._screening_complete() and self.screening_signature == self._input_signature():
                self.next_button.configure(state="normal")
            if self.domain_result is not None and self.domain_signature == self._range_signature() and self.domain_result.certificate.get("training_ready"):
                self.apply_button.configure(state="normal")
        except (ValueError, KeyError):
            pass

    def enter_range_search(self):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前任务结束，再进入范围搜索。")
            return
        try:
            if not self._screening_complete() or self.screening_signature != self._input_signature():
                raise ValueError("请先完成第一步分析；如参数、范围或指标已修改，需要重新筛选/分析。")
            bounds, _, settings = self._arguments()
        except ValueError as error:
            messagebox.showinfo("第一步尚未完成", str(error))
            return
        sensitive = self.result.parameter_sensitivity.loc[
            self.result.parameter_sensitivity["recommendation"] != "低/可固定", "parameter"
        ].tolist()
        self.inherited_summary.configure(text=(
            f"已继承 {len(bounds)} 个候选参数及其原始范围。\n敏感/交互保护参数：{', '.join(sensitive)}\n"
            f"目标频段：{settings.start_ghz:g}～{settings.stop_ghz:g} GHz。\n低敏感参数仍参与探索与复查。"
        ))
        try:
            engineering = EngineeringDomain.from_config(bounds, self.app.config_data).apply_cpw_envelope(self.app.config_data, self._arguments()[1])
        except ValueError as error:
            messagebox.showerror("工程边界配置无效", str(error))
            return
        if engineering.expanded:
            self.inherited_summary.configure(text=self.inherited_summary.cget("text") + "\n配置提供了更宽工程硬范围，第二步会探索初始范围之外，不用旧代理模型外推。")
        elif engineering.geometric_caps:
            self.inherited_summary.configure(text=self.inherited_summary.cget("text") + "\n已按基板包络排除几何不可能的上界部分。")
        self.steps.select(self.range_page)

    def _render_parameters(self):
        catalog = parameter_catalog(self.app.config_data)
        for column, label in enumerate(("分析", "参数", "代表值", "下界", "上界")):
            ttk.Label(
                self.parameter_host, text=label, font=("Microsoft YaHei UI", 8, "bold")
            ).grid(row=0, column=column, padx=3, sticky="w")
        antenna_name = str(self.app.config_data.get("antenna", {}).get("name", ""))
        for row, (name, spec) in enumerate(catalog.items(), start=1):
            value = float(spec["value"])
            supplied = spec.get("screening_bounds") or spec.get("bounds")
            if "antenna1" in antenna_name and name in CPW_SCREENING_BOUNDS:
                supplied = CPW_SCREENING_BOUNDS[name]
            if supplied:
                lower, upper = map(float, supplied)
            elif value > 0:
                lower, upper = 0.8 * value, 1.2 * value
            else:
                lower, upper = value - 1.0, value + 1.0
            default_active = bool(
                spec.get(
                    "screening_default",
                    name in CPW_SCREENING_BOUNDS
                    if "antenna1" in antenna_name
                    else spec.get("selected"),
                )
            )
            if str(spec.get("source", "")).startswith("implementation"):
                default_active = False
            values = {
                "active": tk.BooleanVar(value=default_active),
                "baseline": tk.StringVar(value=f"{value:g}"),
                "lower": tk.StringVar(value=f"{lower:g}"),
                "upper": tk.StringVar(value=f"{upper:g}"),
            }
            self.parameter_rows[name] = values
            ttk.Checkbutton(self.parameter_host, variable=values["active"]).grid(row=row, column=0)
            ttk.Label(self.parameter_host, text=name).grid(row=row, column=1, sticky="w", padx=3)
            for column, key in ((2, "baseline"), (3, "lower"), (4, "upper")):
                ttk.Entry(self.parameter_host, textvariable=values[key], width=10).grid(
                    row=row, column=column, padx=3, pady=2
                )

    def _arguments(self):
        bounds = {}
        baseline = {}
        for name, row in self.parameter_rows.items():
            baseline[name] = float(row["baseline"].get())
            if row["active"].get():
                bounds[name] = (float(row["lower"].get()), float(row["upper"].get()))
        settings = MorrisSettings(
            trajectories=int(self.variables["trajectories"].get()),
            levels=int(self.variables["levels"].get()),
            candidate_trajectories=int(self.variables["candidate_trajectories"].get()),
            random_seed=int(self.variables["random_seed"].get()),
            metric=MORRIS_METRIC_LABELS[self.variables["metric"].get()],
            start_ghz=float(self.variables["start_ghz"].get()),
            stop_ghz=float(self.variables["stop_ghz"].get()),
            target_s11_db=float(self.variables["target_s11_db"].get()),
            target_frequency_ghz=float(self.variables["target_frequency_ghz"].get()),
        )
        settings.validate(bounds)
        return bounds, baseline, settings

    def _domain_settings(self):
        return DomainDiscoverySettings(
            initial_samples=int(self.variables["domain_initial_samples"].get()),
            adaptive_rounds=int(self.variables["domain_rounds"].get()),
            challenges_per_round=int(self.variables["domain_infill"].get()),
            hf_validation_samples=int(self.variables["domain_hf_samples"].get()),
            candidate_pool_size=int(self.variables["domain_candidate_pool"].get()),
            ensemble_size=int(self.variables["domain_ensemble"].get()),
            confidence_kappa=float(self.variables["domain_kappa"].get()),
            random_seed=int(self.variables["random_seed"].get()),
            partition_budget=int(self.variables["domain_partition"].get()),
            lipschitz_constant=(float(self.variables["domain_lipschitz"].get()) if self.variables["domain_lipschitz"].get().strip() else None),
            simulation_error_bound=float(self.variables["domain_error_bound"].get()),
            optimality_tolerance=float(self.variables["domain_tolerance"].get()),
        )

    def _start(self, operation):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前任务结束。")
            return
        if not self.app._save_form():
            return
        try:
            bounds, baseline, settings = self._arguments()
            if operation.startswith("domain_"):
                if not self._screening_complete() or self.screening_signature != self._input_signature():
                    raise ValueError("请先完成第一步敏感度分析；参数、范围、指标或仿真设置变化后需重新分析。")
                discovery = self._domain_settings()
                discovery.validate(bounds)
                self.operation_signature = self._range_signature()
                self.controller = CSTDomainDiscoveryController(
                    self.app.config_data,
                    bounds,
                    baseline,
                    settings,
                    discovery,
                    morris_result=self.result,
                    event_callback=lambda event, payload: self.app.events.put(
                        ("morris", event, payload)
                    ),
                )
                self.range_controller = self.controller
            else:
                self.operation_signature = self._input_signature()
                self.controller = CSTMorrisController(
                    self.app.config_data,
                    bounds,
                    baseline,
                    settings,
                    event_callback=lambda event, payload: self.app.events.put(
                        ("morris", event, payload)
                    ),
                )
                self.screening_controller = self.controller
        except Exception as error:
            messagebox.showerror("参数筛选配置错误", str(error))
            return
        self.active_operation = operation
        stop_button = self.domain_stop_button if operation.startswith("domain_") else self.stop_button
        stop_button.configure(state="normal")
        status = self.domain_status if operation.startswith("domain_") else self.status
        status.configure(text=f"正在执行：{operation}")
        self.apply_button.configure(state="disabled")
        self.next_button.configure(state="disabled")
        self.app.worker_thread = threading.Thread(
            target=self._work, args=(operation,), daemon=True
        )
        self.app.worker_thread.start()

    def _work(self, operation):
        try:
            if operation == "prepare":
                self.controller.prepare(overwrite=False)
            elif operation == "preview":
                self.controller.build_preview()
            elif operation == "approve":
                self.controller.approve_preview()
            elif operation == "run":
                self.controller.run(resume=True)
            elif operation == "analyze":
                self.controller.analyze()
            elif operation == "domain_prepare":
                self.controller.prepare(overwrite=False)
            elif operation == "domain_preview":
                self.controller.build_preview()
            elif operation == "domain_approve":
                self.controller.approve_preview()
            elif operation == "domain_run":
                self.controller.run(resume=True)
            elif operation == "domain_analyze":
                self.controller.analyze()
            self.app.events.put(("morris", "operation_done", operation))
        except InterruptedError as error:
            self.app.events.put(("morris", "stopped", str(error)))
        except Exception:
            self.app.events.put(("morris", "error", traceback.format_exc()))

    def stop(self):
        if self.controller:
            self.controller.stop()
        status = self.domain_status if self.active_operation.startswith("domain_") else self.status
        status.configure(text="正在安全停止；当前 CST 样本完成后不再启动下一项")

    def handle_event(self, event, payload):
        if event == "log":
            self.append_log_batch([payload])
        elif event == "progress":
            self.progress.configure(maximum=max(int(payload["total"]), 1), value=payload["current"])
            self.status.configure(text=f"{payload['message']} · {payload['current']}/{payload['total']}")
        elif event == "prepared":
            count = len(payload["manifest"])
            self.status.configure(text=f"已生成 {count} 个 LF 筛选任务；下一步构建预览模型")
        elif event == "domain_prepared":
            count = len(payload["manifest"])
            self.domain_status.configure(text=f"已生成/恢复 {count} 个范围搜索任务；确认模型后可运行")
        elif event == "domain_progress":
            self.domain_progress.configure(maximum=max(int(payload["total"]), 1), value=payload["current"])
            self.domain_status.configure(text=f"{payload['message']} · {payload['current']}/{payload['total']}")
        elif event == "domain_log":
            self.append_log_batch([payload])
        elif event in ("preview_built", "domain_preview_built"):
            model_path = payload.get("project_path")
            status = self.domain_status if event.startswith("domain_") else self.status
            status.configure(text="预览模型已构建，请在 CST 中检查后点击确认")
            if model_path:
                try:
                    os.startfile(model_path)
                except OSError:
                    pass
            messagebox.showinfo(
                "筛选任务已暂停",
                "请在 CST 中检查候选参数代表结构、端口和边界。确认正确后点击“3. 确认模型正确”。",
            )
        elif event in ("preview_approved", "domain_preview_approved"):
            status = self.domain_status if event.startswith("domain_") else self.status
            status.configure(text="模型已确认，可以启动本步骤仿真")
        elif event == "completed":
            self.result = payload
            self._show_result(payload)
        elif event == "domain_completed":
            self.domain_result = payload
            self._show_domain_result(payload)
        elif event == "operation_done":
            self.stop_button.configure(state="disabled")
            self.domain_stop_button.configure(state="disabled")
            self._inputs_changed()
            self.app.after(50, self._inputs_changed)
        elif event == "stopped":
            self.stop_button.configure(state="disabled")
            self.domain_stop_button.configure(state="disabled")
            status = self.domain_status if self.active_operation.startswith("domain_") else self.status
            status.configure(text=str(payload))
        elif event == "error":
            self.stop_button.configure(state="disabled")
            self.domain_stop_button.configure(state="disabled")
            status = self.domain_status if self.active_operation.startswith("domain_") else self.status
            status.configure(text="操作未完成，请查看日志")
            self.append_log_batch([payload])
            messagebox.showerror("CST 参数筛选未完成", str(payload).splitlines()[-1])

    def _show_result(self, result):
        self.screening_signature = self.operation_signature or self._input_signature()
        self.domain_result = None
        self.domain_signature = None
        self.apply_button.configure(state="disabled")
        self._inputs_changed()
        for item in self.tree.get_children():
            self.tree.delete(item)
        for _, row in result.parameter_sensitivity.iterrows():
            self.tree.insert(
                "",
                "end",
                values=(
                    int(row["rank"]),
                    row["parameter"],
                    f"{row['importance_percent']:.2f}%",
                    f"{row['mu_star']:.5g}",
                    f"{row['sigma']:.5g}",
                    (f"{self.parameter_rows[row['parameter']]['lower'].get()}～"
                     f"{self.parameter_rows[row['parameter']]['upper'].get()}"),
                    row["recommendation"],
                ),
            )
        self.status.configure(
            text=(
                f"筛选轨迹：{result.completed_trajectories}/{result.settings.trajectories}，"
                f"{result.analyzed_designs} 个设计；"
                + ("下一步点击“进入第二步：搜索范围”" if self._screening_complete() else "结果暂定，请续跑剩余轨迹")
            )
        )

    def _show_domain_result(self, result):
        self.domain_signature = self.operation_signature or self._range_signature()
        for item in self.domain_tree.get_children():
            self.domain_tree.delete(item)
        for widget in self.choice_box.winfo_children():
            widget.destroy()
        self.training_choices = {}
        certificate = result.certificate
        nature = {"hf_supported_empirical_range": "HF 支持（经验）", "conditional_lipschitz_bound": "条件性数学界",
                  "original_domain_retained": "保留原范围"}.get(certificate.get("claim_type"), "待验证")
        for _, row in result.parameter_assessment.iterrows():
            range_text = f"{row['recommended_lower']:.4g}～{row['recommended_upper']:.4g}"
            self.domain_tree.insert(
                "",
                "end",
                values=(
                    row["parameter"],
                    row["classification"],
                    f"{row['original_lower']:.4g}～{row['original_upper']:.4g}",
                    range_text,
                    nature,
                ),
            )
            name = str(row["parameter"])
            choice = tk.BooleanVar(value=bool(row.get("training_selected", True)))
            self.training_choices[name] = choice
            index = len(self.training_choices) - 1
            ttk.Checkbutton(self.choice_box, text=name, variable=choice).grid(row=index // 4, column=index % 4, sticky="w", padx=5)
        self._bind_range_scroll(self.choice_box)
        sensitive = ", ".join(
            result.parameter_assessment.loc[result.parameter_assessment["selected"], "parameter"]
        )
        self.domain_status.configure(text=f"{certificate.get('range_status', nature)}\n敏感参数：{sensitive}")
        hf = certificate.get("hf_metrics", {})
        text = (f"LF 交叉验证 RMSE：{result.cross_validation_rmse:.4g}\n"
                f"HF 配对数：{hf.get('pairs', 0)}；LF/HF 验证：{'通过' if certificate.get('hf_validated') else '未通过/不足'}\n"
                "证据等级不是最优解覆盖概率；未采样区域仍可能有更优设计。")
        if "optimality_gap_bound" in certificate:
            text += f"\n条件性最优性差距上界：{certificate['optimality_gap_bound']:.5g}（指标单位）"
        if certificate.get("lipschitz_assumption_error"):
            text += f"\nK/误差界与观测不一致：{certificate['lipschitz_assumption_error']}"
        floor = certificate.get("power_floor_assessment", {})
        if floor.get("observed_reflected_fraction") is not None:
            text += f"\n最好 HF 的最差频点反射功率：{100 * floor['observed_reflected_fraction']:.4g}%"
            text += "\n剩余收益已小（在误差界成立时）" if floor.get("stop_supported") else "\n不能据此认定收益饱和；保留工程范围继续训练/探索。"
        self.evidence_text.configure(text=text)
        self._inputs_changed()

    def apply_recommendation(self):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前任务结束，不能在仿真或训练中替换参数范围。")
            return
        if self.domain_result is None:
            messagebox.showinfo("尚无范围结果", "请先完成第一部分的第二步“搜索并验证范围”。")
            return
        try:
            valid = self.domain_signature == self._range_signature()
        except (ValueError, KeyError):
            valid = False
        if not valid or not self.domain_result.certificate.get("training_ready"):
            messagebox.showinfo("范围结果不可应用", "任务尚未完成或设置已经变化，请完成/重新分析第二步，避免应用过期范围。")
            return
        recommended = {name for name, variable in self.training_choices.items() if variable.get()}
        ranges = self.domain_result.recommended_ranges.set_index("parameter")
        if not recommended:
            messagebox.showinfo("没有推荐变量", "当前结果未推荐训练变量，请检查指标、范围和筛选结果。")
            return
        excluded = set(ranges.index) - recommended
        if self.domain_result.certificate.get("hf_validated") is False and not messagebox.askyesno(
            "只复制工程范围，不代表数据合格", "LF/HF 验证未通过或证据不足。当前只提供有限工程边界，不能据此批准数据质量。\n请在正式采样前完成网格/端口检查和保真度校准。是否仍仅复制这些范围到训练准备页？"
        ):
            return
        if excluded and not messagebox.askyesno("确认缩减设计空间", (
            f"你将固定：{', '.join(sorted(excluded))}。\n低敏感不代表无影响，范围保留结论不再覆盖原始全参数空间。\n是否接受这个限制并继续？"
        )):
            return
        if self.domain_result.certificate.get("claim_type") == "hf_supported_empirical_range" and not messagebox.askyesno(
            "确认使用经验候选范围", "HF 验证支持这个候选范围，但它不是全局最优包含性证明。\n继续后将用该范围采样训练；必要时应回原始范围补充探索。\n是否继续？"
        ):
            return
        for name, page_row in self.app.parameter_rows.items():
            selected = name in recommended
            page_row["selected"].set(selected)
            if name in self.parameter_rows:
                page_row["value"].set(self.parameter_rows[name]["baseline"].get())
            if self.domain_result is not None:
                assessment = self.domain_result.parameter_assessment.set_index("parameter")
                if name in assessment.index:
                    page_row["value"].set(f"{float(assessment.loc[name, 'best_observed_value']):.8g}")
            if selected and ranges is not None and name in ranges.index:
                page_row["lower"].set(f"{float(ranges.loc[name, 'recommended_lower']):.8g}")
                page_row["upper"].set(f"{float(ranges.loc[name, 'recommended_upper']):.8g}")
            elif selected and name in self.parameter_rows:
                page_row["lower"].set(self.parameter_rows[name]["lower"].get())
                page_row["upper"].set(self.parameter_rows[name]["upper"].get())
        # Fill the forms only; the user reviews and saves them in step 2.
        # Carry the band through to avoid training at 10 GHz and subsequently
        # optimizing to 10.6 GHz without noticing the domain mismatch.
        for key in ("start_ghz", "stop_ghz"):
            self.app.variables[key].set(self.variables[key].get())
        if self.app.optimization_tab:
            for key in ("start_ghz", "stop_ghz", "target_s11_db"):
                self.app.optimization_tab.variables[key].set(self.variables[key].get())
        self.app.config_data["parameter_selection"] = {
            "range_algorithm_version": 3,
            "source_directory": str(self.range_controller.output_dir) if self.range_controller else None,
            "range_claim_type": self.domain_result.certificate.get("claim_type"),
            "excluded_parameters": sorted(excluded),
            "all_candidate_parameters_retained": not bool(excluded),
            "conditional_enclosure_preserved": bool(self.domain_result.certificate.get("conditional_optimum_enclosure")) and not bool(excluded),
            "global_optimum_certified": False,
        }
        self.app.show_workflow_page("parameters")
        messagebox.showinfo(
            "已应用范围结果",
            f"{self.domain_result.certificate.get('range_status', '')}\n已带入训练变量、候选范围、代表值和目标频段。\n"
            "请检查后点击“保存训练参数 → 采样与 CST 数据”。",
        )

    def append_log_batch(self, messages):
        values = [str(value) for value in messages if str(value)]
        if not values:
            return
        log = self.domain_log_text if self.active_operation.startswith("domain_") else self.log_text
        log.configure(state="normal")
        log.insert("end", "\n".join(values) + "\n")
        lines = int(log.index("end-1c").split(".")[0])
        if lines > 2500:
            log.delete("1.0", f"{lines - 2500}.0")
        log.see("end")
        log.configure(state="disabled")

    def open_results(self):
        controller = self.range_controller if self.steps.select() == str(self.range_page) else self.screening_controller
        if controller:
            os.startfile(str(controller.output_dir))
            return
        workspace = Path(self.app.variables["workspace"].get()) / "results" / "sensitivity"
        workspace.mkdir(parents=True, exist_ok=True)
        os.startfile(str(workspace))
