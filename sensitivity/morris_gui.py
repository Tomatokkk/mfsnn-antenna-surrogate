"""GUI for pre-model CST + Morris parameter screening."""

from __future__ import annotations

import os
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

from shared.config import parameter_catalog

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
        self.result = None
        self.domain_result = None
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
        }
        self._build()

    def _build(self):
        ttk.Label(
            self.parent,
            text=(
                "无需代理模型：先让候选参数沿 Morris 轨迹逐个变化，直接运行少量 CST LF，"
                "用 μ* 识别总体影响、用 σ 识别非线性和交互，再决定正式 MFSNN 的输入。"
            ),
            foreground="#1261a0",
            wraplength=1100,
        ).pack(anchor="w", pady=(0, 6))
        body = ttk.Panedwindow(self.parent, orient="horizontal")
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
        for row, (label, key) in enumerate(fields):
            ttk.Label(settings, text=label).grid(row=row, column=0, sticky="w", pady=2)
            if key == "metric":
                widget = ttk.Combobox(
                    settings,
                    textvariable=self.variables[key],
                    values=list(MORRIS_METRIC_LABELS),
                    state="readonly",
                    width=28,
                )
            else:
                widget = ttk.Entry(settings, textvariable=self.variables[key], width=16)
            widget.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=2)
        settings.columnconfigure(1, weight=1)

        domain_settings = ttk.LabelFrame(
            setup, text="设计域发现（敏感参数范围 + 区域外反证 + HF 校准）", padding=7
        )
        domain_settings.pack(fill="x", pady=(0, 6))
        domain_fields = (
            ("初始 LF", "domain_initial_samples"),
            ("自适应轮数", "domain_rounds"),
            ("每轮范围外反证点", "domain_infill"),
            ("HF 校准点", "domain_hf_samples"),
            ("候选池", "domain_candidate_pool"),
            ("不确定度模型数", "domain_ensemble"),
            ("保守系数 κ", "domain_kappa"),
        )
        for index, (label, key) in enumerate(domain_fields):
            row, group = divmod(index, 2)
            ttk.Label(domain_settings, text=label).grid(
                row=row, column=group * 2, sticky="w", padx=(0 if group == 0 else 12, 4), pady=2
            )
            ttk.Entry(domain_settings, textvariable=self.variables[key], width=9).grid(
                row=row, column=group * 2 + 1, sticky="ew", pady=2
            )
        domain_settings.columnconfigure(1, weight=1)
        domain_settings.columnconfigure(3, weight=1)

        actions = ttk.Frame(setup)
        actions.pack(fill="x")
        for label, command in (
            ("1. 生成筛选任务", lambda: self._start("prepare")),
            ("2. 构建预览模型", lambda: self._start("preview")),
            ("3. 确认模型正确", lambda: self._start("approve")),
            ("4. 开始/续跑 LF", lambda: self._start("run")),
            ("分析已有结果", lambda: self._start("analyze")),
        ):
            ttk.Button(actions, text=label, command=command).pack(side="left", padx=(0, 4))
        self.stop_button = ttk.Button(actions, text="停止", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        domain_actions = ttk.Frame(setup)
        domain_actions.pack(fill="x", pady=(4, 0))
        for label, operation in (
            ("5. 生成设计域任务", "domain_prepare"),
            ("6. 运行自适应发现 + HF", "domain_run"),
            ("分析已有设计域结果", "domain_analyze"),
        ):
            ttk.Button(domain_actions, text=label, command=lambda op=operation: self._start(op)).pack(
                side="left", padx=(0, 4)
            )
        self.status = ttk.Label(setup, text="先选择候选参数和范围", foreground="#1261a0")
        self.status.pack(fill="x", pady=(6, 2))
        self.progress = ttk.Progressbar(setup, mode="determinate")
        self.progress.pack(fill="x")

        toolbar = ttk.Frame(results)
        toolbar.pack(fill="x", pady=(0, 5))
        ttk.Button(
            toolbar, text="把建议参数应用到第 1 页", command=self.apply_recommendation
        ).pack(side="left")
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
            "range": "建议范围",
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
                discovery = self._domain_settings()
                discovery.validate(bounds)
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
            else:
                self.controller = CSTMorrisController(
                    self.app.config_data,
                    bounds,
                    baseline,
                    settings,
                    event_callback=lambda event, payload: self.app.events.put(
                        ("morris", event, payload)
                    ),
                )
        except Exception as error:
            messagebox.showerror("参数筛选配置错误", str(error))
            return
        self.stop_button.configure(state="normal")
        self.status.configure(text=f"正在执行：{operation}")
        self.app.worker_thread = threading.Thread(
            target=self._work, args=(operation,), daemon=True
        )
        self.app.worker_thread.start()

    def _work(self, operation):
        try:
            if operation == "prepare":
                self.controller.prepare(overwrite=True)
            elif operation == "preview":
                self.controller.build_preview()
            elif operation == "approve":
                self.controller.approve_preview()
            elif operation == "run":
                self.controller.run(resume=True)
            elif operation == "analyze":
                self.controller.analyze()
            elif operation == "domain_prepare":
                self.controller.prepare(overwrite=True)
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
        self.status.configure(text="正在安全停止；当前 CST 样本完成后不再启动下一项")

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
            self.status.configure(text=f"已生成 {count} 个设计域 LF 探索任务；确认模型后可运行")
        elif event == "domain_progress":
            self.progress.configure(maximum=max(int(payload["total"]), 1), value=payload["current"])
            self.status.configure(text=f"{payload['message']} · {payload['current']}/{payload['total']}")
        elif event == "domain_log":
            self.append_log_batch([payload])
        elif event == "preview_built":
            model_path = payload.get("project_path")
            self.status.configure(text="预览模型已构建，请在 CST 中检查后点击确认")
            if model_path:
                try:
                    os.startfile(model_path)
                except OSError:
                    pass
            messagebox.showinfo(
                "筛选任务已暂停",
                "请在 CST 中检查候选参数代表结构、端口和边界。确认正确后点击“3. 确认模型正确”。",
            )
        elif event == "preview_approved":
            self.status.configure(text="筛选模型已确认，可以运行 Morris LF")
        elif event == "completed":
            self.result = payload
            self._show_result(payload)
        elif event == "domain_completed":
            self.domain_result = payload
            self._show_domain_result(payload)
        elif event == "operation_done":
            self.stop_button.configure(state="disabled")
        elif event == "stopped":
            self.stop_button.configure(state="disabled")
            self.status.configure(text=str(payload))
        elif event == "error":
            self.stop_button.configure(state="disabled")
            self.status.configure(text="操作未完成，请查看日志")
            self.append_log_batch([payload])
            messagebox.showerror("CST 参数筛选未完成", str(payload).splitlines()[-1])

    def _show_result(self, result):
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
                    "—",
                    row["recommendation"],
                ),
            )
        self.status.configure(
            text=(
                f"筛选完成：{result.completed_trajectories} 条完整轨迹，"
                f"{result.analyzed_designs} 个设计；可将建议应用到第 1 页"
            )
        )

    def _show_domain_result(self, result):
        for item in self.tree.get_children():
            self.tree.delete(item)
        for _, row in result.parameter_assessment.iterrows():
            if bool(row["selected"]):
                range_text = f"{row['recommended_lower']:.4g}～{row['recommended_upper']:.4g}"
            else:
                range_text = f"固定 {row['best_observed_value']:.4g}"
            self.tree.insert(
                "",
                "end",
                values=(
                    int(row["rank"]),
                    row["parameter"],
                    f"{100.0 * row['combined_importance']:.2f}%",
                    f"DGSM {row['dgsm']:.4g}",
                    f"交互 {row['interaction_ratio']:.3g}",
                    range_text,
                    row["classification"],
                ),
            )
        sensitive = ", ".join(
            result.parameter_assessment.loc[result.parameter_assessment["selected"], "parameter"]
        )
        certificate = result.certificate
        self.status.configure(
            text=(
                f"设计域发现完成 · 可信度 {certificate['level']} ({certificate['score']}/100) · "
                f"敏感参数：{sensitive}"
            )
        )

    def apply_recommendation(self):
        if self.domain_result is not None:
            recommended = set(
                self.domain_result.parameter_assessment.loc[
                    self.domain_result.parameter_assessment["selected"], "parameter"
                ]
            )
            ranges = self.domain_result.recommended_ranges.set_index("parameter")
        elif self.result is not None:
            recommended = set(
                self.result.parameter_sensitivity.loc[
                    self.result.parameter_sensitivity["recommendation"] != "低/可固定",
                    "parameter",
                ]
            )
            ranges = None
        else:
            messagebox.showinfo("尚无结果", "请先完成 Morris 分析。")
            return
        for name, page_row in self.app.parameter_rows.items():
            selected = name in recommended
            page_row["selected"].set(selected)
            if selected and ranges is not None and name in ranges.index:
                page_row["lower"].set(f"{float(ranges.loc[name, 'recommended_lower']):.8g}")
                page_row["upper"].set(f"{float(ranges.loc[name, 'recommended_upper']):.8g}")
            elif selected and name in self.parameter_rows:
                page_row["lower"].set(self.parameter_rows[name]["lower"].get())
                page_row["upper"].set(self.parameter_rows[name]["upper"].get())
        messagebox.showinfo(
            "已应用参数建议",
            "已更新第 1 页的设计变量勾选和推荐范围。请回到第 1 页检查，再保存配置并进入正式仿真。",
        )

    def append_log_batch(self, messages):
        values = [str(value) for value in messages if str(value)]
        if not values:
            return
        self.log_text.configure(state="normal")
        self.log_text.insert("end", "\n".join(values) + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def open_results(self):
        if self.controller:
            os.startfile(str(self.controller.output_dir))
            return
        workspace = Path(self.app.variables["workspace"].get()) / "results" / "sensitivity"
        workspace.mkdir(parents=True, exist_ok=True)
        os.startfile(str(workspace))
