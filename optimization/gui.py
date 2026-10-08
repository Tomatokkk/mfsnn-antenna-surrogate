"""Tkinter Antenna Optimization page; delegates all work to controllers."""

from __future__ import annotations

import os
import threading
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import messagebox, ttk

from windows_cst_runner.controller import CampaignController
from windows_cst_runner.tk_performance import debounce_matplotlib_resize
from windows_cst_runner.workflow import AdvancedSection
from windows_cst_runner.wsl_predictor import validate_model_config

from .controller import OptimizationController
from .objective import MINIMIZE_MAXIMUM_S11, TARGET_BANDWIDTH, S11ObjectiveConfig
from .optimizer import OptimizationSettings
from .pso import PSOConfig
from .surrogate import WSLPersistentSurrogate


MODE_LABELS = {
    "Minimize Maximum S11": MINIMIZE_MAXIMUM_S11,
    "Target -10 dB Bandwidth": TARGET_BANDWIDTH,
}


class OptimizationTab:
    def __init__(self, parent, app):
        self.parent = parent
        self.app = app
        self.metadata = None
        self.parameter_rows = {}
        self.controller = None
        self.result = None
        self.paused = False
        self.history_x = []
        self.history_y = []
        self._pending_candidate = None
        self._plot_job = None
        self._plot_mode = None
        self.variables = {
            "start_ghz": tk.StringVar(value="3.1"),
            "stop_ghz": tk.StringVar(value="10.6"),
            "target_s11_db": tk.StringVar(value="-10"),
            "fitness_mode": tk.StringVar(value="Minimize Maximum S11"),
            "penalty_alpha": tk.StringVar(value="0.01"),
            "population_size": tk.StringVar(value="30"),
            "iterations": tk.StringVar(value="100"),
            "inertia_weight": tk.StringVar(value="1.0"),
            "inertia_weight_end": tk.StringVar(value="0.2"),
            "cognitive": tk.StringVar(value="1.4"),
            "social": tk.StringVar(value="1.5"),
            "velocity_limit": tk.StringVar(value="0.8"),
            "random_seed": tk.StringVar(value="42"),
            "top_n": tk.StringVar(value="10"),
            "allow_extrapolation": tk.BooleanVar(value=False),
        }
        self._build()
        self.parent.bind("<Map>", self._page_mapped)

    def _page_mapped(self, event):
        if event.widget is self.parent and self._pending_candidate is not None:
            self._queue_plot(self._pending_candidate)

    def _build(self):
        model = ttk.LabelFrame(
            self.parent, text="代理模型状态 / Surrogate Status", padding=8
        )
        model.pack(fill="x", pady=(0, 6))
        self.model_status = ttk.Label(
            model,
            text="MFSNN: 未加载 · 请先加载模型，或完成第 2 步训练",
            foreground="#a33a2b",
        )
        self.model_status.pack(side="left", fill="x", expand=True)
        ttk.Button(model, text="加载 / 检查模型", command=self.app._open_model_page).pack(
            side="right"
        )

        body = ttk.Panedwindow(self.parent, orient="horizontal")
        body.pack(fill="both", expand=True)
        setup = ttk.Frame(body, padding=(0, 0, 6, 0))
        display = ttk.Frame(body, padding=(6, 0, 0, 0))
        body.add(setup, weight=2)
        body.add(display, weight=3)

        parameters = ttk.LabelFrame(setup, text="优化参数", padding=8)
        parameters.pack(fill="x", pady=(0, 6))
        self.parameter_host = ttk.Frame(parameters)
        self.parameter_host.pack(fill="x")
        ttk.Label(
            self.parameter_host,
            text="连接模型后自动读取任意数量的设计变量。",
            foreground="#52606d",
        ).pack(anchor="w")
        parameter_buttons = ttk.Frame(parameters)
        parameter_buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(
            parameter_buttons, text="全部加入", command=lambda: self._set_all_parameters(True)
        ).pack(side="left")
        ttk.Button(
            parameter_buttons, text="移除勾选", command=self._remove_checked_parameters
        ).pack(side="left", padx=6)

        target = ttk.LabelFrame(setup, text="优化目标与搜索预算", padding=8)
        target.pack(fill="x", pady=(0, 6))
        fields = (
            ("起始频率 (GHz)", "start_ghz"),
            ("终止频率 (GHz)", "stop_ghz"),
            ("目标 S11 (dB)", "target_s11_db"),
            ("粒子数量", "population_size"),
            ("迭代次数", "iterations"),
            ("候选数量 Top-N", "top_n"),
        )
        for index, (label, key) in enumerate(fields):
            row, group = divmod(index, 2)
            column = group * 2
            ttk.Label(target, text=label).grid(row=row, column=column, sticky="w", pady=2)
            ttk.Entry(target, textvariable=self.variables[key], width=9).grid(
                row=row, column=column + 1, sticky="ew", padx=(8, 8), pady=2
            )
        ttk.Label(target, text="优化模式").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(
            target,
            textvariable=self.variables["fitness_mode"],
            values=list(MODE_LABELS),
            state="readonly",
            width=27,
        ).grid(row=3, column=1, columnspan=3, sticky="ew", pady=4)
        self.advanced_section = AdvancedSection(setup, "高级：PSO 系数、随机种子与外推")
        self.advanced_section.pack(fill="x", pady=(0, 6))
        advanced = self.advanced_section.body
        advanced_fields = (
            ("惩罚系数 alpha", "penalty_alpha"),
            ("随机种子", "random_seed"),
            ("惯性 w 初值", "inertia_weight"),
            ("惯性 w 终值", "inertia_weight_end"),
            ("个体系数 c1", "cognitive"),
            ("群体系数 c2", "social"),
            ("速度上限（范围比）", "velocity_limit"),
        )
        for index, (label, key) in enumerate(advanced_fields):
            row, group = divmod(index, 2)
            ttk.Label(advanced, text=label).grid(row=row, column=group * 2, sticky="w", pady=2)
            ttk.Entry(advanced, textvariable=self.variables[key], width=9).grid(
                row=row, column=group * 2 + 1, sticky="ew", padx=6, pady=2
            )
        ttk.Checkbutton(
            advanced,
            text="允许超出训练域（开始时再次确认）",
            variable=self.variables["allow_extrapolation"],
        ).grid(row=4, column=0, columnspan=4, sticky="w", pady=3)
        target.columnconfigure(1, weight=1)
        target.columnconfigure(3, weight=1)

        actions = ttk.Frame(setup)
        actions.pack(fill="x", pady=(2, 0))
        self.start_button = ttk.Button(
            actions,
            text="开始 PSO 优化",
            command=self.start,
            state="disabled",
            style="Accent.TButton",
        )
        self.start_button.pack(side="left", padx=(0, 4))
        self.pause_button = ttk.Button(
            actions, text="暂停", command=self.toggle_pause, state="disabled"
        )
        self.pause_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(
            actions, text="停止", command=self.stop, state="disabled"
        )
        self.stop_button.pack(side="left", padx=4)

        self.status = ttk.Label(
            setup, text="等待加载模型", foreground="#1261a0", wraplength=440
        )
        self.status.pack(fill="x", pady=(8, 0))

        tabs = ttk.Notebook(display)
        tabs.pack(fill="both", expand=True)
        live = ttk.Frame(tabs, padding=6)
        candidates = ttk.Frame(tabs, padding=6)
        tabs.add(live, text="实时优化")
        tabs.add(candidates, text="候选与验证")

        self.best_summary = ttk.Label(
            live, text="Generation: 0 · Best Fitness: N/A", foreground="#1261a0"
        )
        self.best_summary.pack(anchor="w", pady=(0, 4))
        self.plot_host = ttk.Frame(live)
        self.plot_host.pack(fill="both", expand=True)

        toolbar = ttk.Frame(candidates)
        toolbar.pack(fill="x", pady=(0, 5))
        self.verify_button = ttk.Button(
            toolbar,
            text="运行 CST HF 验证",
            command=self.verify,
            state="disabled",
            style="Accent.TButton",
        )
        self.verify_button.pack(side="left")
        ttk.Button(toolbar, text="打开结果目录", command=self.open_results).pack(
            side="left", padx=6
        )
        self.final_summary = ttk.Label(toolbar, text="PSO 尚未运行")
        self.final_summary.pack(side="left", padx=8)

        self.candidate_tree = ttk.Treeview(candidates, show="headings", height=8)
        self.candidate_tree.pack(fill="x")
        self.candidate_tree.bind("<<TreeviewSelect>>", self._candidate_selected)

        log_frame = ttk.LabelFrame(candidates, text="Optimization Log", padding=4)
        log_frame.pack(fill="both", expand=True, pady=(6, 0))
        self.log_text = tk.Text(
            log_frame, height=10, wrap="word", font=("Consolas", 8), state="disabled"
        )
        log_scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    def model_loaded(self, metadata):
        self.metadata = dict(metadata)
        frequency = metadata.get("frequency", {})
        summary = metadata.get("training_summary", {})
        self.model_status.configure(
            text=(
                "MFSNN: Loaded · {} · 训练日期 {} · 参数域 {} · "
                "LF/HF/Test {}/{}/{} · Validation RMSE {}"
            ).format(
                Path(str(metadata.get("model_path", "model.pt"))).name,
                metadata.get("trained_at", "N/A"),
                ", ".join(
                    f"{name}[{limits[0]:g},{limits[1]:g}]"
                    for name, limits in metadata.get("bounds", {}).items()
                ),
                summary.get("lf_designs", "N/A"),
                summary.get("hf_designs", "N/A"),
                summary.get("test_designs", "N/A"),
                metadata.get("validation_rmse", "N/A"),
            ),
            foreground="#137333",
        )
        self._render_parameters()
        self.start_button.configure(state="normal")
        if float(frequency.get("stop_ghz", 10.6)) < 10.6:
            self.status.configure(
                text=(
                    "注意：论文默认目标到 10.6 GHz，但当前模型只到 "
                    f"{float(frequency['stop_ghz']):g} GHz。请把 Stop Frequency 改到模型范围内，"
                    "或显式确认外推。"
                )
            )
        else:
            self.status.configure(text="模型已就绪，可以开始 PSO")

    def _render_parameters(self):
        for child in self.parameter_host.winfo_children():
            child.destroy()
        self.parameter_rows = {}
        for column, label in enumerate(("Optimize", "Parameter", "Baseline", "Min", "Max")):
            ttk.Label(
                self.parameter_host, text=label, font=("Microsoft YaHei UI", 8, "bold")
            ).grid(row=0, column=column, sticky="w", padx=3)
        for row, name in enumerate(self.metadata["design_columns"], start=1):
            limits = self.metadata.get("bounds", {}).get(name, [0.0, 1.0])
            page_row = self.app.parameter_rows.get(name)
            baseline_value = (
                page_row["value"].get()
                if page_row is not None
                else str((float(limits[0]) + float(limits[1])) / 2.0)
            )
            values = {
                "active": tk.BooleanVar(value=True),
                "baseline": tk.StringVar(value=baseline_value),
                "lower": tk.StringVar(value=str(limits[0])),
                "upper": tk.StringVar(value=str(limits[1])),
            }
            self.parameter_rows[name] = values
            ttk.Checkbutton(self.parameter_host, variable=values["active"]).grid(
                row=row, column=0, padx=3
            )
            ttk.Label(self.parameter_host, text=name).grid(row=row, column=1, sticky="w", padx=3)
            for column, key in ((2, "baseline"), (3, "lower"), (4, "upper")):
                ttk.Entry(
                    self.parameter_host, textvariable=values[key], width=10
                ).grid(row=row, column=column, padx=3, pady=2)

    def _set_all_parameters(self, value):
        for row in self.parameter_rows.values():
            row["active"].set(bool(value))

    def _remove_checked_parameters(self):
        for row in self.parameter_rows.values():
            if row["active"].get():
                row["active"].set(False)

    def _settings(self, allow_extrapolation=None):
        if not self.metadata:
            raise RuntimeError("请先连接并读取 MFSNN 模型")
        bounds = {}
        baseline = {}
        for name in self.metadata["design_columns"]:
            row = self.parameter_rows[name]
            baseline[name] = float(row["baseline"].get())
            if row["active"].get():
                bounds[name] = (float(row["lower"].get()), float(row["upper"].get()))
        objective = S11ObjectiveConfig(
            start_ghz=float(self.variables["start_ghz"].get()),
            stop_ghz=float(self.variables["stop_ghz"].get()),
            target_s11_db=float(self.variables["target_s11_db"].get()),
            mode=MODE_LABELS[self.variables["fitness_mode"].get()],
            penalty_alpha=float(self.variables["penalty_alpha"].get()),
        )
        pso = PSOConfig(
            population_size=int(self.variables["population_size"].get()),
            iterations=int(self.variables["iterations"].get()),
            inertia_weight=float(self.variables["inertia_weight"].get()),
            inertia_weight_end=float(self.variables["inertia_weight_end"].get()),
            cognitive_coefficient=float(self.variables["cognitive"].get()),
            social_coefficient=float(self.variables["social"].get()),
            velocity_limit=float(self.variables["velocity_limit"].get()),
            random_seed=int(self.variables["random_seed"].get()),
        )
        return OptimizationSettings(
            parameter_bounds=bounds,
            baseline_parameters=baseline,
            objective=objective,
            pso=pso,
            top_n=int(self.variables["top_n"].get()),
            evaluation_points=int(self.metadata.get("frequency", {}).get("export_points", 121)),
            allow_extrapolation=(
                bool(self.variables["allow_extrapolation"].get())
                if allow_extrapolation is None
                else bool(allow_extrapolation)
            ),
        )

    def start(self):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前任务结束。")
            return
        if not self.app._save_form():
            return
        try:
            validate_model_config(self.metadata, self.app.config_data)
            strict = self._settings(allow_extrapolation=False)
            try:
                strict.validate(self.metadata)
                settings = strict
            except ValueError as error:
                if not self.variables["allow_extrapolation"].get():
                    raise
                if not messagebox.askyesno(
                    "Warning: Surrogate Extrapolation",
                    str(error)
                    + "\n\nPrediction reliability is not guaranteed. Continue explicitly?",
                ):
                    return
                settings = self._settings(allow_extrapolation=True)
                settings.validate(self.metadata)
        except Exception as error:
            messagebox.showerror("无法开始优化", str(error))
            return
        self.history_x = []
        self.history_y = []
        self.result = None
        self.controller = None
        self.start_button.configure(state="disabled")
        self.pause_button.configure(state="normal", text="暂停")
        self.stop_button.configure(state="normal")
        self.verify_button.configure(state="disabled")
        self.status.configure(text="正在启动 WSL 常驻模型服务…")
        backend = {
            "distribution": self.app.variables["wsl_distribution"].get(),
            "project_dir": self.app.variables["wsl_project_dir"].get(),
            "model_path": self.app.variables["wsl_model_path"].get(),
            "python_path": self.app.variables["wsl_python_path"].get(),
        }
        self.app.worker_thread = threading.Thread(
            target=self._work_optimize, args=(settings, backend), daemon=True
        )
        self.app.worker_thread.start()

    def _work_optimize(self, settings, backend):
        surrogate = None
        try:
            surrogate = WSLPersistentSurrogate(
                backend["distribution"],
                backend["project_dir"],
                backend["model_path"],
                backend["python_path"],
            )
            factory = lambda progress_callback, log_callback: CampaignController(
                self.app.config_data,
                progress_callback=progress_callback,
                log_callback=log_callback,
            )
            self.controller = OptimizationController(
                self.app.config_data,
                surrogate,
                settings,
                event_callback=lambda event, payload: self.app.events.put(
                    ("optimization", event, payload)
                ),
                campaign_controller_factory=factory,
            )
            self.controller.run()
        except Exception:
            self.app.events.put(("optimization", "error", traceback.format_exc()))
        finally:
            if surrogate is not None:
                surrogate.close()

    def toggle_pause(self):
        if not self.controller:
            return
        self.paused = not self.paused
        if self.paused:
            self.controller.pause()
            self.pause_button.configure(text="继续")
        else:
            self.controller.resume()
            self.pause_button.configure(text="暂停")

    def stop(self):
        if self.controller:
            self.controller.stop()
            self.status.configure(text="正在安全停止…")

    def verify(self):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前任务结束。")
            return
        if not self.controller or not self.result:
            messagebox.showerror("没有优化结果", "请先完成 PSO。")
            return
        selection = self.candidate_tree.selection()
        rank = int(self.candidate_tree.item(selection[0], "values")[0]) if selection else 1
        self.verify_button.configure(state="disabled")
        self.status.configure(text=f"正在对候选 #{rank} 运行 CST HF…")
        self.app.worker_thread = threading.Thread(
            target=self._work_verify, args=(rank,), daemon=True
        )
        self.app.worker_thread.start()

    def _work_verify(self, rank):
        try:
            self.controller.verify_best(rank)
        except Exception:
            self.app.events.put(("optimization", "error", traceback.format_exc()))

    def handle_event(self, event, payload):
        if event == "log":
            self._append_log(payload)
        elif event == "progress":
            state, candidate = payload["state"], payload["candidate"]
            self.history_x.append(state.iteration)
            self.history_y.append(state.best_fitness)
            parameters = ", ".join(
                f"{name}={value:.4f}" for name, value in candidate.parameters.items()
            )
            self.best_summary.configure(
                text=(
                    f"Generation: {state.iteration}/{state.total_iterations} · "
                    f"Evaluations: {state.evaluations} · "
                    f"Best Fitness: {state.best_fitness:.5f} · "
                    f"Worst S11: {candidate.worst_s11_db:.5f} dB · {parameters}"
                )
            )
            self._queue_plot(candidate)
        elif event == "completed":
            self.result = payload
            self.history_x = [item.iteration for item in payload.pso_result.history]
            self.history_y = [item.best_fitness for item in payload.pso_result.history]
            self.start_button.configure(state="normal")
            self.pause_button.configure(state="disabled", text="暂停")
            self.stop_button.configure(state="disabled")
            self.verify_button.configure(state="normal")
            self._populate_candidates()
            reached = payload.best.worst_s11_db <= payload.settings.objective.target_s11_db
            improvement = payload.baseline.worst_s11_db - payload.best.worst_s11_db
            self.final_summary.configure(
                text=(
                    f"BEFORE {payload.baseline.worst_s11_db:.3f} dB → "
                    f"AFTER {payload.best.worst_s11_db:.3f} dB · "
                    f"Improvement {improvement:.3f} dB · "
                    f"{'PASS' if reached else 'Target not reached'}"
                ),
                foreground="#137333" if reached else "#a35b00",
            )
            self.status.configure(
                text=(
                    f"Best design found within the current design domain · 结果："
                    f"{self.controller.output_dir}"
                )
            )
            if not reached:
                self._append_log(
                    "Target not reached. Possible causes: (1) current parameter domain may not "
                    "contain a feasible design; (2) additional structural variables may be required; "
                    "(3) bounds may need expansion; (4) verify surrogate accuracy around the optimum."
                )
            self._queue_plot(payload.best)
            self._append_log(
                "PSO execution counts: iterations={}, candidate evaluations={}, "
                "model batch requests={}, design curves={}, network rows={}".format(
                    payload.pso_result.iterations_completed,
                    payload.pso_result.evaluations,
                    payload.model_batch_requests,
                    payload.design_curves_predicted,
                    payload.network_rows_predicted,
                )
            )
        elif event == "cst_progress":
            self.status.configure(text=f"CST: {payload['message']}")
        elif event == "verification_completed":
            self.verify_button.configure(state="normal")
            self.status.configure(text=f"CST HF 验证完成 · {payload['status']}")
            self.final_summary.configure(
                text=(
                    f"MFSNN {payload['predicted_worst_s11_db']:.3f} dB vs "
                    f"CST {payload['cst_worst_s11_db']:.3f} dB · "
                    f"Error {payload['worst_s11_prediction_error_db']:.3f} dB · "
                    f"{payload['status']}"
                ),
                foreground="#137333" if payload["target_reached"] else "#a35b00",
            )
            self._plot_final_file()
            messagebox.showinfo(
                "CST HF Verification",
                f"Predicted worst S11: {payload['predicted_worst_s11_db']:.4f} dB\n"
                f"CST worst S11: {payload['cst_worst_s11_db']:.4f} dB\n"
                f"Target: {payload['target_s11_db']:.2f} dB\n"
                f"Status: {payload['status']}"
                + (
                    "\n\nTarget not reached. This is still the best design found in the current "
                    "domain. Consider more structural variables, adjusted bounds, or improved HF "
                    "surrogate data."
                    if not payload["target_reached"]
                    else ""
                )
                + "\n\n"
                f"Results: {self.controller.output_dir}",
            )
        elif event == "error":
            self.start_button.configure(state="normal")
            self.pause_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
            if self.result:
                self.verify_button.configure(state="normal")
            self.status.configure(text="优化或验证失败")
            self._append_log(payload)
            messagebox.showerror("Antenna Optimization", str(payload).splitlines()[-1])

    def _populate_candidates(self):
        names = list(self.metadata["design_columns"])
        columns = ["rank", *names, "fitness", "worst"]
        self.candidate_tree.configure(columns=columns)
        for column in columns:
            self.candidate_tree.heading(column, text=column)
            self.candidate_tree.column(column, width=70 if column != "rank" else 45)
        for item in self.candidate_tree.get_children():
            self.candidate_tree.delete(item)
        for candidate in self.result.top_candidates:
            values = [
                candidate.rank,
                *[f"{candidate.parameters[name]:.6g}" for name in names],
                f"{candidate.fitness:.6f}",
                f"{candidate.worst_s11_db:.6f}",
            ]
            self.candidate_tree.insert("", "end", iid=str(candidate.rank), values=values)
        if self.result.top_candidates:
            self.candidate_tree.selection_set("1")

    def _candidate_selected(self, _event=None):
        if not self.result:
            return
        selection = self.candidate_tree.selection()
        if not selection:
            return
        rank = int(self.candidate_tree.item(selection[0], "values")[0])
        self._queue_plot(self.result.top_candidates[rank - 1])

    def _ensure_plot(self):
        if hasattr(self, "figure"):
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.figure = Figure(figsize=(7, 6), dpi=85)
        self.convergence_axis, self.s11_axis = self.figure.subplots(2, 1)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_host)
        debounce_matplotlib_resize(self.canvas)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _configure_live_plot(self):
        if self._plot_mode == "live":
            return
        self.convergence_axis.clear()
        self.s11_axis.clear()
        (self.convergence_line,) = self.convergence_axis.plot([], [], color="#1261a0")
        self.convergence_axis.set_xlabel("PSO Iteration")
        self.convergence_axis.set_ylabel("Best Fitness")
        self.convergence_axis.grid(alpha=0.25)
        (self.s11_line,) = self.s11_axis.plot(
            [], [], color="#258039", label="Global Best S11"
        )
        self.target_line = self.s11_axis.axhline(
            float(self.variables["target_s11_db"].get()),
            color="#d1495b",
            linestyle=":",
            label="Target",
        )
        self.s11_axis.set_xlabel("Frequency (GHz)")
        self.s11_axis.set_ylabel("S11 (dB)")
        self.s11_axis.grid(alpha=0.25)
        self.s11_axis.legend(fontsize=8)
        self.figure.tight_layout()
        self._plot_mode = "live"

    def _queue_plot(self, candidate):
        self._pending_candidate = candidate
        if self._plot_job is None:
            self._plot_job = self.app.after(140, self._redraw_pending)

    def _redraw_pending(self):
        self._plot_job = None
        candidate = self._pending_candidate
        if candidate is None:
            return
        if self.app._window_interaction_active:
            self._plot_job = self.app.after(200, self._redraw_pending)
            return
        # Notebook pages that are not visible do not need off-screen rendering.
        # The retained candidate is drawn by ``_page_mapped`` when selected.
        if not self.parent.winfo_ismapped():
            return
        self._ensure_plot()
        self._configure_live_plot()
        self.convergence_line.set_data(self.history_x, self.history_y)
        self.convergence_axis.relim()
        self.convergence_axis.autoscale_view()
        self.s11_line.set_data(
            candidate.response["frequency"], candidate.response["s11_db"]
        )
        target = float(self.variables["target_s11_db"].get())
        self.target_line.set_ydata([target, target])
        self.s11_axis.relim()
        self.s11_axis.autoscale_view()
        self.canvas.draw_idle()

    def _plot_final_file(self):
        path = self.controller.output_dir / "comparison.csv"
        if not path.exists():
            return
        frame = pd.read_csv(path)
        self._ensure_plot()
        self.s11_axis.clear()
        labels = {
            "original_cst_s11_db": "Original CST",
            "training_dataset_best_s11_db": "Training Best",
            "before_mfsnn_s11_db": "Before MFSNN",
            "mfsnn_optimized_s11_db": "MFSNN Optimized",
            "cst_hf_optimized_s11_db": "CST HF Optimized",
        }
        for column, label in labels.items():
            if column in frame:
                self.s11_axis.plot(frame["frequency"], frame[column], label=label)
        self.s11_axis.axhline(
            float(self.variables["target_s11_db"].get()),
            color="#d1495b",
            linestyle=":",
            label="Target",
        )
        self.s11_axis.set_xlabel("Frequency (GHz)")
        self.s11_axis.set_ylabel("S11 (dB)")
        self.s11_axis.grid(alpha=0.25)
        self.s11_axis.legend(fontsize=7)
        self.figure.tight_layout()
        self._plot_mode = "final"
        self.canvas.draw_idle()

    def _append_log(self, message):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", str(message) + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def append_log_batch(self, messages):
        values = [str(message) for message in messages if str(message)]
        if values:
            self._append_log("\n".join(values))

    def open_results(self):
        if self.controller:
            os.startfile(str(self.controller.output_dir))
            return
        workspace = Path(self.app.variables["workspace"].get()) / "results" / "optimization"
        workspace.mkdir(parents=True, exist_ok=True)
        os.startfile(str(workspace))
