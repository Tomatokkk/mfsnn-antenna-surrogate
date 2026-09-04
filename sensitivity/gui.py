"""Tkinter page for surrogate-based antenna sensitivity analysis."""

from __future__ import annotations

import os
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

from optimization.surrogate import WSLPersistentSurrogate
from windows_cst_runner.tk_performance import debounce_matplotlib_resize
from windows_cst_runner.wsl_predictor import validate_model_config

from .analyzer import (
    MEAN_S11_DB,
    NEGATIVE_MATCHED_BANDWIDTH,
    TARGET_VIOLATION,
    WORST_S11_DB,
    SensitivitySettings,
)
from .controller import SensitivityController


METRIC_LABELS = {
    "目标频段最差 S11": WORST_S11_DB,
    "高于目标值的超限惩罚": TARGET_VIOLATION,
    "目标频段平均 S11": MEAN_S11_DB,
    "低于目标值的有效带宽（平滑）": NEGATIVE_MATCHED_BANDWIDTH,
}

PERFORMANCE_LABELS = {
    "S11（当前 MFSNN）": "s11",
    "轴比（需要对应代理模型）": "axial_ratio",
    "增益（需要对应代理模型）": "gain",
}


class SensitivityTab:
    def __init__(self, parent, app):
        self.parent = parent
        self.app = app
        self.metadata = None
        self.parameter_rows = {}
        self.controller = None
        self.result = None
        self.variables = {
            "performance": tk.StringVar(value="S11（当前 MFSNN）"),
            "metric": tk.StringVar(value="目标频段最差 S11"),
            "start_ghz": tk.StringVar(value="3.1"),
            "stop_ghz": tk.StringVar(value="10.6"),
            "target_s11_db": tk.StringVar(value="-10"),
            "base_samples": tk.StringVar(value="96"),
            "screening_samples": tk.StringVar(value="512"),
            "finite_difference_fraction": tk.StringVar(value="0.02"),
            "elite_fraction": tk.StringVar(value="0.10"),
            "active_energy_threshold": tk.StringVar(value="0.90"),
            "random_seed": tk.StringVar(value="42"),
        }
        self._build()

    def _build(self):
        model = ttk.LabelFrame(self.parent, text="代理模型状态", padding=8)
        model.pack(fill="x", pady=(0, 6))
        self.model_status = ttk.Label(
            model,
            text="MFSNN: Not Loaded · 请先在第 5 页连接模型",
            foreground="#a33a2b",
        )
        self.model_status.pack(side="left", fill="x", expand=True)
        ttk.Button(model, text="连接第 5 页模型", command=self.app._load_wsl_model).pack(
            side="right"
        )

        body = ttk.Panedwindow(self.parent, orient="horizontal")
        body.pack(fill="both", expand=True)
        setup = ttk.Frame(body, padding=(0, 0, 6, 0))
        results = ttk.Frame(body, padding=(6, 0, 0, 0))
        body.add(setup, weight=2)
        body.add(results, weight=3)

        parameters = ttk.LabelFrame(setup, text="待分析结构参数", padding=8)
        parameters.pack(fill="x", pady=(0, 6))
        self.parameter_host = ttk.Frame(parameters)
        self.parameter_host.pack(fill="x")
        ttk.Label(
            self.parameter_host,
            text="连接模型后读取设计变量；默认分析全部参数。",
            foreground="#52606d",
        ).pack(anchor="w")

        options = ttk.LabelFrame(setup, text="特定性能与分析设置", padding=8)
        options.pack(fill="x", pady=(0, 6))
        rows = (
            ("性能", "performance"),
            ("S11 指标", "metric"),
            ("起始频率 (GHz)", "start_ghz"),
            ("终止频率 (GHz)", "stop_ghz"),
            ("目标 S11 (dB)", "target_s11_db"),
            ("全局梯度样本数", "base_samples"),
            ("优良区域筛选数", "screening_samples"),
            ("有限差分步长比例", "finite_difference_fraction"),
            ("优良样本比例", "elite_fraction"),
            ("关键方向能量阈值", "active_energy_threshold"),
            ("随机种子", "random_seed"),
        )
        for row, (label, key) in enumerate(rows):
            ttk.Label(options, text=label).grid(row=row, column=0, sticky="w", pady=2)
            if key == "performance":
                widget = ttk.Combobox(
                    options,
                    textvariable=self.variables[key],
                    values=list(PERFORMANCE_LABELS),
                    state="readonly",
                    width=27,
                )
            elif key == "metric":
                widget = ttk.Combobox(
                    options,
                    textvariable=self.variables[key],
                    values=list(METRIC_LABELS),
                    state="readonly",
                    width=27,
                )
            else:
                widget = ttk.Entry(options, textvariable=self.variables[key], width=18)
            widget.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=2)
        options.columnconfigure(1, weight=1)
        ttk.Label(
            options,
            text=(
                "重要度在归一化参数空间计算，可公平比较不同量纲。建议区间来自代理模型优良样本，"
                "仍需保留探索点并用 CST 验证。"
            ),
            foreground="#52606d",
            wraplength=420,
        ).grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(7, 0))

        actions = ttk.Frame(setup)
        actions.pack(fill="x")
        self.start_button = ttk.Button(
            actions,
            text="开始敏感度分析",
            command=self.start,
            state="disabled",
            style="Accent.TButton",
        )
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            actions, text="停止", command=self.stop, state="disabled"
        )
        self.stop_button.pack(side="left", padx=6)
        ttk.Button(actions, text="打开结果目录", command=self.open_results).pack(side="left")
        self.status = ttk.Label(setup, text="等待加载模型", foreground="#1261a0")
        self.status.pack(fill="x", pady=(7, 2))
        self.progress = ttk.Progressbar(setup, mode="determinate")
        self.progress.pack(fill="x")

        tabs = ttk.Notebook(results)
        tabs.pack(fill="both", expand=True)
        ranking = ttk.Frame(tabs, padding=6)
        plots = ttk.Frame(tabs, padding=6)
        directions = ttk.Frame(tabs, padding=6)
        tabs.add(ranking, text="参数排名与建议区间")
        tabs.add(plots, text="敏感度图")
        tabs.add(directions, text="关键组合方向 / FGSA")

        self.summary = ttk.Label(
            ranking,
            text="尚未分析",
            foreground="#1261a0",
            wraplength=650,
        )
        self.summary.pack(fill="x", pady=(0, 4))
        rank_columns = (
            "rank", "parameter", "importance", "level", "lower", "upper"
        )
        self.rank_tree = ttk.Treeview(
            ranking, columns=rank_columns, show="headings", height=12
        )
        rank_headings = {
            "rank": "排名",
            "parameter": "参数",
            "importance": "重要度",
            "level": "等级",
            "lower": "建议下界",
            "upper": "建议上界",
        }
        for name in rank_columns:
            self.rank_tree.heading(name, text=rank_headings[name])
            self.rank_tree.column(name, width=80 if name != "parameter" else 110, anchor="center")
        self.rank_tree.pack(fill="x")
        ttk.Label(
            ranking,
            text="注意：建议范围是下一轮局部 LHS 的候选 ROI，不保证全局最优解一定在其中。",
            foreground="#a15c00",
        ).pack(anchor="w", pady=(5, 4))
        log_frame = ttk.LabelFrame(ranking, text="Sensitivity Log", padding=4)
        log_frame.pack(fill="both", expand=True)
        self.log_text = tk.Text(
            log_frame, height=8, wrap="word", font=("Consolas", 8), state="disabled"
        )
        log_scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

        self.plot_host = plots
        direction_columns = ("direction", "eigenvalue", "energy", "cumulative", "composition")
        self.direction_tree = ttk.Treeview(
            directions, columns=direction_columns, show="headings", height=16
        )
        for name, label, width in (
            ("direction", "方向", 70),
            ("eigenvalue", "特征值", 100),
            ("energy", "能量占比", 90),
            ("cumulative", "累计", 80),
            ("composition", "归一化参数组合", 390),
        ):
            self.direction_tree.heading(name, text=label)
            self.direction_tree.column(name, width=width, anchor="center")
        self.direction_tree.pack(fill="both", expand=True)
        ttk.Label(
            directions,
            text=(
                "带 ★ 的方向达到设定能量阈值。系数作用于各参数的 0–1 归一化坐标；"
                "方向符号本身可整体取反。"
            ),
            foreground="#52606d",
        ).pack(anchor="w", pady=(6, 0))

    def model_loaded(self, metadata):
        self.metadata = dict(metadata)
        frequency = metadata.get("frequency", {})
        self.variables["start_ghz"].set(str(frequency.get("start_ghz", 3.1)))
        self.variables["stop_ghz"].set(str(frequency.get("stop_ghz", 10.6)))
        self.variables["base_samples"].set("96")
        self.variables["screening_samples"].set("512")
        self.model_status.configure(
            text=(
                "MFSNN: Loaded · {} · 参数：{} · 频段 {}–{} GHz"
            ).format(
                Path(str(metadata.get("model_path", "model.pt"))).name,
                ", ".join(metadata.get("design_columns", [])),
                frequency.get("start_ghz", "?"),
                frequency.get("stop_ghz", "?"),
            ),
            foreground="#137333",
        )
        self._render_parameters()
        self.start_button.configure(state="normal")
        self.status.configure(text="模型已就绪，可以分析 S11 敏感参数")

    def _render_parameters(self):
        for child in self.parameter_host.winfo_children():
            child.destroy()
        self.parameter_rows = {}
        for column, label in enumerate(("分析", "参数", "固定值", "下界", "上界")):
            ttk.Label(
                self.parameter_host, text=label, font=("Microsoft YaHei UI", 8, "bold")
            ).grid(row=0, column=column, padx=3, sticky="w")
        for row, name in enumerate(self.metadata.get("design_columns", []), start=1):
            lower, upper = self.metadata.get("bounds", {}).get(name, [0.0, 1.0])
            source = self.app.parameter_rows.get(name)
            baseline = source["value"].get() if source else str((float(lower) + float(upper)) / 2)
            values = {
                "active": tk.BooleanVar(value=True),
                "baseline": tk.StringVar(value=baseline),
                "lower": tk.StringVar(value=str(lower)),
                "upper": tk.StringVar(value=str(upper)),
            }
            self.parameter_rows[name] = values
            ttk.Checkbutton(self.parameter_host, variable=values["active"]).grid(row=row, column=0)
            ttk.Label(self.parameter_host, text=name).grid(row=row, column=1, padx=3, sticky="w")
            for column, key in ((2, "baseline"), (3, "lower"), (4, "upper")):
                ttk.Entry(self.parameter_host, textvariable=values[key], width=10).grid(
                    row=row, column=column, padx=3, pady=2
                )

    def _settings(self) -> SensitivitySettings:
        if not self.metadata:
            raise RuntimeError("请先连接 MFSNN 模型")
        bounds = {}
        baseline = {}
        for name in self.metadata.get("design_columns", []):
            row = self.parameter_rows[name]
            baseline[name] = float(row["baseline"].get())
            if row["active"].get():
                bounds[name] = (float(row["lower"].get()), float(row["upper"].get()))
        return SensitivitySettings(
            performance=PERFORMANCE_LABELS[self.variables["performance"].get()],
            metric=METRIC_LABELS[self.variables["metric"].get()],
            start_ghz=float(self.variables["start_ghz"].get()),
            stop_ghz=float(self.variables["stop_ghz"].get()),
            target_s11_db=float(self.variables["target_s11_db"].get()),
            parameter_bounds=bounds,
            baseline_parameters=baseline,
            base_samples=int(self.variables["base_samples"].get()),
            screening_samples=int(self.variables["screening_samples"].get()),
            evaluation_points=int(self.metadata.get("frequency", {}).get("export_points", 121)),
            finite_difference_fraction=float(
                self.variables["finite_difference_fraction"].get()
            ),
            elite_fraction=float(self.variables["elite_fraction"].get()),
            active_energy_threshold=float(
                self.variables["active_energy_threshold"].get()
            ),
            random_seed=int(self.variables["random_seed"].get()),
        )

    def start(self):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前任务结束。")
            return
        if not self.app._save_form():
            return
        try:
            validate_model_config(self.metadata, self.app.config_data)
            settings = self._settings()
            settings.validate(self.metadata)
        except Exception as error:
            messagebox.showerror("无法开始敏感度分析", str(error))
            return
        self.result = None
        self.controller = None
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress.configure(value=0, maximum=1)
        self.status.configure(text="正在启动 WSL 常驻模型服务…")
        backend = {
            "distribution": self.app.variables["wsl_distribution"].get(),
            "project_dir": self.app.variables["wsl_project_dir"].get(),
            "model_path": self.app.variables["wsl_model_path"].get(),
            "python_path": self.app.variables["wsl_python_path"].get(),
        }
        self.app.worker_thread = threading.Thread(
            target=self._work, args=(settings, backend), daemon=True
        )
        self.app.worker_thread.start()

    def _work(self, settings, backend):
        surrogate = None
        try:
            surrogate = WSLPersistentSurrogate(
                backend["distribution"],
                backend["project_dir"],
                backend["model_path"],
                backend["python_path"],
            )
            self.controller = SensitivityController(
                self.app.config_data,
                surrogate,
                settings,
                event_callback=lambda event, payload: self.app.events.put(
                    ("sensitivity", event, payload)
                ),
            )
            self.controller.run()
        except InterruptedError as error:
            self.app.events.put(("sensitivity", "stopped", str(error)))
        except Exception:
            self.app.events.put(("sensitivity", "error", traceback.format_exc()))
        finally:
            if surrogate is not None:
                surrogate.close()

    def stop(self):
        if self.controller:
            self.controller.stop()
        self.status.configure(text="正在停止；等待当前模型批次完成…")

    def handle_event(self, event, payload):
        if event == "log":
            self.append_log_batch([payload])
        elif event == "progress":
            self.progress.configure(maximum=max(int(payload["total"]), 1), value=payload["current"])
            self.status.configure(text=payload["message"])
        elif event == "completed":
            self.result = payload
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.progress.configure(value=self.progress["maximum"])
            self._show_result(payload)
        elif event == "stopped":
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.status.configure(text=str(payload))
        elif event == "error":
            self.start_button.configure(state="normal" if self.metadata else "disabled")
            self.stop_button.configure(state="disabled")
            self.status.configure(text="敏感度分析未完成，请查看日志")
            self.append_log_batch([payload])
            messagebox.showerror("敏感度分析未完成", str(payload).splitlines()[-1])

    def _show_result(self, result):
        for item in self.rank_tree.get_children():
            self.rank_tree.delete(item)
        ranges = result.elite_ranges.set_index("parameter")
        for _, row in result.parameter_sensitivity.iterrows():
            limits = ranges.loc[row["parameter"]]
            self.rank_tree.insert(
                "",
                "end",
                values=(
                    int(row["rank"]),
                    row["parameter"],
                    f"{row['importance_percent']:.2f}%",
                    row["sensitivity_level"],
                    f"{limits['suggested_lower']:.6g}",
                    f"{limits['suggested_upper']:.6g}",
                ),
            )
        for item in self.direction_tree.get_children():
            self.direction_tree.delete(item)
        names = list(result.settings.parameter_bounds or {})
        for _, row in result.active_directions.iterrows():
            composition = " + ".join(
                f"{float(row[f'coefficient_{name}']):+.3f}·{name}" for name in names
            )
            marker = "★ " if bool(row["selected"]) else ""
            self.direction_tree.insert(
                "",
                "end",
                values=(
                    marker + str(int(row["direction"])),
                    f"{row['eigenvalue']:.5g}",
                    f"{100 * row['energy_ratio']:.2f}%",
                    f"{100 * row['cumulative_energy']:.2f}%",
                    composition,
                ),
            )
        top = result.parameter_sensitivity.iloc[0]
        self.summary.configure(
            text=(
                f"最敏感参数：{top['parameter']}（{top['importance_percent']:.2f}%） · "
                f"模型共预测 {result.design_curves_predicted} 条曲线 / "
                f"{result.model_batch_requests} 个批次 · 用时 {result.elapsed_seconds:.2f} s"
            )
        )
        self.status.configure(text=f"敏感度分析完成 · 结果：{self.controller.output_dir}")
        self._plot_result(result)

    def _plot_result(self, result):
        if not hasattr(self, "figure"):
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            self.figure = Figure(figsize=(7, 6), dpi=85)
            self.importance_axis, self.frequency_axis = self.figure.subplots(2, 1)
            self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_host)
            debounce_matplotlib_resize(self.canvas)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.importance_axis.clear()
        self.frequency_axis.clear()
        ranking = result.parameter_sensitivity.sort_values("importance")
        self.importance_axis.barh(
            ranking["parameter"], ranking["importance_percent"], color="#1261a0"
        )
        self.importance_axis.set_xlabel("Global importance (%)")
        self.importance_axis.grid(axis="x", alpha=0.25)
        frequency = result.frequency_sensitivity
        for name in result.settings.parameter_bounds or {}:
            self.frequency_axis.plot(
                frequency["frequency_ghz"], frequency[f"{name}_share"], label=name
            )
        self.frequency_axis.set_xlabel("Frequency (GHz)")
        self.frequency_axis.set_ylabel("Sensitivity share")
        self.frequency_axis.grid(alpha=0.25)
        self.frequency_axis.legend(fontsize=8)
        self.figure.tight_layout()
        self.canvas.draw_idle()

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
