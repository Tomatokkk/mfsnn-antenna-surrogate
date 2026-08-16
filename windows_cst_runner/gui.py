"""Tkinter desktop control panel for CST campaigns and exported S11 curves."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Union
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from shared.config import (
    apply_parameter_selection,
    initialize_workspace,
    load_config,
    parameter_catalog,
    save_workspace_bundle,
    workspace_layout,
    workspace_path,
)
from .controller import CampaignController


class CSTCampaignApp(tk.Tk):
    def __init__(self, config_path: Union[str, Path], prompt_on_start: bool = False):
        super().__init__()
        self.title("MFSNN 天线 · CST 自动仿真控制台")
        self.geometry("1120x760")
        self.minsize(900, 650)
        self.settings_path = Path(
            os.environ.get("LOCALAPPDATA", str(Path.home()))
        ) / "MFSNN-CST-Desktop" / "settings.json"
        settings = self._read_settings()
        remembered = Path(str(settings.get("last_config", ""))).expanduser()
        remembered_valid = prompt_on_start and remembered.is_file()
        self.config_path = (remembered if remembered_valid else Path(config_path)).resolve()
        self.config_data = load_config(self.config_path)
        if not str(self.config_data["project"].get("workspace", "")).strip():
            saved_workspace = str(settings.get("last_workspace", "")).strip()
            if saved_workspace and Path(saved_workspace).is_absolute():
                self.config_data["project"]["workspace"] = saved_workspace
        self.events: queue.Queue = queue.Queue()
        self.controller = None
        self.worker_thread = None
        self.variables = {}
        self.parameter_rows = {}
        self._configure_style()
        self._build_ui()
        self._load_into_form()
        self.after(100, self._poll_events)
        if prompt_on_start and not remembered_valid:
            self.after(250, self._prompt_config_on_start)
        if prompt_on_start:
            self.after(700, self._prompt_workspace_on_start)

    def _configure_style(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))

    def _build_ui(self):
        header = ttk.Frame(self, padding=(18, 14))
        header.pack(fill="x")
        ttk.Label(header, text="MFSNN 天线自动化工作台", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="打开配置", command=self._choose_config).pack(side="right", padx=4)
        ttk.Button(header, text="保存配置", command=self._save_form).pack(side="right", padx=4)

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        parameters = ttk.Frame(notebook, padding=12)
        simulation = ttk.Frame(notebook, padding=12)
        results = ttk.Frame(notebook, padding=12)
        fidelity = ttk.Frame(notebook, padding=12)
        notebook.add(parameters, text="1. 论文参数")
        notebook.add(simulation, text="2. 仿真任务")
        notebook.add(results, text="3. 数据预览")
        notebook.add(fidelity, text="4. 保真度设置")
        self._build_parameters_tab(parameters)
        self._build_simulation_tab(simulation)
        self._build_results_tab(results)
        self._build_fidelity_tab(fidelity)

    def _field(self, parent, row, label, key, width=16):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        variable = tk.StringVar()
        self.variables[key] = variable
        ttk.Entry(parent, textvariable=variable, width=width).grid(row=row, column=1, sticky="ew", pady=4)

    def _build_parameters_tab(self, parent):
        antenna = self.config_data["antenna"]
        source = antenna.get("source", {})
        heading = ttk.Frame(parent)
        heading.pack(fill="x", pady=(0, 10))
        ttk.Label(
            heading,
            text=f"配置 v{self.config_data.get('schema_version')} · {antenna.get('name', antenna.get('type', 'antenna'))}",
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            heading,
            text=f"{source.get('section', '')}  {source.get('figure', '')}",
            foreground="#52606d",
        ).pack(anchor="w", pady=(3, 0))
        self.parameter_summary = ttk.Label(heading, foreground="#1261a0")
        self.parameter_summary.pack(anchor="w", pady=(3, 0))

        host = ttk.Frame(parent)
        host.pack(fill="both", expand=True)
        canvas = tk.Canvas(host, highlightthickness=0)
        scrollbar = ttk.Scrollbar(host, orient="vertical", command=canvas.yview)
        table = ttk.Frame(canvas)
        self._parameter_scroll_job = None

        def update_scrollregion(_event=None):
            if self._parameter_scroll_job is not None:
                self.after_cancel(self._parameter_scroll_job)
            self._parameter_scroll_job = self.after(
                60,
                lambda: canvas.configure(scrollregion=canvas.bbox("all"))
            )

        table.bind("<Configure>", update_scrollregion)
        canvas.create_window((0, 0), window=table, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        headers = ("参与采样", "参数", "说明", "来源", "固定/代表值", "下界", "上界")
        for column, label in enumerate(headers):
            ttk.Label(table, text=label, font=("Microsoft YaHei UI", 9, "bold")).grid(
                row=0, column=column, sticky="w", padx=6, pady=(2, 8)
            )
        self.parameter_rows = {}
        for row, (name, spec) in enumerate(parameter_catalog(self.config_data).items(), start=1):
            selected = tk.BooleanVar(value=bool(spec.get("selected")))
            value = tk.StringVar(value=str(spec.get("value", "")))
            bounds = spec.get("bounds") or ("", "")
            lower = tk.StringVar(value=str(bounds[0]))
            upper = tk.StringVar(value=str(bounds[1]))
            ttk.Checkbutton(table, variable=selected).grid(row=row, column=0, padx=8, pady=4)
            unit = f" ({spec.get('unit')})" if spec.get("unit") else ""
            ttk.Label(table, text=name + unit).grid(row=row, column=1, sticky="w", padx=6)
            ttk.Label(table, text=spec.get("description", ""), wraplength=270).grid(
                row=row, column=2, sticky="w", padx=6
            )
            source_label = "论文" if spec.get("source") == "paper" else "工程假设"
            ttk.Label(table, text=source_label).grid(row=row, column=3, sticky="w", padx=6)
            value_entry = ttk.Entry(table, textvariable=value, width=12)
            lower_entry = ttk.Entry(table, textvariable=lower, width=12)
            upper_entry = ttk.Entry(table, textvariable=upper, width=12)
            value_entry.grid(row=row, column=4, padx=6, pady=4)
            lower_entry.grid(row=row, column=5, padx=6, pady=4)
            upper_entry.grid(row=row, column=6, padx=6, pady=4)
            self.parameter_rows[name] = {
                "selected": selected,
                "value": value,
                "lower": lower,
                "upper": upper,
                "lower_entry": lower_entry,
                "upper_entry": upper_entry,
            }
            selected.trace_add("write", lambda *_args, key=name: self._toggle_parameter(key))
            self._toggle_parameter(name)
        table.columnconfigure(2, weight=1)
        note = ttk.Label(
            parent,
            text="勾选的参数进入 LHS 与 MFSNN；未勾选的参数使用固定/代表值。新勾选参数必须填写有效上下界。",
            foreground="#52606d",
        )
        note.pack(anchor="w", pady=(10, 0))

    def _toggle_parameter(self, name):
        row = self.parameter_rows[name]
        state = "normal" if row["selected"].get() else "disabled"
        row["lower_entry"].configure(state=state)
        row["upper_entry"].configure(state=state)
        selected = sum(1 for item in self.parameter_rows.values() if item["selected"].get())
        self.parameter_summary.configure(
            text=f"已识别 {len(self.parameter_rows)} 个参数 · 当前选择 {selected} 个设计变量"
        )

    def _build_simulation_tab(self, parent):
        top = ttk.Frame(parent)
        top.pack(fill="x")
        sample = ttk.LabelFrame(top, text="采样与频段", style="Section.TLabelframe", padding=10)
        sample.pack(side="left", fill="both", expand=True, padx=(0, 6))
        for row, args in enumerate(
            [
                ("低保真设计数", "lf_designs"),
                ("高保真设计数", "hf_designs"),
                ("独立测试设计数", "test_designs"),
                ("频率起点 (GHz)", "start_ghz"),
                ("频率终点 (GHz)", "stop_ghz"),
                ("导出频点数", "export_points"),
            ]
        ):
            self._field(sample, row, *args)
        sample.columnconfigure(1, weight=1)

        paths = ttk.LabelFrame(top, text="运行与传输", style="Section.TLabelframe", padding=10)
        paths.pack(side="left", fill="both", expand=True, padx=(6, 0))
        for row, args in enumerate(
            [
                ("CST 安装目录", "cst_dir"),
                ("工作目录（建议非 C 盘）", "workspace"),
                ("传输方式", "transfer_mode"),
                ("共享目录", "shared_directory"),
                ("Linux 主机", "scp_host"),
                ("Linux 用户名", "scp_username"),
            ]
        ):
            self._field(paths, row, *args, width=24)
        ttk.Button(paths, text="选择…", command=self._choose_workspace).grid(
            row=1, column=2, padx=(8, 0), pady=4
        )
        paths.columnconfigure(1, weight=1)
        self.workspace_summary = ttk.Label(
            paths,
            text="选择后自动创建 configs、cst、data、training、logs 子目录",
            foreground="#52606d",
        )
        self.workspace_summary.grid(row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))

        actions = ttk.Frame(parent, padding=(0, 14, 0, 8))
        actions.pack(fill="x")
        ttk.Button(actions, text="1. 环境检查", command=lambda: self._start("doctor")).pack(side="left", padx=4)
        ttk.Button(actions, text="2. 生成任务", command=lambda: self._start("prepare")).pack(side="left", padx=4)
        ttk.Button(actions, text="3. 构建预览模型", command=lambda: self._start("build"), style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(actions, text="4. 确认模型正确", command=lambda: self._start("approve")).pack(side="left", padx=4)
        ttk.Button(actions, text="5. 保真度校准", command=lambda: self._start("calibrate"), style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(actions, text="6. 开始/续跑仿真", command=lambda: self._start("run"), style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(actions, text="停止", command=self._stop).pack(side="left", padx=4)
        ttk.Button(actions, text="打包数据", command=lambda: self._start("package")).pack(side="right", padx=4)
        ttk.Button(actions, text="传入 Linux", command=lambda: self._start("transfer")).pack(side="right", padx=4)

        status = ttk.Frame(parent)
        status.pack(fill="x", pady=(0, 8))
        self.status_label = ttk.Label(status, text="就绪")
        self.status_label.pack(anchor="w")
        self.progress = ttk.Progressbar(status, mode="determinate")
        self.progress.pack(fill="x", pady=(5, 0))

        log_frame = ttk.LabelFrame(parent, text="运行日志", style="Section.TLabelframe", padding=6)
        log_frame.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_frame, height=16, wrap="word", font=("Consolas", 9), state="disabled")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _build_results_tab(self, parent):
        toolbar = ttk.Frame(parent)
        toolbar.pack(fill="x", pady=(0, 10))
        ttk.Button(toolbar, text="刷新仿真曲线", command=self._show_simulation_result).pack(side="left")
        ttk.Button(toolbar, text="打开训练结果目录", command=self._choose_training_result).pack(side="left", padx=8)
        self.result_summary = ttk.Label(toolbar, text="完成仿真后可在这里查看 Re(S11) / Im(S11)")
        self.result_summary.pack(side="left", padx=12)
        self.plot_host = ttk.Frame(parent)
        self.plot_host.pack(fill="both", expand=True)

    def _build_fidelity_tab(self, parent):
        ttk.Label(
            parent,
            text="用同一个代表设计分别运行 LF 与 HF，检查网格规模、耗时、曲线相关性和 |S11|。",
            foreground="#52606d",
        ).pack(anchor="w", pady=(0, 12))
        columns = ttk.Frame(parent)
        columns.pack(fill="x")
        for index, (key, title) in enumerate((("lf", "低保真 LF"), ("hf", "高保真 HF"))):
            box = ttk.LabelFrame(columns, text=title, style="Section.TLabelframe", padding=12)
            box.grid(row=0, column=index, sticky="nsew", padx=(0, 8) if index == 0 else (8, 0))
            self._field(box, 0, "每波长网格步数", f"{key}_lines_per_wavelength")
            self._field(box, 1, "几何细分步数", f"{key}_minimum_step_number")
            self._field(box, 2, "网格尺寸比上限", f"{key}_ratio_limit")
            self._field(box, 3, "稳态精度 (dB)", f"{key}_steady_state_db")
            adaptation = tk.BooleanVar()
            lossy = tk.BooleanVar()
            self.variables[f"{key}_mesh_adaptation"] = adaptation
            self.variables[f"{key}_lossy_material"] = lossy
            ttk.Checkbutton(box, text="启用网格自适应", variable=adaptation).grid(
                row=4, column=0, columnspan=2, sticky="w", pady=4
            )
            ttk.Checkbutton(box, text="启用有损材料", variable=lossy).grid(
                row=5, column=0, columnspan=2, sticky="w", pady=4
            )
            box.columnconfigure(1, weight=1)
            columns.columnconfigure(index, weight=1)
        calibration = self.config_data["calibration"]
        ttk.Label(
            parent,
            text=(
                "当前通过条件：HF/LF 网格比 ≥ {mesh:g}，耗时比 ≥ {time:g}，"
                "Re/Im 相关性均 ≥ {corr:g}。超过 {count} 个设计时，未通过校准将阻止批量启动。"
            ).format(
                mesh=float(calibration["min_mesh_ratio"]),
                time=float(calibration["min_time_ratio"]),
                corr=float(calibration["min_correlation"]),
                count=int(calibration["large_batch_threshold"]),
            ),
            foreground="#1261a0",
            wraplength=900,
        ).pack(anchor="w", pady=(16, 0))

    def _load_into_form(self):
        c = self.config_data
        values = {
            "lf_designs": c["sampling"]["lf_designs"],
            "hf_designs": c["sampling"]["hf_designs"],
            "test_designs": c["sampling"]["test_designs"],
            "start_ghz": c["frequency"]["start_ghz"],
            "stop_ghz": c["frequency"]["stop_ghz"],
            "export_points": c["frequency"]["export_points"],
            "cst_dir": c["cst"]["install_dir"],
            "workspace": c["project"]["workspace"],
            "transfer_mode": c["transfer"]["mode"],
            "shared_directory": c["transfer"]["shared_directory"],
            "scp_host": c["transfer"]["scp"]["host"],
            "scp_username": c["transfer"]["scp"]["username"],
        }
        for fidelity in ("lf", "hf"):
            mesh = c["fidelity"][fidelity]
            for key in ("lines_per_wavelength", "minimum_step_number", "ratio_limit", "steady_state_db"):
                values[f"{fidelity}_{key}"] = mesh[key]
            self.variables[f"{fidelity}_mesh_adaptation"].set(bool(mesh.get("mesh_adaptation")))
            self.variables[f"{fidelity}_lossy_material"].set(bool(mesh.get("lossy_material")))
        for key, value in values.items():
            self.variables[key].set(str(value))

    def _save_form(self):
        try:
            c = self.config_data
            c["sampling"].update(
                lf_designs=int(self.variables["lf_designs"].get()),
                hf_designs=int(self.variables["hf_designs"].get()),
                test_designs=int(self.variables["test_designs"].get()),
            )
            c["frequency"].update(
                start_ghz=float(self.variables["start_ghz"].get()),
                stop_ghz=float(self.variables["stop_ghz"].get()),
                export_points=int(self.variables["export_points"].get()),
            )
            selections = {}
            for name, row in self.parameter_rows.items():
                bounds = None
                if row["selected"].get():
                    if not row["lower"].get().strip() or not row["upper"].get().strip():
                        raise ValueError(f"已勾选参数 {name}，请填写下界和上界")
                    bounds = [float(row["lower"].get()), float(row["upper"].get())]
                selections[name] = {
                    "selected": row["selected"].get(),
                    "value": float(row["value"].get()),
                    "bounds": bounds,
                }
            apply_parameter_selection(c, selections)
            c["cst"]["install_dir"] = self.variables["cst_dir"].get().strip()
            workspace = self.variables["workspace"].get().strip()
            if not workspace:
                raise ValueError("请先点击“选择…”指定工作目录")
            if not Path(workspace).expanduser().is_absolute():
                raise ValueError("工作目录必须是绝对路径，例如 D:\\MFSNN-Antenna")
            c["project"]["workspace"] = workspace
            c["transfer"]["mode"] = self.variables["transfer_mode"].get().strip()
            c["transfer"]["shared_directory"] = self.variables["shared_directory"].get().strip()
            c["transfer"]["scp"]["host"] = self.variables["scp_host"].get().strip()
            c["transfer"]["scp"]["username"] = self.variables["scp_username"].get().strip()
            for fidelity in ("lf", "hf"):
                mesh = c["fidelity"][fidelity]
                mesh["lines_per_wavelength"] = int(self.variables[f"{fidelity}_lines_per_wavelength"].get())
                mesh["minimum_step_number"] = int(self.variables[f"{fidelity}_minimum_step_number"].get())
                mesh["ratio_limit"] = int(self.variables[f"{fidelity}_ratio_limit"].get())
                mesh["steady_state_db"] = float(self.variables[f"{fidelity}_steady_state_db"].get())
                mesh["mesh_adaptation"] = bool(self.variables[f"{fidelity}_mesh_adaptation"].get())
                mesh["lossy_material"] = bool(self.variables[f"{fidelity}_lossy_material"].get())
            target = save_workspace_bundle(c, workspace)
            self.config_path = target.resolve()
            self.config_data = load_config(self.config_path)
            self.variables["workspace"].set(str(workspace_path(self.config_data)))
            self.workspace_summary.configure(text=f"资源根目录：{workspace_path(self.config_data)}")
            self._write_settings(self.config_path, workspace_path(self.config_data))
            self._append_log(f"工作目录配置已保存：{self.config_path}")
            return True
        except Exception as error:
            messagebox.showerror("配置错误", str(error))
            return False

    def _choose_config(self):
        path = filedialog.askopenfilename(
            title="选择实验配置（不要选择 antennas 目录中的配方）",
            filetypes=[("实验 JSON 配置", "*.json")],
        )
        if path:
            try:
                loaded = load_config(path)
            except Exception as error:
                messagebox.showerror("配置无法识别", str(error))
                return
            self.config_path = Path(path)
            self.config_data = loaded
            self._write_settings(self.config_path, loaded["project"].get("workspace", ""))
            for child in self.winfo_children():
                child.destroy()
            self.variables = {}
            self.parameter_rows = {}
            self._build_ui()
            self._load_into_form()

    def _prompt_config_on_start(self):
        if messagebox.askyesno(
            "打开已有实验配置",
            "是否打开以前保存的实验配置？\n\n选择“否”将使用随程序提供的 Antenna 1 模板，然后进入工作目录选择。",
        ):
            self._choose_config()

    def _choose_workspace(self):
        current = self.variables.get("workspace")
        initial = current.get().strip() if current else ""
        if not initial or not Path(initial).is_absolute() or not Path(initial).exists():
            initial = "D:\\" if Path("D:\\").exists() else str(Path.home())
        selected = filedialog.askdirectory(title="选择 MFSNN 工作目录", initialdir=initial)
        if not selected:
            return
        self.variables["workspace"].set(str(Path(selected).resolve()))
        preview = dict(self.config_data)
        preview["project"] = dict(self.config_data["project"])
        preview["project"]["workspace"] = selected
        layout = initialize_workspace(preview)
        self.workspace_summary.configure(text=f"已创建工作目录：{layout['root']}")
        self._append_log(f"工作目录已选择：{layout['root']}")
        # Materialize the active config immediately so the next launch can
        # restore this workspace even if the user closes before running a job.
        self._save_form()

    def _prompt_workspace_on_start(self):
        current = self.variables.get("workspace")
        supplied = current.get().strip() if current else ""
        path = Path(supplied).expanduser() if supplied else None
        needs_selection = path is None or not path.is_absolute()
        if needs_selection:
            messagebox.showinfo(
                "选择工作目录",
                "请选择一个工作目录。程序会把配置、CST 工程、仿真数据和训练成果放在该目录的子目录中。",
            )
            self._choose_workspace()

    def _start(self, operation):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前操作结束，或先点击停止。")
            return
        if not self._save_form():
            return
        self.status_label.configure(text=f"正在执行：{operation}")
        try:
            self.controller = CampaignController(
                self.config_data,
                progress_callback=lambda message, current, total: self.events.put(("progress", message, current, total)),
                log_callback=lambda message: self.events.put(("log", message)),
            )
        except Exception as error:
            self.status_label.configure(text="配置无法识别")
            messagebox.showerror("天线配置无法识别", str(error))
            return
        self.worker_thread = threading.Thread(target=self._work, args=(operation,), daemon=True)
        self.worker_thread.start()

    def _work(self, operation):
        try:
            result = None
            if operation == "doctor":
                result = self.controller.doctor()
                self.events.put(("log", json.dumps(result, ensure_ascii=False, indent=2)))
            elif operation == "prepare":
                self.controller.prepare(overwrite=True)
            elif operation == "build":
                result = self.controller.build_preview()
            elif operation == "approve":
                result = str(self.controller.approve_preview())
            elif operation == "calibrate":
                result = self.controller.calibrate_fidelity()
            elif operation == "run":
                self.controller.run(resume=True)
            elif operation == "package":
                self.controller.package()
            elif operation == "transfer":
                self.controller.transfer()
            self.events.put(("done", operation, result))
        except Exception:
            self.events.put(("error", traceback.format_exc()))

    def _stop(self):
        if self.controller:
            self.controller.request_stop()
            self.status_label.configure(text="正在停止…")

    def _poll_events(self):
        logs = []
        latest_progress = None
        deadline = time.perf_counter() + 0.012
        processed = 0
        try:
            while processed < 100 and time.perf_counter() < deadline:
                event = self.events.get_nowait()
                processed += 1
                if event[0] == "log":
                    logs.append(str(event[1]))
                elif event[0] == "progress":
                    latest_progress = event
                elif event[0] == "done":
                    operation = event[1]
                    result = event[2] if len(event) > 2 else None
                    if operation == "build" and result:
                        model_path = result.get("project_path")
                        self.status_label.configure(text="预览模型已构建，等待人工确认")
                        self._append_log(f"预览模型：{model_path}")
                        try:
                            import os

                            os.startfile(model_path)
                        except Exception as error:
                            self._append_log(f"无法自动打开模型，请手动打开：{error}")
                        messagebox.showinfo(
                            "批量任务已暂停",
                            "预览模型已经生成。请在 CST 中检查几何、材料、端口和边界。\n\n"
                            "确认无误后，回到本程序点击“4. 确认模型正确”。",
                        )
                    elif operation == "approve":
                        self.status_label.configure(text="模型已确认，可以开始批量仿真")
                        self._append_log(f"确认记录：{result}")
                    elif operation == "calibrate" and result:
                        metrics = result["metrics"]
                        passed = bool(result.get("passed"))
                        failed = [name for name, ok in result.get("checks", {}).items() if not ok]
                        failed_text = "" if not failed else "\n未通过项：" + ", ".join(failed)
                        self.status_label.configure(text="保真度校准通过" if passed else "保真度校准未通过")
                        messagebox.showinfo(
                            "保真度校准结果",
                            ("通过" if passed else "未通过")
                            + "\n\nHF/LF 网格比：{:.2f}\nHF/LF 耗时比：{:.2f}\n"
                              "Re 相关性：{:.3f}\nIm 相关性：{:.3f}{}\n\n报告已保存到工作目录 data/calibration。".format(
                                metrics.get("mesh_ratio_hf_over_lf") or 0.0,
                                metrics.get("time_ratio_hf_over_lf") or 0.0,
                                metrics.get("correlation_real") or 0.0,
                                metrics.get("correlation_imag") or 0.0,
                                failed_text,
                            ),
                        )
                    else:
                        self.status_label.configure(text=f"完成：{operation}")
                        self._append_log("操作完成。")
                elif event[0] == "error":
                    self.status_label.configure(text="操作失败")
                    self._append_log(event[1])
                    messagebox.showerror("操作失败", event[1].splitlines()[-1])
        except queue.Empty:
            pass
        if logs:
            self._append_log("\n".join(logs))
        if latest_progress:
            _, message, current, total = latest_progress
            self.progress.configure(maximum=total, value=current)
            self.status_label.configure(text=f"{message} · {current}/{total}")
        self.after(60 if not self.events.empty() else 180, self._poll_events)

    def _append_log(self, message):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", str(message) + "\n")
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > 5000:
            self.log_text.delete("1.0", f"{line_count - 4500}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _read_settings(self):
        try:
            with self.settings_path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_settings(self, config_path, workspace):
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": 1,
                "last_config": str(Path(config_path).resolve()),
                "last_workspace": str(workspace),
            }
            with self.settings_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
        except OSError as error:
            self._append_log(f"无法记住启动设置：{error}")

    def _show_simulation_result(self):
        try:
            import pandas as pd
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            dataset_dir = workspace_layout(self.config_data)["datasets"]
            candidates = [dataset_dir / "test_dataset.csv", dataset_dir / "hf_dataset.csv", dataset_dir / "lf_dataset.csv"]
            source = next(path for path in candidates if path.exists())
            frame = pd.read_csv(source)
            design_id = frame["design_id"].iloc[0]
            curve = frame[frame["design_id"] == design_id].sort_values("frequency")
            for child in self.plot_host.winfo_children():
                child.destroy()
            figure = Figure(figsize=(9, 6), dpi=100)
            real_axis, imag_axis = figure.subplots(2, 1, sharex=True)
            real_axis.plot(curve["frequency"], curve["ReS11"], color="#1261a0", linewidth=2)
            imag_axis.plot(curve["frequency"], curve["ImS11"], color="#d1495b", linewidth=2)
            real_axis.set_ylabel("Re(S11)")
            imag_axis.set_ylabel("Im(S11)")
            imag_axis.set_xlabel("Frequency (GHz)")
            real_axis.grid(alpha=0.25)
            imag_axis.grid(alpha=0.25)
            figure.suptitle(f"{design_id} · {source.name}")
            figure.tight_layout()
            canvas = FigureCanvasTkAgg(figure, master=self.plot_host)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.result_summary.configure(text=f"{source.name} · {len(curve)} 个频点")
        except StopIteration:
            messagebox.showinfo("暂无数据", "还没有可预览的仿真数据。")
        except Exception as error:
            messagebox.showerror("预览失败", str(error))

    def _choose_training_result(self):
        path = filedialog.askdirectory(title="选择 Linux 训练结果目录")
        if not path:
            return
        metrics = Path(path) / "metrics.json"
        if metrics.exists():
            with metrics.open("r", encoding="utf-8") as handle:
                values = json.load(handle)
            self.result_summary.configure(text=f"模型 RMSE={values.get('rmse', 'N/A')} · MAE={values.get('mae', 'N/A')}")
        image = Path(path) / "hf_prediction_curves.png"
        if image.exists():
            import os

            os.startfile(str(image))


def launch(config_path: Union[str, Path], prompt_on_start: bool = False):
    app = CSTCampaignApp(config_path, prompt_on_start=prompt_on_start)
    app.mainloop()
