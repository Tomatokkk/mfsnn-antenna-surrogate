"""Tkinter desktop control panel for CST campaigns and exported S11 curves."""

from __future__ import annotations

import json
import copy
import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Mapping, Union
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from optimization.gui import OptimizationTab
from sensitivity.gui import SensitivityTab
from sensitivity.paper_gui import PaperScreeningTab
from shared.config import (
    apply_parameter_selection,
    initialize_workspace,
    load_config,
    parameter_catalog,
    save_workspace_bundle,
    validate_config,
    workspace_layout,
    workspace_path,
)
from .controller import CampaignController
from .tk_performance import debounce_matplotlib_resize
from .workflow import APP_VERSION, WorkflowNavigation
from .wsl_predictor import (
    WSLModelPredictor,
    compare_prediction_to_cst,
    unc_model_path_to_linux,
    validate_model_config,
    validate_model_parameters,
)
from .wsl_trainer import WSLTrainer, WSLTrainingSettings, validate_training_datasets


def _overlay_settings(base, override):
    """Merge safe experiment settings while retaining new template defaults."""
    result = dict(base) if isinstance(base, Mapping) else {}
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _overlay_settings(result[key], value)
        else:
            result[key] = value
    return result


class CSTCampaignApp(tk.Tk):
    def __init__(self, config_path: Union[str, Path], prompt_on_start: bool = False):
        super().__init__()
        self.title(f"MFSNN 天线设计工作台 v{APP_VERSION}")
        self.geometry("1280x820")
        self.minsize(1000, 700)
        self.settings_path = Path(
            os.environ.get("LOCALAPPDATA", str(Path.home()))
        ) / "MFSNN-CST-Desktop" / "settings.json"
        settings = self._read_settings()
        self.app_settings = settings
        remembered = Path(str(settings.get("last_config", ""))).expanduser()
        remembered_valid = prompt_on_start and remembered.is_file()
        self.config_path = (remembered if remembered_valid else Path(config_path)).resolve()
        self.startup_config_warning = None
        try:
            self.config_data = load_config(self.config_path)
        except Exception as error:
            if not remembered_valid:
                raise
            # A remembered workspace can contain an obsolete recipe copied by
            # an older executable.  Keep the application usable, but never
            # silently run CST with that recipe: fall back to the bundled
            # template and require the user to save/confirm it again.
            failed_path = self.config_path
            self.config_path = Path(config_path).resolve()
            self.config_data = load_config(self.config_path)
            try:
                with failed_path.open("r", encoding="utf-8") as handle:
                    legacy_experiment = json.load(handle)
                migrated_config = copy.deepcopy(self.config_data)
                for section in (
                    "project",
                    "cst",
                    "frequency",
                    "sampling",
                    "fidelity",
                    "calibration",
                    "transfer",
                    "training",
                ):
                    supplied = legacy_experiment.get(section)
                    if isinstance(supplied, Mapping):
                        migrated_config[section] = _overlay_settings(
                            migrated_config.get(section, {}), supplied
                        )
                validate_config(migrated_config)
                self.config_data = migrated_config
            except (OSError, ValueError, TypeError):
                # The bundled template remains safe even when old non-antenna
                # settings are unreadable; the user can re-enter them in GUI.
                pass
            self.startup_config_warning = (
                f"上次实验配置未加载：{failed_path}\n\n{error}\n\n"
                "程序已改用新版内置 Antenna 1 配方，并尽量保留采样/频率设置。"
                "请检查工作目录和参数，"
                "点击“保存配置”后重新构建并确认预览模型。"
            )
        if not str(self.config_data["project"].get("workspace", "")).strip():
            saved_workspace = str(settings.get("last_workspace", "")).strip()
            if saved_workspace and Path(saved_workspace).is_absolute():
                self.config_data["project"]["workspace"] = saved_workspace
        self.events: queue.Queue = queue.Queue()
        self.controller = None
        self.worker_thread = None
        self.variables = {}
        self.parameter_rows = {}
        self.model_predictor = None
        self.model_metadata = None
        self.prediction_inputs = {}
        self.prediction_frame = None
        self.prediction_parameters = None
        self.prediction_output_path = None
        self.optimization_tab = None
        self.sensitivity_tab = None
        self.morris_screening_tab = None
        self.wsl_trainer = None
        self._window_interaction_active = False
        self._window_interaction_job = None
        self._configure_style()
        self._build_ui()
        self._load_into_form()
        self.bind("<Configure>", self._window_configured)
        self.after(100, self._poll_events)
        if prompt_on_start and not remembered_valid:
            self.after(250, self._prompt_config_on_start)
        if self.startup_config_warning:
            self.after(300, self._show_startup_config_warning)
        if prompt_on_start:
            self.after(700, self._prompt_workspace_on_start)

    def _show_startup_config_warning(self):
        messagebox.showwarning("旧实验配置已停用", self.startup_config_warning)
        self._append_log(self.startup_config_warning)

    def _configure_style(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))

    def _window_configured(self, event):
        """Prioritize native move/resize messages over background GUI updates."""

        if event.widget is not self:
            return
        self._window_interaction_active = True
        if self._window_interaction_job is not None:
            try:
                self.after_cancel(self._window_interaction_job)
            except tk.TclError:
                pass
        self._window_interaction_job = self.after(180, self._window_interaction_finished)

    def _window_interaction_finished(self):
        self._window_interaction_job = None
        self._window_interaction_active = False

    def _build_ui(self):
        header = ttk.Frame(self, padding=(18, 14))
        header.pack(fill="x")
        ttk.Label(header, text=f"MFSNN 天线设计工作台 v{APP_VERSION}", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="设置与检查", command=self._show_tools).pack(side="right", padx=4)
        ttk.Button(header, text="工作目录…", command=self._choose_workspace).pack(side="right", padx=4)
        ttk.Button(header, text="打开配置", command=self._choose_config).pack(side="right", padx=4)
        ttk.Button(header, text="保存配置", command=self._save_form).pack(side="right", padx=4)

        self.workflow = WorkflowNavigation(self)
        self.workflow.add_group(
            "training", "确认变量与设计域 → 域内采样并收集 LF/HF/测试数据 → WSL 训练。"
        )
        parameters = self.workflow.add_page("training", "parameters", "① 确认训练参数")
        simulation = self.workflow.add_page("training", "simulation", "② 采样与 CST 数据")
        training = self.workflow.add_page("training", "training_run", "③ 训练 MFSNN")
        self.workflow.add_group(
            "optimization", "加载或使用刚训练好的模型 → PSO 搜索 → CST HF 验证最优候选。"
        )
        prediction = self.workflow.add_page("optimization", "model", "模型加载与单点检查")
        optimization = self.workflow.add_page("optimization", "pso", "PSO 优化与 HF 验证")
        # Auxiliary tools are not stages of the design workflow. Keep their
        # controls alive so existing configuration and worker handlers work.
        self.tools_window = tk.Toplevel(self)
        self.tools_window.withdraw()
        self.tools_window.title("设置与检查")
        self.tools_window.geometry("1050x720")
        self.tools_window.protocol("WM_DELETE_WINDOW", self.tools_window.withdraw)
        self.tools_notebook = ttk.Notebook(self.tools_window)
        self.tools_notebook.pack(fill="both", expand=True, padx=10, pady=10)
        environment = ttk.Frame(self.tools_notebook, padding=12)
        fidelity = ttk.Frame(self.tools_notebook, padding=12)
        sensitivity = ttk.Frame(self.tools_notebook, padding=12)
        self.tools_notebook.add(environment, text="工作目录与运行环境")
        self.tools_notebook.add(fidelity, text="LF/HF 网格与校准")
        self.tools_notebook.add(sensitivity, text="高级：模型后敏感度复查")
        self._build_environment_tab(environment)
        self._build_parameters_tab(parameters)
        self.morris_screening_tab = self._make_screening_tab(self.workflow.stages["screening"])
        self.sensitivity_tab = SensitivityTab(sensitivity, self)
        self._build_simulation_tab(simulation)
        self._build_fidelity_tab(fidelity)
        self._build_training_tab(training)
        self._build_prediction_tab(prediction)
        self.optimization_tab = OptimizationTab(optimization, self)

    def _make_screening_tab(self, parent):
        return PaperScreeningTab(parent, self)

    def _show_tools(self, page=None):
        if page is not None:
            self.tools_notebook.select(page)
        self.tools_window.deiconify()
        self.tools_window.lift()

    def show_workflow_page(self, key):
        self.tools_window.withdraw()
        self.workflow.show(key)

    def _open_model_page(self):
        self.show_workflow_page("model")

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
            allowed = spec.get("design_variable_allowed", True)
            selected = tk.BooleanVar(value=bool(spec.get("selected")) and allowed)
            value = tk.StringVar(value=str(spec.get("value", "")))
            bounds = spec.get("bounds") or ("", "")
            lower = tk.StringVar(value=str(bounds[0]))
            upper = tk.StringVar(value=str(bounds[1]))
            ttk.Checkbutton(table, variable=selected, state="normal" if allowed else "disabled").grid(row=row, column=0, padx=8, pady=4)
            unit = f" ({spec.get('unit')})" if spec.get("unit") else ""
            ttk.Label(table, text=name + unit).grid(row=row, column=1, sticky="w", padx=6)
            ttk.Label(table, text=spec.get("description", ""), wraplength=270).grid(
                row=row, column=2, sticky="w", padx=6
            )
            source_label = ("数值设置（固定）" if not allowed else
                            "论文" if spec.get("source") == "paper" else "工程假设")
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
        ttk.Button(
            parent, text="保存训练参数 → 采样与 CST 数据", style="Accent.TButton",
            command=lambda: self._save_and_navigate("simulation"),
        ).pack(anchor="e", pady=(8, 0))

    def _save_and_navigate(self, page):
        if self._save_form():
            self.show_workflow_page(page)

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

        checks = ttk.LabelFrame(top, text="采集前检查", padding=12)
        checks.pack(side="left", fill="both", expand=True, padx=(6, 0))
        ttk.Label(checks, text=(
            "1. 检查环境，生成 LHS 任务。\n"
            "2. 构建预览，在 CST 中检查结构和端口后确认。\n"
            "3. 校准 LF/HF，再开始批量采集。\n"
            "4. 完成后直接进入训练，无需手动传输到 WSL。"
        ), justify="left").pack(anchor="w", pady=(0, 12))
        ttk.Button(checks, text="查看 LF/HF 网格设置", command=lambda: self._show_tools(1)).pack(anchor="w")
        ttk.Button(
            checks, text="数据已收集 → 训练 MFSNN", style="Accent.TButton",
            command=lambda: self._save_and_navigate("training_run"),
        ).pack(anchor="w", pady=(10, 0))

        actions = ttk.Frame(parent, padding=(0, 14, 0, 8))
        actions.pack(fill="x")
        ttk.Button(actions, text="1. 环境检查", command=lambda: self._start("doctor")).pack(side="left", padx=4)
        ttk.Button(actions, text="2. 生成任务", command=lambda: self._start("prepare")).pack(side="left", padx=4)
        ttk.Button(actions, text="3. 构建预览模型", command=lambda: self._start("build"), style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(actions, text="4. 确认模型正确", command=lambda: self._start("approve")).pack(side="left", padx=4)
        ttk.Button(actions, text="5. 保真度校准", command=lambda: self._start("calibrate"), style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(actions, text="6. 开始/续跑仿真", command=lambda: self._start("run"), style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(actions, text="停止", command=self._stop).pack(side="left", padx=4)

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

    def _build_environment_tab(self, parent):
        ttk.Label(parent, text="统一管理资源位置。已有配置、CST 工程和数据不会因为界面重构被删除。",
                  foreground="#52606d").pack(anchor="w", pady=(0, 10))
        paths = ttk.LabelFrame(parent, text="运行环境与资源目录", padding=10)
        paths.pack(fill="x")
        fields = (
            ("CST 安装目录", "cst_dir"),
            ("工作目录（建议非 C 盘）", "workspace"),
            ("传输方式", "transfer_mode"),
            ("共享目录", "shared_directory"),
            ("Linux 主机", "scp_host"),
            ("Linux 用户名", "scp_username"),
        )
        for row, args in enumerate(fields):
            self._field(paths, row, *args, width=50)
        ttk.Button(paths, text="选择…", command=self._choose_workspace).grid(row=1, column=2, padx=8)
        paths.columnconfigure(1, weight=1)
        self.workspace_summary = ttk.Label(paths, text="资源保存在所选工作目录", foreground="#52606d")
        self.workspace_summary.grid(row=6, column=0, columnspan=3, sticky="w", pady=8)
        ttk.Button(parent, text="保存设置", command=self._save_form).pack(anchor="w", pady=10)
        export = ttk.LabelFrame(parent, text="可选：独立 Linux 服务器 / 手动数据迁移", padding=10)
        export.pack(fill="x")
        ttk.Label(export, text="同机 WSL 训练不需要这一步；只有手动迁移或远程训练时才使用。").pack(anchor="w")
        actions = ttk.Frame(export)
        actions.pack(fill="x", pady=8)
        ttk.Button(actions, text="打包数据", command=lambda: self._start("package")).pack(side="left", padx=4)
        ttk.Button(actions, text="传入 Linux", command=lambda: self._start("transfer")).pack(side="left", padx=4)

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
        reference = calibration.get("reference_design", {})
        reference_text = ", ".join(
            f"{name}={float(value):g}" for name, value in reference.items()
        )
        ttk.Label(
            parent,
            text=(
                "当前通过条件：HF/LF 网格比 ≥ {mesh:g}，耗时比 ≥ {time:g}，"
                "Re/Im 相关性均 ≥ {corr:g}，HF 至少出现一次 ≤ {resonance:g} dB 的有效共振。"
                "超过 {count} 个设计时，未通过校准将阻止批量启动。"
                "{reference}"
            ).format(
                mesh=float(calibration["min_mesh_ratio"]),
                time=float(calibration["min_time_ratio"]),
                corr=float(calibration["min_correlation"]),
                resonance=float(calibration["max_hf_resonance_db"]),
                count=int(calibration["large_batch_threshold"]),
                reference=(f" 校准参考结构：{reference_text}。" if reference_text else ""),
            ),
            foreground="#1261a0",
            wraplength=900,
        ).pack(anchor="w", pady=(16, 0))
        ttk.Button(
            parent, text="返回数据采集", style="Accent.TButton",
            command=lambda: self.show_workflow_page("simulation"),
        ).pack(anchor="w", pady=12)

    def _build_training_tab(self, parent):
        ttk.Label(
            parent,
            text=(
                "仿真数据完成后，可在这里一键打包并调用 WSL2 中的 PyTorch 环境训练。"
                "训练完成后，新模型会自动连接，可直接进入第 3 步优化。"
            ),
            foreground="#52606d",
        ).pack(anchor="w", pady=(0, 10))

        settings = ttk.LabelFrame(
            parent, text="WSL 训练环境", style="Section.TLabelframe", padding=10
        )
        settings.pack(fill="x", pady=(0, 8))
        fields = (
            ("WSL 发行版", "train_wsl_distribution"),
            ("Linux 项目目录", "train_wsl_project_dir"),
            ("Linux Python 路径", "train_wsl_python_path"),
            ("Linux 训练工作区", "train_linux_workspace"),
            ("Windows 数据包", "train_package_path"),
        )
        for row, (label, key) in enumerate(fields):
            self._field(settings, row, label, key, width=66)
        ttk.Button(
            settings, text="选择数据包…", command=self._choose_training_package
        ).grid(row=4, column=2, padx=(8, 0), pady=4)
        settings.columnconfigure(1, weight=1)

        actions = ttk.Frame(parent)
        actions.pack(fill="x", pady=(2, 8))
        self.training_check_button = ttk.Button(
            actions, text="检查 WSL 训练环境", command=self._check_wsl_training
        )
        self.training_check_button.pack(side="left", padx=(0, 6))
        self.training_start_button = ttk.Button(
            actions,
            text="打包当前数据并开始训练",
            command=lambda: self._start_wsl_training(package_current=True),
            style="Accent.TButton",
        )
        self.training_start_button.pack(side="left", padx=6)
        ttk.Button(
            actions,
            text="使用已选数据包训练",
            command=lambda: self._start_wsl_training(package_current=False),
        ).pack(side="left", padx=6)
        self.training_stop_button = ttk.Button(
            actions, text="停止训练", command=self._stop_wsl_training, state="disabled"
        )
        self.training_stop_button.pack(side="left", padx=6)
        ttk.Button(actions, text="进入最优解搜索 →", command=lambda: self.show_workflow_page("pso")).pack(side="right")

        self.training_status = ttk.Label(parent, text="尚未开始训练", foreground="#1261a0")
        self.training_status.pack(anchor="w")
        self.training_progress = ttk.Progressbar(parent, mode="indeterminate")
        self.training_progress.pack(fill="x", pady=(5, 8))
        log_frame = ttk.LabelFrame(
            parent, text="训练日志", style="Section.TLabelframe", padding=6
        )
        log_frame.pack(fill="both", expand=True)
        self.training_log_text = tk.Text(
            log_frame, height=16, wrap="word", font=("Consolas", 9), state="disabled"
        )
        scrollbar = ttk.Scrollbar(
            log_frame, orient="vertical", command=self.training_log_text.yview
        )
        self.training_log_text.configure(yscrollcommand=scrollbar.set)
        self.training_log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _build_prediction_tab(self, parent):
        connection = ttk.LabelFrame(
            parent, text="WSL 模型后端", style="Section.TLabelframe", padding=10
        )
        connection.pack(fill="x", pady=(0, 8))
        fields = (
            ("WSL 发行版", "wsl_distribution"),
            ("Linux 项目目录", "wsl_project_dir"),
            ("Linux Python 路径", "wsl_python_path"),
            ("Linux .pt 模型路径", "wsl_model_path"),
        )
        for row, (label, key) in enumerate(fields):
            self._field(connection, row, label, key, width=62)
        ttk.Button(connection, text="浏览 WSL 模型…", command=self._browse_wsl_model).grid(
            row=3, column=2, padx=(8, 0), pady=4
        )
        ttk.Button(
            connection,
            text="连接并读取模型",
            command=self._load_wsl_model,
            style="Accent.TButton",
        ).grid(row=0, column=2, rowspan=3, padx=(8, 0), pady=4, sticky="nsew")
        connection.columnconfigure(1, weight=1)
        self.prediction_model_summary = ttk.Label(
            connection,
            text="模型尚未连接。Windows 将调用 WSL 中现有的 PyTorch 环境，不复制模型。",
            foreground="#52606d",
        )
        self.prediction_model_summary.grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(8, 0)
        )

        middle = ttk.Frame(parent)
        middle.pack(fill="x", pady=(0, 8))
        inputs = ttk.LabelFrame(
            middle, text="模型输入参数", style="Section.TLabelframe", padding=10
        )
        inputs.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.prediction_inputs_frame = ttk.Frame(inputs)
        self.prediction_inputs_frame.pack(fill="x")
        ttk.Label(
            self.prediction_inputs_frame,
            text="连接模型后将自动显示训练时使用的参数和允许范围。",
            foreground="#52606d",
        ).pack(anchor="w")

        actions = ttk.LabelFrame(
            middle, text="预测与验证", style="Section.TLabelframe", padding=10
        )
        actions.pack(side="left", fill="y", padx=(6, 0))
        self.sync_prediction_button = ttk.Button(
            actions, text="读取论文参数页数值", command=self._sync_prediction_inputs, state="disabled"
        )
        self.sync_prediction_button.pack(fill="x", pady=3)
        self.run_prediction_button = ttk.Button(
            actions, text="生成 MFSNN 预测", command=self._run_wsl_prediction, state="disabled",
            style="Accent.TButton",
        )
        self.run_prediction_button.pack(fill="x", pady=3)
        self.validate_prediction_button = ttk.Button(
            actions, text="运行 HF CST 并对比", command=self._run_hf_prediction_validation,
            state="disabled", style="Accent.TButton",
        )
        self.validate_prediction_button.pack(fill="x", pady=3)
        ttk.Button(actions, text="打开结果目录", command=self._open_prediction_directory).pack(
            fill="x", pady=3
        )

        self.prediction_result_summary = ttk.Label(
            parent, text="等待模型预测", foreground="#1261a0"
        )
        self.prediction_result_summary.pack(anchor="w", pady=(0, 6))
        self.prediction_plot_host = ttk.Frame(parent)
        self.prediction_plot_host.pack(fill="both", expand=True)

    def _load_into_form(self):
        c = self.config_data
        windows_workspace = str(c["project"].get("workspace", "")).strip()
        workspace_name = Path(windows_workspace).name if windows_workspace else "ann_cpw"
        default_linux_workspace = f"/home/pota/mfsnn-data/{workspace_name}"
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
            "wsl_distribution": self.app_settings.get("wsl_distribution", "CentOS8"),
            "wsl_project_dir": self.app_settings.get(
                "wsl_project_dir", "/home/pota/mfsnn-antenna-surrogate"
            ),
            "wsl_python_path": self.app_settings.get(
                "wsl_python_path",
                "/mnt/c/Users/Administrator/Documents/ChatGPT/ann/.venv-linux/bin/python",
            ),
            "wsl_model_path": self.app_settings.get(
                "wsl_model_path",
                "/home/pota/mfsnn-data/ann_cpw/training/outputs/mfsnn_model.pt",
            ),
            "train_wsl_distribution": self.app_settings.get(
                "train_wsl_distribution",
                self.app_settings.get("wsl_distribution", "CentOS8"),
            ),
            "train_wsl_project_dir": self.app_settings.get(
                "train_wsl_project_dir",
                self.app_settings.get(
                    "wsl_project_dir", "/home/pota/mfsnn-antenna-surrogate"
                ),
            ),
            "train_wsl_python_path": self.app_settings.get(
                "train_wsl_python_path",
                self.app_settings.get(
                    "wsl_python_path",
                    "/mnt/c/Users/Administrator/Documents/ChatGPT/ann/.venv-linux/bin/python",
                ),
            ),
            "train_linux_workspace": self.app_settings.get(
                "train_linux_workspace", default_linux_workspace
            ),
            "train_package_path": self.app_settings.get("train_package_path", ""),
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
            # Invalid form entries must not partially mutate the active
            # experiment while another page still reads its configuration.
            c = copy.deepcopy(self.config_data)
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
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请先停止并等待当前任务结束，再切换实验配置。")
            return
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
            self.model_predictor = None
            self.model_metadata = None
            self.prediction_frame = None
            self.prediction_parameters = None
            self.prediction_output_path = None
            if self._parameter_scroll_job is not None:
                self.after_cancel(self._parameter_scroll_job)
                self._parameter_scroll_job = None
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
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请先停止并等待当前任务结束，再切换工作目录。")
            return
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

    def _training_settings(self):
        return WSLTrainingSettings(
            distribution=self.variables["train_wsl_distribution"].get().strip(),
            project_dir=self.variables["train_wsl_project_dir"].get().strip(),
            python_path=self.variables["train_wsl_python_path"].get().strip(),
            workspace=self.variables["train_linux_workspace"].get().strip(),
        ).validate()

    def _choose_training_package(self):
        workspace = self.variables.get("workspace")
        initial = Path.home()
        if workspace and workspace.get().strip() and Path(workspace.get().strip()).is_absolute():
            initial = Path(workspace.get().strip()) / "data" / "packages"
        path = filedialog.askopenfilename(
            title="选择 CST 训练数据包",
            initialdir=str(initial),
            filetypes=[("MFSNN 数据包", "*.tar.gz"), ("所有文件", "*.*")],
        )
        if path:
            self.variables["train_package_path"].set(str(Path(path).resolve()))
            self._write_settings(self.config_path, self.variables["workspace"].get().strip())

    def _set_training_running(self, running, message):
        self.training_status.configure(text=message)
        self.training_check_button.configure(state="disabled" if running else "normal")
        self.training_start_button.configure(state="disabled" if running else "normal")
        self.training_stop_button.configure(state="normal" if running else "disabled")
        if running:
            self.training_progress.start(12)
        else:
            self.training_progress.stop()

    def _check_wsl_training(self):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前操作结束。")
            return
        try:
            settings = self._training_settings()
        except Exception as error:
            messagebox.showerror("训练配置错误", str(error))
            return
        self.wsl_trainer = WSLTrainer(
            settings, log_callback=lambda message: self.events.put(("training_log", message))
        )
        self._set_training_running(True, "正在检查 WSL、PyTorch 和 GPU 环境…")
        self.worker_thread = threading.Thread(target=self._work_check_wsl_training, daemon=True)
        self.worker_thread.start()

    def _work_check_wsl_training(self):
        try:
            details = self.wsl_trainer.check_environment()
            self.events.put(("training_check_complete", details))
        except Exception:
            self.events.put(("training_error", traceback.format_exc()))

    def _start_wsl_training(self, package_current):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前操作结束。")
            return
        if not self._save_form():
            return
        try:
            settings = self._training_settings()
            package_path = None
            if package_current:
                layout = workspace_layout(self.config_data)
                dataset_summary = validate_training_datasets(
                    self.config_data, layout["datasets"]
                )
                self.events.put(
                    (
                        "training_log",
                        "数据完整性检查通过："
                        + ", ".join(
                            f"{name}={count} designs"
                            for name, count in dataset_summary.items()
                        ),
                    )
                )
            else:
                package_path = Path(self.variables["train_package_path"].get().strip())
                if not package_path.is_file():
                    raise FileNotFoundError("请先选择有效的 .tar.gz 数据包")
            self.controller = CampaignController(
                self.config_data,
                progress_callback=lambda message, current, total: self.events.put(
                    ("progress", message, current, total)
                ),
                log_callback=lambda message: self.events.put(("training_log", message)),
            )
            self.wsl_trainer = WSLTrainer(
                settings,
                log_callback=lambda message: self.events.put(("training_log", message)),
            )
        except Exception as error:
            messagebox.showerror("无法开始训练", str(error))
            return
        self._write_settings(self.config_path, self.variables["workspace"].get().strip())
        self._set_training_running(True, "准备训练数据…")
        self.worker_thread = threading.Thread(
            target=self._work_wsl_training,
            args=(package_current, package_path),
            daemon=True,
        )
        self.worker_thread.start()

    def _work_wsl_training(self, package_current, package_path):
        try:
            if package_current:
                self.events.put(("training_stage", "正在打包当前 CST 数据…"))
                package_path = self.controller.package()
            self.events.put(("training_stage", "正在 WSL 中导入数据并训练 MFSNN…"))
            if self.config_data.get("model_domain"):
                result = self.wsl_trainer.train(package_path, required_features=("paper_affine_v1",))
            else:
                result = self.wsl_trainer.train(package_path)
            predictor = WSLModelPredictor(
                self.wsl_trainer.settings.distribution,
                self.wsl_trainer.settings.project_dir,
                result.model_path,
                self.wsl_trainer.settings.python_path,
            )
            metadata = predictor.inspect_model()
            self.events.put(("training_complete", result, predictor, metadata))
        except Exception:
            self.events.put(("training_error", traceback.format_exc()))

    def _stop_wsl_training(self):
        if self.wsl_trainer:
            self.training_status.configure(text="正在停止训练…")
            self.wsl_trainer.request_stop()

    def _append_training_log(self, message):
        self.training_log_text.configure(state="normal")
        self.training_log_text.insert("end", str(message) + "\n")
        line_count = int(self.training_log_text.index("end-1c").split(".")[0])
        if line_count > 4000:
            self.training_log_text.delete("1.0", f"{line_count - 3500}.0")
        self.training_log_text.see("end")
        self.training_log_text.configure(state="disabled")

    def _browse_wsl_model(self):
        distribution = self.variables["wsl_distribution"].get().strip() or "CentOS8"
        initial = f"\\\\wsl.localhost\\{distribution}\\home"
        path = filedialog.askopenfilename(
            title="选择 WSL 中的 MFSNN 模型",
            initialdir=initial,
            filetypes=[("PyTorch 模型", "*.pt"), ("所有文件", "*.*")],
        )
        if not path:
            return
        linux_path = unc_model_path_to_linux(path, distribution)
        if not linux_path:
            messagebox.showerror(
                "模型路径无法转换",
                "请选择 \\\\wsl.localhost\\发行版\\... 或 \\\\wsl$\\发行版\\... 下的模型。",
            )
            return
        self.variables["wsl_model_path"].set(linux_path)

    def _load_wsl_model(self):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前操作结束。")
            return
        try:
            predictor = WSLModelPredictor(
                self.variables["wsl_distribution"].get(),
                self.variables["wsl_project_dir"].get(),
                self.variables["wsl_model_path"].get(),
                self.variables["wsl_python_path"].get(),
            )
        except Exception as error:
            messagebox.showerror("模型配置错误", str(error))
            return
        self.prediction_model_summary.configure(text="正在连接 WSL 并读取模型信息…")
        self.worker_thread = threading.Thread(
            target=self._work_load_wsl_model, args=(predictor,), daemon=True
        )
        self.worker_thread.start()

    def _work_load_wsl_model(self, predictor):
        try:
            self.events.put(("wsl_model_loaded", predictor, predictor.inspect_model()))
        except Exception:
            self.events.put(("error", traceback.format_exc()))

    def _render_prediction_inputs(self):
        for child in self.prediction_inputs_frame.winfo_children():
            child.destroy()
        self.prediction_inputs = {}
        headers = ("参数", "输入值", "模型训练范围")
        for column, label in enumerate(headers):
            ttk.Label(
                self.prediction_inputs_frame,
                text=label,
                font=("Microsoft YaHei UI", 9, "bold"),
            ).grid(row=0, column=column, sticky="w", padx=6, pady=(0, 6))
        for row, name in enumerate(self.model_metadata["design_columns"], start=1):
            value = tk.StringVar()
            self.prediction_inputs[name] = value
            ttk.Label(self.prediction_inputs_frame, text=name).grid(
                row=row, column=0, sticky="w", padx=6, pady=3
            )
            ttk.Entry(self.prediction_inputs_frame, textvariable=value, width=18).grid(
                row=row, column=1, sticky="ew", padx=6, pady=3
            )
            limits = self.model_metadata.get("bounds", {}).get(name)
            text = "未记录" if not limits else f"[{limits[0]:g}, {limits[1]:g}]"
            ttk.Label(self.prediction_inputs_frame, text=text, foreground="#52606d").grid(
                row=row, column=2, sticky="w", padx=6, pady=3
            )
        self.prediction_inputs_frame.columnconfigure(1, weight=1)
        self._sync_prediction_inputs(show_error=False)

    def _sync_prediction_inputs(self, show_error=True):
        if not self.model_metadata:
            return
        selected = [
            name for name, row in self.parameter_rows.items() if row["selected"].get()
        ]
        expected = list(self.model_metadata["design_columns"])
        if selected != expected:
            if show_error:
                messagebox.showerror(
                    "参数不兼容", f"模型需要 {expected}，论文参数页当前选择 {selected}"
                )
            return
        for name in expected:
            self.prediction_inputs[name].set(self.parameter_rows[name]["value"].get())

    def _collect_prediction_parameters(self):
        if not self.model_metadata:
            raise RuntimeError("请先连接并读取模型")
        values = {}
        for name, variable in self.prediction_inputs.items():
            raw = variable.get().strip()
            if not raw:
                raise ValueError(f"请输入参数 {name}")
            values[name] = float(raw)
        return validate_model_parameters(self.model_metadata, values)

    def _run_wsl_prediction(self):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前操作结束。")
            return
        if not self.model_predictor or not self.model_metadata:
            messagebox.showerror("尚未连接模型", "请先点击“连接并读取模型”。")
            return
        if not self._save_form():
            return
        try:
            validate_model_config(self.model_metadata, self.config_data)
            parameters = self._collect_prediction_parameters()
            output_dir = workspace_layout(self.config_data)["predictions"]
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"prediction_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        except Exception as error:
            messagebox.showerror("无法预测", str(error))
            return
        self.prediction_result_summary.configure(text="正在调用 WSL 模型预测…")
        self.worker_thread = threading.Thread(
            target=self._work_wsl_prediction,
            args=(parameters, output_path),
            daemon=True,
        )
        self.worker_thread.start()

    def _work_wsl_prediction(self, parameters, output_path):
        try:
            frame = self.model_predictor.predict(parameters, output_path)
            self.events.put(("prediction_ready", frame, parameters, output_path))
        except Exception:
            self.events.put(("error", traceback.format_exc()))

    def _run_hf_prediction_validation(self):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前操作结束。")
            return
        if self.prediction_frame is None or not self.prediction_parameters:
            messagebox.showerror("尚无预测", "请先生成一次 MFSNN 预测。")
            return
        if not self._save_form():
            return
        try:
            validate_model_config(self.model_metadata, self.config_data)
            self.controller = CampaignController(
                self.config_data,
                progress_callback=lambda message, current, total: self.events.put(
                    ("progress", message, current, total)
                ),
                log_callback=lambda message: self.events.put(("log", message)),
            )
        except Exception as error:
            messagebox.showerror("无法启动 CST 验证", str(error))
            return
        self.prediction_result_summary.configure(text="正在运行同参数 HF CST 验证…")
        self.worker_thread = threading.Thread(
            target=self._work_hf_prediction_validation, daemon=True
        )
        self.worker_thread.start()

    def _work_hf_prediction_validation(self):
        try:
            result = self.controller.validate_prediction(self.prediction_parameters)
            self.events.put(("prediction_validation_ready", result))
        except Exception:
            self.events.put(("error", traceback.format_exc()))

    def _open_prediction_directory(self):
        try:
            target = workspace_layout(self.config_data)["predictions"]
            target.mkdir(parents=True, exist_ok=True)
            os.startfile(str(target))
        except Exception as error:
            messagebox.showerror("无法打开目录", str(error))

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
        # Moving/resizing the native window must win over non-critical progress
        # updates. Worker events remain safely queued and are handled at rest.
        if self._window_interaction_active:
            self.after(90, self._poll_events)
            return
        logs = []
        training_logs = []
        sensitivity_logs = []
        morris_logs = []
        optimization_logs = []
        latest_progress = None
        latest_optimization_progress = None
        latest_sensitivity_progress = None
        latest_morris_progress = None
        deadline = time.perf_counter() + 0.012
        processed = 0
        try:
            while processed < 100 and time.perf_counter() < deadline:
                event = self.events.get_nowait()
                processed += 1
                if event[0] == "log":
                    logs.append(str(event[1]))
                elif event[0] == "training_log":
                    training_logs.append(str(event[1]))
                elif event[0] == "training_stage":
                    self.training_status.configure(text=str(event[1]))
                elif event[0] == "training_check_complete":
                    details = event[1]
                    device = str(details.get("device", "unknown")).upper()
                    torch_version = details.get("torch_version", "unknown")
                    self._set_training_running(
                        False,
                        f"WSL 训练环境正常 · PyTorch {torch_version} · 设备 {device}",
                    )
                    self._write_settings(
                        self.config_path, self.variables["workspace"].get().strip()
                    )
                    messagebox.showinfo(
                        "环境检查",
                        f"WSL、训练程序和 PyTorch 均可正常调用。\n\n"
                        f"PyTorch：{torch_version}\n训练设备：{device}",
                    )
                elif event[0] == "training_complete":
                    result, predictor, metadata = event[1], event[2], event[3]
                    self.variables["train_package_path"].set(str(result.package_path))
                    self.variables["wsl_distribution"].set(
                        self.variables["train_wsl_distribution"].get().strip()
                    )
                    self.variables["wsl_project_dir"].set(
                        self.variables["train_wsl_project_dir"].get().strip()
                    )
                    self.variables["wsl_python_path"].set(
                        self.variables["train_wsl_python_path"].get().strip()
                    )
                    self.variables["wsl_model_path"].set(result.model_path)
                    rmse = metadata.get("validation_rmse")
                    mae = metadata.get("validation_mae")
                    metric_text = ""
                    if rmse is not None and mae is not None:
                        metric_text = f" · RMSE={float(rmse):.6f} · MAE={float(mae):.6f}"
                    self._set_training_running(False, f"训练完成{metric_text} · 模型已自动连接到优化模块")
                    self._write_settings(
                        self.config_path, self.variables["workspace"].get().strip()
                    )
                    self.events.put(("wsl_model_loaded", predictor, metadata))
                    messagebox.showinfo(
                        "MFSNN 训练完成",
                        f"模型：{result.model_path}\n{metric_text.lstrip(' · ')}\n\n"
                        "现在可进入第 3 步：模型加载与单点检查，或 PSO 优化与 HF 验证。",
                    )
                elif event[0] == "training_error":
                    self._set_training_running(False, "训练未完成，请查看日志最后一行")
                    training_logs.append(str(event[1]))
                    messagebox.showerror("训练未完成", str(event[1]).splitlines()[-1])
                elif event[0] == "progress":
                    latest_progress = event
                elif event[0] == "wsl_model_loaded":
                    self.model_predictor = event[1]
                    self.model_metadata = event[2]
                    self._render_prediction_inputs()
                    self.sync_prediction_button.configure(state="normal")
                    self.run_prediction_button.configure(state="normal")
                    names = ", ".join(self.model_metadata["design_columns"])
                    frequency = self.model_metadata["frequency"]
                    self.prediction_model_summary.configure(
                        text=(
                            f"已连接：{names} · {frequency['start_ghz']:g}–"
                            f"{frequency['stop_ghz']:g} GHz · "
                            f"{frequency['export_points']} 频点"
                        ),
                        foreground="#1261a0",
                    )
                    self._write_settings(
                        self.config_path, self.variables["workspace"].get().strip()
                    )
                    self._append_log(
                        f"WSL 模型已读取：{self.variables['wsl_model_path'].get().strip()}"
                    )
                    if self.optimization_tab:
                        self.optimization_tab.model_loaded(self.model_metadata)
                    if self.sensitivity_tab:
                        self.sensitivity_tab.model_loaded(self.model_metadata)
                elif event[0] == "sensitivity":
                    if self.sensitivity_tab:
                        if event[1] == "log":
                            sensitivity_logs.append(str(event[2]))
                        elif event[1] == "progress":
                            latest_sensitivity_progress = event[2]
                        else:
                            if sensitivity_logs:
                                self.sensitivity_tab.append_log_batch(sensitivity_logs)
                                sensitivity_logs.clear()
                            if latest_sensitivity_progress is not None:
                                self.sensitivity_tab.handle_event(
                                    "progress", latest_sensitivity_progress
                                )
                                latest_sensitivity_progress = None
                            self.sensitivity_tab.handle_event(event[1], event[2])
                elif event[0] == "morris":
                    if self.morris_screening_tab:
                        if event[1] in ("log", "domain_log"):
                            morris_logs.append(str(event[2]))
                        elif event[1] in ("progress", "domain_progress"):
                            latest_morris_progress = (event[1], event[2])
                        else:
                            if morris_logs:
                                self.morris_screening_tab.append_log_batch(morris_logs)
                                morris_logs.clear()
                            if latest_morris_progress is not None:
                                self.morris_screening_tab.handle_event(
                                    *latest_morris_progress
                                )
                                latest_morris_progress = None
                            self.morris_screening_tab.handle_event(event[1], event[2])
                elif event[0] == "optimization":
                    if self.optimization_tab:
                        if event[1] == "log":
                            optimization_logs.append(str(event[2]))
                        elif event[1] == "progress":
                            latest_optimization_progress = event[2]
                        else:
                            if optimization_logs:
                                self.optimization_tab.append_log_batch(optimization_logs)
                                optimization_logs.clear()
                            if latest_optimization_progress is not None:
                                self.optimization_tab.handle_event(
                                    "progress", latest_optimization_progress
                                )
                                latest_optimization_progress = None
                            self.optimization_tab.handle_event(event[1], event[2])
                elif event[0] == "prediction_ready":
                    self.prediction_frame = event[1]
                    self.prediction_parameters = event[2]
                    self.prediction_output_path = Path(event[3])
                    image_path = self.prediction_output_path.with_suffix(".png")
                    self._plot_model_prediction(self.prediction_frame, None, image_path)
                    self.validate_prediction_button.configure(state="normal")
                    self.prediction_result_summary.configure(
                        text=f"预测完成 · {len(self.prediction_frame)} 频点 · {self.prediction_output_path}"
                    )
                    self._append_log(f"MFSNN 预测：{self.prediction_output_path}")
                elif event[0] == "prediction_validation_ready":
                    try:
                        self._finish_prediction_validation(event[1])
                    except Exception:
                        detail = traceback.format_exc()
                        self.prediction_result_summary.configure(text="CST 对比处理失败")
                        self._append_log(detail)
                        messagebox.showerror("CST 对比处理失败", detail.splitlines()[-1])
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
        if training_logs:
            self._append_training_log("\n".join(training_logs))
        if sensitivity_logs and self.sensitivity_tab:
            self.sensitivity_tab.append_log_batch(sensitivity_logs)
        if morris_logs and self.morris_screening_tab:
            self.morris_screening_tab.append_log_batch(morris_logs)
        if optimization_logs and self.optimization_tab:
            self.optimization_tab.append_log_batch(optimization_logs)
        if latest_progress:
            _, message, current, total = latest_progress
            self.progress.configure(maximum=total, value=current)
            self.status_label.configure(text=f"{message} · {current}/{total}")
        if latest_optimization_progress and self.optimization_tab:
            self.optimization_tab.handle_event("progress", latest_optimization_progress)
        if latest_sensitivity_progress and self.sensitivity_tab:
            self.sensitivity_tab.handle_event("progress", latest_sensitivity_progress)
        if latest_morris_progress and self.morris_screening_tab:
            self.morris_screening_tab.handle_event(*latest_morris_progress)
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
            payload = self._read_settings()
            payload.update({
                "schema_version": 1,
                "last_config": str(Path(config_path).resolve()),
                "last_workspace": str(workspace),
            })
            for key in (
                "wsl_distribution",
                "wsl_project_dir",
                "wsl_python_path",
                "wsl_model_path",
                "train_wsl_distribution",
                "train_wsl_project_dir",
                "train_wsl_python_path",
                "train_linux_workspace",
                "train_package_path",
            ):
                if key in self.variables:
                    payload[key] = self.variables[key].get().strip()
            with self.settings_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            self.app_settings = payload
        except OSError as error:
            self._append_log(f"无法记住启动设置：{error}")

    def _plot_model_prediction(self, prediction, comparison=None, output_path=None):
        import numpy as np
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        frame = prediction.sort_values("frequency")
        frequency = frame["frequency"].to_numpy(dtype=float)
        pred_real = frame["PredReS11"].to_numpy(dtype=float)
        pred_imag = frame["PredImS11"].to_numpy(dtype=float)
        pred_db = 20.0 * np.log10(np.maximum(np.hypot(pred_real, pred_imag), 1e-12))
        for child in self.prediction_plot_host.winfo_children():
            child.destroy()
        figure = Figure(figsize=(9.5, 6.5), dpi=100)
        axes = figure.subplots(3, 1, sharex=True)
        axes[0].plot(frequency, pred_real, "--", color="#1261a0", label="MFSNN")
        axes[1].plot(frequency, pred_imag, "--", color="#d1495b", label="MFSNN")
        axes[2].plot(frequency, pred_db, "--", color="#258039", label="MFSNN")
        if comparison is not None:
            actual = comparison.sort_values("frequency")
            axes[0].plot(actual["frequency"], actual["CSTReS11"], color="#111111", label="HF CST")
            axes[1].plot(actual["frequency"], actual["CSTImS11"], color="#111111", label="HF CST")
            axes[2].plot(actual["frequency"], actual["CSTAbsS11dB"], color="#111111", label="HF CST")
        axes[2].axhline(-10.0, color="#777777", linestyle=":", label="-10 dB")
        for axis, ylabel in zip(axes, ("Re(S11)", "Im(S11)", "|S11| (dB)")):
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
            axis.legend(loc="best")
        axes[2].set_xlabel("Frequency (GHz)")
        parameter_text = ", ".join(
            f"{name}={value:g}" for name, value in (self.prediction_parameters or {}).items()
        )
        figure.suptitle(f"MFSNN prediction{' vs HF CST' if comparison is not None else ''}\n{parameter_text}")
        figure.tight_layout()
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output_path, dpi=180, bbox_inches="tight")
        self.prediction_canvas = FigureCanvasTkAgg(figure, master=self.prediction_plot_host)
        debounce_matplotlib_resize(self.prediction_canvas)
        self.prediction_canvas.draw()
        self.prediction_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _finish_prediction_validation(self, result):
        import pandas as pd

        cst_frame = pd.read_csv(result["s11_csv"])
        comparison, metrics = compare_prediction_to_cst(self.prediction_frame, cst_frame)
        output_dir = workspace_layout(self.config_data)["validation"] / result["task_id"]
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_path = output_dir / "prediction_vs_cst.csv"
        metrics_path = output_dir / "metrics.json"
        image_path = output_dir / "prediction_vs_cst.png"
        comparison.to_csv(comparison_path, index=False)
        report = {
            **metrics,
            "parameters": self.prediction_parameters,
            "model_path": self.variables["wsl_model_path"].get().strip(),
            "prediction_csv": str(self.prediction_output_path),
            "cst_csv": result["s11_csv"],
            "cst_project": result.get("project_path"),
        }
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        self._plot_model_prediction(self.prediction_frame, comparison, image_path)
        self.prediction_result_summary.configure(
            text=(
                f"HF CST 对比完成 · RMSE={metrics['rmse']:.5f} · "
                f"MAE={metrics['mae']:.5f} · 谐振误差={metrics['resonance_error_ghz']:.4f} GHz"
            )
        )
        self._append_log(f"预测与 CST 对比报告：{metrics_path}")
        messagebox.showinfo(
            "MFSNN 与 HF CST 对比完成",
            f"RMSE：{metrics['rmse']:.6f}\n"
            f"MAE：{metrics['mae']:.6f}\n"
            f"谐振频率误差：{metrics['resonance_error_ghz']:.6f} GHz\n\n"
            f"-10 dB 最大带宽误差：{metrics['minus10db_bandwidth_error_ghz']:.6f} GHz\n\n"
            f"结果目录：{output_dir}",
        )

def launch(config_path: Union[str, Path], prompt_on_start: bool = False):
    app = CSTCampaignApp(config_path, prompt_on_start=prompt_on_start)
    app.mainloop()
