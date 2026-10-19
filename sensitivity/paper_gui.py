"""Paper-based precursor UI: joint-direction FGSA, then quality/PCA domain."""

from dataclasses import asdict
import copy
import json
import os
import threading
import traceback
import math
import tkinter as tk
from tkinter import ttk, messagebox

from shared.config import parameter_catalog
from windows_cst_runner.workflow import AdvancedSection
from .paper_controller import PaperDomainController, PaperDomainSettings


class PaperScreeningTab:
    def __init__(self, parent, app):
        self.app = app
        self.controller = None
        self.fgsa_result = None
        self.domain_result = None
        self.fgsa_signature = None
        self.domain_signature = None
        self.pending_signature = None
        self.active_operation = ""
        self.parameter_rows = {}
        saved = app.config_data.get("paper_domain", {})
        defaults = asdict(PaperDomainSettings())
        self.variables = {key: tk.StringVar(value=str(saved.get(key, value))) for key, value in defaults.items()}
        self.steps = ttk.Notebook(parent)
        self.steps.pack(fill="both", expand=True)
        self.screening_page, self.range_page = ttk.Frame(self.steps, padding=8), ttk.Frame(self.steps, padding=8)
        self.steps.add(self.screening_page, text="① FGSA联合方向降维")
        self.steps.add(self.range_page, text="② 性能筛选与PCA约束")
        app.workflow.groups["screening"] = self.steps
        app.workflow.pages["sensitive_parameters"] = ("screening", self.screening_page)
        app.workflow.pages["range_search"] = ("screening", self.range_page)
        self._build_first()
        self._build_second()
        for variable in self.variables.values():
            variable.trace_add("write", self._changed)
        for row in self.parameter_rows.values():
            for variable in row.values():
                variable.trace_add("write", self._changed)

    def _scroll_setup(self, host):
        canvas = tk.Canvas(host, width=450, highlightthickness=0)
        scroll = ttk.Scrollbar(host, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        setup = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=setup, anchor="nw")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        setup.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        return setup, canvas

    def _bind_scroll(self, widget, canvas):
        widget.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-int(event.delta/120), "units"), add="+")
        for child in widget.winfo_children():
            self._bind_scroll(child, canvas)

    def _field(self, frame, index, label, key, choices=None):
        ttk.Label(frame, text=label).grid(row=index, column=0, sticky="w", pady=3)
        widget = (ttk.Combobox(frame, textvariable=self.variables[key], values=choices, state="readonly", width=16)
                  if choices else ttk.Entry(frame, textvariable=self.variables[key], width=16))
        widget.grid(row=index, column=1, sticky="ew", padx=8, pady=3)
        frame.columnconfigure(1, weight=1)

    def _log_box(self, parent, title):
        box = ttk.LabelFrame(parent, text=title, padding=4)
        box.pack(fill="both", expand=True, pady=(6, 0))
        text = tk.Text(box, state="disabled", wrap="word", font=("Consolas", 8))
        scroll = ttk.Scrollbar(box, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return text

    def _build_first(self):
        ttk.Label(self.screening_page, text=(
            "无需代理模型：初始范围内LHS仿真 → 近邻响应差重定位矩阵 → 谱分解 → 保留主要联合方向。\n"
            "所有勾选尺寸共同参与，降维不是删除几个参数；0.9是谱指标阈值，不是最优解覆盖概率。"
        ), foreground="#1261a0", wraplength=1120).pack(anchor="w", pady=(0, 6))
        panes = ttk.Panedwindow(self.screening_page, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes, padding=(8, 0, 0, 0))
        panes.add(left, weight=3)
        panes.add(right, weight=3)
        left, self.first_canvas = self._scroll_setup(left)
        box = ttk.LabelFrame(left, text="初始参数范围（配置提供，不查询材料市场）", padding=6)
        box.pack(fill="both", expand=True)
        canvas = tk.Canvas(box, height=270, highlightthickness=0)
        scroll = ttk.Scrollbar(box, orient="vertical", command=canvas.yview)
        host = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=host, anchor="nw")
        host.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        for col, title in enumerate(("参与", "参数", "代表值", "下界", "上界")):
            ttk.Label(host, text=title).grid(row=0, column=col, padx=4)
        for i, (name, spec) in enumerate(parameter_catalog(self.app.config_data).items(), 1):
            allowed = spec.get("design_variable_allowed", True)
            value = float(spec["value"])
            bounds = spec.get("screening_bounds") or spec.get("bounds") or (
                (.8*value, 1.2*value) if value > 0 else (value-1, value+1))
            row = {"active": tk.BooleanVar(value=allowed and bool(spec.get("screening_default", spec.get("selected", False)))),
                   "baseline": tk.StringVar(value=f"{value:g}"),
                   "lower": tk.StringVar(value=f"{float(bounds[0]):g}"), "upper": tk.StringVar(value=f"{float(bounds[1]):g}")}
            self.parameter_rows[name] = row
            ttk.Checkbutton(host, variable=row["active"], state="normal" if allowed else "disabled").grid(row=i, column=0)
            ttk.Label(host, text=name if allowed else name+"（数值固定）").grid(row=i, column=1, sticky="w")
            for col, key in enumerate(("baseline", "lower", "upper"), 2):
                ttk.Entry(host, textvariable=row[key], width=10).grid(row=i, column=col, padx=4, pady=2)
        settings = ttk.LabelFrame(left, text="FGSA设置与分析频段", padding=6)
        settings.pack(fill="x", pady=6)
        for i, item in enumerate((("初始仿真样本 Ns", "fgsa_samples", None),
                                  ("保留谱因子 Cmin", "threshold", None),
                                  ("保真度（默认HF）", "fidelity", ["hf", "lf"]),
                                  ("起始频率 GHz", "start_ghz", None), ("终止频率 GHz", "stop_ghz", None),
                                  ("随机种子", "seed", None))):
            self._field(settings, i, *item)
        actions = ttk.Frame(left)
        actions.pack(fill="x")
        for i, (label, op) in enumerate((("1.生成FGSA任务", "prepare_fgsa"), ("2.构建预览模型", "preview"),
                                       ("3.确认模型正确", "approve"), ("4.开始/续跑FGSA", "run_fgsa"),
                                       ("分析已有FGSA", "analyze_fgsa"))):
            ttk.Button(actions, text=label, command=lambda op=op: self._start(op)).grid(row=i//3, column=i%3, sticky="ew", padx=2, pady=3)
        for i in range(3):
            actions.columnconfigure(i, weight=1)
        self.stop_button = ttk.Button(actions, text="停止", command=self.stop, state="disabled")
        self.stop_button.grid(row=1, column=2, sticky="ew")
        self.status = ttk.Label(left, text="先确认初始参数与范围", foreground="#1261a0", wraplength=520)
        self.status.pack(fill="x", pady=5)
        self.progress = ttk.Progressbar(left)
        self.progress.pack(fill="x")
        bar = ttk.Frame(right)
        bar.pack(fill="x")
        self.next_button = ttk.Button(bar, text="进入第二步：性能筛选 →", command=self.enter_range_search, state="disabled")
        self.next_button.pack(side="left")
        ttk.Button(bar, text="结果目录", command=self.open_results).pack(side="left", padx=6)
        self.spectrum_tree = ttk.Treeview(right, columns=("direction", "lambda", "ratio", "keep"), show="headings", height=7)
        for key, text in (("direction", "方向"), ("lambda", "特征值"), ("ratio", "累计谱因子"), ("keep", "保留")):
            self.spectrum_tree.heading(key, text=text)
            self.spectrum_tree.column(key, width=90)
        self.spectrum_tree.pack(fill="x", pady=6)
        ttk.Label(right, text="方向载荷：每一列表示原始尺寸的联合变化，不是独立参数排名。").pack(anchor="w")
        self.loading_tree = ttk.Treeview(right, show="headings", height=8)
        self.loading_tree.pack(fill="x")
        loading_scroll = ttk.Scrollbar(right, orient="horizontal", command=self.loading_tree.xview)
        self.loading_tree.configure(xscrollcommand=loading_scroll.set)
        loading_scroll.pack(fill="x")
        self.log_text = self._log_box(right, "FGSA日志")
        self._bind_scroll(left, self.first_canvas)

    def _build_second(self):
        ttk.Label(self.range_page, text=(
            "降维域中仿真预筛选 → 优良样本中心化PCA → 旋转包络 → 与原降维可行域取交集。\n"
            "得到耦合设计域和完整坐标变换。没有达标样本或样本不足时，保留整个降维域。"
        ), foreground="#1261a0", wraplength=1120).pack(anchor="w", pady=(0, 6))
        panes = ttk.Panedwindow(self.range_page, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes, padding=(8, 0, 0, 0))
        panes.add(left, weight=2)
        panes.add(right, weight=3)
        left, self.second_canvas = self._scroll_setup(left)
        settings = ttk.LabelFrame(left, text="性能预筛选", padding=7)
        settings.pack(fill="x")
        for i, item in enumerate((("降维域预筛选样本 Nq", "prescreen_samples", None),
                                  ("全频带目标S11 dB", "target_s11_db", None),
                                  ("优良样本规则", "quality_selection", ["threshold", "top_fraction"]),
                                  ("相对优良比例", "quality_fraction", None))):
            self._field(settings, i, *item)
        ttk.Label(left, text="threshold：按目标选样本；top_fraction：只选相对较好样本，不代表目标达标。", wraplength=440).pack(fill="x", pady=6)
        self.advanced_section = AdvancedSection(left, "高级：响应与坐标设置")
        self.advanced_section.pack(fill="x", pady=6)
        for i, item in enumerate((("参数坐标尺度", "scaling", ["bounds", "physical"]),
                                  ("响应向量", "response_mode", ["s11_db", "complex_s11"]),
                                  ("响应频点数", "response_points", None), ("PCA附加留量比例", "pca_padding", None))):
            self._field(self.advanced_section.body, i, *item)
        ttk.Label(self.advanced_section.body, text="bounds采用无量纲范围缩放；physical使用原始单位。域内使用受约束Hit-and-run，不是独立尺寸LHS。", wraplength=420).grid(row=4, column=0, columnspan=2, pady=5)
        for label, op in (("1.生成降维域预筛选任务", "prepare_prescreen"),
                          ("2.开始/续跑性能筛选", "run_prescreen"),
                          ("3.分析并生成PCA设计域", "analyze_prescreen")):
            ttk.Button(left, text=label, command=lambda op=op: self._start(op)).pack(fill="x", pady=3)
        self.domain_stop_button = ttk.Button(left, text="停止", command=self.stop, state="disabled")
        self.domain_stop_button.pack(fill="x", pady=3)
        self.domain_status = ttk.Label(left, text="等待FGSA结果", foreground="#1261a0", wraplength=440)
        self.domain_status.pack(fill="x", pady=6)
        self.domain_progress = ttk.Progressbar(left)
        self.domain_progress.pack(fill="x")
        self.evidence_text = ttk.Label(left, text="", wraplength=440)
        self.evidence_text.pack(fill="x", pady=6)
        self.apply_button = ttk.Button(right, text="采用耦合设计域 → 训练采样准备", command=self.apply_recommendation, state="disabled")
        self.apply_button.pack(anchor="w")
        ttk.Label(right, text="下表仅显示降维坐标界限；原始尺寸之间的耦合由变换矩阵保存，不能各自任意组合。", wraplength=620).pack(anchor="w", pady=6)
        self.domain_tree = ttk.Treeview(right, columns=("variable", "low", "high"), show="headings", height=9)
        for key, label in (("variable", "降维坐标"), ("low", "下界"), ("high", "上界")):
            self.domain_tree.heading(key, text=label)
            self.domain_tree.column(key, width=110)
        self.domain_tree.pack(fill="x")
        ttk.Button(right, text="打开设计域JSON与结果目录", command=self.open_results).pack(anchor="w", pady=5)
        self.domain_log_text = self._log_box(right, "性能/PCA日志")
        self._bind_scroll(left, self.second_canvas)

    def _arguments(self):
        baseline = {name: float(row["baseline"].get()) for name, row in self.parameter_rows.items()}
        bounds = {name: (float(row["lower"].get()), float(row["upper"].get()))
                  for name, row in self.parameter_rows.items() if row["active"].get()}
        if not all(math.isfinite(value) for value in baseline.values()):
            raise ValueError("代表参数必须是有限数值")
        values = {}
        for key, default in asdict(PaperDomainSettings()).items():
            values[key] = type(default)(self.variables[key].get())
        settings = PaperDomainSettings(**values)
        settings.validate(bounds)
        return bounds, baseline, settings

    def _signatures(self):
        bounds, baseline, settings = self._arguments()
        common = {"bounds": bounds, "baseline": baseline, "workspace": self.app.variables["workspace"].get(),
                  "antenna": self.app.config_data["antenna"], "frequency": self.app.config_data["frequency"],
                  "fidelity": self.app.config_data["fidelity"]}
        first_keys = ("fgsa_samples", "threshold", "fidelity", "scaling", "response_mode", "start_ghz", "stop_ghz", "response_points", "seed")
        first = json.dumps({**common, "settings": {key: getattr(settings, key) for key in first_keys}}, sort_keys=True)
        second = first+json.dumps(asdict(settings), sort_keys=True)
        return first, second

    def _changed(self, *_):
        self.next_button.configure(state="disabled")
        self.apply_button.configure(state="disabled")
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            return
        try:
            first, second = self._signatures()
            if self.fgsa_result is not None and self.fgsa_signature == first:
                self.next_button.configure(state="normal")
            if self.domain_result is not None and self.domain_signature == second:
                self.apply_button.configure(state="normal")
        except (ValueError, KeyError):
            pass

    def enter_range_search(self):
        try:
            valid = self.fgsa_result is not None and self.fgsa_signature == self._signatures()[0]
        except (ValueError, KeyError):
            valid = False
        if not valid:
            messagebox.showinfo("第一步未完成", "请完成全部FGSA样本并分析；输入变化后需重新分析。")
            return
        self.steps.select(self.range_page)

    def _start(self, operation):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前任务结束。")
            return
        try:
            bounds, baseline, settings = self._arguments()
            if "prescreen" in operation and (self.fgsa_result is None or self.fgsa_signature != self._signatures()[0]):
                raise ValueError("请先完成第一步FGSA；不能用过期方向生成设计域")
            self.app.config_data["paper_domain"] = asdict(settings)
            if not self.app._save_form():
                return
            self.pending_signature = self._signatures()
            self.controller = PaperDomainController(self.app.config_data, bounds, baseline, settings,
                event_callback=lambda event, payload: self.app.events.put(("morris", event, payload)))
        except Exception as error:
            messagebox.showerror("论文流程配置错误", str(error))
            return
        self.active_operation = operation
        self.next_button.configure(state="disabled")
        self.apply_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.domain_stop_button.configure(state="normal")
        self.app.worker_thread = threading.Thread(target=self._work, args=(operation,), daemon=True)
        self.app.worker_thread.start()

    def _work(self, operation):
        try:
            method = {"preview": "build_preview", "approve": "approve_preview"}.get(operation, operation)
            getattr(self.controller, method)()
            self.app.events.put(("morris", "operation_done", operation))
        except InterruptedError as error:
            self.app.events.put(("morris", "stopped", str(error)))
        except Exception:
            self.app.events.put(("morris", "error", traceback.format_exc()))

    def stop(self):
        if self.controller:
            self.controller.stop()

    def handle_event(self, event, payload):
        second = "prescreen" in self.active_operation
        status, progress = (self.domain_status, self.domain_progress) if second else (self.status, self.progress)
        if event in ("log", "domain_log"):
            self.append_log_batch([payload])
        elif event in ("progress", "domain_progress"):
            progress.configure(maximum=max(1, payload["total"]), value=payload["current"])
            status.configure(text=f"{payload['message']} · {payload['current']}/{payload['total']}")
        elif event == "prepared":
            status.configure(text=f"任务数：{payload['count']}；已完成数据可续跑复用")
        elif event == "preview_built":
            status.configure(text="请在CST检查结构、材料与端口，再确认")
            if payload.get("project_path"):
                try:
                    os.startfile(payload["project_path"])
                except OSError:
                    pass
            messagebox.showinfo("预览暂停", "检查CST模型后，点击“3.确认模型正确”，不会自动启动批量仿真。")
        elif event == "preview_approved":
            status.configure(text="模型已确认，可以运行本次前置样本")
        elif event == "fgsa_completed":
            self.fgsa_result = payload
            self.fgsa_signature = (self.pending_signature or self._signatures())[0]
            self._show_fgsa(payload)
        elif event == "domain_completed":
            self.domain_result = payload
            self.domain_signature = (self.pending_signature or self._signatures())[1]
            self._show_domain(payload)
        elif event in ("operation_done", "stopped", "error"):
            self.stop_button.configure(state="disabled")
            self.domain_stop_button.configure(state="disabled")
            self._changed()
            self.app.after(50, self._changed)
            if event == "error":
                self.append_log_batch([payload])
                status.configure(text="未完成，详见日志")
                messagebox.showerror("论文前置流程未完成", str(payload).splitlines()[-1])
            elif event == "stopped":
                status.configure(text=str(payload))

    def _show_fgsa(self, result):
        for item in self.spectrum_tree.get_children():
            self.spectrum_tree.delete(item)
        for row in result.spectrum.to_dict("records"):
            self.spectrum_tree.insert("", "end", values=(row["direction"], f"{row['eigenvalue']:.5g}", f"{row['spectral_ratio']:.4f}", "是" if row["retained"] else "否"))
        columns = ["parameter", *result.loadings.columns[:result.retained]]
        self.loading_tree.configure(columns=columns)
        for key in columns:
            self.loading_tree.heading(key, text="参数" if key == "parameter" else key)
            self.loading_tree.column(key, width=80, minwidth=45)
        for item in self.loading_tree.get_children():
            self.loading_tree.delete(item)
        for name, row in result.loadings.iterrows():
            self.loading_tree.insert("", "end", values=[name, *[f"{v:.4f}" for v in row.iloc[:result.retained]]])
        self.status.configure(text=f"{len(result.names)}个原始参数 → {result.retained}个联合方向" + ("；响应不具备可靠差异，未降维" if not result.informative else ""))

    def _show_domain(self, result):
        for item in self.domain_tree.get_children():
            self.domain_tree.delete(item)
        for i, (low, high) in enumerate(result.space.latent_bounds):
            self.domain_tree.insert("", "end", values=(f"u{i+1}", f"{low:.6g}", f"{high:.6g}"))
        report = result.report
        self.domain_status.configure(text=report["status"])
        self.evidence_text.configure(text=(f"目标达标：{report['target_passed_count']}/{report['sample_count']}\n"
            f"选入包络：{report['selected_count']}；实际维度：{result.space.dimensions}\n"
            "范围仅包住选中样本，不是全局最优保证；几何约束继续有效。"
            + ("\n当前为LF推断，需要HF复核方向和设计域。" if report.get("lf_requires_hf_confirmation") else "")))

    def apply_recommendation(self):
        if self.app.worker_thread and self.app.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "不能在仿真或训练中更换设计域。")
            return
        try:
            valid = self.domain_result is not None and self.domain_signature == self._signatures()[1]
        except (ValueError, KeyError):
            valid = False
        if not valid:
            messagebox.showinfo("无有效设计域", "请完成第二步；设置变化后需重新分析。")
            return
        if not messagebox.askyesno("确认耦合域", "将采用完整映射与约束，不删除原始尺寸。\n此域不构成全局最优保证，未达标样本不能视为已达标。继续进入正式采样准备吗？"):
            return
        space = self.domain_result.space
        anchor = space.parameter_dict(space.anchor)
        for name, row in self.app.parameter_rows.items():
            row["selected"].set(name in space.names)
            row["value"].set(f"{anchor.get(name, float(self.parameter_rows[name]['baseline'].get())):.15g}")
            if name in space.names:
                i = space.names.index(name)
                row["lower"].set(f"{space.physical_bounds[i, 0]:.15g}")
                row["upper"].set(f"{space.physical_bounds[i, 1]:.15g}")
        self.app.config_data["model_domain"] = space.to_dict()
        self.app.config_data["schema_version"] = 3
        self.app.config_data["paper_domain_result"] = copy.deepcopy(self.domain_result.report)
        for key in ("start_ghz", "stop_ghz"):
            self.app.variables[key].set(self.variables[key].get())
            self.app.optimization_tab.variables[key].set(self.variables[key].get())
        self.app.optimization_tab.variables["target_s11_db"].set(self.variables["target_s11_db"].get())
        self.app.show_workflow_page("parameters")
        messagebox.showinfo("已采用耦合设计域", "请保存训练参数后再采样；采样会保持降维域和几何约束，旧模型不会被改写。")

    def append_log_batch(self, values):
        log = self.domain_log_text if "prescreen" in self.active_operation else self.log_text
        log.configure(state="normal")
        log.insert("end", "\n".join(map(str, values))+"\n")
        lines = int(log.index("end-1c").split(".")[0])
        if lines > 2500:
            log.delete("1.0", f"{lines-2500}.0")
        log.see("end")
        log.configure(state="disabled")

    def open_results(self):
        if self.controller:
            os.startfile(str(self.controller.output_dir))
