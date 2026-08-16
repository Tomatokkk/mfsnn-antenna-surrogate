"""Tkinter desktop control panel for CST campaigns and exported S11 curves."""

from __future__ import annotations

import json
import queue
import threading
import traceback
from pathlib import Path
from typing import Union
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from shared.config import load_config, save_config, workspace_path
from .controller import CampaignController


class CSTCampaignApp(tk.Tk):
    def __init__(self, config_path: Union[str, Path]):
        super().__init__()
        self.title("MFSNN 天线 · CST 自动仿真控制台")
        self.geometry("1120x760")
        self.minsize(900, 650)
        self.config_path = Path(config_path).resolve()
        self.config_data = load_config(self.config_path)
        self.events: queue.Queue = queue.Queue()
        self.controller = None
        self.worker_thread = None
        self.variables = {}
        self._configure_style()
        self._build_ui()
        self._load_into_form()
        self.after(100, self._poll_events)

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
        simulation = ttk.Frame(notebook, padding=12)
        results = ttk.Frame(notebook, padding=12)
        notebook.add(simulation, text="仿真任务")
        notebook.add(results, text="数据预览")
        self._build_simulation_tab(simulation)
        self._build_results_tab(results)

    def _field(self, parent, row, label, key, width=16):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        variable = tk.StringVar()
        self.variables[key] = variable
        ttk.Entry(parent, textvariable=variable, width=width).grid(row=row, column=1, sticky="ew", pady=4)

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

        geometry = ttk.LabelFrame(top, text="论文天线参数", style="Section.TLabelframe", padding=10)
        geometry.pack(side="left", fill="both", expand=True, padx=6)
        for row, args in enumerate(
            [
                ("W 最小值 (mm)", "w_min"),
                ("W 最大值 (mm)", "w_max"),
                ("L 最小值 (mm)", "l_min"),
                ("L 最大值 (mm)", "l_max"),
                ("基板宽度 (mm)", "board_width"),
                ("基板长度 (mm)", "board_length"),
            ]
        ):
            self._field(geometry, row, *args)
        geometry.columnconfigure(1, weight=1)

        paths = ttk.LabelFrame(top, text="运行与传输", style="Section.TLabelframe", padding=10)
        paths.pack(side="left", fill="both", expand=True, padx=(6, 0))
        for row, args in enumerate(
            [
                ("CST 安装目录", "cst_dir"),
                ("仿真输出目录", "workspace"),
                ("传输方式", "transfer_mode"),
                ("共享目录", "shared_directory"),
                ("Linux 主机", "scp_host"),
                ("Linux 用户名", "scp_username"),
            ]
        ):
            self._field(paths, row, *args, width=24)
        paths.columnconfigure(1, weight=1)

        actions = ttk.Frame(parent, padding=(0, 14, 0, 8))
        actions.pack(fill="x")
        ttk.Button(actions, text="1. 环境检查", command=lambda: self._start("doctor")).pack(side="left", padx=4)
        ttk.Button(actions, text="2. 生成任务", command=lambda: self._start("prepare")).pack(side="left", padx=4)
        ttk.Button(actions, text="3. 构建单个模型", command=lambda: self._start("build"), style="Accent.TButton").pack(side="left", padx=4)
        ttk.Button(actions, text="4. 开始/续跑仿真", command=lambda: self._start("run"), style="Accent.TButton").pack(side="left", padx=4)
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

    def _load_into_form(self):
        c = self.config_data
        values = {
            "lf_designs": c["sampling"]["lf_designs"],
            "hf_designs": c["sampling"]["hf_designs"],
            "test_designs": c["sampling"]["test_designs"],
            "start_ghz": c["frequency"]["start_ghz"],
            "stop_ghz": c["frequency"]["stop_ghz"],
            "export_points": c["frequency"]["export_points"],
            "w_min": c["antenna"]["variables"]["W"][0],
            "w_max": c["antenna"]["variables"]["W"][1],
            "l_min": c["antenna"]["variables"]["L"][0],
            "l_max": c["antenna"]["variables"]["L"][1],
            "board_width": c["antenna"]["fixed"]["board_width"],
            "board_length": c["antenna"]["fixed"]["board_length"],
            "cst_dir": c["cst"]["install_dir"],
            "workspace": c["project"]["workspace"],
            "transfer_mode": c["transfer"]["mode"],
            "shared_directory": c["transfer"]["shared_directory"],
            "scp_host": c["transfer"]["scp"]["host"],
            "scp_username": c["transfer"]["scp"]["username"],
        }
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
            c["antenna"]["variables"]["W"] = [float(self.variables["w_min"].get()), float(self.variables["w_max"].get())]
            c["antenna"]["variables"]["L"] = [float(self.variables["l_min"].get()), float(self.variables["l_max"].get())]
            c["antenna"]["fixed"]["board_width"] = float(self.variables["board_width"].get())
            c["antenna"]["fixed"]["board_length"] = float(self.variables["board_length"].get())
            c["cst"]["install_dir"] = self.variables["cst_dir"].get().strip()
            c["project"]["workspace"] = self.variables["workspace"].get().strip()
            c["transfer"]["mode"] = self.variables["transfer_mode"].get().strip()
            c["transfer"]["shared_directory"] = self.variables["shared_directory"].get().strip()
            c["transfer"]["scp"]["host"] = self.variables["scp_host"].get().strip()
            c["transfer"]["scp"]["username"] = self.variables["scp_username"].get().strip()
            save_config(c, self.config_path)
            self.config_data = load_config(self.config_path)
            self._append_log(f"配置已保存：{self.config_path}")
            return True
        except Exception as error:
            messagebox.showerror("配置错误", str(error))
            return False

    def _choose_config(self):
        path = filedialog.askopenfilename(filetypes=[("JSON 配置", "*.json")])
        if path:
            self.config_path = Path(path)
            self.config_data = load_config(path)
            self._load_into_form()

    def _start(self, operation):
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("任务运行中", "请等待当前操作结束，或先点击停止。")
            return
        if not self._save_form():
            return
        self.status_label.configure(text=f"正在执行：{operation}")
        self.controller = CampaignController(
            self.config_data,
            progress_callback=lambda message, current, total: self.events.put(("progress", message, current, total)),
            log_callback=lambda message: self.events.put(("log", message)),
        )
        self.worker_thread = threading.Thread(target=self._work, args=(operation,), daemon=True)
        self.worker_thread.start()

    def _work(self, operation):
        try:
            if operation == "doctor":
                result = self.controller.doctor()
                self.events.put(("log", json.dumps(result, ensure_ascii=False, indent=2)))
            elif operation == "prepare":
                self.controller.prepare(overwrite=True)
            elif operation == "build":
                self.controller.run(resume=False, limit=1, build_only=True)
            elif operation == "run":
                self.controller.run(resume=True)
            elif operation == "package":
                self.controller.package()
            elif operation == "transfer":
                self.controller.transfer()
            self.events.put(("done", operation))
        except Exception:
            self.events.put(("error", traceback.format_exc()))

    def _stop(self):
        if self.controller:
            self.controller.request_stop()
            self.status_label.configure(text="正在停止…")

    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "log":
                    self._append_log(event[1])
                elif event[0] == "progress":
                    _, message, current, total = event
                    self.progress.configure(maximum=total, value=current)
                    self.status_label.configure(text=f"{message} · {current}/{total}")
                elif event[0] == "done":
                    self.status_label.configure(text=f"完成：{event[1]}")
                    self._append_log("操作完成。")
                elif event[0] == "error":
                    self.status_label.configure(text="操作失败")
                    self._append_log(event[1])
                    messagebox.showerror("操作失败", event[1].splitlines()[-1])
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _append_log(self, message):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", str(message) + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _show_simulation_result(self):
        try:
            import pandas as pd
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            dataset_dir = workspace_path(self.config_data) / "datasets"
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


def launch(config_path: Union[str, Path]):
    app = CSTCampaignApp(config_path)
    app.mainloop()
