"""Three-stage navigation; scientific controllers remain independent of the UI."""

from tkinter import ttk


APP_VERSION = "3.1.0"


class WorkflowNavigation:
    """Own the page map so feature modules never depend on numbered tabs."""

    STAGES = (
        ("screening", "1. 敏感参数与范围"),
        ("training", "2. 训练代理模型"),
        ("optimization", "3. 寻找最优解"),
    )

    def __init__(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.stages = {}
        self.pages = {}
        self.groups = {}
        for key, title in self.STAGES:
            frame = ttk.Frame(self.notebook, padding=10)
            self.notebook.add(frame, text=title)
            self.stages[key] = frame

    def add_group(self, stage, description):
        frame = self.stages[stage]
        ttk.Label(frame, text=description, foreground="#52606d", wraplength=1100).pack(
            anchor="w", pady=(0, 8)
        )
        group = ttk.Notebook(frame)
        group.pack(fill="both", expand=True)
        self.groups[stage] = group
        return group

    def add_page(self, stage, key, title):
        group = self.groups[stage]
        frame = ttk.Frame(group, padding=8)
        group.add(frame, text=title)
        self.pages[key] = (stage, frame)
        return frame

    def show(self, key):
        if key in self.stages:
            self.notebook.select(self.stages[key])
            return
        stage, frame = self.pages[key]
        self.notebook.select(self.stages[stage])
        self.groups[stage].select(frame)


class AdvancedSection(ttk.Frame):
    """Collapsed by default, with controls still available to existing handlers."""

    def __init__(self, parent, title):
        super().__init__(parent)
        self.title = title
        self.expanded = False
        self.toggle_button = ttk.Button(self, text=f"▶ {title}", command=self.toggle)
        self.toggle_button.pack(anchor="w")
        self.body = ttk.Frame(self, padding=(0, 6, 0, 0))

    def toggle(self):
        self.expanded = not self.expanded
        if self.expanded:
            self.body.pack(fill="x")
        else:
            self.body.pack_forget()
        self.toggle_button.configure(text=f"{'▼' if self.expanded else '▶'} {self.title}")
