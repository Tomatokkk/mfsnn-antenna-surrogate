"""Small Tk helpers that keep expensive plots out of native move/resize loops."""

from __future__ import annotations

from types import SimpleNamespace


def debounce_matplotlib_resize(canvas, delay_ms: int = 180) -> None:
    """Replace Matplotlib's eager ``<Configure>`` handler with a trailing redraw.

    FigureCanvasTkAgg normally redraws on every intermediate size reported by Tk.
    On Windows that can enqueue dozens of full figure renders while the title bar
    or window border is being dragged.  Keeping only the latest size makes native
    window interaction responsive without changing the final figure dimensions.
    """

    widget = canvas.get_tk_widget()
    state = {"job": None, "width": 1, "height": 1}

    def apply_latest_size():
        state["job"] = None
        if not widget.winfo_exists():
            return
        canvas.resize(
            SimpleNamespace(
                width=max(1, int(state["width"])),
                height=max(1, int(state["height"])),
            )
        )

    def schedule(event):
        state["width"] = event.width
        state["height"] = event.height
        if state["job"] is not None:
            try:
                widget.after_cancel(state["job"])
            except Exception:
                pass
        state["job"] = widget.after(int(delay_ms), apply_latest_size)

    # Matplotlib installs its own eager handler on this widget.  Replacing the
    # binding is intentional; ``canvas.resize`` is still called once at rest.
    widget.bind("<Configure>", schedule)
    canvas._mfsnn_resize_debounce = state
