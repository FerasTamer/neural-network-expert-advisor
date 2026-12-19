"""Neural Network Training Expert Advisor - Tkinter GUI.

A rule-based expert system (CLIPS, via clipspy) that gives recommendations
about a neural-network training run from a few summary metrics and
hyper-parameters. It does not train or optimize a network itself.

Run with:  python evaluate_neural_network_training.py
"""

from __future__ import annotations

import logging
import math
import tkinter as tk
from tkinter import messagebox, ttk

LOGGER = logging.getLogger(__name__)

WINDOW_TITLE = "Neural Network Training Expert Advisor (CLIPS)"
FLOAT_RESOLUTION = 0.01
LOG_RESOLUTION = 0.1  # step of log10(learning rate) on the slider
PRIORITY_COLOURS = {3: "#b3261e", 2: "#a15c00", 1: "#2d5f8b"}


class ParameterSlider:
    """A labelled slider with a live value read-out.

    ``log_scale=True`` moves the slider over log10(value), which makes small
    values such as learning rates (1e-6 ... 1) usable on a slider.
    """

    def __init__(self, parent: ttk.Frame, row: int, name: str, spec, log_scale: bool = False) -> None:
        self.name = name
        self.spec = spec
        self.log_scale = log_scale
        self._value_text = tk.StringVar()

        range_text = f"[{spec.minimum:g} - {spec.maximum:g}]"
        ttk.Label(parent, text=f"{spec.label}:").grid(row=row, column=0, sticky=tk.W, padx=(10, 4), pady=4)
        ttk.Label(parent, text=range_text, foreground="#666").grid(row=row, column=1, sticky=tk.W)

        if log_scale:
            low, high, resolution = math.log10(spec.minimum), math.log10(spec.maximum), LOG_RESOLUTION
        else:
            low, high = spec.minimum, spec.maximum
            resolution = 1 if spec.is_integer else FLOAT_RESOLUTION
        self._scale = tk.Scale(
            parent,
            from_=low,
            to=high,
            resolution=resolution,
            orient=tk.HORIZONTAL,
            length=260,
            showvalue=False,
            command=lambda _value: self._refresh_label(),
        )
        self._scale.grid(row=row, column=2, padx=6, pady=4)
        ttk.Label(parent, textvariable=self._value_text, width=10).grid(row=row, column=3, sticky=tk.W)
        self.reset()

    def get(self) -> float:
        raw = float(self._scale.get())
        if self.log_scale:
            return 10**raw
        return int(round(raw)) if self.spec.is_integer else round(raw, 4)

    def reset(self) -> None:
        default = self.spec.default
        self._scale.set(math.log10(default) if self.log_scale else default)
        self._refresh_label()

    def _refresh_label(self) -> None:
        value = self.get()
        self._value_text.set(f"{value:.1e}" if self.log_scale else f"{value:g}")


class AdvisorApp:
    """Main window: input sliders, action buttons and a recommendations panel."""

    def __init__(self, root: tk.Tk, advisor, input_ranges: dict) -> None:
        self.root = root
        self.advisor = advisor
        root.title(WINDOW_TITLE)
        root.resizable(False, False)

        inputs = ttk.LabelFrame(root, text="Training run parameters")
        inputs.grid(row=0, column=0, padx=10, pady=(10, 4), sticky=tk.EW)
        self.sliders = [
            ParameterSlider(inputs, row, name, spec, log_scale=(name == "learning-rate"))
            for row, (name, spec) in enumerate(input_ranges.items())
        ]

        buttons = ttk.Frame(root)
        buttons.grid(row=1, column=0, pady=6)
        ttk.Button(buttons, text="Evaluate training", command=self.evaluate).pack(side=tk.LEFT, padx=6)
        ttk.Button(buttons, text="Reset", command=self.reset).pack(side=tk.LEFT, padx=6)

        results = ttk.LabelFrame(root, text="Recommendations")
        results.grid(row=2, column=0, padx=10, pady=(4, 10), sticky=tk.NSEW)
        self.output = tk.Text(
            results, height=14, width=78, wrap=tk.WORD, state=tk.DISABLED, font=("TkDefaultFont", 10)
        )
        scrollbar = ttk.Scrollbar(results, orient=tk.VERTICAL, command=self.output.yview)
        self.output.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=6)
        self.output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0), pady=6)
        for priority, colour in PRIORITY_COLOURS.items():
            self.output.tag_configure(f"p{priority}", foreground=colour, font=("TkDefaultFont", 10, "bold"))
        self._show_text("Set the parameters and press 'Evaluate training'.")

    def read_inputs(self) -> dict[str, float]:
        return {slider.name: slider.get() for slider in self.sliders}

    def evaluate(self) -> None:
        try:
            advice_list = self.advisor.evaluate(self.read_inputs())
        except ValueError as exc:  # expert_engine.ValidationError subclasses ValueError
            messagebox.showerror("Invalid input", str(exc), parent=self.root)
            return
        except Exception as exc:  # CLIPS errors are reported, not swallowed
            LOGGER.exception("Evaluation failed")
            messagebox.showerror("Evaluation failed", f"The expert system raised an error:\n{exc}")
            return
        self._show_advice(advice_list)

    def reset(self) -> None:
        for slider in self.sliders:
            slider.reset()
        self._show_text("Parameters reset to defaults.")

    def _show_text(self, text: str) -> None:
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)
        self.output.configure(state=tk.DISABLED)

    def _show_advice(self, advice_list: list) -> None:
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        if not advice_list:  # the rule base has a fallback rule, but stay defensive
            self.output.insert(tk.END, "No recommendation was generated.")
        for item in advice_list:
            self.output.insert(tk.END, f"[{item.priority_label}] {item.category}: ", f"p{item.priority}")
            self.output.insert(tk.END, f"{item.message}\n\n")
        self.output.configure(state=tk.DISABLED)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = tk.Tk()
    try:
        # Imported here so a missing clipspy installation is shown in a dialog, not a traceback.
        from expert_engine import INPUT_RANGES, ExpertAdvisor

        advisor = ExpertAdvisor()
    except Exception as exc:  # ImportError, missing rule file, CLIPS parse errors
        LOGGER.exception("Could not start the expert system")
        root.withdraw()
        messagebox.showerror(
            "Startup error",
            f"Could not load the CLIPS expert system:\n{exc}\n\nInstall dependencies with:\n"
            "pip install -r requirements.txt",
        )
        root.destroy()
        return
    AdvisorApp(root, advisor, INPUT_RANGES)
    root.mainloop()


if __name__ == "__main__":
    main()
