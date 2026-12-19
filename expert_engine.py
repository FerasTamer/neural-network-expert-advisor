"""Python <-> CLIPS bridge for the Neural Network Training Expert Advisor.

Workflow implemented by :class:`ExpertAdvisor.evaluate`:

1. Validate the user's input values.
2. Reset the CLIPS environment (rules stay loaded, old facts are removed).
3. Assert one ``(performance ...)`` fact with ``env.assert_string``.
4. Run the inference engine with ``env.run()``.
5. Collect the generated ``(advice ...)`` facts, sorted by priority.

This module has no GUI dependency so it can be tested and reused on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import clips

RULES_PATH = Path(__file__).resolve().parent / "evaluate_neural_network_training.CLP"


@dataclass(frozen=True)
class InputRange:
    """Allowed range of one input parameter (shared by the GUI and validation)."""

    label: str
    minimum: float
    maximum: float
    default: float
    is_integer: bool = False


# Keys are the slot names of the CLIPS ``performance`` template.
INPUT_RANGES: dict[str, InputRange] = {
    "accuracy": InputRange("Accuracy (evaluation set)", 0.0, 1.0, 0.85),
    "loss": InputRange("Loss", 0.0, 5.0, 0.35),
    "training-accuracy": InputRange("Training accuracy", 0.0, 1.0, 0.90),
    "validation-accuracy": InputRange("Validation accuracy", 0.0, 1.0, 0.86),
    "epochs": InputRange("Epochs", 1, 200, 30, is_integer=True),
    "learning-rate": InputRange("Learning rate", 1e-6, 1.0, 1e-3),
    "batch-size": InputRange("Batch size", 1, 1024, 32, is_integer=True),
    "model-complexity": InputRange("Model complexity (layers)", 1, 50, 5, is_integer=True),
}


@dataclass(frozen=True)
class Advice:
    """One recommendation produced by the rule base."""

    rule: str
    category: str
    priority: int  # 3 = high, 2 = medium, 1 = low
    message: str

    @property
    def priority_label(self) -> str:
        return {3: "HIGH", 2: "MEDIUM", 1: "LOW"}.get(self.priority, str(self.priority))


class ValidationError(ValueError):
    """Raised when an input value is missing, non-numeric or out of range."""


def validate_inputs(values: dict[str, float]) -> dict[str, float | int]:
    """Check every parameter against :data:`INPUT_RANGES` and coerce its type.

    Returns a new dictionary; the input is not modified.
    """
    missing = set(INPUT_RANGES) - set(values)
    if missing:
        raise ValidationError(f"Missing parameters: {', '.join(sorted(missing))}")
    unknown = set(values) - set(INPUT_RANGES)
    if unknown:
        raise ValidationError(f"Unknown parameters: {', '.join(sorted(unknown))}")

    validated: dict[str, float | int] = {}
    for name, spec in INPUT_RANGES.items():
        try:
            number = float(values[name])
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{spec.label} must be a number") from exc
        if not spec.minimum <= number <= spec.maximum:
            raise ValidationError(f"{spec.label} must be between {spec.minimum:g} and {spec.maximum:g}")
        if spec.is_integer:
            if not number.is_integer():
                raise ValidationError(f"{spec.label} must be a whole number")
            validated[name] = int(number)
        else:
            validated[name] = number
    return validated


def _format_slot_value(value: float | int) -> str:
    """Format a number as a CLIPS literal (INTEGER stays INTEGER, FLOAT gets a decimal point)."""
    if isinstance(value, int):
        return str(value)
    return f"{value:.10f}"


def build_performance_fact(values: dict[str, float | int]) -> str:
    """Return the CLIPS source of a ``(performance ...)`` fact for validated values."""
    slots = " ".join(f"({name} {_format_slot_value(value)})" for name, value in values.items())
    return f"(performance {slots})"


class ExpertAdvisor:
    """Loads the CLIPS rule base once and evaluates training runs against it."""

    def __init__(self, rules_path: Path = RULES_PATH) -> None:
        if not rules_path.is_file():
            raise FileNotFoundError(f"CLIPS rule file not found: {rules_path}")
        self._env = clips.Environment()
        self._env.load(str(rules_path))

    @property
    def rule_names(self) -> list[str]:
        return [rule.name for rule in self._env.rules()]

    def evaluate(self, values: dict[str, float]) -> list[Advice]:
        """Run the rule base for one set of inputs and return advice, most important first."""
        validated = validate_inputs(values)
        self._env.reset()
        self._env.assert_string(build_performance_fact(validated))
        self._env.run()
        advice = [
            Advice(
                rule=str(fact["rule"]),
                category=str(fact["category"]),
                priority=int(fact["priority"]),
                message=str(fact["message"]),
            )
            for fact in self._env.facts()
            if fact.template.name == "advice"
        ]
        return sorted(advice, key=lambda item: (-item.priority, item.category, item.rule))
