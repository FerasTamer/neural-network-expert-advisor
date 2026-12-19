import os

import pytest

from expert_engine import (
    INPUT_RANGES,
    RULES_PATH,
    ExpertAdvisor,
    ValidationError,
    build_performance_fact,
    validate_inputs,
)

HEALTHY = {
    "accuracy": 0.90,
    "loss": 0.20,
    "training-accuracy": 0.92,
    "validation-accuracy": 0.90,
    "epochs": 30,
    "learning-rate": 0.001,
    "batch-size": 64,
    "model-complexity": 6,
}


@pytest.fixture(scope="module")
def advisor():
    return ExpertAdvisor()


def fired(advisor, **overrides):
    return {item.rule for item in advisor.evaluate({**HEALTHY, **overrides})}


# --- loading -------------------------------------------------------------------


def test_rule_file_loads_independently_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "overfitting" in ExpertAdvisor().rule_names


def test_missing_rule_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        ExpertAdvisor(tmp_path / "missing.CLP")


def test_rules_path_points_to_repository_file():
    assert RULES_PATH.name == "evaluate_neural_network_training.CLP"
    assert RULES_PATH.is_file()


# --- validation ----------------------------------------------------------------


def test_validation_rejects_out_of_range_values():
    with pytest.raises(ValidationError, match="between"):
        validate_inputs({**HEALTHY, "accuracy": 1.5})


def test_validation_rejects_missing_parameter():
    values = dict(HEALTHY)
    del values["loss"]
    with pytest.raises(ValidationError, match="Missing"):
        validate_inputs(values)


def test_validation_rejects_non_numeric_and_fractional_integers():
    with pytest.raises(ValidationError):
        validate_inputs({**HEALTHY, "loss": "abc"})
    with pytest.raises(ValidationError, match="whole number"):
        validate_inputs({**HEALTHY, "epochs": 10.5})


def test_validation_does_not_mutate_input():
    values = dict(HEALTHY)
    validate_inputs(values)
    assert values == HEALTHY


def test_fact_keeps_integer_and_float_types():
    fact = build_performance_fact(validate_inputs(HEALTHY))
    assert "(epochs 30)" in fact
    assert "(learning-rate 0.0010000000)" in fact


def test_defaults_are_inside_ranges():
    validate_inputs({name: spec.default for name, spec in INPUT_RANGES.items()})


# --- inference -----------------------------------------------------------------


def test_healthy_run_produces_only_fallback_message(advisor):
    advice = advisor.evaluate(HEALTHY)
    assert [item.rule for item in advice] == ["no-issues-detected"]


# Each case uses values reachable with the GUI sliders (INPUT_RANGES).
RULE_TRIGGERS = {
    "overfitting": {"training-accuracy": 0.99, "validation-accuracy": 0.80},
    "mild-generalization-gap": {"training-accuracy": 0.95, "validation-accuracy": 0.88},
    "underfitting": {"training-accuracy": 0.60, "validation-accuracy": 0.58},
    "validation-above-training": {"training-accuracy": 0.80, "validation-accuracy": 0.90},
    "low-accuracy": {"accuracy": 0.70},
    "high-loss-with-high-learning-rate": {"loss": 1.2, "learning-rate": 0.05},
    "high-loss-with-moderate-learning-rate": {"loss": 1.2, "learning-rate": 0.001},
    "many-epochs-with-gap": {"epochs": 120, "training-accuracy": 0.97, "validation-accuracy": 0.90},
    "few-epochs-low-training-accuracy": {"epochs": 5, "training-accuracy": 0.75, "validation-accuracy": 0.74},
    "very-high-learning-rate": {"learning-rate": 0.5},
    "very-low-learning-rate": {"learning-rate": 1e-6},
    "small-batch-size": {"batch-size": 8},
    "large-batch-size": {"batch-size": 1024},
    "low-complexity-underfitting": {
        "model-complexity": 2,
        "training-accuracy": 0.60,
        "validation-accuracy": 0.60,
    },
    "high-complexity-overfitting": {
        "model-complexity": 30,
        "training-accuracy": 0.99,
        "validation-accuracy": 0.80,
    },
}


@pytest.mark.parametrize(("rule", "overrides"), RULE_TRIGGERS.items())
def test_every_rule_is_reachable_within_gui_ranges(advisor, rule, overrides):
    validate_inputs({**HEALTHY, **overrides})  # inside the slider ranges
    assert rule in fired(advisor, **overrides)


def test_every_rule_in_the_file_is_covered_by_a_test(advisor):
    assert set(advisor.rule_names) == set(RULE_TRIGGERS) | {"no-issues-detected"}


def test_fallback_does_not_fire_when_other_advice_exists(advisor):
    assert "no-issues-detected" not in fired(advisor, accuracy=0.5)


def test_overfitting_and_underfitting_never_fire_together(advisor):
    for train in (0.1, 0.3, 0.5, 0.65, 0.69):
        for val in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            rules = fired(advisor, **{"training-accuracy": train, "validation-accuracy": val})
            assert not {"overfitting", "underfitting"} <= rules
            assert not {"low-complexity-underfitting", "high-complexity-overfitting"} <= rules


def test_high_loss_learning_rate_rules_are_exclusive(advisor):
    loss_rules = {"high-loss-with-high-learning-rate", "high-loss-with-moderate-learning-rate"}
    for lr in (1e-5, 0.01, 0.0100001, 0.5):
        rules = fired(advisor, loss=2.0, **{"learning-rate": lr})
        assert len(rules & loss_rules) == 1


def test_advice_is_sorted_by_priority_and_engine_is_reset_between_runs(advisor):
    first = advisor.evaluate({**HEALTHY, "accuracy": 0.5, "batch-size": 8})
    priorities = [item.priority for item in first]
    assert priorities == sorted(priorities, reverse=True)
    second = advisor.evaluate(HEALTHY)
    assert [item.rule for item in second] == ["no-issues-detected"]


def test_overfitting_message_reports_gap(advisor):
    advice = advisor.evaluate({**HEALTHY, "training-accuracy": 0.99, "validation-accuracy": 0.80})
    message = next(item.message for item in advice if item.rule == "overfitting")
    assert "0.19" in message


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="needs a display")
def test_gui_evaluates_and_resets():
    tk = pytest.importorskip("tkinter")
    import evaluate_neural_network_training as gui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    try:
        app = gui.AdvisorApp(root, ExpertAdvisor(), INPUT_RANGES)
        values = app.read_inputs()
        validate_inputs(values)
        assert values["learning-rate"] == pytest.approx(INPUT_RANGES["learning-rate"].default)
        app.evaluate()
        assert "No issues" in app.output.get("1.0", tk.END) or "[" in app.output.get("1.0", tk.END)
        app.reset()
        assert "reset" in app.output.get("1.0", tk.END)
    finally:
        root.destroy()


# --- regression tests from code review -------------------------------------------


@pytest.mark.parametrize(
    ("train", "val", "expected", "absent"),
    [
        (0.65, 0.60, "underfitting", "mild-generalization-gap"),  # gap exactly 0.05
        (0.90, 0.85, None, "mild-generalization-gap"),  # gap exactly 0.05 -> no gap advice
        (0.80, 0.70, "mild-generalization-gap", "overfitting"),  # gap exactly 0.10
    ],
)
def test_gap_thresholds_are_exact_for_decimal_inputs(advisor, train, val, expected, absent):
    rules = fired(advisor, **{"training-accuracy": train, "validation-accuracy": val})
    if expected:
        assert expected in rules
    assert absent not in rules


def test_few_epochs_advice_not_given_while_overfitting(advisor):
    rules = fired(advisor, epochs=5, **{"training-accuracy": 0.75, "validation-accuracy": 0.60})
    assert "overfitting" in rules
    assert "few-epochs-low-training-accuracy" not in rules


@pytest.mark.parametrize(("batch", "lr"), [(8, 5e-6), (1024, 0.5)])
def test_batch_size_advice_does_not_mention_learning_rate(advisor, batch, lr):
    advice = advisor.evaluate({**HEALTHY, "batch-size": batch, "learning-rate": lr})
    batch_messages = [a.message for a in advice if a.rule in {"small-batch-size", "large-batch-size"}]
    assert batch_messages
    assert all("learning rate" not in m for m in batch_messages)
