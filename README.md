# Neural Network Training Expert Advisor

A small **rule-based expert system** prototype that gives recommendations about a neural-network training
run. The user enters summary metrics and hyper-parameters in a **Tkinter** GUI; a **CLIPS** rule base
(driven from Python through **clipspy**) infers diagnostics such as overfitting, underfitting or an unstable
learning rate and returns prioritized advice.

> **What it is not.** This project does not train, analyse or automatically optimize a neural network, and
> it is not a machine-learning model. It applies hand-written heuristic rules (rules of thumb) to the
> numbers you type in.

![Example evaluation](docs/example_evaluation.png)

---

## Expert system architecture

```
┌──────────────────────────┐   values    ┌─────────────────────────┐  (performance …)  ┌──────────────────────┐
│ Tkinter GUI              │ ──────────▶ │ expert_engine.py        │ ────────────────▶ │ CLIPS environment    │
│ evaluate_neural_network_ │             │ • validate inputs       │   assert_string   │ • fact list          │
│ training.py              │             │ • build the fact        │                   │ • rule base (.CLP)   │
│ • sliders + value labels │ ◀────────── │ • reset / run / collect │ ◀──────────────── │ • inference engine   │
│ • recommendations panel  │   Advice[]  │                         │   (advice …) facts│   (env.run)          │
└──────────────────────────┘             └─────────────────────────┘                   └──────────────────────┘
```

| File | Role |
|---|---|
| [`evaluate_neural_network_training.py`](evaluate_neural_network_training.py) | Tkinter user interface (entry point) |
| [`expert_engine.py`](expert_engine.py) | Input ranges, validation and the Python–CLIPS bridge (no GUI code) |
| [`evaluate_neural_network_training.CLP`](evaluate_neural_network_training.CLP) | Knowledge base: templates and rules |
| [`tests/`](tests) | pytest suite for validation, every rule and the GUI |

## How CLIPS is used

CLIPS is a forward-chaining production-rule system. In this project:

1. `clips.Environment()` is created once and `env.load()` reads the `.CLP` file. The path is resolved
   relative to the Python file, so the program works from any working directory.
2. For every evaluation the inputs are validated, then `env.reset()` clears the previous facts.
3. One fact is asserted with `env.assert_string()`, for example:

   ```clips
   (performance (accuracy 0.78) (loss 0.9) (training-accuracy 0.98) (validation-accuracy 0.79)
                (epochs 120) (learning-rate 0.05) (batch-size 16) (model-complexity 24))
   ```

4. `env.run()` lets the inference engine fire every rule whose conditions match.
5. Each rule asserts an `advice` fact; Python reads them from `env.facts()` and sorts them by priority.

Two templates define the data:

```clips
(deftemplate performance  ; input  - typed slots with ranges
   (slot accuracy) (slot loss) (slot training-accuracy) (slot validation-accuracy)
   (slot epochs) (slot learning-rate) (slot batch-size) (slot model-complexity))

(deftemplate advice       ; output
   (slot rule) (slot category) (slot priority) (slot message))
```

## Implemented rules

The *generalization gap* is `training-accuracy − validation-accuracy`, rounded to 4 decimals by the
`gap` deffunction so that decimal inputs (e.g. 0.65 − 0.60) compare exactly against the thresholds.

| Rule | Condition | Priority | Recommendation (summary) |
|---|---|---|---|
| `overfitting` | gap > 0.10 | High | Regularization (dropout, L2, augmentation) or early stopping |
| `mild-generalization-gap` | 0.05 < gap ≤ 0.10 | Low | Monitor validation metrics |
| `underfitting` | training acc. < 0.70 and gap ≤ 0.05 | High | More capacity, longer training, less regularization |
| `validation-above-training` | validation acc. > training acc. + 0.05 | Low | Check train-time regularization or data overlap |
| `low-accuracy` | accuracy < 0.80 | Medium | Below target; see specific diagnostics |
| `high-loss-with-high-learning-rate` | loss > 0.5 and LR > 0.01 | High | Decrease LR / use a schedule |
| `high-loss-with-moderate-learning-rate` | loss > 0.5 and LR ≤ 0.01 | Medium | Train longer, check data, more capacity if underfitting |
| `many-epochs-with-gap` | epochs > 50 and gap > 0.05 | Medium | Early stopping, keep best checkpoint |
| `few-epochs-low-training-accuracy` | epochs < 10, training acc. < 0.80 and gap ≤ 0.05 | Medium | Train for more epochs |
| `very-high-learning-rate` | LR > 0.1 | Medium | Decrease LR |
| `very-low-learning-rate` | LR < 1e-5 | Medium | Increase LR |
| `small-batch-size` | batch < 16 | Low | Increase batch size |
| `large-batch-size` | batch > 512 | Low | Consider a smaller batch |
| `low-complexity-underfitting` | layers < 3 and underfitting | Medium | Add layers / neurons |
| `high-complexity-overfitting` | layers > 20 and overfitting | Medium | Reduce depth or regularize more |
| `no-issues-detected` | no other advice (salience −100) | Low | Reports that no rule matched |

Design decisions:

- **Every threshold lies inside the GUI ranges**, and a test checks that each rule can actually fire with
  slider-reachable values.
- **Avoiding contradictory advice:** "increase capacity" and "reduce capacity" depend on mutually exclusive
  gap ranges, "train for more epochs" is not given while overfitting, the two high-loss rules split on the
  learning rate, and batch-size rules do not give learning-rate advice. Tests check these cases.
- **Predictable execution:** all diagnostic rules have the default salience; only the fallback rule has a
  lower salience so it runs last and only when nothing else matched. Output order is determined by the
  `priority` slot, not by rule firing order.
- Thresholds are generic heuristics; suitable values depend on the task, dataset and optimizer.

## Input parameters

| Parameter | Range | Notes |
|---|---|---|
| Accuracy (evaluation set) | 0 – 1 | e.g. test accuracy |
| Loss | 0 – 5 | final loss value |
| Training accuracy | 0 – 1 | |
| Validation accuracy | 0 – 1 | |
| Epochs | 1 – 200 | integer |
| Learning rate | 1e-6 – 1 | logarithmic slider |
| Batch size | 1 – 1024 | integer |
| Model complexity | 1 – 50 | number of layers, integer |

---

## Installation

Requires **Python 3.10+**.

```bash
git clone https://github.com/FerasTamer/neural-network-expert-advisor.git
cd neural-network-expert-advisor

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` contains only the direct dependency, `clipspy==1.0.4` (it ships the CLIPS engine; pip
installs its own dependencies automatically).

**Tkinter is not installed from PyPI.** It is part of the standard Python installation on Windows and
macOS (python.org installers). On some Linux distributions it is packaged separately, for example:

```bash
sudo apt install python3-tk        # Debian / Ubuntu
sudo dnf install python3-tkinter   # Fedora
```

Check with `python -c "import tkinter"`.

## Running

```bash
python evaluate_neural_network_training.py
```

1. Move the sliders to describe your training run.
2. Press **Evaluate training**.
3. Read the recommendations, ordered from high to low priority. **Reset** restores the default values.

## Example

Input: accuracy 0.78, loss 0.9, training accuracy 0.98, validation accuracy 0.79, 120 epochs,
learning rate 0.05, batch size 16, 24 layers.

Output (as produced by the application, see the screenshot above):

```
[HIGH] fit: Overfitting: training accuracy exceeds validation accuracy by 0.19. Add regularization
       (dropout, L2 weight decay, data augmentation) or use early stopping.
[HIGH] optimization: High loss with a learning rate above 0.01: optimization may be unstable.
       Decrease the learning rate or use a learning-rate schedule.
[MEDIUM] model: Deep model (more than 20 layers) that overfits. Reduce depth/width or add stronger
       regularization.
[MEDIUM] result: Evaluation accuracy 0.78 is below the 0.80 target. See the specific diagnostics for
       likely causes.
[MEDIUM] schedule: More than 50 epochs with a large generalization gap. Use early stopping on
       validation loss and keep the best checkpoint.
```

With the default values the rule base reports *"No issues detected by the rule base for these values."*

## Using the engine without the GUI

```python
from expert_engine import ExpertAdvisor

advisor = ExpertAdvisor()
for advice in advisor.evaluate(
    {
        "accuracy": 0.7,
        "loss": 1.2,
        "training-accuracy": 0.6,
        "validation-accuracy": 0.58,
        "epochs": 5,
        "learning-rate": 0.001,
        "batch-size": 32,
        "model-complexity": 2,
    }
):
    print(advice.priority_label, advice.category, advice.message)
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Limitations

- The rules are general heuristics and do not consider the dataset, architecture type, optimizer or loss
  function; recommendations are starting points, not guarantees.
- The system sees one snapshot of metrics, not training curves over time.
- "Model complexity" is approximated by the number of layers only.

## License

MIT — see [LICENSE](LICENSE). © 2024 FerasTamer.
