import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import warnings
from pathlib import Path

def find_project_root(start: Path) -> Path:
    for path in [start, *start.parents]:
        if (path / "model_forget.py").exists() and (path / "model.py").exists():
            return path
    return start

ROOT = find_project_root(Path(__file__).resolve().parent)
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_forget import simulate_forget
from utils import task_config, task_conditions


"""
Devaluation - Dezfouli and Balleine (2012), Barplots, 120 to 360 trials? 
Simulate "Non" Group, which is just control, "no Task"

This plot compares pooled test and pre-test baseline press rates, with
simulation-level bootstrap confidence intervals. It also shows the raw rates.

"""

def lit_plot_devaluation(
        theta = .5, 
        phi = .5, 
        mod_training = 120,
        ext_training = 360,
        n = 100,
        test = 100,
        forget = None,
        deterministic = True,
        baseline_window = 20,
        bootstrap_samples = 2000,
        bootstrap_seed = None):
    """Plot pooled test-to-baseline press rates and bootstrap intervals."""

    if n < 2:
        raise ValueError("n must be at least 2 for bootstrap confidence intervals")
    if test < 1:
        raise ValueError("test must be at least 1")
    if baseline_window < 1:
        raise ValueError("baseline_window must be at least 1")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least 1")

    training_durations = [mod_training, ext_training]
    conditions = [("Dev", True), ("Non", False)]
    eta_devalued = np.array([[1, 1], [1, 1]], dtype=float)
    summary = {}

    for training in training_durations:
        if training < baseline_window:
            raise ValueError(
                f"baseline_window ({baseline_window}) cannot exceed "
                f"training duration ({training})"
            )

        for condition, devaluation in conditions:
            baseline_rates = []
            test_rates = []
            for _ in range(n):
                rows = simulate_forget(
                    devaluation=devaluation,
                    training=training,
                    trials=training + test + 1,
                    phi_value=phi,
                    theta_value=theta,
                    eta_table=eta_devalued,
                    forget_window=forget,
                    deterministic=deterministic)

                baseline_actions = [
                    row["a"] for row in rows
                    if training - baseline_window <= row["i"] < training
                ]
                test_actions = [
                    row["a"] for row in rows
                    if training + 1 <= row["i"] < training + test + 1
                ]

                baseline_rates.append(np.mean(baseline_actions))
                test_rates.append(np.mean(test_actions))

            summary[(training, condition)] = {
                "baseline": np.asarray(baseline_rates),
                "test": np.asarray(test_rates),
            }

    rng = np.random.default_rng(bootstrap_seed)
    ratio_notes = []
    for (training, condition), rates in summary.items():
        baseline = rates["baseline"]
        test_rate = rates["test"]
        baseline_mean = np.mean(baseline)
        indices = rng.integers(0, n, size=(bootstrap_samples, n))
        bootstrap_baseline = np.mean(baseline[indices], axis=1)
        bootstrap_test = np.mean(test_rate[indices], axis=1)
        rates["baseline_ci"] = np.percentile(
            bootstrap_baseline, [2.5, 97.5])
        rates["test_ci"] = np.percentile(
            bootstrap_test, [2.5, 97.5])

        if baseline_mean == 0:
            rates["ratio"] = np.nan
            rates["ratio_ci"] = None
            ratio_notes.append(
                f"{condition}/{training}: pooled baseline is zero; ratio undefined")
            continue

        rates["ratio"] = 100 * np.mean(test_rate) / baseline_mean
        if np.any(bootstrap_baseline == 0):
            rates["ratio_ci"] = None
            ratio_notes.append(
                f"{condition}/{training}: zero-baseline bootstrap samples; "
                "ratio CI unavailable")
            continue

        ratios = 100 * bootstrap_test / bootstrap_baseline
        rates["ratio_ci"] = np.percentile(ratios, [2.5, 97.5])

    if ratio_notes:
        warnings.warn(
            "Some relative rates or confidence intervals are undefined; "
            "see the plot annotation. Raw rates still include all simulations.",
            RuntimeWarning)

    fig, (ax_relative, ax_raw) = plt.subplots(1, 2, figsize=(9, 4))
    x = np.arange(len(training_durations))
    width = 0.32
    colors = {"Dev": "#808184", "Non": "white"}

    for offset, condition in zip((-width / 2, width / 2), ("Dev", "Non")):
        values = [summary[(training, condition)] for training in training_durations]
        means = [value["ratio"] for value in values]
        intervals = [value["ratio_ci"] for value in values]
        valid = [
            index for index, (mean, interval) in enumerate(zip(means, intervals))
            if interval is not None and np.isfinite(mean)
        ]
        ax_relative.bar(
            x + offset,
            means,
            width,
            color=colors[condition],
            edgecolor="#808184",
            linewidth=1,
            label=condition)
        if valid:
            errors = np.maximum(0, np.array([
                [means[index] - intervals[index][0] for index in valid],
                [intervals[index][1] - means[index] for index in valid],
            ]))
            ax_relative.errorbar(
                (x + offset)[valid],
                [means[index] for index in valid],
                yerr=errors,
                fmt="none",
                ecolor="#404040",
                capsize=3,
                linewidth=1)

    ax_relative.set_xticks(x, ["Mod", "Ext"])
    ax_relative.set_ylabel("Posterior rate (% of baseline)")
    ax_relative.set_title("Relative response")
    ax_relative.legend(frameon=False)
    ax_relative.set_ylim(bottom=0)
    if ratio_notes:
        ax_relative.text(
            0.02, 0.98, "\n".join(ratio_notes),
            transform=ax_relative.transAxes,
            ha="left", va="top", fontsize=7)

    raw_groups = [
        (training, condition)
        for training in training_durations
        for condition, _ in conditions
    ]
    raw_x = np.arange(len(raw_groups))
    raw_width = 0.34
    phase_colors = {"Baseline": "white", "Test": "#808184"}

    for offset, phase in zip((-raw_width / 2, raw_width / 2), ("Baseline", "Test")):
        means = []
        intervals = []
        for key in raw_groups:
            rates = summary[key]
            phase_rates = rates[phase.lower()]
            means.append(np.mean(phase_rates))
            intervals.append(rates[f"{phase.lower()}_ci"])
        errors = np.maximum(0, np.array([
            [mean - interval[0] for mean, interval in zip(means, intervals)],
            [interval[1] - mean for mean, interval in zip(means, intervals)],
        ]))
        ax_raw.bar(
            raw_x + offset,
            means,
            raw_width,
            color=phase_colors[phase],
            edgecolor="#808184",
            linewidth=1,
            label=phase)
        ax_raw.errorbar(
            raw_x + offset, means, yerr=errors, fmt="none",
            ecolor="#404040", capsize=2, linewidth=1)

    raw_labels = [
        f"{'Mod' if training == mod_training else 'Ext'}\n{condition}"
        for training, condition in raw_groups
    ]
    ax_raw.set_xticks(raw_x, raw_labels)
    ax_raw.set_ylabel("Press rate")
    ax_raw.set_title("Raw rates")
    ax_raw.set_ylim(0, 1)
    ax_raw.legend(frameon=False)

    fig.tight_layout()

    filename = (
        f"lit_devaluation_mod_{mod_training}_ext_{ext_training}_n_{n}_"
        f"test_{test}_baseline_{baseline_window}_forget_{forget}.png"
    )
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    return fig



"""
Reversal
"""
