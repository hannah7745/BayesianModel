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
simulation-level bootstrap confidence intervals. A second panel compares the
posterior probability of action 1 before and immediately after manipulation.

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
        posterior_window = None,
        bootstrap_samples = 2000,
        bootstrap_seed = None, 
        update_num = 1):
    """Plot relative press rates and posterior probabilities before and after devaluation."""

    if n < 2:
        raise ValueError("n must be at least 2 for bootstrap confidence intervals")
    if test < 1:
        raise ValueError("test must be at least 1")
    if baseline_window < 1:
        raise ValueError("baseline_window must be at least 1")
    if posterior_window is None:
        posterior_window = baseline_window
    if posterior_window < 1 or posterior_window > test:
        raise ValueError("posterior_window must be between 1 and test")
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
            posterior_baseline = []
            posterior_test = []
            for _ in range(n):
                rows = simulate_forget(
                    devaluation=devaluation,
                    training=training,
                    trials=training,
                    phi_value=phi,
                    theta_value=theta,
                    eta_table=eta_devalued,
                    forget_window=forget,
                    deterministic=deterministic, 
                    extinction=True,
                    extinction_trials=test, 
                    update_num=update_num)

                baseline_rows = [
                    row for row in rows
                    if training - baseline_window <= row["i"] < training
                ]
                test_rows = [
                    row for row in rows
                    if training <= row["i"] < training + test
                ]
                posterior_test_rows = test_rows[:posterior_window]

                baseline_rates.append(np.mean([row["a"] for row in baseline_rows]))
                test_rates.append(np.mean([row["a"] for row in test_rows]))
                posterior_baseline.append(
                    np.mean([row["posterior_a1"] for row in baseline_rows]))
                posterior_test.append(
                    np.mean([row["posterior_a1"] for row in posterior_test_rows]))

            summary[(training, condition)] = {
                "baseline": np.asarray(baseline_rates),
                "test": np.asarray(test_rates),
                "posterior_baseline": np.asarray(posterior_baseline),
                "posterior_test": np.asarray(posterior_test),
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
        bootstrap_posterior_baseline = np.mean(
            rates["posterior_baseline"][indices], axis=1)
        bootstrap_posterior_test = np.mean(
            rates["posterior_test"][indices], axis=1)
        rates["posterior_baseline_ci"] = np.percentile(
            bootstrap_posterior_baseline, [2.5, 97.5])
        rates["posterior_test_ci"] = np.percentile(
            bootstrap_posterior_test, [2.5, 97.5])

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
            "see the plot annotation. The posterior panel is still available.",
            RuntimeWarning)

    fig, (ax_relative, ax_posterior) = plt.subplots(1, 2, figsize=(9, 4))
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
    ax_relative.set_ylabel("Approx. posterior lever presses (% of baseline)")
    ax_relative.set_title("Devaluation Approximate Relative Press Rate")
    ax_relative.legend(frameon=False)
    ax_relative.set_ylim(bottom=0)
    if ratio_notes:
        ax_relative.text(
            0.02, 0.98, "\n".join(ratio_notes),
            transform=ax_relative.transAxes,
            ha="left", va="top", fontsize=7)

    posterior_groups = [
        (training, condition)
        for training in training_durations
        for condition, _ in conditions
    ]
    posterior_x = np.arange(len(posterior_groups))
    posterior_width = 0.34
    phase_colors = {"Before": "white", "After": "#808184"}

    for offset, phase, key_suffix in (
            (-posterior_width / 2, "Before", "posterior_baseline"),
            (posterior_width / 2, "After", "posterior_test")):
        means = [
            np.mean(summary[key][key_suffix]) for key in posterior_groups
        ]
        intervals = [
            summary[key][f"{key_suffix}_ci"] for key in posterior_groups
        ]
        errors = np.maximum(0, np.array([
            [mean - interval[0] for mean, interval in zip(means, intervals)],
            [interval[1] - mean for mean, interval in zip(means, intervals)],
        ]))
        ax_posterior.bar(
            posterior_x + offset,
            means,
            posterior_width,
            color=phase_colors[phase],
            edgecolor="#808184",
            linewidth=1,
            label=phase)
        ax_posterior.errorbar(
            posterior_x + offset, means, yerr=errors, fmt="none",
            ecolor="#404040", capsize=2, linewidth=1)

    posterior_labels = [
        f"{'Mod' if training == mod_training else 'Ext'}\n{condition}"
        for training, condition in posterior_groups
    ]
    ax_posterior.set_xticks(posterior_x, posterior_labels)
    ax_posterior.set_ylabel("Posterior probability of action 1")
    ax_posterior.set_title(f"Posterior: before vs first {posterior_window} test trials")
    ax_posterior.set_ylim(0, 1.2)
    ax_posterior.legend(frameon=False)

    fig.tight_layout()

    filename = (
        f"lit_devaluation_mod_{mod_training}_ext_{ext_training}_n_{n}_"
        f"test_{test}_baseline_{baseline_window}_posterior_{posterior_window}_"
        f"det_{deterministic}_"
        f"extinction_trials_{test}_"
        f"update_num_{update_num}_"
        f"forget_{forget}.png"
    )
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    return fig


"""
These are just the one barplots, without raw rates
"""

def lit_plot_devaluation_2(
        theta=.5,
        phi=.5,
        mod_training=120,
        ext_training=360,
        n=100,
        test=100,
        forget=None,
        deterministic=True,
        baseline_window=20):
    """Plot the mean of per-simulation test/baseline percentages with SD bars."""

    if n < 2:
        raise ValueError("n must be at least 2 to calculate standard deviations")
    if test < 1:
        raise ValueError("test must be at least 1")
    if baseline_window < 1:
        raise ValueError("baseline_window must be at least 1")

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
            relative_rates = []
            for replicate in range(n):
                rows = simulate_forget(
                    devaluation=devaluation,
                    training=training,
                    trials=training + test,
                    phi_value=phi,
                    theta_value=theta,
                    eta_table=eta_devalued,
                    forget_window=forget,
                    deterministic=deterministic
                    #extinction=True,
                    #extinction_trials=test
                    )

                baseline_actions = [
                    row["a"] for row in rows
                    if training - baseline_window <= row["i"] < training
                ]
                test_actions = [
                    row["a"] for row in rows
                    if training <= row["i"] < training + test
                ]
                baseline_rate = np.mean(baseline_actions)
                if baseline_rate == 0:
                    raise ValueError(
                        f"Replicate {replicate + 1} had no lever presses in its "
                        f"{baseline_window}-trial baseline "
                        f"(training={training}, condition={condition}); "
                        "its per-simulation percentage is undefined."
                    )

                relative_rates.append(
                    100 * np.mean(test_actions) / baseline_rate)

            summary[(training, condition)] = (
                np.mean(relative_rates),
                np.std(relative_rates, ddof=1))

    fig, ax = plt.subplots(figsize=(4, 4))
    x = np.arange(len(training_durations))
    width = 0.32
    colors = {"Dev": "#808184", "Non": "white"}

    for offset, condition in zip((-width / 2, width / 2), ("Dev", "Non")):
        means = [
            summary[(training, condition)][0]
            for training in training_durations
        ]
        standard_deviations = [
            summary[(training, condition)][1]
            for training in training_durations
        ]
        ax.bar(
            x + offset,
            means,
            width,
            yerr=standard_deviations,
            capsize=4,
            color=colors[condition],
            edgecolor="#808184",
            linewidth=1,
            label=condition)

    ax.set_xticks(x, ["Mod", "Ext"])
    ax.set_ylabel("Press rate (% of baseline)")
    ax.set_title("Devaluation")
    ax.legend(frameon=False)
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    filename = (
        f"lit_devaluation_per_simulation_ratio_mod_{mod_training}_"
        f"ext_{ext_training}_n_{n}_test_{test}_baseline_{baseline_window}_"
        f"forget_{forget}.png"
    )
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    return fig



"""
Reversal
"""
