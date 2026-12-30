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

    fig, (ax_relative, ax_posterior) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    x = np.arange(len(training_durations))
    width = 0.26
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
    ax_relative.set_ylabel("Relative rate of action 1 (% of baseline)")
    ax_relative.set_title("Devaluation Approximate Relative Press Rate")
    ax_relative.text(
        -0.08, 1.05, "a",
        transform=ax_relative.transAxes,
        ha="left", va="bottom", fontweight="bold")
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
    posterior_width = 0.34 #change here for bar-widths
    phase_colors = {
        "Before": {"Mod": "#94AEFA", "Ext": "#2B5DF4"},
        "After": {"Mod": "#6878A0", "Ext": "#021758"},
    }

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
            color=[
                phase_colors[phase]["Mod" if training == mod_training else "Ext"]
                for training, _ in posterior_groups
            ],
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
    ax_posterior.set_title(f"Posterior: Before vs After Manipulation")
    ax_posterior.text(
        -0.08, 1.05, "b",
        transform=ax_posterior.transAxes,
        ha="left", va="bottom", fontweight="bold")
    ax_posterior.set_ylim(0, 1.2)
    ax_posterior.legend(frameon=False, title="Phase")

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
Reversal-learning plots.
"""







def lit_plot_reversal(
        theta=.5,
        phi=.5,
        session_length=5,
        mod_training=20,
        ext_training=80,
        n=100,
        forget=None,
        learning_criterion=0.8,
        reversal_sessions=20):
    """Plot session-level choice accuracy and trials to criterion for reversal."""

    integer_parameters = {
        "session_length": session_length,
        "mod_training": mod_training,
        "ext_training": ext_training,
        "n": n,
        "reversal_sessions": reversal_sessions,
    }
    for name, value in integer_parameters.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if session_length < 1:
        raise ValueError("session_length must be at least 1")
    if mod_training < 1 or ext_training < 1:
        raise ValueError("training durations must be at least 1 trial")
    if mod_training % session_length or ext_training % session_length:
        raise ValueError("training durations must be multiples of session_length")
    if n < 1:
        raise ValueError("n must be at least 1")
    if reversal_sessions < 1:
        raise ValueError("reversal_sessions must be at least 1")
    if not np.isfinite(learning_criterion) or not 0 <= learning_criterion <= 1:
        raise ValueError("learning_criterion must be between 0 and 1")

    training_durations = [
        ("Mod", mod_training, "#031b32"),
        ("Ext", ext_training, "#7b1905"),
    ]
    #{"Mod": "#031b32", "Ext": "#7b1905"}
    reversal_trials = reversal_sessions * session_length
    results = {}

    for label, training_trials, color in training_durations:
        acquisition_sessions = training_trials // session_length
        acquisition_curves = []
        reversal_curves = []
        acquisition_criterion = []
        reversal_criterion = []

        for _ in range(n):
            # simulate_forget switches when i > training, so pass the last
            # acquisition-trial index to make the phase change exact.
            rows = simulate_forget(
                reversal=True,
                trials=training_trials + reversal_trials,
                training=training_trials - 1,
                phi_value=phi,
                theta_value=theta,
                forget_window=forget)
            actions = np.asarray([row["a"] for row in rows], dtype=int)

            acquisition_accuracy = np.mean(
                (actions[:training_trials] == 1).reshape(
                    acquisition_sessions, session_length),
                axis=1)
            reversal_accuracy = np.mean(
                (actions[training_trials:] == 0).reshape(
                    reversal_sessions, session_length),
                axis=1)
            acquisition_curves.append(acquisition_accuracy * 100)
            reversal_curves.append(reversal_accuracy * 100)

            acquisition_met = np.flatnonzero(
                acquisition_accuracy >= learning_criterion)
            reversal_met = np.flatnonzero(
                reversal_accuracy >= learning_criterion)
            acquisition_criterion.append(
                acquisition_met[0] + 1 if len(acquisition_met) else np.nan)
            reversal_criterion.append(
                reversal_met[0] + 1 if len(reversal_met) else np.nan)

        results[label] = {
            "color": color,
            "acquisition": np.asarray(acquisition_curves),
            "reversal": np.asarray(reversal_curves),
            "acquisition_criterion": np.asarray(acquisition_criterion),
            "reversal_criterion": np.asarray(reversal_criterion),
            "acquisition_sessions": acquisition_sessions,
        }

    fig, (ax_acquisition, ax_reversal, ax_criterion) = plt.subplots(
        1, 3, figsize=(14, 4), gridspec_kw={"width_ratios": [1, 1, 0.8]})

    for label, _, color in training_durations:
        result = results[label]
        for axis, phase, curves in (
                (ax_acquisition, "acquisition", result["acquisition"]),
                (ax_reversal, "reversal", result["reversal"])):
            sessions = np.arange(1, curves.shape[1] + 1)
            for curve in curves:
                axis.plot(sessions, curve, color=color, alpha=0.10, linewidth=0.8)
            axis.plot(
                sessions,
                np.mean(curves, axis=0),
                color=color,
                linewidth=2,
                label=f"{label} training")
            axis.fill_between(
                sessions,
                np.percentile(curves, 2.5, axis=0),
                np.percentile(curves, 97.5, axis=0),
                color=color,
                alpha=0.08)
            axis.set_ylim(0, 100)
            axis.set_xlabel("Session")
            axis.set_ylabel("Correct choices (%)")
            axis.set_title(phase.capitalize())
            axis.legend(frameon=False)

    criterion_groups = [
        ("Mod", "acquisition_criterion", 0),
        ("Ext", "acquisition_criterion", 0),
        ("Mod", "reversal_criterion", 1),
        ("Ext", "reversal_criterion", 1),
    ]
    jitter_rng = np.random.default_rng(0)
    max_criterion_trials = max(ext_training, reversal_trials)
    for label, key, phase_x in criterion_groups:
        values = results[label][key]
        reached = np.isfinite(values)
        x_jitter = jitter_rng.uniform(-0.045, 0.045, size=n)
        group_offset = -0.12 if label == "Mod" else 0.12
        x_values = phase_x + group_offset + x_jitter
        ax_criterion.scatter(
            x_values[reached],
            values[reached] * session_length,
            color=results[label]["color"],
            alpha=0.55,
            s=18,
            label=label)

        max_sessions = (
            results[label]["acquisition_sessions"]
            if key == "acquisition_criterion"
            else reversal_sessions)
        ax_criterion.scatter(
            x_values[~reached],
            np.full(np.count_nonzero(~reached), max_sessions * session_length),
            marker="x",
            color=results[label]["color"],
            alpha=0.8,
            s=28)

    ax_criterion.set_xticks([0, 1], ["Acquisition", "Reversal"])
    ax_criterion.set_xlim(-0.45, 1.45)
    ax_criterion.set_ylim(0, max_criterion_trials + session_length)
    ax_criterion.set_xlabel("Phase")
    ax_criterion.set_ylabel("Trials to criterion")
    ax_criterion.set_title(f"Criterion: {learning_criterion:.0%} correct")
    ax_criterion.grid(axis="y", alpha=0.2)
    ax_criterion.text(
        0.02, -0.22, "x = criterion not reached within phase",
        transform=ax_criterion.transAxes, fontsize=8)
    handles, labels = ax_criterion.get_legend_handles_labels()
    if handles:
        unique_handles = dict(zip(labels, handles))
        ax_criterion.legend(unique_handles.values(), unique_handles.keys(),
                            frameon=False, title="Training")

    fig.tight_layout()
    filename = (
        f"lit_reversal_mod_{mod_training}_ext_{ext_training}_"
        f"session_{session_length}_reversal_sessions_{reversal_sessions}_"
        f"n_{n}_criterion_{learning_criterion}_forget_{forget}.png"
    )
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    return fig