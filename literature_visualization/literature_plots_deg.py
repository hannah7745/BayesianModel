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


#The N-C condition replays the omission group's test outcomes, independently
#of the N-C agent's own actions.
def lit_plot_omission(
        theta = .5,
        phi = .5,
        mod_training = 20,
        ext_training = 120,
        n = 100,
        test = 100,
        forget = None,
        baseline_window = 2,
        posterior_window = None,
        bootstrap_samples = 2000,
        bootstrap_seed = None,
        update_num = 1,
        om_window = 20,
        om_delay = 0):
    """Plot relative response rates and posterior trajectories after omission."""

    if n < 2:
        raise ValueError("n must be at least 2 for bootstrap confidence intervals")
    if test < 1:
        raise ValueError("test must be at least 1")
    if baseline_window < 1:
        raise ValueError("baseline_window must be at least 1")
    if om_window < 1 or om_window > test:
        raise ValueError("om_window must be between 1 and test")
    if om_delay < 0 or om_delay + om_window > test:
        raise ValueError("om_delay plus om_window must not exceed test")
    if posterior_window is None:
        posterior_window = test
    if posterior_window < 1 or posterior_window > test:
        raise ValueError("posterior_window must be between 1 and test")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be at least 1")

    training_durations = [("Mod", mod_training), ("Ext", ext_training)]
    for label, training in training_durations:
        if training < baseline_window:
            raise ValueError(
                f"baseline_window ({baseline_window}) cannot exceed "
                f"{label} training duration ({training})"
            )

    p_oa = np.array([0.0, 0.5])
    p_oa_omission = np.array([0.5, 0.0])
    summary = {}

    for label, training in training_durations:
        samples = {
            condition: {"baseline": [], "test": [], "posterior": []}
            for condition in ("Om", "N-C")
        }

        for _ in range(n):
            # The simulator switches when i > training; training - 1
            # therefore makes the first omission trial have index training.
            omission_rows = simulate_forget(
                degradation=True,
                training=training - 1,
                trials=training + test,
                phi_value=phi,
                theta_value=theta,
                p_oa=p_oa,
                p_oa_deg=p_oa_omission,
                forget_window=forget,
                update_num=update_num)
            yoked_outcomes = [
                row["o"] for row in omission_rows[training:training + test]
            ]
            yoked_rows = simulate_forget(
                degradation=True,
                training=training - 1,
                trials=training + test,
                phi_value=phi,
                theta_value=theta,
                p_oa=p_oa,
                p_oa_deg=p_oa_omission,
                forget_window=forget,
                update_num=update_num,
                outcome_schedule=yoked_outcomes,
                outcome_schedule_start=training)

            for condition, rows in (("Om", omission_rows), ("N-C", yoked_rows)):
                baseline_rows = rows[training - baseline_window:training]
                test_rows = rows[training:training + test]
                omission_window_rows = test_rows[om_delay:om_delay + om_window]
                posterior_rows = test_rows[:posterior_window]

                samples[condition]["baseline"].append(
                    np.mean([row["a"] for row in baseline_rows]))
                samples[condition]["test"].append(
                    np.mean([row["a"] for row in omission_window_rows]))
                samples[condition]["posterior"].append(
                    [row["posterior_a1"] for row in posterior_rows])

        for condition in ("Om", "N-C"):
            summary[(label, condition)] = {
                "baseline": np.asarray(samples[condition]["baseline"]),
                "test": np.asarray(samples[condition]["test"]),
                "posterior": np.asarray(samples[condition]["posterior"]),
            }

    rng = np.random.default_rng(bootstrap_seed)
    ratio_notes = []
    for rates in summary.values():
        baseline = rates["baseline"]
        test_rate = rates["test"]
        baseline_mean = np.mean(baseline)
        indices = rng.integers(0, n, size=(bootstrap_samples, n))
        bootstrap_baseline = np.mean(baseline[indices], axis=1)
        bootstrap_test = np.mean(test_rate[indices], axis=1)

        if baseline_mean == 0:
            rates["ratio"] = np.nan
            rates["ratio_ci"] = None
            ratio_notes.append("A group has a zero pooled baseline; its ratio is undefined")
            continue

        rates["ratio"] = 100 * np.mean(test_rate) / baseline_mean
        if np.any(bootstrap_baseline == 0):
            rates["ratio_ci"] = None
            ratio_notes.append(
                "A group has zero-baseline bootstrap samples; its ratio CI is unavailable")
        else:
            ratios = 100 * bootstrap_test / bootstrap_baseline
            rates["ratio_ci"] = np.percentile(ratios, [2.5, 97.5])

    if ratio_notes:
        warnings.warn(
            "Some relative rates or confidence intervals are undefined; "
            "see the plot annotation.",
            RuntimeWarning)

    fig, (ax_relative, ax_posterior) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    x = np.arange(len(training_durations))
    width = 0.32
    condition_colors = {"Om": "#808184", "N-C": "white"}

    for offset, condition in zip((-width / 2, width / 2), ("Om", "N-C")):
        values = [summary[(label, condition)] for label, _ in training_durations]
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
            color=condition_colors[condition],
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

    ax_relative.set_xticks(x, [label for label, _ in training_durations])
    ax_relative.set_ylabel("Relative rate of action 1 (% of baseline)") #"Relative rate of action 1 (% of baseline)"
    ax_relative.set_title(
        f"Omission Approximate Relative Press Rate")
    ax_relative.text(
        -0.08, 1.05, "c",
        transform=ax_relative.transAxes,
        ha="left", va="bottom", fontweight="bold")
    ax_relative.legend(frameon=False)
    ax_relative.set_ylim(bottom=0)
    if ratio_notes:
        ax_relative.text(
            0.02, 0.98, "\n".join(sorted(set(ratio_notes))),
            transform=ax_relative.transAxes,
            ha="left", va="top", fontsize=7)

    line_colors = {"Mod": "#2b7bc6", "Ext": "#031b32"}
    line_styles = {"Om": "-", "N-C": "--"}
    time = np.arange(1, posterior_window + 1)

    def bootstrap_mean_interval(values):
        boot_means = []
        batch_size = 100
        for start in range(0, bootstrap_samples, batch_size):
            batch = min(batch_size, bootstrap_samples - start)
            sample_indices = rng.integers(0, n, size=(batch, n))
            boot_means.append(np.mean(values[sample_indices], axis=1))
        boot_means = np.concatenate(boot_means, axis=0)
        return np.percentile(boot_means, [2.5, 97.5], axis=0)

    for label, _ in training_durations:
        for condition in ("Om", "N-C"):
            curves = summary[(label, condition)]["posterior"]
            mean_curve = np.mean(curves, axis=0)
            interval = bootstrap_mean_interval(curves)
            color = line_colors[label]
            style = line_styles[condition]
            line_label = f"{label}, {condition}"
            ax_posterior.plot(
                time, mean_curve, color=color, linestyle=style, label=line_label)
            ax_posterior.fill_between(
                time, interval[0], interval[1], color=color, alpha=0.12)

    ax_posterior.axvline(0, color="#808184", linestyle=":", linewidth=1)
    ax_posterior.set_xlabel("Trials after omission begins")
    ax_posterior.set_ylabel("Posterior probability of action 1")
    ax_posterior.set_title("Posterior Adaptation")
    ax_posterior.text(
        -0.08, 1.05, "d",
        transform=ax_posterior.transAxes,
        ha="left", va="bottom", fontweight="bold")
    ax_posterior.set_ylim(0, 1)
    ax_posterior.legend(frameon=False)

    fig.tight_layout()
    filename = (
        f"lit_omission_mod_{mod_training}_ext_{ext_training}_n_{n}_"
        f"test_{test}_baseline_{baseline_window}_om_delay_{om_delay}_"
        f"om_window_{om_window}_"
        f"posterior_{posterior_window}_update_num_{update_num}_forget_{forget}.png"
    )
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    return fig




"""

Plot for degradation and reacquisition

"""




def lit_plot_degradation(
        theta=.5,
        phi=.5,
        training=100,
        n=200,
        phase_trials=100,
        degradation_tests=2,
        forget=None,
        training_window=2,
        phase_window=20,
        update_num=1):
    """Plot action-1 rates across training, degradation, and reacquisition."""

    positive_integers = {
        "training": training,
        "n": n,
        "phase_trials": phase_trials,
        "degradation_tests": degradation_tests,
        "training_window": training_window,
        "phase_window": phase_window,
    }
    for name, value in positive_integers.items():
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1):
            raise ValueError(f"{name} must be a positive integer")

    config = task_config("Degradation")
    phases = [("training", training)]
    for test_index in range(degradation_tests):
        phases.append(("degradation", phase_trials))
        if test_index < degradation_tests - 1:
            phases.append(("reacquisition", phase_trials))

    total_trials = sum(duration for _, duration in phases)
    session_counts = [
        (duration + (training_window if phase_name == "training" else phase_window) - 1)
        // (training_window if phase_name == "training" else phase_window)
        for phase_name, duration in phases
    ]
    total_sessions = sum(session_counts)
    session_rates = np.empty((n, total_sessions), dtype=float)

    for run in range(n):
        rows = simulate_forget(
            degradation=True,
            trials=total_trials,
            training=training,
            phi_value=phi,
            theta_value=theta,
            p_oa=config["p_oa"],
            p_oa_deg=config["p_oa_deg"],
            forget_window=forget,
            update_num=update_num,
            phase_schedule=phases)
        actions = np.fromiter((row["a"] for row in rows), dtype=float, count=total_trials)

        session_index = 0
        trial_start = 0
        for phase_name, duration in phases:
            window = training_window if phase_name == "training" else phase_window
            for start in range(trial_start, trial_start + duration, window):
                end = min(start + window, trial_start + duration)
                session_rates[run, session_index] = np.mean(actions[start:end])
                session_index += 1
            trial_start += duration

    mean_rates = np.mean(session_rates, axis=0)
    x = np.arange(1, total_sessions + 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, mean_rates, marker="o", markersize=3, color="#031b32")

    phase_centers = []
    phase_labels = []
    session_boundary = 0
    for index, ((phase_name, duration), count) in enumerate(zip(phases, session_counts)):
        phase_centers.append(session_boundary + (count + 1) / 2)
        phase_labels.append(f"{phase_name.title()}\n({duration} trials)")
        session_boundary += count
        if index < len(phases) - 1:
            ax.axvline(session_boundary + .5, color="#808184", linewidth=1)

    ax.set_xticks(phase_centers, phase_labels)
    ax.set_xlim(.5, total_sessions + .5)
    ax.set_ylim(-.03, 1.03)
    ax.set_xlabel(
        f"Sessions ({training_window}-trial training, "
        f"{phase_window}-trial later windows)"
    )
    ax.set_ylabel("Action 1 rate")
    ax.set_title(
        f"Contingency degradation and reacquisition "
        f"(n={n}, \u03c6={phi}, \u03b8={theta})"
    )
    fig.tight_layout()

    filename = (
        f"lit_degradation_training_{training}_phase_{phase_trials}_"
        f"tests_{degradation_tests}_n_{n}_training_window_{training_window}_"
        f"phase_window_{phase_window}_update_num_{update_num}_forget_{forget}.png"
    )
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    return fig