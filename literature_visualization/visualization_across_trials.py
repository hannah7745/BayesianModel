import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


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

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"`pgmpy\.estimators\.StructureScore` is deprecated.*",
        category=FutureWarning,
    )
    from model_forget import simulate_forget

from utils import task_config


def visualize_across_trials(
        training_by_task=None,
        post_training_trials=700,
        n_simulations=100,
        phi_value=1,
        theta_value=1,
        forget_window=None,
        eta_table=None,
        include_variance=False,
        save=True, 
        deterministic=False):
    """Plot prior, posterior, task-set support, and surprise over trials.

    ``training_by_task`` maps each task name to ``{"Moderate": n, "Extensive": n}``.
    ``post_training_trials`` is the fixed total number of trials plotted for each
    training duration, rather than extra trials appended after training.
    Optional shading shows one standard deviation across independent simulations.
    """
    tasks = ("Reversal", "Devaluation", "Omission")
    labels = ("Moderate", "Extensive")

    if training_by_task is None:
        training_by_task = {
            "Reversal": {"Moderate": 50, "Extensive": 200},
            "Devaluation": {"Moderate": 10, "Extensive": 100},
            "Omission": {"Moderate": 50, "Extensive": 200},
        }

    if eta_table is None:
        eta_table = np.array([[1, 1], [1, 1]], dtype=float)

    metrics = (
        ("posterior_a1", "Posterior P(a_1|o_g,s)", True),
        ("p_a1", "Prior P(a_1|s)", True),
        ("task_set_a1", "Task set P(o_g|a_1,s)", True),
        ("surprise", "Surprise (nats)", False),
    )
    colors = {"Moderate": "#076EAA", "Extensive": "#080849"}
    line_styles = {"Moderate": "-", "Extensive": "-"}
    fig, axes = plt.subplots(
        len(metrics), len(tasks), figsize=(17, 10), sharex="col"
    )
    fig.subplots_adjust(
        left=0.11, right=0.99, bottom=0.20, top=0.91,
        hspace=0.30, wspace=0.13
    )

    for column, task in enumerate(tasks):
        conditions = task_config(task)
        for label in labels:
            training = int(training_by_task[task][label])
            #trials = training + int(post_training_trials)
            trials = post_training_trials
            runs = {metric[0]: [] for metric in metrics}

            for _ in range(int(n_simulations)):
                data = simulate_forget(
                    degradation=conditions["deg"],
                    devaluation=conditions["dev"],
                    reversal=conditions["rev"],
                    training=training,
                    trials=trials,
                    phi_value=phi_value,
                    theta_value=theta_value,
                    eta_table=eta_table,
                    p_oa_deg=conditions["p_oa_deg"],
                    p_oa=conditions["p_oa"],
                    forget_window=forget_window,
                    deterministic=deterministic,
                    update_num=1
                )
                runs["posterior_a1"].append(
                    [row["posterior_a1"] for row in data]
                )
                runs["p_a1"].append([row["p_a1"] for row in data])
                likelihood_key = (
                    "p_r_given_a" if task == "Devaluation"
                    else "p_o1_given_a1"
                )
                runs["task_set_a1"].append(
                    [row[likelihood_key] for row in data]
                )
                runs["surprise"].append([row["surprise"] for row in data])

            x = np.arange(trials)
            for row_index, (metric, _, is_probability) in enumerate(metrics):
                values = np.asarray(runs[metric], dtype=float)
                mean = values.mean(axis=0)
                ax = axes[row_index, column]
                ax.plot(
                    x, mean, color=colors[label],
                    linestyle=line_styles[label], linewidth=1.8
                )
                if include_variance:
                    spread = (
                        values.std(axis=0, ddof=1)
                        if n_simulations > 1 else np.zeros(trials)
                    )
                    ax.fill_between(
                        x, mean - spread, mean + spread,
                        color=colors[label], alpha=0.14, linewidth=0
                    )
                if is_probability:
                    ax.set_ylim(-0.02, 1.02)

            manipulation_start = training if task == "Devaluation" else training + 1
            for ax in axes[:, column]:
                ax.axvline(
                    manipulation_start, color=colors[label], alpha=0.95,
                    linestyle="--", linewidth=2.2
                )

        axes[0, column].set_title(
            task, fontsize=14, fontweight="bold"
        )
        axes[-1, column].set_xlabel(
            "Trial index", fontsize=14, fontweight="bold"
        )

    for row_index, (_, ylabel, _) in enumerate(metrics):
        axes[row_index, 0].set_ylabel(
            ylabel, fontsize=12.5, fontweight="bold"
        )
    for panel_index, ax in enumerate(axes.flat):
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=10)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(
            -0.035, 1.025, chr(ord("a") + panel_index),
            transform=ax.transAxes, va="bottom", ha="right",
            fontsize=17, fontweight="bold", clip_on=False
        )

    legend_handles = [
        Line2D(
            [0], [0], color=colors[label], linestyle=line_styles[label],
            linewidth=2, label=label
        )
        for label in labels
    ]
    legend_handles.append(
        Line2D(
            [0], [0], color="#333333", linestyle="--", linewidth=1.5,
            label="Manipulation Start"
        )
    )
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 0.09),
        prop={"size": 16, "weight": "bold"}
    )
    fig.text(
        0.5, 0.04,
        "Devaluation: r_goal replaces o_goal in the posterior and task-set likelihood.",
        ha="center", va="bottom", fontsize=12
    )
    fig.suptitle(
        "Learning Across Trials: Mean Over Task Simulations"
        + ("; shading shows +/- 1 SD" if include_variance else ""),
        fontsize=16, fontweight="bold"
    )

    if save:
        fig.savefig(
            FIGURES_DIR / "inference_across_trials_deterministic.png",
            dpi=300, bbox_inches="tight"
        )

    return fig


def visualize_zero_contingency(
        training_by_duration=None,
        post_training_trials=400,
        n_simulations=100,
        phi_value=1,
        theta_value=1,
        forget_window=None,
        include_variance=False,
        save=True,
        deterministic=False):
    """Plot the four inference measures for the zero-contingency task.

    ``training_by_duration`` maps ``"Moderate"`` and ``"Extensive"`` to
    their training trial counts. The total plotted trial count is fixed by
    ``post_training_trials``, matching ``visualize_across_trials``.
    """
    if training_by_duration is None:
        training_by_duration = {"Moderate": 50, "Extensive": 200}

    labels = ("Moderate", "Extensive")
    
    conditions = task_config("Degradation")
    metrics = (
        ("posterior_a1", "Posterior P(a_1|o_g,s)", True),
        ("p_a1", "Prior P(a_1|s)", True),
        ("task_set_a1", "Task set P(o_g|a_1,s)", True),
        ("surprise", "Surprise (nats)", False),
    )
    colors = {"Moderate": "#076EAA", "Extensive": "#080849"}
    fig, axes = plt.subplots(
        len(metrics), 1, figsize=(11, 9), sharex=True
    )
    fig.subplots_adjust(
        left=0.15, right=0.98, bottom=0.17, top=0.91, hspace=0.28
    )

    trials = int(post_training_trials)
    for label in labels:
        training = int(training_by_duration[label])
        runs = {metric[0]: [] for metric in metrics}
        for _ in range(int(n_simulations)):
            data = simulate_forget(
                degradation=conditions["deg"],
                devaluation=conditions["dev"],
                reversal=conditions["rev"],
                training=training,
                trials=trials,
                phi_value=phi_value,
                theta_value=theta_value,
                p_oa_deg=conditions["p_oa_deg"],
                p_oa=conditions["p_oa"],
                forget_window=forget_window,
                deterministic=deterministic,
                update_num=1,
            )
            runs["posterior_a1"].append(
                [row["posterior_a1"] for row in data]
            )
            runs["p_a1"].append([row["p_a1"] for row in data])
            runs["task_set_a1"].append(
                [row["p_o1_given_a1"] for row in data]
            )
            runs["surprise"].append([row["surprise"] for row in data])

        x = np.arange(trials)
        for row_index, (metric, _, is_probability) in enumerate(metrics):
            values = np.asarray(runs[metric], dtype=float)
            mean = values.mean(axis=0)
            ax = axes[row_index]
            ax.plot(x, mean, color=colors[label], linewidth=1.8)
            if include_variance:
                spread = (
                    values.std(axis=0, ddof=1)
                    if n_simulations > 1 else np.zeros(trials)
                )
                ax.fill_between(
                    x, mean - spread, mean + spread,
                    color=colors[label], alpha=0.14, linewidth=0
                )
            if is_probability:
                ax.set_ylim(-0.02, 1.02)

        for ax in axes:
            ax.axvline(
                training + 1, color=colors[label], alpha=0.95,
                linestyle="--", linewidth=2.2
            )

    for row_index, (_, ylabel, _) in enumerate(metrics):
        axes[row_index].set_ylabel(ylabel, fontsize=12, fontweight="bold")
    for panel_index, ax in enumerate(axes):
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=10)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # ax.text(
        #     -0.035, 1.025, chr(ord("a") + panel_index),
        #     transform=ax.transAxes, va="bottom", ha="right",
        #     fontsize=15, fontweight="bold", clip_on=False
        # )
    axes[-1].set_xlabel("Trial index", fontsize=14, fontweight="bold")

    legend_handles = [
        Line2D(
            [0], [0], color=colors[label], linewidth=2, label=label
        )
        for label in labels
    ]
    legend_handles.append(
        Line2D(
            [0], [0], color="#333333", linestyle="--", linewidth=1.5,
            label="Manipulation Start"
        )
    )
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 0.075),
        prop={"size": 13, "weight": "bold"}
    )
    fig.text(
        0.5, 0.025,
        "Zero contingency: p(o=1|a=0,s) = p(o=1|a=1,s) = 0.5 after manipulation.",
        ha="center", va="bottom", fontsize=11
    )
    fig.suptitle(
        "Zero-Contingency Degradation: Mean Over Task Simulations"
        + ("; shading shows +/- 1 SD" if include_variance else ""),
        fontsize=16, fontweight="bold"
    )

    if save:
        fig.savefig(
            FIGURES_DIR / "zero_contingency_across_trials.png",
            dpi=300, bbox_inches="tight"
        )

    return fig


if __name__ == "__main__":
    visualize_across_trials()
    visualize_zero_contingency()
