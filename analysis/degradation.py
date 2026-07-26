"""
This file utilizies plot-designs and modeling ideas from the literature on contingency degradation and outcome devaluation
to investigate the qualitative behavior of our model. 

The corresponding papers are mentioned before each plot.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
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


"""
Reference: Vaghi et al. (2019)

Simulations of different contingencies between a-o.
Delta = p(o_g|a1) - p(o_g|a0)
When delta<0: other action than the previously learned has a higher chance of leading to desired outcome.
 
Two different plots follow that use the function/list "contingencies". 
"""
def contingencies():
    contingencies = [
        {
            'name': 'deltap_neg_0.4',
            'deltap': -0.4,
            'p_oa_deg': np.array([0.95, 0.55]),
            'p_oa': np.array([0.0, 0.55])
        },
        {
            'name': 'deltap_neg_0.2',
            'deltap': -0.2,
            'p_oa_deg': np.array([0.95, 0.75]),
            'p_oa': np.array([0.0, 0.75])
        },
        {
            'name': 'deltap_0',
            'deltap': 0.0,
            'p_oa_deg': np.array([0.75, 0.75]),
            'p_oa': np.array([0.0, 0.75])
        },
        {
            'name': 'deltap_0.2',
            'deltap': 0.2,
            'p_oa_deg': np.array([0.55, 0.75]),
            'p_oa': np.array([0.0, 0.75])
        },
        {
            'name': 'deltap_0.4',
            'deltap': 0.4,
            'p_oa_deg': np.array([0.35, 0.75]),
            'p_oa': np.array([0.0, 0.75])
        },
        {
            'name': 'deltap_0.8',
            'deltap': 0.8,
            'p_oa_deg': np.array([0.15, 0.75]),
            'p_oa': np.array([0.0, 0.75])
        }
    ]
    return contingencies


"""
This plot depicts the behavior in pre-degradation (here, training) and post-degradation (here, degraded), 
specifically for different contingencies. 
"""

def deg_diff_contincengies(
        training = 20,
        phi = 0.5,
        theta = 0.5,
        n = 400,
        after_trials = 100, #trial after degradation has kicked in
        forget = 50):

    results = []
    for cond in contingencies():
        for phase, trial_i in [('training', training), ('degraded', after_trials)]:
            posteriors = []
            for pp in range(n):
                data_i = simulate_forget(degradation=True, reversal=False, devaluation=False,training=training, phi_value=phi, theta_value=theta, 
                                    trials=after_trials + 1, p_oa_deg=cond['p_oa_deg'], p_oa=cond['p_oa'], forget_window=forget)
                row = next(row for row in data_i if row['i'] == trial_i)
                posteriors.append(row['posterior_a1'])

            results.append({
                'contingency': cond['name'],
                'phase': phase,
                'posterior_a1': np.mean(posteriors)
            })

    results_df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(x='contingency', y='posterior_a1', hue='phase',
                marker='o', data=results_df, ax=ax)
    ax.text(0.90, 0.95, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\ntraining=" + str(training), transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax.set_xlabel('Contingency')
    ax.set_ylabel('Posterior probability of action 1')
    ax.set_title('Training vs degraded response across contingencies - Forgetting effects')
    filename = f"degradation_diff_contingencies_phi_{phi}_theta_{theta}_training_{training}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig



"""
This plot compares their results on OCD (strong habitual tendencies) vs. Control (weak) habit learners. 
Our model implements this through changing phi and theta (learning inertia). 

Vary the learning inertia in dictionary "learn_type".
"""
def deg_habit_learner(
        training = 100,
        n = 400,
        after_trials = 60, #trial after degradation has kicked in
        forget = None):


    learn_type = {
    'Fast Habit Learner': {'phi': 5, 'theta': 0.5}, 
    'Slow Habit Learner': {'phi': 5, 'theta': 30}
    }


    results = []
    for cond in contingencies():
        for learner_name, par in learn_type.items():
            phi = par['phi']
            theta = par['theta']
            
            posteriors = []
            for pp in range(n):
                data_i = simulate_forget(degradation=True, reversal=False, devaluation=False, training=training, 
                                        phi_value=phi, theta_value=theta, 
                                        trials=after_trials + 1, p_oa_deg=cond['p_oa_deg'], p_oa=cond['p_oa'], 
                                        forget_window=forget, deterministic=True)
                row = next(row for row in data_i if row['i'] == after_trials)
                posteriors.append(row['posterior_a1'])

            results.extend({
                'contingency': cond['name'],
                'learner': learner_name,
                'posterior_a1': posterior
            } for posterior in posteriors)

    results_df = pd.DataFrame(results)
    summary_df = (
        results_df.groupby(['contingency', 'learner'], as_index=False)['posterior_a1']
        .agg(posterior_a1='mean')
    )
    summary_df['posterior_sd'] = (
        results_df.groupby(['contingency', 'learner'])['posterior_a1']
        .apply(lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0)
        .to_numpy()
    )

    contingency_levels = [cond['name'] for cond in contingencies()]
    summary_df['contingency'] = pd.Categorical(summary_df['contingency'], categories=contingency_levels, ordered=True)
    summary_df = summary_df.sort_values(['learner', 'contingency'])

    fig, ax = plt.subplots(figsize=(8, 6))
    for learner_name, color in zip(learn_type.keys(), ["#e3b023", "#13487d"]):
        learner_df = summary_df[summary_df['learner'] == learner_name]
        x = np.arange(len(learner_df))
        ax.errorbar(
            x,
            learner_df['posterior_a1'],
            yerr=learner_df['posterior_sd'],
            fmt='-o',
            color=color,
            label=learner_name,
            capsize=3,
            markersize=4,
            linewidth=1.5,
            elinewidth=1.2,
        )

    ax.set_xticks(np.arange(len(contingency_levels)))
    ax.set_xticklabels(contingency_levels, rotation=45, ha='right')
    ax.legend(title='Learner')
    o_phi = learn_type['Fast Habit Learner']['phi']
    o_theta = learn_type['Fast Habit Learner']['theta']
    c_phi = learn_type['Slow Habit Learner']['phi']
    c_theta = learn_type['Slow Habit Learner']['theta']
    info_text = (
        f"Fast Habit, Low Inertia: Phi={o_phi}, Theta={o_theta}\n" 
        f"Slow Habit, High Inertia: Phi={c_phi}, Theta={c_theta}\n"
        f"n = {n}\ntraining = {training}\nforget = {forget}"
    )
    ax.text(0.98, 0.02, info_text, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax.set_xlabel('Contingency')
    ax.set_ylabel('Posterior Probability of Action 1')
    ax.set_title('Effect of Learning Inertia - Degraded Response Across Contingencies')
    filename = f"degradation_habit_phi_{phi}_theta_{theta}_training_{training}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig

def main():
    deg_diff_contincengies()
    deg_habit_learner()


if __name__ == "__main__":
    main()

