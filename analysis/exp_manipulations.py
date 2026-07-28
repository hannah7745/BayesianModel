"""
This file utilizies plot-designs and modeling ideas from the literature on contingency degradation and outcome devaluation
to investigate the qualitative behavior of our model. 

The corresponding papers are mentioned before each plot, where necessary parameters can also be adjusted.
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
from utils import task_config, task_conditions


"""
Reference: Miller et al. (2019)

This replicates their plot for reversal learning (Figure 3 in their paper).
The plot depicts the posterior for action 1 and action 0 along all trials, pre- and post-task. 
Especially in reversal learning, the adaption slope is recognizable (with adaption speed differing depending on overtraining, inertia, and forgetting).

"""
def exp_manipulations_reversal(
        task = "Reversal", #possibly, there are other options: "Degradation", "Omission", "Devaluation"
        theta = .5, #fixed theta
        phi = .5, #fixed
        training = 20,
        n = 100,
        trials =700,
        forget = None):

    task_conditions = task_config(task)
    deg = task_conditions["deg"]
    dev = task_conditions["dev"]
    rev = task_conditions["rev"]
    cont_deg = task_conditions["p_oa_deg"]
    cont = task_conditions["p_oa"]

    eta = np.array([[1, 1], [1, 1]], dtype=float) #this is satiety
    #eta = np.array([[1, 99], [99, 1]], dtype=float) #aversion
    fig, ax = plt.subplots(figsize=(8, 2))
    #------
    curves_a0 = []
    curves_a1 = []
    for _ in range(n):
        data = pd.DataFrame(simulate_forget(
        devaluation=dev, degradation=deg, reversal=rev, phi_value=phi, theta_value=theta,
        training=training, trials=trials, eta_table=eta, p_oa_deg=cont_deg, p_oa=cont, forget_window=forget, deterministic=True))
        curves_a0.append(data['posterior_a0'].values)
        curves_a1.append(data['posterior_a1'].values)
        #curves_a0.append(data['p_a0'].values)
        #curves_a1.append(data['p_a1'].values)
    mean_curve_a0 = np.mean(curves_a0, axis=0)
    mean_curve_a1 = np.mean(curves_a1, axis=0)
    ax.plot(mean_curve_a0, label=f'φ={phi}, θ={theta} (a=0)', color="#e3b023")
    ax.plot(mean_curve_a1, label=f'φ={phi}, θ={theta} (a=1)', color="#13487d")
    ax.set_xlabel('Trial')
    ax.set_ylabel('Posterior p(a|s,o)')
    ax.axvline(training, color='#808080', linestyle='--', label='training end')
    if forget is not None:
        ax.set_title(f'{task.capitalize()}: Choice Probability (Forget={forget})')
    else:
        ax.set_title(f'{task.capitalize()}: Choice Probability')
    ax.legend()
    filename = f"exp_manipulations_reversal_{task}_training_{training}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig



"""
Reference: Miller et al. (2019)

These plots show the effects of overtraining (Figure 4 in Miller et al. (2019))

Notes: Miller et al. (2019) use an a-o contingency of 50%, their learning mechanism is therefore not deterministic.
To simulate this, set deterministic=False within the "simulate_forget" function.
They tested effects of omission and devaluation.
"""

def exp_manipulations_overtraining(
        task = "Devaluation", #Either "Degradation", "Omission", "Devaluation" or "Reversal"
        training_lengths = np.arange(5, 100, 5),
        phi = .5,
        theta = .5,
        n = 150,
        forget = None):

    conditions = task_conditions(task)

    if task == "Degradation":  cont_deg, cont = np.array([0.85, 0.5]), np.array([0.0, 0.5])
    else: cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

    results = []

    for cond in conditions:
        for training in training_lengths:
            posteriors = []
            for pp in range(n):
                data_i = simulate_forget(degradation=cond['degradation'], reversal=cond['reversal'], devaluation=cond['devaluation'],
                                    training=training, phi_value=phi, theta_value=theta, trials=training + 11,
                                    p_oa_deg=cont_deg, p_oa=cont, 
                                    deterministic=False, 
                                    forget_window=forget)
                for row in data_i:
                    if row['i'] == training + 10:
                        posteriors.append(row['posterior_a1'])
                        break
            avg_posterior = np.mean(posteriors)
            sd_posterior = np.std(posteriors, ddof=1) if len(posteriors) > 1 else 0.0
            sem_posterior = sd_posterior / np.sqrt(len(posteriors)) if len(posteriors) > 1 else 0.0
            results.append({'condition': cond['name'], 'training': training, 'posterior_a1': avg_posterior,
                            'posterior_sd': sd_posterior, 'posterior_sem': sem_posterior})

    results_df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(5, 3))
    for cond_name, color in zip(results_df['condition'].unique(), ["#13487d", "#e3b023"]):
        cond_df = results_df[results_df['condition'] == cond_name]
        ax.errorbar(cond_df['training'], cond_df['posterior_a1'], yerr=cond_df['posterior_sd'],
                    fmt='-o', color=color, label=cond_name, capsize=3, markersize=4)
    ax.legend(title='condition')
    ax.set_xlabel('Number of Trials in Training Phase')
    ax.set_ylabel('Posterior Probability a=1')
    ax.set_title(f'{task}: Overtraining Effects')
    ax.text(
        0.98, 0.02,
        "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\nForget=" + str(forget),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )
    filename = f"exp_manipulations_overtraining_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig



"""
Reference: Miller et al. (2019), Yin and Knowlton (2006), Balleine and Dickinson (1998)

Simulation of lesions by deactivating the learning parameters (Using only the vb or vf model).
Lesioning the goal-directed system (DMS) by vf=False and/or the habit system (DLS) by vb=False. 

This plot corresponds to the depiction by Miller et al. (2019) (Figure 6 in their paper).
"""

def exp_manipulations_lesions(
        task = "Degradation", #either "Degradation", "Omission", "Reversal" or "Devaluation"
        trials = 450,
        n = 250,
        phi = 0.5,
        theta = 0.5,
        forget = None):


    training_conditions = [
        ('Limited Training', 20),
        ('Extensive Training', 200),
    ]

    systems = [
        ('vf/lesion GD', dict(vf=True, vb=False)),
        ('combined/no lesion', dict(vf=True, vb=True)),
        ('vb/lesion H', dict(vf=False, vb=True)),
    ]

    conditions = task_conditions(task)

    flags = conditions[1]  
    deg_val = flags['degradation']
    dev_val = flags['devaluation']
    rev_val = flags['reversal']

    if task == "Degradation":  cont_deg, cont = np.array([0.85, 0.5]), np.array([0.0, 0.5])
    else: cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

    data = []
    for training_label, training in training_conditions:
        for label, kwargs in systems:
            for pp in range(n):
                sim = simulate_forget(degradation=deg_val, devaluation=dev_val, reversal=rev_val, training=training, 
                                    trials=trials, phi_value=phi, theta_value=theta, vf=kwargs['vf'], vb=kwargs['vb'], 
                                    p_oa_deg=cont_deg, p_oa=cont,
                                    forget_window=forget, 
                                    deterministic=False)
                df = pd.DataFrame(sim)
                df['pp'] = pp
                df['system'] = label
                df['training_condition'] = training_label

                before_measure = max(0, training - 1)
                after_measure = training + 40
                df['phase'] = np.where(df['i'] == before_measure, 'before', np.where(df['i'] == after_measure, 'after', None))
                df = df[df['phase'].notna()].copy()
                data.append(df)

    data = pd.concat(data, ignore_index=True)

    g = sns.FacetGrid(data, col='training_condition', height=4.6, aspect=0.9)
    for ax, training_condition in zip(g.axes.flat, g.col_names):
        subset = data[data['training_condition'] == training_condition]
        if training_condition == 'Limited Training':
            palette = {'before': '#8FB8DA', 'after': "#EB6171"}
        else:
            palette = {'before': '#2267AC', 'after': '#B0103B'}

        sns.barplot(
            data=subset,
            x='system',
            y='posterior_a1',
            hue='phase',
            hue_order=['before', 'after'],
            palette=palette,
            estimator=np.mean,
            errorbar='sd',
            capsize=0.08,
            errcolor='0.25',
            errwidth=1.2,
            width=0.7,
            ax=ax,
        )

    g.add_legend(title='Phase', bbox_to_anchor=(1.02, 1.0), loc='upper left')
    g.set_axis_labels('System', 'Posterior p(a=1)')
    g.set_titles(col_template='{col_name}')
    plt.suptitle(f'Lesion Simulation — {task}', y=1.02, fontsize=14)
    for ax in g.axes.flat:
        ax.tick_params(axis='both', labelsize=10)
        for label in ax.get_xticklabels():
            label.set_fontsize(10)
        for label in ax.get_yticklabels():
            label.set_fontsize(10)
        ax.set_xlabel(ax.get_xlabel(), fontsize=11)
        ax.set_ylabel(ax.get_ylabel(), fontsize=11)
    g.fig.subplots_adjust(right=0.80)
    plt.tight_layout()
    filename = f"exp_manipulations_lesions_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return g.fig

def main():
    exp_manipulations_reversal()
    exp_manipulations_overtraining()
    exp_manipulations_lesions()

if __name__ == "__main__":
    main()