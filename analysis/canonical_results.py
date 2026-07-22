"""
This file utilizies plot-designs and modeling ideas from the literature on contingency degradation and outcome devaluation
to investigate the qualitative behavior of our model. 

The corresponding papers are mentioned before each plot.

This file focuses on analysing the simulated data in accordance with the classical literature and
standard plotting methods. 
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
Reference: Tricomi et al. (2009), Balleine and Dickison (1998)

Illustrations of behavior in plots typically used in classical instrumental learning.
They depict the pressing rate (here, the posterior) in pre-devaluation (here, training) and post-devaluation (here, devaluation), 
each for an agent with less and more extensive training (one can adjust this through parameter "training_lengths").
The plots can be analyzed analogous in degradation (although these types of plots are typical for investigating devaluation specifically).

Note: If inc_valued=False: Compared to the typical plots in the literature, this figure depicts no "valued" condition, just the "devalued". 
If inc_valued=True: The same plot, but just with the addition of the other action that led to no 
reward in training (here, a0) as the "valued" condition.
"""

def canon_results(
    task = "Devaluation", #either "Degradation", "Devaluation", "Omission"
    training_lengths = [20, 200],
    phi = .5,
    theta = .5,
    n = 400,
    forget = None,
    inc_valued = False,
    probe_offset = 5,
    window = 7,
    uncertainty = "sd"):

    if task == "Degradation" or task == "Omission": conditions = [
        {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
        {'name': 'Degradation', 'degradation': True, 'reversal': False, 'devaluation': False}
    ]
    elif task == "Devaluation": conditions = [
        {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
        {'name': 'Devaluation', 'degradation': False, 'reversal': False, 'devaluation': True}
    ]
    elif task == "Reversal": conditions = [
        {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
        {'name': 'Devaluation', 'degradation': False, 'reversal': True, 'devaluation': False}
    ]
    else: conditions = [
        {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
        {'name': 'Devaluation', 'degradation': False, 'reversal': False, 'devaluation': False}
    ]

    if task == "Degradation":  cont_deg, cont = np.array([0.85, 0.5]), np.array([0.0, 0.5])
    else: cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

    results = []

    for cond in conditions:
        for training in training_lengths:
            posteriors_a1 = []
            posteriors_a0 = []
            for pp in range(n):
                data_i = simulate_forget(degradation=cond['degradation'], reversal=cond['reversal'], devaluation=cond['devaluation'],
                                    training=training, phi_value=phi, theta_value=theta, trials=training + 200,
                                    p_oa_deg=cont_deg, p_oa=cont,
                                    forget_window=forget, 
                                    deterministic=True)
                #measure over a short window after training + probe_offset
                probe_start = training + probe_offset
                probe_end = probe_start + max(1, int(window))
                vals_a1 = []
                vals_a0 = []
                for row in data_i:
                    if probe_start <= row['i'] < probe_end:
                        vals_a1.append(row['posterior_a1'])
                        vals_a0.append(row['posterior_a0'])
                #fallback to single probe if window no rows
                if len(vals_a1) == 0:
                    for row in data_i:
                        if row['i'] == probe_start:
                            vals_a1.append(row['posterior_a1'])
                            vals_a0.append(row['posterior_a0'])
                            break
                #append per-model mean over the window
                posteriors_a1.append(np.mean(vals_a1))
                posteriors_a0.append(np.mean(vals_a0))
            avg_posterior_a1 = np.mean(posteriors_a1)
            avg_posterior_a0 = np.mean(posteriors_a0)
            sd_posterior_a1 = np.std(posteriors_a1, ddof=1) if len(posteriors_a1) > 1 else 0.0
            sd_posterior_a0 = np.std(posteriors_a0, ddof=1) if len(posteriors_a0) > 1 else 0.0
            sem_posterior_a1 = sd_posterior_a1 / np.sqrt(len(posteriors_a1)) if len(posteriors_a1) > 1 else 0.0
            sem_posterior_a0 = sd_posterior_a0 / np.sqrt(len(posteriors_a0)) if len(posteriors_a0) > 1 else 0.0
            results.append({'condition': cond['name'], 'training': training,
                            'action': 'devalued (a1)', 'posterior': avg_posterior_a1,
                            'posterior_sd': sd_posterior_a1, 'posterior_sem': sem_posterior_a1})
            results.append({'condition': cond['name'], 'training': training,
                            'action': 'valued (a0)', 'posterior': avg_posterior_a0,
                            'posterior_sd': sd_posterior_a0, 'posterior_sem': sem_posterior_a0})

    results_df = pd.DataFrame(results)

    if not inc_valued:

        plot_df = results_df[results_df['action'] == 'devalued (a1)'].copy()
        fig, ax = plt.subplots(figsize=(4, 4))
        colors = {training_lengths[0]: '#e3b023', training_lengths[1]: '#13487d'}
        for training in training_lengths:
            tr_df = plot_df[plot_df['training'] == training].copy()
            yerr = tr_df['posterior_sem'] if uncertainty == 'sem' else tr_df['posterior_sd']
            ax.errorbar(tr_df['condition'], tr_df['posterior'], yerr=yerr, fmt='o-', color=colors[training], linewidth=1.8, capsize=4, label=f'{training}-trial', alpha=0.9)
        ax.set_xlabel('Trial Phase')
        ax.legend(title='training')
        ax.text(0.35, 0.55, f"Phi = {phi}\nTheta = {theta}\nforget={forget}", 
                transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        ax.set_ylabel('Posterior Probability of Action 1')
        ax.set_title(f'{task}: Behavioral Results')
        plt.savefig(FIGURES_DIR / "devaluation_plot.png", dpi=300, bbox_inches="tight")
        filename = f"canon_results_{task}_probe_{probe_offset}_phi_{phi}_theta_{theta}_forget_{forget}.png"
        plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
        plt.show()
        return fig

    else: 
        condition_names = [cond['name'] for cond in conditions] 

        if task == 'Devaluation':
            action_labels = {'valued (a0)': '\'valued\' a0', 'devalued (a1)': '\'devalued\' a1'}
        elif task == 'Degradation' or "Omission":
            action_labels = {'valued (a0)': '\'non-degraded\' a0', 'devalued (a1)': '\'degraded\' a1'}

        fig, axes = plt.subplots(1, 2, figsize=(7, 4), sharey=True)
        fig.suptitle(f'{task}: Behavioral Results', fontsize=13)

        colors = {training_lengths[0]: '#661406', training_lengths[1]: '#2a1681'}
        markers = {training_lengths[0]: 'o', training_lengths[1]: 's'}

        for ax, cond_name in zip(axes, condition_names):
            cond_df = results_df[results_df['condition'] == cond_name]
            for training in training_lengths:
                tr_df = cond_df[cond_df['training'] == training].set_index('action')
                y = [tr_df.loc['valued (a0)', 'posterior'],
                    tr_df.loc['devalued (a1)', 'posterior']]
                yerr = [tr_df.loc['valued (a0)', f'posterior_{uncertainty}'],
                        tr_df.loc['devalued (a1)', f'posterior_{uncertainty}']]
                ax.errorbar(list(action_labels.values()), y,
                            yerr=yerr,
                            color=colors[training], marker=markers[training],
                            label=f'{training}-trial', linewidth=1.5,
                            linestyle='--' if training == training_lengths[0] else '-',
                            capsize=4)
            ax.set_title(cond_name, fontsize=11)
            ax.set_xlabel('outcome', fontsize=10)
            ax.set_xticks(list(action_labels.values()))
            ax.set_ylim(0, 1)

        axes[0].set_ylabel('Posterior probability of press', fontsize=10)
        axes[1].legend(title='training', fontsize=9)
        plt.tight_layout()
        filename = f"canon_results_valued_{task}_phi_{phi}_theta_{theta}_forget_{forget}_probe_{probe_offset}.png"
        plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
        plt.show()
        return fig



"""
Reference: Tricomi et al. (2009), Balleine and Dickinson (1998)

Similar to the plot above in structure, but the following plot investigates a habitual vs. a goal-oriented 
learner instead of extensive vs. limited training.
"""

def canon_results_learner(
    task = "Omission",  #either "Degradation", "Omission", "Devaluation" or "Reversal"
    training = 20,
    phi = .5,
    theta = .5,
    n = 400,
    forget = None,
    probe_offset = 10,
    window = 1):

    learn_type = {
    'strong habit learner': {'phi': 2, 'theta': 0.5}, 
    'weak habit learner': {'phi': 2, 'theta': 30}
    }

    if task == "Degradation" or task == "Omission":
        conditions = [
            {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
            {'name': 'Degradation', 'degradation': True, 'reversal': False, 'devaluation': False}
        ]
    elif task == "Devaluation":
        conditions = [
            {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
            {'name': 'Devaluation', 'degradation': False, 'reversal': False, 'devaluation': True}
        ]
    elif task == "Reversal":
        conditions = [
            {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
            {'name': 'Devaluation', 'degradation': False, 'reversal': True, 'devaluation': False}
        ]
    else:
        conditions = [
            {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
            {'name': 'Devaluation', 'degradation': False, 'reversal': False, 'devaluation': False}
        ]

    if task == "Degradation":  cont_deg, cont = np.array([0.85, 0.5]), np.array([0.0, 0.5])
    else: cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

    results = []

    for cond in conditions:
        for learner_name, par in learn_type.items():
            phi = par['phi']
            theta = par['theta']
            posteriors_a1 = []
            posteriors_a0 = []
            for pp in range(n):
                data_i = simulate_forget(degradation=cond['degradation'], reversal=cond['reversal'], devaluation=cond['devaluation'],
                                    training=training, phi_value=phi, theta_value=theta, trials=training + 200,
                                    p_oa_deg=cont_deg, p_oa=cont,
                                    forget_window=forget,
                                    deterministic=True)
                probe_start = training + probe_offset
                probe_end = probe_start + max(1, int(window))
                vals_a1 = []
                vals_a0 = []
                for row in data_i:
                    if probe_start <= row['i'] < probe_end:
                        vals_a1.append(row['posterior_a1'])
                        vals_a0.append(row['posterior_a0'])
                if len(vals_a1) == 0:
                    for row in data_i:
                        if row['i'] == probe_start:
                            vals_a1.append(row['posterior_a1'])
                            vals_a0.append(row['posterior_a0'])
                            break
                posteriors_a1.append(np.mean(vals_a1))
                posteriors_a0.append(np.mean(vals_a0))
            avg_posterior_a1 = np.mean(posteriors_a1)
            avg_posterior_a0 = np.mean(posteriors_a0)
            results.append({'condition': cond['name'],'learner': learner_name, 'action': 'devalued (a1)', 'posterior': np.mean(posteriors_a1)})
            results.append({'condition': cond['name'], 'learner': learner_name, 'action': 'valued (a0)', 'posterior': np.mean(posteriors_a0)})

    results_df = pd.DataFrame(results)

    plot_df = results_df[results_df['action'] == 'devalued (a1)'].copy()

    fig, ax = plt.subplots(figsize=(4, 4))

    learner_palette = {
        'strong habit learner': "#043F21",
        'weak habit learner': "#9E1645"
    }

    sns.lineplot(x='condition', y='posterior', hue='learner', data=plot_df, ax=ax, markers=True, dashes=False, palette=learner_palette)
    sns.scatterplot(x='condition', y='posterior', hue='learner', data=plot_df, ax=ax, s=100, palette=learner_palette, legend=False)

    ax.set_xlabel('Trial phase')
    ax.text(0.2, 0.2, f"training={training} \nforget={forget}", 
            transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax.set_ylabel('Posterior probability of action 1/Probability of press')
    ax.set_title(f'{task}: Behavioral results')
    filename = f"canon_results_learner_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig

def main():
    canon_results()
    canon_results_learner()

if __name__ == "__main__":
    main()
