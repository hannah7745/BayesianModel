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


"""
Reference: Greenstreet et al. (2025)

Depiction of model behavior when tested on no tasks, separated into purely automatic (vf) and controlled (vb) 
learning systems and the combination of both.
"""

def supp_model(
        training = 201, 
        trials = 200,
        n = 300,
        phi = 0.5,
        theta = 0.5,
        forget = None,
        task = "No Task"):

    systems = [
        ('combined', dict(vf=True, vb=True)),
        ('vf-only', dict(vf=True, vb=False)),
        ('vb-only', dict(vf=False, vb=True)),
    ]

    if task == "No Task": rev_val, deg_val, dev_val = False, False, False
    elif task == "Reversal": rev_val, deg_val, dev_val = True, False, False
    elif task == "Degradation" or task == "Omission": rev_val, deg_val, dev_val = False, True, False
    elif task == "Devaluation": rev_val, deg_val, dev_val = False, False, True

    if task == "Degradation":  cont_deg, cont = np.array([0.85, 0.5]), np.array([0.0, 0.5])
    else: cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

    data = []
    for label, kwargs in systems:
        for pp in range(n):
            sim = simulate_forget(degradation=deg_val, devaluation=dev_val, reversal=rev_val, training=training, 
                                trials=trials, phi_value=phi, theta_value=theta, vf=kwargs['vf'], vb=kwargs['vb'],
                                p_oa_deg=cont_deg, p_oa=cont, 
                                forget_window=forget, deterministic=True)
            df = pd.DataFrame(sim)
            df['pp'] = pp
            df['system'] = label
            data.append(df)

    data = pd.concat(data, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(x='i',y='posterior_a1', hue='system', data=data,estimator='mean', ax=ax,
        palette={'combined': 'grey', 'vf-only': 'blue', 'vb-only': 'red'})
    ax.axvline(training, color='red', linestyle='--', label='Training end')
    ax.set_xlabel('Trial')
    ax.set_ylabel('Posterior probability of action 1')
    ax.set_title('Comparing systems - Forgetting effects')
    ax.legend(title='System')
    plt.tight_layout()
    filename = f"supplementary_model_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig



"""
Reference: no specific reference. 
This plot generates an untangled posterior to see the interactions between likelihood and prior.

In degradation: p(o|s,a) * p(a|s)
In devaluation: p(r|s,a) * p(a|s)
"""

def supp_posterior(
        task = "Degradation", #either "Degradation", "Omission", "Devaluation" or "Reversal"
        training = 50,
        trials =350,
        phi = .5,
        theta = .5,
        n = 300,
        forget = 25): #Integer or None


    if task == "Reversal": rev_val, deg_val, dev_val = True, False, False
    elif task == "Degradation" or task == "Omission": rev_val, deg_val, dev_val = False, True, False
    elif task == "Devaluation": rev_val, deg_val, dev_val = False, False, True

    if task == "Degradation":  cont_deg, cont = np.array([0.85, 0.5]), np.array([0.0, 0.5])
    else: cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

    data_pos = pd.DataFrame()
    for pp in range(n):
        data_i = simulate_forget(reversal=rev_val, degradation=deg_val, devaluation=dev_val,
                            training=training, phi_value=phi, theta_value=theta, trials=trials, forget_window=forget, 
                            p_oa_deg=cont_deg, p_oa=cont, deterministic=True)
        data_i = pd.DataFrame(data_i)
        data_i['pp'] = pp
        data_i['type'] = 'combined'
        data_pos = pd.concat((data_pos, data_i))

    if task == "Reversal" or task == "Degradation":
        data_long = data_pos.melt(id_vars=['i', 'type'], value_vars=['posterior_a1', #'p_o_given_s', 
                                                                'p_o1_given_a1', 'p_a1', 'p_o1_given_a0'], 
                            var_name='Probabilities', value_name='value')
        data_long['Probabilities'] = data_long['Probabilities'].replace({
        'posterior_a1': 'Posterior for action 1', #general posterior
        'p_o1_given_a1': 'P(o=1|a=1, s)', #phi
        'p_o1_given_a0': 'P(o=1|a=0, s)', #phi
        'p_a1': 'P(a=1|s)', #theta
        #'p_o_given_s': 'P(o|s)' #normalization
        })
    elif task == "Devaluation":
        data_long = data_pos.melt(id_vars=['i', 'type'], value_vars=['posterior_a1', 'p_o1_given_a1', 'p_a1', #'p_o_given_s', 
                                                                'p_r_given_a', 'p_r_given_s', 'p_o1_given_a0'], 
                            var_name='Probabilities', value_name='value')
        data_long['Probabilities'] = data_long['Probabilities'].replace({
        'posterior_a1': 'Posterior for action 1', #general posterior
        'p_o1_given_a1': 'P(o=1|a=1, s)', #phi
        'p_o1_given_a0': 'P(o=1|a=0, s)', #phi
        'p_a1': 'P(a=1|s)', #theta
        #'p_o_given_s': 'P(o|s)', #normalization
        'p_r_given_a': 'P(r=1|a=1, s)', #reward probability
        'p_r_given_s': 'P(r=1|s)' #
        })

    fig, ax1 = plt.subplots(figsize=(10, 6))
    fig.suptitle(f'{task.capitalize()} - combined system', fontsize=16, fontweight='bold')
    sns.lineplot(x='i', y='value', hue='Probabilities', style='type', data=data_long, ax=ax1)
    ax1.axvline(x=training, color='red', linestyle='--', label=task.capitalize())
    ax1.set_ylabel('Posterior probability in combined model')
    ax1.text(0.90, 0.95, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\nForget=" + str(forget), 
            transform=ax1.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax1.set_xlabel('Trials')
    plt.tight_layout()
    filename = f"supplementary_posterior_{task}_phi_{phi}_theta_{theta}_training_{training}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig 

def main():
    supp_model()
    supp_posterior()

if __name__ == "__main__":
    main()