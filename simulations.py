"""
Simulations and plots to get an overview of qualitative model behavior when different parameters are varied. 
These plots have no specific reference to the literature, they just provide a general assessment. 

The tasks that are used to assess the model's behavior:
- Reversal learning: The deterministic outcome between a-o (a1->o1, a0->o0) is reversed after training (a1->o0, a0->o1).
- Contingency degradation: The contingency p(o|a) is set in training to a1->o1 in 50% of times, for instance, 
    while a0->o0 with 100% (this is determined by parameter "p_oa" in the function simulate()). 
    Post-degradation, a1->o1 stays at 50%, while a0->o1 increases, for instance to 75% (can be varied with parameter "p_oa_deg")
    In other words: the other action now also leads to the desired outcome, in some cases with a higher probability than the previously learned action.
- Omission contingency: A form of contingency degradation, less extreme than reversal learning. 
    Here, action a1 leads to outcome o1 in 50% of times, and a0 to o0 in 100%. After training, this is switched, 
    thus: a1 to o0 in 100% and a0 to o1 in 50% of the times.
- Outcome devaluation: The previously learned contingency between o-r is disrupted. 
    An outcome (in this case, o_goal=1) is made either neutral (satiety) or unappealing (aversion).
    For satiety, change p(r|o) (eta) to: np.array([[1, 1], [1, 1]], dtype=float).
    For aversion, change p(r|o) (eta) to: np.array([[1, 99], [99, 1]], dtype=float).

The goal-outcome is always set to o=1, aswell as the goal-reward to r_goal=1.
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
from utils import task_config


"""
This is a more detailed simulation in order to inspect the posterior and the actual action and outcome executed.
"""

def simulations_detailed_posterior(
        task = 'Degradation', #either "Degradation", "Omission", "Devaluation" or "Reversal"
        training = 50,
        trials = 200,
        forget = None):


    task_conditions = task_config(task)
    deg = task_conditions["deg"]
    dev = task_conditions["dev"]
    rev = task_conditions["rev"]
    cont_deg = task_conditions["p_oa_deg"]
    cont = task_conditions["p_oa"]
    eta_val = np.array([[1, 1], [1, 1]], dtype=float)  

    data = pd.DataFrame()
    for pp in range(200):
        data_i = simulate_forget(degradation=deg, devaluation=dev, reversal=rev, 
                            eta_table=eta_val, training=training, trials=training,
                            p_oa_deg=cont_deg, p_oa=cont, 
                            forget_window=forget, deterministic=True, 
                            extinction=True, 
                            extinction_trials=trials
                            )
        data_i = pd.DataFrame(data_i)
        data_i['pp'] = pp
        data_i['type'] = 'combined'
        data = pd.concat((data, data_i))

        data_i = simulate_forget(degradation=deg, devaluation=dev, reversal=rev, vf=False, 
                        eta_table=eta_val, training=training, trials=trials, forget_window=forget, deterministic=True)
        data_i = pd.DataFrame(data_i)
        data_i['pp'] = pp
        data_i['type'] = 'value-based'
        data = pd.concat((data, data_i))

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
    fig.suptitle(task, fontsize=16, fontweight='bold')

    #Posterior curves
    #change y to posterior_a0 to see other action!
    sns.lineplot(x='i', y='posterior_a1', data=data, hue='type', estimator='mean', errorbar='sd', ax=ax1)
    ax1.axvline(x=data['training'].iloc[0], color='red', linestyle='--', label='Degradation')
    ax1.set_xlabel('Trial')
    ax1.set_ylabel('Posterior Probability')
    ax1.legend()
    #Action Selection
    sns.lineplot(x='i', y='a', data=data, hue='type', estimator='mean', errorbar='sd', ax=ax2)
    ax2.set_xlabel('Trial')
    ax2.set_ylabel('Action Selection')
    ax2.legend()
    #Outcome proportion
    sns.lineplot(x='i', y='o', data=data, hue='type', estimator='mean', errorbar='sd', ax=ax3)
    #ax3.axvline(x=data['training'].iloc[0], color='red', linestyle='--', label='Degradation')
    ax3.axhline(y=1, color='green', linestyle='-', label='o_goal')
    ax3.set_xlabel('Trial')
    ax3.set_ylabel('Proportion of outcome')
    ax3.legend()
    plt.tight_layout()
    filename = f"simulations_detailed_posterior_{task}_training_{training}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig




"""
This simulates the model with different training durations (pre-task) and plots the data starting from post-task.

The effect of learning and adapation can be seen in the different curves.
"""

def simulations_training_durations(
        task = "Devaluation", #either "Degradation", "Omission", "Devaluation" or "Reversal"
        phi = .5,
        theta = .5,
        n = 300,
        trials = 400,
        forget = None, #numbers or None
        vf_system = True): #set this to False to simulate the goal-directed system -> if True, we look at the combined system

    task_conditions = task_config(task)
    deg = task_conditions["deg"]
    dev = task_conditions["dev"]
    rev = task_conditions["rev"]
    cont_deg = task_conditions["p_oa_deg"]
    cont = task_conditions["p_oa"]

    eta_val = np.array([[1, 1], [1, 1]], dtype=float)  


    data_training = pd.DataFrame()

    if vf_system: system = 'combined'
    else: system = 'value-based'

    for training in [5, 10, 20, 50, 80, 200]: 
        for pp in range(n):
                data_i = simulate_forget(degradation=deg, 
                                    devaluation=dev, 
                                    vf=vf_system, reversal=rev,
                                    training=training, trials=trials+training, 
                                    eta_table=eta_val, phi_value=phi, theta_value=theta, 
                                    p_oa_deg=cont_deg,
                                    p_oa=cont,
                                    forget_window=forget)
                data_i = pd.DataFrame(data_i)
                data_i['pp'] = pp
                data_i['type'] = 'value-based'
                data_i['training'] = training
                data_training = pd.concat((data_training, data_i))

    #Filter for post-training data
    data_training_post = data_training[data_training['i'] > data_training['training']].copy()
    data_training_post['relative_time'] = data_training_post['i'] - data_training_post['training']

    fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
    fig.suptitle(f'{task}: Training Duration Effects on Adaptation - {system.capitalize()} system', fontsize=16, fontweight='bold')
    #sns.lineplot(x='relative_time', y='posterior_a1', data=data_training_post, hue='training', estimator='mean', errorbar='sd', ax=ax1)
    sns.lineplot(x='relative_time', y='posterior_a1', data=data_training_post, hue='training', estimator='mean', ax=ax1)
    ax1.axvline(x=1, color='grey', linestyle='--', label='Training End')
    ax1.set_xlabel('Trials After Training')
    ax1.set_ylabel('Posterior Probability of Action 1')
    ax1.legend(title='Training Duration')
    ax1.text(0.9, 0.65, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\nForget = " + str(forget), transform=ax1.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    plt.tight_layout()
    filename = f"simulations_training_durations_{task}_vf_{vf_system}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig



"""
This simulates the model with different phis (likelihood inertia) or thetas (prior inertia) 
(pre-task) and plots the data starting from post-task.

The effect of learning and adapation can be seen in the different curves.
"""

def simulations_diff_phi_theta(
        changed_val = 'phi', #change the value here that should be iterated
        fixed = .5, #fixed start of other parameter that is not changed
        task = "Devaluation", #either "Degradation", "Omission", "Devaluation" or "Reversal"
        training = 100,
        trials = 200,
        n = 300,
        forget = None,
        eta = np.array([[1, 1], [1, 1]], dtype=float)): #this is satiety
        #eta = np.array([[1, 99], [99, 1]], dtype=float) #aversion

    task_conditions = task_config(task)
    deg = task_conditions["deg"]
    dev = task_conditions["dev"]
    rev = task_conditions["rev"]
    cont_deg = task_conditions["p_oa_deg"]
    cont = task_conditions["p_oa"]
    eta_val = np.array([[1, 1], [1, 1]], dtype=float)  


    fig, ax = plt.subplots(figsize=(10, 5))

    for val in [0.5, 5.0, 9.0, 15, 30]:
        curves = []
        for _ in range(n):
            if changed_val == 'phi':
                data = pd.DataFrame(simulate_forget(
                devaluation=dev, degradation= deg, reversal=rev, phi_value=val, theta_value=fixed, 
                training=training, trials=trials, eta_table=eta, forget_window=forget, deterministic=True))
            else:
                data = pd.DataFrame(simulate_forget(
                devaluation=dev, degradation=deg, reversal=rev, phi_value=fixed, theta_value=val, 
                training=training, trials=trials, eta_table=eta, forget_window=forget, deterministic=True))
            curves.append(data['posterior_a1'].values)
        mean_curve = np.mean(curves, axis=0)
        if changed_val == 'phi': ax.plot(mean_curve, label=f'phi={val}')
        if changed_val == 'theta': ax.plot(mean_curve, label=f'theta={val}')

    ax.axvline(training, color='r', linestyle='--', label='training end')
    ax.set_xlabel('Trial')
    ax.set_ylabel('Mean posterior a=1')
    if changed_val == 'phi': ax.set_title(f'{task}: Mean learning curves of phi (n={n}) - combined')
    elif changed_val == 'theta': ax.set_title(f'{task}: Mean learning curves of theta (n={n}) - combined')
    ax.legend()
    filename = f"simulations_diff_phi_theta_{task}_training_{training}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig

def main():
    simulations_detailed_posterior()
    simulations_training_durations()
    simulations_diff_phi_theta()

if __name__ == "__main__":
    main()

