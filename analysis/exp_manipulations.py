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
Reference: Miller et al. (2019)

This replicates their plot for reversal learning (Figure 3 in their paper).
The plot depicts the posterior for action 1 and action 0 along all trials, pre- and post-task. 
Especially in reversal learning, the adaption slope is recognizable (with adaption speed differing depending on overtraining, inertia, and forgetting).

"""
#------
task = "Reversal" #possibly, there are other options: "Degradation", "Omission", "Devaluation"
theta = .5 #fixed theta
phi = .5 #fixed
training = 20
n = 100
trials = training + 700
forget = None
#------

cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

if task == "Degradation": deg, dev, rev, cont_deg, cont = True, False, False, np.array([0.85, 0.5]), np.array([0.0, 0.5])
elif task == "Omission": deg, dev, rev, cont_deg, cont = True, False, False, np.array([0.5, 0.0]), np.array([0.0, 0.5])
elif task == "Devaluation": deg, dev, rev = False, True, False
elif task == "Reversal": deg, dev, rev = False, False, True

eta = np.array([[1, 1], [1, 1]], dtype=float) #this is satiety
#eta = np.array([[1, 99], [99, 1]], dtype=float) #aversion
fig, ax = plt.subplots(figsize=(10, 3))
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
ax.plot(mean_curve_a0, label=f'phi={phi}, theta={theta} (a=0)', color='#d6604d')
ax.plot(mean_curve_a1, label=f'phi={phi}, theta={theta} (a=1)', color='#2166ac')
ax.set_xlabel('Trial')
ax.set_ylabel('Choice probability')
ax.axvline(training, color='#808080', linestyle='--', label='training end')
ax.set_title(f'{task.capitalize()}: Choice probability')
ax.legend()
filename = f"exp_manipulations_reversal_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
plt.show()



"""
Reference: Miller et al. (2019)

These plots show the effects of overtraining (Figure 4 in Miller et al. (2019))

Notes: Miller et al. (2019) use an a-o contingency of 50%, their learning mechanism is therefore not deterministic.
To simulate this, set deterministic=False within the "simulate_forget" function.
They tested effects of omission and devaluation.
"""

#------
task = "Devaluation" #Either "Degradation", "Omission", "Devaluation" or "Reversal"
training_lengths = np.arange(5, 120, 5) 
phi = .5
theta = .5
n = 200
forget = None
#-------

if task == "Degradation" or "Omission": conditions = [
    {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
    {'name': 'Degradation', 'degradation': True, 'reversal': False, 'devaluation': False}
]
elif task == "Devaluation": conditions = [
    {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
    {'name': 'Devaluation', 'degradation': False, 'reversal': False, 'devaluation': True}
]
elif task == "Reversal": conditions = [
    {'name': 'Training', 'degradation': False, 'reversal': True, 'devaluation': False},
    {'name': 'Devaluation', 'degradation': False, 'reversal': True, 'devaluation': False}
]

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
        results.append({'condition': cond['name'], 'training': training, 'posterior_a1': avg_posterior})

results_df = pd.DataFrame(results)

fig, ax = plt.subplots(figsize=(8, 5))
sns.lineplot(x='training', y='posterior_a1', hue='condition', data=results_df, ax=ax)
ax.set_xlabel('Number of trials in training phase')
ax.set_ylabel('Posterior probability of action 1/Probability of press')
ax.set_title(f'{task}: Overtraining effects on posterior a1')
ax.text(0.80, 0.90, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\nForget=" + str(forget), 
        transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
filename = f"exp_manipulations_overtraining_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
plt.show()



"""
Reference: Miller et al. (2019), Yin and Knowlton (2006), Balleine and Dickinson (1998)

Simulation of lesions by deactivating the learning parameters (Using only the vb or vf model).
Lesioning the goal-directed system (DMS) by vf=False and/or the habit system (DLS) by vb=False. 

This plot corresponds to the depiction by Miller et al. (2019) (Figure 6 in their paper).

Expected results: 
"""

#------
task = "Degradation" #either "Degradation", "Omission", "Reversal" or "Devaluation"
trials = 160
n = 300
phi = 0.5
theta = 0.5
forget = 15
#------
training_conditions = [
    ('Limited Training', 20),
    ('Extensive Training', 120),
]
#------

systems = [
    ('vf-only-lesion GD', dict(vf=True, vb=False)),
    ('combined-no lesion', dict(vf=True, vb=True)),
    ('vb-only-lesion H', dict(vf=False, vb=True)),
]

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
            df['phase'] = df['i'].apply(lambda x: 'before' if x < training else 'after')
            ###df = df[(df['phase'] == 'before') | (df['i'] < training + 5)]
            data.append(df)

data = pd.concat(data, ignore_index=True)

g = sns.FacetGrid(data, col='training_condition', height=5, aspect=0.8)
g.map_dataframe(sns.barplot, x='system', y='posterior_a1', hue='phase',
                hue_order=['before', 'after'],
                palette={'before': '#3A7DBF', 'after': '#E05C3A'})
g.add_legend(title='Phase', bbox_to_anchor=(1.02, 0.5), loc='center left')
g.set_axis_labels('System', 'Posterior p(a=1)')
g.set_titles(col_template='{col_name}')
plt.suptitle(f'Lesion Simulation — {task}', y=1.02)
g.fig.subplots_adjust(right=0.82)
plt.tight_layout()
filename = f"exp_manipulations_lesions_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
plt.show()
