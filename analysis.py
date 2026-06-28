"""
This file utilizies plot-designs and modeling ideas from the literature on contingency degradation and outcome devaluation
to investigate the qualitative behavior of our model. 

The corresponding papers are mentioned before each plot, where necessary parameters can also be adjusted.

Note: This file uses the Jupyter Extension, which applies the cell-format. To deactivate, just remove the "#%%" in front of every plot.

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from model_fast import simulate_fast
from model_forget import simulate_forget


#%%
"""
Reference: no specific reference. 
This plot generates an untangled posterior to see the interactions between likelihood and prior.

In degradation: p(o|s,a) * p(a|s)
In devaluation: p(r|s,a) * p(a|s)
"""

#-------
task = "Degradation" #either "Degradation", "Devaluation" or "Reversal"
training = 50
trials = training + 300
phi = .5
theta = .5
n = 300
forget = 25 #Integer or None
#                    a=0  a=1
p_oa_deg = np.array([0.5, 0.75]) #define contingencies after degradation here
p_oa = np.array([0.0, 0.75]) #define contingencies in training here
#-------

if task == "Reversal": rev_val, deg_val, dev_val = True, False, False
elif task == "Degradation": rev_val, deg_val, dev_val = False, True, False
elif task == "Devaluation": rev_val, deg_val, dev_val = False, False, True
data_pos = pd.DataFrame()
for pp in range(n):
    data_i = simulate_forget(reversal=rev_val, degradation=deg_val, devaluation=dev_val,
                           training=training, phi_value=phi, theta_value=theta, trials=trials, forget_window=forget, 
                           p_oa_deg=p_oa_deg, p_oa=p_oa, deterministic=True)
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
ax1.text(0.90, 0.95, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\nForget=" + str(forget), transform=ax1.transAxes, verticalalignment='top')
ax1.set_xlabel('Trials')
plt.tight_layout()
plt.show()



#%%
"""
Reference: Miller et al. (2019)

This replicates their plot for reversal learning (Figure 3 in their paper).
"""

#------
TASK = "rev" #options: "deg", "dev", "rev"
theta = .5 #fixed theta
phi = .5 #fi
training = 80
n = 100
trials = training + 700
p_oa_deg = np.array([0.95, 0.75])
p_oa = np.array([0.0, 0.75])
#------

if TASK == "deg": deg, dev, rev = True, False, False
elif TASK == "dev": deg, dev, rev = False, True, False
elif TASK == "rev": deg, dev, rev = False, False, True

eta = np.array([[1, 1], [1, 1]], dtype=float) #this is satiety
#eta = np.array([[1, 99], [99, 1]], dtype=float) #aversion
fig, ax = plt.subplots(figsize=(10, 3))
#------
curves_a0 = []
curves_a1 = []
for _ in range(n):
    data = pd.DataFrame(simulate_fast(
     devaluation=dev, degradation=deg, reversal=rev, phi_value=phi, theta_value=theta,
     training=training, trials=trials, eta_table=eta, p_oa_deg=p_oa_deg, p_oa=p_oa))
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
ax.set_title(f'{TASK.capitalize()}: Choice probability')
ax.legend()
plt.show()



#%%
"""
Reference: Miller et al. (2019)

These plots show the effects of overtraining (Figure 4 in Miller et al. (2019))

Notes: Miller et al. (2019) use an a-o contingency of 50%, their learning mechanism is therefore not deterministic.
To simulate this, set deterministic=False within the "simulate_forget" function.
They tested effects of omission and devaluation.
"""

#------
task = "Devaluation" #Either "Degradation", "Omission", "Devaluation" or "Reversal"
training_lengths = np.arange(5, 200, 5) 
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
ax.text(0.80, 0.90, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\nForget=" + str(forget), transform=ax.transAxes, verticalalignment='top')
plt.show()


#%%
"""
Reference: Miller et al. (2019), Yin and Knowlton (2006), Balleine and Dickinson (1998)

Simulation of lesions by deactivating the learning parameters (Using only the vb or vf model).
Lesioning the goal-directed system (DMS) by vf=False and/or the habit system (DLS) by vb=False. 

This plot corresponds to the depiction by Miller et al. (2019) (Figure 6 in their paper).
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
g.add_legend(title='Phase')
g.set_axis_labels('System', 'Posterior p(a=1)')
g.set_titles(col_template='{col_name}')
plt.suptitle(f'Lesion Simulation — {task}', y=1.02)
plt.tight_layout()
plt.show()


#%%
"""
Reference: Vaghi et al. (2019)

Simulations of different contingencies between a-o.
Delta = p(o_g|a1) - p(o_g|a0)
When delta<0: other action than the previously learned has a higher chance of leading to desired outcome.
 
Two different plots follow that use the list "contingencies". 
"""
 
contingencies = [
    {
        'name': 'deltap_minus_0.4',
        'deltap': -0.4,
        'p_oa_deg': np.array([0.95, 0.55]),
        'p_oa': np.array([0.0, 0.55])
    },
    {
        'name': 'deltap_minus_0.2',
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


"""
This plot depicts the behavior in pre-degradation (here, training) and post-degradation (here, degraded), 
specifically for different contingencies. 
"""

#-------
training = 20
phi = 0.5
theta = 0.5
n = 400
after_trials = training + 80  #trial after degradation has kicked in
forget = 50
#-------

results = []
for cond in contingencies:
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
ax.text(0.90, 0.95, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\ntraining=" + str(training), transform=ax.transAxes, verticalalignment='top')
ax.set_xlabel('Contingency')
ax.set_ylabel('Posterior probability of action 1')
ax.set_title('Training vs degraded response across contingencies - Forgetting effects')
plt.show()


"""
This plot compares their results on OCD (strong habitual tendencies) vs. Control (weak) habit learners. 
Our model implements this through changing phi and theta (learning inertia). 

Change the parameters here. 
Vary the learning inertia in dictionary "learn_type".
"""
#-------
training = 100
n = 400
after_trials = training + 40  #trial after degradation has kicked in
forget = None
#------

learn_type = {
 'OCD - fast habit learner': {'phi': 5, 'theta': 0.5}, 
 'CTL - slow habit learner': {'phi': 5, 'theta': 30}
}


results = []
for cond in contingencies:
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

        results.append({
            'contingency': cond['name'],
            'learner': learner_name,
            'posterior_a1': np.mean(posteriors)
        })

results_df = pd.DataFrame(results)

fig, ax = plt.subplots(figsize=(8, 6))
sns.lineplot(x='contingency', y='posterior_a1', hue='learner',
             marker='o', data=results_df, ax=ax, palette={'OCD - strong habit learner': 'red', 'CTL - weak habit learner': 'blue'})
o_phi = learn_type['OCD - strong habit learner']['phi']
o_theta = learn_type['OCD - strong habit learner']['theta']
c_phi = learn_type['CTL - weak habit learner']['phi']
c_theta = learn_type['CTL - weak habit learner']['theta']
ax.text(0.90, 0.95, f"OCD (rigid): Phi = {o_phi}, Theta = {o_theta}\nCTL (flexible): Phi = {c_phi}, Theta = {c_theta}\nn = {n}\ntraining={training}\nforget={forget}", transform=ax.transAxes, verticalalignment='top')
ax.set_xlabel('Contingency')
ax.set_ylabel('Posterior probability of action 1')
ax.set_title('OCD (strong habit) vs CTL (weak habit) - Degraded response across contingencies')
plt.show()




# %%
"""
Reference: Greenstreet et al. (2025)

Depiction of model behavior when tested on no tasks, separated into purely automatic (vf) and controlled (vb) 
learning systems and the combination of both.
"""

#------
training = 201
trials = 200
n = 300
deg_val = True
dev_val = False
rev_val = False
phi = 0.5
theta = 0.5
forget = None
#------

systems = [
    ('combined', dict(vf=True, vb=True)),
    ('vf-only', dict(vf=True, vb=False)),
    ('vb-only', dict(vf=False, vb=True)),
]

data = []
for label, kwargs in systems:
    for pp in range(n):
        sim = simulate_forget(degradation=deg_val, devaluation=dev_val, reversal=rev_val, training=training, 
                              trials=trials, phi_value=phi, theta_value=theta, vf=kwargs['vf'], vb=kwargs['vb'], 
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
plt.show()



# %%
"""
Reference: Tricomi et al. (2009), Balleine and Dickison (1998)

Illustrations of behavior in plots typically used in classical instrumental learning.
They depict the pressing rate (here, the posterior) in pre-devaluation (here, training) and post-devaluation (here, devaluation). 
The plots can be analyzed analogous in degradation (although Tricomi et al. (2009) investigate devaluation specifically).

Note: Compared to the typical plots in the literature, this figure depicts no "valued" condition, just the "devalued". 
"""

#------
task = "Devaluation" #either "Degradation", "Devaluation", "Omission"
training_lengths = [20, 180]
phi = .5
theta = .5
n = 400
forget = None
#-------

if task == "Degradation" or task == "Omission": conditions = [
    {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
    {'name': 'Degradation', 'degradation': True, 'reversal': False, 'devaluation': False}
]
elif task == "Devaluation": conditions = [
    {'name': 'Training', 'degradation': False, 'reversal': False, 'devaluation': False},
    {'name': 'Devaluation', 'degradation': False, 'reversal': False, 'devaluation': True}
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
            #Find row to measure data posterior
            for row in data_i:
                if row['i'] == training + 10:
                    posteriors_a1.append(row['posterior_a1'])
                    posteriors_a0.append(row['posterior_a0'])
                    break
        avg_posterior_a1 = np.mean(posteriors_a1)
        avg_posterior_a0 = np.mean(posteriors_a0)
        #results.append({'condition': cond['name'], 'training': training, 'posterior_a1': avg_posterior_a1, 'posterior_a0': avg_posterior_a0})
        results.append({'condition': cond['name'], 'training': training,
                        'action': 'devalued (a1)', 'posterior': np.mean(posteriors_a1)})
        results.append({'condition': cond['name'], 'training': training,
                        'action': 'valued (a0)', 'posterior': np.mean(posteriors_a0)})

results_df = pd.DataFrame(results)

plot_df = results_df[results_df['action'] == 'devalued (a1)'].copy()
fig, ax = plt.subplots(figsize=(4, 4))
sns.lineplot(x='condition', y='posterior', hue='training', data=plot_df, ax=ax, markers=True, dashes=False, palette=["#661406", "#2a1681",])
sns.scatterplot(x='condition', y='posterior', hue='training', data=plot_df, ax=ax, s=100, palette=["#661406", "#2a1681",], legend=False)
ax.set_xlabel('Trial phase')
ax.text(0.35, 0.35, f"Phi = {phi}\nTheta = {theta}\nforget={forget}", transform=ax.transAxes, verticalalignment='top')
ax.set_ylabel('Posterior probability of action 1/Probability of press')
ax.set_title(f'{task}: Behavioral results')
plt.show()


"""
The same plot as above, but just with the addition of the other action that led to no 
reward in training (here, a0) as the "valued" condition.

"""

condition_names = [cond['name'] for cond in conditions] 

if task == 'Devaluation':
    action_labels = {'valued (a0)': '\'valued\' a0', 'devalued (a1)': '\'devalued\' a1'}
elif task == 'Degradation' or "Omission":
    action_labels = {'valued (a0)': '\'non-degraded\' a0', 'devalued (a1)': '\'degraded\' a1'}

fig, axes = plt.subplots(1, 2, figsize=(7, 4), sharey=True)
fig.suptitle(f'{task}: Behavioral results', fontsize=13)

colors = {training_lengths[0]: '#661406', training_lengths[1]: '#2a1681'}
markers = {training_lengths[0]: 'o', training_lengths[1]: 's'}

for ax, cond_name in zip(axes, condition_names):
    cond_df = results_df[results_df['condition'] == cond_name]
    for training in training_lengths:
        tr_df = cond_df[cond_df['training'] == training].set_index('action')
        y = [tr_df.loc['valued (a0)', 'posterior'],
             tr_df.loc['devalued (a1)', 'posterior']]
        ax.plot(list(action_labels.values()), y,
                color=colors[training], marker=markers[training],
                label=f'{training}-trial', linewidth=1.5,
                linestyle='--' if training == training_lengths[0] else '-')
    ax.set_title(cond_name, fontsize=11)
    ax.set_xlabel('outcome', fontsize=10)
    ax.set_xticks(list(action_labels.values()))
    ax.set_ylim(0, 1)

axes[0].set_ylabel('Posterior probability of press', fontsize=10)
axes[1].legend(title='training', fontsize=9)
plt.tight_layout()
plt.show()



#%%
"""
Reference: Tricomi et al. (2009), Balleine and Dickison (1998)

Similar to the plot above in structure, but the following plot investigates an habitual vs. a goal-oriented 
learner instead of extensive and limited training.
"""

#------
task = "Omission"  
training = 20
phi = .5
theta = .5
n = 400
forget = None
#-------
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
            #Find row to measure data posterior
            for row in data_i:
                if row['i'] == training + 10:
                    posteriors_a1.append(row['posterior_a1'])
                    posteriors_a0.append(row['posterior_a0'])
                    break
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
ax.text(0.2, 0.2, f"training={training} \nforget={forget}", transform=ax.transAxes, verticalalignment='top')
ax.set_ylabel('Posterior probability of action 1/Probability of press')
ax.set_title(f'{task}: Behavioral results')
plt.show()

# %%
