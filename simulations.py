# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#from model import simulate
from model_fast import simulate_fast
from model_forget import simulate_forget


# %%
#This is a more detailed simulation in order to look at:
#-the posterior
#-the actual action and the actual outcome
paradim = 'Degradation'
training = 50

deg_val, dev_val, rev_val = False, False, False
eta_val = np.array([[1, 1], [1, 1]], dtype=float) 
if paradim == 'Degradation': 
    deg_val = True
if paradim == 'Devaluation': 
    dev_val = True
    eta_val = np.array([[1, 1], [1, 1]], dtype=float)
if paradim == 'Reversal': 
    rev_val = True

data = pd.DataFrame()
for pp in range(200):
    data_i = simulate_fast(degradation=deg_val, devaluation=dev_val, reversal=rev_val, 
                           eta_table=eta_val, training=training, trials=training+150)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'combined'
    data = pd.concat((data, data_i))

    data_i = simulate_fast(degradation=deg_val, devaluation=dev_val, reversal=rev_val, vf=False, 
                      eta_table=eta_val, training=training, trials=training+150)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'value-based'
    data = pd.concat((data, data_i))

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
fig.suptitle(paradim, fontsize=16, fontweight='bold')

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
plt.show()



# %%
#Simulation across training durations
#------
phi = .5
theta = .5
n = 300
trial_num = 400
forget = 25 #numbers or None
degradation_val = True
devaluation_val = False
reversal_val = False
vf_system = True #set this to False to simulate the goal-directed system -> if True, we look at the combined system
eta = np.array([[1, 1], [1, 1]], dtype=float) #this is satiety
#eta = np.array([[1, 99], [99, 1]], dtype=float) #aversion
#------

data_training = pd.DataFrame()

if degradation_val: paradigm = 'degradation'
if devaluation_val: paradigm = 'devaluation'
if reversal_val: paradigm = 'reversal'
if vf_system: system = 'combined'
else: system = 'value-based'

for training in [5, 10, 20, 30, 50, 80]: 
    for pp in range(n):
            data_i = simulate_forget(degradation=degradation_val, 
                                   devaluation=devaluation_val, 
                                   vf=vf_system, reversal=reversal_val,
                                   training=training, trials=training + trial_num, 
                                   eta_table=eta, phi_value=phi, theta_value=theta, 
                                   p_oa_deg=np.array([.5, .75]),
                                   p_oa=np.array([0, .75]),
                                   forget_window=forget)
            data_i = pd.DataFrame(data_i)
            data_i['pp'] = pp
            data_i['type'] = 'value-based'
            data_i['training'] = training
            data_training = pd.concat((data_training, data_i))

#Filter for post-training data
data_training_post = data_training[data_training['i'] > data_training['training']].copy()
#start at 0
data_training_post['relative_time'] = data_training_post['i'] - data_training_post['training']

fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
fig.suptitle(f'{paradigm.capitalize()}: Effect of Training Duration on Adaptation Speed - {system.capitalize()} system', fontsize=16, fontweight='bold')
#sns.lineplot(x='relative_time', y='posterior_a1', data=data_training_post, hue='training', estimator='mean', errorbar='sd', ax=ax1)
sns.lineplot(x='relative_time', y='posterior_a1', data=data_training_post, hue='training', estimator='mean', ax=ax1)
ax1.axvline(x=1, color='red', linestyle='--', label='Training End')
ax1.set_xlabel('Trials After Training')
ax1.set_ylabel('Posterior Probability of action 1')
ax1.legend(title='Training Duration')
ax1.text(0.70, 0.95, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n) + "\nForget = " + str(forget), transform=ax1.transAxes, verticalalignment='top')
plt.tight_layout()
plt.show()




# %% 
#Simulations across theta or phi

#------
changed_val = 'phi' 
fixed = .5 #fixed start
training = 100
n = 300
deg = True
dev = False
eta = np.array([[1, 1], [1, 1]], dtype=float) #this is satiety
#eta = np.array([[1, 99], [99, 1]], dtype=float) #aversion
fig, ax = plt.subplots(figsize=(10, 5))
#------

for val in [0.5, 5.0, 9.0, 15, 30]:
    curves = []
    for _ in range(n):
        if changed_val == 'phi':
            data = pd.DataFrame(simulate_fast(
             devaluation=dev, degradation= deg, phi_value=val, theta_value=fixed, 
             training=training, eta_table=eta))
        else:
            data = pd.DataFrame(simulate_fast(
             devaluation=dev, degradation=deg, phi_value=fixed, theta_value=val, 
             training=training, eta_table=eta))
        curves.append(data['posterior_a1'].values)
    mean_curve = np.mean(curves, axis=0)
    if changed_val == 'phi': ax.plot(mean_curve, label=f'phi={val}')
    if changed_val == 'theta': ax.plot(mean_curve, label=f'theta={val}')

ax.axvline(training, color='r', linestyle='--', label='training end')
ax.set_xlabel('Trial')
ax.set_ylabel('Mean posterior a=1')
if deg:
    if changed_val == 'phi': ax.set_title(f'Degradation: Mean learning curves of phi (n={n}) - combined')
    if changed_val == 'theta': ax.set_title(f'Degradation: Mean learning curves of theta (n={n}) - combined')
elif dev:
    if changed_val == 'phi': ax.set_title(f'Devaluation: Mean learning curves of phi (n={n}) - combined')
    if changed_val == 'theta': ax.set_title(f'Devaluation: Mean learning curves of theta (n={n}) - combined')
ax.legend()
plt.show()


# %%
#This was my test to assess whether theta has an effect in the vb-model!
#keep in mind to add phi.get_mean_cpd() to return in model!
#Here, I tried to investigate whether theta has a real effect in vb
#or if it's merely noise and due to the stochasticity in degradation
import scipy.stats as stats

n = 80
theta_05_vals = []
theta_10_vals = []

for _ in range(n):
    data1, phi1 = simulate_fast(degradation=True, vf=False, vb=True,
                           phi_value=0.5, theta_value=0.5,
                           training=50, trials=250)
    data2, phi2 = simulate_fast(degradation=True, vf=False, vb=True,
                           phi_value=0.5, theta_value=10,
                           training=50, trials=250)
                            # o  a  s
    theta_05_vals.append(phi1[1, 1, 0])
    theta_10_vals.append(phi2[1, 1, 0])

print(f"theta=0.5: mean={np.mean(theta_05_vals):.4f}, std={np.std(theta_05_vals):.4f}")
print(f"theta=10:  mean={np.mean(theta_10_vals):.4f}, std={np.std(theta_10_vals):.4f}")

t, p = stats.ttest_ind(theta_05_vals, theta_10_vals)
print(f"t={t:.3f}, p={p:.3f}")


