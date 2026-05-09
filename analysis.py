#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from model_fast import simulate_fast

#%%
#This is the untangled posterior, p(o|s,a) * p(a|s)
phi = .5
theta = .5
n = 100

#%%
#This is for contingency degradation
training = 10
data_pos = pd.DataFrame()
for pp in range(n):
    data_i = simulate_fast(degradation=True, 
                           training=training,
                           phi_value=phi, 
                           theta_value=theta,
                           trials=100)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'combined'
    data_pos = pd.concat((data_pos, data_i))


data_long = data_pos.melt(id_vars=['i', 'type'], value_vars=['posterior_a1', #'p_o_given_s', 
                                                             'p_o1_given_a', 'p_a1'], 
                          var_name='Probabilities', value_name='value')
data_long['Probabilities'] = data_long['Probabilities'].replace({
    'posterior_a1': 'Posterior for action 1', #general posterior
    'p_o1_given_a': 'P(o=1|a=1, s)', #phi
    'p_a1': 'P(a=1|s)', #theta
    #'p_o_given_s': 'P(o|s)' #normalization
})

fig, ax1 = plt.subplots(figsize=(10, 6))
fig.suptitle('Degradation - combined system', fontsize=16, fontweight='bold')
sns.lineplot(x='i', y='value', hue='Probabilities', style='type', data=data_long, ax=ax1)
ax1.axvline(x=training, color='red', linestyle='--', label='Degradation')
ax1.set_ylabel('Posterior probability in combined model')
ax1.text(0.90, 0.95, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n), transform=ax1.transAxes, verticalalignment='top')
ax1.set_xlabel('Trials')

plt.tight_layout()
plt.show()

# %%
#This is for devaluation
data_pos = pd.DataFrame()
training = 10
for pp in range(n):
    data_i = simulate_fast(devaluation=True, 
                           training=training,
                           phi_value=phi, 
                           theta_value=theta,
                           trials=100)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'combined'
    data_pos = pd.concat((data_pos, data_i))


data_long = data_pos.melt(id_vars=['i', 'type'], value_vars=['posterior_a1', 'p_o1_given_a', 'p_a1', #'p_o_given_s', 
                                                             'p_r_given_a', 'p_r_given_s'], 
                          var_name='Probabilities', value_name='value')
data_long['Probabilities'] = data_long['Probabilities'].replace({
    'posterior_a1': 'Posterior for action 1', #general posterior
    'p_o1_given_a': 'P(o=1|a=1, s)', #phi
    'p_a1': 'P(a=1|s)', #theta
    #'p_o_given_s': 'P(o|s)', #normalization
    'p_r_given_a': 'P(r=1|a=1, s)', #reward probability
    'p_r_given_s': 'P(r=1|s)' #
})

fig, ax1 = plt.subplots(figsize=(10, 6))
fig.suptitle('Devaluation - combined system', fontsize=16, fontweight='bold')
sns.lineplot(x='i', y='value', hue='Probabilities', style='type', data=data_long, ax=ax1)
ax1.axvline(x=training, color='red', linestyle='--', label='Devaluation')
ax1.set_ylabel('Posterior probability in combined model')
ax1.set_xlabel('Trials')
ax1.text(0.90, 0.95, "Phi = " + str(phi) + "\nTheta = " + str(theta) + "\nn = " + str(n), transform=ax1.transAxes, verticalalignment='top')
plt.tight_layout()
plt.show()
