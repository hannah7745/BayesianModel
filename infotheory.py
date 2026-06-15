#Information theory analysis functions
#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy

from model import Dirichlet
from model_fast import simulate_fast
from model_forget import simulate_forget


#KL(posterior || prior) - the information o holds over a, given s, that is not already contained in the prior p(a|s).

#-----------
#The KL divergence expresses the amount of information by which the posterior differs 
#from the prior (in nats).
#KL divergence captures how much controlled processing is required to override or refine automatic tendencies.
#It is low when the prior already favors actions that achieve the preferred outcome, 
#i.e., when automatic tendencies are aligned with the goal. 
#High when the prior favors actions that are inconsistent with the goal, such that goaldirectedness requires a substantial update of p(A | s) to p(A | s, og).
#-----------

#-----That's how it's calculated in the model:
#cost = entropy(posterior, prior)
#likelihood = phi.get_mean_cpd()[o_goal, :, s]
#error = -1 * np.sum(posterior * np.log(likelihood))
#surprise = error + cost

#bayesian surprise, variational free energy

#%%
#Cost, error and surprise
#-------
task = "Degradation"
training = 25
trials = training + 350
phi = 0.5
theta = 0.5
n = 400
forget = None
#-------

if task == "Degradation": deg, dev, rev = True, False, False
elif task == "Devaluation": deg, dev, rev = False, True, False
elif task == "Reversal": deg, dev, rev = False, False, True

data = pd.DataFrame()

for pp in range(n):
    data_i = simulate_forget(degradation=deg, reversal=rev, devaluation=dev, training=training,
                    phi_value=phi, theta_value=theta, trials=trials, p_oa_deg=np.array([0.5, 0.0]), p_oa=np.array([0.0, 0.5]), forget_window=forget)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'combined'
    data = pd.concat((data, data_i))


fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True)

sns.lineplot(
    x='i', y='cost', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[0]
)
axes[0].set_xlabel('Time')
axes[0].set_ylabel('Nats')
axes[0].set_title(r'Cost $D_{KL}[p(a|o, s)||p(a|s)]$')
axes[0].axvline(training, color='#808080', linestyle='--', label='training end')
axes[0].legend(title=None)

sns.lineplot(
    x='i', y='error', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[1]
)
axes[1].set_xlabel('Time')
axes[1].set_ylabel('Nats')
axes[1].set_title(r'Error $E_{p(a|o, s)}\log p(o|a, s)$')
axes[1].axvline(training, color='#808080', linestyle='--', label='training end')
axes[1].legend(title=None)

sns.lineplot(
    x='i', y='surprise', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[2]
)
axes[2].set_xlabel('Time')
axes[2].set_ylabel('Nats')
axes[2].set_title(r'Surprise $-\log p(o|s)$')
axes[2].axvline(training, color='#808080', linestyle='--', label='training end')
axes[2].legend(title=None)

#sns.lineplot(x='i', y='mi', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[3])
#axes[3].set_xlabel('Time')
#axes[3].set_ylabel('Nats')
#axes[3].set_title(r'Mutual Information $I(a; o|s)$')
#axes[3].axvline(training, color='#808080', linestyle='--', label='training end')
#axes[3].legend(title=None)

fig.suptitle(f'Information Theory Analysis - ' + f' {task}' '- Forgetting Trial Window: ' f'{forget}', fontsize=16, fontweight='bold')
#fig.suptitle(f'Information Theory Analysis - No Task' '- Forgetting Trial Window: ' f'{forget}', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.show()




#%%
#Plot cost, error, and surprise as functions of posterior a1 in one plot
#-------
task = "Degradation"
training = 25
trials = training + 350
phi = 0.5
theta = 0.5
n = 400
forget = None
#-------
if task == "Degradation": deg, dev, rev = True, False, False
elif task == "Devaluation": deg, dev, rev = False, True, False
elif task == "Reversal": deg, dev, rev = False, False, True
elif task == "No Task": deg, dev, rev = False, False, False

data2 = pd.DataFrame()
for pp in range(n):
    data_i = simulate_forget(degradation=deg, reversal=rev, devaluation=dev, training=training,
                phi_value=phi, theta_value=theta, trials=trials, p_oa_deg=np.array([0.5, 0.0]), p_oa=np.array([0.0, 0.5]), forget_window=forget)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'combined'
    data2 = pd.concat((data2, data_i))

metrics = ['cost', 'error', 'surprise']
data_long = data2.melt(
    id_vars=['posterior_a1', 'type'],
    value_vars=metrics,
    var_name='metric',
    value_name='nats'
)

bins = np.linspace(0.5, 1.0, 40)
data_long['posterior_bin'] = pd.cut(data_long['posterior_a1'], bins)
summary = data_long.groupby(['metric', 'posterior_bin']).agg(posterior_a1=('posterior_a1', 'mean'), nats=('nats', 'mean')).reset_index()

fig, ax = plt.subplots(figsize=(8, 5))
sns.lineplot(x='posterior_a1', y='nats', hue='metric', data=summary, ax=ax)
#fig, ax = plt.subplots(figsize=(8, 5))
#sns.lineplot(x='posterior_a1', y='nats', hue='metric', data=data_long, estimator='mean', errorbar='sd', ax=ax)

ax.set_xlabel(r'Posterior $p(a=1 \,|\, o, s)$')
ax.set_ylabel('Nats')
ax.set_title('Cost, error, and surprise vs posterior a1')
ax.legend(title='Metric')
ax.set_xlim(left=0.5)

plt.tight_layout()
plt.show()


# %%
