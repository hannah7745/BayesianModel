#Information theory analysis functions
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy

from model import Dirichlet
from model_fast import simulate_fast
from model_forget import simulate_forget


#%%
#1. Entropy of the action posterior as a habit index
#2. KL divergence between prior and posterior as a learning signal
#   KL(posterior || prior)

#That's how it's calculated in the model:
#complexity = entropy(posterior, prior)
#likelihood = phi.get_mean_cpd()[o_goal, :, s]
#error = -1 * np.sum(posterior * np.log(likelihood))
#surprise = error + complexity


data = pd.DataFrame()
for pp in range(10):
    data_i = simulate_forget()
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'combined'
    data = pd.concat((data, data_i))

    data_i = simulate_forget(vf=False)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'value-based'
    data = pd.concat((data, data_i))

    data_i = simulate_forget(vb=False)
    data_i = pd.DataFrame(data_i)
    data_i['pp'] = pp
    data_i['type'] = 'value-free'
    data = pd.concat((data, data_i))



fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True)

sns.lineplot(
    x='i', y='complexity', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[0]
)
axes[0].set_xlabel('Time')
axes[0].set_ylabel('Nats')
axes[0].set_title(r'Complexity $D_{KL}[p(a|o, s)||p(a|s)]$')
axes[0].legend(title=None)

sns.lineplot(
    x='i', y='error', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[1]
)
axes[1].set_xlabel('Time')
axes[1].set_ylabel('Nats')
axes[1].set_title(r'Error $E_{p(a|o, s)}\log p(o|a, s)$')
axes[1].legend(title=None)

sns.lineplot(
    x='i', y='surprise', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[2]
)
axes[2].set_xlabel('Time')
axes[2].set_ylabel('Nats')
axes[2].set_title(r'Surprise $-\log p(o|s)$')
axes[2].legend(title=None)

plt.tight_layout()
plt.show()