"""
This file analyzis the information theoretical aspect of the model by assessing the KL-divergence as cost, 
the error and their sum as surprise. 

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy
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

from model import Dirichlet
from model_forget import simulate_forget


#Vary the values here: 
#-------
task = "Reversal"
training = 25
trials = training + 250
phi = 0.5
theta = 0.5
n = 300
forget = None
eta_vals = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float)) 
#-------


#default values:
cont_deg, cont_trai  = np.array([0.5, 0]), np.array([0.0, 0.5])

if task == "Degradation": deg, dev, rev, cont_deg, cont_trai  = True, False, False, np.array([0.85, 0.5]), np.array([0.0, 0.5])
elif task == "Omission": deg, dev, rev, cont_deg, cont_trai  = True, False, False, np.array([0.5, 0]), np.array([0.0, 0.5])
elif task == "Devaluation": deg, dev, rev = False, True, False
elif task == "Reversal": deg, dev, rev = False, False, True
elif task == "No Task": deg, dev, rev = False, False, False


data = pd.DataFrame()

for pp in range(n):
    data_i = simulate_forget(degradation=deg, reversal=rev, devaluation=dev, training=training,
                    phi_value=phi, theta_value=theta, trials=trials, eta_table=eta_vals,
                    p_oa_deg=cont_deg, p_oa=cont_deg, 
                    forget_window=forget, 
                    deterministic=True)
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
if task == "Devaluation":
    axes[0].set_title(r'Cost $D_{KL}[p(a|r, s)||p(a|s)]$')
else:
    axes[0].set_title(r'Cost $D_{KL}[p(a|o, s)||p(a|s)]$')
axes[0].axvline(training, color='#808080', linestyle='--', label='training end')
if task == "Degradation":
    axes[0].axvline(training+100, color="#D08F0D", linestyle='--', label='habitual insensitivity')
axes[0].legend(title=None)

sns.lineplot(
    x='i', y='error', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[1]
)
axes[1].set_xlabel('Time')
axes[1].set_ylabel('Nats')
if task == "Devaluation":
    axes[1].set_title(r'Error $E_{p(a|r, s)}\log p(r|a, s)$')
else:
    axes[1].set_title(r'Error $E_{p(a|o, s)}\log p(o|a, s)$')
axes[1].axvline(training, color='#808080', linestyle='--', label='training end')
if task == "Degradation":
    axes[1].axvline(training+100, color="#D08F0D", linestyle='--', label='habitual insensitivity')
axes[1].legend(title=None)

sns.lineplot(
    x='i', y='surprise', data=data, estimator='mean', hue='type', errorbar='sd', ax=axes[2]
)
axes[2].set_xlabel('Time')
axes[2].set_ylabel('Nats')
if task == "Devaluation":
    axes[2].set_title(r'Surprise $-\log p(r|s)$')
else:
    axes[2].set_title(r'Surprise $-\log p(o|s)$')
axes[2].axvline(training, color='#808080', linestyle='--', label='training end')
if task == "Degradation":
    axes[2].axvline(training+100, color="#D08F0D", linestyle='--', label='habitual insensitivity')
axes[2].legend(title=None)

fig.suptitle(f'Information Theory Analysis - ' + f' {task}' '- Forgetting Trial Window: ' f'{forget}', fontsize=16, fontweight='bold')

plt.tight_layout()
filename = f"info_theory_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
plt.show()

