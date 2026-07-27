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
from utils import task_config


def info_theory(
    task = "Reversal", 
    training = 25, 
    trials = 250, 
    phi = 0.5, 
    theta = 0.5, 
    n = 300, 
    forget = None, 
    eta_vals = None,
    line = False):

    if eta_vals is None:
        eta_vals = np.array([[1, 1], [1, 1]], dtype=float)
    else:
        eta_vals = np.asarray(eta_vals, dtype=float)

    task_conditions = task_config(task)
    deg = task_conditions["deg"]
    dev = task_conditions["dev"]
    rev = task_conditions["rev"]
    cont_deg = task_conditions["p_oa_deg"]
    cont = task_conditions["p_oa"]


    data = pd.DataFrame()

    for pp in range(n):
        data_i = simulate_forget(degradation=deg, reversal=rev, devaluation=dev, training=training,
                        phi_value=phi, theta_value=theta, trials=trials, eta_table=eta_vals,
                        p_oa_deg=cont_deg, p_oa=cont, 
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
    if not task == "No Task":
        axes[0].axvline(training, color='#808080', linestyle='--', label='training end')
    if (task == "Omission" or task == "Reversal") and line:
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
    if not task == "No Task":
        axes[1].axvline(training, color='#808080', linestyle='--', label='training end')
    if (task == "Omission" or task == "Reversal") and line:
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
    if not task == "No Task":
        axes[2].axvline(training, color='#808080', linestyle='--', label='training end')
    if (task == "Omission" or task == "Reversal") and line:
        axes[2].axvline(training+100, color="#D08F0D", linestyle='--', label='habitual insensitivity')
    axes[2].legend(title=None)

    fig.suptitle(f'Information Theory Analysis - ' + f' {task} ' + '- Forgetting Trial Window: ' f'{forget}', fontsize=16, fontweight='bold')

    plt.tight_layout()
    filename = f"info_theory_{task}_training_{training}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()
    return fig 

def main():
    info_theory()

if __name__ == "__main__":
    main()