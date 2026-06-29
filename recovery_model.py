"""
This is the model recovery using the BIC and/or the AIC. 

Uses the loglikelihood.
Investigates the models: 
- Mvf: automatic model, learning only theta
- Mvb: controlled model, learning only phi
- Mcomb: combined model

"""

from model import Dirichlet
from scipy.optimize import minimize
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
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


models = {'Mvf': {'vf': True, 'vb': False}, 
          'Mvb': {'vf': False, 'vb': True}, 
          'Mcomb': {'vf': True, 'vb': True}}

km = {'Mvf': 1, 'Mvb': 1, 'Mcomb': 2} #number of parameters in each model

def bic(ll, km, t): #ll=loglikelihood, km=number of parameters, t=number of data points
    return -2 * ll + km * np.log(t)

def aic(ll, km):
    return -2 * ll + 2 * km  #no log(n) term

def loglikelihood_model(vf, vb, theta_value, phi_value, data, paradigm="No Task"):

    theta = Dirichlet(np.full((2, 2), theta_value))
    phi = Dirichlet(np.full((2, 2, 2), phi_value))
    #eta = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float))
    r_goal = 1
    
    log_likelihood = 0

    for trial in data.itertuples():
        s = trial.s
        a = trial.a
        o = trial.o

        #this is just for devaluation
        if trial.i > trial.training + 1 and paradigm == "Devaluation":
            eta = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float))
        else:
            eta = Dirichlet(np.array([[99, 1], [1, 99]], dtype=float))

        p_a_given_s = theta.get_mean_cpd()[:, s]
        
        if paradigm == "Devaluation":
            #p(r|a,s) = sum_o p(r|o) * p(o|a,s)
            p_r_given_a = eta.get_mean_cpd()[r_goal, :] @ phi.get_mean_cpd()[:, :, s]
            posterior_unnorm = p_r_given_a * p_a_given_s
        else: 
            p_o_given_a_s = phi.get_mean_cpd()[o, :, s]
            posterior_unnorm = p_o_given_a_s * p_a_given_s 
                   
        posterior = posterior_unnorm / posterior_unnorm.sum()
        score = posterior[a]
        
        #Consider all trials for loglikelihood
        log_likelihood += np.log(score + 1e-12) 

        #learning
        if vf:
            theta.values[a, s] += 1
        if vb:
            phi.values[o, a, s] += 1

    return -log_likelihood


def recover_model(data, vf, vb, paradigm="No Task", recover_end=20):
    if vf and vb:
        result = minimize(lambda x: loglikelihood_model(vf, vb, x[0], x[1], data, paradigm=paradigm),
            x0=[0.5, 0.5],
            bounds=[(0.01, recover_end), (0.01, recover_end)]
        )
    elif vf:
        result = minimize(lambda x: loglikelihood_model(vf, False, x[0], 0.5, data, paradigm=paradigm),
            x0=[0.5],
            bounds=[(0.01, recover_end)]
        )
    elif vb:
        result = minimize(lambda x: loglikelihood_model(False, vb, 0.5, x[0], data, paradigm=paradigm),
            x0=[0.5],
            bounds=[(0.01, recover_end)]
        )
    return result.fun


"""
This is the crucial function for model recovery.
"""

def model_recovery_plot(
        task = "Devaluation", #either "Degradation", "Omission", "Devaluation", "Reversal" or "No Task"
        recover_end = 6,
        n = 250,
        training = 40,
        trials_num = 200,
        phi = .5,
        theta = .5,
        forget = None):


    task_cfg = task_config(task)
    rev_val, deg_val, dev_val = task_cfg["rev"], task_cfg["deg"], task_cfg["dev"]
    cont_deg, cont = task_cfg["p_oa_deg"], task_cfg["p_oa"]


    results_bic = np.zeros((3, 3))  
    results_aic = np.zeros((3, 3))  
    model_names = ['Mvf', 'Mvb', 'Mcomb']

    results_bic_detailed = []

    for true_i, true_name in enumerate(model_names):
        true_params = models[true_name]
        for sim_i in range(n):
            data = pd.DataFrame(simulate_forget(
                degradation=deg_val, devaluation=dev_val, reversal=rev_val,
                vf=true_params['vf'],
                vb=true_params['vb'],
                phi_value=phi, theta_value=theta,
                training=training, trials=trials_num,
                p_oa_deg=cont_deg, p_oa=cont, forget_window=forget, deterministic=True
            ))
            n_post = len(data)

            metrics = {'true_model': true_name, 'sim_i': sim_i}

            bics = {}
            aics = {}
            for fit_name in model_names:
                fit_params = models[fit_name]
                negll = recover_model(data, fit_params['vf'], fit_params['vb'],
                                    recover_end=recover_end, paradigm=task)
                ll = -negll
                bic_val = bic(ll, km[fit_name], n_post)
                aic_val = aic(ll, km[fit_name])
                penalty = km[fit_name] * np.log(n_post)

                bics[fit_name] = bic_val
                aics[fit_name] = aic_val

                metrics[f'{fit_name}_ll'] = ll
                metrics[f'{fit_name}_bic'] = bic_val
                metrics[f'{fit_name}_aic'] = aic_val
                metrics[f'{fit_name}_penalty'] = penalty

            results_bic[true_i, model_names.index(min(bics, key=bics.get))] += 1
            results_aic[true_i, model_names.index(min(aics, key=aics.get))] += 1

            results_bic_detailed.append(metrics)

    results_bic = results_bic / n
    results_aic = results_aic / n
    df_detailed = pd.DataFrame(results_bic_detailed)

    fig_bic = plt.figure(figsize=(6, 5))
    ax = fig_bic.add_subplot(111)
    sns.heatmap(results_bic.T,  
                annot=True, fmt='.2f', 
                xticklabels=model_names, yticklabels=model_names,
                cmap='Blues', vmin=0, vmax=1, cbar_kws={'label': 'Proportion of simulations'})
    ax.set_xlabel('True model')
    ax.set_ylabel('Recovered model')
    ax.set_title(f'Model recovery confusion matrix bic - {task} (training={training})')
    filename = f"recovery_model_bic_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    fig_bic.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    fig_aic = plt.figure(figsize=(6, 5))
    ax = fig_aic.add_subplot(111)
    sns.heatmap(results_aic.T,  
                annot=True, fmt='.2f', 
                xticklabels=model_names, yticklabels=model_names,
                cmap='Blues', vmin=0, vmax=1, cbar_kws={'label': 'Proportion of simulations'})
    ax.set_xlabel('True model')
    ax.set_ylabel('Recovered model')
    ax.set_title(f'Model recovery confusion matrix aic - {task} (training={training})')
    filename = f"recovery_model_aic_{task}_phi_{phi}_theta_{theta}_forget_{forget}.png"
    fig_aic.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    plt.show()

    return {
        'figures': {
            'bic': fig_bic,
            'aic': fig_aic,
        }
    }


def main():
    model_recovery_plot()


if __name__ == "__main__":
    main()

