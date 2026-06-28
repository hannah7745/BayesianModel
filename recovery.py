"""
This is the parameter recovery using the loglikelihood. 

Includes the two functions "loglikelihood" and "recover".
Two plots are generated, one displays the data in a typical scatterplot. 
Due to the high density of data points once many runs of recovery are included, 
another plot depicts the recovery using mean and SEM.
Additionally, the file includes a calculation of correlation estimates.

Go to line 114 for parameters.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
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

#these are the helping functions
def loglikelihood(theta_value, phi_value, data, recover_par="phi", paradigm="No Task", postprob=True):

    theta = Dirichlet(np.full((2, 2), theta_value))
    phi = Dirichlet(np.full((2, 2, 2), phi_value))
    #eta = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float))
    r_goal = 1
    
    log_likelihood = 0

    for trial in data.itertuples():
        s = trial.s
        a = trial.a
        o = trial.o

        if trial.i > trial.training + 1 and paradigm == "Devaluation":
            eta = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float))
        else:
            eta = Dirichlet(np.array([[99, 1], [1, 99]], dtype=float))

        #this is to measure recovery through the posterior, and not individual phi/theta
        if postprob:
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
        
        else: #this is for only looking at the individual parameters 
            if recover_par == 'phi':
                score = phi.get_mean_cpd()[o, a, s]
        
            elif recover_par == 'theta':
                score = theta.get_mean_cpd()[a, s]

        #only consider post-training trials for likelihood
        if trial.i > trial.training:  
            log_likelihood += np.log(score + 1e-12) 

        #learning
        theta.values[a, s] += 1
        phi.values[o, a, s] += 1

    return -log_likelihood #minimizing log-likelihood


def recover(data, fixed=0.5, starts=None, end=10, recover_par='phi', paradigm="No Task", postprob=True):
    if starts is None:
        starts = [0.5]

    best_result = None
    for start in starts:
        if recover_par == 'phi':
            result = minimize(
                lambda x: loglikelihood(fixed, x[0], data, recover_par, paradigm, postprob),
                x0=[start],
                bounds=[(0.1, end)])
        elif recover_par == 'theta':
            result = minimize(
                lambda x: loglikelihood(x[0], fixed, data, recover_par, paradigm, postprob),
                x0=[start],
                bounds=[(0.1, end)])

        if best_result is None or result.fun < best_result.fun:
            best_result = result

    return best_result.x[0]


"""
These are the crucial parameters for recovery.
"""

#------
RECOVER = 'theta' #define the value that is recovered: either "phi" or "theta"
task = "Devaluation" #either "Degradation", "Omission", "Devaluation", "Reversal" or "No Task"
recover_end = 12 #upper bound of recovery.
dirichlet = np.arange(0.5, recover_end, 0.5)
n = 250 #the amount of simulations. Be aware that the code takes quite some time with increasing simulations.
training = 20
trials_num = training + 150
fixed = .5 #the value at which the other parameters is fixed.
forget = None
use_post = True #this is for looking at the posterior. Set it to True. 
start_x0 = None #this is for the starting point of optimization. It's best if it's left at None. If one would hypthetically want to test multiple starting points to average and avoid local minima, define an array of starter points. (Though it provides no qualitative difference, I tested it...)
#------


if task == "No Task": rev_val, deg_val, dev_val = False, False, False
elif task == "Reversal": rev_val, deg_val, dev_val = True, False, False
elif task == "Degradation" or task == "Omission": rev_val, deg_val, dev_val = False, True, False
elif task == "Devaluation": rev_val, deg_val, dev_val = False, False, True

if task == "Degradation":  cont_deg, cont = np.array([0.85, 0.5]), np.array([0.0, 0.5])
else: cont_deg, cont = np.array([0.5, 0.0]), np.array([0.0, 0.5])

results = []

#This is the generation of datasets
for value in dirichlet:
    for i in range(n):
        if RECOVER == 'phi':
            data = pd.DataFrame(simulate_forget(degradation=deg_val, devaluation=dev_val, reversal=rev_val,
                                              phi_value=value, theta_value=fixed, p_oa_deg=cont_deg, p_oa=cont,
                                              training=training, trials=trials_num, forget_window=forget, deterministic=True))
        elif RECOVER == 'theta': 
            data = pd.DataFrame(simulate_forget(degradation=deg_val, devaluation=dev_val, reversal=rev_val,
                                              phi_value=fixed, theta_value=value, p_oa_deg=cont_deg, p_oa=cont,
                                              training=training, trials=trials_num, forget_window=forget, deterministic=True))
        rec_value = recover(data, starts=start_x0, recover_par=RECOVER, end=recover_end, paradigm=task, postprob=use_post)
        results.append({'true_value': value, 'recovered_value': rec_value})

df_results = pd.DataFrame(results)
true_values = df_results['true_value'].values
recovered_values = df_results['recovered_value'].values


#Plot 
plt.figure(figsize=(8,6))
ax = plt.gca()
plt.scatter(true_values, recovered_values, alpha=0.6, color='blue', label='Recovered')
min_v = min(true_values.min(), recovered_values.min())
max_v = max(true_values.max(), recovered_values.max())
plt.plot([min_v, max_v], [min_v, max_v], 'r--', label='Ideal')
plt.xlabel(f"True {RECOVER}")
plt.ylabel(f"Recovered {RECOVER}") 
if RECOVER == 'phi': plt.text(0.8, 0.9, "Theta = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training) + "\ntrials = " + str(trials_num), transform=ax.transAxes, verticalalignment='top')
elif RECOVER == 'theta': plt.text(0.8, 0.9, "Phi = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training) + "\ntrials = " + str(trials_num), transform=ax.transAxes, verticalalignment='top')
if task == "Degradation": plt.title("Parameter Recovery (Post-Training) - Degradation")
if task == "Devaluation": plt.title("Parameter Recovery (Post-Training) - Devaluation")
if task == "Reversal": plt.title("Parameter Recovery (Post-Training) - Reversal")
if task == "Omission": plt.title("Parameter Recovery (Post-Training) - Omission")
plt.grid(True)
plt.legend()
filename = f"recovery_parameter_scatter_{task}_recovered_{RECOVER}_forget_{forget}.png"
plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
plt.show()

#This is the mean plot
df = pd.DataFrame(results)
grouped = df.groupby('true_value')['recovered_value']
means = grouped.mean()
sds = grouped.std()

plt.figure(figsize=(8, 6))
ax = plt.gca()
#plt.errorbar(means.index, means.values, yerr=sds.values, fmt='o', capsize=4, label='Mean ± SD')
grouped = df.groupby('true_value')['recovered_value']
means = grouped.mean()
sds = grouped.std(ddof=1)
ns = grouped.count()
sems = sds / np.sqrt(ns)
plt.errorbar(means.index, means.values, yerr=sems.values, fmt='o', capsize=4, label='Mean ± SEM')

plt.plot([0, max_v], [0, max_v], 'r--', label='Ideal')
plt.xlabel(f'True {RECOVER}')
plt.ylabel(f'Recovered {RECOVER} (mean ± sem)')
if RECOVER == 'phi': plt.text(0.8, 0.05, "Theta = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training) + "\ntrials = " + str(trials_num), transform=ax.transAxes, verticalalignment='bottom')
elif RECOVER == 'theta': plt.text(0.8, 0.05, "Phi = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training) + "\ntrials = " + str(trials_num), transform=ax.transAxes, verticalalignment='bottom')
if task == "Degradation": plt.title(f'Parameter Recovery: {RECOVER} (mean ± SEM) - Degradation')
if task == "Devaluation": plt.title(f'Parameter Recovery: {RECOVER} (mean ± SEM) - Devaluation')
if task == "Reversal": plt.title(f'Parameter Recovery: {RECOVER} (mean ± SEM) - Reversal')
if task == "Omission": plt.title(f'Parameter Recovery: {RECOVER} (mean ± SEM) - Omission')
plt.grid(True)
plt.legend()
filename = f"recovery_parameter_mean_{task}_recovered_{RECOVER}_forget_{forget}.png"
plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
plt.show()


#Correlation estimates
corr_pearson, p_pearson = pearsonr(true_values, recovered_values)
corr_spearman, p_spearman = spearmanr(true_values, recovered_values)
rmse = np.sqrt(np.mean((true_values - recovered_values)**2))

print(f"{RECOVER} Recovery, {task}, training={training} - Correlation and RMSE:")
print(f"Pearson r = {corr_pearson:.3f} (p={p_pearson:.4f})")
print(f"Spearman ρ = {corr_spearman:.3f} (p={p_spearman:.4f})")
print(f"RMSE = {rmse:.3f}")

