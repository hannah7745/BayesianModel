#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize

from model import Dirichlet
from model_fast import simulate_fast

#these are the helping functions
def loglikelihood(theta_value, phi_value, data, recover_par="phi", paradigm="deg", postprob=True):

    theta = Dirichlet(np.full((2, 2), theta_value))
    phi = Dirichlet(np.full((2, 2, 2), phi_value))
    #eta = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float))
    r_goal = 1
    
    log_likelihood = 0

    for trial in data.itertuples():
        s = trial.s
        a = trial.a
        o = trial.o

        if trial.i > trial.training + 1 and paradigm == "dev":
            eta = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float))
        else:
            eta = Dirichlet(np.array([[99, 1], [1, 99]], dtype=float))

        #this is to measure recovery through the posterior, and not individual phi/theta
        if postprob:
            p_a_given_s = theta.get_mean_cpd()[:, s]
            
            if paradigm == "deg":
                p_o_given_a_s = phi.get_mean_cpd()[o, :, s]
                posterior_unnorm = p_o_given_a_s * p_a_given_s 
        
            elif paradigm == "dev":
                #p(r|a,s) = sum_o p(r|o) * p(o|a,s)
                p_r_given_a = eta.get_mean_cpd()[r_goal, :] @ phi.get_mean_cpd()[:, :, s]
                posterior_unnorm = p_r_given_a * p_a_given_s
                   
            posterior = posterior_unnorm / posterior_unnorm.sum()
            score = posterior[a]
        
        else: #this is for only looking at the individual parameters 
            if recover_par == 'phi':
                score = phi.get_mean_cpd()[o, a, s]
        
            elif recover_par == 'theta':
                score = theta.get_mean_cpd()[a, s]

        #only consider post-training trials for likelihood!
        if trial.i > trial.training:  
            log_likelihood += np.log(score + 1e-12) 

        #learning
        theta.values[a, s] += 1
        phi.values[o, a, s] += 1

    return -log_likelihood #minimizing log-likelihood


def recover(data, fixed=0.5, starts=None, end=10, recover_par='phi', paradigm="deg", postprob=True):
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

#the large errorbars currently are *not* likely due to:
#start of x0, trials, n, 


#these are the crucial parameters for recovery 
#------
RECOVER = 'phi'
TASK = "deg" #either "deg"/"dev"/"rev"
recover_end = 15
dirichlet = np.arange(0.5, recover_end, 0.5)
n = 200
training = 20
trials_num = training + 150
fixed = .5
use_post = True #this is for looking at the posterior
start_x0 = None #this is for starting point of optimization
#------

if TASK == "deg": deg, dev, rev = True, False, False
elif TASK == "dev": deg, dev, rev = False, True, False
elif TASK == "rev": deg, dev, rev = False, False, True

results = []

#This is the generation of datasets
for value in dirichlet:
    for i in range(n):
        if RECOVER == 'phi':
            data = pd.DataFrame(simulate_fast(degradation=deg, devaluation=dev, reversal=rev,
                                              phi_value=value, theta_value=fixed,
                                              training=training, trials=trials_num))
        elif RECOVER == 'theta': 
            data = pd.DataFrame(simulate_fast(degradation=deg, devaluation=dev, reversal=rev,
                                              phi_value=fixed, theta_value=value,
                                              training=training, trials=trials_num))
        rec_value = recover(data, starts=start_x0, recover_par=RECOVER, end=recover_end, paradigm=TASK, postprob=use_post)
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
if deg == True: plt.title("Parameter Recovery (Post-Training) - Degradation")
if dev == True: plt.title("Parameter Recovery (Post-Training) - Devaluation")
if rev == True: plt.title("Parameter Recovery (Post-Training) - Reversal")
plt.grid(True)
plt.legend()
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
if deg == True: plt.title(f'Parameter Recovery: {RECOVER} (mean ± SEM) - Degradation')
if dev == True: plt.title(f'Parameter Recovery: {RECOVER} (mean ± SEM) - Devaluation')
if rev == True: plt.title(f'Parameter Recovery: {RECOVER} (mean ± SEM) - Reversal')
plt.grid(True)
plt.legend()
plt.show()

# %%
#Correlation estimates
from scipy.stats import pearsonr, spearmanr

corr_pearson, p_pearson = pearsonr(true_values, recovered_values)
corr_spearman, p_spearman = spearmanr(true_values, recovered_values)
rmse = np.sqrt(np.mean((true_values - recovered_values)**2))

print(f"{RECOVER} Recovery, {TASK}, training={training} - Correlation and RMSE:")
print(f"Pearson r = {corr_pearson:.3f} (p={p_pearson:.4f})")
print(f"Spearman ρ = {corr_spearman:.3f} (p={p_spearman:.4f})")
print(f"RMSE = {rmse:.3f}")
# %%
