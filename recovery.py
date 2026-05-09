#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize

from model import simulate
from model import Dirichlet
from model_fast import simulate_fast

#ToDo: minimize, recovery only after training in paradigms 
#ToDo: look at different training durations!!!
#ToDo: Look at different paradigms! 
#ToDo: investigate whether there is a much higher difference between extremes, 
#      and also when steps are smaller!!!

#%%
#these are the helping functions
def loglikelihood(theta_value, phi_value, data, recover_par="phi"):

    theta = Dirichlet(np.full((2, 2), theta_value))
    phi = Dirichlet(np.full((2, 2, 2), phi_value))
    log_likelihood = 0

    for trial in data.itertuples():
        s = trial.s
        a = trial.a
        o = trial.o

        if recover_par == 'phi':
            score = phi.get_mean_cpd()[o, a, s]
        
        elif recover_par == 'theta':
            score = theta.get_mean_cpd()[a, s]

        elif recover_par == 'both':
            p_a_given_s = theta.get_mean_cpd()[:, s]
            p_o_given_a_s = phi.get_mean_cpd()[o, :, s]

            posterior_unnorm = p_o_given_a_s * p_a_given_s
            posterior = posterior_unnorm / posterior_unnorm.sum()
            score = posterior[a]  

        #only consider post-training trials for likelihood
        if trial.i > trial.training:  
            log_likelihood += np.log(score + 1e-12) 

        #learning
        theta.values[a, s] += 1
        phi.values[o, a, s] += 1

    return -log_likelihood       #minimizing the log-likelihood


def recover(data, fixed= 0.5, start=0.5, end=10, recover_par='phi'):

    if recover_par == 'phi':
        result = minimize(lambda x: loglikelihood(fixed, x[0], data, recover_par), 
                        x0=[start], 
                        bounds=[(0.01, end)])
    elif recover_par == 'theta': 
        result = minimize(lambda x: loglikelihood(x[0], fixed, data, recover_par), 
                        x0=[start], 
                        bounds=[(0.01, end)])
    elif recover_par == 'both': #here is still some code missing for the "both" assignment
        result = minimize(lambda x: loglikelihood(x[0], x[1], data, recover_par), 
                        x0=[start, start], 
                        bounds=[(0.01, end), (0.01, end)])
    
    return result.x[0]


#%%
#run this cell for recovery
#some findings: 
#in phi: with increased training, the recovered value increases (above the true value)

RECOVER = 'phi'
recover_end = 15
dirichlet = np.arange(0.5, recover_end, 0.5)
n = 250
training = 10
fixed = .5
deg = False
dev = True
rev = False

results = []

#This is the generation of datasets
for value in dirichlet:
    for i in range(n):
        if RECOVER == 'phi':
            data = pd.DataFrame(simulate_fast(degradation=deg, devaluation=dev, reversal=rev,
                                              phi_value=value, theta_value=fixed,
                                              training=training, trials=200))
        elif RECOVER == 'theta': 
            data = pd.DataFrame(simulate_fast(degradation=deg, devaluation=dev, reversal=rev,
                                              phi_value=fixed, theta_value=value,
                                              training=training, trials=200))
        rec_value = recover(data, recover_par=RECOVER, end=recover_end)
        results.append({'true_value': value, 'recovered_value': rec_value})

df_results = pd.DataFrame(results)
true_values = df_results['true_value'].values
recovered_values = df_results['recovered_value'].values

# %%
#Plot 
plt.figure(figsize=(8,6))
ax = plt.gca()
plt.scatter(true_values, recovered_values, alpha=0.6, color='blue', label='Recovered')
min_v = min(true_values.min(), recovered_values.min())
max_v = max(true_values.max(), recovered_values.max())
plt.plot([min_v, max_v], [min_v, max_v], 'r--', label='Ideal')
plt.xlabel(f"True {RECOVER}")
plt.ylabel(f"Recovered {RECOVER}") 
if RECOVER == 'phi': plt.text(0.8, 0.9, "Theta = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training), transform=ax.transAxes, verticalalignment='top')
elif RECOVER == 'theta': plt.text(0.8, 0.9, "Phi = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training), transform=ax.transAxes, verticalalignment='top')
if deg == True: plt.title("Parameter Recovery (Post-Training) - Degradation")
if dev == True: plt.title("Parameter Recovery (Post-Training) - Devaluation")
if rev == True: plt.title("Parameter Recovery (Post-Training) - Reversal")
plt.grid(True)
plt.legend()
plt.show()


#%%
#This is the mean plot
df = pd.DataFrame(results)
grouped = df.groupby('true_value')['recovered_value']
means = grouped.mean()
sds = grouped.std()

plt.figure(figsize=(8, 6))
ax = plt.gca()
plt.errorbar(means.index, means.values, yerr=sds.values, fmt='o', capsize=4, label='Mean ± SD')
plt.plot([0, recover_end], [0, 10.5], 'r--', label='Ideal')
plt.xlabel(f'True {RECOVER}')
plt.ylabel(f'Recovered {RECOVER} (mean ± sd)')
if RECOVER == 'phi': plt.text(0.8, 0.05, "Theta = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training), transform=ax.transAxes, verticalalignment='bottom')
elif RECOVER == 'theta': plt.text(0.8, 0.05, "Phi = " + str(fixed) + "\nn = " + str(n) + "\ntraining = " + str(training), transform=ax.transAxes, verticalalignment='bottom')
if deg == True: plt.title(f'Parameter Recovery: {RECOVER} (mean ± SD) - Degradation')
if dev == True: plt.title(f'Parameter Recovery: {RECOVER} (mean ± SD) - Devaluation')
if rev == True: plt.title(f'Parameter Recovery: {RECOVER} (mean ± SD) - Reversal')
plt.grid(True)
plt.legend()
plt.show()
# %%
