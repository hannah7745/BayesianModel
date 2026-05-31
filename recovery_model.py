#Model recovery, see Willson and Collins Paper

#model Mvf: value based system 
#model Mvb: value based system 
#model Mcomb: combined system

#Wilson and Collins: 
#Bayes Information Criterion (BIC)
#Confusion Matrix

#%%
from model import Dirichlet
from scipy.optimize import minimize
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from model_fast import simulate_fast

#%%
models = {'Mvf': {'vf': True, 'vb': False}, 
          'Mvb': {'vf': False, 'vb': True}, 
          'Mcomb': {'vf': True, 'vb': True}}

km = {'Mvf': 1, 'Mvb': 1, 'Mcomb': 2} #number of parameters in each model

def bic(ll, km, t): #ll=loglikelihood, km=number of parameters, t=number of data points
    return -2 * ll + km * np.log(t)

def aic(ll, km):
    return -2 * ll #+ 2 * km  #no log(n) term

def loglikelihood_model(vf, vb, theta_value, phi_value, data, paradigm="deg"):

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
        if trial.i > trial.training + 1 and paradigm == "dev":
            eta = Dirichlet(np.array([[1, 1], [1, 1]], dtype=float))
        else:
            eta = Dirichlet(np.array([[99, 1], [1, 99]], dtype=float))

        p_a_given_s = theta.get_mean_cpd()[:, s]
            
        if paradigm == "deg" or paradigm == "rev":
            p_o_given_a_s = phi.get_mean_cpd()[o, :, s]
            posterior_unnorm = p_o_given_a_s * p_a_given_s 
        
        elif paradigm == "dev":
            #p(r|a,s) = sum_o p(r|o) * p(o|a,s)
            p_r_given_a = eta.get_mean_cpd()[r_goal, :] @ phi.get_mean_cpd()[:, :, s]
            posterior_unnorm = p_r_given_a * p_a_given_s
                   
        posterior = posterior_unnorm / posterior_unnorm.sum()
        score = posterior[a]
        
        #only consider post-training trials for likelihood?
        if True: #trial.i > trial.training:  
            log_likelihood += np.log(score + 1e-12) 

        #learning
        if vf:
            theta.values[a, s] += 1
        if vb:
            phi.values[o, a, s] += 1

    return -log_likelihood


def recover_model(data, vf, vb, paradigm="deg", recover_end=20):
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


#%%
#-------
TASK = "dev" #either "deg"/"dev"/"rev"
recover_end = 12
n = 250
training = 40
trials_num = training + 150
phi = .5
theta = .5
#-------

if TASK == "deg": deg, dev, rev = True, False, False
elif TASK == "dev": deg, dev, rev = False, True, False
elif TASK == "rev": deg, dev, rev = False, False, True

results_bic = np.zeros((3, 3))  
results_aic = np.zeros((3, 3))  
model_names = ['Mvf', 'Mvb', 'Mcomb']

results_bic_detailed = []

for true_i, true_name in enumerate(model_names):
    true_params = models[true_name]
    for sim_i in range(n):
        data = pd.DataFrame(simulate_fast(
            degradation=deg, devaluation=dev, reversal=rev,
            vf=true_params['vf'],
            vb=true_params['vb'],
            phi_value=phi, theta_value=theta,
            training=training, trials=trials_num,
            p_oa_deg=np.array([.95, .7]), p_oa=np.array([0, .7])
        ))
        n_post = len(data)

        metrics = {'true_model': true_name, 'sim_i': sim_i}

        bics = {}
        aics = {}
        for fit_name in model_names:
            fit_params = models[fit_name]
            negll = recover_model(data, fit_params['vf'], fit_params['vb'],
                                   recover_end=recover_end, paradigm=TASK)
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

#Confusion matrix
import seaborn as sns
plt.figure(figsize=(6, 5))
sns.heatmap(results_bic.T,  
            annot=True, fmt='.2f', 
            xticklabels=model_names, yticklabels=model_names,
            cmap='Blues', vmin=0, vmax=1, cbar_kws={'label': 'Proportion of simulations'})
plt.xlabel('True model')
plt.ylabel('Recovered model')
plt.title(f'Model recovery confusion matrix bic - {TASK} (training={training})')
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(results_aic.T,  
            annot=True, fmt='.2f', 
            xticklabels=model_names, yticklabels=model_names,
            cmap='Blues', vmin=0, vmax=1, cbar_kws={'label': 'Proportion of simulations'})
plt.xlabel('True model')
plt.ylabel('Recovered model')
plt.title(f'Model recovery confusion matrix aic - {TASK} (training={training})')
plt.show()

