#Model recovery, see Willson and Collins Paper

#maybe recover different models with different theta and phi
#different iterations, different number of trials, different n for the dirichlet distribution, different bounds for the optimization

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

def bic(ll, km, t):
    return -2 * ll + km * np.log(t)

def aic(ll, km):
    return -2 * ll + 2 * km  #no log(n) term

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
        
        #only consider post-training trials for likelihood!
        if trial.i > trial.training:  
            log_likelihood += np.log(score + 1e-12) 

        #learning
        if vf:
            theta.values[a, s] += 1
        if vb:
            phi.values[o, a, s] += 1

    return -log_likelihood


def recover_model(data, vf, vb, paradigm="deg", recover_end=20):
    if vf and vb:
        result = minimize(lambda x: loglikelihood_model(vf, vb, x[0], x[1], data,
                                         paradigm=paradigm),
            x0=[0.5, 0.5],
            bounds=[(0.01, recover_end), (0.01, recover_end)]
        )
    elif vf:
        result = minimize(lambda x: loglikelihood_model(vf, False, x[0], 0.5, data,
                                         paradigm=paradigm),
            x0=[0.5],
            bounds=[(0.01, recover_end)]
        )
    elif vb:
        result = minimize(lambda x: loglikelihood_model(False, vb, 0.5, x[0], data,
                                         paradigm=paradigm),
            x0=[0.5],
            bounds=[(0.01, recover_end)]
        )
    return result.fun

#%%
#-------
TASK = "deg" #either "deg"/"dev"/"rev"
recover_end = 12
n = 300
training = 10
trials_num = training + 150
phi = .5
theta = .5

if TASK == "deg": deg, dev, rev = True, False, False
elif TASK == "dev": deg, dev, rev = False, True, False
elif TASK == "rev": deg, dev, rev = False, False, True

results_bic = np.zeros((3, 3))  
results_aic = np.zeros((3, 3))  
model_names = ['Mvf', 'Mvb', 'Mcomb']


for true_i, true_name in enumerate(model_names):
    true_params = models[true_name]
    for _ in range(n):
        data = pd.DataFrame(simulate_fast(
            degradation=deg, devaluation=dev, reversal=rev,
            vf=true_params['vf'],
            vb=true_params['vb'],
            phi_value=phi, theta_value=theta,
            training=training, trials=trials_num, 
            p_oa_deg=np.array([.95, .75]), p_oa=np.array([0, .75])
        ))
        n_post = len(data[data['i'] > data['training']])

        #BIC
        bics = {}
        for fit_name in model_names:
            fit_params = models[fit_name]
            negll = recover_model(data, fit_params['vf'], fit_params['vb'],
                                   recover_end=recover_end, paradigm=TASK)
            bics[fit_name] = bic(-negll, km[fit_name], n_post)

        #lowest bic
        recovered = min(bics, key=bics.get)
        recovered_idx = model_names.index(recovered)
        results_bic[true_i, recovered_idx] += 1

        #AIC
        aics = {}
        for fit_name in model_names:
            fit_params = models[fit_name]
            negll = recover_model(data, fit_params['vf'], fit_params['vb'],
                                   recover_end=recover_end, paradigm=TASK)
            aics[fit_name] = aic(-negll, km[fit_name])

        #lowest aic
        recovered_aic = min(aics, key=aics.get)
        recovered_aic_idx = model_names.index(recovered_aic) 
        results_aic[true_i, recovered_aic_idx] += 1

#normalize to proportions
results_bic = results_bic / n
results_aic = results_aic / n

#Confusion matrixx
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


# %%
#Recovering different agents? oops thats not model recovery
#-----
agents = {
    'GoalDirected': {'theta': 15.0, 'phi': 0.5},   
    'Balanced':     {'theta': 0.5,  'phi': 0.5},    
    'Habitual':     {'theta': 0.5,  'phi': 15.0}
}

results = np.zeros((3, 3))  #rows=true type, cols=recovered type
type_names = list(agents.keys())
n = 200

for true_idx, true_name in enumerate(type_names):
    true_theta = agents[true_name]['theta']
    true_phi = agents[true_name]['phi']
    
    for _ in range(n):
        data = pd.DataFrame(simulate_fast(
            devaluation=True,
            phi_value=true_phi, theta_value=true_theta,
            training=50, trials=200
        ))
        n_post = len(data[data['i'] > data['training']])
        
        lls = {}
        for fit_name, fit_params in agents.items():
            ll = -loglikelihood_model(
                vf=True, vb=True,
                theta_value=fit_params['theta'],
                phi_value=fit_params['phi'],
                data=data, paradigm='dev'
            )
            lls[fit_name] = bic(-ll, km=0, t=n_post)  
        
        winner = min(lls, key=lls.get)
        winner_idx = type_names.index(winner)
        results[true_idx, winner_idx] += 1

results = results / n

plt.figure(figsize=(6, 5))
sns.heatmap(results, annot=True, fmt='.2f',
            xticklabels=type_names, yticklabels=type_names,
            cmap='Blues', vmin=0, vmax=1,
            cbar_kws={'label': 'Proportion of simulations'})
plt.xlabel('True type')
plt.ylabel('Recovered type')
plt.title(f'Agent type recovery confusion matrix - {TASK}')
plt.show()
# %%
