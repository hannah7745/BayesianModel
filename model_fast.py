#This is the same model, but without using a Bayesian Network 
#it's faster, but less detailed (makes no use of BeliefPropagation)
#For specific understanding: model
#For simulating: model_fast

import numpy as np
from scipy.stats import entropy

class Dirichlet():
    def __init__(self, init_values):
        self.values = init_values.astype(float)

    def infer(self, observations):
        self.values += observations

    def get_mean_cpd(self):
        return self.values / self.values.sum(axis=0, keepdims=True)


def simulate_fast(vf=True, vb=True, degradation=False, devaluation=False, reversal=False,
                  trials=300, training=100,
                  phi_value=.5,
                  theta_value=.5,
                  eta_table=np.array([[1, 1], [1, 1]], dtype=float), 
                  p_oa_deg=np.array([.5, .75]), 
                  p_oa=np.array([0, .75]), 
                  deterministic=True
                  ):


    theta = Dirichlet(np.full((2, 2), theta_value))
    phi = Dirichlet(np.full((2, 2, 2), phi_value))
    eta = Dirichlet(np.array([[99, 1], [1, 99]], dtype=float))

    data = []

    for i in range(trials):

        s = 0
        o_goal = 1
        r_goal = 1

        theta_mean = theta.get_mean_cpd() #p(a|s)
        phi_mean = phi.get_mean_cpd() #p(o|a,s)
        eta_mean = eta.get_mean_cpd() #p(r|o)
        prior = theta_mean[:, s] 

        if devaluation:
            #p(r|a,s) = sum_o p(r|o)*p(o|a,s)
            p_r_given_a = (eta_mean[r_goal, :] @ phi_mean[:, :, s])
            posterior_unnorm = p_r_given_a * prior
            posterior = posterior_unnorm / posterior_unnorm.sum()

        else: #deg, rev and no task
            likelihood = phi_mean[o_goal, :, s] #p(o|a,s)
            posterior_unnorm = likelihood * prior
            posterior = posterior_unnorm / posterior_unnorm.sum()

        a = np.random.choice([0, 1], p=posterior)

        #a-o relation
        if a == 1:
            o = int(np.random.rand() < .5)
        else: #so this is a==0
            o = 0

        if deterministic:
            o = a

        if degradation and i > training:
            p1 = p_oa_deg[1] #p_o_given_a1_deg
            p0 = p_oa_deg[0] #p_o_given_a0_deg
        else:
            p1 = p_oa[1] #p_o_given_a1
            p0 = p_oa[0] #p_o_given_a0

        if degradation:
            if a == 1:
                o = int(np.random.rand() < p1)
            else: #so this is a==0
                o = int(np.random.rand() < p0)

        if reversal and i > training: 
            if a == 1:
                o = 0
            else: 
                o = 1  

        if devaluation and i > training - 1:
            eta.values = eta_table

        #-----measure the performance of the model  
        posterior_a0 = posterior[0]
        posterior_a1 = posterior[1]

        p_a1 = prior[1]
        p_a0 = prior[0]

        p_o1_given_a1 = phi_mean[o_goal, 1, s]
        p_o1_given_a0 = phi_mean[o_goal, 0, s]
        p_o_given_s = (phi_mean[o_goal, :, s] @ prior)

        p_r_given_a = (eta_mean[r_goal, :] @ phi_mean[:, 1, s])
        p_r_given_s = (eta_mean[r_goal, :] @ (phi_mean[:, :, s] @ prior))

        #Calculate suprise
        cost = entropy(posterior, prior)
        if devaluation:
            likelihood = (eta_mean[r_goal, :] @ phi.get_mean_cpd()[:, :, s])
        else: 
            likelihood = phi.get_mean_cpd()[o_goal, :, s]
        error = -1 * np.sum(posterior * np.log(likelihood))
        surprise = error + cost

        if vf:
            theta.values[a, s] += 1

        if vb:
            phi.values[o, a, s] += 1

        data.append({
            'i': i,
            's': s,
            'a': a,
            'o': o,
            'o_goal': o_goal,
            'r_goal': r_goal,
            'training': training,
            'posterior_a0': posterior_a0,
            'posterior_a1': posterior_a1,
            'p_a1': p_a1,
            'p_a0': p_a0,
            'p_o1_given_a1': p_o1_given_a1,
            'p_o_given_s': p_o_given_s,
            'p_r_given_a': p_r_given_a,
            'p_r_given_s': p_r_given_s,
            'p_o1_given_a0': p_o1_given_a0, 
            'cost': cost,
            'error': error,
            'surprise': surprise
        })

    return data #, phi.get_mean_cpd()