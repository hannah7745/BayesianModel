"""
The core structure of the model is introduced here. 
 
Decision-making corresponds to inferring an action 'a' that most likely produces the desired 
outcome 'o_goal' given a state 's'.

Here, the model combines the prior p(a|s) with the likelihood p(o|a,s) to learn by inferring a 
posterior p(a|s, o). 
The prior can be understood as stimulus-conditioned over actions as automatic processing (see also vf),
while the process of inverting the likelihood in the inference process to reach a desired outcome 
can be understood as controlled processing (see also vb).

Conditional probabilities are learned through the following parameters:
The prior through theta, the likelihood through phi and 
the outcome-reward contingency p(r|o) by eta. 

The current implementation assumes a definite state, thus s is set to s=0.
The posterior is calculated based on the evidence of s and o in degradation and reversal,
and based on s and r in devaluation. 

There are three factors that influence the habitual strength of the model. 
1. Overtraining: Change this by adjusting the parameter "training". With more training trials, more evidence accumulates and strengthens the prior in its rigidity. 
2. Learning inertia: The predefined rigidity with which new information is integrated. Described through theta and/or phi, 
    which get initialized through a Dirichlet distribution. 
3. Forgetting: see "model_forget.py" for a detailed description.
"""

import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import BeliefPropagation
from scipy.stats import entropy

class Dirichlet():
    def __init__(self, init_values):
        self.values = np.asarray(init_values, dtype=float)

    def infer(self, observations):
        self.values = self.values + np.asarray(observations, dtype=float)  #basic update function

    def get_mean_cpd(self):
        return self.values / self.values.sum(axis=0)

#Only necessary for binary s:
#                  s =   0  0    1  1  
#                  a =   0  1    0  1  
gen_process = np.array([[1, 0], [0, 1]])    


def simulate(vf=True, vb=True, degradation=False, devaluation=False, reversal=False,
             trials=300, training=100,
             phi_value=.5,                                       
             theta_value=.5,                                     
             eta_table=np.array([[1, 1], [1, 1]], dtype=float), 
             p_oa_deg=np.array([.5, .75]), 
             p_oa=np.array([0, .75]), 
             deterministic=True):                                                 

    #Dependencies
    model = DiscreteBayesianNetwork([
        ('s', 'a'),
        ('s', 'o'),
        ('a', 'o'),
        ('o', 'r')
    ])
    #Define priors and CPDs
    cpd_s = TabularCPD('s', 2, [[1], [0.]])  #defines p(s) - this will become necessary for binary s
    theta = Dirichlet(np.full((2, 2), theta_value, dtype=float))  
    cpd_a = TabularCPD('a', 2, evidence=['s'], evidence_card=[2],
                       values=theta.get_mean_cpd())  #defines p(a | s)
    phi = Dirichlet(np.full((2, 2, 2), phi_value, dtype=float))  
    cpd_o = TabularCPD('o', 2, evidence=['a', 's'], evidence_card=[2, 2],
                        values=phi.get_mean_cpd().reshape(2, -1))  #defines p(o | a, s)
    eta = Dirichlet(np.array([[99, 1], [1, 99]], dtype=float)) #this will be adjusted in devaluation
    cpd_r = TabularCPD('r', 2, evidence=['o'], evidence_card=[2],
                        values=eta.get_mean_cpd())  #defines p(r | o)
    
    model.add_cpds(cpd_s, cpd_a, cpd_o, cpd_r)

    data = []

    for i in range(trials):

        #Inference
        inference = BeliefPropagation(model)
        s = 0  #if binary states: s = np.random.choice([0, 1], p=[.5, .5])
        o_goal = 1 #fixed
        r_goal = 1 #fixed
        prior = inference.query(['a'], evidence={'s': s}).values
        if devaluation:
            posterior = inference.query(['a'], evidence={'s': s, 'r': r_goal}).values
        else: posterior = inference.query(['a'], evidence={'s': s, 'o': o_goal}).values

        a = np.random.choice([0, 1], p=posterior) #a is chosen based on the posterior
        
        #a-o relation when not deterministic
        if not deterministic:
            if a == 1:
                o = int(np.random.rand() < .5)
            else: #this is a==0
                o = 0

        if deterministic:
            o = a


        #---contingencies in degradation
        if degradation and i > training:
            p1 = p_oa_deg[1] #p(o|a=1, s) in degradation
            p0 = p_oa_deg[0] #p(o|a=0, s) in degradation
        else:
            p1 = p_oa[1] #p(o|a=1, s)
            p0 = p_oa[0] #p(o|a=0, s)

        if degradation:
            if a == 1:
                o = int(np.random.rand() < p1)
            else:
                o = int(np.random.rand() < p0) #a=0, in training always o=0 

        #---reversal
        if reversal and i > training: 
            if a == 1:
                o = 0
            else: 
                o = 1    
       
        #---in devaluation, we change p(r|o) after learning
        if devaluation and i > training - 1: 
            eta.values = np.asarray(eta_table, dtype=float)

        #-----measure the performance of the model
        posterior_a0 = posterior[0]
        posterior_a1 = posterior[1]

        p_a1 = inference.query(['a'], evidence={'s': s}).values[1] #prior[1]
        p_a0 = inference.query(['a'], evidence={'s': s}).values[0]
        p_o1_given_a1 = inference.query(['o'], evidence={'a': 1, 's': s}).values[o_goal]
        p_o1_given_a0 = inference.query(['o'], evidence={'a': 0, 's': s}).values[o_goal]
        p_o_given_s = inference.query(['o'], evidence={'s': s}).values[o_goal]

        #Relevant for devaluation
        p_r_given_a = inference.query(['r'], evidence={'a': 1, 's': s}).values[r_goal]
        p_r_given_s = inference.query(['r'], evidence={'s': s}).values[r_goal]
        
        #Calculate suprise
        cost = entropy(posterior, prior)
        if devaluation:
            likelihood = (eta.get_mean_cpd()[r_goal, :] @ phi.get_mean_cpd()[:, :, s])
        else: 
            likelihood = phi.get_mean_cpd()[o_goal, :, s]
        error = -1 * np.sum(posterior * np.log(likelihood))
        surprise = error + cost

        #Learn
        if vf:
            obs_theta = np.zeros((2, 2))
            obs_theta[a, s] = 1
            theta.infer(obs_theta)
        if vb:
            obs_phi = np.zeros((2, 2, 2))
            obs_phi[o, a, s] = 1
            phi.infer(obs_phi)

        #Update model
        if vf:
            cpd_a = TabularCPD('a', 2, evidence=['s'], evidence_card=[2],
                           values=theta.get_mean_cpd())
            model.add_cpds(cpd_a)
        if vb:
            cpd_o = TabularCPD('o', 2, evidence=['a', 's'], evidence_card=[2, 2],
                            values=phi.get_mean_cpd().reshape(2, -1))
            model.add_cpds(cpd_o)

        cpd_r = TabularCPD('r', 2, evidence=['o'], evidence_card=[2],
                            values=eta.get_mean_cpd())
        model.add_cpds(cpd_r)

        #Save
        data.append({'i': i, 
                     's': s,
                     'a': a,
                     'o': o, 
                     'training': training,
                     'o_goal': o_goal,
                     'r_goal': r_goal,
                     'posterior_a0': posterior_a0,
                     'posterior_a1': posterior_a1, 
                     'p_a1': p_a1,
                     'p_a0': p_a0,
                     'p_o1_given_a1': p_o1_given_a1,
                     'p_o1_given_a0': p_o1_given_a0,
                     'p_o_given_s': p_o_given_s,
                     'p_r_given_a': p_r_given_a,
                     'p_r_given_s': p_r_given_s, 
                     'cost': cost,
                     'error': error,
                     'surprise': surprise
                     })

    return data 