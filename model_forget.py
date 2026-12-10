"""
Implementation of a "forgetting" model.

This model is similar to model.py, but its mechanism is more efficient and faster. 
(It directly uses the mathematical properties of the Dirichlet distribution to update the parameters, instead of using inference.query() for each trial.)

Here, after |forget_window|=x trials, the model forgets all previously learned matrices of phi/theta.
Interval [t, t+x] is the period used as learned evidence. 

forget_window is either None (no forgetting) or an integer (the number of trials to remember).

"""

import numpy as np
from collections import deque
from scipy.stats import entropy
from model import Dirichlet


def simulate_forget(vf=True, vb=True, degradation=False, devaluation=False, reversal=False,
                  trials=300, training=100,
                  phi_value=.5,
                  theta_value=.5,
                  eta_table=np.array([[1, 1], [1, 1]], dtype=float),
                  p_oa_deg=np.array([.5, .75]),
                  p_oa=np.array([0, .75]),
                  deterministic=True,
                  forget_window=None,
                  extinction=False,
                  extinction_trials=0, 
                  update_num=1,
                  outcome_schedule=None,
                  outcome_schedule_start=0,
                  phase_schedule=None):
    """Simulate trials, optionally replaying external outcomes over a trial window.

    ``trials`` excludes the optional extinction extension. During extinction,
    actions are still selected, ``o`` is ``0``, and parameter updates are
    frozen. A supplied outcome schedule overrides generated outcomes for its
    contiguous trial window, independent of the selected action. A supplied
    phase schedule selects the contingency for each trial and must cover
    exactly ``trials`` trials.
    """

    if extinction_trials < 0:
        raise ValueError("extinction_trials must be non-negative")
    if extinction and extinction_trials == 0:
        raise ValueError("extinction_trials must be positive when extinction is enabled")
    if not isinstance(outcome_schedule_start, (int, np.integer)):
        raise ValueError("outcome_schedule_start must be an integer")
    if outcome_schedule_start < 0:
        raise ValueError("outcome_schedule_start must be non-negative")
    if outcome_schedule is not None:
        outcome_schedule = np.asarray(outcome_schedule)
        if outcome_schedule.ndim != 1:
            raise ValueError("outcome_schedule must be one-dimensional")
        if not np.all(np.isin(outcome_schedule, [0, 1])):
            raise ValueError("outcome_schedule values must be 0 or 1")
        if outcome_schedule_start + len(outcome_schedule) > trials:
            raise ValueError("outcome_schedule extends beyond the simulated trials")

    phase_names = None
    if phase_schedule is not None:
        if not degradation:
            raise ValueError("phase_schedule requires degradation=True")
        if not isinstance(phase_schedule, (list, tuple)) or not phase_schedule:
            raise ValueError("phase_schedule must be a non-empty sequence of phases")
        phase_names = []
        for phase in phase_schedule:
            if not isinstance(phase, (list, tuple)) or len(phase) != 2:
                raise ValueError("each phase must be a (name, duration) pair")
            phase_name, duration = phase
            if (not isinstance(phase_name, str)
                    or phase_name not in {"training", "reacquisition", "degradation"}):
                raise ValueError(
                    "phase names must be 'training', 'reacquisition', or 'degradation'"
                )
            if (isinstance(duration, (bool, np.bool_))
                    or not isinstance(duration, (int, np.integer))
                    or duration < 1):
                raise ValueError("phase durations must be positive integers")
            phase_names.extend([phase_name] * duration)
        if len(phase_names) != trials:
            raise ValueError("phase durations must sum to trials")


    theta_prior = np.full((2, 2), theta_value, dtype=float)
    phi_prior = np.full((2, 2, 2), phi_value, dtype=float)
    eta = Dirichlet(np.array([[99, 1], [1, 99]], dtype=float))

    #This implements the forgetting mechanism. 
    if forget_window is not None and forget_window > 0:
        history = deque(maxlen=forget_window) #use a queue for the trials that have to be considered
    else:
        history = None
        theta = Dirichlet(theta_prior.copy())
        phi = Dirichlet(phi_prior.copy())

    data = []

    total_trials = trials + extinction_trials if extinction else trials

    for i in range(total_trials):

        s = 0
        o_goal = 1
        r_goal = 1
        in_extinction = extinction and i >= trials

        if devaluation and i == training:
            eta.values = np.asarray(eta_table, dtype=float)

        if history is None:
            theta_mean = theta.get_mean_cpd()
            phi_mean = phi.get_mean_cpd()
        else:
            theta = Dirichlet(theta_prior.copy())
            phi = Dirichlet(phi_prior.copy())
            for s_prev, a_prev, o_prev in history:
                if vf:
                    obs_theta = np.zeros((2, 2), dtype=float)
                    obs_theta[a_prev, s_prev] = 1
                    theta.infer(obs_theta)
                if vb:
                    obs_phi = np.zeros((2, 2, 2), dtype=float)
                    obs_phi[o_prev, a_prev, s_prev] = 1
                    phi.infer(obs_phi)
            theta_mean = theta.get_mean_cpd()
            phi_mean = phi.get_mean_cpd()

        eta_mean = eta.get_mean_cpd() 
        prior = theta_mean[:, s]

        #calculation of posterior through likelihood and prior
        if devaluation:
            p_r_given_a = (eta_mean[r_goal, :] @ phi_mean[:, :, s])
            posterior_unnorm = p_r_given_a * prior
            posterior = posterior_unnorm / posterior_unnorm.sum()
        else:
            likelihood = phi_mean[o_goal, :, s]  
            posterior_unnorm = likelihood * prior
            posterior = posterior_unnorm / posterior_unnorm.sum()

        a = np.random.choice([0, 1], p=posterior)

        if in_extinction:
            o = 0
        elif (outcome_schedule is not None
                and outcome_schedule_start <= i
                < outcome_schedule_start + len(outcome_schedule)):
            o = outcome_schedule[i - outcome_schedule_start]
        else:
            #a-o relation
            if a == 1:
                o = int(np.random.rand() < .5)
            else: #this is a==0
                o = 0

            if deterministic:
                o = a

            # Use explicit phases when supplied; otherwise preserve the
            # original one-way degradation switch.
            in_degradation = (
                phase_names[i] == "degradation"
                if phase_names is not None
                else i > training
            )
            if degradation and in_degradation:
                p1 = p_oa_deg[1]  # p_o_given_a1_deg
                p0 = p_oa_deg[0]  # p_o_given_a0_deg
            else:
                p1 = p_oa[1]  # p_o_given_a1
                p0 = p_oa[0]  # p_o_given_a0

            if degradation:
                if a == 1:
                    o = int(np.random.rand() < p1)
                else:
                    o = int(np.random.rand() < p0)

            if reversal and i > training:
                if a == 1:
                    o = 0
                else:
                    o = 1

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


        if not in_extinction:
            if history is None:
                if vf:
                    theta.values[a, s] += update_num
                if vb:
                    phi.values[o, a, s] += update_num
            else:
                history.append((s, a, o))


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
            'p_o1_given_a0': p_o1_given_a0,
            'p_o_given_s': p_o_given_s,
            'p_r_given_a': p_r_given_a,
            'p_r_given_s': p_r_given_s,
            'cost': cost,
            'error': error,
            'surprise': surprise
        })

    return data


