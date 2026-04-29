import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from model import simulate

RECOVER = 'theta' 
range_end = 8
kappa_grid = np.arange(6, range_end, 0.5) # this is the the span of values one wants to test for recovery
n = 10 #amount of simulations

#these functions help with recovery, defining whether phi or theta
def simulate_for_recovery(kappa, RECOVER):
    if RECOVER == 'phi':
        return simulate(degradation=True, phi_value=kappa, theta_value=.5)
    else: 
        return simulate(degradation=True, phi_value=.5, theta_value=kappa)

#this is important for grid search
def extract_trajectory(data, RECOVER=RECOVER):
    if RECOVER == 'phi':
        return np.array([trial['p_o1_given_a'] for trial in data])
    else:
        return np.array([trial['p_a1'] for trial in data])

def recover_kappa(observed_data, reference_trajs, RECOVER=RECOVER): 
    #grid search using mean squared error as loss function/reference trajectories
    observed_traj = extract_trajectory(observed_data, RECOVER)

    best_kappa = None
    best_loss = np.inf

    for kappa, mean_traj in reference_trajs.items():
        loss = np.mean((observed_traj - mean_traj) ** 2)  
        #this is the mean squared error between the observed trajectory and the reference trajectory for a given k
        if loss < best_loss:
            best_loss = loss
            best_kappa = kappa

    return best_kappa

#Computing the reference trajectories
print(f"Precomputing reference trajectories, recovering {RECOVER}...")
reference_trajs = {}
for kappa in kappa_grid:
    print(f"  κ = {kappa:.1f}")
    trajs = [extract_trajectory(simulate_for_recovery(kappa, RECOVER)) for _ in range(n)]
    reference_trajs[kappa] = np.mean(trajs, axis=0)

#Generate datasets and recover 
results = []
for k in kappa_grid:
    print(f"Processing κ = {k:.1f}...")
    for _ in range(n):
        data = simulate_for_recovery(k, RECOVER)
        rec  = recover_kappa(data, reference_trajs, RECOVER)
        results.append({'true_kappa': k, 'recovered_kappa': rec})

df = pd.DataFrame(results)

# %%
#my Plot
grouped = df.groupby('true_kappa')['recovered_kappa']
means   = grouped.mean()
stds    = grouped.std()

plt.figure(figsize=(6, 6))
plt.errorbar(means.index, means.values, yerr=stds.values,
             fmt='o', capsize=4, label='Recovered κ (mean ± std)')
plt.plot([0, range_end], [0, range_end], 'k--', label='Identity (perfect recovery)')
plt.xlabel(f'True κ {RECOVER}')
plt.ylabel(f'Recovered κ {RECOVER} (mean ± std)')
plt.title(f'Parameter Recovery: {RECOVER} strength')
plt.legend()
plt.tight_layout()
plt.show()

# %%