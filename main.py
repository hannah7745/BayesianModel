import numpy as np
from analysis.exp_manipulations import (
    exp_manipulations_reversal,
    exp_manipulations_overtraining,
    exp_manipulations_lesions,
)
from analysis.degradation import (
    deg_diff_contincengies,
    deg_habit_learner
)
from analysis.canonical_results import (
    canon_results,
    canon_results_learner
)
from analysis.supplementary import (
    supp_model, 
    supp_posterior
)
from simulations import (
    simulations_detailed_posterior, 
    simulations_training_durations, 
    simulations_diff_phi_theta
)
from infotheory import info_theory
from recovery import parameter_recovery_plot
from recovery_model import model_recovery_plot


"""
General note on the parameters that can be varied. 
All possible tasks: 
- "No Task"
- "Reversal"
- "Degradation"
- "Omission"
- "Devaluation"
(Hand over task to every function expect for deg_diff_contincengies() and deg_habit_learner()).

Learning inertia can be changed through adjusting:
- phi
- theta

- Set n to define the amount of simulations/"participants". For reliable data, it's best set to n>250.
- The forgetting factor can be changed through "forget", either None (default) or an integer.
- Overtraining effects can often be adjusted through "training". 

Other factors are individual to the functions and plots. 
"""

def main():
    """
    Run the analyses and plots here. 
    Plots are also saved in the folder 'figures/'. 
    See the corresponding files - here, functions and plots (and their reference) 
    are explained in greater detail. The files can also be run separately. 
    """
    #simulations_detailed_posterior()
    #simulations_training_durations(task="Degradation", vf_system=False)
    #simulations_diff_phi_theta()

    #exp_manipulations_reversal()
    #exp_manipulations_overtraining()
    #exp_manipulations_lesions()

    #deg_diff_contincengies()
    #deg_habit_learner()

    #canon_results(inc_valued=False)
    #canon_results_learner()

    #supp_model()
    #supp_posterior()

    #parameter_recovery_plot()
    #model_recovery_plot()

    #info_theory(task="Devaluation", eta_vals=np.array([[1, 99], [99, 1]], dtype=float))# -> aversion
    info_theory(task="Devaluation")


if __name__ == "__main__":
    main()
