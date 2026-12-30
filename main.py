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
from literature_visualization.literature_plots import (
    lit_plot_devaluation,
    lit_plot_devaluation_2, 
    lit_plot_reversal
)
from literature_visualization.literature_plots_deg import (
    lit_plot_omission, 
    lit_plot_degradation
)
from literature_visualization.visualization_across_trials import (
    visualize_zero_contingency,
    visualize_across_trials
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

- Learning inertia can be changed through adjusting theta and phi.
- Set n to define the amount of simulations/"participants". For reliable data, it's best set to n>250.
- The forgetting factor can be changed through "forget", either None (default) or an integer.
- Overtraining effects can often be adjusted through "training". 

Other factors are individual to the functions and plots. 
"""

def main():
    """
    Run the analyses and plots here. 
    Plots are also saved in the folder 'figures/'. 
    See the corresponding files - functions and plots (and their reference) 
    are explained in greater detail there. The files can also be run separately. 
    """
    #simulations_detailed_posterior(task="Devaluation", forget=None, training=20, trials=360)
    #simulations_training_durations(task="Devaluation", vf_system=True)
    #simulations_diff_phi_theta()

    #exp_manipulations_reversal(training=50)
    #exp_manipulations_overtraining(task="Omission")
    #exp_manipulations_lesions(task="Degradation")

    #deg_diff_contincengies()
    #deg_habit_learner(training=60)

    #canon_results(inc_valued=False, forget=15, task="Devaluation", probe_offset=5, window=1, n=500, uncertainty="sd") 
    #canon_results_learner()

    #supp_model()
    #supp_posterior()

    #parameter_recovery_plot(RECOVER="phi", task="Devaluation")
    #model_recovery_plot(task="Reversal")

    #info_theory(task="Omission", training=200, trials=3000, line=False) 


    #lit_plot_devaluation(theta=1, phi=1, mod_training=10, ext_training=200, n=100, test=100, forget=None, baseline_window=2, deterministic=True, update_num=1) 

    lit_plot_omission(theta=1, phi=1, mod_training=50, ext_training=200, n=100, test=300, forget=None, baseline_window=4, update_num=1, om_window=50, om_delay=150)

    #lit_plot_degradation(theta=.5, phi=.5, training=8, n=200, phase_trials=100, forget=None, training_window=20, phase_window=20, update_num=1, degradation_test=1)

    #error bars here show run to run spread, not ci over mean
    #lit_plot_reversal(theta=.5, phi=.5, session_length=5, mod_training=20, ext_training=80, n=100, forget=None, learning_criterion=0.8, reversal_sessions=50)

    #visualize_across_trials()
    #visualize_zero_contingency()

if __name__ == "__main__":
    main()
