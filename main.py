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
(Hand over to every function expect for deg_diff_contincengies() and deg_habit_learner()).
"""

def main():
    """
    Run the analyses and plots here. 
    In the corresponding files, functions and plots (and their reference) 
    are explained in greater detail.
    """

    #exp_manipulations_reversal()
    exp_manipulations_overtraining()
    #exp_manipulations_lesions()

    #deg_diff_contincengies()
    #deg_habit_learner()

    #canon_results()
    #canon_results_learner()

    #supp_model()
    #supp_posterior()

    #info_theory(task="Devaluation")

    #parameter_recovery_plot()
    #model_recovery_plot()


if __name__ == "__main__":
    main()
