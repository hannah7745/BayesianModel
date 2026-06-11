#Information theory analysis functions
import numpy as np
from scipy.stats import entropy

from model import Dirichlet
from model_fast import simulate_fast
from model_forget import simulate_forget


#1. Entropy of the action posterior as a habit index
#2. KL divergence between prior and posterior as a learning signal
#   KL(posterior || prior)