import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import warnings
from pathlib import Path

def find_project_root(start: Path) -> Path:
    for path in [start, *start.parents]:
        if (path / "model_forget.py").exists() and (path / "model.py").exists():
            return path
    return start

ROOT = find_project_root(Path(__file__).resolve().parent)
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_forget import simulate_forget
from utils import task_config, task_conditions


#implement yoked condition! remember the a-o relation in the original trained set 
#and then use it in the yoked condition, where no A or B leads to the reward

#have a plot with the left side showing the Dezfouli and Balleine 2012 plot, 
#and the right sight the curve of the posterior after training, so that you can actually see the curves, and maybe also the yoked-group
def lit_plot_omission():

    return None