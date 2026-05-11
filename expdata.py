#We look at the data of Nebe et al. (2024)
#Vaghi - contingency degradation
#Luque - outcome devaluation by RT
#Pool/Tricomi - outcome devaluation by satiety 

#In outcome devaluation, block response rates are measured... 
#this proves to be difficult for trial level...
#Vaghi: they measure abs. press by block and session - 
#       but! they have 1-sec bins, in which a press could lead to a reward

#Pool: they measure abs. press by block and session
#Luque: they measure RT per trial, but here it would be relevant to asses

#%%
from pathlib import Path
from scipy.io import loadmat

base = Path(__file__).parent

file_path = (
    base.parent
    / "Experimental Data"
    / "Nebe_2024_Vaghi_Raw"
    / "Vaghi"
    / "a06s4s"
    / "a06s4s_2_5_Block05"
    / "a06s4s_2_5_Block05_KeyPresses.mat"
)

data = loadmat(file_path)

print(data.keys())

# %%
import numpy as np
import pandas as pd

#kp = data["KeyPressesBlock"]

df = pd.DataFrame(data["KeyPressesBlock"])

print(df)
# %%
for key in data:
    if not key.startswith("__"):
        arr = data[key]
        print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

# %%
