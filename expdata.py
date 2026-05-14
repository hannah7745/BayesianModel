#We look at the data of Nebe et al. (2024)
#MATLAB files 
#Vaghi - contingency degradation (total response)
#Luque - outcome devaluation by RT
#Pool/Tricomi - outcome devaluation by satiety 

#In outcome devaluation, block response rates are measured... 
#this proves to be difficult for trial level...
#Vaghi: they measure abs. press by block and session - 
#       but! they have 1-sec bins, in which a press could lead to a reward
#       one block is 120s - how do I split the key presses? 

#Pool: they measure abs. press by block and session
#Luque: they measure RT per trial, but here it would be relevant to asses


#---Is it possible to implement no discret space, but allow the model to press at any rate?
#Allows for comparison with the data
#accomodating choices along the continuum, action a rate per x seconds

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
    #/ "a06s4s_2_ExpData.mat" #-number 2 is session
    #/ "mC.mat"
    / "a06s4s_2_5_Block05_KeyPresses.mat"
)

#the total length of the array is the amount of total key presses in this block! 
# at 3: one can see the seconds-bin


data = loadmat(file_path)

print(data.keys())

# %%
import numpy as np
import pandas as pd

i = data["KeyPressesBlock"]
#0->

df = pd.DataFrame(i)

print(df)
# %%
for key in data:
    if not key.startswith("__"):
        arr = data[key]
        print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

# %%
