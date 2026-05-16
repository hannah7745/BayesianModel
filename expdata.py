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

#------------------------
#Ideas on how to fit the model:
#------------------------
#-in Vaghi and Pool, we have rel_press. Although this goes higher than 1, it could still be used as a proxy
# for the posterior a1
#the issue is just, that this results in blocks (12 blocks x 4 sessions), 
# so I could just look at one number per training, and per degradation
# and don't know whether thats enough... because multiple parameters (phi, theta, training)
# could lead to the same rel_press

#- I could also collapse the multiple presses that are possible within a 1s bin into just one press,
#  and count that as a trial. Though I'd lose information...
#  but it would work?

#ah shoot, there is no o, not measured in the data as it seems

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
