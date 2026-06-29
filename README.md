## Generative Bayesian Action Inference Model

This repository is intended to accompany a bachelor thesis, and contains the implementation of the model, together with the simulation scripts to reproduce the reported results.

- Project overview: examination of the model's performance in classical instrumental learning tasks, including reversal learning, contingency degradation, and outcome devaluation. Includes: simulation scripts, literature-based analyses, parameter/model recovery. See the respective files for more detailed descriptions. 

- Run the file 'main.py' to generate the plots. 

- Plots are saved in the folder 'figures/'. 

- General note on both the 'model.py' and 'model_forget.py' files: Both files use the same internal core model structure, they are kept as different versions to allow for easier understanding.


### Repository Structure

```text
BayesianModel/
├── model.py
├── model_forget.py
├── simulations.py
├── infotheory.py
├── recovery.py
├── recovery_model.py
├── utils.py
├── main.py
├── analysis/
│   ├── canonical_results.py
│   ├── exp_manipulations.py
│   ├── degradation.py
│   └── supplementary.py
└── figures/
```

Files:
- 'model.py': 
    - Implementation of the Bayesian action inference model. Includes a detailed description of the relevant parameters and the decision-making process of the model.
- 'model_forget.py': 
    - Compared to 'model.py', this model is faster, but less detailed. For understanding see file 'model.py', for simulating 'model_forget.py'. Additionally, a forgetting factor is implemented within this model. 
- 'simulations.py': 
    - Simulations and plots to get an overview of qualitative model behavior when different parameters are varied. These plots have no specific reference to the literature, they just provide a general assessment. See this file for a closer description of the paradigms used. 
- 'infotheory.py': 
    - Assessment and plots of the model's behavior under information theoretical criteria.
- 'recovery.py': 
    - Parameter recovery.
- 'recovery_model.py': 
    - Model recovery. 
- 'utils.py':
    - Helping functions.
- 'main.py':
    - The main file from which the plots can be produced. Here, refer to the separate files ('simulations.py', 'analysis/', 'recovery.py' and 'model_recovery.py') to further understand how the data is depicted. 
- 'analysis/': 
    - Folder with files on plots for comparison to literature. Specific papers are mentioned to which our model's behavior can be compared.  
- 'figures/': 
    - Folder with generated plots. 

### Requirements

The scripts rely on standard Python packages:

```bash
pip install numpy pandas matplotlib seaborn scipy
```
