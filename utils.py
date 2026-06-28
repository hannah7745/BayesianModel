import numpy as np

def task_config(task):
    if task == "Degradation":
        return {
            "deg": True,
            "dev": False,
            "rev": False,
            "p_oa": np.array([0.0, 0.5]),
            "p_oa_deg": np.array([0.85, 0.5]),
        }
    if task == "Omission":
        return {
            "deg": True,
            "dev": False,
            "rev": False,
            "p_oa": np.array([0.0, 0.5]),
            "p_oa_deg": np.array([0.5, 0.0]),
        }
    if task == "Devaluation":
        return {
            "deg": False,
            "dev": True,
            "rev": False,
            "p_oa": np.array([0.0, 1]),
            "p_oa_deg": np.array([0.0, 1]),
        }
    if task == "Reversal":
        return {
            "deg": False,
            "dev": False,
            "rev": True,
            "p_oa": np.array([0.0, 1]),
            "p_oa_deg": np.array([1, 0.0]),
        }
    return {
        "deg": False,
        "dev": False,
        "rev": False,
        "p_oa": np.array([0.0, 1]),
        "p_oa_deg": np.array([0.0, 1]),
    }