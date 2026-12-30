"""
Helping functions.
"""

import numpy as np


def task_config(task):
    if task == "No Task":
        return {
            "deg": False,
            "dev": False,
            "rev": False,
            "p_oa": np.array([0.0, 1]),
            "p_oa_deg": np.array([0.0, 1]),
        }
    if task == "Degradation":
        return {
            "deg": True,
            "dev": False,
            "rev": False,
            "p_oa": np.array([0.0, 0.5]),
            "p_oa_deg": np.array([0.5, 0.5]),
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
            "p_oa": np.array([0.0, 0.5]),
            "p_oa_deg": np.array([0.0, 0.5]),
        }
    if task == "Reversal":
        return {
            "deg": True,
            "dev": False,
            "rev": False,
            "p_oa": np.array([0.2, 0.8]),
            "p_oa_deg": np.array([0.8, 0.2]),
        }
    return {
        "deg": False,
        "dev": False,
        "rev": False,
        "p_oa": np.array([0.0, 1]),
        "p_oa_deg": np.array([0.0, 1]),
    }


def task_conditions(task):
    if task in {"Degradation", "Omission"}:
        return [
            {"name": "Training", "degradation": False, "reversal": False, "devaluation": False},
            {"name": "Degradation", "degradation": True, "reversal": False, "devaluation": False},
        ]
    if task == "Devaluation":
        return [
            {"name": "Training", "degradation": False, "reversal": False, "devaluation": False},
            {"name": "Devaluation", "degradation": False, "reversal": False, "devaluation": True},
        ]
    if task == "Reversal":
        return [
            {"name": "Training", "degradation": False, "reversal": False, "devaluation": False},
            {"name": "Reversal", "degradation": False, "reversal": True, "devaluation": False},
        ]
    return [
        {"name": "Training", "degradation": False, "reversal": False, "devaluation": False},
        {"name": "Baseline", "degradation": False, "reversal": False, "devaluation": False},
    ]