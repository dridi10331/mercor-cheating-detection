"""
Cost-based evaluation metric for Mercor Cheating Detection.
Mirrors the official Kaggle evaluation function.
"""

import numpy as np
from typing import Tuple


def calculate_cost(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold_low: float,
    threshold_high: float,
    cost_fn: float = 600,
    cost_fp_block: float = 300,
    cost_fp_review: float = 150,
    cost_tp_review: float = 5
) -> float:
    """
    Calculate total cost for given thresholds.
    
    Decision regions:
    - pred < threshold_low: auto-pass
    - threshold_low <= pred < threshold_high: manual review
    - pred >= threshold_high: auto-block
    """
    total_cost = 0.0
    
    for true_label, pred_prob in zip(y_true, y_pred_proba):
        if pred_prob < threshold_low:
            # Auto-pass region
            if true_label == 1:
                total_cost += cost_fn  # False negative - cheater passes
        elif pred_prob >= threshold_high:
            # Auto-block region
            if true_label == 0:
                total_cost += cost_fp_block  # False positive - blocked non-cheater
        else:
            # Manual review region
            if true_label == 0:
                total_cost += cost_fp_review  # FP in review
            else:
                total_cost += cost_tp_review  # TP requiring review
    
    return total_cost


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_steps: int = 100
) -> Tuple[float, float, float]:
    """
    Find optimal thresholds that minimize total cost.
    Returns (best_low_threshold, best_high_threshold, min_cost)
    """
    thresholds = np.linspace(0, 1, n_steps)
    
    best_cost = float('inf')
    best_low = 0.0
    best_high = 1.0
    
    for low in thresholds:
        for high in thresholds:
            if high <= low:
                continue
            
            cost = calculate_cost(y_true, y_pred_proba, low, high)
            
            if cost < best_cost:
                best_cost = cost
                best_low = low
                best_high = high
    
    return best_low, best_high, best_cost


def evaluate_predictions(y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict:
    """
    Full evaluation with optimal threshold search.
    Returns dict with thresholds, cost, and score (negative cost).
    """
    low, high, cost = find_optimal_thresholds(y_true, y_pred_proba)
    
    return {
        'threshold_low': low,
        'threshold_high': high,
        'total_cost': cost,
        'score': -cost  # Kaggle score (higher is better)
    }
