"""
Model training and prediction for Mercor Cheating Detection.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

from evaluation import evaluate_predictions


def get_lgb_params() -> dict:
    """LightGBM parameters optimized for this task."""
    return {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 63,
        'max_depth': 8,
        'learning_rate': 0.03,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_child_samples': 50,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'verbose': -1,
        'random_state': 42,
        'n_jobs': -1,
    }


def get_xgb_params() -> dict:
    """XGBoost parameters."""
    return {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'max_depth': 7,
        'learning_rate': 0.03,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 50,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'n_jobs': -1,
        'tree_method': 'hist',
    }


def get_catboost_params() -> dict:
    """CatBoost parameters."""
    return {
        'iterations': 2000,
        'depth': 7,
        'learning_rate': 0.03,
        'l2_leaf_reg': 3,
        'random_seed': 42,
        'verbose': 0,
        'task_type': 'CPU',
        'eval_metric': 'AUC',
    }


def train_lgb_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict
) -> Tuple[lgb.Booster, np.ndarray]:
    """Train LightGBM on a single fold."""
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=3000,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
    )
    
    val_pred = model.predict(X_val)
    return model, val_pred


def train_xgb_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict
) -> Tuple[xgb.Booster, np.ndarray]:
    """Train XGBoost on a single fold."""
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=3000,
        evals=[(dval, 'val')],
        early_stopping_rounds=100,
        verbose_eval=False
    )
    
    val_pred = model.predict(dval)
    return model, val_pred


def train_catboost_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict
) -> Tuple[CatBoostClassifier, np.ndarray]:
    """Train CatBoost on a single fold."""
    model = CatBoostClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=100,
        verbose=False
    )
    
    val_pred = model.predict_proba(X_val)[:, 1]
    return model, val_pred


def cross_validate_model(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = 'lgb',
    n_folds: int = 5,
    random_state: int = 42
) -> Tuple[List, np.ndarray, dict]:
    """
    Cross-validate a model and return OOF predictions.
    
    Returns:
        models: list of trained models
        oof_preds: out-of-fold predictions
        metrics: dict with evaluation metrics
    """
    print(f"\n{'='*50}")
    print(f"Training {model_type.upper()} with {n_folds}-fold CV")
    print(f"{'='*50}")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    oof_preds = np.zeros(len(y))
    models = []
    fold_scores = []
    
    if model_type == 'lgb':
        params = get_lgb_params()
        train_func = train_lgb_fold
    elif model_type == 'xgb':
        params = get_xgb_params()
        train_func = train_xgb_fold
    elif model_type == 'catboost':
        params = get_catboost_params()
        train_func = train_catboost_fold
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\nFold {fold + 1}/{n_folds}")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model, val_pred = train_func(X_train, y_train, X_val, y_val, params)
        
        oof_preds[val_idx] = val_pred
        models.append(model)
        
        # Evaluate fold
        fold_eval = evaluate_predictions(y_val, val_pred)
        fold_scores.append(fold_eval['score'])
        print(f"  Fold score: {fold_eval['score']:,.0f}")
        print(f"  Thresholds: low={fold_eval['threshold_low']:.3f}, high={fold_eval['threshold_high']:.3f}")
    
    # Overall OOF evaluation
    overall_eval = evaluate_predictions(y, oof_preds)
    
    print(f"\n{'='*50}")
    print(f"OOF Results for {model_type.upper()}")
    print(f"{'='*50}")
    print(f"Mean fold score: {np.mean(fold_scores):,.0f} (+/- {np.std(fold_scores):,.0f})")
    print(f"OOF score: {overall_eval['score']:,.0f}")
    print(f"Optimal thresholds: low={overall_eval['threshold_low']:.3f}, high={overall_eval['threshold_high']:.3f}")
    
    return models, oof_preds, overall_eval


def predict_test(
    models: List,
    X_test: np.ndarray,
    model_type: str = 'lgb'
) -> np.ndarray:
    """Generate test predictions by averaging across fold models."""
    preds = np.zeros(len(X_test))
    
    for model in models:
        if model_type == 'lgb':
            preds += model.predict(X_test)
        elif model_type == 'xgb':
            dtest = xgb.DMatrix(X_test)
            preds += model.predict(dtest)
        elif model_type == 'catboost':
            preds += model.predict_proba(X_test)[:, 1]
    
    preds /= len(models)
    return preds


def calibrate_predictions(
    oof_preds: np.ndarray,
    y_true: np.ndarray,
    test_preds: np.ndarray
) -> np.ndarray:
    """Calibrate predictions using isotonic regression."""
    print("\nCalibrating predictions...")
    
    ir = IsotonicRegression(out_of_bounds='clip')
    ir.fit(oof_preds, y_true)
    
    calibrated = ir.predict(test_preds)
    return calibrated


def ensemble_predictions(
    predictions_dict: Dict[str, np.ndarray],
    weights: Dict[str, float] = None
) -> np.ndarray:
    """Ensemble multiple model predictions with optional weights."""
    if weights is None:
        weights = {k: 1.0 / len(predictions_dict) for k in predictions_dict}
    
    ensemble = np.zeros_like(list(predictions_dict.values())[0])
    
    for name, preds in predictions_dict.items():
        ensemble += weights.get(name, 0) * preds
    
    return ensemble
