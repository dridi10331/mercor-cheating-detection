import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

import lightgbm as lgb
import xgboost as xgb
import networkx as nx

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, 'src'))
from config import *
from evaluation import evaluate_predictions, calculate_cost


def load_data():
    print("=" * 60)
    print("1. LOADING DATA")
    print("=" * 60)
    
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    
    labeled_mask = train_df['is_cheating'].notna()
    train_labeled = train_df[labeled_mask].copy()
    
    print(f"Labeled samples: {len(train_labeled)}")
    print(f"Cheating rate: {train_labeled['is_cheating'].mean():.2%}")
    
    return train_labeled, test_df


def explore_data(df):
    print("\n" + "=" * 60)
    print("2. EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    print("\n--- Data Info ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'count': missing, 'percent': missing_pct})
    print(missing_df[missing_df['count'] > 0])
    
    print("\n--- Target Distribution ---")
    print(df['is_cheating'].value_counts())
    print(f"Class imbalance ratio: {df['is_cheating'].value_counts()[0] / df['is_cheating'].value_counts()[1]:.2f}")
    
    print("\n--- Feature Statistics ---")
    feature_cols = [f'feature_{i:03d}' for i in range(1, 19)]
    print(df[feature_cols].describe().T[['mean', 'std', 'min', 'max']])
    
    return feature_cols


def engineer_features(train_df, test_df, feature_cols):
    print("\n" + "=" * 60)
    print("3. FEATURE ENGINEERING")
    print("=" * 60)
    
    print("\n--- Missing Value Features ---")
    for df in [train_df, test_df]:
        df['missing_count'] = df[feature_cols].isnull().sum(axis=1)
        df['missing_ratio'] = df['missing_count'] / len(feature_cols)
    print(f"Added: missing_count, missing_ratio")
    
    print("\n--- Feature Interactions ---")
    for df in [train_df, test_df]:
        df['feat_001_002_ratio'] = df['feature_001'] / (df['feature_002'] + 1e-6)
        df['feat_004_006_ratio'] = df['feature_004'] / (df['feature_006'] + 1e-6)
        df['feat_004_005_006_sum'] = df['feature_004'] + df['feature_005'] + df['feature_006']
        df['feat_010_log'] = np.log1p(df['feature_010'].fillna(0))
        df['feat_015_negative'] = (df['feature_015'] < 0).astype(int)
    print(f"Added: ratios, sums, log transforms, binary flags")
    
    print("\n--- Graph Features ---")
    graph_df = pd.read_csv(GRAPH_PATH)
    
    degree_counts = pd.concat([
        graph_df['user_a'].value_counts(),
        graph_df['user_b'].value_counts()
    ]).groupby(level=0).sum()
    
    print(f"Graph edges: {len(graph_df)}")
    
    for df in [train_df, test_df]:
        df['degree'] = df['user_hash'].map(degree_counts).fillna(0)
        df['neighbor_cheat_rate'] = 0
    
    print(f"Added: degree")
    
    return train_df, test_df


def preprocess_data(train_df, test_df, feature_cols):
    print("\n" + "=" * 60)
    print("4. DATA PREPROCESSING")
    print("=" * 60)
    
    engineered_cols = [
        'missing_count', 'missing_ratio',
        'feat_001_002_ratio', 'feat_004_006_ratio', 'feat_004_005_006_sum',
        'feat_010_log', 'feat_015_negative',
        'degree', 'neighbor_cheat_rate'
    ]
    all_features = feature_cols + engineered_cols
    
    print("\n--- Handling Missing Values ---")
    X_train = train_df[all_features].copy()
    X_test = test_df[all_features].copy()
    
    for col in all_features:
        median_val = X_train[col].median()
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)
    print(f"Filled missing values with median")
    
    print("\n--- Feature Scaling ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"Applied StandardScaler")
    
    y_train = train_df['is_cheating'].values
    
    print(f"\nFinal shapes:")
    print(f"  X_train: {X_train_scaled.shape}")
    print(f"  X_test: {X_test_scaled.shape}")
    print(f"  y_train: {y_train.shape}")
    
    return X_train_scaled, X_test_scaled, y_train, all_features, scaler


def train_models(X_train, y_train, feature_names):
    print("\n" + "=" * 60)
    print("5. MODEL TRAINING WITH CROSS-VALIDATION")
    print("=" * 60)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=30, max_depth=6, n_jobs=-1, random_state=RANDOM_STATE),
    }
    
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    results = {}
    oof_predictions = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n--- {name} ---")
        
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
        print(f"CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        oof_pred = np.zeros(len(y_train))
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            model.fit(X_tr, y_tr)
            oof_pred[val_idx] = model.predict_proba(X_val)[:, 1]
        
        eval_result = evaluate_predictions(y_train, oof_pred)
        print(f"OOF Cost Score: {eval_result['score']:,.0f}")
        
        model.fit(X_train, y_train)
        
        results[name] = {
            'cv_auc': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cost_score': eval_result['score']
        }
        oof_predictions[name] = oof_pred
        trained_models[name] = model
    
    print(f"\n--- LightGBM ---")
    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.1,
        'feature_fraction': 0.8,
        'verbose': -1,
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    }
    
    lgb_oof = np.zeros(len(y_train))
    lgb_models = []
    
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        train_data = lgb.Dataset(X_tr, label=y_tr)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        model = lgb.train(
            lgb_params, train_data,
            num_boost_round=100,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
        )
        lgb_oof[val_idx] = model.predict(X_val)
        lgb_models.append(model)
    
    lgb_eval = evaluate_predictions(y_train, lgb_oof)
    print(f"CV ROC-AUC: {roc_auc_score(y_train, lgb_oof):.4f}")
    print(f"OOF Cost Score: {lgb_eval['score']:,.0f}")
    
    results['LightGBM'] = {
        'cv_auc': roc_auc_score(y_train, lgb_oof),
        'cost_score': lgb_eval['score']
    }
    oof_predictions['LightGBM'] = lgb_oof
    trained_models['LightGBM'] = lgb_models
    
    print(f"\n--- XGBoost ---")
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    }
    
    xgb_oof = np.zeros(len(y_train))
    xgb_models = []
    
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        dtrain = xgb.DMatrix(X_tr, label=y_tr)
        dval = xgb.DMatrix(X_val, label=y_val)
        
        model = xgb.train(
            xgb_params, dtrain,
            num_boost_round=100,
            evals=[(dval, 'val')],
            early_stopping_rounds=20,
            verbose_eval=False
        )
        xgb_oof[val_idx] = model.predict(dval)
        xgb_models.append(model)
    
    xgb_eval = evaluate_predictions(y_train, xgb_oof)
    print(f"CV ROC-AUC: {roc_auc_score(y_train, xgb_oof):.4f}")
    print(f"OOF Cost Score: {xgb_eval['score']:,.0f}")
    
    results['XGBoost'] = {
        'cv_auc': roc_auc_score(y_train, xgb_oof),
        'cost_score': xgb_eval['score']
    }
    oof_predictions['XGBoost'] = xgb_oof
    trained_models['XGBoost'] = xgb_models
    
    return results, oof_predictions, trained_models


def analyze_feature_importance(trained_models, feature_names):
    print("\n" + "=" * 60)
    print("6. FEATURE IMPORTANCE")
    print("=" * 60)
    
    rf_model = trained_models['Random Forest']
    importance = rf_model.feature_importances_
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("\nTop 15 Features (Random Forest):")
    print(importance_df.head(15).to_string(index=False))
    
    return importance_df


def create_ensemble(oof_predictions, trained_models, X_test, y_train):
    print("\n" + "=" * 60)
    print("7. ENSEMBLE PREDICTIONS")
    print("=" * 60)
    
    print("\n--- Simple Average Ensemble ---")
    ensemble_oof = np.mean([oof_predictions[name] for name in oof_predictions], axis=0)
    ensemble_eval = evaluate_predictions(y_train, ensemble_oof)
    print(f"Ensemble ROC-AUC: {roc_auc_score(y_train, ensemble_oof):.4f}")
    print(f"Ensemble Cost Score: {ensemble_eval['score']:,.0f}")
    
    print("\n--- Weighted Ensemble (LGB + XGB) ---")
    weighted_oof = 0.6 * oof_predictions['LightGBM'] + 0.4 * oof_predictions['XGBoost']
    weighted_eval = evaluate_predictions(y_train, weighted_oof)
    print(f"Weighted ROC-AUC: {roc_auc_score(y_train, weighted_oof):.4f}")
    print(f"Weighted Cost Score: {weighted_eval['score']:,.0f}")
    
    print("\n--- Generating Test Predictions ---")
    
    lgb_test = np.mean([m.predict(X_test) for m in trained_models['LightGBM']], axis=0)
    
    dtest = xgb.DMatrix(X_test)
    xgb_test = np.mean([m.predict(dtest) for m in trained_models['XGBoost']], axis=0)
    
    final_pred = 0.6 * lgb_test + 0.4 * xgb_test
    
    return final_pred, weighted_eval


def generate_submission(test_df, predictions):
    print("\n" + "=" * 60)
    print("8. GENERATING SUBMISSION")
    print("=" * 60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    submission = pd.DataFrame({
        'user_hash': test_df['user_hash'],
        'prediction': predictions.clip(0, 1)
    })
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    submission_path = os.path.join(OUTPUT_DIR, f'submission_{timestamp}.csv')
    submission.to_csv(submission_path, index=False)
    
    submission.to_csv(os.path.join(OUTPUT_DIR, 'submission_latest.csv'), index=False)
    
    print(f"Submission saved: {submission_path}")
    print(f"Predictions range: [{predictions.min():.4f}, {predictions.max():.4f}]")
    
    return submission


def main():
    print("\n" + "=" * 60)
    print("MERCOR CHEATING DETECTION - ML PIPELINE")
    print("=" * 60)
    
    train_df, test_df = load_data()
    feature_cols = explore_data(train_df)
    train_df, test_df = engineer_features(train_df, test_df, feature_cols)
    X_train, X_test, y_train, all_features, scaler = preprocess_data(train_df, test_df, feature_cols)
    results, oof_predictions, trained_models = train_models(X_train, y_train, all_features)
    importance_df = analyze_feature_importance(trained_models, all_features)
    final_predictions, final_eval = create_ensemble(oof_predictions, trained_models, X_test, y_train)
    submission = generate_submission(test_df, final_predictions)
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("\nModel Comparison:")
    for name, res in sorted(results.items(), key=lambda x: x[1]['cost_score'], reverse=True):
        print(f"  {name}: AUC={res['cv_auc']:.4f}, Cost Score={res['cost_score']:,.0f}")
    
    print(f"\nFinal Ensemble Cost Score: {final_eval['score']:,.0f}")
    print(f"Optimal Thresholds: low={final_eval['threshold_low']:.3f}, high={final_eval['threshold_high']:.3f}")
    
    return submission


if __name__ == "__main__":
    submission = main()
