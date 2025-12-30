# Mercor Cheating Detection

My solution for the Mercor Cheating Detection Kaggle competition. The goal is to predict if a user is cheating based on behavioral features and social network data.

## What I learned

This project helped me practice:
- Working with imbalanced datasets (30% cheaters vs 70% clean)
- Feature engineering from graph/network data
- Comparing different ML models
- Cross-validation to avoid overfitting
- Ensemble methods to improve predictions

## Dataset

- ~113K labeled training samples
- 18 behavioral features
- 1.7M social network connections
- Custom cost-based evaluation metric

## My approach

1. **EDA** - Explored the data, found that missing values are actually predictive
2. **Feature Engineering**
   - Missing value counts (turned out to be the most important feature!)
   - Feature ratios and interactions
   - Graph degree (number of connections)
3. **Models tested**
   - Logistic Regression (baseline)
   - Decision Tree
   - Random Forest
   - LightGBM
   - XGBoost
4. **Ensemble** - Combined LightGBM + XGBoost for final predictions

## Results

| Model              |  |ROC-AUC |
|-------             |  |--------|
| Logistic Regression|  | 0.785 |
| Decision Tree      |  | 0.807 |
| Random Forest      |  | 0.818 |
| LightGBM           |  | 0.845 |
| XGBoost            |  | 0.844 |

Best single model: **LightGBM** with 0.845 AUC

## Project structure

```
├── train.py               # Main training script
├── requirements.txt       # Python dependencies
├── feature_metadata.json  # Feature descriptions
├── src/
│   ├── config.py          # Paths and parameters
│   ├── evaluation.py      # Custom cost metric
│   ├── features.py        # Feature engineering
│   ├── graph_propagation.py # Graph features
│   └── models.py          # Model utilities
├── outputs/               # Submission files (gitignored)
└── *.csv                  # Data files (gitignored)
```

## How to run

```bash
pip install -r requirements.txt
python train.py
```

Note: You need to download the data from Kaggle first.

## Key findings

- Missing values are super informative - `missing_count` was the #1 feature
- Graph features (degree) helped but not as much as I expected
- LightGBM and XGBoost performed similarly, both much better than sklearn models
- The custom cost metric is tricky - optimizing for AUC doesn't always give the best cost score

## What I'd do differently

- Spend more time on graph features (neighbor cheating rate, etc.)
- Try neural networks
- More hyperparameter tuning
- Pseudo-labeling with unlabeled data
