"""Configuration for the Mercor Cheating Detection competition."""

import os

# Get the directory where this config file is located
CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CONFIG_DIR)  # Parent of src/

# Paths
DATA_DIR = PROJECT_DIR
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
GRAPH_PATH = os.path.join(DATA_DIR, "social_graph.csv")
SUBMISSION_PATH = os.path.join(DATA_DIR, "sample_submission.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

# Cost structure for evaluation
COST_FN = 600      # False Negative (cheater passes through)
COST_FP_BLOCK = 300  # False Positive in auto-block
COST_FP_REVIEW = 150  # False Positive in manual review
COST_TP_REVIEW = 5    # True Positive requiring manual review
COST_CORRECT = 0      # Correct auto-pass or auto-block

# Model parameters
RANDOM_STATE = 42
N_FOLDS = 5
