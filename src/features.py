"""
Feature engineering for Mercor Cheating Detection.
Includes graph-based features and missing value patterns.
"""

import numpy as np
import pandas as pd
import networkx as nx
from collections import defaultdict
from typing import Dict, Set, Tuple
import warnings
warnings.filterwarnings('ignore')


def load_graph(graph_path: str) -> nx.Graph:
    """Load social graph from edge list."""
    print("Loading social graph...")
    edges_df = pd.read_csv(graph_path)
    G = nx.from_pandas_edgelist(edges_df, 'user_a', 'user_b')
    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def compute_graph_features(
    df: pd.DataFrame,
    G: nx.Graph,
    train_labels: Dict[str, float] = None
) -> pd.DataFrame:
    """
    Compute graph-based features for each user.
    
    Features:
    - degree: number of connections
    - in_graph: whether user appears in graph
    - neighbor_cheating_rate: proportion of neighbors who are cheaters
    - neighbor_cheating_count: count of cheating neighbors
    - has_cheating_neighbor: binary flag
    - clustering_coef: local clustering coefficient
    - connected_component_size: size of user's connected component
    """
    print("Computing graph features...")
    
    user_hashes = df['user_hash'].values
    features = {
        'degree': [],
        'in_graph': [],
        'neighbor_cheating_rate': [],
        'neighbor_cheating_count': [],
        'has_cheating_neighbor': [],
        'clustering_coef': [],
        'component_size': [],
        'neighbor_avg_degree': [],
    }
    
    # Precompute connected components
    components = {}
    for i, comp in enumerate(nx.connected_components(G)):
        size = len(comp)
        for node in comp:
            components[node] = size
    
    # Precompute clustering coefficients (can be slow for large graphs)
    print("Computing clustering coefficients...")
    clustering = nx.clustering(G)
    
    for user in user_hashes:
        if user in G:
            neighbors = list(G.neighbors(user))
            degree = len(neighbors)
            
            features['degree'].append(degree)
            features['in_graph'].append(1)
            features['clustering_coef'].append(clustering.get(user, 0))
            features['component_size'].append(components.get(user, 1))
            
            # Neighbor degree stats
            if degree > 0:
                neighbor_degrees = [G.degree(n) for n in neighbors]
                features['neighbor_avg_degree'].append(np.mean(neighbor_degrees))
            else:
                features['neighbor_avg_degree'].append(0)
            
            # Cheating neighbor features (if labels provided)
            if train_labels is not None and degree > 0:
                cheating_neighbors = sum(
                    1 for n in neighbors 
                    if train_labels.get(n, 0) == 1
                )
                features['neighbor_cheating_count'].append(cheating_neighbors)
                features['neighbor_cheating_rate'].append(cheating_neighbors / degree)
                features['has_cheating_neighbor'].append(1 if cheating_neighbors > 0 else 0)
            else:
                features['neighbor_cheating_count'].append(0)
                features['neighbor_cheating_rate'].append(0)
                features['has_cheating_neighbor'].append(0)
        else:
            # User not in graph
            features['degree'].append(0)
            features['in_graph'].append(0)
            features['clustering_coef'].append(0)
            features['component_size'].append(0)
            features['neighbor_avg_degree'].append(0)
            features['neighbor_cheating_count'].append(0)
            features['neighbor_cheating_rate'].append(0)
            features['has_cheating_neighbor'].append(0)
    
    graph_df = pd.DataFrame(features)
    print(f"Graph features computed: {graph_df.shape[1]} features")
    return graph_df


def compute_missing_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    Create features based on missing value patterns.
    NaN values are informative in this dataset.
    """
    print("Computing missing value features...")
    
    missing_df = pd.DataFrame()
    
    # Count of missing values per row
    missing_df['missing_count'] = df[feature_cols].isna().sum(axis=1)
    missing_df['missing_ratio'] = missing_df['missing_count'] / len(feature_cols)
    
    # Binary flags for each feature being missing
    for col in feature_cols:
        missing_df[f'{col}_missing'] = df[col].isna().astype(int)
    
    # Group missing patterns
    # Features 001-003 often missing together (interview scores?)
    missing_df['group_001_003_missing'] = (
        df[['feature_001', 'feature_002', 'feature_003']].isna().all(axis=1).astype(int)
    )
    
    # Features 007-014 often missing together (platform signals?)
    missing_df['group_007_014_missing'] = (
        df[['feature_007', 'feature_008', 'feature_009', 'feature_010', 
            'feature_011', 'feature_012', 'feature_013', 'feature_014']].isna().any(axis=1).astype(int)
    )
    
    # Features 017-018 missing together
    missing_df['group_017_018_missing'] = (
        df[['feature_017', 'feature_018']].isna().all(axis=1).astype(int)
    )
    
    print(f"Missing features computed: {missing_df.shape[1]} features")
    return missing_df


def compute_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features between behavioral signals."""
    print("Computing interaction features...")
    
    interact_df = pd.DataFrame()
    
    # Ratios and differences between related features
    # Assuming features 001-003 might be related scores
    interact_df['feat_001_002_ratio'] = df['feature_001'] / (df['feature_002'] + 1e-6)
    interact_df['feat_002_003_diff'] = df['feature_002'] - df['feature_003']
    
    # Features 004-006 interactions
    interact_df['feat_004_006_ratio'] = df['feature_004'] / (df['feature_006'] + 1e-6)
    interact_df['feat_004_005_006_sum'] = df['feature_004'] + df['feature_005'] + df['feature_006']
    
    # Feature 010 is high range (0-39M) - likely a count or ID
    interact_df['feat_010_log'] = np.log1p(df['feature_010'])
    
    # Binary feature combinations
    interact_df['binary_sum'] = (
        df['feature_007'].fillna(0) + 
        df['feature_011'].fillna(0) + 
        df['feature_013'].fillna(0) + 
        df['feature_014'].fillna(0)
    )
    
    # Feature 015 can be negative (-7 to 898)
    interact_df['feat_015_negative'] = (df['feature_015'] < 0).astype(int)
    interact_df['feat_015_016_ratio'] = df['feature_015'] / (df['feature_016'] + 1e-6)
    
    # Feature 018 is 0-1 (probability?)
    interact_df['feat_018_extreme'] = ((df['feature_018'] < 0.1) | (df['feature_018'] > 0.9)).astype(int)
    
    print(f"Interaction features computed: {interact_df.shape[1]} features")
    return interact_df


def build_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    graph_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    Build all features for train and test sets.
    Returns (train_features, test_features, feature_names)
    """
    feature_cols = [f'feature_{i:03d}' for i in range(1, 19)]
    
    # Load graph
    G = load_graph(graph_path)
    
    # Create label dict for graph features (only labeled training data)
    labeled_mask = train_df['is_cheating'].notna()
    train_labels = dict(zip(
        train_df.loc[labeled_mask, 'user_hash'],
        train_df.loc[labeled_mask, 'is_cheating']
    ))
    
    # Compute features for train
    print("\n=== Building TRAIN features ===")
    train_graph = compute_graph_features(train_df, G, train_labels)
    train_missing = compute_missing_features(train_df, feature_cols)
    train_interact = compute_interaction_features(train_df)
    
    # Compute features for test
    print("\n=== Building TEST features ===")
    test_graph = compute_graph_features(test_df, G, train_labels)
    test_missing = compute_missing_features(test_df, feature_cols)
    test_interact = compute_interaction_features(test_df)
    
    # Combine all features
    train_features = pd.concat([
        train_df[feature_cols].reset_index(drop=True),
        train_graph.reset_index(drop=True),
        train_missing.reset_index(drop=True),
        train_interact.reset_index(drop=True)
    ], axis=1)
    
    test_features = pd.concat([
        test_df[feature_cols].reset_index(drop=True),
        test_graph.reset_index(drop=True),
        test_missing.reset_index(drop=True),
        test_interact.reset_index(drop=True)
    ], axis=1)
    
    feature_names = list(train_features.columns)
    print(f"\nTotal features: {len(feature_names)}")
    
    return train_features, test_features, feature_names
