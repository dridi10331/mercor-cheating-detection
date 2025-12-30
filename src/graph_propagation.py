"""
Graph-based label propagation for semi-supervised learning.
Propagates cheating signals through the social network.
"""

import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from sklearn.semi_supervised import LabelPropagation, LabelSpreading
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


def build_adjacency_matrix(G: nx.Graph, node_list: list) -> sparse.csr_matrix:
    """Build sparse adjacency matrix for given nodes."""
    node_to_idx = {node: i for i, node in enumerate(node_list)}
    n = len(node_list)
    
    rows, cols = [], []
    for node in node_list:
        if node in G:
            for neighbor in G.neighbors(node):
                if neighbor in node_to_idx:
                    rows.append(node_to_idx[node])
                    cols.append(node_to_idx[neighbor])
    
    data = np.ones(len(rows))
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    return adj


def propagate_labels_simple(
    G: nx.Graph,
    known_labels: Dict[str, float],
    all_users: list,
    n_iterations: int = 10,
    alpha: float = 0.5
) -> Dict[str, float]:
    """
    Simple label propagation through the graph.
    
    Args:
        G: NetworkX graph
        known_labels: dict mapping user_hash to label (0 or 1)
        all_users: list of all users to propagate to
        n_iterations: number of propagation iterations
        alpha: weight for neighbor influence vs. original label
    
    Returns:
        dict mapping user_hash to propagated score
    """
    print(f"Running label propagation ({n_iterations} iterations, alpha={alpha})...")
    
    # Initialize scores
    scores = {}
    for user in all_users:
        if user in known_labels:
            scores[user] = known_labels[user]
        else:
            scores[user] = 0.5  # Unknown
    
    # Track which users have known labels (don't update these)
    known_set = set(known_labels.keys())
    
    for iteration in range(n_iterations):
        new_scores = {}
        
        for user in all_users:
            if user in known_set:
                # Keep original label
                new_scores[user] = known_labels[user]
            elif user in G:
                # Average of neighbors
                neighbors = list(G.neighbors(user))
                if neighbors:
                    neighbor_scores = [scores.get(n, 0.5) for n in neighbors]
                    neighbor_avg = np.mean(neighbor_scores)
                    # Blend with current score
                    new_scores[user] = alpha * neighbor_avg + (1 - alpha) * scores[user]
                else:
                    new_scores[user] = scores[user]
            else:
                new_scores[user] = scores[user]
        
        scores = new_scores
    
    return scores


def compute_propagation_features(
    df: pd.DataFrame,
    G: nx.Graph,
    train_labels: Dict[str, float]
) -> pd.DataFrame:
    """
    Compute label propagation features for each user.
    
    Returns DataFrame with propagation-based features.
    """
    print("\nComputing propagation features...")
    
    all_users = df['user_hash'].tolist()
    
    # Run propagation with different parameters
    prop_05 = propagate_labels_simple(G, train_labels, all_users, n_iterations=5, alpha=0.5)
    prop_10 = propagate_labels_simple(G, train_labels, all_users, n_iterations=10, alpha=0.5)
    prop_high_alpha = propagate_labels_simple(G, train_labels, all_users, n_iterations=5, alpha=0.8)
    
    features = pd.DataFrame({
        'prop_score_5iter': [prop_05.get(u, 0.5) for u in all_users],
        'prop_score_10iter': [prop_10.get(u, 0.5) for u in all_users],
        'prop_score_high_alpha': [prop_high_alpha.get(u, 0.5) for u in all_users],
    })
    
    # Difference from 0.5 (uncertainty)
    features['prop_confidence'] = np.abs(features['prop_score_10iter'] - 0.5)
    
    print(f"Propagation features computed: {features.shape[1]} features")
    return features


def compute_neighbor_label_stats(
    df: pd.DataFrame,
    G: nx.Graph,
    train_labels: Dict[str, float],
    max_hops: int = 2
) -> pd.DataFrame:
    """
    Compute statistics about labeled neighbors at different hop distances.
    """
    print(f"\nComputing neighbor label stats (up to {max_hops} hops)...")
    
    all_users = df['user_hash'].tolist()
    
    features = {
        f'hop{h}_cheater_count': [] for h in range(1, max_hops + 1)
    }
    features.update({
        f'hop{h}_clean_count': [] for h in range(1, max_hops + 1)
    })
    features.update({
        f'hop{h}_cheater_ratio': [] for h in range(1, max_hops + 1)
    })
    
    for user in all_users:
        if user not in G:
            for h in range(1, max_hops + 1):
                features[f'hop{h}_cheater_count'].append(0)
                features[f'hop{h}_clean_count'].append(0)
                features[f'hop{h}_cheater_ratio'].append(0)
            continue
        
        # BFS to find neighbors at each hop
        visited = {user}
        current_level = {user}
        
        for hop in range(1, max_hops + 1):
            next_level = set()
            for node in current_level:
                if node in G:
                    for neighbor in G.neighbors(node):
                        if neighbor not in visited:
                            next_level.add(neighbor)
                            visited.add(neighbor)
            
            # Count labeled neighbors at this hop
            cheaters = sum(1 for n in next_level if train_labels.get(n) == 1)
            clean = sum(1 for n in next_level if train_labels.get(n) == 0)
            total_labeled = cheaters + clean
            
            features[f'hop{hop}_cheater_count'].append(cheaters)
            features[f'hop{hop}_clean_count'].append(clean)
            features[f'hop{hop}_cheater_ratio'].append(
                cheaters / total_labeled if total_labeled > 0 else 0
            )
            
            current_level = next_level
    
    result = pd.DataFrame(features)
    print(f"Neighbor label stats computed: {result.shape[1]} features")
    return result
