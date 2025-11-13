# evaluation/metrics.py
"""
Evaluation metrics for RAG retrieval.
(MRR, Recall@k, Precision@k, NDCG@k)
"""
import numpy as np
from typing import List, Set

def calculate_mrr(ranked_results: List[str], relevant: Set[str]) -> float:
    """
    Mean Reciprocal Rank: 1 / rank_of_first_relevant_item
    If no relevant items, return 0.
    """
    for i, doc_id in enumerate(ranked_results, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0

def calculate_recall_at_k(ranked_results: List[str], relevant: Set[str], k: int) -> float:
    """
    Recall@k: 1 if ANY relevant doc in top k, else 0
    """
    if not relevant: # If ground truth is empty, recall is 0
        return 0.0
    topk = ranked_results[:k]
    return 1.0 if any(doc_id in relevant for doc_id in topk) else 0.0

def calculate_precision_at_k(ranked_results: List[str], relevant: Set[str], k: int) -> float:
    """
    Precision@k: (# relevant in top k) / k
    """
    k = min(k, len(ranked_results))
    if k == 0:
        return 0.0
    topk = ranked_results[:k]
    num_relevant = sum(1 for doc_id in topk if doc_id in relevant)
    return num_relevant / k

def calculate_ndcg_at_k(ranked_results: List[str], relevant: Set[str], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at k
    """
    topk = ranked_results[:k]
    dcg = sum((1 if doc_id in relevant else 0) / np.log2(i + 2) 
              for i, doc_id in enumerate(topk))
    
    # Ideal DCG (all relevant docs at top)
    ideal_dcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0