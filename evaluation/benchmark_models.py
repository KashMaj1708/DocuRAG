# evaluation/benchmark_models.py
"""
Benchmark all 5 models on 500 test queries.
"""

import json
import numpy as np
from typing import Dict, List, Set
from tqdm import tqdm
import os

# Import from our modules
from src.config import MODELS, EVAL_K_VALUES
from src.retriever import query_index, reciprocal_rank_fusion, get_relevant_chunk_ids
from evaluation.metrics import (
    calculate_mrr, calculate_recall_at_k, 
    calculate_precision_at_k, calculate_ndcg_at_k
)

def benchmark_model(model_name: str, test_queries: List[Dict]) -> Dict:
    """
    Benchmark a single model on all test queries.
    """
    
    all_metrics = {
        'mrr': [],
        'recall': {k: [] for k in EVAL_K_VALUES},
        'precision': {k: [] for k in EVAL_K_VALUES},
        'ndcg': {k: [] for k in EVAL_K_VALUES}
    }
    
    for query_data in tqdm(test_queries, desc=f"Evaluating {model_name}"):
        query_text = query_data['query']
        
        # 1. Retrieve from both indexes
        docs_results = query_index(query_text, top_k=10, model_name=model_name, index_type='docs')
        code_results = query_index(query_text, top_k=10, model_name=model_name, index_type='code')
        
        # 2. Fuse results (RRF)
        fused_results_dicts = reciprocal_rank_fusion([docs_results, code_results])
        fused_results_ids = [r['chunk_id'] for r in fused_results_dicts]
        
        # 3. Determine relevant doc IDs based on heuristic
        relevant_ids = get_relevant_chunk_ids(query_data, docs_results, code_results)
        
        if not relevant_ids:
            # If no relevant chunks ID'd by heuristic, all scores are 0
            all_metrics['mrr'].append(0.0)
            for k in EVAL_K_VALUES:
                all_metrics['recall'][k].append(0.0)
                all_metrics['precision'][k].append(0.0)
                all_metrics['ndcg'][k].append(0.0)
            continue
            
        # 4. Calculate metrics
        all_metrics['mrr'].append(calculate_mrr(fused_results_ids, relevant_ids))
        
        for k in EVAL_K_VALUES:
            all_metrics['recall'][k].append(calculate_recall_at_k(fused_results_ids, relevant_ids, k))
            all_metrics['precision'][k].append(calculate_precision_at_k(fused_results_ids, relevant_ids, k))
            all_metrics['ndcg'][k].append(calculate_ndcg_at_k(fused_results_ids, relevant_ids, k))
    
    # Aggregate results
    final_metrics = {
        'mrr': np.mean(all_metrics['mrr']),
        'recall@5': np.mean(all_metrics['recall'][5]),
        'recall@10': np.mean(all_metrics['recall'][10]),
        'precision@1': np.mean(all_metrics['precision'][1]),
        'precision@3': np.mean(all_metrics['precision'][3]),
        'precision@5': np.mean(all_metrics['precision'][5]),
        'ndcg@5': np.mean(all_metrics['ndcg'][5])
    }
    
    return final_metrics

def benchmark_all_models():
    """
    Run benchmark on all 5 models and save results.
    """
    
    # Load test queries
    query_file = 'evaluation/test_queries.jsonl'
    if not os.path.exists(query_file):
        print(f"Error: {query_file} not found.")
        print("Please generate your 500 test queries and save them there.")
        return
        
    with open(query_file, 'r') as f:
        test_queries = [json.loads(line) for line in f]
    
    print(f"Loaded {len(test_queries)} test queries")
    
    results = {}
    for model_name in MODELS.keys():
        print(f"\nBenchmarking {model_name}...")
        try:
            results[model_name] = benchmark_model(model_name, test_queries)
        except FileNotFoundError as e:
            print(f"Skipping {model_name}: {e}")
            continue
    
    # Save results
    results_file = 'evaluation/results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nBenchmark results saved to {results_file}")
    
    # Print comparison table
    print("\n" + "="*80)
    print("BENCHMARK RESULTS")
    print("="*80)
    print(f"{'Model':<25} {'MRR':<8} {'R@5':<8} {'R@10':<8} {'P@1':<8} {'P@3':<8} {'P@5':<8} {'NDCG@5':<8}")
    print("-"*80)
    
    for model_name, metrics in results.items():
        print(f"{model_name:<25} "
              f"{metrics['mrr']:<8.3f} "
              f"{metrics['recall@5']:<8.3f} "
              f"{metrics['recall@10']:<8.3f} "
              f"{metrics['precision@1']:<8.3f} "
              f"{metrics['precision@3']:<8.3f} "
              f"{metrics['precision@5']:<8.3f} "
              f"{metrics['ndcg@5']:<8.3f}")
    
    print("="*80)
    
    # Identify winner
    if results:
        winner = max(results.items(), key=lambda x: x[1]['mrr'])
        print(f"\n🏆 WINNER: {winner[0]} (MRR: {winner[1]['mrr']:.3f})")
    else:
        print("\nNo models were benchmarked.")

if __name__ == "__main__":
    benchmark_all_models()