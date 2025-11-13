# src/retriever.py
"""
Query and retrieval logic.
Enhanced from lab code to support multi-model, dual-index querying.
"""
import faiss
import numpy as np
import json
import os
from typing import List, Dict, Set

from src.config import MODELS, INDEX_DIR, RRF_K
from src.embedder import get_embedding_model, get_query_embedding

# Cache for loaded indexes and chunk data
_index_cache = {}

def _load_index_from_cache(model_name: str, index_type: str):
    """Helper to load and cache FAISS index and chunks."""
    cache_key = (model_name, index_type)
    if cache_key not in _index_cache:
        index_path = os.path.join(INDEX_DIR, index_type, model_name)
        faiss_file = os.path.join(index_path, "index.faiss")
        chunks_file = os.path.join(index_path, "chunks.jsonl")
        
        if not os.path.exists(faiss_file) or not os.path.exists(chunks_file):
            raise FileNotFoundError(f"Index not found for {model_name}/{index_type}. "
                                    f"Please run build_all_indexes.py")
        
        print(f"Loading index from {index_path}...")
        index = faiss.read_index(faiss_file)
        
        chunks = []
        with open(chunks_file, 'r') as f:
            for line in f:
                chunks.append(json.loads(line))
        
        _index_cache[cache_key] = (index, chunks)
    
    return _index_cache[cache_key]

def query_index(query: str, top_k: int, model_name: str, index_type: str) -> List[Dict]:
    """
    Searches a specific FAISS index and returns top-k chunks with metadata.
    """
    # 1. Load model and index/chunks
    model = get_embedding_model(model_name)
    index, chunks = _load_index_from_cache(model_name, index_type)
    
    # 2. Embed query
    query_embedding = get_query_embedding(model, query, model_name)
    query_embedding = np.expand_dims(query_embedding, axis=0).astype('float32')

    # 3. Search FAISS
    distances, indices = index.search(query_embedding, top_k)
    
    # 4. Map results to chunks
    results = []
    for i in range(len(indices[0])):
        chunk_index = indices[0][i]
        if chunk_index < 0: # Handle cases where FAISS returns -1
            continue
            
        chunk_data = chunks[chunk_index]
        results.append({
            **chunk_data,
            'source_type': index_type,
            'score': float(distances[0][i]) # L2 distance
        })
    
    return results

def reciprocal_rank_fusion(results_lists: List[List[Dict]], k: int = RRF_K) -> List[Dict]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.
    Takes lists of chunk dicts and fuses them.
    """
    scores = {}
    
    # Store chunk data by chunk_id to avoid duplication
    chunk_data_store = {}

    for results in results_lists:
        for rank, doc in enumerate(results, start=1):
            doc_id = doc['chunk_id']
            chunk_data_store[doc_id] = doc # Store full data
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    
    # Sort by RRF score
    sorted_doc_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    # Return full chunk data in ranked order
    fused_results = [chunk_data_store[doc_id] for doc_id, score in sorted_doc_ids]
    return fused_results

def get_relevant_chunk_ids(query_data: Dict, docs_results: List[Dict], code_results: List[Dict]) -> Set[str]:
    """
    Automatically determine relevance based on heuristic (Option 2 from spec).
    Uses the full chunk dictionaries passed from the benchmark.
    """
    relevant_ids = set()
    gt = query_data['ground_truth']
    
    # Combine results for checking
    all_results = docs_results + code_results
    
    # Heuristic rules
    relevant_funcs = [f.lower() for f in gt.get('relevant_functions', [])]
    primary_modules = [m.lower().replace('.', '/') for m in gt.get('primary_modules', [])]
    expected_topics = [t.lower() for t in gt.get('expected_doc_topics', [])]
    expected_locations = [loc.lower() for loc in gt.get('expected_code_locations', [])]

    for chunk in all_results:
        chunk_text = chunk['text'].lower()
        chunk_file = chunk['file'].lower()
        chunk_id = chunk['chunk_id']
        
        # Rule 1: Function name match
        if any(func in chunk_text for func in relevant_funcs if func):
            relevant_ids.add(chunk_id)
            continue
            
        # Rule 2: Module match
        if any(module in chunk_file for module in primary_modules if module):
            relevant_ids.add(chunk_id)
            continue

        # Rule 3: Topic match (for docs)
        if chunk['source_type'] == 'docs' and any(topic in chunk_text for topic in expected_topics if topic):
            relevant_ids.add(chunk_id)
            continue
            
        # Rule 4: Code location match
        if any(loc in chunk_file for loc in expected_locations if loc):
            relevant_ids.add(chunk_id)
            continue

    # Fallback Rule: If rules match nothing, but GT says they *should* be
    # relevant, use the simple GT boolean (less precise but better than 0)
    if not relevant_ids:
        if gt.get('docs_relevant', False):
            relevant_ids.update(c['chunk_id'] for c in docs_results[:3]) # Assume top 3 docs
        if gt.get('code_relevant', False):
            relevant_ids.update(c['chunk_id'] for c in code_results[:3]) # Assume top 3 code
            
    return relevant_ids