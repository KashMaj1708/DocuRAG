# src/indexer.py
"""
FAISS index building utilities.
Refactored from lab code.
"""
import faiss
import numpy as np
import json
import os
from typing import List, Dict

def build_faiss_index(embeddings: np.ndarray, dim: int) -> faiss.Index:
    """
    Creates FAISS index from chunk embeddings.
    """
    if embeddings.shape[1] != dim:
        raise ValueError(f"Embeddings dim ({embeddings.shape[1]}) != model dim ({dim})")
        
    # Using IndexFlatL2 for exact, accurate search (good for <1M vectors)
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype('float32'))
    return index

def save_index(index: faiss.Index, chunks: List[Dict], save_dir: str):
    """
    Saves the FAISS index and the chunk metadata.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save FAISS index
    faiss.write_index(index, os.path.join(save_dir, "index.faiss"))
    
    # Save chunks metadata
    with open(os.path.join(save_dir, "chunks.jsonl"), 'w') as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + '\n')