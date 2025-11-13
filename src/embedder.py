# src/embedder.py
"""
Embedding generation utilities.
Refactored from lab code.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from tqdm import tqdm

# Cache for loaded models
_model_cache = {}

def get_embedding_model(model_name: str) -> SentenceTransformer:
    """
    Loads and caches a sentence-transformer model.
    """
    if model_name not in _model_cache:
        from src.config import MODELS
        if model_name not in MODELS:
            raise ValueError(f"Unknown model name: {model_name}")
        
        print(f"Loading embedding model: {model_name}...")
        _model_cache[model_name] = SentenceTransformer(MODELS[model_name]['id'])
    return _model_cache[model_name]

def embed_texts(model: SentenceTransformer, texts: List[str], model_name_for_prefix: str) -> np.ndarray:
    """
    Generates embeddings using sentence-transformers model.
    Handles BGE prefixing if needed.
    """
    # BGE models require a prefix for retrieval queries, 
    # but not for indexing. We add a *blank* prefix for
    # indexing passages, as recommended by BAAI.
    # For *query* embedding, see retriever.py
    
    # We will just embed directly for indexing.
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=True, batch_size=32)

def get_query_embedding(model: SentenceTransformer, query: str, model_name: str) -> np.ndarray:
    """
    Generates a single embedding for a query, adding BGE prefix if needed.
    """
    instruction = ""
    if 'bge' in model_name:
        # BGE models use a specific instruction for retrieval queries
        instruction = "Represent this question for searching relevant passages: "
        
    return model.encode(instruction + query, convert_to_numpy=True)