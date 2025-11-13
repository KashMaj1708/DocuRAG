# build_all_indexes.py
"""
Build FAISS indexes for all 5 models on both docs and code.

This script implements Phase 1 and follows the refactored
src/ module structure.
"""

import os
import numpy as np
from tqdm import tqdm

# Import our new modules
from src.config import MODELS, DATA_DIR, INDEX_DIR, DOCS_CHUNK_SIZE, CODE_CHUNK_SIZE, CHUNK_OVERLAP
from src.loader import load_doc_files, load_code_files
from src.chunker import chunk_files
from src.embedder import get_embedding_model, embed_texts
from src.indexer import build_faiss_index, save_index

def process_and_build(model_name: str, model_id: str, model_dim: int, 
                      index_type: str, chunk_size: int):
    """
    Helper function to run the full indexing pipeline for one model/type.
    """
    print(f"\nProcessing {index_type} for {model_name}...")
    
    # 1. Load files
    if index_type == 'docs':
        files = load_doc_files(DATA_DIR)
    else:
        files = load_code_files(DATA_DIR)
    
    if not files:
        print(f"Warning: No {index_type} files found in {DATA_DIR}. Skipping.")
        return

    print(f"Loaded {len(files)} {index_type} files.")
    
    # 2. Chunk files
    chunks = chunk_files(files, chunk_size, CHUNK_OVERLAP)
    if not chunks:
        print(f"Warning: No chunks created for {index_type}. Skipping.")
        return
        
    print(f"Created {len(chunks)} chunks.")
    chunk_texts = [c['text'] for c in chunks]
    
    # 3. Load model
    model = get_embedding_model(model_name)
    
    # 4. Embed all chunks
    print("Embedding chunks (this may take a while)...")
    embeddings = embed_texts(model, chunk_texts, model_name)
    
    # 5. Build FAISS index
    print("Building FAISS index...")
    index = build_faiss_index(embeddings, model_dim)
    
    # 6. Save index + metadata
    save_dir = os.path.join(INDEX_DIR, index_type, model_name)
    save_index(index, chunks, save_dir)
    print(f"Successfully saved index to {save_dir}")

def build_indexes_for_all_models():
    """
    For each model:
      1. Load model
      2. Process docs (1000 char chunks)
      3. Embed all chunks
      4. Build FAISS index
      5. Save index + metadata
      6. Repeat for code (250 char chunks)
    """
    
    for model_name, model_info in MODELS.items():
        print(f"\n{'='*60}")
        print(f"Processing model: {model_name}")
        print(f"{'='*60}")
        
        model_id = model_info['id']
        model_dim = model_info['dim']
        
        # Process docs
        process_and_build(model_name, model_id, model_dim, 
                          index_type='docs', chunk_size=DOCS_CHUNK_SIZE)
        
        # Process code
        process_and_build(model_name, model_id, model_dim, 
                          index_type='code', chunk_size=CODE_CHUNK_SIZE)
        
    print("\nAll indexes built successfully!")

if __name__ == "__main__":
    build_indexes_for_all_models()