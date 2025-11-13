# src/config.py
"""
Shared configuration for the DocuRAG project.
"""

# The 5 embedding models specified
MODELS = {
    'all-MiniLM-L6-v2': {
        'id': 'sentence-transformers/all-MiniLM-L6-v2',
        'dim': 384
    },
    'all-mpnet-base-v2': {
        'id': 'sentence-transformers/all-mpnet-base-v2',
        'dim': 768
    },
    'bge-small-en-v1.5': {
        'id': 'BAAI/bge-small-en-v1.5',
        'dim': 384
    },
    'bge-base-en-v1.5': {
        'id': 'BAAI/bge-base-en-v1.5',
        'dim': 768
    },
    'gte-base': {
        'id': 'thenlper/gte-base',
        'dim': 768
    }
}

# Data and index paths
DATA_DIR = "data/scipy-main"
INDEX_DIR = "indexes"

# Chunking parameters from spec
DOCS_CHUNK_SIZE = 1000
CODE_CHUNK_SIZE = 250
CHUNK_OVERLAP = 100 # A reasonable overlap

# Evaluation K-values
EVAL_K_VALUES = [1, 3, 5, 10]
RRF_K = 60 # Standard RRF constant