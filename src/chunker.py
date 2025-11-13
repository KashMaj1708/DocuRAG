# src/chunker.py
"""
Text chunking utilities.
Refactored from lab code.
"""
from typing import List, Dict

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Splits text into overlapping chunks.
    """
    if not text:
        return []
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def chunk_files(files: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    """
    Applies chunking to a list of loaded file dicts.
    Returns chunks with metadata.
    """
    all_chunks = []
    for doc_idx, file_data in enumerate(files):
        text_chunks = chunk_text(file_data['text'], chunk_size, overlap)
        
        for chunk_idx, text in enumerate(text_chunks):
            all_chunks.append({
                'chunk_id': f"{doc_idx}_{chunk_idx}",
                'file': file_data['file'],
                'text': text
            })
    return all_chunks