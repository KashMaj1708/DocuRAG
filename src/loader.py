# src/loader.py
"""
File loading utilities.
Refactored from lab code.
"""
import os
from typing import Set, List, Dict

def load_code_files(base_dir: str, exts: Set[str] = {".cpp", ".h", ".c", ".f90", ".py"}) -> List[Dict]:
    """
    Loads code/doc files from directory with specified extensions.
    Returns a list of dicts: {'file': path, 'text': content}
    """
    loaded_files = []
    for root, _, files in os.walk(base_dir):
        for file in files:
            if any(file.endswith(ext) for ext in exts):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        loaded_files.append({
                            'file': file_path,
                            'text': f.read()
                        })
                except Exception as e:
                    print(f"Warning: Could not read {file_path}: {e}")
    return loaded_files

def load_doc_files(base_dir: str, exts: Set[str] = {".md", ".rst", ".txt"}) -> List[Dict]:
    """
    Loads documentation files from directory.
    (Assuming docs are in markdown/rst, adjust as needed)
    """
    # For SciPy, docs are often in specific 'doc/' subdirs
    doc_dir = os.path.join(base_dir, 'doc')
    if not os.path.exists(doc_dir):
        print(f"Warning: Could not find 'doc' directory in {base_dir}")
        # Fallback to searching all
        return load_code_files(base_dir, exts)
        
    return load_code_files(doc_dir, exts)