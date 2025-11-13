# src/query_pipeline.py
"""
End-to-end query pipeline: Retrieve -> Generate
"""
from typing import Dict, List
from src.retriever import query_index, reciprocal_rank_fusion
from src.rag_generator import generate_answer

def query_with_rag(query: str, model_name: str = "all-mpnet-base-v2", 
                   use_generation: bool = True) -> Dict:
    """
    Full RAG pipeline.
    
    Steps:
    1. Retrieve top-k from docs index
    2. Retrieve top-k from code index
    3. Fuse results (RRF)
    4. [Optional] Generate answer using Groq
    """
    
    # Step 1: Retrieve from both indexes
    docs_results = query_index(query, top_k=10, model_name=model_name, index_type='docs')
    code_results = query_index(query, top_k=10, model_name=model_name, index_type='code')
    
    # Step 2: Fuse results
    # Pass the full dicts to RRF
    fused_chunks = reciprocal_rank_fusion([docs_results, code_results])
    
    # Get top 5 fused chunks
    top_chunks = fused_chunks[:5]
    
    result = {
        'query': query,
        'model': model_name,
        'retrieved_chunks': top_chunks,
        'num_docs': len([c for c in top_chunks if c['source_type'] == 'docs']),
        'num_code': len([c for c in top_chunks if c['source_type'] == 'code'])
    }
    
    # Step 3: Generate answer (optional)
    if use_generation:
        answer_data = generate_answer(query, top_chunks)
        result['generated_answer'] = answer_data['answer']
        result['citations'] = answer_data['citations']
        result['sources_used'] = answer_data['sources_used']
    
    return result