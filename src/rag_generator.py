# src/rag_generator.py
"""
RAG answer generation using Groq's LLM API.
"""

from groq import Groq
import os
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv() # Load GROQ_API_KEY from .env file

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def generate_answer(query: str, retrieved_chunks: List[Dict], model: str = "llama3-70b-8192") -> Dict:
    """
    Generate answer using Groq LLM with retrieved context.
    
    Args:
        query: User's question
        retrieved_chunks: Top-k chunks from retrieval (list of dicts with 'text', 'file', 'chunk_id')
        model: Groq model ID
    
    Returns:
        Dict with:
            - answer: Generated answer text
            - citations: List of chunk IDs used
    """
    
    if not client.api_key:
        return {
            'answer': "Error: GROQ_API_KEY not set. Please set it in your .env file.",
            'citations': [],
            'model': model,
            'sources_used': 0
        }

    # Format context from retrieved chunks
    context_parts = []
    # Use top 5 chunks for context
    top_chunks = retrieved_chunks[:5] 
    
    for i, chunk in enumerate(top_chunks, start=1):
        source = chunk.get('file', 'Unknown')
        source_type = chunk.get('source_type', 'doc')
        text = chunk['text']
        context_parts.append(f"[Source {i}] ({source_type.upper()}: {source}):\n{text}\n")
    
    context = "\n".join(context_parts)
    
    # Construct prompt
    system_prompt = """You are a helpful assistant for SciPy documentation. 
Answer questions using ONLY the provided source material. 
If the sources don't contain enough information, say so clearly.
Always cite which sources you used (e.g., "According to Source 1...").
Keep answers concise and technical."""

    user_prompt = f"""Question: {query}

Context from SciPy documentation and code:
{context}

Please provide a clear, accurate answer based on the above sources. Cite your sources using [Source N] notation."""

    # Call Groq API
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model=model,
            temperature=0.3,  # Low temperature for factual answers
            max_tokens=500,
        )
        
        answer = chat_completion.choices[0].message.content
        
        # Extract which sources were cited
        citations = []
        for i in range(1, len(top_chunks) + 1):
            if f"[Source {i}]" in answer or f"Source {i}" in answer:
                citations.append(top_chunks[i-1]['chunk_id'])
        
        return {
            'answer': answer,
            'citations': citations,
            'model': model,
            'sources_used': len(citations)
        }
        
    except Exception as e:
        print(f"Groq API Error: {e}")
        return {
            'answer': f"Error generating answer: {str(e)}",
            'citations': [],
            'model': model,
            'sources_used': 0
        }