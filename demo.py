# demo.py
"""
Interactive demo of DocuRAG system.
"""

import argparse
import json
from src.query_pipeline import query_with_rag
from src.config import MODELS
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()

def demo_query(query: str, model: str, 
               use_generation: bool, show_chunks: bool):
    """
    Run a demo query and display results nicely.
    """
    
    console.print(f"\n[bold blue]Query:[/bold blue] {query}")
    console.print(f"[dim]Using model: {model}[/dim]\n")
    
    # Execute query
    try:
        with console.status("[bold green]Searching SciPy documentation..."):
            result = query_with_rag(query, model_name=model, use_generation=use_generation)
    except FileNotFoundError as e:
        console.print(f"[bold red]Error:[/bold red] Index not found for model '{model}'.")
        console.print(f"[dim]{e}[/dim]")
        console.print("Please run [bold]python build_all_indexes.py[/bold] first.")
        return
    except Exception as e:
        console.print(f"[bold red]An unexpected error occurred:[/bold red] {e}")
        return

    # Display retrieved chunks
    if show_chunks:
        console.print("\n[bold yellow]📚 Retrieved Chunks (Top 5 Fused):[/bold yellow]")
        if not result['retrieved_chunks']:
            console.print("[dim]No chunks retrieved.[/dim]")
            
        for i, chunk in enumerate(result['retrieved_chunks'], start=1):
            source_type = chunk.get('source_type', 'unknown')
            file_path = chunk.get('file', 'unknown')
            text_preview = chunk.get('text', '')[:250] + "..."
            
            color = "cyan" if source_type == 'docs' else "magenta"
            
            console.print(Panel(
                f"[{color}]Source:[/ {color}] {file_path}\n"
                f"[{color}]Type:[/ {color}] {source_type.upper()}\n\n"
                f"[dim]{text_preview}[/dim]",
                title=f"Result {i} (ID: {chunk.get('chunk_id')})",
                border_style="yellow",
                width=100
            ))
    
    # Display generated answer
    if use_generation:
        console.print("\n[bold green]✨ Generated Answer:[/bold green]")
        answer_md = Markdown(result.get('generated_answer', 'No answer generated.'))
        console.print(Panel(answer_md, border_style="green", padding=(1, 2), width=100))
        
        console.print(f"\n[dim]Sources used: {result.get('sources_used', 0)}/5[/dim]")
        console.print(f"[dim]Citations: {result.get('citations', [])}[/dim]")
    else:
        console.print("\n[bold]Top 5 Fused Results (Retrieval Only):[/bold]")
        if not result['retrieved_chunks']:
            console.print("[dim]No chunks retrieved.[/dim]")
            
        for i, chunk in enumerate(result['retrieved_chunks'], start=1):
            color = "cyan" if chunk.get('source_type') == 'docs' else "magenta"
            console.print(f"{i}. [[{color}]{chunk.get('source_type', 'N/A').upper()}[/{color}]] {chunk.get('file', 'N/A')}")

def main():
    parser = argparse.ArgumentParser(description="DocuRAG Demo")
    parser.add_argument("query", type=str, help="Your question about SciPy")
    parser.add_argument("--model", type=str, default="all-mpnet-base-v2",
                       choices=MODELS.keys(),
                       help="Embedding model to use")
    parser.add_argument("--no-generation", action="store_true",
                       help="Skip LLM generation, just show retrieval")
    parser.add_argument("--show-chunks", action="store_true",
                       help="Display full retrieved chunk text")
    
    args = parser.parse_args()
    
    demo_query(
        query=args.query,
        model=args.model,
        use_generation=not args.no_generation,
        show_chunks=args.show_chunks
    )

if __name__ == "__main__":
    main()