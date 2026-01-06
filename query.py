"""
Main query interface for the Forest RAG System.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent))
from src.rag_system import ForestRAGSystem


def display_results(results: dict, show_images: bool = True):
    """Display query results in a formatted way."""
    print("\n" + "=" * 80)
    print("QUERY RESULTS")
    print("=" * 80)
    
    print(f"\nQuery: {results['query']}")
    print(f"\nAnswer:\n{results['answer']}")
    
    print("\n" + "-" * 80)
    print(f"DETAILED RESULTS ({len(results['final_results'])} species)")
    print("-" * 80)
    
    for i, species in enumerate(results['final_results'], 1):
        print(f"\n{i}. {species['scientific_name']}")
        
        if species.get('common_name'):
            print(f"   Common Name: {species['common_name']}")
        
        print(f"   Kingdom: {species.get('kingdom', 'Unknown')}")
        
        if species.get('family'):
            print(f"   Family: {species['family']}")
        
        if species.get('genus'):
            print(f"   Genus: {species['genus']}")
        
        if species.get('conservation_status'):
            print(f"   Conservation Status: {species['conservation_status']}")
        
        # Show search metadata
        search_type = species.get('search_type', 'unknown')
        print(f"   Source: {search_type}")
        
        if species.get('rerank_score'):
            print(f"   Relevance Score: {species['rerank_score']:.3f}")
        
        if species.get('kg_relation'):
            print(f"   KG Relationship: {species['kg_relation']} (via {species.get('kg_source')})")
        
        # Description
        if species.get('description'):
            print(f"\n   Description: {species['description'][:300]}...")
        elif species.get('wikipedia_summary'):
            print(f"\n   Summary: {species['wikipedia_summary'][:300]}...")
        
        # Image path
        if species.get('image_path'):
            print(f"   Image: {species['image_path']}")
            if show_images and os.path.exists(species['image_path']):
                try:
                    img = Image.open(species['image_path'])
                    print(f"   Image Size: {img.size}")
                except Exception as e:
                    print(f"   (Could not load image: {e})")
    
    print("\n" + "=" * 80)


def interactive_mode(rag_system: ForestRAGSystem):
    """Run in interactive query mode."""
    print("\n" + "=" * 80)
    print("FOREST RAG SYSTEM - INTERACTIVE MODE")
    print("=" * 80)
    print("\nCommands:")
    print("  - Type your query to search")
    print("  - 'image: <path>' to add an image to your query")
    print("  - 'info: <scientific_name>' to get detailed species info")
    print("  - 'stats' to show system statistics")
    print("  - 'quit' or 'exit' to quit")
    print("\n" + "=" * 80)
    
    while True:
        try:
            user_input = input("\n🌲 Query: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if user_input.lower() == 'stats':
                stats = rag_system.kg.get_statistics()
                print("\nSystem Statistics:")
                print("-" * 40)
                for key, value in stats.items():
                    print(f"  {key.replace('_', ' ').title()}: {value}")
                continue
            
            if user_input.lower().startswith('info:'):
                scientific_name = user_input[5:].strip()
                species_info = rag_system.get_species_info(scientific_name)
                
                if species_info:
                    print(f"\nDetailed Information: {scientific_name}")
                    print("-" * 40)
                    for key, value in species_info.items():
                        if key not in ['id', 'created_at'] and value:
                            print(f"{key}: {value}")
                else:
                    print(f"Species '{scientific_name}' not found.")
                continue
            
            # Check for image query
            image_path = None
            if user_input.lower().startswith('image:'):
                parts = user_input.split('image:', 1)
                if len(parts) > 1:
                    image_path = parts[1].strip()
                    user_input = input("Query text: ").strip()
            
            # Perform query
            print("\nSearching...")
            results = rag_system.query(
                query_text=user_input,
                query_image_path=image_path,
                use_kg=True,
                top_k=5,
                rerank=True
            )
            
            display_results(results, show_images=False)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Forest RAG System Query Interface")
    parser.add_argument('query', nargs='*', help='Query text')
    parser.add_argument('--image', '-i', help='Path to query image')
    parser.add_argument('--top-k', '-k', type=int, default=5, help='Number of results')
    parser.add_argument('--no-kg', action='store_true', help='Disable knowledge graph')
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranking')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    
    args = parser.parse_args()
    
    # Load environment variables
    load_dotenv()
    api_key = os.getenv('OPENAI_API_KEY')
    
    if not api_key:
        print("Error: OPENAI_API_KEY not found in .env file")
        sys.exit(1)
    
    # Initialize RAG system
    print("Initializing Forest RAG System...")
    rag_system = ForestRAGSystem(openai_api_key=api_key)
    
    # Interactive mode
    if args.interactive or not args.query:
        interactive_mode(rag_system)
        return
    
    # Single query mode
    query_text = ' '.join(args.query)
    
    print(f"\nProcessing query: {query_text}")
    if args.image:
        print(f"With image: {args.image}")
    
    results = rag_system.query(
        query_text=query_text,
        query_image_path=args.image,
        use_kg=not args.no_kg,
        top_k=args.top_k,
        rerank=not args.no_rerank
    )
    
    display_results(results)


if __name__ == "__main__":
    main()