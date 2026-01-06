"""
Build knowledge graph from species data.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))
from src.knowledge_graph import SpeciesKnowledgeGraph


def main():
    print("Building Knowledge Graph...")
    print("=" * 60)
    
    # Initialize knowledge graph
    kg = SpeciesKnowledgeGraph(db_path="database/forest_species.db")
    
    # Build the graph
    kg.build_taxonomy_graph()
    
    # Get statistics
    stats = kg.get_statistics()
    print("\nKnowledge Graph Statistics:")
    print("-" * 40)
    for key, value in stats.items():
        print(f"  {key.replace('_', ' ').title()}: {value}")
    
    # Save the graph
    kg.save_graph()
    
    # Test some queries
    print("\n" + "=" * 60)
    print("Testing Knowledge Graph Queries...")
    print("=" * 60)
    
    # Get a sample species
    import sqlite3
    conn = sqlite3.connect("database/forest_species.db")
    cursor = conn.cursor()
    cursor.execute("SELECT scientific_name FROM species LIMIT 1")
    sample_species = cursor.fetchone()
    conn.close()
    
    if sample_species:
        scientific_name = sample_species[0]
        print(f"\nSample Species: {scientific_name}")
        
        # Get taxonomy path
        path = kg.get_taxonomy_path(scientific_name)
        print("\nTaxonomic Path:")
        for node, node_type in path:
            print(f"  {node_type.upper()}: {node}")
        
        # Find related species
        related = kg.find_species_in_same_family(scientific_name, limit=5)
        print(f"\nRelated Species (same family):")
        for species in related[:5]:
            print(f"  - {species['scientific_name']} ({species.get('common_name', 'N/A')})")
    
    print("\n" + "=" * 60)
    print("Knowledge Graph build complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()