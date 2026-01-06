"""
Setup SQLite and ChromaDB databases for the RAG system.
"""
import sqlite3
import json
from pathlib import Path
from typing import List, Dict
import chromadb
from chromadb.config import Settings


def setup_sqlite_database(db_path: str = "database/forest_species.db"):
    """Create SQLite database with proper schema."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Species table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS species (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scientific_name TEXT NOT NULL,
            common_name TEXT,
            kingdom TEXT NOT NULL,
            family TEXT,
            genus TEXT,
            species TEXT,
            gbif_id INTEGER,
            inaturalist_id INTEGER,
            region TEXT,
            conservation_status TEXT,
            observations_count INTEGER,
            description TEXT,
            wikipedia_summary TEXT,
            image_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(scientific_name, kingdom)
        )
    ''')
    
    # Taxonomy relationships table (for knowledge graph)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS taxonomy_relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            species_id INTEGER,
            parent_taxon TEXT,
            rank TEXT,
            FOREIGN KEY (species_id) REFERENCES species(id)
        )
    ''')
    
    # Ecological relationships table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS ecological_relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            species1_id INTEGER,
            species2_id INTEGER,
            relationship_type TEXT,
            description TEXT,
            FOREIGN KEY (species1_id) REFERENCES species(id),
            FOREIGN KEY (species2_id) REFERENCES species(id)
        )
    ''')
    
    # Habitat information table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS habitats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            species_id INTEGER,
            habitat_type TEXT,
            climate_zone TEXT,
            soil_type TEXT,
            moisture_level TEXT,
            FOREIGN KEY (species_id) REFERENCES species(id)
        )
    ''')
    
    # Create indexes for better query performance
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_kingdom ON species(kingdom)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_scientific_name ON species(scientific_name)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_family ON species(family)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_genus ON species(genus)')
    
    conn.commit()
    conn.close()
    
    print(f"SQLite database created at {db_path}")


def load_species_data_to_sqlite(
    json_path: str = "data/raw/all_species.json",
    db_path: str = "database/forest_species.db"
):
    """Load species data from JSON into SQLite."""
    
    with open(json_path, 'r', encoding='utf-8') as f:
        species_data = json.load(f)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    print(f"Loading {len(species_data)} species into database...")
    
    loaded = 0
    for species in species_data:
        try:
            cursor.execute('''
                INSERT OR IGNORE INTO species (
                    scientific_name, common_name, kingdom, family, genus, species,
                    gbif_id, inaturalist_id, region, conservation_status,
                    observations_count, description, wikipedia_summary, image_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                species.get('scientific_name'),
                species.get('common_name'),
                species.get('kingdom'),
                species.get('family'),
                species.get('genus'),
                species.get('species'),
                species.get('gbif_id'),
                species.get('inaturalist_id'),
                species.get('region'),
                species.get('conservation_status'),
                species.get('observations_count', 0),
                species.get('description', ''),
                species.get('wikipedia_summary', ''),
                species.get('image_path')
            ))
            loaded += 1
        except Exception as e:
            print(f"Error inserting {species.get('scientific_name')}: {e}")
    
    conn.commit()
    conn.close()
    
    print(f"Loaded {loaded} species into SQLite database")


def setup_chromadb(db_path: str = "database/chroma_db"):
    """Initialize ChromaDB for vector storage."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize ChromaDB client
    client = chromadb.PersistentClient(path=db_path)
    
    # Create collections for different embedding types
    collections = {
        'species_text': 'Text embeddings for species descriptions',
        'species_images': 'Image embeddings for species photos'
    }
    
    for collection_name, description in collections.items():
        try:
            client.get_or_create_collection(
                name=collection_name,
                metadata={"description": description}
            )
            print(f"Created/verified collection: {collection_name}")
        except Exception as e:
            print(f"Error creating collection {collection_name}: {e}")
    
    print(f"ChromaDB initialized at {db_path}")


def verify_database_setup(db_path: str = "database/forest_species.db"):
    """Verify database setup and show statistics."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Count species by kingdom
    cursor.execute('''
        SELECT kingdom, COUNT(*) as count 
        FROM species 
        GROUP BY kingdom
    ''')
    
    print("\nDatabase Statistics:")
    print("-" * 40)
    total = 0
    for kingdom, count in cursor.fetchall():
        print(f"{kingdom}: {count} species")
        total += count
    print(f"Total: {total} species")
    
    # Count species with images
    cursor.execute('SELECT COUNT(*) FROM species WHERE image_path IS NOT NULL')
    with_images = cursor.fetchone()[0]
    print(f"Species with images: {with_images}")
    
    # Count species with descriptions
    cursor.execute('SELECT COUNT(*) FROM species WHERE description IS NOT NULL AND description != ""')
    with_descriptions = cursor.fetchone()[0]
    print(f"Species with descriptions: {with_descriptions}")
    
    conn.close()


if __name__ == "__main__":
    print("Setting up databases...\n")
    
    # Setup SQLite
    setup_sqlite_database()
    
    # Load species data
    load_species_data_to_sqlite()
    
    # Setup ChromaDB
    setup_chromadb()
    
    # Verify setup
    verify_database_setup()
    
    print("\nDatabase setup complete!")