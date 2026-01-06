"""
Process species data and generate embeddings for ChromaDB.
"""
import os
import sys
import sqlite3
from pathlib import Path
from typing import List, Dict
import chromadb
from tqdm import tqdm
from dotenv import load_dotenv

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))
from src.embeddings import EmbeddingGenerator


def fetch_species_from_db(db_path: str = "database/forest_species.db") -> List[Dict]:
    """Fetch all species from SQLite database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM species')
    species = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    return species


def process_and_embed_species(
    species_list: List[Dict],
    embedding_generator: EmbeddingGenerator,
    chroma_client: chromadb.PersistentClient,
    batch_size: int = 50
):
    """Process species data and add to ChromaDB."""
    
    text_collection = chroma_client.get_collection("species_text")
    image_collection = chroma_client.get_collection("species_images")
    
    print(f"Processing {len(species_list)} species...")
    
    # Process in batches for text embeddings (API efficiency)
    for i in tqdm(range(0, len(species_list), batch_size), desc="Processing batches"):
        batch = species_list[i:i + batch_size]
        
        # Prepare batch data
        texts = []
        metadatas = []
        ids = []
        
        for species in batch:
            # Generate combined text
            combined_text = embedding_generator.generate_combined_text(species)
            
            if combined_text:
                texts.append(combined_text)
                metadatas.append({
                    'species_id': str(species['id']),
                    'scientific_name': species['scientific_name'] or '',
                    'common_name': species['common_name'] or '',
                    'kingdom': species['kingdom'] or '',
                    'family': species['family'] or '',
                    'has_image': 'true' if species.get('image_path') else 'false'
                })
                ids.append(f"species_{species['id']}")
        
        # Generate embeddings for batch
        if texts:
            embeddings = embedding_generator.generate_text_embeddings_batch(texts)
            
            # Filter out None embeddings
            valid_data = [
                (emb, meta, id_)
                for emb, meta, id_ in zip(embeddings, metadatas, ids)
                if emb is not None
            ]
            
            if valid_data:
                valid_embeddings, valid_metadatas, valid_ids = zip(*valid_data)
                
                try:
                    text_collection.add(
                        embeddings=list(valid_embeddings),
                        metadatas=list(valid_metadatas),
                        ids=list(valid_ids)
                    )
                except Exception as e:
                    print(f"Error adding batch to text collection: {e}")
    
    print("Text embeddings complete!")
    
    # Process images separately (one at a time due to CLIP processing)
    species_with_images = [s for s in species_list if s.get('image_path')]
    print(f"\nProcessing {len(species_with_images)} images...")
    
    for species in tqdm(species_with_images, desc="Processing images"):
        image_path = species['image_path']
        
        if not image_path or not os.path.exists(image_path):
            continue
        
        # Generate image embedding
        image_embedding = embedding_generator.generate_image_embedding(image_path)
        
        if image_embedding is not None:
            try:
                image_collection.add(
                    embeddings=[image_embedding],
                    metadatas=[{
                        'species_id': str(species['id']),
                        'scientific_name': species['scientific_name'] or '',
                        'common_name': species['common_name'] or '',
                        'kingdom': species['kingdom'] or '',
                        'image_path': image_path
                    }],
                    ids=[f"image_{species['id']}"]
                )
            except Exception as e:
                print(f"Error adding image for {species['scientific_name']}: {e}")
    
    print("Image embeddings complete!")


def verify_embeddings(chroma_client: chromadb.PersistentClient, embedding_generator: EmbeddingGenerator):
    """Verify embeddings were added successfully."""
    text_collection = chroma_client.get_collection("species_text")
    image_collection = chroma_client.get_collection("species_images")
    
    text_count = text_collection.count()
    image_count = image_collection.count()
    
    print("\nEmbedding Statistics:")
    print("-" * 40)
    print(f"Text embeddings: {text_count}")
    print(f"Image embeddings: {image_count}")
    
    # Test query with proper embedding
    if text_count > 0:
        test_query = "oak tree"
        test_embedding = embedding_generator.generate_text_embedding(test_query)
        
        if test_embedding:
            results = text_collection.query(
                query_embeddings=[test_embedding],
                n_results=3
            )
            print(f"\nSample query for '{test_query}':")
            for i, metadata in enumerate(results['metadatas'][0]):
                print(f"  {i+1}. {metadata.get('scientific_name')} ({metadata.get('common_name')})")
        else:
            print("\nCould not generate test query embedding")


if __name__ == "__main__":
    load_dotenv()
    
    print("Loading embedding generator...")
    embedding_generator = EmbeddingGenerator(
        openai_api_key=os.getenv('OPENAI_API_KEY')
    )
    
    print("Connecting to databases...")
    chroma_client = chromadb.PersistentClient(path="database/chroma_db")
    
    print("Fetching species data...")
    species_list = fetch_species_from_db()
    print(f"Found {len(species_list)} species in database")
    
    # Process and embed
    process_and_embed_species(species_list, embedding_generator, chroma_client)
    
    # Verify
    verify_embeddings(chroma_client, embedding_generator)
    
    print("\nEmbedding process complete!")