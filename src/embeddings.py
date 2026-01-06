"""
Embedding generation for text and images.
"""
import os
from typing import List, Union, Optional
import numpy as np
from openai import OpenAI
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel


class EmbeddingGenerator:
    def __init__(self, openai_api_key: str):
        """Initialize embedding models."""
        self.openai_client = OpenAI(api_key=openai_api_key)
        
        # Load CLIP for image embeddings
        print("Loading CLIP model for image embeddings...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.eval()
        
        print("Embedding models loaded successfully")
    
    def generate_text_embedding(self, text: str, model: str = "text-embedding-3-small") -> List[float]:
        """Generate embedding for text using OpenAI."""
        if not text or not text.strip():
            return None
        
        try:
            response = self.openai_client.embeddings.create(
                input=text,
                model=model
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error generating text embedding: {e}")
            return None
    
    def generate_text_embeddings_batch(
        self, 
        texts: List[str], 
        model: str = "text-embedding-3-small"
    ) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts."""
        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        
        if not valid_texts:
            return [None] * len(texts)
        
        try:
            response = self.openai_client.embeddings.create(
                input=valid_texts,
                model=model
            )
            
            embeddings = [item.embedding for item in response.data]
            
            # Map back to original list with None for empty texts
            result = []
            embed_idx = 0
            for text in texts:
                if text and text.strip():
                    result.append(embeddings[embed_idx])
                    embed_idx += 1
                else:
                    result.append(None)
            
            return result
            
        except Exception as e:
            print(f"Error generating text embeddings batch: {e}")
            return [None] * len(texts)
    
    def generate_image_embedding(self, image_path: str) -> Optional[np.ndarray]:
        """Generate embedding for image using CLIP."""
        if not image_path or not os.path.exists(image_path):
            return None
        
        try:
            image = Image.open(image_path).convert('RGB')
            
            # Process image
            inputs = self.clip_processor(images=image, return_tensors="pt")
            
            # Generate embedding
            with torch.no_grad():
                image_features = self.clip_model.get_image_features(**inputs)
            
            # Normalize
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.squeeze().cpu().numpy().tolist()
            
        except Exception as e:
            print(f"Error generating image embedding for {image_path}: {e}")
            return None
    
    def generate_combined_text(self, species_data: dict) -> str:
        """Create combined text representation of species for embedding."""
        parts = []
        
        # Basic info
        if species_data.get('scientific_name'):
            parts.append(f"Scientific name: {species_data['scientific_name']}")
        
        if species_data.get('common_name'):
            parts.append(f"Common name: {species_data['common_name']}")
        
        # Taxonomy
        if species_data.get('kingdom'):
            parts.append(f"Kingdom: {species_data['kingdom']}")
        if species_data.get('family'):
            parts.append(f"Family: {species_data['family']}")
        if species_data.get('genus'):
            parts.append(f"Genus: {species_data['genus']}")
        
        # Description
        if species_data.get('description'):
            parts.append(f"Description: {species_data['description']}")
        
        # Wikipedia summary
        if species_data.get('wikipedia_summary'):
            parts.append(f"{species_data['wikipedia_summary']}")
        
        # Conservation status
        if species_data.get('conservation_status'):
            parts.append(f"Conservation status: {species_data['conservation_status']}")
        
        # Region
        if species_data.get('region'):
            parts.append(f"Found in: {species_data['region']}")
        
        return " | ".join(parts)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    # Test embedding generation
    generator = EmbeddingGenerator(os.getenv('OPENAI_API_KEY'))
    
    test_text = "The European oak is a large deciduous tree native to Europe."
    embedding = generator.generate_text_embedding(test_text)
    
    if embedding:
        print(f"Text embedding dimension: {len(embedding)}")
        print(f"First 5 values: {embedding[:5]}")
    else:
        print("Failed to generate embedding")