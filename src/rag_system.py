"""
Main RAG system combining vector search, knowledge graph, and reranking.
"""
import os
import sqlite3
from typing import List, Dict, Optional, Union
import chromadb
from openai import OpenAI
from PIL import Image

from .embeddings import EmbeddingGenerator
from .reranker import Reranker
from .knowledge_graph import SpeciesKnowledgeGraph


class ForestRAGSystem:
    def __init__(
        self,
        openai_api_key: str,
        db_path: str = "database/forest_species.db",
        chroma_path: str = "database/chroma_db",
        kg_path: str = "database/knowledge_graph.json"
    ):
        """Initialize the RAG system."""
        print("Initializing Forest RAG System...")
        
        # Initialize components
        self.db_path = db_path
        self.openai_client = OpenAI(api_key=openai_api_key)
        self.embedding_generator = EmbeddingGenerator(openai_api_key)
        self.reranker = Reranker()
        
        # Initialize databases
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.text_collection = self.chroma_client.get_collection("species_text")
        self.image_collection = self.chroma_client.get_collection("species_images")
        
        # Initialize knowledge graph
        self.kg = SpeciesKnowledgeGraph(db_path)
        if os.path.exists(kg_path):
            self.kg.load_graph(kg_path)
        else:
            print("Knowledge graph not found, building from database...")
            self.kg.build_taxonomy_graph()
            self.kg.save_graph(kg_path)
        
        print("RAG System initialized successfully!")
    
    def query(
        self,
        query_text: str,
        query_image_path: Optional[str] = None,
        use_kg: bool = True,
        top_k: int = 5,
        rerank: bool = True
    ) -> Dict:
        """
        Main query interface.
        
        Args:
            query_text: Text query
            query_image_path: Optional path to query image
            use_kg: Whether to use knowledge graph for enhancement
            top_k: Number of results to return
            rerank: Whether to apply reranking
        
        Returns:
            Dictionary with results and metadata
        """
        results = {
            'query': query_text,
            'vector_results': [],
            'kg_results': [],
            'final_results': [],
            'answer': ''
        }
        
        # 1. Vector search
        vector_results = self._vector_search(query_text, query_image_path, top_k * 2)
        results['vector_results'] = vector_results
        
        # 2. Knowledge graph enhancement
        if use_kg and vector_results:
            kg_enhanced = self._enhance_with_kg(vector_results, top_k)
            results['kg_results'] = kg_enhanced
            combined_results = vector_results + kg_enhanced
        else:
            combined_results = vector_results
        
        # Remove duplicates
        combined_results = self._deduplicate_results(combined_results)
        
        # 3. Rerank results
        if rerank and combined_results:
            combined_results = self.reranker.rerank(
                query_text,
                combined_results,
                top_k=top_k,
                text_field='combined_text'
            )
        
        results['final_results'] = combined_results[:top_k]
        
        # 4. Generate answer using GPT
        if results['final_results']:
            answer = self._generate_answer(query_text, results['final_results'])
            results['answer'] = answer
        
        return results
    
    def _vector_search(
        self,
        query_text: str,
        query_image_path: Optional[str] = None,
        n_results: int = 10
    ) -> List[Dict]:
        """Perform vector search on text and optionally images."""
        results = []
        
        # Text-based search
        if query_text:
            # Generate query embedding using OpenAI
            query_embedding = self.embedding_generator.generate_text_embedding(query_text)
            
            if query_embedding:
                text_results = self.text_collection.query(
                    query_embeddings=[query_embedding],
                    n_results=n_results
                )
                
                for i, metadata in enumerate(text_results['metadatas'][0]):
                    species_data = self._get_species_by_id(metadata['species_id'])
                    if species_data:
                        species_data['vector_score'] = 1.0 - text_results['distances'][0][i]
                        species_data['search_type'] = 'text'
                        results.append(species_data)
        
        # Image-based search
        if query_image_path and os.path.exists(query_image_path):
            image_embedding = self.embedding_generator.generate_image_embedding(query_image_path)
            
            if image_embedding:
                image_results = self.image_collection.query(
                    query_embeddings=[image_embedding],
                    n_results=n_results
                )
                
                for i, metadata in enumerate(image_results['metadatas'][0]):
                    species_data = self._get_species_by_id(metadata['species_id'])
                    if species_data:
                        species_data['vector_score'] = 1.0 - image_results['distances'][0][i]
                        species_data['search_type'] = 'image'
                        results.append(species_data)
        
        return results
    
    def _enhance_with_kg(self, initial_results: List[Dict], limit: int) -> List[Dict]:
        """Enhance results using knowledge graph relationships."""
        kg_results = []
        
        for result in initial_results[:3]:  # Use top 3 for KG expansion
            scientific_name = result.get('scientific_name')
            if not scientific_name:
                continue
            
            # Get related species from KG
            related = self.kg.find_species_in_same_family(scientific_name, limit=limit)
            
            for rel_species in related:
                species_data = self._get_species_by_id(rel_species['species_id'])
                if species_data:
                    species_data['kg_relation'] = rel_species['relationship']
                    species_data['kg_source'] = scientific_name
                    species_data['search_type'] = 'knowledge_graph'
                    kg_results.append(species_data)
        
        return kg_results
    
    def _get_species_by_id(self, species_id: Union[str, int]) -> Optional[Dict]:
        """Get full species data from SQLite."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM species WHERE id = ?', (int(species_id),))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            species_data = dict(row)
            # Create combined text for reranking
            species_data['combined_text'] = self.embedding_generator.generate_combined_text(species_data)
            return species_data
        
        return None
    
    def _deduplicate_results(self, results: List[Dict]) -> List[Dict]:
        """Remove duplicate species from results."""
        seen_ids = set()
        deduplicated = []
        
        for result in results:
            species_id = result.get('id')
            if species_id not in seen_ids:
                seen_ids.add(species_id)
                deduplicated.append(result)
        
        return deduplicated
    
    def _generate_answer(self, query: str, results: List[Dict]) -> str:
        """Generate natural language answer using GPT."""
        # Prepare context from results
        context_parts = []
        for i, result in enumerate(results, 1):
            context = f"{i}. {result.get('scientific_name', 'Unknown')}"
            if result.get('common_name'):
                context += f" ({result['common_name']})"
            
            context += f"\n   Kingdom: {result.get('kingdom', 'Unknown')}"
            if result.get('family'):
                context += f" | Family: {result['family']}"
            
            if result.get('description'):
                context += f"\n   {result['description'][:200]}..."
            elif result.get('wikipedia_summary'):
                context += f"\n   {result['wikipedia_summary'][:200]}..."
            
            context_parts.append(context)
        
        context_text = "\n\n".join(context_parts)
        
        # Create prompt
        prompt = f"""You are a forest species expert. Answer the user's question based on the provided species information.

User Question: {query}

Relevant Species Information:
{context_text}

Provide a clear, informative answer. If images are available, mention that the species have reference images in the database. Focus on being accurate and helpful."""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a knowledgeable forest species expert."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Error generating answer: {e}")
            return "I found relevant species but couldn't generate a detailed answer. Please check the results above."
    
    def get_species_info(self, scientific_name: str) -> Optional[Dict]:
        """Get detailed information about a specific species."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM species WHERE scientific_name = ?', (scientific_name,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            species_data = dict(row)
            
            # Add KG information
            taxonomy_path = self.kg.get_taxonomy_path(scientific_name)
            species_data['taxonomy_path'] = taxonomy_path
            
            related_species = self.kg.find_species_in_same_family(scientific_name, limit=5)
            species_data['related_species'] = related_species
            
            return species_data
        
        return None


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    # Initialize RAG system
    rag = ForestRAGSystem(openai_api_key=os.getenv('OPENAI_API_KEY'))
    
    # Test query
    query = "What oak species can I find in Mediterranean forests?"
    results = rag.query(query, use_kg=True, top_k=5)
    
    print(f"Query: {query}")
    print(f"\nAnswer: {results['answer']}")
    print(f"\nFound {len(results['final_results'])} species")