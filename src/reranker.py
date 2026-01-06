"""
Reranker for improving retrieval results.
"""
from typing import List, Dict, Tuple
from sentence_transformers import CrossEncoder
import numpy as np


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """Initialize reranker with cross-encoder model."""
        print(f"Loading reranker model: {model_name}")
        self.model = CrossEncoder(model_name)
        print("Reranker loaded successfully")
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict],
        top_k: int = 10,
        text_field: str = 'text'
    ) -> List[Dict]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: Search query
            documents: List of document dictionaries
            top_k: Number of top documents to return
            text_field: Field name containing the text to score
        
        Returns:
            Reranked list of documents with scores
        """
        if not documents:
            return []
        
        # Prepare query-document pairs
        pairs = []
        for doc in documents:
            text = doc.get(text_field, '')
            if not text:
                # Fallback: combine multiple fields
                text = self._combine_text_fields(doc)
            pairs.append([query, text])
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Add scores to documents
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # Sort by score
        ranked = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        return ranked[:top_k]
    
    def _combine_text_fields(self, doc: Dict) -> str:
        """Combine multiple text fields into a single string."""
        text_parts = []
        
        # Common fields that might contain useful text
        fields = [
            'scientific_name', 'common_name', 'description',
            'wikipedia_summary', 'family', 'genus', 'kingdom'
        ]
        
        for field in fields:
            if field in doc and doc[field]:
                text_parts.append(str(doc[field]))
        
        return " | ".join(text_parts)
    
    def score_relevance(self, query: str, text: str) -> float:
        """Get relevance score for a single query-text pair."""
        score = self.model.predict([[query, text]])[0]
        return float(score)


if __name__ == "__main__":
    # Test reranker
    reranker = Reranker()
    
    query = "oak trees in Mediterranean forests"
    documents = [
        {
            'text': 'The Holm oak is common in Mediterranean regions',
            'scientific_name': 'Quercus ilex'
        },
        {
            'text': 'Pine trees are found in various climates',
            'scientific_name': 'Pinus spp.'
        },
        {
            'text': 'Cork oak is native to southwest Europe and northwest Africa',
            'scientific_name': 'Quercus suber'
        }
    ]
    
    ranked = reranker.rerank(query, documents, top_k=3)
    
    print(f"Query: {query}\n")
    print("Reranked results:")
    for i, doc in enumerate(ranked, 1):
        print(f"{i}. {doc['scientific_name']} (score: {doc['rerank_score']:.3f})")
        print(f"   {doc['text']}\n")