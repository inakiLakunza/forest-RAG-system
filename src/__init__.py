"""
Forest RAG System - Source Package
"""

__version__ = "1.0.0"
__author__ = "Iñaki Lacunza"

from .rag_system import ForestRAGSystem
from .embeddings import EmbeddingGenerator
from .reranker import Reranker
from .knowledge_graph import SpeciesKnowledgeGraph
from .data_collector import SpeciesDataCollector

__all__ = [
    'ForestRAGSystem',
    'EmbeddingGenerator',
    'Reranker',
    'SpeciesKnowledgeGraph',
    'SpeciesDataCollector'
]