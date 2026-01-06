"""
Knowledge Graph for species relationships using NetworkX.
"""
import sqlite3
import networkx as nx
from typing import List, Dict, Optional, Tuple
import json
from pathlib import Path


class SpeciesKnowledgeGraph:
    def __init__(self, db_path: str = "database/forest_species.db"):
        self.db_path = db_path
        self.graph = nx.DiGraph()
        
    def build_taxonomy_graph(self):
        """Build knowledge graph from taxonomy relationships."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM species')
        species_list = cursor.fetchall()
        
        print(f"Building knowledge graph for {len(species_list)} species...")
        
        for species in species_list:
            species_id = species['id']
            scientific_name = species['scientific_name']
            kingdom = species['kingdom']
            family = species['family']
            genus = species['genus']
            
            # Add species node
            self.graph.add_node(
                scientific_name,
                node_type='species',
                species_id=species_id,
                kingdom=kingdom,
                common_name=species['common_name'] or '',
                conservation_status=species['conservation_status'] or '',
                image_path=species['image_path'] or ''
            )
            
            # Add kingdom node and edge
            if kingdom:
                self.graph.add_node(kingdom, node_type='kingdom')
                self.graph.add_edge(scientific_name, kingdom, relation='belongs_to_kingdom')
            
            # Add family node and edge
            if family:
                family_node = f"{kingdom}_{family}" if kingdom else family
                self.graph.add_node(family_node, node_type='family', name=family)
                self.graph.add_edge(scientific_name, family_node, relation='belongs_to_family')
                
                # Connect family to kingdom
                if kingdom:
                    self.graph.add_edge(family_node, kingdom, relation='family_of')
            
            # Add genus node and edge
            if genus:
                genus_node = f"{family}_{genus}" if family else genus
                self.graph.add_node(genus_node, node_type='genus', name=genus)
                self.graph.add_edge(scientific_name, genus_node, relation='belongs_to_genus')
                
                # Connect genus to family
                if family:
                    family_node = f"{kingdom}_{family}" if kingdom else family
                    self.graph.add_edge(genus_node, family_node, relation='genus_of')
        
        conn.close()
        
        print(f"Knowledge graph built:")
        print(f"  Nodes: {self.graph.number_of_nodes()}")
        print(f"  Edges: {self.graph.number_of_edges()}")
    
    def find_related_species(
        self, 
        scientific_name: str, 
        max_distance: int = 2,
        limit: int = 10
    ) -> List[Dict]:
        """Find species related through the knowledge graph."""
        if scientific_name not in self.graph:
            return []
        
        related = []
        
        # BFS to find related species
        visited = {scientific_name}
        queue = [(scientific_name, 0)]
        
        while queue and len(related) < limit:
            current, distance = queue.pop(0)
            
            if distance > max_distance:
                continue
            
            # Get neighbors
            for neighbor in self.graph.neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    
                    # If neighbor is a species, add to results
                    if self.graph.nodes[neighbor].get('node_type') == 'species':
                        edge_data = self.graph.get_edge_data(current, neighbor)
                        related.append({
                            'scientific_name': neighbor,
                            'common_name': self.graph.nodes[neighbor].get('common_name', ''),
                            'kingdom': self.graph.nodes[neighbor].get('kingdom', ''),
                            'species_id': self.graph.nodes[neighbor].get('species_id'),
                            'relationship': edge_data.get('relation', 'related'),
                            'distance': distance + 1
                        })
                    
                    queue.append((neighbor, distance + 1))
        
        return related
    
    def find_species_in_same_family(self, scientific_name: str, limit: int = 10) -> List[Dict]:
        """Find species in the same taxonomic family."""
        if scientific_name not in self.graph:
            return []
        
        # Find the family node
        family_node = None
        for neighbor in self.graph.neighbors(scientific_name):
            if self.graph.nodes[neighbor].get('node_type') == 'family':
                family_node = neighbor
                break
        
        if not family_node:
            return []
        
        # Find all species in this family
        related = []
        for node in self.graph.predecessors(family_node):
            if node != scientific_name and self.graph.nodes[node].get('node_type') == 'species':
                related.append({
                    'scientific_name': node,
                    'common_name': self.graph.nodes[node].get('common_name', ''),
                    'kingdom': self.graph.nodes[node].get('kingdom', ''),
                    'species_id': self.graph.nodes[node].get('species_id'),
                    'relationship': 'same_family'
                })
                
                if len(related) >= limit:
                    break
        
        return related
    
    def get_taxonomy_path(self, scientific_name: str) -> List[Tuple[str, str]]:
        """Get full taxonomic path for a species."""
        if scientific_name not in self.graph:
            return []
        
        path = [(scientific_name, 'species')]
        
        current = scientific_name
        visited = {current}
        
        # Traverse upward through taxonomy
        while True:
            next_level = None
            for neighbor in self.graph.neighbors(current):
                if neighbor not in visited:
                    node_type = self.graph.nodes[neighbor].get('node_type')
                    if node_type in ['genus', 'family', 'kingdom']:
                        next_level = (neighbor, node_type)
                        visited.add(neighbor)
                        break
            
            if next_level:
                path.append(next_level)
                current = next_level[0]
            else:
                break
        
        return path
    
    def save_graph(self, output_path: str = "database/knowledge_graph.json"):
        """Save knowledge graph to JSON."""
        data = nx.node_link_data(self.graph)
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"Knowledge graph saved to {output_path}")
    
    def load_graph(self, input_path: str = "database/knowledge_graph.json"):
        """Load knowledge graph from JSON."""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.graph = nx.node_link_graph(data)
        print(f"Knowledge graph loaded from {input_path}")
        print(f"  Nodes: {self.graph.number_of_nodes()}")
        print(f"  Edges: {self.graph.number_of_edges()}")
    
    def get_statistics(self) -> Dict:
        """Get knowledge graph statistics."""
        stats = {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'species_count': sum(1 for n in self.graph.nodes() 
                               if self.graph.nodes[n].get('node_type') == 'species'),
            'kingdoms': sum(1 for n in self.graph.nodes() 
                          if self.graph.nodes[n].get('node_type') == 'kingdom'),
            'families': sum(1 for n in self.graph.nodes() 
                          if self.graph.nodes[n].get('node_type') == 'family'),
            'genera': sum(1 for n in self.graph.nodes() 
                        if self.graph.nodes[n].get('node_type') == 'genus')
        }
        return stats


if __name__ == "__main__":
    # Test knowledge graph
    kg = SpeciesKnowledgeGraph()
    kg.build_taxonomy_graph()
    
    # Get statistics
    stats = kg.get_statistics()
    print("\nKnowledge Graph Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Save graph
    kg.save_graph()