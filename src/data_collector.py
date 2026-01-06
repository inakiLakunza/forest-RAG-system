"""
Data collector for Mediterranean and European forest species.
Uses iNaturalist, GBIF, and Wikipedia APIs.
"""
import requests
import time
import json
import os
from typing import Dict, List, Optional
from pathlib import Path
import wikipediaapi
from tqdm import tqdm


class SpeciesDataCollector:
    def __init__(self, data_dir: str = "data", user_email: str = "user@example.com"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.images_dir = self.data_dir / "images"
        self.user_email = user_email
        
        # Create directories
        for dir_path in [self.raw_dir, self.images_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize Wikipedia API
        self.wiki = wikipediaapi.Wikipedia(
            language='en',
            user_agent=f'ForestRAG/1.0 ({user_email})'
        )
        
        # Mediterranean and European regions
        self.regions = {
            'mediterranean': {
                'bounds': '36,41,-5,15',  # S,N,W,E
                'countries': ['ES', 'FR', 'IT', 'GR', 'PT']
            },
            'temperate_europe': {
                'bounds': '41,55,-10,25',
                'countries': ['DE', 'PL', 'CZ', 'AT', 'UK', 'BE', 'NL']
            }
        }
        
    def get_species_list(self, kingdom: str, limit: int = 500) -> List[Dict]:
        """
        Get species list from GBIF for Mediterranean/European regions.
        kingdom: 'Plantae', 'Fungi', or 'Animalia'
        """
        print(f"Fetching {kingdom} species from GBIF...")
        species_dict = {}  # Use dict to track unique species by scientific name
        
        base_url = "https://api.gbif.org/v1/species/search"
        
        # Search parameters for European/Mediterranean species
        search_terms = {
            'Plantae': ['Mediterranean', 'European', 'temperate'],
            'Fungi': ['European', 'Mediterranean', 'woodland'],
            'Animalia': ['European', 'Mediterranean', 'forest']
        }
        
        per_page = 100
        max_offset = 2000  # GBIF API limit
        
        # First pass: get species with habitat keywords
        for search_term in search_terms.get(kingdom, ['European']):
            print(f"  Searching with term: '{search_term}'")
            temp_offset = 0
            
            while len(species_dict) < limit and temp_offset < max_offset:
                params = {
                    'q': search_term,
                    'kingdom': kingdom,
                    'limit': per_page,
                    'offset': temp_offset,
                    'isExtinct': 'false',
                    'status': 'ACCEPTED',
                    'rank': 'SPECIES'  # Only get species-level taxa
                }
                
                try:
                    response = requests.get(base_url, params=params, timeout=10)
                    response.raise_for_status()
                    data = response.json()
                    
                    if not data.get('results'):
                        break
                    
                    for species in data['results']:
                        scientific_name = species.get('canonicalName') or species.get('scientificName')
                        
                        # Skip if no proper scientific name or already added
                        if not scientific_name or scientific_name in species_dict:
                            continue
                        
                        # CRITICAL: Verify the species actually belongs to this kingdom
                        if species.get('kingdom') != kingdom:
                            continue
                        
                        # Only include species rank
                        if species.get('rank') != 'SPECIES':
                            continue
                        
                        species_info = {
                            'scientific_name': scientific_name,
                            'common_name': species.get('vernacularName', ''),
                            'kingdom': kingdom,
                            'family': species.get('family', ''),
                            'genus': species.get('genus', ''),
                            'species': species.get('species', ''),
                            'gbif_id': species.get('key'),
                            'region': 'europe_mediterranean'
                        }
                        species_dict[scientific_name] = species_info
                        
                        if len(species_dict) >= limit:
                            break
                    
                    temp_offset += per_page
                    time.sleep(0.5)  # Rate limiting
                    
                    if temp_offset >= data.get('count', 0):
                        break
                        
                except Exception as e:
                    print(f"Error fetching from GBIF: {e}")
                    time.sleep(2)
                    continue
            
            if len(species_dict) >= limit:
                break
        
        # If we don't have enough species, do a general search
        if len(species_dict) < limit:
            print(f"  Adding general {kingdom} species to reach target...")
            temp_offset = 0
            
            while len(species_dict) < limit and temp_offset < max_offset:
                params = {
                    'kingdom': kingdom,
                    'limit': per_page,
                    'offset': temp_offset,
                    'isExtinct': 'false',
                    'status': 'ACCEPTED',
                    'rank': 'SPECIES'
                }
                
                try:
                    response = requests.get(base_url, params=params, timeout=10)
                    response.raise_for_status()
                    data = response.json()
                    
                    if not data.get('results'):
                        break
                    
                    for species in data['results']:
                        scientific_name = species.get('canonicalName') or species.get('scientificName')
                        
                        if not scientific_name or scientific_name in species_dict:
                            continue
                        
                        # CRITICAL: Verify the species actually belongs to this kingdom
                        if species.get('kingdom') != kingdom:
                            continue
                        
                        if species.get('rank') != 'SPECIES':
                            continue
                        
                        species_info = {
                            'scientific_name': scientific_name,
                            'common_name': species.get('vernacularName', ''),
                            'kingdom': kingdom,
                            'family': species.get('family', ''),
                            'genus': species.get('genus', ''),
                            'species': species.get('species', ''),
                            'gbif_id': species.get('key'),
                            'region': 'general'
                        }
                        species_dict[scientific_name] = species_info
                        
                        if len(species_dict) >= limit:
                            break
                    
                    temp_offset += per_page
                    time.sleep(0.5)
                    
                    if temp_offset >= data.get('count', 0):
                        break
                        
                except Exception as e:
                    print(f"Error fetching from GBIF: {e}")
                    time.sleep(2)
                    continue
        
        species_list = list(species_dict.values())
        print(f"  Collected {len(species_list)} unique {kingdom} species")
        return species_list
    
    def get_inaturalist_data(self, scientific_name: str) -> Optional[Dict]:
        """Get additional data and images from iNaturalist."""
        base_url = "https://api.inaturalist.org/v1/taxa"
        
        try:
            params = {'q': scientific_name, 'is_active': 'true'}
            response = requests.get(base_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('results') and len(data['results']) > 0:
                taxon = data['results'][0]
                return {
                    'inaturalist_id': taxon.get('id'),
                    'description': taxon.get('wikipedia_summary', ''),
                    'image_url': taxon.get('default_photo', {}).get('medium_url'),
                    'conservation_status': taxon.get('conservation_status', {}).get('status'),
                    'observations_count': taxon.get('observations_count', 0)
                }
        except Exception as e:
            print(f"Error fetching iNaturalist data for {scientific_name}: {e}")
        
        return None
    
    def get_wikipedia_summary(self, scientific_name: str, common_name: str = '') -> str:
        """Get Wikipedia summary for species."""
        # Try scientific name first, then common name
        for name in [scientific_name, common_name]:
            if not name:
                continue
            
            try:
                page = self.wiki.page(name)
                if page.exists():
                    return page.summary[:1000]  # First 1000 chars
            except Exception:
                continue
        
        return ""
    
    def download_image(self, url: str, species_name: str, kingdom: str) -> Optional[str]:
        """Download species image."""
        if not url:
            return None
        
        try:
            kingdom_dir = self.images_dir / kingdom.lower()
            kingdom_dir.mkdir(exist_ok=True)
            
            # Clean filename
            filename = species_name.replace(' ', '_').replace('/', '_') + '.jpg'
            filepath = kingdom_dir / filename
            
            if filepath.exists():
                return str(filepath)
            
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            return str(filepath)
            
        except Exception as e:
            print(f"Error downloading image for {species_name}: {e}")
            return None
    
    def collect_all_species(self, limit_per_kingdom: int = 500) -> List[Dict]:
        """Collect species data for all kingdoms."""
        all_species = []
        kingdoms = ['Plantae', 'Fungi', 'Animalia']
        
        for kingdom in kingdoms:
            print(f"\n{'='*60}")
            print(f"Collecting {kingdom} species...")
            print(f"{'='*60}")
            
            # Get species list from GBIF
            species_list = self.get_species_list(kingdom, limit_per_kingdom)
            
            # Enrich with additional data
            for species in tqdm(species_list, desc=f"Enriching {kingdom} data"):
                scientific_name = species['scientific_name']
                
                # Get iNaturalist data
                inat_data = self.get_inaturalist_data(scientific_name)
                if inat_data:
                    species.update(inat_data)
                    
                    # Download image
                    if inat_data.get('image_url'):
                        image_path = self.download_image(
                            inat_data['image_url'],
                            scientific_name,
                            kingdom
                        )
                        species['image_path'] = image_path
                
                # Get Wikipedia summary
                wiki_summary = self.get_wikipedia_summary(
                    scientific_name,
                    species.get('common_name', '')
                )
                if wiki_summary:
                    species['wikipedia_summary'] = wiki_summary
                
                all_species.append(species)
                
                # Rate limiting
                time.sleep(0.3)
            
            # Save intermediate results
            output_file = self.raw_dir / f"{kingdom.lower()}_species.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(species_list, f, indent=2, ensure_ascii=False)
            
            print(f"Saved {len(species_list)} {kingdom} species to {output_file}")
        
        # Save combined dataset
        combined_file = self.raw_dir / "all_species.json"
        with open(combined_file, 'w', encoding='utf-8') as f:
            json.dump(all_species, f, indent=2, ensure_ascii=False)
        
        print(f"\nTotal species collected: {len(all_species)}")
        print(f"Saved to {combined_file}")
        
        return all_species


if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    collector = SpeciesDataCollector(
        user_email=os.getenv('USER_EMAIL', 'user@example.com')
    )
    
    # Collect ~600 species per kingdom (1800 total)
    species_data = collector.collect_all_species(limit_per_kingdom=600)
    
    print("\nData collection complete!")
    print(f"Total species: {len(species_data)}")
    print(f"Plants: {sum(1 for s in species_data if s['kingdom'] == 'Plantae')}")
    print(f"Fungi: {sum(1 for s in species_data if s['kingdom'] == 'Fungi')}")
    print(f"Animals: {sum(1 for s in species_data if s['kingdom'] == 'Animalia')}")