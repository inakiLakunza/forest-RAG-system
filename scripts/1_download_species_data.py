"""
Script to download forest species data for Mediterranean and European regions.
Run this first to collect the species database.
"""
import sys
from pathlib import Path
import os
from dotenv import load_dotenv

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))
from src.data_collector import SpeciesDataCollector


def main():
    print("=" * 80)
    print("FOREST SPECIES DATA COLLECTION")
    print("=" * 80)
    print("\nThis script will download species data from:")
    print("  - GBIF (Global Biodiversity Information Facility)")
    print("  - iNaturalist")
    print("  - Wikipedia")
    print("\nRegions: Mediterranean and European temperate forests")
    print("=" * 80)
    
    # Load environment
    load_dotenv()
    user_email = os.getenv('USER_EMAIL', 'user@example.com')
    
    # Initialize collector
    collector = SpeciesDataCollector(user_email=user_email)
    
    # Set collection limits
    print("\nConfiguration:")
    print(f"  Species per kingdom: 600")
    print(f"  Total target: ~1800 species")
    print(f"  User email: {user_email}")
    
    proceed = input("\nProceed with data collection? (yes/no): ").strip().lower()
    
    if proceed not in ['yes', 'y']:
        print("Aborted.")
        return
    
    print("\n" + "=" * 80)
    print("Starting data collection...")
    print("=" * 80)
    print("\nThis may take 30-60 minutes depending on API response times.")
    print("Progress will be shown for each kingdom.\n")
    
    try:
        # Collect species data
        all_species = collector.collect_all_species(limit_per_kingdom=600)
        
        print("\n" + "=" * 80)
        print("DATA COLLECTION COMPLETE!")
        print("=" * 80)
        
        # Show summary
        print("\nCollection Summary:")
        print("-" * 40)
        print(f"Total species: {len(all_species)}")
        
        by_kingdom = {}
        for species in all_species:
            kingdom = species.get('kingdom', 'Unknown')
            by_kingdom[kingdom] = by_kingdom.get(kingdom, 0) + 1
        
        for kingdom, count in by_kingdom.items():
            print(f"  {kingdom}: {count} species")
        
        # Count species with images
        with_images = sum(1 for s in all_species if s.get('image_path'))
        print(f"\nSpecies with images: {with_images}")
        
        # Count species with descriptions
        with_desc = sum(1 for s in all_species 
                       if s.get('description') or s.get('wikipedia_summary'))
        print(f"Species with descriptions: {with_desc}")
        
        print("\n" + "=" * 80)
        print("Files saved to:")
        print(f"  - data/raw/all_species.json")
        print(f"  - data/raw/plantae_species.json")
        print(f"  - data/raw/fungi_species.json")
        print(f"  - data/raw/animalia_species.json")
        print(f"  - data/images/ (organized by kingdom)")
        print("=" * 80)
        
        print("\nNext step: Run script 2 to setup databases")
        print("  python scripts/2_setup_databases.py")
        
    except KeyboardInterrupt:
        print("\n\nData collection interrupted by user.")
        print("Partial data may have been saved.")
    except Exception as e:
        print(f"\n\nError during data collection: {e}")
        print("Check your internet connection and API access.")


if __name__ == "__main__":
    main()