"""
Test script for conservation analysis - test with a few targets
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.logger import setup_logger
from scripts.utils.config_loader import load_config

# Import module with numeric name using importlib
import importlib.util
conservation_module_path = project_root / 'scripts' / '15_evolutionary_conservation_analysis.py'
spec = importlib.util.spec_from_file_location("conservation_analysis", conservation_module_path)
conservation_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conservation_module)

get_uniprot_id_from_gene_symbol = conservation_module.get_uniprot_id_from_gene_symbol
get_human_sequence = conservation_module.get_human_sequence
get_orthologs_from_uniprot = conservation_module.get_orthologs_from_uniprot
calculate_sequence_identity = conservation_module.calculate_sequence_identity
calculate_cross_species_identity = conservation_module.calculate_cross_species_identity
COMPARISON_SPECIES = conservation_module.COMPARISON_SPECIES

logger = setup_logger()

# Test with a few well-known genes
test_genes = ['FOXC1', 'CD9', 'LDHA']

for gene_symbol in test_genes:
    print(f"\n{'='*60}")
    print(f"Testing: {gene_symbol}")
    print(f"{'='*60}")
    
    # Get UniProt ID
    uniprot_id = get_uniprot_id_from_gene_symbol(gene_symbol)
    print(f"UniProt ID: {uniprot_id}")
    
    if not uniprot_id:
        print(f"  ❌ Could not find UniProt ID for {gene_symbol}")
        continue
    
    # Get human sequence
    human_seq = get_human_sequence(uniprot_id)
    print(f"Human sequence length: {len(human_seq) if human_seq else 0}")
    
    if not human_seq:
        print(f"  ❌ Could not retrieve human sequence")
        continue
    
    # Test ortholog retrieval for one species (mouse)
    mouse_info = COMPARISON_SPECIES['mouse']
    print(f"\nTesting ortholog retrieval for {mouse_info['common_name']}...")
    orthologs = get_orthologs_from_uniprot(gene_symbol, mouse_info)
    
    if orthologs:
        for species, ortholog_seq in orthologs.items():
            print(f"  ✓ Found {species} ortholog (length: {len(ortholog_seq)})")
            identity = calculate_sequence_identity(human_seq, ortholog_seq)
            print(f"  ✓ Sequence identity: {identity:.1f}%")
    else:
        print(f"  ❌ No ortholog found for {mouse_info['common_name']}")
    
    # Test full cross-species identity calculation
    print(f"\nTesting full cross-species identity calculation...")
    identity_data = calculate_cross_species_identity(gene_symbol, uniprot_id, logger)
    print(f"  Average identity: {identity_data['cross_species_identity']:.1f}%")
    print(f"  Ortholog count: {identity_data['ortholog_count']}")
    if identity_data['species_identities']:
        print(f"  Species identities:")
        for species, identity in identity_data['species_identities'].items():
            print(f"    {species}: {identity:.1f}%")
    
    print()

print("\n" + "="*60)
print("Test complete!")
print("="*60)

