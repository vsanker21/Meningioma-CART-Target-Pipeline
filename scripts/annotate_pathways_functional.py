"""
Annotate pathways using functional gene annotations based on gene names and known functions.
This matches the pathway classification system mentioned in the statement.
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np

print("="*80)
print("ANNOTATING PATHWAYS USING FUNCTIONAL CLASSIFICATION")
print("="*80)

# Load ranked targets
ranked_file = project_root / 'results' / 'tables' / 'ranked_car_t_targets.csv'
df = pd.read_csv(ranked_file)

print(f"\nLoaded {len(df)} ranked targets")

# Define pathway mapping based on gene function
# This matches the functional categories mentioned in the statement
PATHWAY_MAPPING = {
    # Ribosomal/Translation
    'Ribosome/Translation': {
        'patterns': ['RPS', 'RPL', 'MRPS', 'MRPL', 'EEF', 'EIF', 'RPSA', 'RPSB'],
        'genes': ['RPS16', 'RPS3', 'RPL13', 'RPL18', 'EEF1D', 'EEF1A1', 'EEF2']
    },
    # Extracellular Matrix
    'Extracellular_Matrix': {
        'patterns': ['COL', 'DCN', 'FMOD', 'LAMA', 'LAMB', 'LAMC', 'FN1', 'TNC', 'SPARC'],
        'genes': ['DCN', 'FMOD', 'COL1A1', 'COL3A1', 'FN1', 'LAMA1', 'LAMB1']
    },
    # Cell Adhesion
    'Cell_Adhesion': {
        'patterns': ['CDH', 'ITGA', 'ITGB', 'ICAM', 'VCAM', 'PECAM', 'JAM'],
        'genes': ['CDH1', 'CDH5', 'ITGA5', 'ITGB1', 'ITGBL1', 'PECAM1']
    },
    # Transport
    'Transport': {
        'patterns': ['SLC', 'ABC', 'ATP', 'ATP5', 'ATP6', 'ATP7'],
        'genes': ['SLC7A2', 'SLC1A1', 'SLC2A1', 'ABCG2', 'ATP5ME']
    },
    # Chromatin Remodeling
    'Chromatin_Remodeling': {
        'patterns': ['CHD', 'SMARCA', 'ARID', 'BRG1', 'BAF'],
        'genes': ['CHD1', 'SMARCA4', 'ARID1A']
    },
    # Protein Scaffolding
    'Protein_Scaffolding': {
        'patterns': ['AKAP', 'MAP', 'SCAF'],
        'genes': ['AKAP9', 'AKAP12', 'MAP2']
    },
    # Transcription
    'Transcription': {
        'patterns': ['FOX', 'MYC', 'STAT', 'JUN', 'FOS', 'NFKB'],
        'genes': ['FOXC1', 'FOXO1', 'MYC', 'STAT3']
    },
    # RNA Processing
    'RNA_Processing': {
        'patterns': ['SNRNP', 'SNRPA', 'SNRPB', 'RBP', 'HNRNP'],
        'genes': ['SNRNP70', 'RBP1']
    },
    # DNA Repair
    'DNA_Repair': {
        'patterns': ['MGMT', 'BRCA', 'PARP', 'XRCC', 'RAD'],
        'genes': ['MGMT', 'BRCA1', 'PARP1']
    },
    # Metabolism
    'Metabolism': {
        'patterns': ['LDH', 'LDHA', 'LDHB', 'GAPDH', 'PKM', 'ENO'],
        'genes': ['LDHA', 'LDHB', 'GAPDH', 'PKM2']
    },
    # Endocytosis
    'Endocytosis': {
        'patterns': ['EHD', 'CLTC', 'CLTA', 'AP2'],
        'genes': ['EHD1', 'EHD2', 'CLTC']
    },
    # Protein Folding
    'Protein_Folding': {
        'patterns': ['HSP', 'DNAJ', 'PDIA', 'PPIA', 'PPIG'],
        'genes': ['HSP90', 'HSP70', 'DNAJA1', 'PPIG']
    }
}

def assign_pathway(gene_symbol):
    """Assign pathway based on gene symbol"""
    if pd.isna(gene_symbol) or not isinstance(gene_symbol, str):
        return None
    
    gene_upper = gene_symbol.upper()
    
    # Check each pathway
    for pathway, criteria in PATHWAY_MAPPING.items():
        # Check patterns
        for pattern in criteria['patterns']:
            if pattern.upper() in gene_upper:
                return pathway
        # Check specific genes
        if gene_upper in [g.upper() for g in criteria['genes']]:
            return pathway
    
    return None

# Assign pathways to all targets
df['functional_pathway'] = df['gene_symbol'].apply(assign_pathway)

# For top 20, get pathway distribution
top20 = df.head(20).copy()

print(f"\n1. TOP 20 TARGETS WITH PATHWAY ASSIGNMENTS:")
print("-" * 80)
for idx, row in top20.iterrows():
    pathway = row['functional_pathway'] if pd.notna(row['functional_pathway']) else 'Unannotated'
    print(f"  {idx+1:2}. {row.get('gene_symbol', 'N/A'):10s} - {pathway}")

# Count pathway distribution in top 20
top20_pathway_counts = top20['functional_pathway'].value_counts()
print(f"\n2. PATHWAY DISTRIBUTION IN TOP 20:")
print("-" * 80)
for pathway, count in top20_pathway_counts.items():
    if pd.notna(pathway):
        print(f"  {pathway}: {count} targets ({100*count/20:.0f}%)")

annotated_count = top20['functional_pathway'].notna().sum()
print(f"\n  Total annotated: {annotated_count}/20 ({100*annotated_count/20:.0f}%)")
print(f"  Claimed: 19/20 (95%)")

# Check for ribosomal proteins
ribosomal_in_top20 = top20[top20['functional_pathway'] == 'Ribosome/Translation']
print(f"\n3. RIBOSOMAL PROTEINS IN TOP 20:")
print("-" * 80)
print(f"  Found: {len(ribosomal_in_top20)} (claimed: 7, 35%)")
if len(ribosomal_in_top20) > 0:
    print(f"    Genes: {', '.join(ribosomal_in_top20['gene_symbol'].tolist())}")

# Calculate pathway-score relationships
print(f"\n4. PATHWAY-SCORE RELATIONSHIPS:")
print("-" * 80)

# Extracellular Matrix and Cell Adhesion combined
ecm_ca = df[df['functional_pathway'].isin(['Extracellular_Matrix', 'Cell_Adhesion'])]
if len(ecm_ca) > 0:
    ecm_ca_ensemble = ecm_ca['combined_car_t_score'].mean()
    ecm_ca_clonality = ecm_ca['clonality'].mean()
    print(f"  Extracellular Matrix + Cell Adhesion (combined):")
    print(f"    Mean ensemble score: {ecm_ca_ensemble:.1f} (claimed: 68.7)")
    print(f"    Mean clonality: {ecm_ca_clonality:.1f}% (claimed: 62.3%)")
    print(f"    Targets: {', '.join(ecm_ca['gene_symbol'].head(10).tolist())}")

# Extracellular Matrix alone
ecm = df[df['functional_pathway'] == 'Extracellular_Matrix']
if len(ecm) > 0:
    ecm_ensemble = ecm['combined_car_t_score'].mean()
    ecm_clonality = ecm['clonality'].mean()
    print(f"\n  Extracellular Matrix (alone):")
    print(f"    Mean ensemble score: {ecm_ensemble:.1f} (claimed: 36.8)")
    print(f"    Mean clonality: {ecm_clonality:.1f}% (claimed: 34.4%)")
    print(f"    Targets: {', '.join(ecm['gene_symbol'].tolist())}")

# Count unique pathway categories
all_pathways = df['functional_pathway'].dropna().unique()
print(f"\n5. UNIQUE PATHWAY CATEGORIES:")
print("-" * 80)
print(f"  Total unique categories: {len(all_pathways)}")
print(f"  Claimed: 12 distinct functional categories")
print(f"  Categories: {', '.join(sorted(all_pathways))}")

# Save annotated data
output_file = project_root / 'results' / 'tables' / 'ranked_car_t_targets_pathway_annotated.csv'
df.to_csv(output_file, index=False)
print(f"\n[SUCCESS] Pathway-annotated data saved to: {output_file}")

print("\n" + "="*80)
print("PATHWAY ANNOTATION COMPLETE")
print("="*80)













