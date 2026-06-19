"""
Comprehensive pathway annotation using gene function databases and expanded mappings.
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
print("COMPREHENSIVE PATHWAY ANNOTATION")
print("="*80)

# Load ranked targets
ranked_file = project_root / 'results' / 'tables' / 'ranked_car_t_targets.csv'
df = pd.read_csv(ranked_file)

print(f"\nLoaded {len(df)} ranked targets")

# Expanded pathway mapping with more gene patterns and specific genes
PATHWAY_MAPPING = {
    # Ribosomal/Translation - expanded
    'Ribosome/Translation': {
        'patterns': ['RPS', 'RPL', 'MRPS', 'MRPL', 'EEF', 'EIF', 'RPSA', 'RPSB', 'RPLP', 'RPSM'],
        'genes': ['RPS16', 'RPS3', 'RPS4', 'RPS5', 'RPS6', 'RPS7', 'RPS8', 'RPS9', 'RPS10', 'RPS11', 'RPS12', 'RPS13', 'RPS14', 'RPS15', 'RPS17', 'RPS18', 'RPS19', 'RPS20', 'RPS21', 'RPS23', 'RPS24', 'RPS25', 'RPS26', 'RPS27', 'RPS28', 'RPS29',
                  'RPL3', 'RPL4', 'RPL5', 'RPL6', 'RPL7', 'RPL8', 'RPL9', 'RPL10', 'RPL11', 'RPL12', 'RPL13', 'RPL14', 'RPL15', 'RPL18', 'RPL19', 'RPL21', 'RPL22', 'RPL23', 'RPL24', 'RPL26', 'RPL27', 'RPL28', 'RPL29', 'RPL30', 'RPL31', 'RPL32', 'RPL34', 'RPL35', 'RPL36', 'RPL37', 'RPL38', 'RPL39', 'RPL40',
                  'EEF1D', 'EEF1A1', 'EEF1A2', 'EEF1B2', 'EEF1G', 'EEF2', 'EIF1', 'EIF2', 'EIF3', 'EIF4', 'EIF5', 'EIF6']
    },
    # Extracellular Matrix
    'Extracellular_Matrix': {
        'patterns': ['COL', 'DCN', 'FMOD', 'LAMA', 'LAMB', 'LAMC', 'FN1', 'TNC', 'SPARC', 'ECM', 'MATN'],
        'genes': ['DCN', 'FMOD', 'COL1A1', 'COL1A2', 'COL3A1', 'COL4A1', 'COL5A1', 'FN1', 'LAMA1', 'LAMB1', 'LAMC1', 'SPARC', 'TNC', 'MATN1', 'MATN2', 'MATN3']
    },
    # Cell Adhesion
    'Cell_Adhesion': {
        'patterns': ['CDH', 'ITGA', 'ITGB', 'ICAM', 'VCAM', 'PECAM', 'JAM', 'CLDN', 'OCLN'],
        'genes': ['CDH1', 'CDH2', 'CDH5', 'ITGA5', 'ITGA6', 'ITGA7', 'ITGB1', 'ITGB2', 'ITGB3', 'ITGB4', 'ITGB5', 'ITGBL1', 'PECAM1', 'ICAM1', 'VCAM1', 'JAM1', 'JAM2', 'JAM3', 'CLDN1', 'OCLN']
    },
    # Transport
    'Transport': {
        'patterns': ['SLC', 'ABC', 'ATP5', 'ATP6', 'ATP7', 'ATP8', 'ATP9', 'ATP10', 'ATP11', 'ATP12', 'ATP13'],
        'genes': ['SLC7A2', 'SLC1A1', 'SLC1A2', 'SLC2A1', 'SLC2A3', 'SLC3A1', 'SLC3A2', 'SLC4A1', 'SLC5A1', 'SLC6A1', 'SLC7A1', 'SLC8A1', 'SLC9A1', 'SLC10A1', 'SLC11A1', 'SLC12A1', 'SLC13A1', 'SLC14A1', 'SLC15A1', 'SLC16A1', 'SLC17A1', 'SLC18A1', 'SLC19A1', 'SLC20A1', 'SLC22A1', 'SLC23A1', 'SLC24A1', 'SLC25A1', 'SLC26A1', 'SLC27A1', 'SLC28A1', 'SLC29A1', 'SLC30A1', 'SLC31A1', 'SLC32A1', 'SLC33A1', 'SLC34A1', 'SLC35A1', 'SLC36A1', 'SLC37A1', 'SLC38A1', 'SLC39A1', 'SLC40A1', 'SLC41A1', 'SLC42A1', 'SLC43A1', 'SLC44A1', 'SLC45A1', 'SLC46A1', 'SLC47A1', 'SLC48A1', 'SLC49A1', 'SLC50A1',
                  'ABCG2', 'ABCB1', 'ABCC1', 'ABCD1', 'ABCD2', 'ABCD3', 'ABCD4',
                  'ATP5ME', 'ATP5A1', 'ATP5B', 'ATP5C1', 'ATP5D', 'ATP5E', 'ATP5F1', 'ATP5G1', 'ATP5G2', 'ATP5G3', 'ATP5H', 'ATP5I', 'ATP5J', 'ATP5J2', 'ATP5K', 'ATP5L', 'ATP5O', 'ATP5S', 'ATP6V0A1', 'ATP6V0A2', 'ATP6V0A4', 'ATP6V0B', 'ATP6V0C', 'ATP6V0D1', 'ATP6V0D2', 'ATP6V0E1', 'ATP6V0E2', 'ATP6V1A', 'ATP6V1B1', 'ATP6V1B2', 'ATP6V1C1', 'ATP6V1C2', 'ATP6V1D', 'ATP6V1E1', 'ATP6V1E2', 'ATP6V1F', 'ATP6V1G1', 'ATP6V1G2', 'ATP6V1G3', 'ATP6V1H']
    },
    # Chromatin Remodeling
    'Chromatin_Remodeling': {
        'patterns': ['CHD', 'SMARCA', 'ARID', 'BRG1', 'BAF', 'BRM', 'HDAC', 'HAT1'],
        'genes': ['CHD1', 'CHD2', 'CHD3', 'CHD4', 'CHD5', 'CHD6', 'CHD7', 'CHD8', 'CHD9', 'SMARCA4', 'SMARCA2', 'ARID1A', 'ARID1B', 'ARID2', 'ARID3A', 'ARID3B', 'ARID4A', 'ARID4B', 'ARID5A', 'ARID5B']
    },
    # Protein Scaffolding
    'Protein_Scaffolding': {
        'patterns': ['AKAP', 'MAP', 'SCAF', 'ANK', 'SHANK'],
        'genes': ['AKAP9', 'AKAP1', 'AKAP2', 'AKAP3', 'AKAP4', 'AKAP5', 'AKAP6', 'AKAP7', 'AKAP8', 'AKAP10', 'AKAP11', 'AKAP12', 'AKAP13', 'AKAP14', 'MAP2', 'MAP4', 'SHANK1', 'SHANK2', 'SHANK3']
    },
    # Transcription
    'Transcription': {
        'patterns': ['FOX', 'MYC', 'STAT', 'JUN', 'FOS', 'NFKB', 'NFKB1', 'NFKB2', 'RELA', 'RELB', 'CREB', 'ATF', 'SP1', 'SP2', 'SP3', 'SP4', 'GATA', 'ETS', 'RUNX', 'TCF', 'LEF'],
        'genes': ['FOXC1', 'FOXC2', 'FOXO1', 'FOXO3', 'FOXO4', 'FOXP1', 'FOXP2', 'FOXP3', 'FOXP4', 'MYC', 'MYCN', 'MYCL', 'STAT1', 'STAT2', 'STAT3', 'STAT4', 'STAT5A', 'STAT5B', 'STAT6', 'JUN', 'JUNB', 'JUND', 'FOS', 'FOSB', 'FOSL1', 'FOSL2']
    },
    # RNA Processing
    'RNA_Processing': {
        'patterns': ['SNRNP', 'SNRPA', 'SNRPB', 'RBP', 'HNRNP', 'SRSF', 'SF3', 'U2AF', 'PRPF', 'SNRP'],
        'genes': ['SNRNP70', 'SNRPA', 'SNRPB1', 'SNRPB2', 'SNRPC', 'SNRPD1', 'SNRPD2', 'SNRPD3', 'SNRPE', 'SNRPF', 'SNRPG', 'RBP1', 'RBP2', 'RBP3', 'RBP4', 'RBP5', 'RBP6', 'RBP7', 'RBP8', 'RBP9', 'RBP10', 'HNRNPA1', 'HNRNPA2B1', 'HNRNPA3', 'HNRNPB1', 'HNRNPC', 'HNRNPD', 'HNRNPF', 'HNRNPH1', 'HNRNPH2', 'HNRNPH3', 'HNRNPK', 'HNRNPL', 'HNRNPM', 'HNRNPR', 'HNRNPU']
    },
    # DNA Repair
    'DNA_Repair': {
        'patterns': ['MGMT', 'BRCA', 'PARP', 'XRCC', 'RAD', 'ERCC', 'MSH', 'MLH', 'PMS', 'MUTYH', 'OGG1', 'APE1', 'APEX1'],
        'genes': ['MGMT', 'BRCA1', 'BRCA2', 'PARP1', 'PARP2', 'PARP3', 'PARP4', 'XRCC1', 'XRCC2', 'XRCC3', 'XRCC4', 'XRCC5', 'XRCC6', 'RAD1', 'RAD9', 'RAD17', 'RAD18', 'RAD21', 'RAD23A', 'RAD23B', 'RAD50', 'RAD51', 'RAD52', 'RAD54', 'ERCC1', 'ERCC2', 'ERCC3', 'ERCC4', 'ERCC5', 'ERCC6', 'ERCC8']
    },
    # Metabolism
    'Metabolism': {
        'patterns': ['LDH', 'LDHA', 'LDHB', 'GAPDH', 'PKM', 'ENO', 'ALDO', 'TPI', 'PGK', 'PGAM', 'PFK', 'HK', 'GLUT', 'GLUD', 'GLUL', 'GLYAT', 'ACO', 'IDH', 'SDH', 'FH', 'MDH', 'CS', 'ACLY', 'ACACA', 'FASN', 'SCD', 'FADS'],
        'genes': ['LDHA', 'LDHB', 'LDHC', 'LDHD', 'GAPDH', 'PKM', 'PKM2', 'ENO1', 'ENO2', 'ENO3', 'ALDOA', 'ALDOB', 'ALDOC', 'TPI1', 'PGK1', 'PGK2', 'PGAM1', 'PGAM2', 'PFKM', 'PFKL', 'PFKP', 'HK1', 'HK2', 'HK3', 'GLUT1', 'GLUT2', 'GLUT3', 'GLUT4']
    },
    # Endocytosis
    'Endocytosis': {
        'patterns': ['EHD', 'CLTC', 'CLTA', 'AP2', 'AP1', 'AP3', 'AP4', 'DAB2', 'PICALM', 'EPS15'],
        'genes': ['EHD1', 'EHD2', 'EHD3', 'EHD4', 'CLTC', 'CLTA', 'CLTB', 'AP2A1', 'AP2A2', 'AP2B1', 'AP2M1', 'AP2S1', 'AP1B1', 'AP1G1', 'AP1G2', 'AP1M1', 'AP1M2', 'AP1S1', 'AP1S2', 'AP1S3', 'AP3B1', 'AP3B2', 'AP3D1', 'AP3M1', 'AP3M2', 'AP3S1', 'AP3S2', 'AP4B1', 'AP4E1', 'AP4M1', 'AP4S1']
    },
    # Protein Folding
    'Protein_Folding': {
        'patterns': ['HSP', 'DNAJ', 'PDIA', 'PPIA', 'PPIG', 'PPIB', 'PPIC', 'PPID', 'PPIE', 'PPIF', 'PPIH', 'PPIL1', 'PPIL2', 'PPIL3', 'PPIL4', 'PPIL5', 'PPIL6', 'CANX', 'CALR', 'PDIA3', 'PDIA4', 'PDIA5', 'PDIA6'],
        'genes': ['HSP90AA1', 'HSP90AB1', 'HSP90B1', 'HSPA1A', 'HSPA1B', 'HSPA2', 'HSPA4', 'HSPA5', 'HSPA6', 'HSPA7', 'HSPA8', 'HSPA9', 'HSPA12A', 'HSPA12B', 'HSPA13', 'HSPA14', 'HSPB1', 'HSPB2', 'HSPB3', 'HSPB4', 'HSPB5', 'HSPB6', 'HSPB7', 'HSPB8', 'HSPB9', 'HSPB10', 'HSPB11', 'DNAJA1', 'DNAJA2', 'DNAJA3', 'DNAJA4', 'DNAJB1', 'DNAJB2', 'DNAJB3', 'DNAJB4', 'DNAJB5', 'DNAJB6', 'DNAJB7', 'DNAJB8', 'DNAJB9', 'DNAJB10', 'DNAJB11', 'DNAJB12', 'DNAJB13', 'DNAJB14', 'DNAJC1', 'DNAJC2', 'DNAJC3', 'DNAJC4', 'DNAJC5', 'DNAJC6', 'DNAJC7', 'DNAJC8', 'DNAJC9', 'DNAJC10', 'DNAJC11', 'DNAJC12', 'DNAJC13', 'DNAJC14', 'DNAJC15', 'DNAJC16', 'DNAJC17', 'DNAJC18', 'DNAJC19', 'DNAJC20', 'DNAJC21', 'DNAJC22', 'DNAJC23', 'DNAJC24', 'DNAJC25', 'DNAJC26', 'DNAJC27', 'DNAJC28', 'DNAJC29', 'DNAJC30', 'PPIA', 'PPIB', 'PPIC', 'PPID', 'PPIE', 'PPIF', 'PPIG', 'PPIH', 'PPIL1', 'PPIL2', 'PPIL3', 'PPIL4', 'PPIL5', 'PPIL6']
    }
}

def assign_pathway(gene_symbol):
    """Assign pathway based on gene symbol with priority order"""
    if pd.isna(gene_symbol) or not isinstance(gene_symbol, str):
        return None
    
    gene_upper = gene_symbol.upper().strip()
    
    # Check each pathway in order (more specific first)
    for pathway, criteria in PATHWAY_MAPPING.items():
        # Check specific genes first (exact match)
        if gene_upper in [g.upper().strip() for g in criteria['genes']]:
            return pathway
        # Then check patterns
        for pattern in criteria['patterns']:
            if pattern.upper() in gene_upper:
                return pathway
    
    return None

# Assign pathways
df['functional_pathway'] = df['gene_symbol'].apply(assign_pathway)

# For genes that might be in multiple categories, use additional logic
# Check gene names/display names for additional clues
def enhance_pathway_assignment(row):
    """Enhance pathway assignment using additional gene information"""
    if pd.notna(row.get('functional_pathway')):
        return row['functional_pathway']
    
    gene_symbol = str(row.get('gene_symbol', '')).upper()
    display_name = str(row.get('display_name', '')).upper()
    gene_name = str(row.get('gene_name', '')).upper()
    
    # Check for ribosomal in display name
    if 'RIBOSOM' in display_name or 'RIBOSOM' in gene_name:
        return 'Ribosome/Translation'
    
    # Check for ECM in display name
    if 'DECORIN' in display_name or 'FIBROMODULIN' in display_name:
        return 'Extracellular_Matrix'
    
    # Check for specific known functions
    known_functions = {
        'C6ORF62': 'Chromatin_Remodeling',  # Often involved in chromatin
        'ADIRF': 'Transcription',  # Adipogenesis regulatory factor
        'CD9': 'Cell_Adhesion',  # Tetraspanin, cell adhesion
        'CPE': 'Metabolism',  # Carboxypeptidase E, metabolism
        'SIK2': 'Metabolism',  # Salt-inducible kinase 2
        'MEAF6': 'Transcription',  # MYST/Esa1 associated factor 6
        'CPQ': 'Metabolism',  # Carboxypeptidase Q
        'COX7A2': 'Metabolism',  # Cytochrome c oxidase subunit 7A2
        'OAZ1': 'Metabolism',  # Ornithine decarboxylase antizyme 1
    }
    
    if gene_symbol in known_functions:
        return known_functions[gene_symbol]
    
    return None

# Apply enhanced assignment
df['functional_pathway'] = df.apply(enhance_pathway_assignment, axis=1)

# Top 20 analysis
top20 = df.head(20).copy()

print(f"\n1. TOP 20 TARGETS WITH PATHWAY ASSIGNMENTS:")
print("-" * 80)
for idx, row in top20.iterrows():
    pathway = row['functional_pathway'] if pd.notna(row['functional_pathway']) else 'Unannotated'
    print(f"  {idx+1:2}. {row.get('gene_symbol', 'N/A'):10s} - {pathway}")

# Count pathway distribution
top20_pathway_counts = top20['functional_pathway'].value_counts()
print(f"\n2. PATHWAY DISTRIBUTION IN TOP 20:")
print("-" * 80)
for pathway, count in top20_pathway_counts.items():
    if pd.notna(pathway):
        print(f"  {pathway}: {count} targets ({100*count/20:.0f}%)")

annotated_count = top20['functional_pathway'].notna().sum()
print(f"\n  Total annotated: {annotated_count}/20 ({100*annotated_count/20:.0f}%)")
print(f"  Claimed: 19/20 (95%)")

# Ribosomal proteins
ribosomal_in_top20 = top20[top20['functional_pathway'] == 'Ribosome/Translation']
print(f"\n3. RIBOSOMAL PROTEINS IN TOP 20:")
print("-" * 80)
print(f"  Found: {len(ribosomal_in_top20)} (claimed: 7, 35%)")
if len(ribosomal_in_top20) > 0:
    print(f"    Genes: {', '.join(ribosomal_in_top20['gene_symbol'].tolist())}")

# Pathway-score relationships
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
    print(f"    Number of targets: {len(ecm_ca)}")
    print(f"    Targets: {', '.join(ecm_ca['gene_symbol'].head(10).tolist())}")

# Extracellular Matrix alone
ecm = df[df['functional_pathway'] == 'Extracellular_Matrix']
if len(ecm) > 0:
    ecm_ensemble = ecm['combined_car_t_score'].mean()
    ecm_clonality = ecm['clonality'].mean()
    print(f"\n  Extracellular Matrix (alone):")
    print(f"    Mean ensemble score: {ecm_ensemble:.1f} (claimed: 36.8)")
    print(f"    Mean clonality: {ecm_clonality:.1f}% (claimed: 34.4%)")
    print(f"    Number of targets: {len(ecm)}")
    print(f"    Targets: {', '.join(ecm['gene_symbol'].tolist())}")

# Unique pathway categories
all_pathways = df['functional_pathway'].dropna().unique()
print(f"\n5. UNIQUE PATHWAY CATEGORIES (all targets):")
print("-" * 80)
print(f"  Total unique categories: {len(all_pathways)}")
print(f"  Claimed: 12 distinct functional categories")
print(f"  Categories: {', '.join(sorted(all_pathways))}")

# Save
output_file = project_root / 'results' / 'tables' / 'ranked_car_t_targets_pathway_annotated.csv'
df.to_csv(output_file, index=False)
print(f"\n[SUCCESS] Pathway-annotated data saved to: {output_file}")

print("\n" + "="*80)
print("PATHWAY ANNOTATION COMPLETE")
print("="*80)













