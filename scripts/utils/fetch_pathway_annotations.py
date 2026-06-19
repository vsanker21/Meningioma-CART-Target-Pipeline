"""
Utility to fetch pathway and functional annotations for genes
Uses g:Profiler API and other resources to get pathway information
"""
import requests
import time
import pandas as pd
from typing import List, Dict, Optional
from pathlib import Path


def fetch_gprofiler_pathways(gene_symbols: List[str], organism: str = 'hsapiens') -> Dict[str, List[str]]:
    """
    Fetch pathway annotations from g:Profiler API
    
    Parameters
    ----------
    gene_symbols : List[str]
        List of gene symbols
    organism : str
        Organism code (default: 'hsapiens' for human)
        
    Returns
    -------
    Dict[str, List[str]]
        Dictionary mapping gene symbols to pathway names
    """
    gene_to_pathways = {}
    
    # g:Profiler API endpoint
    url = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
    
    # Query in batches to avoid rate limits
    batch_size = 50
    for i in range(0, len(gene_symbols), batch_size):
        batch = gene_symbols[i:i+batch_size]
        
        payload = {
            'organism': organism,
            'query': batch,
            'sources': ['KEGG', 'REAC', 'GO:BP', 'GO:MF', 'GO:CC'],  # KEGG, Reactome, Gene Ontology
            'no_evidences': False,
            'all_results': False,
            'ordered': False,
            'significant': True,
            'user_threshold': 0.05,
            'numeric_namespace': 'ENTREZGENE_ACC'
        }
        
        try:
            response = requests.post(url, json=payload, timeout=30)
            if response.status_code == 200:
                data = response.json()
                
                # Parse results
                if 'result' in data:
                    for item in data['result']:
                        # Get gene symbols from intersection
                        if 'intersections' in item:
                            for intersection in item['intersections']:
                                for gene_symbol in intersection:
                                    gene_symbol_upper = gene_symbol.upper()
                                    pathway_name = item.get('name', '')
                                    
                                    if gene_symbol_upper not in gene_to_pathways:
                                        gene_to_pathways[gene_symbol_upper] = []
                                    
                                    if pathway_name and pathway_name not in gene_to_pathways[gene_symbol_upper]:
                                        gene_to_pathways[gene_symbol_upper].append(pathway_name)
            
            # Rate limiting
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error fetching pathways for batch {i//batch_size + 1}: {e}")
            continue
    
    return gene_to_pathways


def categorize_pathways(pathway_name: str) -> Optional[str]:
    """
    Categorize pathways into broad functional categories
    
    Parameters
    ----------
    pathway_name : str
        Pathway name from database
        
    Returns
    -------
    Optional[str]
        Category name or None
    """
    pathway_upper = pathway_name.upper()
    
    # Ribosome and translation
    if any(term in pathway_upper for term in ['RIBOSOM', 'TRANSLATION', 'PROTEIN SYNTHESIS']):
        return 'RIBOSOME_TRANSLATION'
    
    # Metabolism
    if any(term in pathway_upper for term in ['METABOLISM', 'GLYCOLYSIS', 'GLUCOSE', 'LACTATE', 'LDHA']):
        return 'METABOLISM'
    
    # DNA/RNA processing
    if any(term in pathway_upper for term in ['RNA PROCESSING', 'SPLICING', 'SNRNP', 'SPLICEOSOME']):
        return 'RNA_PROCESSING'
    
    # Chromatin and histone
    if any(term in pathway_upper for term in ['CHROMATIN', 'HISTONE', 'NUCLEOSOME', 'H2AZ']):
        return 'CHROMATIN_REMODELING'
    
    # Extracellular matrix
    if any(term in pathway_upper for term in ['EXTRACELLULAR MATRIX', 'ECM', 'COLLAGEN', 'DCN', 'FMOD']):
        return 'EXTRACELLULAR_MATRIX'
    
    # Cell adhesion
    if any(term in pathway_upper for term in ['CELL ADHESION', 'INTEGRIN', 'ITGBL']):
        return 'CELL_ADHESION'
    
    # Transport
    if any(term in pathway_upper for term in ['TRANSPORT', 'SLC', 'SOLUTE CARRIER']):
        return 'TRANSPORT'
    
    # DNA repair
    if any(term in pathway_upper for term in ['DNA REPAIR', 'MGMT', 'METHYLGUANINE']):
        return 'DNA_REPAIR'
    
    # Transcription
    if any(term in pathway_upper for term in ['TRANSCRIPTION', 'FOXC', 'TRANSCRIPTION FACTOR']):
        return 'TRANSCRIPTION'
    
    # Protein folding
    if any(term in pathway_upper for term in ['PROTEIN FOLDING', 'CHAPERONE', 'CCT']):
        return 'PROTEIN_FOLDING'
    
    # Endocytosis
    if any(term in pathway_upper for term in ['ENDOCYTOSIS', 'EHD', 'ENDOCYTIC']):
        return 'ENDOCYTOSIS'
    
    # Scaffold/anchoring
    if any(term in pathway_upper for term in ['SCAFFOLD', 'ANCHOR', 'AKAP']):
        return 'PROTEIN_SCAFFOLDING'
    
    return None


def expand_pathway_mapping_from_targets(target_csv_path: str, output_path: Optional[str] = None) -> Dict[str, List[str]]:
    """
    Expand pathway mapping by fetching annotations for target genes
    
    Parameters
    ----------
    target_csv_path : str
        Path to CSV file with target genes (ensembl_id, gene_symbol)
    output_path : Optional[str]
        Path to save expanded mapping (default: None, returns dict only)
        
    Returns
    -------
    Dict[str, List[str]]
        Expanded gene to pathways mapping
    """
    # Read target genes
    targets_df = pd.read_csv(target_csv_path)
    gene_symbols = targets_df['gene_symbol'].dropna().unique().tolist()
    
    print(f"Fetching pathway annotations for {len(gene_symbols)} genes...")
    
    # Fetch from g:Profiler
    gene_to_pathways = fetch_gprofiler_pathways(gene_symbols)
    
    # Categorize pathways
    gene_to_categories = {}
    for gene_symbol, pathways in gene_to_pathways.items():
        categories = set()
        for pathway in pathways:
            category = categorize_pathways(pathway)
            if category:
                categories.add(category)
        if categories:
            gene_to_categories[gene_symbol] = list(categories)
    
    # Add manual annotations for known genes
    manual_annotations = {
        'RPS7': ['RIBOSOME_TRANSLATION'],
        'RPL28': ['RIBOSOME_TRANSLATION'],
        'RPL14': ['RIBOSOME_TRANSLATION'],
        'RPS4X': ['RIBOSOME_TRANSLATION'],
        'RPL12': ['RIBOSOME_TRANSLATION'],
        'RPS15': ['RIBOSOME_TRANSLATION'],
        'RPS16': ['RIBOSOME_TRANSLATION'],
        'SLC7A2': ['TRANSPORT'],
        'H2AZ1': ['CHROMATIN_REMODELING'],
        'AKAP9': ['PROTEIN_SCAFFOLDING'],
        'FOXC1': ['TRANSCRIPTION'],
        'C6ORF62': ['UNKNOWN'],  # Unknown function
        'SNRPD3': ['RNA_PROCESSING'],
        'DCN': ['EXTRACELLULAR_MATRIX'],
        'MGMT': ['DNA_REPAIR'],
        'LDHA': ['METABOLISM'],
        'ITGBL1': ['CELL_ADHESION'],
        'EHD1': ['ENDOCYTOSIS'],
        'FMOD': ['EXTRACELLULAR_MATRIX'],
        'CCT2': ['PROTEIN_FOLDING'],
    }
    
    # Merge manual annotations
    for gene_symbol, categories in manual_annotations.items():
        gene_symbol_upper = gene_symbol.upper()
        if gene_symbol_upper in gene_to_categories:
            # Merge categories
            existing = set(gene_to_categories[gene_symbol_upper])
            existing.update(categories)
            gene_to_categories[gene_symbol_upper] = list(existing)
        else:
            gene_to_categories[gene_symbol_upper] = categories
    
    if output_path:
        # Save to file
        output_df = pd.DataFrame([
            {'gene_symbol': gene, 'pathways': ', '.join(pathways)}
            for gene, pathways in gene_to_categories.items()
        ])
        output_df.to_csv(output_path, index=False)
        print(f"Saved expanded pathway mapping to {output_path}")
    
    return gene_to_categories


if __name__ == '__main__':
    # Example usage
    target_path = Path(__file__).parent.parent.parent / 'data' / 'external' / 'top_targets_ensembl_to_symbol.csv'
    output_path = Path(__file__).parent.parent.parent / 'data' / 'external' / 'expanded_pathway_mapping.csv'
    
    expanded = expand_pathway_mapping_from_targets(str(target_path), str(output_path))
    print(f"\nExpanded pathway mapping for {len(expanded)} genes:")
    for gene, pathways in expanded.items():
        print(f"  {gene}: {pathways}")


