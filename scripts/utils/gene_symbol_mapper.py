"""
Utility function to map Ensembl IDs to gene symbols across all results
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def load_ensembl_symbol_mapping(project_root=None):
    """
    Load Ensembl ID to gene symbol mapping
    
    Parameters
    ----------
    project_root : Path, optional
        Project root path. If None, will use default.
        
    Returns
    -------
    dict
        Dictionary mapping Ensembl IDs (with and without versions) to gene symbols
    """
    if project_root is None:
        project_root = Path(__file__).parent.parent.parent
    
    mapping_path = project_root / "data" / "external" / "ensembl_to_symbol_mapping.csv"
    
    if not mapping_path.exists():
        # Return empty dict if mapping file doesn't exist
        return {}
    
    try:
        mapping_df = pd.read_csv(mapping_path)
        
        # Create mapping from Ensembl ID to gene symbol
        id_to_symbol = {}
        
        for _, row in mapping_df.iterrows():
            ensembl_id = str(row['ensembl_id']).strip()
            gene_symbol = str(row['gene_symbol']).strip()
            
            if ensembl_id and gene_symbol and gene_symbol != 'nan':
                # Map full ID
                id_to_symbol[ensembl_id] = gene_symbol
                
                # Map base ID (without version)
                if '.' in ensembl_id:
                    base_id = ensembl_id.split('.')[0]
                    if base_id not in id_to_symbol:
                        id_to_symbol[base_id] = gene_symbol
                
                # Map uppercase versions
                id_to_symbol[ensembl_id.upper()] = gene_symbol
                if '.' in ensembl_id:
                    id_to_symbol[base_id.upper()] = gene_symbol
        
        return id_to_symbol
    except Exception as e:
        print(f"Warning: Could not load Ensembl mapping: {e}")
        return {}


def add_gene_symbols(df, gene_column='gene_name', symbol_column='gene_symbol', 
                     project_root=None, fallback_to_id=True):
    """
    Add gene symbols to a dataframe with Ensembl IDs
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with gene IDs
    gene_column : str
        Column name containing Ensembl IDs
    symbol_column : str
        Column name to add gene symbols to
    project_root : Path, optional
        Project root path
    fallback_to_id : bool
        If True, use Ensembl ID as symbol if mapping not found
        
    Returns
    -------
    pd.DataFrame
        DataFrame with gene_symbol column added
    """
    if df.empty or gene_column not in df.columns:
        return df
    
    id_to_symbol = load_ensembl_symbol_mapping(project_root)
    
    def map_symbol(ensembl_id):
        if pd.isna(ensembl_id):
            return None
        
        ensembl_id_str = str(ensembl_id).strip().upper()
        
        # Try direct match
        if ensembl_id_str in id_to_symbol:
            return id_to_symbol[ensembl_id_str]
        
        # Try base ID match
        if '.' in ensembl_id_str:
            base_id = ensembl_id_str.split('.')[0]
            if base_id in id_to_symbol:
                return id_to_symbol[base_id]
        
        # Fallback to ID if requested
        if fallback_to_id:
            return ensembl_id_str.split('.')[0] if '.' in ensembl_id_str else ensembl_id_str
        
        return None
    
    df = df.copy()
    df[symbol_column] = df[gene_column].apply(map_symbol)
    
    return df


def filter_ribosomal_proteins(df, gene_column='gene_name', symbol_column='gene_symbol'):
    """
    Filter out ribosomal proteins (RPS*, RPL*) from a dataframe
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with gene names
    gene_column : str
        Column name containing gene names
        
    Returns
    -------
    pd.DataFrame
        DataFrame with ribosomal proteins removed
    """
    if df.empty or gene_column not in df.columns:
        return df
    
    df = df.copy()
    
    ribosomal_prefixes = ('RPS', 'RPL', 'MRPS', 'MRPL')

    def _starts_with_ribosomal(value):
        if not isinstance(value, str):
            return False
        upper = value.strip().upper()
        return any(upper.startswith(prefix) for prefix in ribosomal_prefixes)

    gene_series = df[gene_column].astype(str) if gene_column in df.columns else pd.Series([], dtype=str)
    symbol_series = (
        df[symbol_column].astype(str) if symbol_column in df.columns else pd.Series([], dtype=str)
    )

    is_ribosomal = gene_series.apply(_starts_with_ribosomal)
    if not symbol_series.empty:
        is_ribosomal = is_ribosomal | symbol_series.apply(_starts_with_ribosomal)
    
    ribosomal_count = is_ribosomal.sum()
    if ribosomal_count > 0:
        print(f"Filtering out {ribosomal_count} ribosomal proteins (RPS*, RPL*)")
        df = df[~is_ribosomal].copy()
    
    return df


def get_display_name(row, gene_column='gene_name', symbol_column='gene_symbol'):
    """
    Get display name for a gene (symbol if available, otherwise ID)
    
    Parameters
    ----------
    row : pd.Series
        Row from dataframe
    gene_column : str
        Column with Ensembl ID
    symbol_column : str
        Column with gene symbol
        
    Returns
    -------
    str
        Display name (symbol(ID) or just ID)
    """
    gene_id = row.get(gene_column, '')
    gene_symbol = row.get(symbol_column, None)
    
    if pd.notna(gene_symbol) and gene_symbol and gene_symbol != str(gene_id):
        return f"{gene_symbol} ({gene_id})"
    
    return str(gene_id)


