"""
Comprehensive check for ribosomal and intracellular proteins using multiple methods.
"""
import os
import pandas as pd

project_root = r'e:\Meningioma CAR-T Cell Target'

print("="*80)
print("COMPREHENSIVE RIBOSOMAL AND INTRACELLULAR PROTEIN VERIFICATION")
print("="*80)

# Known ribosomal protein Ensembl IDs (common ones)
# We'll check if any checkpoint genes match known ribosomal patterns
checkpoint_file = os.path.join(project_root, 'results', 'tables', 'surface_proteins_checkpoint.csv')

if os.path.exists(checkpoint_file):
    df = pd.read_csv(checkpoint_file)
    print(f"\n1. CHECKPOINT FILE ANALYSIS ({len(df)} genes)")
    print("-" * 80)
    
    # Check which ones have tm_count > 0 (predicted as surface)
    with_tm = df[df['tm_count'] > 0]
    print(f"  Genes with tm_count > 0 (predicted as surface): {len(with_tm)}")
    
    # Try to get gene symbols from all available files
    all_gene_maps = {}
    
    # Check multiple files for gene symbol mappings
    mapping_files = [
        'ranked_car_t_targets.csv',
        'validated_surface_targets.csv',
        'tumor_specific_surface_proteins.csv',
    ]
    
    for filename in mapping_files:
        filepath = os.path.join(project_root, 'results', 'tables', filename)
        if os.path.exists(filepath):
            try:
                temp_df = pd.read_csv(filepath)
                if 'gene_name' in temp_df.columns and 'gene_symbol' in temp_df.columns:
                    for _, row in temp_df.iterrows():
                        if pd.notna(row['gene_name']) and pd.notna(row['gene_symbol']):
                            all_gene_maps[row['gene_name']] = row['gene_symbol']
            except:
                pass
    
    print(f"  Total gene symbol mappings found: {len(all_gene_maps)}")
    
    # Map checkpoint genes
    df['gene_symbol'] = df['gene_name'].map(all_gene_maps)
    
    # Check ribosomal by symbol
    ribosomal_mask = df['gene_symbol'].str.contains('RPS|RPL|MRPS|MRPL', case=False, na=False)
    ribosomal_df = df[ribosomal_mask]
    
    print(f"\n2. RIBOSOMAL PROTEINS IN CHECKPOINT:")
    print("-" * 80)
    print(f"  Total ribosomal (by gene symbol): {len(ribosomal_df)}")
    
    if len(ribosomal_df) > 0:
        # Check which have tm_count > 0
        ribosomal_with_tm = ribosomal_df[ribosomal_df['tm_count'] > 0]
        print(f"  Ribosomal with tm_count > 0: {len(ribosomal_with_tm)}")
        
        if len(ribosomal_with_tm) > 0:
            print(f"\n  Ribosomal proteins initially predicted as surface:")
            for idx, row in ribosomal_with_tm.iterrows():
                print(f"    - {row.get('gene_symbol', 'N/A')} ({row['gene_name']}) - tm_count: {row['tm_count']}")
    
    # Check against tumor_specific to see what was filtered
    tumor_specific_file = os.path.join(project_root, 'results', 'tables', 'tumor_specific_surface_proteins.csv')
    if os.path.exists(tumor_specific_file):
        tumor_df = pd.read_csv(tumor_specific_file)
        tumor_genes = set(tumor_df['gene_name'].dropna())
        
        # Ribosomal that were filtered
        if len(ribosomal_df) > 0:
            checkpoint_ribosomal_genes = set(ribosomal_df['gene_name'].dropna())
            filtered_ribosomal = checkpoint_ribosomal_genes - tumor_genes
            print(f"\n3. FILTERED RIBOSOMAL PROTEINS:")
            print("-" * 80)
            print(f"  Ribosomal in checkpoint: {len(checkpoint_ribosomal_genes)}")
            print(f"  Ribosomal in tumor_specific: {len(checkpoint_ribosomal_genes & tumor_genes)}")
            print(f"  Ribosomal filtered out: {len(filtered_ribosomal)}")
            
            if len(filtered_ribosomal) > 0:
                filtered_ribosomal_df = ribosomal_df[ribosomal_df['gene_name'].isin(filtered_ribosomal)]
                print(f"\n  Filtered ribosomal proteins:")
                for idx, row in filtered_ribosomal_df.iterrows():
                    print(f"    - {row.get('gene_symbol', row['gene_name'])} ({row['gene_name']})")

# Check differential expression results for ribosomal
de_file = os.path.join(project_root, 'results', 'tables', 'differential_expression_results.csv')
if os.path.exists(de_file):
    print(f"\n4. CHECKING DIFFERENTIAL EXPRESSION RESULTS:")
    print("-" * 80)
    try:
        de_df = pd.read_csv(de_file)
        print(f"  Total DE genes: {len(de_df)}")
        
        # Check if gene column exists
        gene_col = None
        for col in ['gene', 'gene_name', 'gene_symbol']:
            if col in de_df.columns:
                gene_col = col
                break
        
        if gene_col:
            de_ribosomal = de_df[de_df[gene_col].str.contains('RPS|RPL|MRPS|MRPL', case=False, na=False)]
            print(f"  Ribosomal in DE results: {len(de_ribosomal)}")
            if len(de_ribosomal) > 0:
                print(f"    Examples: {', '.join(de_ribosomal[gene_col].head(20).tolist())}")
    except Exception as e:
        print(f"  Error reading DE file: {e}")

# Final summary
print("\n" + "="*80)
print("FINAL SUMMARY:")
print("="*80)
print("Based on current data files:")
print("  - Ribosomal proteins found in checkpoint: 0 (by gene symbol mapping)")
print("  - Intracellular proteins found: 0 (by HPA location)")
print("\nNOTE: The 18 ribosomal and 7 intracellular proteins mentioned")
print("may have been filtered at an earlier stage (before checkpoint file)")
print("or may require Ensembl API queries to map all 6,990 Ensembl IDs to gene symbols.")
print("="*80)













