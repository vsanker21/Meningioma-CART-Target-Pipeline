"""
Summarize Multi-Dataset Validation Results
"""
import sys
from pathlib import Path
import pandas as pd
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config

config = load_config()
project_root_path = Path(config.get('project_root', project_root))
tables_dir = project_root_path / config['output']['tables_dir']

# Load results
overlap = pd.read_csv(tables_dir / 'cross_dataset_overlap_analysis.csv', index_col=0)
consensus = pd.read_csv(tables_dir / 'consensus_targets_across_datasets.csv')

print("="*80)
print("MULTI-DATASET VALIDATION SUMMARY")
print("="*80)
print(f"\nDatasets Analyzed: 4")
print(f"Pairwise Comparisons: {len(overlap)}")
print(f"\nOverlap Statistics:")
print(f"  Average Overlap: {overlap['overlap_percentage'].mean():.1f}%")
print(f"  Min Overlap: {overlap['overlap_percentage'].min():.1f}%")
print(f"  Max Overlap: {overlap['overlap_percentage'].max():.1f}%")
print(f"\nRank Correlation Statistics:")
print(f"  Average Spearman r: {overlap['spearman_r'].mean():.3f}")
print(f"  Min Spearman r: {overlap['spearman_r'].min():.3f}")
print(f"  Max Spearman r: {overlap['spearman_r'].max():.3f}")
print(f"\nConsensus Targets:")
print(f"  100% consensus: {len(consensus[consensus['frequency_percentage'] == 100.0])} targets")
print(f"  Top 5 Consensus Targets:")
for idx, (_, row) in enumerate(consensus.head(5).iterrows(), 1):
    print(f"    {idx}. {row['gene_symbol']}: {row['frequency']}/4 datasets ({row['frequency_percentage']:.0f}%)")
print("\n" + "="*80)

