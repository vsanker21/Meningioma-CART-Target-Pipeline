"""
Fix GNN Network Feature Integration
Investigates why GNN score has 0% weight and fixes the issue
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def diagnose_gnn_integration_issue(config_path="config/config.yaml"):
    """
    Diagnose why GNN score has 0% weight in ensemble
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("DIAGNOSING GNN INTEGRATION ISSUE")
    logger.info("="*80)
    
    project_root_path = Path(config.get('project_root', Path(__file__).parent.parent.parent))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load all relevant files
    ranked_file = tables_dir / 'ranked_car_t_targets.csv'
    gnn_file = tables_dir / 'gnn_target_predictions.csv'
    network_file = tables_dir / 'network_analysis_results.csv'
    ensemble_weights_file = tables_dir / 'optimal_ensemble_weights.csv'
    
    issues = []
    
    # Check 1: Does GNN file exist?
    if not gnn_file.exists():
        issues.append("GNN predictions file not found - GNN may not have been run")
        logger.warning("GNN predictions file not found")
    else:
        gnn_df = pd.read_csv(gnn_file)
        logger.info(f"GNN file found: {len(gnn_df)} predictions")
        
        # Check 2: Are GNN scores valid?
        # Handle different column names
        gnn_score_col = None
        for col in ['gnn_raw_score', 'gnn_score', 'score']:
            if col in gnn_df.columns:
                gnn_score_col = col
                break
        
        if gnn_score_col:
            gnn_scores = gnn_df[gnn_score_col]
            logger.info(f"GNN score stats: min={gnn_scores.min():.4f}, max={gnn_scores.max():.4f}, mean={gnn_scores.mean():.4f}, std={gnn_scores.std():.4f}")
            
            if gnn_scores.isna().all() or (gnn_scores == 0).all():
                issues.append("GNN scores are all NaN or zero")
            elif gnn_scores.std() < 0.01:
                issues.append("GNN scores have very low variance (std < 0.01) - not informative")
        else:
            issues.append("GNN file missing 'gnn_raw_score' column")
    
    # Check 3: Network analysis results
    if not network_file.exists():
        issues.append("Network analysis results file not found")
        logger.warning("Network analysis results file not found")
    else:
        network_df = pd.read_csv(network_file)
        logger.info(f"Network file found: {len(network_df)} results")
        
        if 'network_score' in network_df.columns:
            network_scores = network_df['network_score']
            logger.info(f"Network score stats: min={network_scores.min():.4f}, max={network_scores.max():.4f}, mean={network_scores.mean():.4f}")
            
            if network_scores.isna().all() or (network_scores == 0).all():
                issues.append("Network scores are all NaN or zero")
    
    # Check 4: Ensemble weights
    if ensemble_weights_file.exists():
        weights_df = pd.read_csv(ensemble_weights_file)
        logger.info("\nCurrent ensemble weights:")
        for _, row in weights_df.iterrows():
            logger.info(f"  {row['method']}: {row['weight']:.6f}")
            
            if 'network' in row['method'].lower() and row['weight'] < 0.01:
                issues.append(f"Network method '{row['method']}' has very low weight ({row['weight']:.6f})")
    
    # Check 5: Score correlation
    if ranked_file.exists() and gnn_file.exists():
        ranked_df = pd.read_csv(ranked_file)
        gnn_df = pd.read_csv(gnn_file)
        
        # Handle different column names
        gnn_gene_col = 'gene' if 'gene' in gnn_df.columns else 'gene_name'
        gnn_score_col = 'gnn_score' if 'gnn_score' in gnn_df.columns else ('gnn_raw_score' if 'gnn_raw_score' in gnn_df.columns else 'score')
        
        merged = ranked_df.merge(gnn_df[[gnn_gene_col, gnn_score_col]], 
                                left_on='gene_name', right_on=gnn_gene_col, how='left')
        
        if 'combined_car_t_score' in merged.columns and gnn_score_col in merged.columns:
            correlation = merged[['combined_car_t_score', gnn_score_col]].corr().iloc[0, 1]
            logger.info(f"\nCorrelation between original score and GNN score: {correlation:.4f}")
            
            if abs(correlation) > 0.95:
                issues.append(f"GNN scores highly correlated with original scores (r={correlation:.4f}) - may be redundant")
            elif abs(correlation) < 0.1:
                issues.append(f"GNN scores poorly correlated with original scores (r={correlation:.4f}) - may be noise")
    
    # Check 6: Scale mismatch
    if ranked_file.exists() and gnn_file.exists():
        ranked_df = pd.read_csv(ranked_file)
        gnn_df = pd.read_csv(gnn_file)
        
        # Handle different column names
        gnn_gene_col = 'gene' if 'gene' in gnn_df.columns else 'gene_name'
        gnn_score_col = 'gnn_score' if 'gnn_score' in gnn_df.columns else ('gnn_raw_score' if 'gnn_raw_score' in gnn_df.columns else 'score')
        
        merged = ranked_df.merge(gnn_df[[gnn_gene_col, gnn_score_col]], 
                                left_on='gene_name', right_on=gnn_gene_col, how='left')
        
        if 'combined_car_t_score' in merged.columns and gnn_score_col in merged.columns:
            orig_scale = merged['combined_car_t_score'].std()
            gnn_scale = merged[gnn_score_col].std()
            
            logger.info(f"\nScale comparison:")
            logger.info(f"  Original score std: {orig_scale:.4f}")
            logger.info(f"  GNN score std: {gnn_scale:.4f}")
            logger.info(f"  Ratio: {gnn_scale / (orig_scale + 1e-6):.4f}")
            
            if gnn_scale / (orig_scale + 1e-6) < 0.1:
                issues.append("GNN scores have much smaller scale than original scores - may be ignored by optimizer")
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("DIAGNOSIS SUMMARY")
    logger.info("="*80)
    
    if issues:
        logger.warning(f"Found {len(issues)} potential issues:")
        for i, issue in enumerate(issues, 1):
            logger.warning(f"  {i}. {issue}")
    else:
        logger.info("No obvious issues found - GNN integration may be working correctly")
    
    return issues

def fix_gnn_integration(config_path="config/config.yaml"):
    """
    Fix GNN integration issues
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("FIXING GNN INTEGRATION")
    logger.info("="*80)
    
    project_root_path = Path(config.get('project_root', Path(__file__).parent.parent.parent))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load files
    ranked_file = tables_dir / 'ranked_car_t_targets.csv'
    gnn_file = tables_dir / 'gnn_target_predictions.csv'
    
    if not ranked_file.exists():
        logger.error("Ranked targets file not found")
        return
    
    ranked_df = pd.read_csv(ranked_file)
    
    # Fix 1: Normalize GNN scores to match original score scale
    if gnn_file.exists():
        gnn_df = pd.read_csv(gnn_file)
        
        # Handle different column names
        gnn_score_col = 'gnn_score' if 'gnn_score' in gnn_df.columns else ('gnn_raw_score' if 'gnn_raw_score' in gnn_df.columns else 'score')
        
        if gnn_score_col in gnn_df.columns:
            # Normalize GNN scores to 0-100 scale (matching original scores)
            gnn_scores = gnn_df[gnn_score_col].fillna(0)
            
            if gnn_scores.std() > 0:
                # Min-max normalization to 0-100
                gnn_min = gnn_scores.min()
                gnn_max = gnn_scores.max()
                gnn_normalized = ((gnn_scores - gnn_min) / (gnn_max - gnn_min + 1e-6)) * 100
                
                gnn_df['gnn_score_normalized'] = gnn_normalized
                
                # Also create percentile-based score
                gnn_df['gnn_score_percentile'] = gnn_scores.rank(pct=True) * 100
                
                logger.info("Normalized GNN scores to 0-100 scale")
                logger.info(f"  Min-max normalized: min={gnn_normalized.min():.2f}, max={gnn_normalized.max():.2f}")
                logger.info(f"  Percentile-based: min={gnn_df['gnn_score_percentile'].min():.2f}, max={gnn_df['gnn_score_percentile'].max():.2f}")
                
                # Save updated GNN file
                gnn_df.to_csv(gnn_file, index=False)
                logger.info(f"Updated GNN file: {gnn_file}")
    
    # Fix 2: Add network features directly to ranked targets (not just scores)
    if gnn_file.exists():
        gnn_df = pd.read_csv(gnn_file)
        
        # Merge network features
        # Handle different column names
        gnn_gene_col = 'gene' if 'gene' in gnn_df.columns else 'gene_name'
        network_features = ['gnn_raw_score', 'gnn_score', 'gnn_score_normalized', 'gnn_score_percentile']
        available_features = [f for f in network_features if f in gnn_df.columns]
        
        if not available_features and 'gnn_score' in gnn_df.columns:
            available_features = ['gnn_score']
        
        if available_features:
            # Handle different column names
            gnn_gene_col = 'gene' if 'gene' in gnn_df.columns else 'gene_name'
            merge_cols = [gnn_gene_col] + available_features
            
            ranked_df = ranked_df.merge(
                gnn_df[merge_cols],
                left_on='gene_name',
                right_on=gnn_gene_col,
                how='left'
            )
            
            # Fill NaN with 0
            for feat in available_features:
                ranked_df[feat] = ranked_df[feat].fillna(0)
            
            logger.info(f"Added network features to ranked targets: {available_features}")
            
            # Save updated ranked targets
            ranked_df.to_csv(ranked_file, index=False)
            logger.info(f"Updated ranked targets file: {ranked_file}")
    
    logger.info("\n[OK] GNN integration fixes applied")

if __name__ == "__main__":
    issues = diagnose_gnn_integration_issue()
    if issues:
        fix_gnn_integration()
    else:
        print("\nNo issues found - GNN integration appears to be working correctly")

