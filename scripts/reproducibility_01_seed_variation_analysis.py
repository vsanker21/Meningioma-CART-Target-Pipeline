"""
Reproducibility Analysis
Seed variation analysis and code reproducibility check
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

try:
    import xgboost as xgb
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

def seed_variation_analysis(X, y, n_seeds=20):
    """
    Analyze model performance across different random seeds
    """
    logger = setup_logger()
    logger.info(f"Analyzing seed variation with {n_seeds} different seeds...")
    
    seeds = list(range(42, 42 + n_seeds))
    r2_scores = []
    top_targets_list = []
    
    for seed in seeds:
        # Split with different seed
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed
        )
        
        # Train model
        if ML_AVAILABLE:
            model = xgb.XGBRegressor(n_estimators=100, random_state=seed)
        else:
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=100, random_state=seed)
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        r2_scores.append(r2)
        
        # Get top 5 targets
        if hasattr(model, 'feature_importances_'):
            feature_importance = model.feature_importances_
            top_indices = np.argsort(feature_importance)[-5:][::-1]
            top_targets = [X.columns[idx] for idx in top_indices]
            top_targets_list.append(top_targets)
    
    # Calculate statistics
    results = {
        'r2_mean': np.mean(r2_scores),
        'r2_std': np.std(r2_scores),
        'r2_min': np.min(r2_scores),
        'r2_max': np.max(r2_scores),
        'r2_cv': np.std(r2_scores) / np.mean(r2_scores) if np.mean(r2_scores) > 0 else 0,  # Coefficient of variation
    }
    
    logger.info(f"\nSeed Variation Results:")
    logger.info(f"  R²: {results['r2_mean']:.4f} ± {results['r2_std']:.4f}")
    logger.info(f"  Range: [{results['r2_min']:.4f}, {results['r2_max']:.4f}]")
    logger.info(f"  Coefficient of Variation: {results['r2_cv']:.4f}")
    
    # Top targets stability
    if top_targets_list:
        from collections import Counter
        all_targets = [target for targets in top_targets_list for target in targets]
        target_counts = Counter(all_targets)
        results['top_targets_stability'] = dict(target_counts.most_common(10))
        
        logger.info(f"\nTop Targets Stability (across {n_seeds} seeds):")
        for target, count in list(target_counts.most_common(10)):
            logger.info(f"  {target}: {count}/{n_seeds} ({count/n_seeds*100:.1f}%)")
    
    return results

def code_reproducibility_check(config_path="config/config.yaml"):
    """
    Check code reproducibility
    """
    logger = setup_logger()
    logger.info("Checking code reproducibility...")
    
    # Check for seed setting
    seed_usage = {
        'numpy_seed_set': False,
        'random_seed_set': False,
        'sklearn_seed_set': False,
    }
    
    # Check config for seed settings
    config = load_config(config_path)
    if 'random_seed' in config or 'seed' in config:
        seed_usage['config_seed'] = True
    
    # Check scripts for seed usage
    scripts_dir = project_root / 'scripts'
    seed_patterns = ['random_state', 'random_seed', 'np.random.seed', 'random.seed']
    
    seed_found = False
    for script_file in scripts_dir.glob('*.py'):
        try:
            content = script_file.read_text()
            if any(pattern in content for pattern in seed_patterns):
                seed_found = True
                break
        except:
            pass
    
    seed_usage['scripts_have_seeds'] = seed_found
    
    logger.info("\nReproducibility Check:")
    logger.info(f"  Seed settings in config: {seed_usage.get('config_seed', False)}")
    logger.info(f"  Seed settings in scripts: {seed_usage['scripts_have_seeds']}")
    
    return seed_usage

def perform_reproducibility_analysis(config_path="config/config.yaml"):
    """
    Perform comprehensive reproducibility analysis
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("REPRODUCIBILITY ANALYSIS")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    # Prepare features
    exclude_cols = ['combined_car_t_score', 'gene_name', 'gene_symbol', 'rank', 
                   'display_name', 'resolved_var_name']
    feature_cols = [col for col in ranked_targets.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols and not col.startswith('score_')]
    
    X = ranked_targets[feature_cols].fillna(0)
    y = ranked_targets['combined_car_t_score']
    
    logger.info(f"Features: {len(feature_cols)}, Samples: {len(X)}")
    
    # 1. Seed variation analysis
    seed_results = seed_variation_analysis(X, y, n_seeds=20)
    
    # 2. Code reproducibility check
    code_check = code_reproducibility_check(config_path)
    
    # Save results
    import json
    results = {
        'seed_variation': {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                          for k, v in seed_results.items()},
        'code_reproducibility': code_check
    }
    
    results_file = tables_dir / 'reproducibility_analysis.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"\nSaved reproducibility analysis to {results_file}")
    
    # Create Dockerfile for containerization
    logger.info("\nCreating Dockerfile for containerization...")
    dockerfile_content = """# Dockerfile for CAR-T Target Discovery Pipeline
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Set environment variables for reproducibility
ENV PYTHONHASHSEED=0
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8

# Run pipeline
CMD ["python", "scripts/main_pipeline.py"]
"""
    
    dockerfile_path = project_root_path / 'Dockerfile'
    dockerfile_path.write_text(dockerfile_content)
    logger.info(f"Created Dockerfile: {dockerfile_path}")
    
    # Create requirements.txt if not exists
    requirements_file = project_root_path / 'requirements.txt'
    if not requirements_file.exists():
        requirements_content = """pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
lightgbm>=3.3.0
scanpy>=1.9.0
anndata>=0.8.0
matplotlib>=3.4.0
seaborn>=0.11.0
scipy>=1.7.0
requests>=2.26.0
tqdm>=4.62.0
shap>=0.40.0
torch>=1.11.0
torch-geometric>=2.0.0
networkx>=2.6.0
"""
        requirements_file.write_text(requirements_content)
        logger.info(f"Created requirements.txt: {requirements_file}")
    
    return results

if __name__ == "__main__":
    perform_reproducibility_analysis()















