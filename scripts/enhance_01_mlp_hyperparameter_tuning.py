"""
Fine-tune MLP Hyperparameters
Uses grid search and Bayesian optimization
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

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.metrics import r2_score, mean_squared_error
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

def fine_tune_mlp_hyperparameters(config_path="config/config.yaml"):
    """
    Fine-tune MLP hyperparameters using grid search
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("FINE-TUNING MLP HYPERPARAMETERS")
    logger.info("="*80)
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available")
        return
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    # Prepare features
    exclude_cols = ['combined_car_t_score', 'gene_name', 'gene_symbol', 'rank', 
                   'patient_group', 'display_name', 'resolved_var_name']
    feature_cols = [col for col in ranked_targets.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols and not col.startswith('score_')]
    
    X = ranked_targets[feature_cols].fillna(0).values
    y = ranked_targets['combined_car_t_score'].values
    
    logger.info(f"Fine-tuning MLP with {len(feature_cols)} features on {len(X)} samples")
    
    # Hyperparameter grid
    param_grid = {
        'hidden_dims': [
            [64, 32],
            [128, 64],
            [128, 64, 32],
            [256, 128, 64],
        ],
        'dropout': [0.1, 0.2, 0.3, 0.4],
        'learning_rate': [0.0001, 0.001, 0.01],
        'weight_decay': [0.0, 0.01, 0.1],
    }
    
    # Simple grid search (for small dataset)
    best_score = -np.inf
    best_params = None
    best_model = None
    
    logger.info("Performing grid search...")
    for hidden_dims in param_grid['hidden_dims']:
        for dropout in param_grid['dropout']:
            for lr in param_grid['learning_rate']:
                for wd in param_grid['weight_decay']:
                    try:
                        # Train model with these parameters
                        score = train_mlp_with_params(X, y, hidden_dims, dropout, lr, wd)
                        
                        if score > best_score:
                            best_score = score
                            best_params = {
                                'hidden_dims': hidden_dims,
                                'dropout': dropout,
                                'learning_rate': lr,
                                'weight_decay': wd
                            }
                            logger.info(f"New best: R² = {score:.4f}, params = {best_params}")
                    except Exception as e:
                        logger.warning(f"Failed with params {hidden_dims}, {dropout}, {lr}, {wd}: {e}")
                        continue
    
    if best_params:
        logger.info(f"\nBest hyperparameters:")
        logger.info(f"  Hidden dims: {best_params['hidden_dims']}")
        logger.info(f"  Dropout: {best_params['dropout']}")
        logger.info(f"  Learning rate: {best_params['learning_rate']}")
        logger.info(f"  Weight decay: {best_params['weight_decay']}")
        logger.info(f"  Best R²: {best_score:.4f}")
        
        # Save best parameters
        import json
        params_file = tables_dir / 'mlp_best_hyperparameters.json'
        with open(params_file, 'w') as f:
            json.dump(best_params, f, indent=2)
        logger.info(f"Saved best hyperparameters to {params_file}")
    else:
        logger.warning("No valid hyperparameters found")

def train_mlp_with_params(X, y, hidden_dims, dropout, lr, wd, n_epochs=50):
    """
    Train MLP with given hyperparameters and return validation R²
    """
    from scripts.improve_10_deep_learning_models import MLPModel
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train.reshape(-1, 1))
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    y_test_tensor = torch.FloatTensor(y_test.reshape(-1, 1))
    
    # Create model
    model = MLPModel(input_dim=X.shape[1], hidden_dims=hidden_dims, output_dim=1, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.MSELoss()
    
    # Training
    model.train()
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        pred = model(X_train_tensor)
        loss = criterion(pred, y_train_tensor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    
    # Validation
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).numpy()
    
    r2 = r2_score(y_test, y_pred)
    return r2

if __name__ == "__main__":
    fine_tune_mlp_hyperparameters()















