"""
Improve MLP Model Performance
Fine-tune hyperparameters and improve training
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
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class ImprovedMLPModel(nn.Module):
    """
    Improved MLP model with better architecture
    """
    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=1, dropout=0.3):
        super(ImprovedMLPModel, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer (no activation for regression)
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        # Handle batch size = 1 (skip batch norm)
        if x.size(0) == 1:
            # Create a model without batch norm for single samples
            return self._forward_no_bn(x)
        return self.model(x)
    
    def _forward_no_bn(self, x):
        """Forward pass without batch norm for single samples"""
        for module in self.model:
            if isinstance(module, nn.BatchNorm1d):
                continue
            x = module(x)
        return x

def train_improved_mlp(X, y, config):
    """
    Train improved MLP model
    """
    logger = setup_logger()
    
    if not TORCH_AVAILABLE:
        logger.warning("PyTorch not available")
        return None, {}
    
    logger.info("Training improved MLP model...")
    
    # Convert to numpy
    if isinstance(X, pd.DataFrame):
        X = X.values
    if isinstance(y, pd.Series):
        y = y.values
    
    # Use RobustScaler (less sensitive to outliers)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train.reshape(-1, 1))
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test.reshape(-1, 1))
    
    # Create dataset
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    batch_size = max(8, min(32, len(train_dataset) // 4))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model with appropriate size
    n_features = X.shape[1]
    if n_features < 20:
        hidden_dims = [32, 16]
    elif n_features < 50:
        hidden_dims = [64, 32]
    else:
        hidden_dims = [128, 64, 32]
    
    model = ImprovedMLPModel(input_dim=n_features, hidden_dims=hidden_dims, output_dim=1, dropout=0.3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    criterion = nn.MSELoss()
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    # Training
    n_epochs = 200
    best_test_loss = float('inf')
    patience = 20
    patience_counter = 0
    
    for epoch in range(n_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                pred = model(batch_X)
                loss = criterion(pred, batch_y)
                test_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_test_loss = test_loss / len(test_loader)
        
        scheduler.step(avg_test_loss)
        
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            model.load_state_dict(best_model_state)
            break
        
        if (epoch + 1) % 25 == 0:
            logger.info(f"Epoch {epoch+1}/{n_epochs}, Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}")
    
    # Final predictions
    model.eval()
    with torch.no_grad():
        y_pred_train = model(X_train_tensor).numpy()
        y_pred_test = model(X_test_tensor).numpy()
    
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    logger.info(f"Improved MLP Model Performance:")
    logger.info(f"  Train R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}")
    logger.info(f"  Test R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
    
    return model, {
        'scaler': scaler,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse
    }

def improve_mlp_and_add_to_ensemble(config_path="config/config.yaml"):
    """
    Improve MLP performance and add to ensemble
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("IMPROVING MLP PERFORMANCE AND ADDING TO ENSEMBLE")
    logger.info("="*80)
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available")
        return
    
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load ranked targets
    ranked_file = tables_dir / 'ranked_car_t_targets.csv'
    if not ranked_file.exists():
        logger.error("Ranked targets file not found")
        return
    
    ranked_targets = pd.read_csv(ranked_file)
    
    # Prepare features (exclude target and metadata columns)
    exclude_cols = ['combined_car_t_score', 'gene_name', 'gene_symbol', 'rank', 
                   'patient_group', 'display_name', 'resolved_var_name']
    feature_cols = [col for col in ranked_targets.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols and not col.startswith('score_')]
    
    X = ranked_targets[feature_cols].fillna(0)
    y = ranked_targets['combined_car_t_score']
    
    logger.info(f"Training improved MLP with {len(feature_cols)} features on {len(X)} samples...")
    
    # Train improved MLP
    mlp_model, mlp_metrics = train_improved_mlp(X, y, config)
    
    if mlp_model and mlp_metrics.get('test_r2', -999) > -1:
        # Generate predictions for all data
        X_scaled = mlp_metrics['scaler'].transform(X.values)
        X_tensor = torch.FloatTensor(X_scaled)
        
        mlp_model.eval()
        with torch.no_grad():
            mlp_predictions = mlp_model(X_tensor).numpy().flatten()
        
        # Normalize predictions to 0-100 scale (matching other scores)
        mlp_min, mlp_max = mlp_predictions.min(), mlp_predictions.max()
        if mlp_max > mlp_min:
            mlp_predictions_normalized = ((mlp_predictions - mlp_min) / (mlp_max - mlp_min)) * 100
        else:
            mlp_predictions_normalized = mlp_predictions
        
        ranked_targets['mlp_predicted_score'] = mlp_predictions_normalized
        ranked_targets['mlp_rank'] = ranked_targets['mlp_predicted_score'].rank(ascending=False)
        
        # Save to ranked targets
        ranked_targets.to_csv(ranked_file, index=False)
        logger.info(f"\nUpdated ranked targets with improved MLP predictions")
        
        # Also save MLP scores separately for ensemble
        mlp_scores = ranked_targets[['gene_name', 'mlp_predicted_score', 'mlp_rank']].copy()
        mlp_scores_file = tables_dir / 'mlp_prioritized_targets.csv'
        mlp_scores.to_csv(mlp_scores_file, index=False)
        logger.info(f"MLP scores saved to {mlp_scores_file}")
        
        logger.info("\n[OK] Improved MLP model trained and added to pipeline")
        logger.info(f"  Test R²: {mlp_metrics.get('test_r2', 0):.4f}")
    else:
        logger.warning("MLP model training failed or performance too poor")

if __name__ == "__main__":
    improve_mlp_and_add_to_ensemble()















