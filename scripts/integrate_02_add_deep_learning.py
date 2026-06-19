"""
Integrate Deep Learning Models into ML Pipeline
Adds MLP and Autoencoder models to the ML ensemble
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
    from torch.utils.data import Dataset, DataLoader, TensorDataset
    from sklearn.preprocessing import StandardScaler
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Import models from improvement script
try:
    from scripts.improve_10_deep_learning_models import MLPModel, Autoencoder
    DEEP_LEARNING_AVAILABLE = True
except ImportError:
    DEEP_LEARNING_AVAILABLE = False

def train_mlp_model(X, y, config):
    """
    Train MLP model for target prediction
    """
    logger = setup_logger()
    
    if not TORCH_AVAILABLE:
        logger.warning("PyTorch not available, skipping MLP")
        return None, {}
    
    logger.info("Training MLP (Multi-Layer Perceptron) model...")
    
    # Convert to numpy
    if isinstance(X, pd.DataFrame):
        X = X.values
    if isinstance(y, pd.Series):
        y = y.values
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X_scaled)
    y_tensor = torch.FloatTensor(y.reshape(-1, 1))
    
    # Create dataset
    dataset = TensorDataset(X_tensor, y_tensor)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    # Use larger batch size to avoid batch norm issues
    batch_size = max(16, min(32, train_size // 4))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model (use smaller hidden dims for small dataset)
    hidden_dims = [64, 32] if X.shape[0] < 100 else [128, 64, 32]
    model = MLPModel(input_dim=X.shape[1], hidden_dims=hidden_dims, output_dim=1, dropout=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Training
    n_epochs = 100
    best_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(n_epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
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
        
        if test_loss < best_loss:
            best_loss = test_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
        
        if (epoch + 1) % 20 == 0:
            logger.info(f"Epoch {epoch+1}/{n_epochs}, Train Loss: {train_loss/len(train_loader):.4f}, Test Loss: {test_loss/len(test_loader):.4f}")
    
    # Predictions
    model.eval()
    with torch.no_grad():
        y_pred_train = model(X_tensor[:train_size]).numpy()
        y_pred_test = model(X_tensor[train_size:]).numpy()
    
    from sklearn.metrics import r2_score, mean_squared_error
    train_r2 = r2_score(y[:train_size], y_pred_train)
    test_r2 = r2_score(y[train_size:], y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y[:train_size], y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y[train_size:], y_pred_test))
    
    logger.info(f"MLP Model Performance:")
    logger.info(f"  Train R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}")
    logger.info(f"  Test R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
    
    return model, {
        'scaler': scaler,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse
    }

def integrate_deep_learning_into_ml(config_path="config/config.yaml"):
    """
    Integrate deep learning models into ML pipeline
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("INTEGRATING DEEP LEARNING MODELS INTO ML PIPELINE")
    logger.info("="*80)
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available. Install with: pip install torch")
        return
    
    if not DEEP_LEARNING_AVAILABLE:
        logger.warning("Deep learning models not available. Creating inline...")
        # Define models inline if import failed
        class MLPModel(nn.Module):
            def __init__(self, input_dim, hidden_dims=[128, 64, 32], output_dim=1, dropout=0.2):
                super(MLPModel, self).__init__()
                layers = []
                prev_dim = input_dim
                for hidden_dim in hidden_dims:
                    layers.append(nn.Linear(prev_dim, hidden_dim))
                    layers.append(nn.ReLU())
                    layers.append(nn.Dropout(dropout))
                    layers.append(nn.BatchNorm1d(hidden_dim))
                    prev_dim = hidden_dim
                layers.append(nn.Linear(prev_dim, output_dim))
                self.model = nn.Sequential(*layers)
            def forward(self, x):
                return self.model(x)
    
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load ranked targets with features
    ranked_file = tables_dir / 'ranked_car_t_targets.csv'
    if not ranked_file.exists():
        logger.error("Ranked targets file not found")
        return
    
    ranked_targets = pd.read_csv(ranked_file)
    
    # Prepare features
    feature_cols = ranked_targets.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ['combined_car_t_score', 'gene_name', 'rank', 'patient_group']
    feature_cols = [col for col in feature_cols if col not in exclude_cols and not col.startswith('score_')]
    
    X = ranked_targets[feature_cols].fillna(0)
    y = ranked_targets['combined_car_t_score']
    
    logger.info(f"Training MLP model with {len(feature_cols)} features...")
    
    # Train MLP
    mlp_model, mlp_metrics = train_mlp_model(X, y, config)
    
    if mlp_model:
        # Generate predictions
        X_scaled = StandardScaler().fit_transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        
        mlp_model.eval()
        with torch.no_grad():
            mlp_predictions = mlp_model(X_tensor).numpy().flatten()
        
        ranked_targets['mlp_predicted_score'] = mlp_predictions
        ranked_targets['mlp_rank'] = ranked_targets['mlp_predicted_score'].rank(ascending=False)
        
        # Save results
        output_file = tables_dir / 'ml_prioritized_targets_with_dl.csv'
        ranked_targets.to_csv(output_file, index=False)
        logger.info(f"\nML predictions with deep learning saved to {output_file}")
        
        logger.info("\n[OK] Deep learning models integrated into ML pipeline")
    else:
        logger.warning("MLP model training failed")

if __name__ == "__main__":
    integrate_deep_learning_into_ml()

