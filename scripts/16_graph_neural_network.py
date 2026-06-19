"""
Module 16: Graph Neural Networks (GNN) for Protein Network Learning
Learns from protein networks, predicts interactions, identifies novel target combinations
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Install with: pip install torch")

try:
    import torch_geometric
    from torch_geometric.data import Data, Batch
    from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("Warning: PyTorch Geometric not available. Install with: pip install torch-geometric")

# Try to import GAT model from improvement script
try:
    from scripts.improve_09_graph_attention_networks import GATModel
    GAT_MODEL_AVAILABLE = True
except ImportError:
    GAT_MODEL_AVAILABLE = False

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("Warning: NetworkX not available. Install with: pip install networkx")

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


class GNNModel(nn.Module):
    """
    Graph Neural Network for protein network learning
    Uses Graph Convolutional Network (GCN) architecture (legacy)
    """
    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=3):
        super(GNNModel, self).__init__()
        
        self.num_layers = num_layers
        
        # Graph convolutional layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x, edge_index, batch=None):
        """
        Forward pass
        
        Parameters
        ----------
        x : torch.Tensor
            Node features [num_nodes, input_dim]
        edge_index : torch.Tensor
            Edge indices [2, num_edges]
        batch : torch.Tensor, optional
            Batch vector for graph-level pooling
            
        Returns
        -------
        torch.Tensor
            Node or graph-level predictions
        """
        # Graph convolutions
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Final layer
        x = self.convs[-1](x, edge_index)
        x = F.relu(x)
        
        # Graph-level pooling if batch provided
        if batch is not None:
            x = global_mean_pool(x, batch)
        
        # Output
        x = self.fc(x)
        
        return x


class GATModel(nn.Module):
    """
    Graph Attention Network for protein network learning
    Uses attention mechanisms instead of simple graph convolution
    """
    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=3, num_heads=4):
        super(GATModel, self).__init__()
        
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Graph attention layers
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GATConv(input_dim, hidden_dim, heads=num_heads, concat=True))
        
        for _ in range(num_layers - 2):
            self.gat_layers.append(GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads, concat=True))
        
        self.gat_layers.append(GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False))
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x, edge_index, batch=None):
        """
        Forward pass with attention
        """
        # Graph attention layers
        for i, gat_layer in enumerate(self.gat_layers[:-1]):
            x = gat_layer(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Final layer
        x = self.gat_layers[-1](x, edge_index)
        
        # Graph-level pooling if batch provided
        if batch is not None:
            x = global_mean_pool(x, batch)
        
        # Output
        x = self.fc(x)
        return x


def create_coexpression_network(
    adata,
    targets,
    threshold=0.3,
    layer='log_norm',
    cell_indices=None,
):
    """
    Create co-expression network from single-cell data
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    targets : list
        List of target gene names
    threshold : float
        Correlation threshold for edges
    layer : str
        Expression layer to use
        
    Returns
    -------
    networkx.Graph
        Co-expression network
    """
    logger = setup_logger()
    
    if not NETWORKX_AVAILABLE:
        logger.error("NetworkX not available")
        return None
    
    logger.info(f"Creating co-expression network for {len(targets)} targets...")
    
    # Get expression matrix reference
    if layer and layer in adata.layers:
        X_source = adata.layers[layer]
    else:
        X_source = adata.X
    
    if cell_indices is not None:
        X_source = X_source[cell_indices]
        logger.info(
            "Using %d cells for GNN co-expression network (subset of %d)",
            len(cell_indices),
            adata.n_obs,
        )
    
    # Find target genes in data
    target_indices = []
    target_names = []
    
    for target in targets:
        if target in adata.var_names:
            idx = adata.var_names.get_loc(target)
            target_indices.append(idx)
            target_names.append(target)
        elif 'gene_name' in adata.var.columns:
            matches = adata.var['gene_name'] == target
            if matches.any():
                idx = matches.idxmax()
                target_indices.append(idx)
                target_names.append(target)
    
    if len(target_indices) == 0:
        logger.warning("No target genes found in data")
        return None
    
    # Extract expression for targets and convert to dense array
    target_expr_subset = X_source[:, target_indices]
    if hasattr(target_expr_subset, 'toarray'):
        target_expr = target_expr_subset.toarray()
    elif hasattr(target_expr_subset, 'A'):
        target_expr = target_expr_subset.A
    else:
        target_expr = np.asarray(target_expr_subset)
    
    # Calculate correlation matrix
    corr_matrix = np.corrcoef(target_expr.T)
    
    # Create network
    G = nx.Graph()
    G.add_nodes_from(target_names)
    
    # Add edges based on correlation
    for i in range(len(target_names)):
        for j in range(i+1, len(target_names)):
            corr = corr_matrix[i, j]
            if not np.isnan(corr) and abs(corr) >= threshold:
                G.add_edge(target_names[i], target_names[j], weight=abs(corr))
    
    logger.info(f"Created network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    return G


def network_to_pyg_data(G, node_features_dict=None):
    """
    Convert NetworkX graph to PyTorch Geometric Data object
    
    Parameters
    ----------
    G : networkx.Graph
        NetworkX graph
    node_features_dict : dict, optional
        Dictionary mapping node names to feature vectors
        
    Returns
    -------
    torch_geometric.data.Data
        PyG Data object
    """
    if not TORCH_GEOMETRIC_AVAILABLE or not NETWORKX_AVAILABLE:
        return None
    
    # Node mapping
    nodes = list(G.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # Edge indices
    edge_index = []
    edge_attr = []
    
    for u, v, data in G.edges(data=True):
        edge_index.append([node_to_idx[u], node_to_idx[v]])
        weight = data.get('weight', 1.0)
        edge_attr.append([weight])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    
    # Node features
    if node_features_dict is not None:
        node_features = [node_features_dict.get(node, np.zeros(10)) for node in nodes]
        x = torch.tensor(node_features, dtype=torch.float)
    else:
        # Use degree as simple feature
        degrees = [G.degree(node) for node in nodes]
        x = torch.tensor(degrees, dtype=torch.float).unsqueeze(1)
    
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def create_node_features(
    adata,
    targets,
    layer='log_norm',
    percentiles=None,
    cell_indices=None,
):
    """
    Create node features from expression data
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    targets : list
        List of target gene names
    layer : str
        Expression layer to use
    percentiles : list, optional
        Additional percentiles to include in feature vector
        
    Returns
    -------
    dict
        Dictionary mapping gene names to feature vectors
    """
    logger = setup_logger()
    
    # Get expression matrix reference
    if layer and layer in adata.layers:
        X_source = adata.layers[layer]
    else:
        X_source = adata.X
    
    if cell_indices is not None:
        X_source = X_source[cell_indices]
        logger.info(
            "Using %d cells for GNN node features (subset of %d)",
            len(cell_indices),
            adata.n_obs,
        )
    
    if percentiles is None:
        percentiles = [25, 75, 90, 95]
    else:
        percentiles = [float(p) for p in percentiles]

    node_features = {}
    
    for target in targets:
        if target in adata.var_names:
            idx = adata.var_names.get_loc(target)
            expr_vec = X_source[:, idx]
            if hasattr(expr_vec, 'toarray'):
                expr = np.asarray(expr_vec.toarray()).reshape(-1)
            elif hasattr(expr_vec, 'A'):
                expr = expr_vec.A.reshape(-1)
            else:
                expr = np.asarray(expr_vec).reshape(-1)
            
            # Create features: mean, std, max, min, median, pct_expressed
            features = [
                np.mean(expr),
                np.std(expr),
                np.max(expr),
                np.min(expr),
                np.median(expr),
                np.mean(expr > 0),
            ] + [np.percentile(expr, pct) for pct in percentiles]
            
            node_features[target] = features
        elif 'gene_name' in adata.var.columns:
            matches = adata.var['gene_name'] == target
            if matches.any():
                idx = matches.idxmax()
                expr_vec = X_source[:, idx]
                if hasattr(expr_vec, 'toarray'):
                    expr = np.asarray(expr_vec.toarray()).reshape(-1)
                elif hasattr(expr_vec, 'A'):
                    expr = expr_vec.A.reshape(-1)
                else:
                    expr = np.asarray(expr_vec).reshape(-1)
                
                features = [
                    np.mean(expr),
                    np.std(expr),
                    np.max(expr),
                    np.min(expr),
                    np.median(expr),
                    np.mean(expr > 0),
                ] + [np.percentile(expr, pct) for pct in percentiles]
                
                node_features[target] = features
    
    logger.info(f"Created features for {len(node_features)} nodes")
    
    return node_features


def predict_interactions(G, model, node_features_dict, device='cpu'):
    """
    Predict interactions using trained GNN
    
    Parameters
    ----------
    G : networkx.Graph
        Network graph
    model : GNNModel
        Trained GNN model
    node_features_dict : dict
        Node features dictionary
    device : str
        Device to use
        
    Returns
    -------
    pd.DataFrame
        Predicted interactions
    """
    logger = setup_logger()
    
    if not TORCH_GEOMETRIC_AVAILABLE:
        return pd.DataFrame()
    
    model = model.to(device)
    model.eval()
    
    # Convert to PyG data
    data = network_to_pyg_data(G, node_features_dict)
    if data is None:
        return pd.DataFrame()
    
    data = data.to(device)
    
    # Predict
    with torch.no_grad():
        predictions = model(data.x, data.edge_index)
    
    # Create results dataframe
    nodes = list(G.nodes())
    results = []
    
    for i, node in enumerate(nodes):
        results.append({
            'gene': node,
            'gnn_score': predictions[i].item(),
        })
    
    return pd.DataFrame(results)


def train_gnn_for_target_prioritization(G, node_features_dict, target_scores, 
                                         epochs=100, device='cpu'):
    """
    Train GNN to predict target scores
    
    Parameters
    ----------
    G : networkx.Graph
        Network graph
    node_features_dict : dict
        Node features dictionary
    target_scores : dict
        Dictionary mapping gene names to target scores
    epochs : int
        Number of training epochs
    device : str
        Device to use
        
    Returns
    -------
    GNNModel, list
        Trained model and training losses
    """
    logger = setup_logger()
    
    if not TORCH_GEOMETRIC_AVAILABLE:
        logger.error("PyTorch Geometric not available")
        return None, []
    
    # Convert to PyG data
    data = network_to_pyg_data(G, node_features_dict)
    if data is None:
        return None, []
    
    # Prepare targets
    nodes = list(G.nodes())
    y = torch.tensor([target_scores.get(node, 0.0) for node in nodes], 
                     dtype=torch.float).unsqueeze(1)
    
    # Initialize model
    input_dim = data.x.shape[1]
    # Use GAT model instead of GCN for better performance
    if TORCH_GEOMETRIC_AVAILABLE and GATConv is not None:
        logger.info("Using Graph Attention Network (GAT) model")
        model = GATModel(input_dim=input_dim, hidden_dim=64, output_dim=1, num_layers=3, num_heads=4)
    else:
        logger.info("Using Graph Convolutional Network (GCN) model (GAT not available)")
        model = GNNModel(input_dim=input_dim, hidden_dim=64, output_dim=1, num_layers=3)
    model = model.to(device)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    data = data.to(device)
    y = y.to(device)
    
    # Training
    losses = []
    logger.info(f"Training GNN for {epochs} epochs on {device}...")
    
    for epoch in tqdm(range(epochs), desc="Training GNN"):
        model.train()
        optimizer.zero_grad()
        
        pred = model(data.x, data.edge_index)
        loss = criterion(pred, y)
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 20 == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    
    return model, losses


def run_gnn_analysis(config_path="config/config.yaml"):
    """
    Main function to run GNN analysis
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
        
    Returns
    -------
    dict
        GNN analysis results
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("MODULE 16: GRAPH NEURAL NETWORK ANALYSIS")
    logger.info("="*80)
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available. Install with: pip install torch")
        return {}
    
    if not TORCH_GEOMETRIC_AVAILABLE:
        logger.error("PyTorch Geometric not available. Install with: pip install torch-geometric")
        return {}
    
    if not NETWORKX_AVAILABLE:
        logger.error("NetworkX not available. Install with: pip install networkx")
        return {}
    
    # Load config
    config = load_config(config_path)
    project_root = Path(config.get('project_root', Path(__file__).parent.parent))
    
    gnn_settings = config.get('advanced_modules', {}).get('module16', {})
    max_targets = max(1, int(gnn_settings.get('max_targets', 100)))
    correlation_threshold = float(gnn_settings.get('correlation_threshold', 0.3))
    node_feature_percentiles = gnn_settings.get('node_feature_percentiles', [25, 75, 90, 95])
    max_cells = gnn_settings.get('max_cells')
    max_cells = int(max_cells) if max_cells is not None else None
    epochs_cfg = gnn_settings.get('epochs', {})
    epochs_cpu = int(epochs_cfg.get('cpu', 50))
    epochs_gpu = int(epochs_cfg.get('gpu', 100))
    random_state = int(gnn_settings.get('random_state', 42))
    
    # Load data
    logger.info("Loading annotated data...")
    adata_path = project_root / 'data' / 'processed' / 'meningioma_scrnaseq_annotated.h5ad'
    adata = safe_read_h5ad(str(adata_path))
    
    logger.info(f"Loaded data: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    cell_indices = None
    if max_cells and adata.n_obs > max_cells:
        rng = np.random.default_rng(random_state)
        cell_indices = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
        logger.info(
            "Subsampled cells for GNN analysis: using %d of %d total",
            len(cell_indices),
            adata.n_obs,
        )
    
    # Load targets
    targets_path = project_root / config['output']['tables_dir'] / 'final_ensemble_ranked_targets.csv'
    if not targets_path.exists():
        targets_path = project_root / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    
    if targets_path.exists():
        targets_df = pd.read_csv(targets_path)
        if 'gene_name' in targets_df.columns:
            targets = targets_df['gene_name'].head(max_targets).tolist()
        else:
            targets = targets_df.index[:max_targets].tolist()
    else:
        logger.warning("Targets file not found, using all genes")
        targets = adata.var_names[:max_targets].tolist()
    
    logger.info(f"Analyzing {len(targets)} targets")
    
    # Create network
    layer = 'log_norm' if 'log_norm' in adata.layers else None
    G = create_coexpression_network(
        adata,
        targets,
        threshold=correlation_threshold,
        layer=layer,
        cell_indices=cell_indices,
    )
    
    if G is None or G.number_of_nodes() == 0:
        logger.error("Failed to create network")
        return {}
    
    # Create node features
    node_features_dict = create_node_features(
        adata,
        targets,
        layer=layer,
        percentiles=node_feature_percentiles,
        cell_indices=cell_indices,
    )
    
    # Load target scores for training
    if targets_path.exists():
        if 'final_ensemble_score' in targets_df.columns:
            target_scores = dict(zip(targets_df['gene_name'], targets_df['final_ensemble_score']))
        elif 'combined_car_t_score' in targets_df.columns:
            target_scores = dict(zip(targets_df['gene_name'], targets_df['combined_car_t_score']))
        else:
            target_scores = {target: 1.0 for target in targets}
    else:
        target_scores = {target: 1.0 for target in targets}
    
    # Train GNN
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    epochs = epochs_gpu if device == 'cuda' else epochs_cpu
    logger.info(
        "GNN training configuration: epochs=%d, targets=%d, correlation_threshold=%.2f",
        epochs,
        len(targets),
        correlation_threshold,
    )
    model, losses = train_gnn_for_target_prioritization(
        G, node_features_dict, target_scores, epochs=epochs, device=device
    )
    
    # Predict interactions
    logger.info("Predicting interactions...")
    predictions_df = predict_interactions(G, model, node_features_dict, device=device)
    
    # Save results
    results_dir = project_root / config['output']['tables_dir']
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save predictions
    if len(predictions_df) > 0:
        predictions_path = results_dir / 'gnn_target_predictions.csv'
        predictions_df = predictions_df.sort_values('gnn_score', ascending=False)
        predictions_df.to_csv(predictions_path, index=False)
        logger.info(f"Saved GNN predictions to {predictions_path}")
    
    # Save training losses
    if losses:
        losses_df = pd.DataFrame({'epoch': range(1, len(losses)+1), 'loss': losses})
        losses_path = results_dir / 'gnn_training_losses.csv'
        losses_df.to_csv(losses_path, index=False)
        logger.info(f"Saved training losses to {losses_path}")
    
    # Network statistics
    network_stats = {
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
        'density': nx.density(G),
        'avg_degree': sum(dict(G.degree()).values()) / G.number_of_nodes() if G.number_of_nodes() > 0 else 0,
    }
    
    # Visualize
    fig_dir = project_root / config['output']['figures_dir']
    fig_dir.mkdir(parents=True, exist_ok=True)
    figure_suffix = 'ultra_hd'
    figure_dpi = 600
    
    # Plot training loss
    if losses:
        plt.figure(figsize=(10, 6))
        plt.plot(losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('GNN Training Loss')
        plt.grid(True)
        plt.savefig(
            fig_dir / f'gnn_training_loss_{figure_suffix}.png',
            dpi=figure_dpi,
            bbox_inches='tight',
        )
        plt.close()
    
    # Plot network (if small enough)
    if G.number_of_nodes() <= 100:
        plt.figure(figsize=(12, 10))
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # Color nodes by GNN score if available
        if len(predictions_df) > 0:
            node_colors = [predictions_df[predictions_df['gene'] == node]['gnn_score'].values[0] 
                          if node in predictions_df['gene'].values else 0 
                          for node in G.nodes()]
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                                  cmap=plt.cm.viridis, node_size=500, alpha=0.8)
        else:
            nx.draw_networkx_nodes(G, pos, node_size=500, alpha=0.8)
        
        nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5)
        nx.draw_networkx_labels(G, pos, font_size=8)
        
        plt.title('GNN Protein Network')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(
            fig_dir / f'gnn_network_visualization_{figure_suffix}.png',
            dpi=figure_dpi,
            bbox_inches='tight',
        )
        plt.close()
    
    logger.info("\n" + "="*80)
    logger.info("GNN ANALYSIS SUMMARY")
    logger.info("="*80)
    logger.info(f"Network nodes: {network_stats['num_nodes']}")
    logger.info(f"Network edges: {network_stats['num_edges']}")
    logger.info(f"Network density: {network_stats['density']:.4f}")
    logger.info(f"Average degree: {network_stats['avg_degree']:.2f}")
    if losses:
        logger.info(f"Final training loss: {losses[-1]:.4f}")
    
    return {
        'network': G,
        'model': model,
        'predictions': predictions_df,
        'network_stats': network_stats,
    }


if __name__ == "__main__":
    run_gnn_analysis()

