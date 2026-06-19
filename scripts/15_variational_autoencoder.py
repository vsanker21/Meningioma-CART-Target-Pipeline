"""
Module 15: Variational Autoencoders (VAE) for Expression Pattern Discovery
Denoises single-cell data, discovers latent biological factors, identifies rare cells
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
import time

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Install with: pip install torch")

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


class VAE(nn.Module):
    """
    Variational Autoencoder for single-cell expression data
    """
    def __init__(self, input_dim, latent_dim=50, hidden_dims=[256, 128]):
        super(VAE, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.BatchNorm1d(hidden_dim))
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.BatchNorm1d(hidden_dim))
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.ReLU())  # Non-negative expression
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        """Encode input to latent space"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent representation"""
        return self.decoder(z)
    
    def forward(self, x):
        """Forward pass"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    VAE loss: reconstruction + KL divergence
    
    Parameters
    ----------
    recon_x : torch.Tensor
        Reconstructed data
    x : torch.Tensor
        Original data
    mu : torch.Tensor
        Latent mean
    logvar : torch.Tensor
        Latent log variance
    beta : float
        Weight for KL term (beta-VAE)
        
    Returns
    -------
    torch.Tensor
        Total loss
    """
    # Reconstruction loss (MSE)
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
    
    # KL divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_loss


def prepare_data(adata, n_genes=2000, layer='log_norm', max_cells=None, random_state=42):
    """
    Prepare data for VAE training
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    n_genes : int
        Number of top variable genes to use
    layer : str
        Expression layer to use
        
    max_cells : int or None
        Maximum number of cells to use (subsampled if exceeded)
    random_state : int
        Random seed for subsampling
        
    Returns
    -------
    torch.Tensor, list, np.ndarray, np.ndarray
        Data tensor, gene names, selected cell names, and original indices
    """
    logger = setup_logger()
    
    # Get expression matrix reference
    if layer and layer in adata.layers:
        X_source = adata.layers[layer]
    else:
        X_source = adata.X
    
    total_cells = X_source.shape[0]
    selected_idx = np.arange(total_cells)
    
    if max_cells and total_cells > max_cells:
        rng = np.random.default_rng(random_state)
        selected_idx = np.sort(rng.choice(total_cells, size=max_cells, replace=False))
        logger.info(
            f"Subsampled cells for VAE: using {len(selected_idx)} of {total_cells} total"
        )
    
    # Subset expression matrix
    X_subset = X_source[selected_idx]
    
    # Convert to dense after subsampling
    if hasattr(X_subset, 'toarray'):
        X = X_subset.toarray()
    elif hasattr(X_subset, 'A'):
        X = X_subset.A
    else:
        X = np.asarray(X_subset)
    
    # Select top variable genes
    if n_genes and n_genes < X.shape[1]:
        gene_vars = np.var(X, axis=0)
        top_gene_idx = np.argsort(gene_vars)[-n_genes:]
        X = X[:, top_gene_idx]
        gene_names = adata.var_names[top_gene_idx].tolist()
    else:
        gene_names = adata.var_names.tolist()
    
    cell_indices = selected_idx
    cell_names = adata.obs_names.to_numpy()[selected_idx]
    
    # Normalize to [0, 1] for better training
    X_min = X.min(axis=0, keepdims=True)
    X_max = X.max(axis=0, keepdims=True)
    X_norm = (X - X_min) / (X_max - X_min + 1e-8)
    
    # Convert to tensor
    X_tensor = torch.as_tensor(X_norm, dtype=torch.float32)
    
    logger.info(f"Prepared data: {X_tensor.shape[0]} cells, {X_tensor.shape[1]} genes")
    
    return X_tensor, gene_names, cell_names, cell_indices


def train_vae(model, dataloader, epochs=50, lr=0.001, beta=1.0, device='cpu'):
    """
    Train VAE model
    
    Parameters
    ----------
    model : VAE
        VAE model
    dataloader : DataLoader
        Data loader
    epochs : int
        Number of training epochs
    lr : float
        Learning rate
    beta : float
        Beta-VAE weight
    device : str
        Device to use ('cpu' or 'cuda')
        
    Returns
    -------
    list
        Training losses
    """
    logger = setup_logger()
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    losses = []
    
    logger.info(f"Training VAE for {epochs} epochs on {device}...")
    
    progress_bar = tqdm(range(epochs), desc="Training", disable=not sys.stdout.isatty())
    for epoch in progress_bar:
        epoch_start = time.time()
        epoch_loss = 0
        n_batches = 0
        
        for batch in dataloader:
            x = batch[0].to(device)
            
            optimizer.zero_grad()
            recon_x, mu, logvar = model(x)
            loss = vae_loss(recon_x, x, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
        losses.append(avg_loss)
        
        epoch_time = time.time() - epoch_start
        logger.info(
            f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | "
            f"Epoch time: {epoch_time:.2f}s"
        )
    
    return losses


def extract_latent_representations(model, dataloader, device='cpu'):
    """
    Extract latent representations for all cells
    
    Parameters
    ----------
    model : VAE
        Trained VAE model
    dataloader : DataLoader
        Data loader
    device : str
        Device to use
        
    Returns
    -------
    np.ndarray
        Latent representations
    """
    model = model.to(device)
    model.eval()
    
    latent_reps = []
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            mu, _ = model.encode(x)
            latent_reps.append(mu.cpu().numpy())
    
    return np.vstack(latent_reps)


def denoise_expression(model, dataloader, device='cpu'):
    """
    Denoise expression data using VAE
    
    Parameters
    ----------
    model : VAE
        Trained VAE model
    dataloader : DataLoader
        Data loader
    device : str
        Device to use
        
    Returns
    -------
    np.ndarray
        Denoised expression
    """
    model = model.to(device)
    model.eval()
    
    denoised_expr = []
    
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            recon_x, _, _ = model(x)
            denoised_expr.append(recon_x.cpu().numpy())
    
    return np.vstack(denoised_expr)


def identify_rare_cells(latent_reps, n_rare=100):
    """
    Identify rare cells based on latent space outliers
    
    Parameters
    ----------
    latent_reps : np.ndarray
        Latent representations
    n_rare : int
        Number of rare cells to identify
        
    Returns
    -------
    np.ndarray
        Indices of rare cells
    """
    if latent_reps.size == 0:
        return np.array([], dtype=int)

    n_rare = min(n_rare, latent_reps.shape[0])

    # Calculate distance from centroid
    centroid = np.mean(latent_reps, axis=0)
    distances = np.linalg.norm(latent_reps - centroid, axis=1)
    
    # Rare cells are those far from centroid
    rare_indices = np.argsort(distances)[-n_rare:]
    
    return rare_indices


def run_vae_analysis(config_path="config/config.yaml"):
    """
    Main function to run VAE analysis
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
        
    Returns
    -------
    dict
        VAE analysis results
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("MODULE 15: VARIATIONAL AUTOENCODER ANALYSIS")
    logger.info("="*80)
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available. Install with: pip install torch")
        return {}
    
    # Load config
    config = load_config(config_path)
    project_root = Path(config.get('project_root', Path(__file__).parent.parent))
    
    vae_settings = config.get('advanced_modules', {}).get('module15', {})
    max_cells = vae_settings.get('max_cells')
    max_cells = int(max_cells) if max_cells is not None else None
    n_genes = int(vae_settings.get('n_genes', 2000))
    latent_dim = int(vae_settings.get('latent_dim', 50))
    hidden_dims = [int(h) for h in vae_settings.get('hidden_dims', [256, 128])]
    batch_size_cfg = int(vae_settings.get('batch_size', 256))
    epochs_cfg = vae_settings.get('epochs', {})
    epochs_cpu = int(epochs_cfg.get('cpu', 50))
    epochs_gpu = int(epochs_cfg.get('gpu', 100))
    random_state = int(vae_settings.get('random_state', 42))
    
    # Load data
    logger.info("Loading annotated data...")
    adata_path = project_root / 'data' / 'processed' / 'meningioma_scrnaseq_annotated.h5ad'
    adata = safe_read_h5ad(str(adata_path))
    
    logger.info(f"Loaded data: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # Prepare data
    layer = 'log_norm' if 'log_norm' in adata.layers else None
    X_tensor, gene_names, cell_names, cell_indices = prepare_data(
        adata,
        n_genes=n_genes,
        layer=layer,
        max_cells=max_cells,
        random_state=random_state,
    )
    
    # Create data loader
    dataset = TensorDataset(X_tensor)
    batch_size = max(1, min(batch_size_cfg, len(dataset)))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    model = VAE(input_dim=X_tensor.shape[1], latent_dim=latent_dim, hidden_dims=hidden_dims)
    
    # Train model
    epochs = epochs_gpu if device == 'cuda' else epochs_cpu
    logger.info(
        "VAE training configuration: epochs=%d, batch_size=%d, cells=%d, genes=%d",
        epochs,
        batch_size,
        len(cell_names),
        len(gene_names),
    )
    losses = train_vae(model, dataloader, epochs=epochs, device=device)
    
    # Extract latent representations
    logger.info("Extracting latent representations...")
    latent_reps = extract_latent_representations(model, dataloader, device=device)
    
    # Denoise expression
    logger.info("Denoising expression data...")
    denoised_expr = denoise_expression(model, dataloader, device=device)
    
    # Identify rare cells
    logger.info("Identifying rare cells...")
    rare_cell_indices = identify_rare_cells(latent_reps, n_rare=100)
    
    # Save results
    results_dir = project_root / config['output']['tables_dir']
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save latent representations
    latent_df = pd.DataFrame(latent_reps, index=cell_names)
    latent_df.columns = [f'latent_dim_{i+1}' for i in range(latent_dim)]
    latent_path = results_dir / 'vae_latent_representations.csv'
    latent_df.to_csv(latent_path)
    logger.info(f"Saved latent representations to {latent_path}")
    
    # Save rare cells
    selected_obs = adata.obs.iloc[cell_indices]
    rare_cells_df = pd.DataFrame({
        'subset_index': rare_cell_indices,
        'cell_name': cell_names[rare_cell_indices],
        'original_index': cell_indices[rare_cell_indices],
    })
    rare_cells_df['cell_index'] = rare_cells_df['subset_index']
    if 'cell_type_annotation' in selected_obs.columns:
        rare_cells_df['cell_type'] = (
            selected_obs.iloc[rare_cell_indices]['cell_type_annotation'].to_numpy()
        )
    rare_cells_path = results_dir / 'vae_rare_cells.csv'
    rare_cells_df.to_csv(rare_cells_path, index=False)
    logger.info(f"Saved rare cells to {rare_cells_path}")
    
    # Save training losses
    losses_df = pd.DataFrame({'epoch': range(1, len(losses)+1), 'loss': losses})
    losses_path = results_dir / 'vae_training_losses.csv'
    losses_df.to_csv(losses_path, index=False)
    logger.info(f"Saved training losses to {losses_path}")
    
    # Visualize
    fig_dir = project_root / config['output']['figures_dir']
    fig_dir.mkdir(parents=True, exist_ok=True)
    figure_suffix = 'ultra_hd'
    figure_dpi = 600
    
    # Plot training loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('VAE Training Loss')
    plt.grid(True)
    plt.savefig(
        fig_dir / f'vae_training_loss_{figure_suffix}.png',
        dpi=figure_dpi,
        bbox_inches='tight',
    )
    plt.close()
    
    # Plot latent space (first 2 dimensions)
    plt.figure(figsize=(10, 8))
    plt.scatter(latent_reps[:, 0], latent_reps[:, 1], alpha=0.5, s=1)
    plt.scatter(latent_reps[rare_cell_indices, 0], latent_reps[rare_cell_indices, 1], 
                c='red', s=10, label='Rare cells', alpha=0.7)
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title('VAE Latent Space (First 2 Dimensions)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(
        fig_dir / f'vae_latent_space_{figure_suffix}.png',
        dpi=figure_dpi,
        bbox_inches='tight',
    )
    plt.close()
    
    logger.info("\n" + "="*80)
    logger.info("VAE ANALYSIS SUMMARY")
    logger.info("="*80)
    logger.info(f"Latent dimensions: {latent_dim}")
    logger.info(f"Training epochs: {epochs}")
    logger.info(f"Final loss: {losses[-1]:.4f}")
    logger.info(f"Rare cells identified: {len(rare_cell_indices)}")
    logger.info(f"Latent space shape: {latent_reps.shape}")
    
    return {
        'latent_representations': latent_reps,
        'denoised_expression': denoised_expr,
        'rare_cells': rare_cell_indices,
        'cell_names': cell_names,
        'cell_indices': cell_indices,
        'model': model,
    }


if __name__ == "__main__":
    run_vae_analysis()

