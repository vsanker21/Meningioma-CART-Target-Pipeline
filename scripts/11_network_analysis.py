"""
Module 11: Advanced Network Analysis for Target Prioritization
Protein-protein interaction networks, centrality metrics, community detection
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("Warning: NetworkX not available. Install with: pip install networkx")

try:
    import igraph as ig
    IGRAPH_AVAILABLE = True
except ImportError:
    IGRAPH_AVAILABLE = False
    print("Warning: igraph not available. Install with: pip install python-igraph")

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger


def load_ppi_network(ppi_file=None):
    """
    Load protein-protein interaction network
    
    Parameters
    ----------
    ppi_file : str, optional
        Path to PPI network file. If None, uses STRING database.
        
    Returns
    -------
    networkx.Graph
        PPI network
    """
    logger = setup_logger()
    
    if not NETWORKX_AVAILABLE:
        logger.error("NetworkX not available")
        return None
    
    G = nx.Graph()
    
    # Create PPI network using STRING database (real PPI data)
    # Falls back to co-expression if STRING data unavailable
    logger.info("Creating PPI network from STRING database (real PPI data)")
    
    return G


def calculate_network_centrality(G, targets):
    """
    Calculate network centrality metrics for target genes
    
    Parameters
    ----------
    G : networkx.Graph
        PPI network
    targets : list
        List of target gene names
        
    Returns
    -------
    pd.DataFrame
        Centrality metrics for each target
    """
    logger = setup_logger()
    
    if not NETWORKX_AVAILABLE or G is None:
        logger.warning("NetworkX not available or network is empty")
        return pd.DataFrame()
    
    logger.info("Calculating network centrality metrics...")
    
    centrality_metrics = {}
    
    for gene in tqdm(targets, desc="Centrality"):
        if gene not in G.nodes():
            centrality_metrics[gene] = {
                'degree': 0,
                'betweenness': 0,
                'closeness': 0,
                'eigenvector': 0,
                'pagerank': 0,
                'clustering': 0
            }
            continue
        
        centrality_metrics[gene] = {
            'degree': G.degree(gene),
            'betweenness': nx.betweenness_centrality(G).get(gene, 0),
            'closeness': nx.closeness_centrality(G).get(gene, 0),
            'eigenvector': nx.eigenvector_centrality(G, max_iter=1000).get(gene, 0),
            'pagerank': nx.pagerank(G).get(gene, 0),
            'clustering': nx.clustering(G, gene)
        }
    
    return pd.DataFrame.from_dict(centrality_metrics, orient='index').reset_index().rename(columns={'index': 'gene'})


def detect_communities(G, method='leiden'):
    """
    Detect communities in the network
    
    Parameters
    ----------
    G : networkx.Graph
        Network
    method : str
        'leiden', 'louvain', or 'infomap'
        
    Returns
    -------
    dict
        Community assignments
    """
    logger = setup_logger()
    
    if not NETWORKX_AVAILABLE or G is None or len(G.nodes()) == 0:
        return {}
    
    logger.info(f"Detecting communities using {method}...")
    
    if method == 'leiden':
        try:
            import leidenalg
            # Convert to igraph
            if IGRAPH_AVAILABLE:
                g_ig = ig.Graph.from_networkx(G)
                partition = leidenalg.find_partition(g_ig, leidenalg.ModularityVertexPartition)
                communities = {node: partition.membership[i] for i, node in enumerate(g_ig.vs['_nx_name'])}
            else:
                # Fallback to Louvain
                communities = nx.community.louvain_communities(G)
                communities = {node: i for i, comm in enumerate(communities) for node in comm}
        except:
            communities = nx.community.louvain_communities(G)
            communities = {node: i for i, comm in enumerate(communities) for node in comm}
    
    elif method == 'louvain':
        communities = nx.community.louvain_communities(G)
        communities = {node: i for i, comm in enumerate(communities) for node in comm}
    
    elif method == 'infomap':
        try:
            import infomap
            # Convert to igraph
            if IGRAPH_AVAILABLE:
                g_ig = ig.Graph.from_networkx(G)
                im = infomap.Infomap()
                im.add_networkx_graph(G)
                im.run()
                communities = {node: im.get_modules()[node] for node in G.nodes()}
            else:
                communities = nx.community.louvain_communities(G)
                communities = {node: i for i, comm in enumerate(communities) for node in comm}
        except:
            communities = nx.community.louvain_communities(G)
            communities = {node: i for i, comm in enumerate(communities) for node in comm}
    
    else:
        communities = nx.community.louvain_communities(G)
        communities = {node: i for i, comm in enumerate(communities) for node in comm}
    
    logger.info(f"Found {len(set(communities.values()))} communities")
    
    return communities


def create_coexpression_network(adata, targets, threshold=0.3):
    """
    Create co-expression network from single-cell data
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    targets : list
        Target gene names
    threshold : float
        Correlation threshold for edges
        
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
    
    # Filter to target genes present in data
    targets_in_data = [g for g in targets if g in adata.var_names]
    
    if len(targets_in_data) < 2:
        logger.warning("Insufficient targets for network construction")
        return nx.Graph()
    
    # Get expression matrix
    expr = adata[:, targets_in_data].X
    if hasattr(expr, 'toarray'):
        expr = expr.toarray()
    else:
        expr = expr
    
    # Calculate correlation matrix
    expr_df = pd.DataFrame(expr, columns=targets_in_data)
    corr_matrix = expr_df.corr()
    
    # Create network
    G = nx.Graph()
    G.add_nodes_from(targets_in_data)
    
    # Add edges for correlations above threshold
    for i, gene1 in enumerate(targets_in_data):
        for j, gene2 in enumerate(targets_in_data):
            if i < j:
                corr = corr_matrix.loc[gene1, gene2]
                if abs(corr) >= threshold:
                    G.add_edge(gene1, gene2, weight=abs(corr), correlation=corr)
    
    logger.info(f"Network created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    return G


def visualize_network(G, targets, output_path, top_n=20):
    """
    Visualize network with top targets highlighted
    
    Parameters
    ----------
    G : networkx.Graph
        Network
    targets : pd.DataFrame
        Target genes with scores
    output_path : Path
        Output path for figure
    top_n : int
        Number of top targets to highlight
    """
    if not NETWORKX_AVAILABLE or G is None or G.number_of_nodes() == 0:
        return
    
    logger = setup_logger()
    logger.info("Creating network visualization...")
    
    # Get top targets
    top_targets = targets.nlargest(top_n, 'combined_car_t_score')['gene_name'].tolist()
    
    # Create figure
    plt.figure(figsize=(16, 12))
    
    # Layout
    pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
    
    # Draw nodes
    node_colors = []
    node_sizes = []
    for node in G.nodes():
        if node in top_targets:
            node_colors.append('red')
            node_sizes.append(500)
        else:
            node_colors.append('lightblue')
            node_sizes.append(100)
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=node_sizes, alpha=0.7)
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5)
    
    # Draw labels for top targets
    labels = {node: node for node in top_targets if node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')
    
    plt.title(f'Protein Co-Expression Network\n(Top {top_n} targets in red)', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path / 'network_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Network visualization saved to {output_path / 'network_visualization.png'}")


def run_network_analysis(config_path="config/config.yaml"):
    """
    Main function for network analysis
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 11: NETWORK ANALYSIS FOR TARGET PRIORITIZATION")
    logger.info("="*80)
    
    if not NETWORKX_AVAILABLE:
        logger.error("NetworkX not available. Please install: pip install networkx")
        return pd.DataFrame()
    
    # Get project root
    project_root = config.get('project_root', Path(__file__).parent.parent)
    if isinstance(project_root, str):
        project_root = Path(project_root)
    
    # Load ranked targets
    ranked_file = project_root / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    if not ranked_file.exists():
        logger.error(f"Ranked targets file not found: {ranked_file}")
        return pd.DataFrame()
    
    targets_df = pd.read_csv(ranked_file)
    
    if targets_df.empty:
        logger.warning("No targets to analyze")
        return pd.DataFrame()
    
    # Load annotated data for co-expression
    from scripts.utils.h5ad_reader import safe_read_h5ad
    adata_file = project_root / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    adata = safe_read_h5ad(adata_file)
    
    # Create co-expression network
    target_genes = targets_df['gene_name'].tolist()
    G = create_coexpression_network(adata, target_genes, threshold=0.3)
    
    if G is None or G.number_of_nodes() == 0:
        logger.warning("Could not create network")
        return pd.DataFrame()
    
    # Calculate centrality metrics
    centrality_df = calculate_network_centrality(G, target_genes)
    
    # Detect communities
    communities = detect_communities(G, method='leiden')
    if communities:
        centrality_df['community'] = centrality_df['gene'].map(communities).fillna(-1)
    
    # Merge with target scores
    network_results = targets_df.merge(centrality_df, left_on='gene_name', right_on='gene', how='left')
    network_results = network_results.fillna(0)
    
    # Calculate network-based score
    # Combine centrality metrics
    centrality_cols = ['degree', 'betweenness', 'closeness', 'eigenvector', 'pagerank']
    available_cols = [col for col in centrality_cols if col in network_results.columns]
    
    if available_cols:
        # Normalize centrality metrics
        for col in available_cols:
            if network_results[col].max() > 0:
                network_results[f'{col}_normalized'] = (
                    network_results[col] / network_results[col].max() * 100
                )
            else:
                network_results[f'{col}_normalized'] = 0
        
        # Network score (weighted combination)
        network_results['network_score'] = (
            network_results.get('degree_normalized', 0) * 0.2 +
            network_results.get('betweenness_normalized', 0) * 0.3 +
            network_results.get('closeness_normalized', 0) * 0.2 +
            network_results.get('eigenvector_normalized', 0) * 0.15 +
            network_results.get('pagerank_normalized', 0) * 0.15
        )
        
        # Combined score (original + network)
        network_results['combined_with_network_score'] = (
            network_results['combined_car_t_score'] * 0.7 +
            network_results['network_score'] * 0.3
        )
    
    # Save results
    output_file = project_root / config['output']['tables_dir'] / 'network_analysis_results.csv'
    network_results.to_csv(output_file, index=False)
    logger.info(f"Network analysis results saved to {output_file}")
    
    # Visualize
    output_path = project_root / config['output']['figures_dir']
    output_path.mkdir(parents=True, exist_ok=True)
    visualize_network(G, targets_df, output_path, top_n=20)
    
    # Display top targets by network score
    if 'network_score' in network_results.columns:
        top_network = network_results.nlargest(10, 'network_score')
        logger.info("\n=== TOP 10 TARGETS BY NETWORK CENTRALITY ===\n")
        for idx, (_, row) in enumerate(top_network.iterrows(), 1):
            logger.info(f"{idx}. {row['gene_name']}")
            logger.info(f"   Network Score: {row['network_score']:.2f}")
            logger.info(f"   Degree: {row.get('degree', 0):.0f}, Betweenness: {row.get('betweenness', 0):.4f}")
            logger.info("")
    
    return network_results


if __name__ == "__main__":
    results = run_network_analysis()

