"""
Configuration loader utility
"""
import yaml
import os
from pathlib import Path


def load_config(config_path="config/config.yaml"):
    """
    Load configuration from YAML file
    
    Parameters
    ----------
    config_path : str
        Path to configuration YAML file
        
    Returns
    -------
    dict
        Configuration dictionary
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Convert relative paths to absolute paths
    project_root = Path(__file__).parent.parent.parent
    config['project_root'] = str(project_root)
    
    # Ensure output directories exist
    for key in ['results_dir', 'figures_dir', 'tables_dir']:
        if key in config.get('output', {}):
            dir_path = project_root / config['output'][key]
            dir_path.mkdir(parents=True, exist_ok=True)
    
    return config



