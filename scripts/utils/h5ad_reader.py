"""
H5AD File Reader using h5py
Bypasses anndata encoding issues by reading data directly from HDF5 structure

Usage Examples:
    # Option 1: Use as drop-in replacement for sc.read_h5ad()
    from scripts.utils.h5ad_reader import safe_read_h5ad
    adata = safe_read_h5ad('data/processed/meningioma_scrnaseq_annotated.h5ad')
    
    # Option 2: Read directly with h5py and get dict
    from scripts.utils.h5ad_reader import read_h5ad_with_h5py
    data = read_h5ad_with_h5py('data/processed/meningioma_scrnaseq_annotated.h5ad')
    X = data['X']  # Expression matrix
    obs = data['obs']  # Cell metadata DataFrame
    var = data['var']  # Gene metadata DataFrame
    
    # Option 3: Read with h5py and convert to AnnData
    from scripts.utils.h5ad_reader import read_h5ad_to_anndata
    adata = read_h5ad_to_anndata('data/processed/meningioma_scrnaseq_annotated.h5ad')
"""
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def decode_h5_strings(data):
    """
    Decode HDF5 string data to Python strings
    
    Parameters
    ----------
    data : array-like
        HDF5 string data (bytes or numpy array)
        
    Returns
    -------
    array-like
        Decoded strings (numpy array of strings)
    """
    if isinstance(data, bytes):
        return data.decode('utf-8')
    elif isinstance(data, np.ndarray):
        if data.dtype.kind == 'S':  # String/bytes type
            # Decode bytes to strings
            decoded = np.array([s.decode('utf-8') if isinstance(s, bytes) else str(s) for s in data])
            return decoded
        elif data.dtype.kind == 'U':  # Unicode type
            return data.astype(str)
        elif data.dtype == object:
            # Object array - check each element
            decoded = np.array([s.decode('utf-8') if isinstance(s, bytes) else str(s) for s in data])
            return decoded
        else:
            # Convert to string array
            return data.astype(str)
    elif isinstance(data, (list, tuple)):
        decoded = [s.decode('utf-8') if isinstance(s, bytes) else str(s) for s in data]
        return np.array(decoded)
    else:
        return np.array([str(data)])


def read_h5ad_with_h5py(filepath, load_X=True, load_obs=True, load_var=True, 
                        load_obsm=False, load_uns=False, load_layers=True,
                        load_raw=True):
    """
    Read h5ad file using h5py, bypassing anndata encoding issues
    
    Parameters
    ----------
    filepath : str or Path
        Path to h5ad file
    load_X : bool
        Whether to load expression matrix (default: True)
    load_obs : bool
        Whether to load cell metadata (default: True)
    load_var : bool
        Whether to load gene metadata (default: True)
    load_obsm : bool
        Whether to load cell embeddings like UMAP (default: False)
    load_uns : bool
        Whether to load unstructured metadata (default: False)
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'X': expression matrix (sparse or dense)
        - 'obs': cell metadata DataFrame
        - 'var': gene metadata DataFrame
        - 'obs_names': cell names array
        - 'var_names': gene names array
        - 'obsm': cell embeddings dict (if load_obsm=True)
        - 'uns': unstructured metadata dict (if load_uns=True)
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    result = {}

    def _read_matrix(node, n_cols=None):
        """Read dense or CSR sparse matrix from h5py node."""
        if isinstance(node, h5py.Group):
            if {'data', 'indices', 'indptr'} <= set(node.keys()):
                data = node['data'][:]
                indices = node['indices'][:]
                indptr = node['indptr'][:]
                if 'h5sparse_shape' in node.attrs:
                    shape = tuple(node.attrs['h5sparse_shape'])
                elif n_cols is not None:
                    shape = (len(indptr) - 1, n_cols)
                else:
                    shape = (len(indptr) - 1, len(indices) if len(indices) > 0 else 0)
                return sparse.csr_matrix((data, indices, indptr), shape=shape)
            # Fallback: try to read nested dataset named 'matrix'
            if 'matrix' in node:
                return _read_matrix(node['matrix'], n_cols=n_cols)
            raise ValueError("Unsupported matrix group structure")
        else:
            data = node[:]
            if isinstance(data, np.ndarray):
                return data
            if hasattr(data, 'toarray'):
                return data
            return np.asarray(data)

    with h5py.File(filepath, 'r') as f:
        # Read obs_names (cell names)
        if 'obs' in f and '_index' in f['obs']:
            obs_names_raw = f['obs']['_index'][:]
            # CRITICAL: Decode bytes directly - use astype('U') for unicode conversion
            if isinstance(obs_names_raw, np.ndarray):
                if obs_names_raw.dtype.kind == 'S':
                    obs_names = obs_names_raw.astype('U')  # Direct conversion to unicode
                elif obs_names_raw.dtype.kind == 'U':
                    obs_names = obs_names_raw
                else:
                    obs_names = np.array([item.decode('utf-8') if isinstance(item, bytes) else str(item) for item in obs_names_raw], dtype='U')
            else:
                obs_names = decode_h5_strings(obs_names_raw)
                if not isinstance(obs_names, np.ndarray):
                    obs_names = np.array(obs_names, dtype='U')
            
            # Ensure dtype is unicode
            if obs_names.dtype.kind != 'U':
                obs_names = obs_names.astype('U')
        elif 'obs_names' in f:
            obs_names_raw = f['obs_names'][:]
            # Decode directly from h5py dataset
            if isinstance(obs_names_raw, np.ndarray):
                if obs_names_raw.dtype.kind == 'S':
                    obs_names = np.array([item.decode('utf-8') if isinstance(item, bytes) else str(item) for item in obs_names_raw])
                elif obs_names_raw.dtype.kind == 'U':
                    obs_names = obs_names_raw.astype(str)
                else:
                    obs_names = obs_names_raw.astype(str)
            else:
                obs_names = decode_h5_strings(obs_names_raw)
            
            # Final cleanup
            obs_names = np.array([str(v) for v in obs_names])
        else:
            # Try to infer from obs shape
            if 'obs' in f:
                n_obs = f['obs'].attrs.get('_index', [None])[0]
                if n_obs is None:
                    # Get shape from first column
                    first_key = list(f['obs'].keys())[0] if len(f['obs'].keys()) > 0 else None
                    if first_key:
                        n_obs = f['obs'][first_key].shape[0]
                obs_names = np.array([f'cell_{i}' for i in range(n_obs)])
            else:
                raise ValueError("Could not determine number of cells")
        
        # Final cleanup: Convert to unicode string array
        if isinstance(obs_names, np.ndarray):
            if obs_names.dtype.kind != 'U':
                obs_names = obs_names.astype('U')
            
            # Handle string representations of bytes
            obs_names_list = obs_names.tolist()
            obs_names_clean = []
            for v in obs_names_list:
                v_str = str(v)
                if v_str.startswith("b'") and v_str.endswith("'") and len(v_str) > 4:
                    obs_names_clean.append(v_str[2:-1])
                elif v_str.startswith('b"') and v_str.endswith('"') and len(v_str) > 4:
                    obs_names_clean.append(v_str[2:-1])
                else:
                    obs_names_clean.append(v_str)
            obs_names = np.array(obs_names_clean, dtype='U')
        else:
            obs_names = np.array([str(v) for v in obs_names], dtype='U')
        
        result['obs_names'] = obs_names
        
        # Read var_names (gene names)
        if 'var' in f and '_index' in f['var']:
            var_names_raw = f['var']['_index'][:]
            # CRITICAL: Decode bytes directly from h5py - use astype('U') for unicode conversion
            if isinstance(var_names_raw, np.ndarray):
                if var_names_raw.dtype.kind == 'S':
                    # Convert bytes array to unicode string array directly
                    var_names = var_names_raw.astype('U')
                elif var_names_raw.dtype.kind == 'U':
                    var_names = var_names_raw
                else:
                    # Try to decode each element
                    var_names = np.array([item.decode('utf-8') if isinstance(item, bytes) else str(item) for item in var_names_raw], dtype='U')
            else:
                var_names = decode_h5_strings(var_names_raw)
                if not isinstance(var_names, np.ndarray):
                    var_names = np.array(var_names, dtype='U')
            
            # Ensure dtype is unicode string (U)
            if var_names.dtype.kind != 'U':
                var_names = var_names.astype('U')
        elif 'var_names' in f:
            var_names_raw = f['var_names'][:]
            # Decode directly from h5py dataset
            if isinstance(var_names_raw, np.ndarray):
                if var_names_raw.dtype.kind == 'S':
                    var_names = np.array([item.decode('utf-8') if isinstance(item, bytes) else str(item) for item in var_names_raw])
                elif var_names_raw.dtype.kind == 'U':
                    var_names = var_names_raw.astype(str)
                else:
                    var_names = var_names_raw.astype(str)
            else:
                var_names = decode_h5_strings(var_names_raw)
            
            # Final cleanup
            var_names = np.array([str(v) for v in var_names])
        else:
            # Try to infer from var shape
            if 'var' in f:
                first_key = list(f['var'].keys())[0] if len(f['var'].keys()) > 0 else None
                if first_key:
                    n_vars = f['var'][first_key].shape[0]
                else:
                    raise ValueError("Could not determine number of genes")
            else:
                raise ValueError("Could not determine number of genes")
            var_names = np.array([f'gene_{i}' for i in range(n_vars)])
        
        # Final cleanup: Convert to string array and ensure no byte representations
        if isinstance(var_names, np.ndarray):
            # If already unicode, keep it; otherwise convert
            if var_names.dtype.kind != 'U':
                var_names = var_names.astype('U')
            
            # Double-check: handle any string representations of bytes
            var_names_list = var_names.tolist()
            var_names_clean = []
            for v in var_names_list:
                v_str = str(v)
                # Check if it's a string representation like "b'ENSG00000...'"
                if v_str.startswith("b'") and v_str.endswith("'") and len(v_str) > 4:
                    var_names_clean.append(v_str[2:-1])  # Extract content
                elif v_str.startswith('b"') and v_str.endswith('"') and len(v_str) > 4:
                    var_names_clean.append(v_str[2:-1])  # Extract content
                else:
                    var_names_clean.append(v_str)
            var_names = np.array(var_names_clean, dtype='U')
        else:
            var_names = np.array([str(v) for v in var_names], dtype='U')
        
        result['var_names'] = var_names
        
        # Read expression matrix X
        if load_X:
            if 'X' in f:
                x_data = f['X']
                X = _read_matrix(x_data, n_cols=len(var_names))
                result['X'] = X
            else:
                raise ValueError("Expression matrix X not found in h5ad file")
        
        # Read obs (cell metadata)
        if load_obs:
            obs_dict = {}
            if 'obs' in f:
                # Try to read all keys in obs group
                def read_obs_recursive(group, prefix=''):
                    """Recursively read obs data"""
                    for key in group.keys():
                        full_key = f"{prefix}{key}" if prefix else key
                        if key == '_index':
                            continue
                        try:
                            item = group[key]
                            if isinstance(item, h5py.Dataset):
                                data = item[:]
                                # Decode strings
                                if data.dtype.kind == 'S' or (isinstance(data, np.ndarray) and len(data) > 0 and isinstance(data[0], bytes)):
                                    data = decode_h5_strings(data)
                                obs_dict[full_key] = data
                            elif isinstance(item, h5py.Group):
                                # Check if it's a categorical (has 'categories' and 'codes')
                                if 'categories' in item and 'codes' in item:
                                    try:
                                        categories = item['categories'][:]
                                        codes = item['codes'][:]
                                        # Decode categories if needed - use astype('U') for bytes
                                        if isinstance(categories, np.ndarray):
                                            if categories.dtype.kind == 'S':
                                                categories = categories.astype('U')
                                            elif categories.dtype.kind != 'U':
                                                categories = np.array([
                                                    c.decode('utf-8') if isinstance(c, (bytes, bytearray)) else str(c)
                                                    for c in categories
                                                ], dtype=object)
                                        # Map codes to categories (vectorized for performance)
                                        # Handle negative codes (NaN in categorical)
                                        codes_array = np.asarray(codes)
                                        valid_mask = (codes_array >= 0) & (codes_array < len(categories))
                                        data = np.empty(len(codes), dtype=object)
                                        if len(categories) > 0:
                                            data[valid_mask] = categories[codes_array[valid_mask]]
                                        data[~valid_mask] = ''
                                        obs_dict[full_key] = data
                                    except Exception as e:
                                        warnings.warn(f"Could not read categorical obs['{full_key}']: {e}")
                                        # Fallback: try to read as regular group
                                        read_obs_recursive(item, prefix=f"{full_key}_")
                                else:
                                    # Recursively read nested groups
                                    read_obs_recursive(item, prefix=f"{full_key}_")
                        except Exception as e:
                            warnings.warn(f"Could not read obs['{full_key}']: {e}")
                            continue
                
                read_obs_recursive(f['obs'])
                
                # Double-check: try to read any missing common columns directly (handle categoricals)
                common_columns = ['sample_type', 'patient_id', 'sample_id', 'cell_type_annotation']
                for col in common_columns:
                    if col not in obs_dict and col in f['obs']:
                        try:
                            item = f['obs'][col]
                            if isinstance(item, h5py.Dataset):
                                data = item[:]
                                if data.dtype.kind == 'S' or (isinstance(data, np.ndarray) and len(data) > 0 and isinstance(data[0], bytes)):
                                    data = decode_h5_strings(data)
                                obs_dict[col] = data
                            elif isinstance(item, h5py.Group) and 'categories' in item and 'codes' in item:
                                # Handle categorical
                                categories = item['categories'][:]
                                codes = item['codes'][:]
                                # Decode categories - use astype('U') for bytes
                                if isinstance(categories, np.ndarray):
                                    if categories.dtype.kind == 'S':
                                        categories = categories.astype('U')
                                    elif categories.dtype.kind != 'U':
                                        categories = np.array([
                                            c.decode('utf-8') if isinstance(c, (bytes, bytearray)) else str(c)
                                            for c in categories
                                        ], dtype=object)
                                # Map codes to categories (vectorized for performance)
                                codes_array = np.asarray(codes)
                                valid_mask = (codes_array >= 0) & (codes_array < len(categories))
                                data = np.empty(len(codes), dtype=object)
                                if len(categories) > 0:
                                    data[valid_mask] = categories[codes_array[valid_mask]]
                                data[~valid_mask] = ''
                                obs_dict[col] = data
                        except Exception as e:
                            warnings.warn(f"Could not read obs['{col}'] directly: {e}")
                
                if obs_dict:
                    result['obs'] = pd.DataFrame(obs_dict, index=obs_names)
                else:
                    result['obs'] = pd.DataFrame(index=obs_names)
            else:
                result['obs'] = pd.DataFrame(index=obs_names)
        
        # Read var (gene metadata)
        if load_var:
            var_dict = {}
            if 'var' in f:
                for key in f['var'].keys():
                    if key != '_index':  # Skip index, we already have var_names
                        try:
                            data = f['var'][key][:]
                            # Decode strings - handle bytes properly
                            if isinstance(data, np.ndarray):
                                if data.dtype.kind == 'S':
                                    # Convert bytes to unicode strings
                                    data = data.astype('U')
                                elif data.dtype.kind == 'U':
                                    pass  # Already unicode
                                elif len(data) > 0 and isinstance(data[0], bytes):
                                    data = np.array([item.decode('utf-8') if isinstance(item, bytes) else str(item) for item in data], dtype='U')
                                else:
                                    # Check for string representations of bytes
                                    data_list = data.tolist()
                                    cleaned = []
                                    for item in data_list:
                                        item_str = str(item)
                                        if item_str.startswith("b'") and item_str.endswith("'") and len(item_str) > 4:
                                            cleaned.append(item_str[2:-1])
                                        elif item_str.startswith('b"') and item_str.endswith('"') and len(item_str) > 4:
                                            cleaned.append(item_str[2:-1])
                                        else:
                                            cleaned.append(item_str)
                                    data = np.array(cleaned, dtype='U')
                            var_dict[key] = data
                        except Exception as e:
                            warnings.warn(f"Could not read var['{key}']: {e}")
                            continue
                
                if var_dict:
                    result['var'] = pd.DataFrame(var_dict, index=var_names)
                else:
                    result['var'] = pd.DataFrame(index=var_names)
            else:
                result['var'] = pd.DataFrame(index=var_names)
        
        # Read obsm (cell embeddings like UMAP, PCA)
        if load_obsm and 'obsm' in f:
            obsm_dict = {}
            for key in f['obsm'].keys():
                try:
                    obsm_dict[key] = f['obsm'][key][:]
                except Exception as e:
                    warnings.warn(f"Could not read obsm['{key}']: {e}")
                    continue
            result['obsm'] = obsm_dict
        
        # Read uns (unstructured metadata)
        if load_uns and 'uns' in f:
            uns_dict = {}
            def read_uns_group(name, obj):
                try:
                    if isinstance(obj, h5py.Dataset):
                        data = obj[:]
                        # Try to decode if string
                        if data.dtype.kind == 'S':
                            data = decode_h5_strings(data)
                        uns_dict[name] = data
                    elif isinstance(obj, h5py.Group):
                        # For groups, store as dict
                        group_dict = {}
                        for k in obj.keys():
                            if isinstance(obj[k], h5py.Dataset):
                                d = obj[k][:]
                                if d.dtype.kind == 'S':
                                    d = decode_h5_strings(d)
                                group_dict[k] = d
                        uns_dict[name] = group_dict
                except Exception as e:
                    warnings.warn(f"Could not read uns['{name}']: {e}")
            
            f['uns'].visititems(read_uns_group)
            result['uns'] = uns_dict

        # Read layers (additional expression matrices)
        if load_layers and 'layers' in f:
            layers_dict = {}
            for layer_name, layer_node in f['layers'].items():
                try:
                    layers_dict[layer_name] = _read_matrix(layer_node, n_cols=len(var_names))
                except Exception as e:
                    warnings.warn(f"Could not read layer '{layer_name}': {e}")
                    continue
            if layers_dict:
                result['layers'] = layers_dict

        # Read raw expression data
        if load_raw and 'raw' in f:
            raw_group = f['raw']
            raw_data = {}

            # Raw var names
            raw_var_names = None
            if '_index' in raw_group.get('var', {}):
                raw_var_names_raw = raw_group['var']['_index'][:]
                if isinstance(raw_var_names_raw, np.ndarray):
                    if raw_var_names_raw.dtype.kind == 'S':
                        raw_var_names = raw_var_names_raw.astype('U')
                    else:
                        raw_var_names = raw_var_names_raw.astype(str)
                else:
                    raw_var_names = decode_h5_strings(raw_var_names_raw)
            elif 'var_names' in raw_group:
                raw_var_names_raw = raw_group['var_names'][:]
                if isinstance(raw_var_names_raw, np.ndarray):
                    if raw_var_names_raw.dtype.kind == 'S':
                        raw_var_names = raw_var_names_raw.astype('U')
                    else:
                        raw_var_names = raw_var_names_raw.astype(str)
                else:
                    raw_var_names = decode_h5_strings(raw_var_names_raw)

            if isinstance(raw_var_names, np.ndarray) and raw_var_names.dtype.kind != 'U':
                raw_var_names = raw_var_names.astype('U')

            # Raw var dataframe
            raw_var_dict = {}
            if 'var' in raw_group:
                for key in raw_group['var'].keys():
                    if key == '_index':
                        continue
                    try:
                        data = raw_group['var'][key][:]
                        if isinstance(data, np.ndarray) and data.dtype.kind == 'S':
                            data = data.astype('U')
                        raw_var_dict[key] = data
                    except Exception as e:
                        warnings.warn(f"Could not read raw['var']['{key}']: {e}")
                        continue

            if raw_var_dict:
                raw_var_df = pd.DataFrame(raw_var_dict, index=raw_var_names)
            else:
                raw_var_df = pd.DataFrame(index=raw_var_names)

            raw_data['var_names'] = raw_var_names
            raw_data['var'] = raw_var_df

            # Raw matrix
            if 'X' in raw_group:
                try:
                    raw_data['X'] = _read_matrix(raw_group['X'],
                                                n_cols=len(raw_var_names) if raw_var_names is not None else None)
                except Exception as e:
                    warnings.warn(f"Could not read raw['X']: {e}")
            result['raw'] = raw_data
    
    return result


def read_h5ad_to_anndata(filepath, load_obsm=False, load_uns=False):
    """
    Read h5ad file using h5py and convert to AnnData object
    
    This function reads the data using h5py and then creates an AnnData object,
    which can help bypass encoding issues.
    
    Parameters
    ----------
    filepath : str or Path
        Path to h5ad file
    load_obsm : bool
        Whether to load cell embeddings (default: False)
    load_uns : bool
        Whether to load unstructured metadata (default: False)
        
    Returns
    -------
    ad.AnnData
        AnnData object with loaded data
    """
    import anndata as ad
    
    # Read data using h5py
    data = read_h5ad_with_h5py(
        filepath,
        load_X=True,
        load_obs=True,
        load_var=True,
        load_obsm=load_obsm,
        load_uns=load_uns,
        load_layers=True,
        load_raw=True
    )
    
    # Create AnnData object
    adata = ad.AnnData(
        X=data['X'],
        obs=data['obs'],
        var=data['var']
    )
    
    # Set names - ensure they're properly decoded unicode strings
    obs_names = data['obs_names']
    var_names = data['var_names']
    
    # Ensure var_names are unicode strings (not bytes or string representations)
    if isinstance(var_names, np.ndarray):
        # Convert to unicode if not already
        if var_names.dtype.kind != 'U':
            var_names = var_names.astype('U')
        
        # Clean any string representations of bytes
        var_names_list = var_names.tolist()
        var_names_clean = []
        for v in var_names_list:
            v_str = str(v).strip()
            # Handle string representations like "b'ENSG00000...'"
            if v_str.startswith("b'") and v_str.endswith("'") and len(v_str) > 4:
                var_names_clean.append(v_str[2:-1])
            elif v_str.startswith('b"') and v_str.endswith('"') and len(v_str) > 4:
                var_names_clean.append(v_str[2:-1])
            else:
                var_names_clean.append(v_str)
        var_names = np.array(var_names_clean, dtype='U')
    else:
        var_names = np.array([str(v).strip("b'\"").strip() if str(v).startswith("b") else str(v) for v in var_names], dtype='U')
    
    # Ensure obs_names are unicode strings
    if isinstance(obs_names, np.ndarray):
        if obs_names.dtype.kind != 'U':
            obs_names = obs_names.astype('U')
        
        obs_names_list = obs_names.tolist()
        obs_names_clean = []
        for v in obs_names_list:
            v_str = str(v).strip()
            if v_str.startswith("b'") and v_str.endswith("'") and len(v_str) > 4:
                obs_names_clean.append(v_str[2:-1])
            elif v_str.startswith('b"') and v_str.endswith('"') and len(v_str) > 4:
                obs_names_clean.append(v_str[2:-1])
            else:
                obs_names_clean.append(v_str)
        obs_names = np.array(obs_names_clean, dtype='U')
    else:
        obs_names = np.array([str(v).strip("b'\"").strip() if str(v).startswith("b") else str(v) for v in obs_names], dtype='U')
    
    adata.obs_names = obs_names
    adata.var_names = var_names
    
    # Add additional layers if loaded
    for layer_name, matrix in data.get('layers', {}).items():
        adata.layers[layer_name] = matrix

    # Add raw data if available
    raw_info = data.get('raw')
    if raw_info and raw_info.get('X') is not None:
        adata.raw = ad.Raw(adata, X=raw_info['X'], var=raw_info.get('var'))

    # Add obsm if loaded
    if load_obsm and 'obsm' in data:
        for key, value in data['obsm'].items():
            adata.obsm[key] = value
    
    # Add uns if loaded
    if load_uns and 'uns' in data:
        for key, value in data['uns'].items():
            adata.uns[key] = value
    
    return adata


def safe_read_h5ad(filepath, fallback_to_h5py=True, **kwargs):
    """
    Safely read h5ad file, falling back to h5py if anndata fails
    
    This is a drop-in replacement for sc.read_h5ad() that automatically
    falls back to h5py-based reading if anndata encounters encoding issues.
    
    Parameters
    ----------
    filepath : str or Path
        Path to h5ad file
    fallback_to_h5py : bool
        If True, use h5py fallback if anndata fails (default: True)
    **kwargs
        Additional arguments passed to sc.read_h5ad (ignored if fallback is used)
        
    Returns
    -------
    ad.AnnData
        AnnData object
    """
    import scanpy as sc
    
    # Try standard anndata/scanpy read first
    if fallback_to_h5py:
        try:
            return sc.read_h5ad(filepath, **kwargs)
        except (UnicodeDecodeError, ValueError, KeyError, AttributeError, 
                Exception) as e:
            # Catch all exceptions including IORegistryError and others
            # If encoding or compatibility issues, use h5py fallback
            import warnings
            error_type = type(e).__name__
            error_msg = str(e)[:200] if len(str(e)) > 200 else str(e)
            warnings.warn(
                f"Standard h5ad read failed ({error_type}: {error_msg}). "
                f"Falling back to h5py-based reader.",
                UserWarning
            )
            return read_h5ad_to_anndata(filepath, load_obsm=True, load_uns=False)
    else:
        return sc.read_h5ad(filepath, **kwargs)

