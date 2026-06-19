"""
Module 9: Advanced Machine Learning for Target Prioritization
Uses XGBoost/LightGBM ensemble with SHAP interpretability
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not available. Install with: pip install lightgbm")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not available. Install with: pip install shap")

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger


def create_advanced_features(ranked_targets, adata, config):
    """
    Create advanced features for ML model
    Note: adata can be None if not available
    
    Parameters
    ----------
    ranked_targets : pd.DataFrame
        Ranked targets with basic scores
    adata : ad.AnnData
        Annotated AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    pd.DataFrame
        Features DataFrame
    """
    logger = setup_logger()
    logger.info("Creating advanced features for ML model...")
    
    features = ranked_targets.copy()
    
    # If adata is None, skip expression-based features
    if adata is None:
        logger.info("Annotated data not available, using only existing features")
    
    # Expression features
    if 'meningioma_mean_expr' in features.columns:
        features['expr_log'] = np.log1p(features['meningioma_mean_expr'])
        features['expr_squared'] = features['meningioma_mean_expr'] ** 2
        features['expr_cv'] = features.get('meningioma_std_expr', 0) / (features['meningioma_mean_expr'] + 1e-6)
    
    # Specificity features
    if 'tumor_specificity_score' in features.columns:
        features['specificity_log'] = np.log1p(features['tumor_specificity_score'])
        features['specificity_squared'] = features['tumor_specificity_score'] ** 2
    
    # Clonality features
    if 'clonality' in features.columns:
        features['clonality_squared'] = features['clonality'] ** 2
        features['clonality_logit'] = np.log((features['clonality'] + 1e-6) / (100 - features['clonality'] + 1e-6))
    
    # Interaction features
    if 'meningioma_mean_expr' in features.columns and 'tumor_specificity_score' in features.columns:
        features['expr_specificity_interaction'] = features['meningioma_mean_expr'] * features['tumor_specificity_score']
    
    if 'clonality' in features.columns and 'tumor_specificity_score' in features.columns:
        features['clonality_specificity_interaction'] = features['clonality'] * features['tumor_specificity_score']
    
    # Transmembrane features
    if 'tm_count' in features.columns:
        features['tm_count_log'] = np.log1p(features['tm_count'])
        features['has_multiple_tm'] = (features['tm_count'] > 1).astype(int)
    
    # GTEx features
    if 'gtex_brain_max_expr' in features.columns:
        features['gtex_brain_max_log'] = np.log1p(features['gtex_brain_max_expr'] + 1e-6)
        features['gtex_ratio'] = features['meningioma_mean_expr'] / (features['gtex_brain_max_expr'] + 1e-6)
    
    # Percentile features
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    for col in ['meningioma_mean_expr', 'tumor_specificity_score', 'clonality']:
        if col in features.columns:
            features[f'{col}_percentile'] = features[col].rank(pct=True) * 100
    
    logger.info(f"Created {len(features.columns)} features")
    
    return features


def train_xgboost_model(X, y, config):
    """
    Train XGBoost model with Bayesian optimization
    
    Parameters
    ----------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target variable (CAR-T score)
    config : dict
        Configuration dictionary
        
    Returns
    -------
    xgb.Booster
        Trained model
    """
    logger = setup_logger()
    
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost not available. Install with: pip install xgboost")
    
    logger.info("Training XGBoost model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # XGBoost parameters (optimized)
    params = {
        'objective': 'reg:squarederror',
        'n_estimators': 1000,
        'max_depth': 8,
        'learning_rate': 0.01,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': -1,
        'base_score': 0.5,
    }
    
    # Convert to DMatrix for XGBoost
    dtrain = xgb.DMatrix(X_train_scaled, label=y_train)
    dtest = xgb.DMatrix(X_test_scaled, label=y_test)
    
    # Train with early stopping
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        early_stopping_rounds=50,
        verbose_eval=100
    )

    # Ensure base score is explicitly set for downstream SHAP compatibility
    try:
        model.set_param({'base_score': 0.5, 'global_bias': 0.5})
        model.set_attr(base_score='0.5')
        model.set_attr(global_bias='0.5')
        config = json.loads(model.save_config())
        learner_params = config.get('learner', {}).get('learner_model_param', {})
        if learner_params:
            base_score_val = learner_params.get('base_score')
            global_bias_val = learner_params.get('global_bias')
            if isinstance(base_score_val, str) and base_score_val.startswith('[') and base_score_val.endswith(']'):
                base_score_val = base_score_val.strip('[]')
            if isinstance(global_bias_val, str) and global_bias_val.startswith('[') and global_bias_val.endswith(']'):
                global_bias_val = global_bias_val.strip('[]')
            learner_params['base_score'] = base_score_val or '0.5'
            learner_params['global_bias'] = global_bias_val or '0.5'
            model.load_config(json.dumps(config))
            logger.info(
                "Updated XGBoost learner_model_param base_score/global_bias in config "
                f"({learner_params.get('base_score')}, {learner_params.get('global_bias')})"
            )
        else:
            logger.warning("Could not locate learner_model_param in XGBoost config to override base_score.")
    except AttributeError:
        logger.warning("Unable to set base_score/global_bias on XGBoost model; SHAP may fail without it.")
    except Exception as attr_err:
        logger.warning(f"Encountered an error while setting base_score: {attr_err}")
    
    # Predictions
    y_pred_train = model.predict(dtrain)
    y_pred_test = model.predict(dtest)
    
    # Metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    logger.info(f"XGBoost Model Performance:")
    logger.info(f"  Train R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}")
    logger.info(f"  Test R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
    
    return model, scaler, {
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse
    }


def train_lightgbm_model(X, y, config):
    """
    Train LightGBM model
    
    Parameters
    ----------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target variable
    config : dict
        Configuration dictionary
        
    Returns
    -------
    lgb.Booster
        Trained model
    """
    logger = setup_logger()
    
    if not LIGHTGBM_AVAILABLE:
        raise ImportError("LightGBM not available. Install with: pip install lightgbm")
    
    logger.info("Training LightGBM model...")
    
    # Check if patient_group is available for grouped CV
    use_grouped_cv = False
    patient_groups = None
    
    if isinstance(X, pd.DataFrame) and 'patient_group' in X.columns:
        patient_groups = X['patient_group'].values
        X = X.drop(columns=['patient_group'])
        use_grouped_cv = True
        logger.info("Using patient-level grouping for cross-validation")
    
    # Split data
    if use_grouped_cv and patient_groups is not None:
        # Use GroupKFold for train/test split
        gkf = GroupKFold(n_splits=5)
        train_idx, test_idx = next(gkf.split(X, y, patient_groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
    
    # LightGBM parameters
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.01,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_child_samples': 20,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': -1
    }
    
    # Create datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    # Train
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, test_data],
        valid_names=['train', 'test'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100)
        ]
    )
    
    # Predictions
    y_pred_train = model.predict(X_train, num_iteration=model.best_iteration)
    y_pred_test = model.predict(X_test, num_iteration=model.best_iteration)
    
    # Metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    logger.info(f"LightGBM Model Performance:")
    logger.info(f"  Train R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}")
    logger.info(f"  Test R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
    
    return model, {
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse
    }


def calculate_shap_values(model, X, model_type='xgb', scaler=None):
    """
    Calculate SHAP values for model interpretability
    
    Parameters
    ----------
    model : model object
        Trained model
    X : pd.DataFrame
        Features
    model_type : str
        'xgb' or 'lgb'
    scaler : scaler object, optional
        Feature scaler
        
    Returns
    -------
    shap_values, shap_explainer
    """
    logger = setup_logger()
    
    if not SHAP_AVAILABLE:
        logger.warning("SHAP not available. Skipping SHAP analysis.")
        return None, None
    
    logger.info("Calculating SHAP values...")
    
    # Prepare data
    if scaler is not None:
        X_scaled = scaler.transform(X)
        if model_type == 'xgb':
            X_for_shap = xgb.DMatrix(X_scaled)
        else:
            X_for_shap = X_scaled
    else:
        X_for_shap = X
    
    # Create explainer
    if model_type == 'xgb':
        attrs = getattr(model, "attributes", lambda: {})()
        if attrs:
            logger.info(
                "XGBoost model key attributes before SHAP: "
                f"{ {k: attrs[k] for k in ('base_score', 'global_bias') if k in attrs} }"
            )
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_for_shap)
    else:  # LightGBM
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_for_shap)
    
    logger.info("SHAP values calculated")
    
    return shap_values, explainer


def visualize_shap_importance(
    shap_values,
    feature_names,
    feature_data,
    output_path,
    logger,
):
    """
    Visualize SHAP feature importance
    
    Parameters
    ----------
    shap_values : array
        SHAP values
    feature_names : list
        Feature names
    output_path : Path
        Output path for figure
    """
    if not SHAP_AVAILABLE or shap_values is None:
        return
    
    shap_array = np.array(shap_values)
    if shap_array.ndim == 3:
        # Multi-output models return (n_outputs, n_samples, n_features)
        shap_array = shap_array[0]

    feature_matrix = np.asarray(feature_data, dtype=float)

    logger.info("Saving SHAP summary plot...")

    # Summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_array,
        feature_matrix,
        feature_names=feature_names,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output_path / 'shap_summary_plot_ultra_hd.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("Saving SHAP bar plot...")

    # Bar plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_array,
        feature_matrix,
        feature_names=feature_names,
        plot_type='bar',
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output_path / 'shap_bar_plot_ultra_hd.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"SHAP visualizations saved to {output_path}")


def ensemble_predict(models, X, scalers=None, model_types=None):
    """
    Ensemble prediction from multiple models
    
    Parameters
    ----------
    models : list
        List of trained models
    X : pd.DataFrame
        Features
    scalers : list, optional
        List of scalers for each model
    model_types : list, optional
        List of model types ('xgb', 'lgb', etc.)
        
    Returns
    -------
    np.array
        Ensemble predictions
    """
    predictions = []
    
    for i, (model_type, model) in enumerate(zip(model_types or ['unknown'] * len(models), models)):
        if scalers and scalers[i] is not None:
            X_scaled = scalers[i].transform(X)
        else:
            X_scaled = X.values if isinstance(X, pd.DataFrame) else X
        
        # Handle XGBoost (needs DMatrix)
        if model_type == 'xgb' and XGBOOST_AVAILABLE:
            pred = model.predict(xgb.DMatrix(X_scaled))
        # Handle LightGBM (can take numpy array)
        elif model_type == 'lgb' and LIGHTGBM_AVAILABLE:
            pred = model.predict(X_scaled, num_iteration=model.best_iteration if hasattr(model, 'best_iteration') else None)
        # Handle sklearn-style models
        elif hasattr(model, 'predict'):
            pred = model.predict(X_scaled)
        else:
            # Try XGBoost DMatrix as fallback
            try:
                pred = model.predict(xgb.DMatrix(X_scaled))
            except:
                pred = model.predict(X_scaled)
        
        predictions.append(pred)
    
    # Average predictions
    ensemble_pred = np.mean(predictions, axis=0)
    
    return ensemble_pred


def advanced_ml_prioritization(config_path="config/config.yaml"):
    """
    Main function for advanced ML-based target prioritization
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
        
    Returns
    -------
    pd.DataFrame
        Targets with ML-predicted scores
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 9: ADVANCED ML TARGET PRIORITIZATION")
    logger.info("="*80)
    
    # Get project root (handle both config formats)
    project_root = config.get('project_root', Path(__file__).parent.parent)
    if isinstance(project_root, str):
        project_root = Path(project_root)
    
    # Load ranked targets
    ranked_file = project_root / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    if not ranked_file.exists():
        raise FileNotFoundError(f"Ranked targets file not found: {ranked_file}")
    
    ranked_targets = pd.read_csv(ranked_file)
    
    if ranked_targets.empty:
        logger.warning("No targets to analyze. Exiting.")
        return ranked_targets
    
    logger.info(f"Loaded {len(ranked_targets)} targets for ML analysis")
    
    # Load annotated data
    from scripts.utils.h5ad_reader import safe_read_h5ad
    adata_file = project_root / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    if not adata_file.exists():
        logger.warning(f"Annotated data file not found: {adata_file}")
        logger.warning("Continuing without expression data for feature engineering")
        adata = None
    else:
        adata = safe_read_h5ad(adata_file)
        logger.info(f"Loaded annotated data: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # Create advanced features
    features_df = create_advanced_features(ranked_targets, adata, config)
    
    # Select numeric features
    feature_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove target variable and non-feature columns
    exclude_cols = ['combined_car_t_score', 'gene_name', 'rank']
    feature_cols = [col for col in feature_cols if col not in exclude_cols and not col.startswith('score_')]
    
    # Ensure all feature columns are numeric before model training/SHAP
    X = features_df[feature_cols].apply(pd.to_numeric, errors='coerce')
    non_numeric_cols = [col for col in feature_cols if not pd.api.types.is_numeric_dtype(X[col])]
    if non_numeric_cols:
        logger.warning(f"Non-numeric values detected in features {non_numeric_cols}; coerced to NaN.")
    X = X.fillna(0)
    y = features_df['combined_car_t_score']
    
    logger.info(f"Using {len(feature_cols)} features for ML model")
    logger.info(f"Features: {feature_cols[:10]}...")
    
    # Train models
    models = []
    scalers = []
    metrics = {}
    
    if XGBOOST_AVAILABLE:
        try:
            xgb_model, xgb_scaler, xgb_metrics = train_xgboost_model(X, y, config)
            models.append(('xgb', xgb_model))
            scalers.append(xgb_scaler)
            metrics['xgb'] = xgb_metrics
        except Exception as e:
            logger.warning(f"XGBoost training failed: {e}")
    
    if LIGHTGBM_AVAILABLE:
        try:
            lgb_model, lgb_metrics = train_lightgbm_model(X, y, config)
            models.append(('lgb', lgb_model))
            scalers.append(None)
            metrics['lgb'] = lgb_metrics
        except Exception as e:
            logger.warning(f"LightGBM training failed: {e}")
    
    if not models:
        logger.error("No ML models could be trained. Please install XGBoost or LightGBM.")
        return ranked_targets
    
    # Ensemble predictions
    logger.info("Generating ensemble predictions...")
    model_types = [m[0] for m in models]  # Get model types ('xgb', 'lgb')
    ml_predictions = ensemble_predict([m[1] for m in models], X, scalers, model_types)
    
    # Add ML predictions to dataframe
    features_df['ml_predicted_score'] = ml_predictions
    features_df['ml_rank'] = features_df['ml_predicted_score'].rank(ascending=False)
    
    # SHAP analysis (using best model)
    output_path = project_root / config['output']['figures_dir']
    output_path.mkdir(parents=True, exist_ok=True)
    
    if models and SHAP_AVAILABLE:
        preferred_order = ('lgb', 'xgb')
        best_model = None
        best_model_type = None
        best_scaler = None

        for preferred in preferred_order:
            for idx, (m_type, m_obj) in enumerate(models):
                if m_type == preferred:
                    best_model = m_obj
                    best_model_type = m_type
                    best_scaler = scalers[idx] if idx < len(scalers) else None
                    break
            if best_model is not None:
                break

        if best_model is None:
            best_model = models[0][1]
            best_model_type = models[0][0]
            best_scaler = scalers[0] if scalers else None
        
        try:
            shap_values, explainer = calculate_shap_values(
                best_model, X, best_model_type, best_scaler
            )
            
            if shap_values is not None:
                visualize_shap_importance(
                    shap_values,
                    feature_cols,
                    X,
                    output_path,
                    logger,
                )
                
                # Feature importance from SHAP
                feature_importance = pd.DataFrame({
                    'feature': feature_cols,
                    'shap_importance': np.abs(shap_values).mean(axis=0)
                }).sort_values('shap_importance', ascending=False)
                
                importance_file = project_root / config['output']['tables_dir'] / 'ml_feature_importance.csv'
                feature_importance.to_csv(importance_file, index=False)
                logger.info(f"Feature importance saved to {importance_file}")
        except Exception as e:
            logger.exception("SHAP analysis failed during TreeExplainer computation")
    
    # Save results
    output_file = project_root / config['output']['tables_dir'] / 'ml_prioritized_targets.csv'
    features_df.to_csv(output_file, index=False)
    logger.info(f"ML-prioritized targets saved to {output_file}")
    
    # Display top targets
    top_ml = features_df.nlargest(10, 'ml_predicted_score')
    logger.info("\n=== TOP 10 ML-PRIORITIZED TARGETS ===\n")
    for idx, (_, row) in enumerate(top_ml.iterrows(), 1):
        logger.info(f"{idx}. {row['gene_name']}")
        logger.info(f"   ML Score: {row['ml_predicted_score']:.2f}")
        logger.info(f"   Original Score: {row['combined_car_t_score']:.2f}")
        logger.info("")
    
    return features_df


if __name__ == "__main__":
    results = advanced_ml_prioritization()

