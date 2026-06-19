"""
Run Advanced Analysis Modules 14, 15, and 16
- Module 14: Cell-Cell Communication
- Module 15: Variational Autoencoders (VAE)
- Module 16: Graph Neural Networks (GNN)
"""
import sys
from pathlib import Path
import argparse
import subprocess
import warnings
import inspect
from typing import Dict, Iterable, Optional

warnings.filterwarnings('ignore')

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from scripts.utils.logger import setup_logger
from scripts.utils.config_loader import load_config

def import_module_from_file(module_name, file_path):
    """Import module from file path"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

def _maybe_sync_results(summary: dict):
    """
    Optional post-processing step:
    log key metrics from advanced modules so downstream automation can pick them up.
    """
    if not summary:
        return
    logger = setup_logger()
    if 'vae' in summary and summary['vae']:
        logger.info(
            "VAE summary: latent shape %s; rare cells %s",
            summary['vae'].get('latent_representations', ()).shape if isinstance(summary['vae'], dict) else "N/A",
            len(summary['vae'].get('rare_cells', [])) if isinstance(summary['vae'], dict) else "N/A",
        )
    if 'gnn' in summary and summary['gnn']:
        network_stats = summary['gnn'].get('network_stats', {})
        logger.info(
            "GNN summary: nodes=%s edges=%s density=%.4f",
            network_stats.get('num_nodes'),
            network_stats.get('num_edges'),
            network_stats.get('density', 0.0),
        )


def _run_module(
    label: str,
    import_name: str,
    file_path: Path,
    callable_name: str,
    enabled: bool,
    logger,
    *,
    config_path: str,
):
    if not enabled:
        logger.info("Skipping %s (disabled via CLI).", label)
        return None

    logger.info("\n" + "=" * 80)
    logger.info("MODULE %s", label.upper())
    logger.info("=" * 80)
    try:
        module = import_module_from_file(import_name, file_path)
        result_callable = getattr(module, callable_name)

        if 'config_path' in inspect.signature(result_callable).parameters:
            result = result_callable(config_path=config_path)
        else:
            result = result_callable()

        logger.info("✅ Module %s completed successfully", label)
        return result
    except Exception as exc:  # pragma: no cover - automation safeguard
        logger.error("❌ Module %s failed: %s", label, exc, exc_info=True)
        return None


def run_advanced_modules(
    *,
    config_path: str = "config/config.yaml",
    modules: Optional[Iterable[str]] = None,
    skip: Optional[Iterable[str]] = None,
    refresh_ranking: bool = False,
    summary: bool = True,
    logger=None,
) -> Dict[str, Optional[object]]:
    """
    Programmatic entry point for running advanced modules.

    Parameters
    ----------
    config_path : str
        Path to configuration file.
    modules : Iterable[str], optional
        Specific modules to run (e.g., ["15", "16"]). If None, defaults to all.
    skip : Iterable[str], optional
        Modules to skip.
    refresh_ranking : bool
        Whether to re-run Module 6 scoring after completion.
    summary : bool
        Whether to emit execution summary logs.
    logger : logging.Logger, optional
        Existing logger to reuse. If None, a new logger is created.
    """
    selected_only = {str(m) for m in modules or []}
    skipped = {str(m) for m in skip or []}

    def is_enabled(module_id: str) -> bool:
        if selected_only and module_id not in selected_only:
            return False
        if module_id in skipped:
            return False
        return True

    logger = logger or setup_logger()
    config = load_config(config_path)

    config_root = config.get('project_root')
    if config_root:
        project_path = Path(config_root)
        if not project_path.is_absolute():
            project_path = (project_root / project_path).resolve()
    else:
        project_path = project_root

    scripts_dir = project_path / 'scripts'

    logger.info("=" * 80)
    logger.info("RUNNING ADVANCED ANALYSIS MODULES 14, 15, 16")
    logger.info("=" * 80)

    results: Dict[str, Optional[object]] = {}

    results['communication'] = _run_module(
        "14: CELL-CELL COMMUNICATION",
        "cell_communication",
        scripts_dir / '14_cell_cell_communication.py',
        "run_cell_communication_analysis",
        is_enabled("14"),
        logger,
        config_path=config_path,
    )

    results['vae'] = _run_module(
        "15: VARIATIONAL AUTOENCODER",
        "vae",
        scripts_dir / '15_variational_autoencoder.py',
        "run_vae_analysis",
        is_enabled("15"),
        logger,
        config_path=config_path,
    )

    results['gnn'] = _run_module(
        "16: GRAPH NEURAL NETWORK",
        "gnn",
        scripts_dir / '16_graph_neural_network.py',
        "run_gnn_analysis",
        is_enabled("16"),
        logger,
        config_path=config_path,
    )

    if summary:
        logger.info("\n" + "=" * 80)
        logger.info("EXECUTION SUMMARY")
        logger.info("=" * 80)
        logger.info(
            "Module 14 (Communication): %s",
            "✅" if results.get('communication') is not None else "❌ (skipped or failed)",
        )
        logger.info(
            "Module 15 (VAE): %s",
            "✅" if results.get('vae') is not None else "❌ (skipped or failed)",
        )
        logger.info(
            "Module 16 (GNN): %s",
            "✅" if results.get('gnn') is not None else "❌ (skipped or failed)",
        )

    _maybe_sync_results(results)

    if refresh_ranking:
        logger.info("Refreshing Module 6 scoring to integrate advanced module outputs...")
        score_script = scripts_dir / '06_scoring_ranking.py'
        try:
            subprocess.check_call([sys.executable, str(score_script)])
            logger.info("Module 6 scoring refreshed successfully.")
        except subprocess.CalledProcessError as exc:  # pragma: no cover - automation safeguard
            logger.error("Failed to refresh Module 6 scoring: %s", exc)

    logger.info("\nAdvanced module execution complete.")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run advanced analysis modules 14, 15, and 16."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["14", "15", "16"],
        help="Run only the specified modules.",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        choices=["14", "15", "16"],
        help="Skip the specified modules.",
    )
    parser.add_argument(
        "--refresh-ranking",
        action="store_true",
        help="After running modules, refresh module 6 scoring to capture new metrics.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Suppress detailed execution summary logs.",
    )
    args = parser.parse_args()

    run_advanced_modules(
        config_path=args.config,
        modules=args.only,
        skip=args.skip,
        refresh_ranking=args.refresh_ranking,
        summary=not args.no_summary,
    )


if __name__ == "__main__":
    main()

