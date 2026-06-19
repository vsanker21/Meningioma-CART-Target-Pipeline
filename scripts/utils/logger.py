"""
Logging utility for the pipeline
"""
import logging
import sys
import io
from pathlib import Path
from datetime import datetime


def _sanitize_component(value: str) -> str:
    """Sanitize dynamic filename components for filesystem safety."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in str(value))


def setup_logger(
    name: str = "cart_discovery",
    log_dir: str = "results/logs",
    level: int = logging.INFO,
    run_id: str | None = None,
    reset_handlers: bool = True,
):
    """
    Set up logger for the pipeline
    
    Parameters
    ----------
    name : str
        Logger name
    log_dir : str
        Directory to save log files
    level : int
        Logging level
        
    Returns
    -------
    logging.Logger
        Configured logger
    """
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if reset_handlers and logger.handlers:
        for handler in list(logger.handlers):
            try:
                handler.flush()
            except Exception:
                pass
            try:
                handler.close()
            except Exception:
                pass
            logger.removeHandler(handler)
    
    timestamp = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp = _sanitize_component(timestamp)
    log_file = log_path / f"{_sanitize_component(name)}_{timestamp}.log"
    
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    
    # Console handler with robust UTF-8 handling on Windows
    stream = sys.stdout
    if sys.platform == "win32":
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
                stream = sys.stdout
            elif hasattr(sys.stdout, "buffer"):
                stream = io.TextIOWrapper(
                    sys.stdout.buffer,
                    encoding="utf-8",
                    errors="replace",
                    line_buffering=True,
                )
        except Exception:
            if hasattr(sys.stdout, "buffer"):
                stream = io.TextIOWrapper(
                    sys.stdout.buffer,
                    encoding="utf-8",
                    errors="replace",
                    line_buffering=True,
                )
    console_handler = logging.StreamHandler(stream)
    console_handler.setLevel(level)
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False
    logger.log_file = str(log_file)
    logger.run_id = timestamp
    
    return logger

