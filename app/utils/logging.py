# app/utils/logging.py
import logging
import sys
from app.config.settings import settings

def setup_logger(name: str) -> logging.Logger:
    """
    Configures and returns a structured logger for the application.
    """
    logger = logging.getLogger(name)
    
    # Prevent adding handlers multiple times if instantiated repeatedly
    if logger.hasHandlers():
        return logger

    # Set log level based on environment
    log_level = logging.DEBUG if settings.DEBUG else logging.INFO
    logger.setLevel(log_level)

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)

    # Create formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(console_handler)
    
    # Do not propagate to root logger to avoid double-logging
    logger.propagate = False

    return logger