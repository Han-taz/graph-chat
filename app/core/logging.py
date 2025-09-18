"""Loguru를 사용한 중앙화된 로깅 설정"""

import os
import sys
from pathlib import Path

from loguru import logger


class LogConfig:
    """로깅 설정"""

    # Log levels
    LEVEL_DEBUG = "DEBUG"
    LEVEL_INFO = "INFO"
    LEVEL_WARNING = "WARNING"
    LEVEL_ERROR = "ERROR"
    LEVEL_CRITICAL = "CRITICAL"

    # Default settings
    DEFAULT_LEVEL = LEVEL_INFO
    DEFAULT_FORMAT = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    # File settings
    LOG_DIR = Path("logs")
    LOG_FILE = LOG_DIR / "app.log"
    LOG_FILE_ROTATION = "100 MB"
    LOG_FILE_RETENTION = "10 days"
    LOG_FILE_COMPRESSION = "zip"

    # Production format (JSON for better parsing)
    PRODUCTION_FORMAT = (
        '{"time": "{time:YYYY-MM-DD HH:mm:ss.SSS}", '
        '"level": "{level}", '
        '"logger": "{name}", '
        '"function": "{function}", '
        '"line": {line}, '
        '"message": "{message}"}'
    )


def setup_logging(
    level: str = LogConfig.DEFAULT_LEVEL,
    log_to_file: bool = True,
    log_to_console: bool = True,
    log_format: str | None = None,
    production: bool = False,
    serialize: bool = False,
) -> None:
    """
    Setup centralized logging configuration

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_to_file: Whether to log to file
        log_to_console: Whether to log to console
        log_format: Custom log format (uses default if None)
        production: Use production settings (JSON format, no colors)
        serialize: Serialize logs to JSON
    """
    # Remove default logger
    logger.remove()

    # Determine format
    if log_format is None:
        if production:
            log_format = LogConfig.PRODUCTION_FORMAT
        else:
            log_format = LogConfig.DEFAULT_FORMAT

    # Console logging
    if log_to_console:
        logger.add(
            sys.stderr,
            format=log_format,
            level=level,
            colorize=not production,
            serialize=serialize,
            backtrace=True,
            diagnose=not production,
        )

    # File logging
    if log_to_file:
        # Create log directory if it doesn't exist
        LogConfig.LOG_DIR.mkdir(exist_ok=True)

        # Add file handler
        logger.add(
            LogConfig.LOG_FILE,
            format=LogConfig.PRODUCTION_FORMAT if production else log_format,
            level=level,
            rotation=LogConfig.LOG_FILE_ROTATION,
            retention=LogConfig.LOG_FILE_RETENTION,
            compression=LogConfig.LOG_FILE_COMPRESSION,
            serialize=serialize,
            backtrace=True,
            diagnose=True,
            enqueue=True,  # Thread-safe
        )

        # Add error log file
        error_log = LogConfig.LOG_DIR / "error.log"
        logger.add(
            error_log,
            format=LogConfig.PRODUCTION_FORMAT if production else log_format,
            level="ERROR",
            rotation=LogConfig.LOG_FILE_ROTATION,
            retention="30 days",
            compression=LogConfig.LOG_FILE_COMPRESSION,
            serialize=serialize,
            backtrace=True,
            diagnose=True,
            enqueue=True,
        )

    logger.info(f"Logging configured - Level: {level}, Production: {production}")


def get_logger(name: str | None = None) -> "logger":
    """
    Get a logger instance

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance
    """
    if name:
        return logger.bind(name=name)
    return logger


# Convenience functions for different environments
def setup_development_logging(level: str = "DEBUG") -> None:
    """Setup logging for development environment"""
    setup_logging(
        level=level,
        log_to_file=True,
        log_to_console=True,
        production=False,
        serialize=False,
    )
    logger.info("Development logging configured")


def setup_production_logging(level: str = "INFO") -> None:
    """Setup logging for production environment"""
    setup_logging(
        level=level,
        log_to_file=True,
        log_to_console=True,
        production=True,
        serialize=True,
    )
    logger.info("Production logging configured")


def setup_testing_logging(level: str = "WARNING") -> None:
    """Setup logging for testing environment"""
    setup_logging(
        level=level,
        log_to_file=False,
        log_to_console=True,
        production=False,
        serialize=False,
    )
    logger.info("Testing logging configured")


# Initialize default logging on import
# This can be overridden by calling setup_logging() again
env = os.getenv("ENVIRONMENT", "development").lower()

if env == "production":
    setup_production_logging()
elif env == "testing":
    setup_testing_logging()
else:
    setup_development_logging()


# Export logger for direct use
__all__ = [
    "LogConfig",
    "get_logger",
    "logger",
    "setup_development_logging",
    "setup_logging",
    "setup_production_logging",
    "setup_testing_logging",
]
