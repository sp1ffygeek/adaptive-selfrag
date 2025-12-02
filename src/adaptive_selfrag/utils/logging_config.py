"""
Logging configuration using Loguru.

This module sets up structured logging with:
- File rotation
- Different log levels for console and file
- JSON formatting for production
- Colored console output for development
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger


class LogConfig:
    """Configure logging for the application."""

    def __init__(
            self,
            log_dir: str = "logs",
            log_level: str = "INFO",
            console_level: str = "INFO",
            rotation: str = "500 MB",
            retention: str = "10 days",
            format_string: Optional[str] = None,
            enable_json: bool = False
    ):
        """
        Initialize logging configuration.

        Args:
            log_dir: Directory for log files
            log_level: Minimum level for file logging
            console_level: Minimum level for console logging
            rotation: When to rotate log files
            retention: How long to keep old logs
            format_string: Custom format string
            enable_json: Whether to use JSON formatting
        """
        self.log_dir = Path(log_dir)
        self.log_level = log_level
        self.console_level = console_level
        self.rotation = rotation
        self.retention = retention
        self.enable_json = enable_json

        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Default format
        if format_string is None:
            self.format_string = (
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
            )
        else:
            self.format_string = format_string

        self._setup_logging()

    def _setup_logging(self):
        """Setup loguru handlers."""
        # Remove default handler
        logger.remove()

        # Add console handler with colors
        logger.add(
            sys.stderr,
            format=self.format_string,
            level=self.console_level,
            colorize=True,
            backtrace=True,
            diagnose=True,
        )

        # Add file handler for all logs
        logger.add(
            self.log_dir / "app.log",
            format=self.format_string,
            level=self.log_level,
            rotation=self.rotation,
            retention=self.retention,
            compression="zip",
            backtrace=True,
            diagnose=True,
        )

        # Add separate file for errors
        logger.add(
            self.log_dir / "error.log",
            format=self.format_string,
            level="ERROR",
            rotation=self.rotation,
            retention=self.retention,
            compression="zip",
            backtrace=True,
            diagnose=True,
        )

        # Add JSON file if enabled (for production/analysis)
        if self.enable_json:
            logger.add(
                self.log_dir / "app.json",
                format="{time} {level} {message}",
                level=self.log_level,
                rotation=self.rotation,
                retention=self.retention,
                serialize=True,  # JSON format
            )

        logger.info("Logging configured successfully")
        logger.info(f"Log files will be saved to: {self.log_dir.absolute()}")

    @staticmethod
    def get_logger(name: Optional[str] = None):
        """
        Get a logger instance.

        Args:
            name: Optional name for the logger

        Returns:
            Logger instance
        """
        if name:
            return logger.bind(name=name)
        return logger


def setup_logging(
        log_dir: str = "logs",
        log_level: str = "INFO",
        console_level: str = "INFO",
        enable_json: bool = False
) -> LogConfig:
    """
    Convenience function to setup logging.

    Args:
        log_dir: Directory for log files
        log_level: Minimum level for file logging
        console_level: Minimum level for console logging
        enable_json: Whether to use JSON formatting

    Returns:
        LogConfig instance

    Example:
        >>> setup_logging(log_level="DEBUG")
        >>> logger.info("Application started")
    """
    return LogConfig(
        log_dir=log_dir,
        log_level=log_level,
        console_level=console_level,
        enable_json=enable_json
    )


# Context managers for temporary log level changes
class LogLevel:
    """Context manager to temporarily change log level."""

    def __init__(self, level: str):
        self.level = level
        self.handler_id = None

    def __enter__(self):
        self.handler_id = logger.add(
            sys.stderr,
            level=self.level,
            format="{time} {level} {message}",
        )
        return logger

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.handler_id is not None:
            logger.remove(self.handler_id)


# Decorators for logging
def log_function_call(func):
    """Decorator to log function calls."""
    from functools import wraps

    @wraps(func)
    def wrapper(*args, **kwargs):
        logger.debug(f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
        try:
            result = func(*args, **kwargs)
            logger.debug(f"{func.__name__} completed successfully")
            return result
        except Exception as e:
            logger.exception(f"Error in {func.__name__}: {e}")
            raise

    return wrapper


def log_execution_time(func):
    """Decorator to log execution time."""
    from functools import wraps
    import time

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        logger.info(f"Starting {func.__name__}")

        try:
            result = func(*args, **kwargs)
            elapsed = time.time() - start_time
            logger.info(f"{func.__name__} completed in {elapsed:.2f} seconds")
            return result
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"{func.__name__} failed after {elapsed:.2f} seconds: {e}")
            raise

    return wrapper


# Example usage
if __name__ == "__main__":
    # Setup logging
    setup_logging(log_level="DEBUG", console_level="INFO")

    # Test different log levels
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")

    # Test with context
    with LogLevel("DEBUG"):
        logger.debug("This debug message will show")


    # Test decorator
    @log_execution_time
    def example_function():
        import time
        time.sleep(1)
        return "Done"


    example_function()

    logger.success("Logging test completed!")