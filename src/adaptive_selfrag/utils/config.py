"""
Configuration management utilities.

This module handles loading and validating YAML configuration files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from loguru import logger


class Config:
    """Configuration container with dot notation access."""

    def __init__(self, config_dict: Dict[str, Any]):
        """
        Initialize configuration.

        Args:
            config_dict: Configuration dictionary
        """
        self._config = config_dict

        # Convert nested dicts to Config objects for dot notation
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value with dot notation support.

        Args:
            key: Configuration key (supports dot notation like 'model.input_dim')
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                value = getattr(value, k, None)

            if value is None:
                return default

        return value

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return self._config

    def __repr__(self) -> str:
        """String representation."""
        return f"Config({self._config})"

    def __str__(self) -> str:
        """Pretty string representation."""
        return yaml.dump(self._config, default_flow_style=False)


def load_config(config_path: str) -> Config:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        Config object

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info(f"Loading configuration from: {config_path}")

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    config = Config(config_dict)

    logger.success(f"Configuration loaded successfully")
    logger.debug(f"Config keys: {list(config_dict.keys())}")

    return config


def save_config(config: Config, output_path: str):
    """
    Save configuration to YAML file.

    Args:
        config: Config object
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False)

    logger.success(f"Configuration saved to: {output_path}")


def merge_configs(base_config: Config, override_config: Config) -> Config:
    """
    Merge two configurations, with override_config taking precedence.

    Args:
        base_config: Base configuration
        override_config: Override configuration

    Returns:
        Merged configuration
    """

    def merge_dicts(base: Dict, override: Dict) -> Dict:
        """Recursively merge dictionaries."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = merge_dicts(result[key], value)
            else:
                result[key] = value
        return result

    merged_dict = merge_dicts(base_config.to_dict(), override_config.to_dict())
    return Config(merged_dict)


def validate_config(config: Config) -> bool:
    """
    Validate configuration has required fields.

    Args:
        config: Configuration to validate

    Returns:
        True if valid, raises ValueError otherwise
    """
    required_fields = {
        'model': ['input_dim', 'hidden_dims'],
        'training': ['epochs', 'batch_size', 'learning_rate'],
        'data': ['train_ratio', 'weight_ranges'],
    }

    for section, fields in required_fields.items():
        if not hasattr(config, section):
            raise ValueError(f"Missing required config section: {section}")

        section_config = getattr(config, section)
        for field in fields:
            if not hasattr(section_config, field):
                raise ValueError(f"Missing required field: {section}.{field}")

    logger.success("Configuration validation passed")
    return True


# Default configuration
DEFAULT_CONFIG = Config({
    'model': {
        'input_dim': 396,
        'hidden_dims': [256, 128, 64],
        'dropout': 0.2
    },
    'training': {
        'epochs': 50,
        'batch_size': 16,
        'learning_rate': 1e-3,
        'weight_decay': 0.01,
        'patience': 10,
        'checkpoint_dir': 'models/checkpoints',
        'final_model_dir': 'models/final'
    },
    'data': {
        'train_ratio': 0.8,
        'weight_ranges': {
            'w_rel': [0.5, 1.0, 1.5, 2.0],
            'w_sup': [0.5, 1.0, 1.5, 2.0],
            'w_use': [0.3, 0.5, 0.7, 1.0],
            'threshold': [0.1, 0.2, 0.3, 0.4]
        }
    },
    'evaluation': {
        'benchmarks': ['popqa', 'arc', 'pubhealth'],
        'baselines': [
            {
                'name': 'original',
                'w_rel': 1.0,
                'w_sup': 1.0,
                'w_use': 0.5,
                'threshold': 0.2
            }
        ]
    },
    'logging': {
        'level': 'INFO',
        'log_dir': 'logs'
    }
})

# Example usage
if __name__ == "__main__":
    from adaptive_selfrag.utils.logging_config import setup_logging

    setup_logging(log_level="DEBUG")

    # Test default config
    logger.info("Default configuration:")
    logger.info(DEFAULT_CONFIG)

    # Test dot notation access
    logger.info(f"\nModel input dim: {DEFAULT_CONFIG.model.input_dim}")
    logger.info(f"Training epochs: {DEFAULT_CONFIG.training.epochs}")
    logger.info(f"Weight ranges: {DEFAULT_CONFIG.data.weight_ranges}")

    # Test get method
    logger.info(f"\nUsing get method:")
    logger.info(f"model.hidden_dims: {DEFAULT_CONFIG.get('model.hidden_dims')}")
    logger.info(f"nonexistent: {DEFAULT_CONFIG.get('nonexistent', 'default_value')}")

    # Test validation
    try:
        validate_config(DEFAULT_CONFIG)
        logger.success("Validation passed!")
    except ValueError as e:
        logger.error(f"Validation failed: {e}")

    # Test save/load
    save_config(DEFAULT_CONFIG, "test_config.yaml")
    loaded_config = load_config("test_config.yaml")
    logger.success("Save/load test passed!")