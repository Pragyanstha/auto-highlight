"""Configuration module for Auto-Highlight."""

from .settings import Settings, settings
from .sports_configs import SportConfig, get_sport_config

__all__ = ["Settings", "settings", "SportConfig", "get_sport_config"] 