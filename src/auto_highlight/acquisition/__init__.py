"""Video acquisition module for Auto-Highlight."""

from .base import BaseVideoAcquisition
from .youtube import YouTubeAcquisition
from .local import LocalVideoAcquisition

__all__ = [
    "BaseVideoAcquisition",
    "YouTubeAcquisition",
    "LocalVideoAcquisition",
] 