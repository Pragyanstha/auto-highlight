"""
Auto-Highlight: AI-powered sports highlight extraction from videos.

This package provides tools for automatically detecting and extracting
highlights from sports videos using computer vision and large language models.
"""

__version__ = "0.1.0"
__author__ = "Auto-Highlight Team"
__email__ = "team@auto-highlight.com"

# Core imports for public API
from .core.pipeline import HighlightPipeline
from .config.settings import Settings

__all__ = [
    "HighlightPipeline", 
    "Settings",
    "__version__",
] 