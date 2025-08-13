"""Detection module for Auto-Highlight."""

from .base import BaseDetector
from .yolo import YOLODetector

__all__ = [
    "BaseDetector",
    "YOLODetector",
] 