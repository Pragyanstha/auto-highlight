"""
Abstract base class for object detection and tracking.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Union

from ..core.models import FrameAnalysis
from ..core.exceptions import DetectionError


class BaseDetector(ABC):
    """Abstract base class for object detection and tracking."""
    
    @abstractmethod
    async def process_video(
        self,
        video_path: Path,
        enable_tracking: bool = True,
        enable_court_detection: bool = True,
        enable_ball_tracking: bool = True
    ) -> List[FrameAnalysis]:
        """
        Process video to detect and track objects.
        
        Args:
            video_path: Path to the video file
            enable_tracking: Enable multi-object tracking
            enable_court_detection: Enable court/field detection
            enable_ball_tracking: Enable ball tracking
            
        Returns:
            List of FrameAnalysis objects for each processed frame
            
        Raises:
            DetectionError: If detection fails
        """
        pass
    
    @abstractmethod
    def cleanup(self) -> None:
        """Clean up detector resources."""
        pass 