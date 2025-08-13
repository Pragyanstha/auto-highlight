"""
Abstract base class for video acquisition from different sources.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

from ..core.models import VideoMetadata
from ..core.exceptions import VideoAcquisitionError


class BaseVideoAcquisition(ABC):
    """Abstract base class for video acquisition."""
    
    @abstractmethod
    async def acquire(self, source: Union[str, Path]) -> VideoMetadata:
        """
        Acquire video from source and return metadata.
        
        Args:
            source: Video source (URL, file path, etc.)
            
        Returns:
            VideoMetadata with information about the acquired video
            
        Raises:
            VideoAcquisitionError: If acquisition fails
        """
        pass
    
    @abstractmethod
    def is_valid_source(self, source: Union[str, Path]) -> bool:
        """
        Check if the source is valid for this acquisition method.
        
        Args:
            source: Video source to validate
            
        Returns:
            True if source is valid, False otherwise
        """
        pass
    
    @abstractmethod
    async def get_metadata_only(self, source: Union[str, Path]) -> VideoMetadata:
        """
        Get video metadata without downloading/processing the video.
        
        Args:
            source: Video source
            
        Returns:
            VideoMetadata with basic information
            
        Raises:
            VideoAcquisitionError: If metadata extraction fails
        """
        pass
    
    def cleanup(self) -> None:
        """Clean up temporary files and resources."""
        pass 