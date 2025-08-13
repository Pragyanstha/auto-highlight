"""
Local video file acquisition.
"""

import asyncio
from pathlib import Path
from typing import Union
import cv2
from loguru import logger

from ..core.models import VideoMetadata, VideoSource
from ..core.exceptions import VideoAcquisitionError, InvalidVideoFormatError
from .base import BaseVideoAcquisition


class LocalVideoAcquisition(BaseVideoAcquisition):
    """Local video file acquisition."""
    
    SUPPORTED_FORMATS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
    
    def is_valid_source(self, source: Union[str, Path]) -> bool:
        """Check if source is a valid local video file."""
        try:
            path = Path(source)
            return (
                path.exists() and 
                path.is_file() and 
                path.suffix.lower() in self.SUPPORTED_FORMATS
            )
        except Exception:
            return False
    
    async def get_metadata_only(self, source: Union[str, Path]) -> VideoMetadata:
        """Get video metadata without processing."""
        if not self.is_valid_source(source):
            raise VideoAcquisitionError(f"Invalid local video file: {source}")
        
        file_path = Path(source)
        
        try:
            # Extract metadata using OpenCV in thread pool
            def extract_metadata():
                cap = cv2.VideoCapture(str(file_path))
                try:
                    if not cap.isOpened():
                        raise VideoAcquisitionError(f"Cannot open video file: {file_path}")
                    
                    # Get video properties
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    
                    duration = frame_count / fps if fps > 0 else None
                    
                    return {
                        'fps': fps,
                        'frame_count': frame_count,
                        'width': width,
                        'height': height,
                        'duration': duration,
                    }
                finally:
                    cap.release()
            
            loop = asyncio.get_event_loop()
            metadata = await loop.run_in_executor(None, extract_metadata)
            
            return VideoMetadata(
                source=VideoSource.LOCAL,
                local_path=file_path,
                title=file_path.stem,
                duration=metadata['duration'],
                fps=metadata['fps'],
                width=metadata['width'],
                height=metadata['height'],
                format=file_path.suffix[1:],  # Remove the dot
                file_size=file_path.stat().st_size,
            )
            
        except Exception as e:
            logger.error(f"Failed to extract metadata from {file_path}: {e}")
            raise VideoAcquisitionError(f"Failed to get metadata: {str(e)}")
    
    async def acquire(self, source: Union[str, Path]) -> VideoMetadata:
        """Acquire local video file (just validate and return metadata)."""
        if not self.is_valid_source(source):
            raise VideoAcquisitionError(f"Invalid local video file: {source}")
        
        file_path = Path(source)
        
        # Validate file format
        if file_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise InvalidVideoFormatError(
                f"Unsupported video format: {file_path.suffix}. "
                f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}"
            )
        
        # Get metadata
        metadata = await self.get_metadata_only(source)
        
        # Check duration limit
        if metadata.duration and metadata.duration > 7200:  # 2 hours limit
            raise VideoAcquisitionError(
                f"Video duration ({metadata.duration}s) exceeds maximum allowed (7200s)"
            )
        
        logger.info(f"Successfully loaded local video: {metadata.title}")
        return metadata 