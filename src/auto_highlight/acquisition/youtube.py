"""
YouTube video acquisition using yt-dlp.
"""

import re
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Union, Dict, Any
import yt_dlp
from loguru import logger

from ..config import settings
from ..core.models import VideoMetadata, VideoSource
from ..core.exceptions import VideoAcquisitionError, InvalidVideoFormatError
from .base import BaseVideoAcquisition


class YouTubeAcquisition(BaseVideoAcquisition):
    """YouTube video acquisition using yt-dlp."""
    
    def __init__(self):
        """Initialize YouTube acquisition."""
        self.temp_dir = settings.video.temp_dir
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # yt-dlp configuration
        self.ydl_opts = {
            'format': self._get_format_selector(),
            'outtmpl': str(self.temp_dir / '%(title)s-%(id)s.%(ext)s'),
            'writeinfojson': True,
            'writethumbnail': False,
            'writesubtitles': False,
            'writeautomaticsub': False,
            'ignoreerrors': False,
            'no_warnings': False,
            'extractflat': False,
        }
    
    def _get_format_selector(self) -> str:
        """Get format selector based on quality settings."""
        quality = settings.video.quality.lower()
        
        if quality == "best":
            return "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
        elif quality == "worst":
            return "worst[ext=mp4]/worst"
        else:
            # Custom format
            return quality
    
    def is_valid_source(self, source: Union[str, Path]) -> bool:
        """Check if source is a valid YouTube URL."""
        if isinstance(source, Path):
            return False
            
        youtube_patterns = [
            r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=[\w-]+',
            r'(?:https?://)?(?:www\.)?youtu\.be/[\w-]+',
            r'(?:https?://)?(?:www\.)?youtube\.com/embed/[\w-]+',
            r'(?:https?://)?(?:www\.)?youtube\.com/v/[\w-]+',
        ]
        
        return any(re.match(pattern, str(source)) for pattern in youtube_patterns)
    
    async def get_metadata_only(self, source: Union[str, Path]) -> VideoMetadata:
        """Get video metadata without downloading."""
        if not self.is_valid_source(source):
            raise VideoAcquisitionError(f"Invalid YouTube URL: {source}")
        
        try:
            # Extract info without downloading
            ydl_opts = {**self.ydl_opts, 'skip_download': True}
            
            def extract_info():
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    return ydl.extract_info(str(source), download=False)
            
            # Run in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            info = await loop.run_in_executor(None, extract_info)
            
            return self._create_metadata_from_info(info, source)
            
        except Exception as e:
            logger.error(f"Failed to extract YouTube metadata: {e}")
            raise VideoAcquisitionError(f"Failed to get metadata from {source}: {str(e)}")
    
    async def acquire(self, source: Union[str, Path]) -> VideoMetadata:
        """Download YouTube video and return metadata."""
        if not self.is_valid_source(source):
            raise VideoAcquisitionError(f"Invalid YouTube URL: {source}")
        
        # Check video duration limit
        metadata = await self.get_metadata_only(source)
        if metadata.duration and metadata.duration > settings.video.max_duration:
            raise VideoAcquisitionError(
                f"Video duration ({metadata.duration}s) exceeds maximum allowed "
                f"({settings.video.max_duration}s)"
            )
        
        try:
            logger.info(f"Downloading video from YouTube: {source}")
            
            def download_video():
                with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
                    return ydl.extract_info(str(source), download=True)
            
            # Run download in thread pool
            loop = asyncio.get_event_loop()
            info = await loop.run_in_executor(None, download_video)
            
            # Create metadata with local file path
            metadata = self._create_metadata_from_info(info, source)
            
            # Find downloaded file
            video_file = self._find_downloaded_file(info)
            if not video_file or not video_file.exists():
                raise VideoAcquisitionError("Downloaded video file not found")
            
            metadata.local_path = video_file
            metadata.downloaded_at = datetime.now()
            metadata.file_size = video_file.stat().st_size
            
            logger.info(f"Successfully downloaded: {metadata.title}")
            return metadata
            
        except Exception as e:
            logger.error(f"Failed to download YouTube video: {e}")
            raise VideoAcquisitionError(f"Failed to download {source}: {str(e)}")
    
    def _create_metadata_from_info(self, info: Dict[str, Any], source: Union[str, Path]) -> VideoMetadata:
        """Create VideoMetadata from yt-dlp info."""
        return VideoMetadata(
            source=VideoSource.YOUTUBE,
            url=str(source),
            title=info.get('title', 'Unknown'),
            duration=info.get('duration'),
            fps=info.get('fps'),
            width=info.get('width'),
            height=info.get('height'),
            format=info.get('ext', 'mp4'),
        )
    
    def _find_downloaded_file(self, info: Dict[str, Any]) -> Path:
        """Find the downloaded video file."""
        # Try to get filepath from info
        if 'filepath' in info and info['filepath']:
            return Path(info['filepath'])
        
        # Construct expected filename
        title = info.get('title', 'video')
        video_id = info.get('id', 'unknown')
        ext = info.get('ext', 'mp4')
        
        # Clean title for filename
        clean_title = re.sub(r'[^\w\s-]', '', title)
        clean_title = re.sub(r'[-\s]+', '-', clean_title).strip('-')
        
        expected_filename = f"{clean_title}-{video_id}.{ext}"
        expected_path = self.temp_dir / expected_filename
        
        if expected_path.exists():
            return expected_path
        
        # Fallback: search for any video file with the video ID
        for file_path in self.temp_dir.glob(f"*{video_id}*"):
            if file_path.suffix.lower() in ['.mp4', '.mkv', '.avi', '.mov', '.webm']:
                return file_path
        
        # Last resort: search for any recent video file
        video_files = []
        for ext in ['.mp4', '.mkv', '.avi', '.mov', '.webm']:
            video_files.extend(self.temp_dir.glob(f"*{ext}"))
        
        if video_files:
            # Return the most recently created file
            return max(video_files, key=lambda p: p.stat().st_ctime)
        
        raise VideoAcquisitionError("Downloaded video file not found")
    
    def cleanup(self) -> None:
        """Clean up downloaded files."""
        try:
            for file_path in self.temp_dir.glob("*"):
                if file_path.is_file():
                    file_path.unlink()
                    logger.debug(f"Cleaned up file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup YouTube files: {e}") 