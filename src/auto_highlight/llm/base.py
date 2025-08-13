"""
Abstract base class for LLM providers.
"""

from abc import ABC, abstractmethod
from typing import List

from ..core.models import VideoMetadata, FrameAnalysis, HighlightCandidate
from ..core.exceptions import LLMError
from ..config.sports_configs import SportConfig


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def analyze_highlights(
        self,
        video_metadata: VideoMetadata,
        frame_analyses: List[FrameAnalysis],
        sport_config: SportConfig
    ) -> List[HighlightCandidate]:
        """
        Analyze video frames to identify highlight moments.
        
        Args:
            video_metadata: Video metadata and information
            frame_analyses: List of frame analysis results
            sport_config: Sport-specific configuration
            
        Returns:
            List of highlight candidates with confidence scores
            
        Raises:
            LLMError: If LLM analysis fails
        """
        pass
    
    @abstractmethod
    def _prepare_context_data(
        self,
        video_metadata: VideoMetadata,
        frame_analyses: List[FrameAnalysis],
        sport_config: SportConfig
    ) -> str:
        """
        Prepare context data for LLM analysis.
        
        Args:
            video_metadata: Video metadata
            frame_analyses: Frame analysis results
            sport_config: Sport configuration
            
        Returns:
            Formatted context string for LLM
        """
        pass 