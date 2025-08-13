"""
OpenAI GPT LLM provider implementation.
"""

from typing import List
from loguru import logger

from ..core.models import VideoMetadata, FrameAnalysis, HighlightCandidate
from ..config.sports_configs import SportConfig
from .base import BaseLLMProvider


class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT LLM provider."""
    
    def __init__(self):
        """Initialize OpenAI provider."""
        logger.info("OpenAI provider initialized (stub implementation)")
    
    async def analyze_highlights(
        self,
        video_metadata: VideoMetadata,
        frame_analyses: List[FrameAnalysis],
        sport_config: SportConfig
    ) -> List[HighlightCandidate]:
        """Analyze highlights using OpenAI GPT."""
        logger.info("OpenAI analysis called (returning empty list)")
        return []
    
    def _prepare_context_data(
        self,
        video_metadata: VideoMetadata,
        frame_analyses: List[FrameAnalysis],
        sport_config: SportConfig
    ) -> str:
        """Prepare context data for OpenAI analysis."""
        return "OpenAI context preparation (stub)" 