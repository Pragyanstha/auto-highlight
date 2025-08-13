"""
Google Gemini LLM provider implementation.
"""

import json
from typing import List, Dict, Any
from loguru import logger

from ..core.models import (
    VideoMetadata, 
    FrameAnalysis, 
    HighlightCandidate,
    HighlightType
)
from ..core.exceptions import LLMError, LLMProviderError
from ..config import settings
from ..config.sports_configs import SportConfig
from .base import BaseLLMProvider


class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM provider."""
    
    def __init__(self):
        """Initialize Gemini provider."""
        self.api_key = settings.llm.google_api_key
        self.model_name = settings.llm.model
        self.client = None
        
        if not self.api_key:
            logger.warning("Google API key not provided, using mock responses")
        else:
            self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize Gemini client."""
        try:
            import google.generativeai as genai
            
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(self.model_name)
            logger.info(f"Initialized Gemini client with model: {self.model_name}")
            
        except ImportError:
            logger.warning("Google Generative AI not available, using mock responses")
            self.client = None
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise LLMProviderError(f"Gemini initialization failed: {str(e)}")
    
    async def analyze_highlights(
        self,
        video_metadata: VideoMetadata,
        frame_analyses: List[FrameAnalysis],
        sport_config: SportConfig
    ) -> List[HighlightCandidate]:
        """Analyze highlights using Gemini."""
        
        if not frame_analyses:
            logger.warning("No frame analyses provided")
            return []
        
        try:
            # Prepare context data for LLM
            context_data = self._prepare_context_data(
                video_metadata, frame_analyses, sport_config
            )
            
            # Get prompt template
            prompt_template = sport_config.get_highlight_prompt_template()
            full_prompt = prompt_template.format(context_data=context_data)
            
            if self.client is None:
                # Return mock highlights for testing
                return self._create_mock_highlights(frame_analyses)
            
            # Call Gemini API
            logger.info("Analyzing highlights with Gemini...")
            response = await self._call_gemini_api(full_prompt)
            
            # Parse response into highlight candidates
            highlights = self._parse_highlights_response(response, video_metadata.duration or 0)
            
            logger.info(f"Gemini identified {len(highlights)} potential highlights")
            return highlights
            
        except Exception as e:
            logger.error(f"Gemini analysis failed: {e}")
            raise LLMError(f"Failed to analyze highlights with Gemini: {str(e)}")
    
    async def _call_gemini_api(self, prompt: str) -> str:
        """Call Gemini API."""
        try:
            # Generate response
            response = self.client.generate_content(
                prompt,
                generation_config={
                    'temperature': settings.llm.temperature,
                    'max_output_tokens': settings.llm.max_tokens,
                }
            )
            
            return response.text
            
        except Exception as e:
            logger.error(f"Gemini API call failed: {e}")
            raise LLMProviderError(f"Gemini API error: {str(e)}")
    
    def _prepare_context_data(
        self,
        video_metadata: VideoMetadata,
        frame_analyses: List[FrameAnalysis],
        sport_config: SportConfig
    ) -> str:
        """Prepare context data for Gemini analysis."""
        
        # Video metadata summary
        video_info = {
            "title": video_metadata.title,
            "duration": video_metadata.duration,
            "fps": video_metadata.fps,
            "total_frames_analyzed": len(frame_analyses)
        }
        
        # Player movement analysis
        player_data = []
        for analysis in frame_analyses:
            frame_data = {
                "timestamp": analysis.timestamp,
                "frame_number": analysis.frame_number,
                "players": [
                    {
                        "id": p.player_id,
                        "position": p.bbox.center,
                        "confidence": p.bbox.confidence,
                        "court_position": p.court_position
                    }
                    for p in analysis.players
                ],
                "ball": {
                    "position": analysis.ball.bbox.center,
                    "confidence": analysis.ball.bbox.confidence,
                    "court_position": analysis.ball.court_position
                } if analysis.ball else None
            }
            player_data.append(frame_data)
        
        # Format for LLM
        context = {
            "video_info": video_info,
            "sport": sport_config.__class__.__name__.replace("Config", "").lower(),
            "frame_data": player_data[:100],  # Limit to first 100 frames for token limits
            "analysis_summary": {
                "total_players_detected": sum(len(f.players) for f in frame_analyses),
                "ball_detection_rate": sum(1 for f in frame_analyses if f.ball) / len(frame_analyses),
                "average_players_per_frame": sum(len(f.players) for f in frame_analyses) / len(frame_analyses)
            }
        }
        
        return json.dumps(context, indent=2)
    
    def _parse_highlights_response(
        self, 
        response: str, 
        video_duration: float
    ) -> List[HighlightCandidate]:
        """Parse Gemini response into highlight candidates."""
        
        highlights = []
        
        try:
            # Try to parse as JSON first
            if response.strip().startswith('[') or response.strip().startswith('{'):
                data = json.loads(response)
                if isinstance(data, list):
                    highlight_data = data
                else:
                    highlight_data = data.get('highlights', [])
            else:
                # Parse text response (fallback)
                highlight_data = self._parse_text_response(response)
            
            for item in highlight_data:
                try:
                    highlight = HighlightCandidate(
                        start_time=float(item.get('start_time', 0)),
                        end_time=float(item.get('end_time', 10)),
                        highlight_type=HighlightType(item.get('highlight_type', 'custom')),
                        confidence=float(item.get('confidence', 0.5)),
                        description=str(item.get('description', 'Unknown highlight')),
                        reasoning=item.get('reasoning'),
                        tags=item.get('tags', [])
                    )
                    
                    # Validate highlight timing
                    if (highlight.start_time >= 0 and 
                        highlight.end_time <= video_duration and 
                        highlight.duration > 0):
                        highlights.append(highlight)
                    
                except Exception as e:
                    logger.warning(f"Failed to parse highlight item: {e}")
                    continue
            
        except Exception as e:
            logger.error(f"Failed to parse Gemini response: {e}")
            # Return empty list if parsing fails
            return []
        
        return highlights
    
    def _parse_text_response(self, response: str) -> List[Dict[str, Any]]:
        """Parse text response as fallback."""
        # Simple text parsing - look for time patterns and descriptions
        # This is a basic implementation
        highlights = []
        
        lines = response.split('\n')
        current_highlight = {}
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for time patterns like "10.5s - 25.3s"
            import re
            time_match = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)', line)
            if time_match:
                current_highlight['start_time'] = float(time_match.group(1))
                current_highlight['end_time'] = float(time_match.group(2))
            
            # Look for confidence patterns
            conf_match = re.search(r'confidence[:\s]*(\d+\.?\d*)', line, re.IGNORECASE)
            if conf_match:
                current_highlight['confidence'] = float(conf_match.group(1))
            
            # Use line as description if no specific pattern found
            if 'start_time' in current_highlight and 'description' not in current_highlight:
                current_highlight['description'] = line
                current_highlight.setdefault('highlight_type', 'custom')
                current_highlight.setdefault('confidence', 0.5)
                highlights.append(current_highlight.copy())
                current_highlight = {}
        
        return highlights
    
    def _create_mock_highlights(
        self, 
        frame_analyses: List[FrameAnalysis]
    ) -> List[HighlightCandidate]:
        """Create mock highlights for testing."""
        
        if not frame_analyses:
            return []
        
        # Create some mock highlights based on frame data
        total_duration = frame_analyses[-1].timestamp if frame_analyses else 60
        
        mock_highlights = [
            HighlightCandidate(
                start_time=10.0,
                end_time=18.0,
                highlight_type=HighlightType.RALLY,
                confidence=0.85,
                description="Intense rally between players with multiple exchanges",
                reasoning="High player movement detected with ball tracking",
                tags=["rally", "intense"]
            ),
            HighlightCandidate(
                start_time=25.0,
                end_time=30.0,
                highlight_type=HighlightType.WINNER,
                confidence=0.78,
                description="Powerful shot resulting in a winner",
                reasoning="Sudden change in player positions suggesting decisive shot",
                tags=["winner", "powerful"]
            ),
            HighlightCandidate(
                start_time=total_duration * 0.7,
                end_time=total_duration * 0.7 + 12,
                highlight_type=HighlightType.SPECTACULAR_SHOT,
                confidence=0.72,
                description="Spectacular defensive shot under pressure",
                reasoning="Unusual player positioning and movement patterns",
                tags=["defensive", "spectacular"]
            )
        ]
        
        # Filter highlights to ensure they don't exceed video duration
        valid_highlights = [
            h for h in mock_highlights 
            if h.end_time <= total_duration
        ]
        
        return valid_highlights 