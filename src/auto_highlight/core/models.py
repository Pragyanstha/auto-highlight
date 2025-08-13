"""
Core data models for Auto-Highlight package.
"""

from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
from enum import Enum

from pydantic import BaseModel, Field, validator


class VideoSource(str, Enum):
    """Supported video sources."""
    YOUTUBE = "youtube"
    LOCAL = "local"
    URL = "url"


class HighlightType(str, Enum):
    """Types of highlights."""
    ACE = "ace"
    WINNER = "winner"
    RALLY = "rally"
    VOLLEY = "volley"
    SMASH = "smash"
    DROP_SHOT = "drop_shot"
    SERVE = "serve"
    BREAK_POINT = "break_point"
    MATCH_POINT = "match_point"
    LONG_RALLY = "long_rally"
    SPECTACULAR_SHOT = "spectacular_shot"
    CUSTOM = "custom"


class VideoMetadata(BaseModel):
    """Video metadata and information."""
    source: VideoSource
    url: Optional[str] = None
    local_path: Optional[Path] = None
    title: Optional[str] = None
    duration: Optional[float] = None  # seconds
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    downloaded_at: Optional[datetime] = None
    file_size: Optional[int] = None  # bytes
    
    class Config:
        arbitrary_types_allowed = True


class BoundingBox(BaseModel):
    """Bounding box for object detection."""
    x1: float = Field(..., description="Left coordinate")
    y1: float = Field(..., description="Top coordinate") 
    x2: float = Field(..., description="Right coordinate")
    y2: float = Field(..., description="Bottom coordinate")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    
    @property
    def center(self) -> Tuple[float, float]:
        """Get center point of bounding box."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    @property
    def width(self) -> float:
        """Get width of bounding box."""
        return self.x2 - self.x1
    
    @property 
    def height(self) -> float:
        """Get height of bounding box."""
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        """Get area of bounding box."""
        return self.width * self.height


class PlayerPosition(BaseModel):
    """Player position and tracking data."""
    player_id: int = Field(..., description="Unique player identifier")
    frame_number: int = Field(..., description="Frame number")
    timestamp: float = Field(..., description="Timestamp in seconds")
    bbox: BoundingBox = Field(..., description="Player bounding box")
    court_position: Optional[Tuple[float, float]] = Field(
        default=None, 
        description="Position on court in BEV coordinates"
    )
    velocity: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Player velocity (vx, vy)"
    )
    tracking_confidence: float = Field(
        default=1.0, 
        ge=0, 
        le=1, 
        description="Tracking confidence"
    )


class BallPosition(BaseModel):
    """Ball position and tracking data."""
    frame_number: int = Field(..., description="Frame number")
    timestamp: float = Field(..., description="Timestamp in seconds")
    bbox: Optional[BoundingBox] = Field(default=None, description="Ball bounding box")
    court_position: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Position on court in BEV coordinates"
    )
    velocity: Optional[Tuple[float, float]] = Field(
        default=None,
        description="Ball velocity (vx, vy)"
    )
    speed: Optional[float] = Field(default=None, description="Ball speed")
    height: Optional[float] = Field(default=None, description="Ball height estimate")


class CourtDetection(BaseModel):
    """Court/field detection results."""
    frame_number: int = Field(..., description="Frame number")
    corners: List[Tuple[float, float]] = Field(
        ..., 
        description="Court corner points in image coordinates"
    )
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    homography_matrix: Optional[List[List[float]]] = Field(
        default=None,
        description="Homography matrix for BEV transformation"
    )


class FrameAnalysis(BaseModel):
    """Complete analysis for a single frame."""
    frame_number: int = Field(..., description="Frame number")
    timestamp: float = Field(..., description="Timestamp in seconds")
    players: List[PlayerPosition] = Field(default_factory=list)
    ball: Optional[BallPosition] = None
    court: Optional[CourtDetection] = None
    additional_detections: Dict[str, Any] = Field(default_factory=dict)


class HighlightCandidate(BaseModel):
    """A potential highlight moment identified by LLM."""
    start_time: float = Field(..., description="Start time in seconds")
    end_time: float = Field(..., description="End time in seconds") 
    highlight_type: HighlightType = Field(..., description="Type of highlight")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")
    description: str = Field(..., description="Description of the highlight")
    reasoning: Optional[str] = Field(
        default=None, 
        description="LLM reasoning for this highlight"
    )
    key_frames: Optional[List[int]] = Field(
        default=None,
        description="Key frame numbers for this highlight"
    )
    tags: List[str] = Field(default_factory=list, description="Additional tags")
    
    @validator('end_time')
    def end_time_must_be_after_start_time(cls, v, values):
        if 'start_time' in values and v <= values['start_time']:
            raise ValueError('end_time must be greater than start_time')
        return v
    
    @property
    def duration(self) -> float:
        """Get duration of highlight in seconds."""
        return self.end_time - self.start_time


class ProcessingResult(BaseModel):
    """Result of the complete processing pipeline."""
    video_metadata: VideoMetadata
    sport: str
    total_frames: int
    processing_time: float  # seconds
    frame_analyses: List[FrameAnalysis] = Field(default_factory=list)
    highlight_candidates: List[HighlightCandidate] = Field(default_factory=list)
    output_paths: List[Path] = Field(default_factory=list)
    statistics: Dict[str, Any] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)
    
    class Config:
        arbitrary_types_allowed = True
    
    @property
    def total_highlights(self) -> int:
        """Get total number of highlights found."""
        return len(self.highlight_candidates)
    
    @property
    def total_highlight_duration(self) -> float:
        """Get total duration of all highlights."""
        return sum(h.duration for h in self.highlight_candidates)
    
    def get_highlights_by_type(self, highlight_type: HighlightType) -> List[HighlightCandidate]:
        """Get highlights filtered by type."""
        return [h for h in self.highlight_candidates if h.highlight_type == highlight_type]
    
    def get_top_highlights(self, n: int = 5) -> List[HighlightCandidate]:
        """Get top N highlights by confidence score."""
        return sorted(
            self.highlight_candidates, 
            key=lambda x: x.confidence, 
            reverse=True
        )[:n]


class PipelineConfig(BaseModel):
    """Configuration for the processing pipeline."""
    sport: str = "tennis"
    video_source: VideoSource = VideoSource.YOUTUBE
    enable_tracking: bool = True
    enable_court_detection: bool = True
    enable_ball_tracking: bool = True
    min_highlight_duration: float = 2.0  # seconds
    max_highlight_duration: float = 30.0  # seconds
    highlight_confidence_threshold: float = 0.5
    batch_processing: bool = False
    save_intermediate_results: bool = False
    output_format: str = "mp4"
    
    class Config:
        use_enum_values = True 