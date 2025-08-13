"""Core module for Auto-Highlight."""

from .exceptions import (
    AutoHighlightError,
    VideoAcquisitionError, 
    DetectionError,
    LLMError,
    VideoProcessingError,
    ConfigurationError,
    UnsupportedSportError,
)

from .models import (
    VideoSource,
    HighlightType,
    VideoMetadata,
    BoundingBox,
    PlayerPosition,
    BallPosition,
    CourtDetection,
    FrameAnalysis,
    HighlightCandidate,
    ProcessingResult,
    PipelineConfig,
)

__all__ = [
    # Exceptions
    "AutoHighlightError",
    "VideoAcquisitionError",
    "DetectionError", 
    "LLMError",
    "VideoProcessingError",
    "ConfigurationError",
    "UnsupportedSportError",
    # Models
    "VideoSource",
    "HighlightType",
    "VideoMetadata",
    "BoundingBox",
    "PlayerPosition",
    "BallPosition", 
    "CourtDetection",
    "FrameAnalysis",
    "HighlightCandidate",
    "ProcessingResult",
    "PipelineConfig",
] 