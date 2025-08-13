"""
Custom exceptions for Auto-Highlight package.
"""


class AutoHighlightError(Exception):
    """Base exception for Auto-Highlight package."""
    pass


class VideoAcquisitionError(AutoHighlightError):
    """Error during video acquisition/downloading."""
    pass


class DetectionError(AutoHighlightError):
    """Error during object detection or tracking."""
    pass


class LLMError(AutoHighlightError):
    """Error during LLM processing."""
    pass


class VideoProcessingError(AutoHighlightError):
    """Error during video processing or editing."""
    pass


class ConfigurationError(AutoHighlightError):
    """Error in configuration or settings."""
    pass


class UnsupportedSportError(AutoHighlightError):
    """Error when sport is not supported."""
    pass


class InvalidVideoFormatError(VideoAcquisitionError):
    """Error when video format is not supported."""
    pass


class ModelLoadError(DetectionError):
    """Error loading YOLO or other ML models."""
    pass


class LLMProviderError(LLMError):
    """Error with LLM provider (API key, rate limits, etc.)."""
    pass


class HighlightExtractionError(VideoProcessingError):
    """Error during highlight extraction or concatenation."""
    pass 