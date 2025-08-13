"""
Configuration settings for Auto-Highlight using Pydantic Settings.
"""

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class LLMSettings(BaseSettings):
    """LLM provider configuration."""
    
    provider: Literal["openai", "gemini", "anthropic"] = Field(
        default="gemini", 
        description="Default LLM provider"
    )
    model: str = Field(
        default="gemini-1.5-pro", 
        description="Model name for the LLM provider"
    )
    openai_api_key: Optional[str] = Field(default=None)
    google_api_key: Optional[str] = Field(default=None)
    anthropic_api_key: Optional[str] = Field(default=None)
    max_tokens: int = Field(default=4000, description="Maximum tokens for LLM response")
    temperature: float = Field(default=0.1, description="LLM temperature for generation")


class VideoSettings(BaseSettings):
    """Video processing configuration."""
    
    output_dir: Path = Field(default=Path("./outputs"), description="Output directory")
    temp_dir: Path = Field(default=Path("./temp"), description="Temporary files directory")
    max_duration: int = Field(
        default=7200, 
        description="Maximum video duration in seconds"
    )
    quality: str = Field(default="best", description="Video quality preference")
    

class YOLOSettings(BaseSettings):
    """YOLO detection configuration."""
    
    model: str = Field(default="yolov8n.pt", description="YOLO model file")
    confidence: float = Field(
        default=0.5, 
        description="Detection confidence threshold"
    )
    tracking_confidence: float = Field(
        default=0.3, 
        description="Tracking confidence threshold"
    )
    

class SportsSettings(BaseSettings):
    """Sports-specific configuration."""
    
    default_sport: str = Field(default="tennis", description="Default sport type")
    court_detection_enabled: bool = Field(
        default=True, 
        description="Enable court/field detection"
    )


class ProcessingSettings(BaseSettings):
    """Processing configuration."""
    
    batch_size: int = Field(default=32, description="Batch size for processing")
    num_workers: int = Field(default=4, description="Number of worker processes")
    enable_gpu: bool = Field(default=True, description="Enable GPU acceleration")


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO", 
        description="Logging level"
    )
    file: Optional[Path] = Field(
        default=Path("./logs/auto-highlight.log"), 
        description="Log file path"
    )


class DevelopmentSettings(BaseSettings):
    """Development and debugging settings."""
    
    debug: bool = Field(default=False, description="Enable debug mode")
    enable_profiling: bool = Field(
        default=False, 
        description="Enable performance profiling"
    )


class Settings(BaseSettings):
    """Main application settings."""
    
    llm: LLMSettings = Field(default_factory=LLMSettings)
    video: VideoSettings = Field(default_factory=VideoSettings)
    yolo: YOLOSettings = Field(default_factory=YOLOSettings)
    sports: SportsSettings = Field(default_factory=SportsSettings)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    development: DevelopmentSettings = Field(default_factory=DevelopmentSettings)
    
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore"
    }
        
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.video.output_dir.mkdir(parents=True, exist_ok=True)
        self.video.temp_dir.mkdir(parents=True, exist_ok=True)
        if self.logging.file:
            self.logging.file.parent.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings() 