"""
Main processing pipeline that orchestrates video acquisition, detection, 
LLM analysis, and highlight extraction.
"""

import time
from pathlib import Path
from typing import List, Optional, Union
import asyncio
from loguru import logger

from ..config import settings, get_sport_config
from ..acquisition.base import BaseVideoAcquisition
from ..acquisition.youtube import YouTubeAcquisition
from ..acquisition.local import LocalVideoAcquisition
from ..detection.base import BaseDetector
from ..detection.yolo import YOLODetector
from ..llm.base import BaseLLMProvider
from ..llm.gemini import GeminiProvider
from ..llm.openai import OpenAIProvider
from ..processing.video_editor import VideoEditor

from .models import (
    VideoSource, 
    VideoMetadata, 
    ProcessingResult, 
    PipelineConfig,
    FrameAnalysis,
    HighlightCandidate
)
from .exceptions import (
    AutoHighlightError,
    ConfigurationError,
    UnsupportedSportError
)


class HighlightPipeline:
    """
    Main pipeline for processing sports videos and extracting highlights.
    
    This orchestrates the entire workflow:
    1. Video acquisition (download/load)
    2. Object detection and tracking
    3. BEV conversion for spatial understanding
    4. LLM analysis for highlight identification
    5. Video editing and highlight extraction
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize the pipeline with configuration."""
        self.config = config or PipelineConfig()
        self.sport_config = get_sport_config(self.config.sport)
        
        # Initialize components
        self._video_acquisition: Optional[BaseVideoAcquisition] = None
        self._detector: Optional[BaseDetector] = None
        self._llm_provider: Optional[BaseLLMProvider] = None
        self._video_editor: Optional[VideoEditor] = None
        
        # Initialize logging
        self._setup_logging()
        
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        if settings.logging.file:
            logger.add(
                settings.logging.file,
                level=settings.logging.level,
                rotation="10 MB",
                retention="1 week"
            )
    
    def _get_video_acquisition(self) -> BaseVideoAcquisition:
        """Get video acquisition component based on source."""
        if self._video_acquisition is None:
            if self.config.video_source == VideoSource.YOUTUBE:
                self._video_acquisition = YouTubeAcquisition()
            elif self.config.video_source == VideoSource.LOCAL:
                self._video_acquisition = LocalVideoAcquisition()
            else:
                raise ConfigurationError(f"Unsupported video source: {self.config.video_source}")
        return self._video_acquisition
    
    def _get_detector(self) -> BaseDetector:
        """Get object detector component."""
        if self._detector is None:
            self._detector = YOLODetector(
                model_path=settings.yolo.model,
                confidence_threshold=settings.yolo.confidence,
                sport_config=self.sport_config
            )
        return self._detector
    
    def _get_llm_provider(self) -> BaseLLMProvider:
        """Get LLM provider based on configuration."""
        if self._llm_provider is None:
            provider = settings.llm.provider.lower()
            if provider == "gemini":
                self._llm_provider = GeminiProvider()
            elif provider == "openai":
                self._llm_provider = OpenAIProvider()
            else:
                raise ConfigurationError(f"Unsupported LLM provider: {provider}")
        return self._llm_provider
    
    def _get_video_editor(self) -> VideoEditor:
        """Get video editor component."""
        if self._video_editor is None:
            self._video_editor = VideoEditor()
        return self._video_editor
    
    async def process_video(
        self, 
        video_input: Union[str, Path],
        output_dir: Optional[Path] = None
    ) -> ProcessingResult:
        """
        Process a video end-to-end to extract highlights.
        
        Args:
            video_input: YouTube URL or local file path
            output_dir: Directory to save outputs (optional)
            
        Returns:
            ProcessingResult containing all analysis and output files
        """
        start_time = time.time()
        logger.info(f"Starting video processing for: {video_input}")
        
        try:
            # Step 1: Video Acquisition
            logger.info("Step 1: Acquiring video...")
            video_acquisition = self._get_video_acquisition()
            video_metadata = await video_acquisition.acquire(video_input)
            logger.info(f"Video acquired: {video_metadata.title} ({video_metadata.duration}s)")
            
            # Step 2: Object Detection and Tracking
            logger.info("Step 2: Running object detection and tracking...")
            detector = self._get_detector()
            frame_analyses = await detector.process_video(
                video_metadata.local_path,
                enable_tracking=self.config.enable_tracking,
                enable_court_detection=self.config.enable_court_detection,
                enable_ball_tracking=self.config.enable_ball_tracking
            )
            logger.info(f"Detected objects in {len(frame_analyses)} frames")
            
            # Step 3: LLM Analysis for Highlights
            logger.info("Step 3: Analyzing highlights with LLM...")
            llm_provider = self._get_llm_provider()
            highlight_candidates = await llm_provider.analyze_highlights(
                video_metadata=video_metadata,
                frame_analyses=frame_analyses,
                sport_config=self.sport_config
            )
            
            # Filter highlights by confidence and duration
            filtered_highlights = self._filter_highlights(highlight_candidates)
            logger.info(f"Found {len(filtered_highlights)} highlights (filtered from {len(highlight_candidates)})")
            
            # Step 4: Video Editing and Highlight Extraction
            logger.info("Step 4: Extracting highlight videos...")
            video_editor = self._get_video_editor()
            output_paths = await video_editor.extract_highlights(
                video_path=video_metadata.local_path,
                highlights=filtered_highlights,
                output_dir=output_dir or settings.video.output_dir
            )
            logger.info(f"Generated {len(output_paths)} highlight videos")
            
            # Create processing result
            processing_time = time.time() - start_time
            result = ProcessingResult(
                video_metadata=video_metadata,
                sport=self.config.sport,
                total_frames=len(frame_analyses),
                processing_time=processing_time,
                frame_analyses=frame_analyses if self.config.save_intermediate_results else [],
                highlight_candidates=filtered_highlights,
                output_paths=output_paths,
                statistics=self._compute_statistics(frame_analyses, filtered_highlights),
                errors=[]
            )
            
            logger.info(f"Processing completed in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Pipeline processing failed: {str(e)}")
            # Return partial result with error
            processing_time = time.time() - start_time
            return ProcessingResult(
                video_metadata=video_metadata if 'video_metadata' in locals() else VideoMetadata(source=VideoSource.LOCAL),
                sport=self.config.sport,
                total_frames=0,
                processing_time=processing_time,
                errors=[str(e)]
            )
    
    def _filter_highlights(self, highlights: List[HighlightCandidate]) -> List[HighlightCandidate]:
        """Filter highlights based on confidence and duration thresholds."""
        filtered = []
        for highlight in highlights:
            # Check confidence threshold
            if highlight.confidence < self.config.highlight_confidence_threshold:
                continue
                
            # Check duration bounds
            if (highlight.duration < self.config.min_highlight_duration or 
                highlight.duration > self.config.max_highlight_duration):
                continue
                
            filtered.append(highlight)
        
        # Sort by confidence (descending)
        return sorted(filtered, key=lambda x: x.confidence, reverse=True)
    
    def _compute_statistics(
        self, 
        frame_analyses: List[FrameAnalysis],
        highlights: List[HighlightCandidate]
    ) -> dict:
        """Compute processing statistics."""
        if not frame_analyses:
            return {}
            
        total_players_detected = sum(len(frame.players) for frame in frame_analyses)
        frames_with_ball = sum(1 for frame in frame_analyses if frame.ball is not None)
        frames_with_court = sum(1 for frame in frame_analyses if frame.court is not None)
        
        return {
            "total_frames_analyzed": len(frame_analyses),
            "total_players_detected": total_players_detected,
            "avg_players_per_frame": total_players_detected / len(frame_analyses) if frame_analyses else 0,
            "ball_detection_rate": frames_with_ball / len(frame_analyses) if frame_analyses else 0,
            "court_detection_rate": frames_with_court / len(frame_analyses) if frame_analyses else 0,
            "highlights_found": len(highlights),
            "total_highlight_duration": sum(h.duration for h in highlights),
            "avg_highlight_confidence": sum(h.confidence for h in highlights) / len(highlights) if highlights else 0,
        }
    
    async def process_batch(
        self, 
        video_inputs: List[Union[str, Path]],
        output_dir: Optional[Path] = None
    ) -> List[ProcessingResult]:
        """
        Process multiple videos in batch.
        
        Args:
            video_inputs: List of YouTube URLs or local file paths
            output_dir: Directory to save outputs (optional)
            
        Returns:
            List of ProcessingResult for each video
        """
        logger.info(f"Starting batch processing of {len(video_inputs)} videos")
        
        results = []
        for i, video_input in enumerate(video_inputs):
            logger.info(f"Processing video {i+1}/{len(video_inputs)}: {video_input}")
            try:
                result = await self.process_video(video_input, output_dir)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process video {video_input}: {str(e)}")
                # Add error result
                results.append(ProcessingResult(
                    video_metadata=VideoMetadata(source=VideoSource.LOCAL),
                    sport=self.config.sport,
                    total_frames=0,
                    processing_time=0,
                    errors=[str(e)]
                ))
        
        logger.info(f"Batch processing completed: {len(results)} results")
        return results
    
    def cleanup(self) -> None:
        """Cleanup temporary files and resources."""
        logger.info("Cleaning up pipeline resources...")
        
        # Cleanup temporary files
        if settings.video.temp_dir.exists():
            for temp_file in settings.video.temp_dir.glob("*"):
                try:
                    temp_file.unlink()
                    logger.debug(f"Removed temporary file: {temp_file}")
                except Exception as e:
                    logger.warning(f"Failed to remove temporary file {temp_file}: {e}")
        
        # Cleanup detector resources
        if self._detector:
            self._detector.cleanup()
        
        logger.info("Pipeline cleanup completed") 