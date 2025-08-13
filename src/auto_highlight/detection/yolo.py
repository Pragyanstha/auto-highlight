"""
YOLO object detection implementation for sports videos.
"""

import asyncio
from pathlib import Path
from typing import List, Optional, Dict, Any
import cv2
import numpy as np
from loguru import logger

from ..core.models import (
    FrameAnalysis, 
    PlayerPosition, 
    BallPosition, 
    BoundingBox,
    CourtDetection
)
from ..core.exceptions import DetectionError, ModelLoadError
from ..config.sports_configs import SportConfig
from .base import BaseDetector


class YOLODetector(BaseDetector):
    """YOLO-based object detection for sports videos."""
    
    def __init__(
        self, 
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        sport_config: Optional[SportConfig] = None
    ):
        """Initialize YOLO detector."""
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.sport_config = sport_config
        self.model = None
        
        # Try to load YOLO model
        self._load_model()
    
    def _load_model(self) -> None:
        """Load YOLO model."""
        try:
            # Import here to make it optional
            from ultralytics import YOLO
            
            logger.info(f"Loading YOLO model: {self.model_path}")
            self.model = YOLO(self.model_path)
            logger.info("YOLO model loaded successfully")
            
        except ImportError:
            logger.warning("Ultralytics not available, using mock detector")
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise ModelLoadError(f"Could not load YOLO model {self.model_path}: {str(e)}")
    
    async def process_video(
        self,
        video_path: Path,
        enable_tracking: bool = True,
        enable_court_detection: bool = True,
        enable_ball_tracking: bool = True
    ) -> List[FrameAnalysis]:
        """Process video with YOLO detection."""
        
        if not video_path.exists():
            raise DetectionError(f"Video file not found: {video_path}")
        
        logger.info(f"Processing video with YOLO: {video_path}")
        
        try:
            # Process video in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            frame_analyses = await loop.run_in_executor(
                None, 
                self._process_video_sync, 
                video_path, 
                enable_tracking, 
                enable_court_detection, 
                enable_ball_tracking
            )
            
            logger.info(f"Processed {len(frame_analyses)} frames")
            return frame_analyses
            
        except Exception as e:
            logger.error(f"Video processing failed: {e}")
            raise DetectionError(f"Failed to process video: {str(e)}")
    
    def _process_video_sync(
        self,
        video_path: Path,
        enable_tracking: bool,
        enable_court_detection: bool,
        enable_ball_tracking: bool
    ) -> List[FrameAnalysis]:
        """Synchronous video processing."""
        
        frame_analyses = []
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise DetectionError(f"Cannot open video file: {video_path}")
        
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_number = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames for performance (process every 5th frame)
                if frame_number % 5 != 0:
                    frame_number += 1
                    continue
                
                timestamp = frame_number / fps if fps > 0 else frame_number
                
                # Process frame
                analysis = self._process_frame(
                    frame, 
                    frame_number, 
                    timestamp,
                    enable_tracking,
                    enable_court_detection, 
                    enable_ball_tracking
                )
                
                frame_analyses.append(analysis)
                frame_number += 1
                
                # Log progress every 100 frames
                if frame_number % 100 == 0:
                    logger.debug(f"Processed frame {frame_number}")
            
            return frame_analyses
            
        finally:
            cap.release()
    
    def _process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float,
        enable_tracking: bool,
        enable_court_detection: bool,
        enable_ball_tracking: bool
    ) -> FrameAnalysis:
        """Process a single frame."""
        
        # Initialize frame analysis
        analysis = FrameAnalysis(
            frame_number=frame_number,
            timestamp=timestamp,
            players=[],
            ball=None,
            court=None
        )
        
        if self.model is None:
            # Return mock data for testing
            return self._create_mock_analysis(frame_number, timestamp)
        
        try:
            # Run YOLO detection
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            
            # Process detections
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    # Extract player positions
                    players = self._extract_players(boxes, frame_number, timestamp)
                    analysis.players.extend(players)
                    
                    # Extract ball position if enabled
                    if enable_ball_tracking:
                        ball = self._extract_ball(boxes, frame_number, timestamp)
                        if ball:
                            analysis.ball = ball
            
            # Court detection (placeholder)
            if enable_court_detection:
                court = self._detect_court(frame, frame_number)
                if court:
                    analysis.court = court
            
            return analysis
            
        except Exception as e:
            logger.warning(f"Frame {frame_number} processing failed: {e}")
            return analysis
    
    def _extract_players(
        self, 
        boxes, 
        frame_number: int, 
        timestamp: float
    ) -> List[PlayerPosition]:
        """Extract player positions from YOLO detections."""
        
        players = []
        player_id = 0
        
        if self.sport_config:
            player_classes = self.sport_config.detection_classes.player_classes
        else:
            player_classes = [0]  # Default to 'person' class
        
        for box in boxes:
            # Check if detection is a person/player
            if int(box.cls) in player_classes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                
                bbox = BoundingBox(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=confidence
                )
                
                player = PlayerPosition(
                    player_id=player_id,
                    frame_number=frame_number,
                    timestamp=timestamp,
                    bbox=bbox,
                    tracking_confidence=confidence
                )
                
                players.append(player)
                player_id += 1
        
        return players
    
    def _extract_ball(
        self, 
        boxes, 
        frame_number: int, 
        timestamp: float
    ) -> Optional[BallPosition]:
        """Extract ball position from YOLO detections."""
        
        if self.sport_config:
            ball_classes = self.sport_config.detection_classes.ball_classes
        else:
            ball_classes = [32]  # Default to 'sports ball' class
        
        best_ball = None
        best_confidence = 0
        
        for box in boxes:
            if int(box.cls) in ball_classes:
                confidence = float(box.conf[0])
                
                if confidence > best_confidence:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    bbox = BoundingBox(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        confidence=confidence
                    )
                    
                    best_ball = BallPosition(
                        frame_number=frame_number,
                        timestamp=timestamp,
                        bbox=bbox
                    )
                    best_confidence = confidence
        
        return best_ball
    
    def _detect_court(
        self, 
        frame: np.ndarray, 
        frame_number: int
    ) -> Optional[CourtDetection]:
        """Detect court boundaries (placeholder implementation)."""
        
        # This would implement court detection algorithm
        # For now, return None (court detection is complex and sport-specific)
        return None
    
    def _create_mock_analysis(
        self, 
        frame_number: int, 
        timestamp: float
    ) -> FrameAnalysis:
        """Create mock analysis data for testing."""
        
        # Create mock player positions
        mock_players = [
            PlayerPosition(
                player_id=0,
                frame_number=frame_number,
                timestamp=timestamp,
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300, confidence=0.8),
                tracking_confidence=0.8
            ),
            PlayerPosition(
                player_id=1,
                frame_number=frame_number,
                timestamp=timestamp,
                bbox=BoundingBox(x1=400, y1=150, x2=500, y2=350, confidence=0.7),
                tracking_confidence=0.7
            )
        ]
        
        # Create mock ball position
        mock_ball = BallPosition(
            frame_number=frame_number,
            timestamp=timestamp,
            bbox=BoundingBox(x1=250, y1=200, x2=270, y2=220, confidence=0.6)
        )
        
        return FrameAnalysis(
            frame_number=frame_number,
            timestamp=timestamp,
            players=mock_players,
            ball=mock_ball,
            court=None
        )
    
    def cleanup(self) -> None:
        """Clean up detector resources."""
        if self.model:
            # YOLO models don't need explicit cleanup
            pass
        logger.debug("YOLO detector cleanup completed") 