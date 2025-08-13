"""
Sport-specific configurations for different sports.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import numpy as np


@dataclass
class CourtDimensions:
    """Court/field dimensions for BEV conversion."""
    width: float  # in meters
    length: float  # in meters
    
    
@dataclass 
class DetectionClasses:
    """YOLO detection classes for each sport."""
    player_classes: List[int]
    ball_classes: List[int]
    equipment_classes: List[int]


class SportConfig(ABC):
    """Abstract base class for sport-specific configurations."""
    
    def __init__(self):
        self.court_dimensions = self.get_court_dimensions()
        self.detection_classes = self.get_detection_classes()
        self.highlight_keywords = self.get_highlight_keywords()
        self.bev_transform_points = self.get_bev_transform_points()
    
    @abstractmethod
    def get_court_dimensions(self) -> CourtDimensions:
        """Get the court/field dimensions."""
        pass
    
    @abstractmethod
    def get_detection_classes(self) -> DetectionClasses:
        """Get YOLO detection classes for this sport."""
        pass
    
    @abstractmethod
    def get_highlight_keywords(self) -> List[str]:
        """Get keywords that indicate highlights for this sport."""
        pass
    
    @abstractmethod
    def get_bev_transform_points(self) -> List[Tuple[float, float]]:
        """Get default court corner points for BEV transformation."""
        pass
    
    @abstractmethod
    def get_highlight_prompt_template(self) -> str:
        """Get the LLM prompt template for highlight detection."""
        pass


class TennisConfig(SportConfig):
    """Tennis-specific configuration."""
    
    def get_court_dimensions(self) -> CourtDimensions:
        # Standard tennis court dimensions
        return CourtDimensions(width=10.97, length=23.77)
    
    def get_detection_classes(self) -> DetectionClasses:
        # Standard COCO classes: 0=person, 32=sports ball
        return DetectionClasses(
            player_classes=[0],  # person
            ball_classes=[32],   # sports ball
            equipment_classes=[39, 40]  # tennis racket, bottle
        )
    
    def get_highlight_keywords(self) -> List[str]:
        return [
            "winner", "ace", "serve", "rally", "volley", "smash", 
            "drop shot", "passing shot", "break point", "match point",
            "deuce", "advantage", "net", "baseline", "cross court"
        ]
    
    def get_bev_transform_points(self) -> List[Tuple[float, float]]:
        """Default tennis court corner points (clockwise from top-left)."""
        return [
            (0.0, 0.0),        # Top-left corner
            (23.77, 0.0),      # Top-right corner  
            (23.77, 10.97),    # Bottom-right corner
            (0.0, 10.97)       # Bottom-left corner
        ]
    
    def get_highlight_prompt_template(self) -> str:
        return """
        You are analyzing a tennis match video to identify highlight moments.
        
        Given the following tennis match data:
        - Frame timestamps and player positions on court
        - Ball tracking data (if available)
        - Court boundaries and player movements
        
        Identify potential highlight moments based on:
        1. **Powerful shots**: Fast ball speeds, sharp angles
        2. **Aces and winners**: Unreturned serves, unreachable shots
        3. **Long rallies**: Extended back-and-forth exchanges (>10 shots)
        4. **Net play**: Volleys, overhead smashes, drop shots
        5. **Dramatic points**: Break points, match points, deuces
        6. **Exceptional movement**: Diving saves, running shots, court coverage
        
        For each highlight candidate, provide:
        - Start time (seconds)
        - End time (seconds) 
        - Highlight type (ace, winner, rally, volley, etc.)
        - Confidence score (0-1)
        - Brief description
        
        Context data: {context_data}
        """


class BasketballConfig(SportConfig):
    """Basketball-specific configuration (future implementation)."""
    
    def get_court_dimensions(self) -> CourtDimensions:
        # NBA court dimensions
        return CourtDimensions(width=15.24, length=28.65)
    
    def get_detection_classes(self) -> DetectionClasses:
        return DetectionClasses(
            player_classes=[0],  # person
            ball_classes=[32],   # sports ball
            equipment_classes=[]
        )
    
    def get_highlight_keywords(self) -> List[str]:
        return [
            "dunk", "three pointer", "steal", "block", "assist", 
            "rebound", "fast break", "slam", "buzzer beater"
        ]
    
    def get_bev_transform_points(self) -> List[Tuple[float, float]]:
        return [
            (0.0, 0.0), (28.65, 0.0), (28.65, 15.24), (0.0, 15.24)
        ]
    
    def get_highlight_prompt_template(self) -> str:
        return """
        Basketball highlight detection prompt template.
        (To be implemented based on basketball-specific patterns)
        
        Context data: {context_data}
        """


class SoccerConfig(SportConfig):
    """Soccer/Football-specific configuration (future implementation)."""
    
    def get_court_dimensions(self) -> CourtDimensions:
        # FIFA field dimensions (standard)
        return CourtDimensions(width=68.0, length=105.0)
    
    def get_detection_classes(self) -> DetectionClasses:
        return DetectionClasses(
            player_classes=[0],  # person
            ball_classes=[32],   # sports ball  
            equipment_classes=[]
        )
    
    def get_highlight_keywords(self) -> List[str]:
        return [
            "goal", "penalty", "free kick", "corner", "offside",
            "save", "tackle", "pass", "dribble", "header"
        ]
    
    def get_bev_transform_points(self) -> List[Tuple[float, float]]:
        return [
            (0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0)
        ]
    
    def get_highlight_prompt_template(self) -> str:
        return """
        Soccer highlight detection prompt template.
        (To be implemented based on soccer-specific patterns)
        
        Context data: {context_data}
        """


# Sport configuration registry
SPORT_CONFIGS: Dict[str, SportConfig] = {
    "tennis": TennisConfig(),
    "basketball": BasketballConfig(), 
    "soccer": SoccerConfig(),
    "football": SoccerConfig(),  # alias
}


def get_sport_config(sport: str) -> SportConfig:
    """Get sport configuration by name."""
    sport_lower = sport.lower()
    if sport_lower not in SPORT_CONFIGS:
        raise ValueError(f"Unsupported sport: {sport}. Supported: {list(SPORT_CONFIGS.keys())}")
    return SPORT_CONFIGS[sport_lower]


def list_supported_sports() -> List[str]:
    """Get list of supported sports."""
    return list(SPORT_CONFIGS.keys()) 