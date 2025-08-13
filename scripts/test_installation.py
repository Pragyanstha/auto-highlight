#!/usr/bin/env python3
"""
Test script to verify Auto-Highlight installation and basic functionality.
"""

import sys
import traceback
from pathlib import Path

def test_imports():
    """Test that all core modules can be imported."""
    print("📦 Testing imports...")
    
    try:
        # Core imports
        from auto_highlight import HighlightPipeline, Settings
        from auto_highlight.core.models import PipelineConfig, VideoSource, HighlightType
        from auto_highlight.config import settings, get_sport_config
        
        # Component imports
        from auto_highlight.acquisition import YouTubeAcquisition, LocalVideoAcquisition
        from auto_highlight.detection import YOLODetector
        from auto_highlight.llm import GeminiProvider, OpenAIProvider
        from auto_highlight.processing import VideoEditor
        
        print("   ✅ All imports successful")
        return True
        
    except Exception as e:
        print(f"   ❌ Import failed: {e}")
        traceback.print_exc()
        return False

def test_config():
    """Test configuration system."""
    print("⚙️  Testing configuration...")
    
    try:
        from auto_highlight.config import settings, get_sport_config
        
        # Test settings access
        assert settings.llm.provider in ["gemini", "openai", "anthropic"]
        assert settings.video.output_dir is not None
        assert settings.yolo.model is not None
        
        # Test sport configs
        tennis_config = get_sport_config("tennis")
        assert tennis_config is not None
        assert tennis_config.get_highlight_prompt_template() is not None
        
        print("   ✅ Configuration system working")
        return True
        
    except Exception as e:
        print(f"   ❌ Configuration test failed: {e}")
        traceback.print_exc()
        return False

def test_models():
    """Test data models and validation."""
    print("📊 Testing data models...")
    
    try:
        from auto_highlight.core.models import (
            VideoMetadata, VideoSource, BoundingBox, 
            PlayerPosition, HighlightCandidate, HighlightType
        )
        
        # Test basic model creation
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200, confidence=0.8)
        assert bbox.width == 90
        assert bbox.height == 180
        assert bbox.center == (55, 110)
        
        # Test VideoMetadata
        metadata = VideoMetadata(
            source=VideoSource.LOCAL,
            title="Test Video",
            duration=120.0
        )
        assert metadata.source == VideoSource.LOCAL
        assert metadata.title == "Test Video"
        
        # Test HighlightCandidate
        highlight = HighlightCandidate(
            start_time=10.0,
            end_time=20.0,
            highlight_type=HighlightType.RALLY,
            confidence=0.85,
            description="Test highlight"
        )
        assert highlight.duration == 10.0
        
        print("   ✅ Data models working correctly")
        return True
        
    except Exception as e:
        print(f"   ❌ Model test failed: {e}")
        traceback.print_exc()
        return False

def test_cli():
    """Test CLI interface."""
    print("🖥️  Testing CLI interface...")
    
    try:
        from auto_highlight.main import app
        assert app is not None
        
        print("   ✅ CLI interface accessible")
        return True
        
    except Exception as e:
        print(f"   ❌ CLI test failed: {e}")
        traceback.print_exc()
        return False

def test_dependencies():
    """Test optional dependencies."""
    print("🔗 Testing dependencies...")
    
    dependencies = {
        "cv2": "OpenCV",
        "numpy": "NumPy", 
        "pydantic": "Pydantic",
        "typer": "Typer",
        "rich": "Rich",
        "loguru": "Loguru",
        "yt_dlp": "yt-dlp"
    }
    
    missing = []
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} (missing)")
            missing.append(name)
    
    optional_deps = {
        "ultralytics": "Ultralytics YOLO",
        "google.generativeai": "Google Generative AI",
        "openai": "OpenAI",
    }
    
    print("\n   Optional dependencies:")
    for module, name in optional_deps.items():
        try:
            __import__(module)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ⚠️  {name} (optional - install for full functionality)")
    
    return len(missing) == 0

def test_directory_structure():
    """Test that required directories exist."""
    print("📁 Testing directory structure...")
    
    try:
        from auto_highlight.config import settings
        
        # Test that directories are created
        assert settings.video.output_dir.exists()
        assert settings.video.temp_dir.exists()
        
        print("   ✅ Directory structure valid")
        return True
        
    except Exception as e:
        print(f"   ❌ Directory test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("🧪 Auto-Highlight Installation Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config,
        test_models,
        test_cli,
        test_dependencies,
        test_directory_structure,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            print()
        except Exception as e:
            print(f"   💥 Test crashed: {e}")
            print()
    
    print("=" * 50)
    print(f"📈 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Auto-Highlight is ready to use.")
        print("\n🚀 Next steps:")
        print("   1. Set up your API keys in .env file")
        print("   2. Try: uv run python examples/basic_usage.py")
        print("   3. Process your first video: uv run python -m src.auto_highlight.main process <video_path>")
        return 0
    else:
        print(f"⚠️  {total - passed} tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 