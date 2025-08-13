# Auto-Highlight 🎾

AI-powered sports highlight extraction from videos using computer vision and large language models.

## Overview

Auto-Highlight automatically analyzes sports videos to identify and extract exciting moments. It combines:

- **Computer Vision**: YOLO object detection for player and ball tracking
- **Spatial Understanding**: Birds-eye view conversion for better context
- **AI Analysis**: LLM-powered highlight identification  
- **Video Processing**: Automated highlight extraction and compilation

## Features

- 🎥 **YouTube & Local Video Support**: Download from YouTube or process local files
- 🏃 **Multi-Sport Detection**: Currently supports tennis (basketball/soccer coming soon)
- 🤖 **Swappable LLM Providers**: Gemini, OpenAI GPT, Anthropic Claude
- 📊 **Advanced Tracking**: Player positions, ball trajectory, court detection
- 🎬 **Automated Editing**: Extract and concatenate highlights automatically
- ⚙️ **Professional Architecture**: Modular, extensible, and well-tested

## Quick Start

### Installation

**Prerequisites**: Python 3.9+, `uv` package manager

```bash
# Clone the repository
git clone https://github.com/auto-highlight/auto-highlight.git
cd auto-highlight

# Install dependencies with uv
uv sync

# Install development dependencies (optional)
uv sync --group dev

# Copy environment template
cp env.example .env
```

### Configuration

Edit `.env` file with your API keys:

```bash
# Choose your LLM provider
DEFAULT_LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_google_api_key_here

# Or use OpenAI
DEFAULT_LLM_PROVIDER=openai  
OPENAI_API_KEY=your_openai_api_key_here
```

### Basic Usage

```python
import asyncio
from auto_highlight import HighlightPipeline

async def main():
    # Initialize pipeline
    pipeline = HighlightPipeline()
    
    # Process a YouTube tennis video
    result = await pipeline.process_video(
        "https://www.youtube.com/watch?v=VIDEO_ID"
    )
    
    print(f"Found {result.total_highlights} highlights!")
    for highlight in result.highlight_candidates:
        print(f"- {highlight.highlight_type}: {highlight.description}")

if __name__ == "__main__":
    asyncio.run(main())
```

### Command Line Interface

```bash
# Process a YouTube video
auto-highlight process "https://www.youtube.com/watch?v=VIDEO_ID" --sport tennis

# Process a local video file
auto-highlight process "./tennis_match.mp4" --sport tennis --output-dir ./highlights

# Batch process multiple videos
auto-highlight batch ./video_urls.txt --sport tennis
```

## Architecture

### Core Components

```
auto-highlight/
├── acquisition/          # Video download and loading
│   ├── youtube.py       # YouTube video acquisition
│   └── local.py         # Local file processing
├── detection/           # Computer vision pipeline  
│   ├── yolo.py         # YOLO object detection
│   ├── tracking.py     # Multi-object tracking
│   └── bev_converter.py # Birds-eye view conversion
├── llm/                # LLM provider abstraction
│   ├── gemini.py       # Google Gemini integration
│   ├── openai.py       # OpenAI GPT integration
│   └── prompts/        # Sport-specific prompts
├── processing/         # Video editing and output
│   ├── video_editor.py # Highlight extraction
│   └── highlights.py   # Highlight data models
└── config/            # Configuration management
    ├── settings.py     # Application settings
    └── sports_configs.py # Sport-specific configs
```

### Data Flow

1. **Video Acquisition**: Download YouTube video or load local file
2. **Object Detection**: YOLO detects players, ball, court boundaries
3. **Tracking & BEV**: Multi-object tracking + coordinate transformation
4. **LLM Analysis**: AI identifies highlight moments from movement data
5. **Video Editing**: Extract and concatenate highlight clips

## Supported Sports

### Tennis 🎾 (Fully Supported)
- Player detection and tracking
- Ball trajectory analysis  
- Court boundary detection
- Highlight types: aces, winners, rallies, volleys, etc.

### Coming Soon
- **Basketball** 🏀: Dunks, three-pointers, fast breaks
- **Soccer** ⚽: Goals, saves, tackles, passes

## LLM Providers

### Google Gemini (Recommended)
```bash
DEFAULT_LLM_PROVIDER=gemini
LLM_MODEL=gemini-1.5-pro
GOOGLE_API_KEY=your_key_here
```

### OpenAI GPT
```bash
DEFAULT_LLM_PROVIDER=openai
LLM_MODEL=gpt-4
OPENAI_API_KEY=your_key_here
```

### Anthropic Claude
```bash
DEFAULT_LLM_PROVIDER=anthropic
LLM_MODEL=claude-3-sonnet-20240229
ANTHROPIC_API_KEY=your_key_here
```

## Development

### Setup Development Environment

```bash
# Install development dependencies
uv sync --group dev

# Install pre-commit hooks
pre-commit install

# Run tests
uv run pytest

# Code formatting
uv run black src/ tests/
uv run isort src/ tests/

# Type checking
uv run mypy src/
```

### Project Structure

```
src/auto_highlight/     # Main package
├── __init__.py        # Package exports
├── main.py           # CLI entry point
├── core/             # Core data models and pipeline
├── config/           # Configuration management
├── acquisition/      # Video acquisition modules
├── detection/        # Computer vision pipeline
├── llm/             # LLM provider implementations
├── processing/      # Video processing and editing
└── utils/           # Utility functions

tests/                # Test suite
├── unit/            # Unit tests
├── integration/     # Integration tests
└── fixtures/        # Test data

docs/                # Documentation
examples/            # Usage examples
scripts/             # Development scripts
```

### Adding New Sports

1. Create sport config in `config/sports_configs.py`:

```python
class NewSportConfig(SportConfig):
    def get_court_dimensions(self) -> CourtDimensions:
        return CourtDimensions(width=X, length=Y)
    
    def get_highlight_prompt_template(self) -> str:
        return "Sport-specific prompt..."
```

2. Register in `SPORT_CONFIGS` dictionary
3. Add detection classes and highlight types
4. Test with sample videos

### Adding New LLM Providers

1. Implement `BaseLLMProvider` interface:

```python
class NewLLMProvider(BaseLLMProvider):
    async def analyze_highlights(self, video_metadata, frame_analyses, sport_config):
        # Implementation here
        pass
```

2. Register in pipeline factory method
3. Add configuration options
4. Update documentation

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DEFAULT_LLM_PROVIDER` | LLM provider to use | `gemini` |
| `LLM_MODEL` | Model name | `gemini-1.5-pro` |
| `YOLO_MODEL` | YOLO model file | `yolov8n.pt` |
| `OUTPUT_DIR` | Output directory | `./outputs` |
| `LOG_LEVEL` | Logging level | `INFO` |

### Advanced Configuration

See `src/auto_highlight/config/settings.py` for all configuration options.

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Workflow

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for object detection
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) for YouTube video downloading
- [OpenCV](https://opencv.org/) for computer vision operations
- [LangChain](https://langchain.com/) for LLM integration patterns

## Support

- 📧 Email: team@auto-highlight.com
- 🐛 Issues: [GitHub Issues](https://github.com/auto-highlight/auto-highlight/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/auto-highlight/auto-highlight/discussions)

---

**Auto-Highlight** - Making sports video analysis accessible to everyone! 🚀 