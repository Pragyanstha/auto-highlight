"""
Main CLI entry point for Auto-Highlight.
"""

import asyncio
from pathlib import Path
from typing import Optional, List
import typer
from rich.console import Console
from rich.progress import Progress
from rich.table import Table
from loguru import logger

from .core.pipeline import HighlightPipeline
from .core.models import PipelineConfig, VideoSource
from .config import settings

# Create the main CLI app
app = typer.Typer(
    name="auto-highlight",
    help="AI-powered sports highlight extraction from videos",
    rich_markup_mode="rich",
)

console = Console()


@app.command()
def process(
    video_input: str = typer.Argument(..., help="YouTube URL or local video file path"),
    sport: str = typer.Option("tennis", help="Sport type (tennis, basketball, soccer)"),
    output_dir: Optional[Path] = typer.Option(None, help="Output directory for highlights"),
    llm_provider: Optional[str] = typer.Option(None, help="LLM provider (gemini, openai, anthropic)"),
    confidence_threshold: float = typer.Option(0.5, help="Minimum confidence for highlights"),
    max_duration: float = typer.Option(30.0, help="Maximum highlight duration in seconds"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging"),
) -> None:
    """
    Process a single video to extract highlights.
    
    Examples:
        auto-highlight process "https://www.youtube.com/watch?v=VIDEO_ID"
        auto-highlight process "./tennis_match.mp4" --sport tennis
        auto-highlight process "video.mp4" --output-dir ./highlights --verbose
    """
    if verbose:
        logger.remove()
        logger.add(lambda msg: console.print(msg, end=""), level="DEBUG")
    
    # Create pipeline configuration
    config = PipelineConfig(
        sport=sport,
        video_source=VideoSource.YOUTUBE if video_input.startswith("http") else VideoSource.LOCAL,
        highlight_confidence_threshold=confidence_threshold,
        max_highlight_duration=max_duration,
    )
    
    # Override LLM provider if specified
    if llm_provider:
        settings.llm.provider = llm_provider
    
    async def run_processing():
        pipeline = HighlightPipeline(config)
        
        try:
            console.print(f"[bold blue]Processing video:[/bold blue] {video_input}")
            console.print(f"[bold green]Sport:[/bold green] {sport}")
            console.print(f"[bold green]LLM Provider:[/bold green] {settings.llm.provider}")
            
            with Progress() as progress:
                task = progress.add_task("Processing video...", total=None)
                
                result = await pipeline.process_video(
                    video_input=video_input,
                    output_dir=output_dir
                )
                
                progress.update(task, completed=True)
            
            # Display results
            _display_results(result)
            
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {str(e)}")
            raise typer.Exit(1)
        finally:
            pipeline.cleanup()
    
    asyncio.run(run_processing())


@app.command()
def batch(
    video_list: Path = typer.Argument(..., help="File containing video URLs/paths (one per line)"),
    sport: str = typer.Option("tennis", help="Sport type"),
    output_dir: Optional[Path] = typer.Option(None, help="Output directory for highlights"),
    llm_provider: Optional[str] = typer.Option(None, help="LLM provider"),
    max_workers: int = typer.Option(1, help="Maximum number of concurrent workers"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging"),
) -> None:
    """
    Process multiple videos in batch from a file list.
    
    The input file should contain one video URL or file path per line.
    """
    if verbose:
        logger.remove()
        logger.add(lambda msg: console.print(msg, end=""), level="DEBUG")
    
    if not video_list.exists():
        console.print(f"[bold red]Error:[/bold red] File not found: {video_list}")
        raise typer.Exit(1)
    
    # Read video list
    video_inputs = []
    with open(video_list) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                video_inputs.append(line)
    
    if not video_inputs:
        console.print(f"[bold red]Error:[/bold red] No videos found in {video_list}")
        raise typer.Exit(1)
    
    console.print(f"[bold blue]Batch processing {len(video_inputs)} videos[/bold blue]")
    
    # Create pipeline configuration
    config = PipelineConfig(
        sport=sport,
        batch_processing=True,
    )
    
    if llm_provider:
        settings.llm.provider = llm_provider
    
    async def run_batch():
        pipeline = HighlightPipeline(config)
        
        try:
            results = await pipeline.process_batch(
                video_inputs=video_inputs,
                output_dir=output_dir
            )
            
            # Display batch results
            _display_batch_results(results)
            
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {str(e)}")
            raise typer.Exit(1)
        finally:
            pipeline.cleanup()
    
    asyncio.run(run_batch())


@app.command()
def info(
    video_input: str = typer.Argument(..., help="YouTube URL or local video file path"),
) -> None:
    """Get video information without processing."""
    
    async def get_info():
        try:
            from .acquisition.youtube import YouTubeAcquisition
            from .acquisition.local import LocalVideoAcquisition
            
            if video_input.startswith("http"):
                acquisition = YouTubeAcquisition()
            else:
                acquisition = LocalVideoAcquisition()
            
            metadata = await acquisition.get_metadata_only(video_input)
            
            # Display metadata
            table = Table(title="Video Information")
            table.add_column("Property", style="cyan")
            table.add_column("Value", style="white")
            
            table.add_row("Title", metadata.title or "N/A")
            table.add_row("Duration", f"{metadata.duration:.1f}s" if metadata.duration else "N/A")
            table.add_row("FPS", f"{metadata.fps:.1f}" if metadata.fps else "N/A")
            table.add_row("Resolution", f"{metadata.width}x{metadata.height}" if metadata.width else "N/A")
            table.add_row("Format", metadata.format or "N/A")
            table.add_row("Source", metadata.source.value)
            
            if metadata.file_size:
                table.add_row("File Size", f"{metadata.file_size / 1024 / 1024:.1f} MB")
            
            console.print(table)
            
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {str(e)}")
            raise typer.Exit(1)
    
    asyncio.run(get_info())


@app.command()
def config() -> None:
    """Show current configuration."""
    
    table = Table(title="Auto-Highlight Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="white")
    
    # LLM settings
    table.add_row("LLM Provider", settings.llm.provider)
    table.add_row("LLM Model", settings.llm.model)
    
    # Video settings
    table.add_row("Output Directory", str(settings.video.output_dir))
    table.add_row("Temp Directory", str(settings.video.temp_dir))
    table.add_row("Max Duration", f"{settings.video.max_duration}s")
    
    # YOLO settings
    table.add_row("YOLO Model", settings.yolo.model)
    table.add_row("Detection Confidence", str(settings.yolo.confidence))
    
    # Processing settings
    table.add_row("Batch Size", str(settings.processing.batch_size))
    table.add_row("GPU Enabled", str(settings.processing.enable_gpu))
    
    console.print(table)


def _display_results(result) -> None:
    """Display processing results in a nice format."""
    
    # Summary table
    summary = Table(title="Processing Summary")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", style="white")
    
    summary.add_row("Video Title", result.video_metadata.title)
    summary.add_row("Sport", result.sport)
    summary.add_row("Processing Time", f"{result.processing_time:.1f}s")
    summary.add_row("Frames Analyzed", str(result.total_frames))
    summary.add_row("Highlights Found", str(result.total_highlights))
    summary.add_row("Total Highlight Duration", f"{result.total_highlight_duration:.1f}s")
    
    console.print(summary)
    
    # Highlights table
    if result.highlight_candidates:
        highlights = Table(title="Detected Highlights")
        highlights.add_column("Type", style="green")
        highlights.add_column("Time", style="yellow")
        highlights.add_column("Duration", style="cyan")
        highlights.add_column("Confidence", style="magenta")
        highlights.add_column("Description", style="white")
        
        for highlight in result.highlight_candidates[:10]:  # Show top 10
            highlights.add_row(
                highlight.highlight_type.value,
                f"{highlight.start_time:.1f}s",
                f"{highlight.duration:.1f}s",
                f"{highlight.confidence:.2f}",
                highlight.description[:50] + "..." if len(highlight.description) > 50 else highlight.description
            )
        
        console.print(highlights)
        
        if len(result.highlight_candidates) > 10:
            console.print(f"[dim]... and {len(result.highlight_candidates) - 10} more highlights[/dim]")
    
    # Output files
    if result.output_paths:
        console.print(f"\n[bold green]Generated highlight videos:[/bold green]")
        for path in result.output_paths:
            console.print(f"  📹 {path}")


def _display_batch_results(results: List) -> None:
    """Display batch processing results."""
    
    successful = [r for r in results if not r.errors]
    failed = [r for r in results if r.errors]
    
    console.print(f"\n[bold green]Batch Processing Complete[/bold green]")
    console.print(f"✅ Successful: {len(successful)}")
    console.print(f"❌ Failed: {len(failed)}")
    
    total_highlights = sum(r.total_highlights for r in successful)
    total_duration = sum(r.total_highlight_duration for r in successful)
    
    console.print(f"🎬 Total Highlights: {total_highlights}")
    console.print(f"⏱️ Total Duration: {total_duration:.1f}s")
    
    if failed:
        console.print(f"\n[bold red]Failed Videos:[/bold red]")
        for result in failed:
            console.print(f"  ❌ {result.video_metadata.title}: {result.errors[0]}")


if __name__ == "__main__":
    app() 