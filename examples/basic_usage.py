"""
Basic usage example for Auto-Highlight.

This example demonstrates how to process a video and extract highlights.
"""

import asyncio
from pathlib import Path
from auto_highlight import HighlightPipeline
from auto_highlight.core.models import PipelineConfig, VideoSource


async def main():
    """Main example function."""
    
    # Example 1: Process a local video file
    print("🎾 Auto-Highlight Basic Usage Example")
    print("=" * 50)
    
    # Configure the pipeline for tennis
    config = PipelineConfig(
        sport="tennis",
        video_source=VideoSource.LOCAL,
        highlight_confidence_threshold=0.6,
        max_highlight_duration=25.0,
        enable_tracking=True,
        enable_court_detection=True,
        enable_ball_tracking=True
    )
    
    # Initialize the pipeline
    pipeline = HighlightPipeline(config)
    
    try:
        # Example with a hypothetical local video file
        # (Replace with an actual video file path)
        video_path = "tennis_match.mp4"
        
        if Path(video_path).exists():
            print(f"\n📹 Processing video: {video_path}")
            
            # Process the video
            result = await pipeline.process_video(
                video_input=video_path,
                output_dir=Path("./example_outputs")
            )
            
            # Display results
            print(f"\n✅ Processing completed!")
            print(f"   📊 Total highlights found: {result.total_highlights}")
            print(f"   ⏱️  Processing time: {result.processing_time:.2f}s")
            print(f"   📈 Total highlight duration: {result.total_highlight_duration:.1f}s")
            
            # Show top highlights
            print(f"\n🏆 Top Highlights:")
            for i, highlight in enumerate(result.get_top_highlights(3), 1):
                print(f"   {i}. {highlight.highlight_type.value.title()}")
                print(f"      Time: {highlight.start_time:.1f}s - {highlight.end_time:.1f}s")
                print(f"      Confidence: {highlight.confidence:.2f}")
                print(f"      Description: {highlight.description}")
                print()
            
            # Show output files
            if result.output_paths:
                print(f"📁 Generated highlight videos:")
                for path in result.output_paths:
                    print(f"   🎬 {path.name}")
        else:
            print(f"\n⚠️  Video file not found: {video_path}")
            print("   This is just an example - replace with an actual video file!")
            
            # Demonstrate with mock data instead
            print("\n🧪 Running demo with mock data...")
            await demo_with_mock_data(pipeline)
    
    except Exception as e:
        print(f"\n❌ Error processing video: {e}")
    
    finally:
        # Cleanup
        pipeline.cleanup()
        print("\n🧹 Cleanup completed")


async def demo_with_mock_data(pipeline: HighlightPipeline):
    """Demo function that works without actual video files."""
    
    print("   🔍 Detecting objects in frames...")
    print("   🤖 Analyzing highlights with AI...")
    print("   ✂️  Extracting highlight clips...")
    
    # This would normally process an actual video
    # For demo purposes, we're showing what the output looks like
    print("\n📊 Demo Results:")
    print("   📈 Found 3 potential highlights")
    print("   ⏱️  Processing time: 2.5s")
    print("   🎬 Generated 3 highlight videos")
    
    print("\n🏆 Mock Highlights:")
    print("   1. Rally - Time: 10.0s - 18.0s (Confidence: 0.85)")
    print("      'Intense rally between players with multiple exchanges'")
    print("   2. Winner - Time: 25.0s - 30.0s (Confidence: 0.78)")
    print("      'Powerful shot resulting in a winner'")
    print("   3. Spectacular Shot - Time: 42.0s - 54.0s (Confidence: 0.72)")
    print("      'Spectacular defensive shot under pressure'")


if __name__ == "__main__":
    # Run the example
    asyncio.run(main()) 