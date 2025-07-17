#!/usr/bin/env python3
"""
Test Video Quote Extraction
Demonstrates the YouTube video quote extraction capabilities
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gaia_agent import GAIAAgent

def test_video_quote_extraction():
    """Test video quote extraction functionality"""

    print("🎬 Testing Video Quote Extraction")
    print("=" * 50)

    # Initialize GAIA Agent
    agent = GAIAAgent()

    # Example: Stargate SG-1 - Teal'c quote extraction
    # This is a common example from the GAIA benchmark
    test_cases = [
        {
            "question": "What does Teal'c say in response to 'Isn't that hot?'",
            "video_url": "https://www.youtube.com/watch?v=1htKBjuUWec",
            "description": "Classic Teal'c response from Stargate SG-1"
        },
        {
            "question": "What does the character say when asked about the temperature?",
            "video_url": "https://www.youtube.com/watch?v=1htKBjuUWec",
            "description": "Alternative phrasing of the same question"
        }
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🔍 Test Case {i}: {test_case['description']}")
        print(f"Question: {test_case['question']}")
        print(f"Video URL: {test_case['video_url']}")
        print("-" * 40)

        try:
            # Process the question with video URL
            result = agent.process_question(
                question=test_case["question"],
                video_urls=[test_case["video_url"]]
            )

            print(f"✅ Answer: {result['answer']}")
            print(f"🎯 Confidence: {result['confidence']:.2%}")
            print(f"⏱️  Processing Time: {result['execution_time']:.2f}s")

            # Display additional details
            if 'validation' in result:
                validation = result['validation']
                if 'quote_found' in validation:
                    print(f"📝 Quote Found: {'Yes' if validation['quote_found'] else 'No'}")

                if 'video_processed' in validation:
                    print(f"🎥 Video Processed: {'Yes' if validation['video_processed'] else 'No'}")

            if 'evidence' in result:
                evidence = result['evidence']
                if 'video_metadata' in evidence:
                    metadata = evidence['video_metadata']
                    print(f"📊 Video Title: {metadata.get('title', 'Unknown')}")
                    print(f"⏰ Duration: {metadata.get('duration', 0)} seconds")

        except Exception as e:
            print(f"❌ Error: {str(e)}")

        print("=" * 50)

def test_dependency_availability():
    """Test if video processing dependencies are available"""

    print("\n🔧 Checking Video Processing Dependencies")
    print("=" * 50)

    dependencies = [
        ("yt-dlp", "YouTube video downloading"),
        ("whisper", "Audio transcription"),
        ("ffmpeg", "Audio/video processing")
    ]

    for dep_name, description in dependencies:
        try:
            if dep_name == "yt-dlp":
                import yt_dlp
                status = "✅ Available"
            elif dep_name == "whisper":
                import whisper
                status = "✅ Available"
            elif dep_name == "ffmpeg":
                import ffmpeg
                status = "✅ Available"
        except ImportError:
            status = f"❌ Missing - Install with: pip install {dep_name.replace('-', '_')}"

        print(f"{dep_name:12}: {status:20} - {description}")

def test_quote_parsing():
    """Test the quote query parsing functionality"""

    print("\n🔍 Testing Quote Query Parsing")
    print("=" * 50)

    from gaia_agent import MasterOrchestrator

    orchestrator = MasterOrchestrator()

    test_questions = [
        "What does Teal'c say in response to 'Isn't that hot?'",
        "What does John say when asked 'Are you ready?'",
        "How does the character respond to 'Do you understand?'",
        "What is the reply to 'Can you help me?'"
    ]

    for question in test_questions:
        print(f"\nQuery: {question}")
        components = orchestrator._parse_quote_query(question)
        print(f"  Speaker: {components.get('speaker', 'Not found')}")
        print(f"  Target Question: {components.get('target_question', 'Not found')}")
        print(f"  Query Type: {components.get('query_type', 'Unknown')}")

if __name__ == "__main__":
    print("🚀 GAIA Agent Video Quote Extraction Test Suite")
    print("=" * 60)

    # Check dependencies first
    test_dependency_availability()

    # Test quote parsing
    test_quote_parsing()

    # Test actual video processing (only if dependencies are available)
    try:
        import yt_dlp
        import whisper
        print("\n📦 All dependencies available - proceeding with full test")
        test_video_quote_extraction()
    except ImportError:
        print("\n⚠️  Some dependencies missing - skipping video processing test")
        print("Install with: pip install yt-dlp openai-whisper")

    print("\n✨ Test suite completed!")
