#!/usr/bin/env python3
"""
Test Audio Processing System
Tests the AudioAnalysisAgent and file download integration
"""

import os
import tempfile
import logging
from gaia_agent import GAIAAgent, AudioAnalysisAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_audio_agent_creation():
    """Test that AudioAnalysisAgent can be instantiated"""
    print("🧪 Testing AudioAnalysisAgent creation...")

    try:
        agent = AudioAnalysisAgent()
        print("✅ AudioAnalysisAgent created successfully")
        print(f"   - Agent Type: {agent.agent_type}")
        print(f"   - Supported formats: {agent.supported_formats}")
        print(f"   - Whisper available: {agent.whisper_available}")
        return True
    except Exception as e:
        print(f"❌ Failed to create AudioAnalysisAgent: {e}")
        return False

def test_audio_format_detection():
    """Test audio format detection"""
    print("\n🧪 Testing audio format detection...")

    try:
        agent = AudioAnalysisAgent()

        test_cases = [
            ("recipe.mp3", True),
            ("voice_memo.wav", True),
            ("audio.m4a", True),
            ("sound.ogg", True),
            ("music.flac", True),
            ("document.pdf", False),
            ("image.jpg", False),
            ("video.mp4", False)
        ]

        all_passed = True
        for filename, expected in test_cases:
            result = agent._check_audio_format(filename)
            if result == expected:
                print(f"✅ {filename}: {result} (expected {expected})")
            else:
                print(f"❌ {filename}: {result} (expected {expected})")
                all_passed = False

        return all_passed
    except Exception as e:
        print(f"❌ Audio format detection test failed: {e}")
        return False

def test_ingredient_extraction():
    """Test ingredient extraction from text"""
    print("\n🧪 Testing ingredient extraction...")

    try:
        agent = AudioAnalysisAgent()

        # Sample recipe text (simulating transcription)
        recipe_text = """
        For this strawberry pie filling, you'll need two cups of fresh strawberries,
        one cup of sugar, three tablespoons of cornstarch, a pinch of salt,
        and one teaspoon of vanilla extract. Also add a tablespoon of lemon juice
        for extra flavor.
        """

        question = "extract ingredients for filling"
        result = agent._extract_ingredients_from_text(recipe_text, question)

        print(f"✅ Extracted ingredients: {result}")

        # Check if common ingredients are found
        expected_ingredients = ['strawberries', 'sugar', 'cornstarch', 'salt', 'vanilla', 'lemon']
        found_count = sum(1 for ingredient in expected_ingredients if ingredient in result.lower())

        if found_count >= 3:  # At least half should be found
            print(f"✅ Found {found_count}/{len(expected_ingredients)} expected ingredients")
            return True
        else:
            print(f"⚠️ Only found {found_count}/{len(expected_ingredients)} expected ingredients")
            return False

    except Exception as e:
        print(f"❌ Ingredient extraction test failed: {e}")
        return False

def test_gaia_agent_integration():
    """Test GAIA Agent integration with audio files"""
    print("\n🧪 Testing GAIA Agent audio integration...")

    try:
        # Create GAIA agent
        gaia_agent = GAIAAgent("gpt-4o-mini")

        # Test with a simulated audio question
        question = """I have a voice memo with a recipe. Can you help me extract just the ingredients
                     for the filling? Please list them alphabetically without measurements."""

        # Simulate file paths (would be real in actual usage)
        fake_audio_files = ["strawberry_pie.mp3"]  # This would be a real path in practice

        print(f"✅ GAIA Agent created successfully")
        print(f"   - Audio question prepared")
        print(f"   - Would process files: {fake_audio_files}")

        # Note: We can't actually process without a real audio file
        print(f"ℹ️  Real audio processing requires actual audio files with Whisper")

        return True

    except Exception as e:
        print(f"❌ GAIA Agent integration test failed: {e}")
        return False

def test_agent_orchestration():
    """Test that audio agent is properly registered in orchestrator"""
    print("\n🧪 Testing agent orchestration...")

    try:
        from gaia_agent import ExecutionEngine

        engine = ExecutionEngine()

        # Check if audio_analysis agent is registered
        if "audio_analysis" in engine.agents:
            print("✅ AudioAnalysisAgent registered in ExecutionEngine")
            print(f"   - Available agents: {list(engine.agents.keys())}")
            return True
        else:
            print("❌ AudioAnalysisAgent not found in ExecutionEngine")
            print(f"   - Available agents: {list(engine.agents.keys())}")
            return False

    except Exception as e:
        print(f"❌ Agent orchestration test failed: {e}")
        return False

def run_all_tests():
    """Run all audio system tests"""
    print("🎵 Starting Audio Processing System Tests\n")

    tests = [
        ("Audio Agent Creation", test_audio_agent_creation),
        ("Audio Format Detection", test_audio_format_detection),
        ("Ingredient Extraction", test_ingredient_extraction),
        ("GAIA Agent Integration", test_gaia_agent_integration),
        ("Agent Orchestration", test_agent_orchestration),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "="*50)
    print("🎵 AUDIO SYSTEM TEST SUMMARY")
    print("="*50)

    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1

    total = len(results)
    print(f"\n📊 Results: {passed}/{total} tests passed ({(passed/total)*100:.1f}%)")

    if passed == total:
        print("🎉 All audio system tests passed!")
    else:
        print("⚠️  Some tests failed - check logs above")

    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
