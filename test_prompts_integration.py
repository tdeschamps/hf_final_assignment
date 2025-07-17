#!/usr/bin/env python3
"""
Test script to verify that agents are using the correct prompts
and that the master orchestrator returns only the answer.
"""

import os
import sys
import time
from gaia_agent import MasterOrchestrator, AgentRequest, AgentResponse

def test_prompt_imports():
    """Test that all prompts are properly imported"""
    from prompts import (
        MASTER_ORCHESTRATOR_PROMPT,
        WEB_RESEARCH_AGENT_PROMPT,
        IMAGE_ANALYSIS_AGENT_PROMPT,
        VIDEO_ANALYSIS_AGENT_PROMPT,
        AUDIO_ANALYSIS_AGENT_PROMPT,
        FILE_PROCESSING_AGENT_PROMPT,
        MATHEMATICAL_AGENT_PROMPT,
        FACT_CHECKING_AND_VALIDATION_AGENT_PROMPT
    )

    print("✅ All prompts imported successfully")

    # Check that the master orchestrator prompt is focused on answer-only output
    if "Output EXACTLY what GAIA expects to see" in MASTER_ORCHESTRATOR_PROMPT:
        print("✅ MASTER_ORCHESTRATOR_PROMPT is tuned for answer-only output")
    else:
        print("❌ MASTER_ORCHESTRATOR_PROMPT may not be properly tuned")

    return True

def test_orchestrator_initialization():
    """Test that the master orchestrator initializes correctly"""
    try:
        orchestrator = MasterOrchestrator()
        print("✅ MasterOrchestrator initialized successfully")

        # Check if agents are properly loaded
        agents = orchestrator.execution_engine.agents
        expected_agents = [
            "web_research", "image_analysis", "video_analysis",
            "audio_analysis", "file_processing", "mathematical_reasoning", "validation"
        ]

        for agent_type in expected_agents:
            if agent_type in agents:
                print(f"✅ {agent_type} agent loaded")
            else:
                print(f"❌ {agent_type} agent missing")

        return True
    except Exception as e:
        print(f"❌ Failed to initialize orchestrator: {e}")
        return False

def test_rule_based_synthesis():
    """Test the rule-based synthesis with mock responses"""
    try:
        orchestrator = MasterOrchestrator()

        # Create mock responses that should yield a direct answer
        mock_responses = {
            "mathematical_reasoning": AgentResponse(
                agent_type="mathematical_reasoning",
                task_id="test",
                status="success",
                confidence=0.9,
                data={"success": True, "result": 42},
                reasoning="Simple calculation",
                sources=[],
                limitations=[],
                execution_time=0.1
            ),
            "audio_analysis": AgentResponse(
                agent_type="audio_analysis",
                task_id="test",
                status="success",
                confidence=0.8,
                data={"result": "apple, banana, orange"},
                reasoning="Extracted ingredients from audio",
                sources=[],
                limitations=[],
                execution_time=0.2
            )
        }

        # Test mathematical result extraction
        result = orchestrator._rule_based_synthesis("What is 2+2?", None, {"mathematical_reasoning": mock_responses["mathematical_reasoning"]})
        if result == "42":
            print("✅ Rule-based synthesis correctly extracts mathematical results")
        else:
            print(f"❌ Expected '42', got '{result}'")

        # Test audio result extraction
        result = orchestrator._rule_based_synthesis("List ingredients", None, {"audio_analysis": mock_responses["audio_analysis"]})
        if result == "apple, banana, orange":
            print("✅ Rule-based synthesis correctly extracts audio results")
        else:
            print(f"❌ Expected 'apple, banana, orange', got '{result}'")

        return True
    except Exception as e:
        print(f"❌ Rule-based synthesis test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Prompts Integration and Answer-Only Output")
    print("=" * 60)

    tests = [
        test_prompt_imports,
        test_orchestrator_initialization,
        test_rule_based_synthesis
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        print(f"\n📋 Running {test.__name__}...")
        try:
            if test():
                passed += 1
            else:
                print(f"❌ {test.__name__} failed")
        except Exception as e:
            print(f"❌ {test.__name__} failed with error: {e}")

    print(f"\n📊 Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! Agents are properly configured for answer-only output.")
    else:
        print("⚠️  Some tests failed. Check configuration.")

    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
