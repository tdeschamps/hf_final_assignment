#!/usr/bin/env python3
"""
Test script for the LangGraph GAIA Agent
"""
import os
import sys
sys.path.append('.')

from gaia_agent import create_gaia_agent

def test_agent():
    """Test the agent with a simple question"""
    print("🧪 Testing LangGraph GAIA Agent...")

    agent = create_gaia_agent()

    # Test questions
    test_questions = [
        "What is 2 + 2?",
        "What is the capital of France?",
        "Calculate 15 * 7",
        "What is the square root of 144?",
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\n📝 Test {i}: {question}")
        try:
            answer = agent(question, task_id=f"test_{i}")
            print(f"✅ Answer: {answer}")
        except Exception as e:
            print(f"❌ Error: {e}")

    print("\n🎯 LangGraph Agent Test Complete!")

if __name__ == "__main__":
    test_agent()
