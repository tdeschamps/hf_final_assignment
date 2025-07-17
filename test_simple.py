#!/usr/bin/env python3
"""
Test script to verify GAIA agent functionality
"""

try:
    print("Testing GAIA agent import...")
    from gaia_agent import create_gaia_agent, ComprehensiveGAIAAgent
    print("✅ Import successful")

    print("Creating agent...")
    agent = create_gaia_agent()
    print(f"✅ Agent created successfully: {type(agent)}")

    print("Testing basic functionality...")
    answer = agent.answer_question("What is 2 + 2?")
    print(f"✅ Test answer: {answer}")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
