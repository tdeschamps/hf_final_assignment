#!/usr/bin/env python3
"""
Test script for the new multi-agent GAIA implementation
"""

import os
import sys

def test_import():
    """Test that we can import the multi-agent implementation"""
    try:
        from gaia_agent import GAIAAgent, MasterOrchestrator
        print("✅ Successfully imported GAIAAgent and MasterOrchestrator")
        return True
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

def test_initialization():
    """Test that we can initialize the agent"""
    try:
        from gaia_agent import GAIAAgent
        agent = GAIAAgent()
        print("✅ Successfully initialized GAIAAgent")
        return True
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return False

def test_question_processing():
    """Test basic question processing"""
    try:
        from gaia_agent import GAIAAgent
        agent = GAIAAgent()
        
        # Simple test question
        result = agent.process_question("What is 2 + 2?")
        print(f"✅ Question processing successful")
        print(f"Answer: {result.get('answer', 'No answer')}")
        print(f"Confidence: {result.get('confidence', 0.0):.2f}")
        return True
    except Exception as e:
        print(f"❌ Question processing failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Testing Multi-Agent GAIA Implementation")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_import),
        ("Initialization Test", test_initialization),
        ("Question Processing Test", test_question_processing)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}:")
        if test_func():
            passed += 1
        
    print("\n" + "=" * 50)
    print(f"🎯 Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Multi-agent implementation is working.")
    else:
        print("⚠️  Some tests failed. Check the errors above.")

if __name__ == "__main__":
    main()
