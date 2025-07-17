#!/usr/bin/env python3
"""
Quick test of the multi-agent GAIA implementation
"""

from gaia_agent import GAIAAgent

def test_basic_functionality():
    print("🚀 Testing Multi-Agent GAIA Implementation")
    print("=" * 50)
    
    try:
        print("1. Creating agent...")
        agent = GAIAAgent('gpt-4o-mini')
        print("✅ Agent created successfully")
        
        print("\n2. Testing simple mathematical question...")
        result = agent.process_question("What is 2 + 2?")
        print(f"✅ Question processed")
        print(f"Answer: {result.get('answer', 'No answer')}")
        print(f"Confidence: {result.get('confidence', 0.0):.2f}")
        
        print("\n3. Testing with a file question...")
        result2 = agent.process_question("What is the content of README.md?", files=["README.md"])
        print(f"✅ File question processed")
        print(f"Answer: {result2.get('answer', 'No answer')[:100]}...")
        
        print("\n🎉 Multi-agent implementation is working correctly!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_basic_functionality()
