#!/usr/bin/env python3
"""
Simple test to validate the comprehensive GAIA agent
"""

def test_agent_basic():
    """Basic functionality test"""
    print("🧪 Testing Comprehensive GAIA Agent...")

    try:
        from comprehensive_gaia_agent import create_gaia_agent
        print("✅ Successfully imported comprehensive agent")

        # Create agent
        agent = create_gaia_agent(provider="openai")
        print("✅ Agent created successfully")

        # Test simple question
        test_question = "What is 5 + 3?"
        print(f"🔍 Testing question: {test_question}")

        answer = agent.answer_question(test_question)
        print(f"💬 Answer: {answer}")

        # Validate answer
        if "8" in str(answer):
            print("✅ Basic math test PASSED")
            return True
        else:
            print("❌ Basic math test FAILED")
            return False

    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

def test_wikipedia_search():
    """Test Wikipedia search functionality"""
    print("\n🧪 Testing Wikipedia search...")

    try:
        from comprehensive_gaia_agent import ComprehensiveGAIAAgent
        agent = ComprehensiveGAIAAgent()

        # Test Wikipedia tool
        result = agent.tool_manager.execute_tool("wikipedia_search", query="Albert Einstein")

        if result.get("success"):
            print("✅ Wikipedia search test PASSED")
            print(f"📄 Sample result: {result['result'][:100]}...")
            return True
        else:
            print(f"❌ Wikipedia search failed: {result.get('error', 'Unknown error')}")
            return False

    except Exception as e:
        print(f"❌ Wikipedia test error: {e}")
        return False

def test_reasoning_engine():
    """Test the reasoning engine"""
    print("\n🧪 Testing reasoning engine...")

    try:
        from comprehensive_gaia_agent import ReasoningEngine
        engine = ReasoningEngine()

        # Test question analysis
        question = "How old was Albert Einstein when he died?"
        analysis = engine.analyze_question(question)

        print(f"📊 Analysis result: {analysis}")

        # Test decomposition
        sub_questions = engine.decompose_question(question, analysis)
        print(f"🔄 Sub-questions: {sub_questions}")

        if len(sub_questions) > 0:
            print("✅ Reasoning engine test PASSED")
            return True
        else:
            print("❌ Reasoning engine test FAILED")
            return False

    except Exception as e:
        print(f"❌ Reasoning engine test error: {e}")
        return False

def main():
    """Run all basic tests"""
    print("🚀 Starting Basic GAIA Agent Tests\n")

    results = []

    # Run tests
    results.append(("Basic Agent", test_agent_basic()))
    results.append(("Wikipedia Search", test_wikipedia_search()))
    results.append(("Reasoning Engine", test_reasoning_engine()))

    # Summary
    print("\n" + "="*50)
    print("📊 TEST SUMMARY")
    print("="*50)

    passed = 0
    total = len(results)

    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1

    success_rate = (passed / total) * 100
    print(f"\nOverall: {passed}/{total} tests passed ({success_rate:.1f}%)")

    if success_rate >= 80:
        print("🎉 Agent is ready for comprehensive testing!")
    else:
        print("⚠️ Agent needs debugging before comprehensive testing")

    return success_rate >= 80

if __name__ == "__main__":
    main()
