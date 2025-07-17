#!/usr/bin/env python3
"""
Enhanced test script for the comprehensive GAIA agent
"""
import os
import sys
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sys.path.append('.')

def test_agent():
    """Test the agent with enhanced capabilities"""
    logger.info("🧪 Testing Enhanced GAIA Agent...")

    # Try to create comprehensive agent
    try:
        from gaia_agent import create_gaia_agent, ComprehensiveGAIAAgent
        agent = create_gaia_agent("openai")
        logger.info("✅ Comprehensive agent created successfully")
    except Exception as e:
        logger.warning(f"Comprehensive agent failed: {e}")
        try:
            from gaia_agent import GAIAAgent
            agent = GAIAAgent()
            logger.info("✅ Basic agent created as fallback")
        except Exception as e2:
            logger.error(f"All agents failed: {e2}")
            return False

    # Enhanced test questions
    test_questions = [
        "What is 2 + 2?",
        "What is the capital of France?",
        "Calculate 15 * 7",
        "What is the square root of 144?",
        "How many days are in a week?",
        "What year was Python first released?"
    ]

    results = []
    successful = 0

    for i, question in enumerate(test_questions, 1):
        logger.info(f"\n📝 Question {i}: {question}")

        try:
            # Use appropriate method based on agent type
            if hasattr(agent, 'answer_question'):
                answer = agent.answer_question(question)
            else:
                answer = agent(question)

            logger.info(f"✅ Answer: {answer}")
            results.append({"question": question, "answer": answer, "success": True})
            successful += 1

        except Exception as e:
            error_msg = f"Error: {e}"
            logger.error(f"❌ {error_msg}")
            results.append({"question": question, "answer": error_msg, "success": False})

    # Summary
    logger.info(f"\n📊 Test Summary: {successful}/{len(test_questions)} questions answered successfully")

    if successful >= len(test_questions) * 0.6:  # 60% success rate
        logger.info("🎉 Agent is working well!")
        return True
    else:
        logger.warning("⚠️ Agent needs improvement")
        return False

if __name__ == "__main__":
    success = test_agent()
    sys.exit(0 if success else 1)
        print(f"\n📝 Test {i}: {question}")
        try:
            answer = agent(question, task_id=f"test_{i}")
            print(f"✅ Answer: {answer}")
        except Exception as e:
            print(f"❌ Error: {e}")

    print("\n🎯 LangGraph Agent Test Complete!")

if __name__ == "__main__":
    test_agent()
