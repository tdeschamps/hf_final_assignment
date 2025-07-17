#!/usr/bin/env python3
"""
Test the GAIA Agent with real GAIA questions
"""
import requests
import os
from gaia_agent import create_gaia_agent

def test_gaia_challenge():
    """Test the agent with real GAIA questions"""
    print("🚀 Testing GAIA Agent with real GAIA questions...")

    # Create agent
    agent = create_gaia_agent()

    # GAIA API endpoints
    API_URL = "https://agents-course-unit4-scoring.hf.space"

    try:
        # Fetch a few questions
        print(f"📥 Fetching questions from {API_URL}/questions")
        response = requests.get(f"{API_URL}/questions", timeout=15)
        response.raise_for_status()
        questions_data = response.json()

        if not questions_data:
            print("❌ No questions found!")
            return

        print(f"✅ Fetched {len(questions_data)} questions")

        # Test on first 3 questions
        test_questions = questions_data[:3]

        results = []
        for i, question_data in enumerate(test_questions, 1):
            task_id = question_data.get("task_id")
            question = question_data.get("question", "")

            print(f"\n{'='*50}")
            print(f"🧪 Test {i}/3")
            print(f"Task ID: {task_id}")
            print(f"Question: {question[:200]}{'...' if len(question) > 200 else ''}")
            print(f"{'='*50}")

            try:
                # Run agent
                answer = agent(question, task_id)
                print(f"🤖 Agent Answer: {answer}")

                results.append({
                    "task_id": task_id,
                    "question": question,
                    "answer": answer,
                    "success": True
                })

            except Exception as e:
                print(f"❌ Error: {e}")
                results.append({
                    "task_id": task_id,
                    "question": question,
                    "answer": f"ERROR: {e}",
                    "success": False
                })

        # Summary
        print(f"\n{'='*60}")
        print("📊 GAIA Challenge Test Summary")
        print(f"{'='*60}")

        successful = sum(1 for r in results if r["success"])
        print(f"✅ Successful: {successful}/{len(results)}")
        print(f"❌ Failed: {len(results) - successful}/{len(results)}")

        if successful > 0:
            print("\n🎯 The agent is working! Ready for GAIA challenge!")
        else:
            print("\n⚠️ Agent needs API keys to function properly.")
            print("Add OPENAI_API_KEY or ANTHROPIC_API_KEY to .env file")

    except requests.RequestException as e:
        print(f"❌ Failed to fetch questions: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    test_gaia_challenge()
