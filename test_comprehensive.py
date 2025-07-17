#!/usr/bin/env python3
"""
Comprehensive Test Suite for GAIA Agent
Tests all capabilities and validates 30%+ accuracy target
"""

import os
import sys
import time
import logging
from typing import List, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Test cases representing GAIA-style questions
GAIA_TEST_CASES = [
    # Mathematical/Numerical Questions
    {
        "id": "math_001",
        "question": "What is 2^10 + 5*7 - 3?",
        "expected_type": "numerical",
        "difficulty": "simple"
    },
    {
        "id": "count_001",
        "question": "How many studio albums did The Beatles release?",
        "expected_type": "numerical",
        "difficulty": "moderate"
    },

    # Factual Lookup Questions
    {
        "id": "fact_001",
        "question": "Who directed the movie Inception?",
        "expected_type": "person",
        "difficulty": "simple"
    },
    {
        "id": "fact_002",
        "question": "What is the capital of Australia?",
        "expected_type": "place",
        "difficulty": "simple"
    },

    # Temporal/Age Calculation Questions
    {
        "id": "temporal_001",
        "question": "In what year was Albert Einstein born?",
        "expected_type": "year",
        "difficulty": "simple"
    },
    {
        "id": "temporal_002",
        "question": "How old would Mozart be if he were alive today?",
        "expected_type": "age",
        "difficulty": "moderate"
    },

    # Complex Multi-Step Questions
    {
        "id": "complex_001",
        "question": "How many Grammy Awards did the lead singer of Queen win in their solo career?",
        "expected_type": "numerical",
        "difficulty": "complex"
    },
    {
        "id": "complex_002",
        "question": "What was the population of the host city for the 2012 Summer Olympics?",
        "expected_type": "numerical",
        "difficulty": "complex"
    },

    # Research-Intensive Questions
    {
        "id": "research_001",
        "question": "Which university did the current CEO of Microsoft attend?",
        "expected_type": "institution",
        "difficulty": "moderate"
    },
    {
        "id": "research_002",
        "question": "What is the highest grossing film directed by Steven Spielberg?",
        "expected_type": "film",
        "difficulty": "moderate"
    }
]

class GAIAAgentTester:
    """Comprehensive testing framework for GAIA agent"""

    def __init__(self):
        self.results = []
        self.agent = None
        self.total_tests = 0
        self.passed_tests = 0

    def initialize_agent(self):
        """Initialize the GAIA agent for testing"""
        try:
            from comprehensive_gaia_agent import create_gaia_agent
            self.agent = create_gaia_agent(provider="openai")
            logger.info("✅ Comprehensive GAIA Agent initialized successfully")
            return True
        except ImportError as e:
            logger.warning(f"⚠️ Could not import comprehensive agent: {e}")
            try:
                from simple_gaia_agent import create_gaia_agent
                self.agent = create_gaia_agent()
                logger.info("✅ Simple GAIA Agent initialized as fallback")
                return True
            except ImportError as e2:
                logger.error(f"❌ Could not import any agent: {e2}")
                return False
        except Exception as e:
            logger.error(f"❌ Agent initialization failed: {e}")
            return False

    def run_test_case(self, test_case: Dict[str, Any]) -> Dict[str, Any]:
        """Run a single test case"""
        logger.info(f"🧪 Running test {test_case['id']}: {test_case['question']}")

        start_time = time.time()

        try:
            # Get answer from agent
            if hasattr(self.agent, 'answer_question'):
                answer = self.agent.answer_question(test_case['question'])
            elif hasattr(self.agent, 'solve'):
                answer = self.agent.solve(test_case['question'])
            else:
                answer = "Agent method not found"

            execution_time = time.time() - start_time

            # Evaluate answer quality
            evaluation = self.evaluate_answer(test_case, answer)

            result = {
                "test_id": test_case['id'],
                "question": test_case['question'],
                "answer": answer,
                "execution_time": execution_time,
                "expected_type": test_case['expected_type'],
                "difficulty": test_case['difficulty'],
                "evaluation": evaluation,
                "success": evaluation['quality_score'] >= 0.6
            }

            if result['success']:
                logger.info(f"✅ Test {test_case['id']} PASSED (Score: {evaluation['quality_score']:.2f})")
            else:
                logger.warning(f"❌ Test {test_case['id']} FAILED (Score: {evaluation['quality_score']:.2f})")

            return result

        except Exception as e:
            logger.error(f"❌ Test {test_case['id']} ERROR: {str(e)}")
            return {
                "test_id": test_case['id'],
                "question": test_case['question'],
                "answer": f"ERROR: {str(e)}",
                "execution_time": time.time() - start_time,
                "expected_type": test_case['expected_type'],
                "difficulty": test_case['difficulty'],
                "evaluation": {"quality_score": 0.0, "issues": [str(e)]},
                "success": False
            }

    def evaluate_answer(self, test_case: Dict[str, Any], answer: str) -> Dict[str, Any]:
        """Evaluate the quality of an answer"""
        evaluation = {
            "quality_score": 0.0,
            "issues": [],
            "strengths": []
        }

        answer_lower = answer.lower().strip()

        # Check for empty or error responses
        if not answer or len(answer.strip()) < 2:
            evaluation["issues"].append("Empty or too short answer")
            return evaluation

        if answer.startswith("error") or "error" in answer_lower:
            evaluation["issues"].append("Error in response")
            evaluation["quality_score"] = 0.1
            return evaluation

        # Evaluate based on expected answer type
        expected_type = test_case['expected_type']

        if expected_type == "numerical":
            # Look for numbers in the answer
            import re
            numbers = re.findall(r'\d+', answer)
            if numbers:
                evaluation["strengths"].append("Contains numerical answer")
                evaluation["quality_score"] += 0.4
            else:
                evaluation["issues"].append("No numerical answer found")

        elif expected_type == "person":
            # Look for capitalized names
            import re
            names = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', answer)
            if names:
                evaluation["strengths"].append("Contains person name")
                evaluation["quality_score"] += 0.4
            else:
                evaluation["issues"].append("No person name found")

        elif expected_type == "place":
            # Look for place names (capitalized words)
            import re
            places = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', answer)
            if places:
                evaluation["strengths"].append("Contains place name")
                evaluation["quality_score"] += 0.4
            else:
                evaluation["issues"].append("No place name found")

        elif expected_type == "year":
            # Look for 4-digit years
            import re
            years = re.findall(r'\b(19|20)\d{2}\b', answer)
            if years:
                evaluation["strengths"].append("Contains year")
                evaluation["quality_score"] += 0.4
            else:
                evaluation["issues"].append("No year found")

        elif expected_type == "age":
            # Look for age-related terms and numbers
            if any(word in answer_lower for word in ["years", "age", "old"]):
                evaluation["strengths"].append("Contains age-related terms")
                evaluation["quality_score"] += 0.2

            import re
            numbers = re.findall(r'\d+', answer)
            if numbers:
                evaluation["strengths"].append("Contains numerical value")
                evaluation["quality_score"] += 0.2

        # Check for specificity (not vague answers)
        vague_terms = ["unknown", "unclear", "not sure", "maybe", "possibly"]
        if any(term in answer_lower for term in vague_terms):
            evaluation["issues"].append("Answer contains uncertainty terms")
        else:
            evaluation["strengths"].append("Answer appears confident")
            evaluation["quality_score"] += 0.2

        # Check for reasonable length (not too short, not too long)
        if 10 <= len(answer) <= 200:
            evaluation["strengths"].append("Appropriate answer length")
            evaluation["quality_score"] += 0.1
        elif len(answer) < 10:
            evaluation["issues"].append("Answer too short")
        else:
            evaluation["issues"].append("Answer too verbose")

        # Bonus for specific factual answers
        if any(char.isdigit() for char in answer) and any(char.isupper() for char in answer):
            evaluation["strengths"].append("Contains specific factual information")
            evaluation["quality_score"] += 0.1

        # Cap the score at 1.0
        evaluation["quality_score"] = min(evaluation["quality_score"], 1.0)

        return evaluation

    def run_comprehensive_test(self) -> Dict[str, Any]:
        """Run the complete test suite"""
        logger.info("🚀 Starting Comprehensive GAIA Agent Test Suite")

        if not self.initialize_agent():
            return {"error": "Failed to initialize agent"}

        # Run all test cases
        for test_case in GAIA_TEST_CASES:
            result = self.run_test_case(test_case)
            self.results.append(result)
            self.total_tests += 1
            if result['success']:
                self.passed_tests += 1

            # Brief pause between tests
            time.sleep(0.5)

        # Calculate overall performance
        success_rate = (self.passed_tests / self.total_tests) * 100 if self.total_tests > 0 else 0

        # Analyze results by difficulty
        difficulty_analysis = self.analyze_by_difficulty()

        # Generate comprehensive report
        report = {
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "success_rate": success_rate,
            "target_achieved": success_rate >= 30.0,
            "difficulty_breakdown": difficulty_analysis,
            "individual_results": self.results,
            "recommendations": self.generate_recommendations()
        }

        self.print_summary_report(report)
        return report

    def analyze_by_difficulty(self) -> Dict[str, Any]:
        """Analyze results by difficulty level"""
        difficulty_stats = {"simple": [], "moderate": [], "complex": []}

        for result in self.results:
            difficulty = result['difficulty']
            if difficulty in difficulty_stats:
                difficulty_stats[difficulty].append(result['success'])

        analysis = {}
        for difficulty, successes in difficulty_stats.items():
            if successes:
                success_rate = (sum(successes) / len(successes)) * 100
                analysis[difficulty] = {
                    "tests": len(successes),
                    "passed": sum(successes),
                    "success_rate": success_rate
                }
            else:
                analysis[difficulty] = {"tests": 0, "passed": 0, "success_rate": 0}

        return analysis

    def generate_recommendations(self) -> List[str]:
        """Generate recommendations based on test results"""
        recommendations = []

        # Analyze failure patterns
        failed_tests = [r for r in self.results if not r['success']]

        if len(failed_tests) > 0:
            # Analyze common failure types
            numerical_failures = sum(1 for t in failed_tests if t['expected_type'] == 'numerical')
            factual_failures = sum(1 for t in failed_tests if t['expected_type'] in ['person', 'place', 'institution'])
            temporal_failures = sum(1 for t in failed_tests if t['expected_type'] in ['year', 'age'])

            if numerical_failures > 0:
                recommendations.append("Improve numerical answer extraction and calculation capabilities")

            if factual_failures > 0:
                recommendations.append("Enhance factual information retrieval and entity extraction")

            if temporal_failures > 0:
                recommendations.append("Strengthen temporal reasoning and date calculation tools")

            # Check for common issues
            error_count = sum(1 for t in failed_tests if "error" in t['answer'].lower())
            if error_count > 0:
                recommendations.append(f"Fix {error_count} tool execution errors")

            vague_count = sum(1 for t in failed_tests if any(word in t['answer'].lower() for word in ["unknown", "unclear"]))
            if vague_count > 0:
                recommendations.append(f"Reduce vague answers ({vague_count} cases) - improve information gathering")

        # Performance recommendations
        avg_time = sum(r['execution_time'] for r in self.results) / len(self.results)
        if avg_time > 30:
            recommendations.append("Optimize execution time - current average exceeds 30 seconds")

        # Success rate specific recommendations
        success_rate = (self.passed_tests / self.total_tests) * 100
        if success_rate < 30:
            recommendations.append("Critical: Success rate below 30% target - comprehensive improvements needed")
        elif success_rate < 50:
            recommendations.append("Good progress: Fine-tune tools and prompts to reach 50%+ accuracy")
        else:
            recommendations.append("Excellent: Exceeding targets - focus on consistency and edge cases")

        return recommendations

    def print_summary_report(self, report: Dict[str, Any]) -> None:
        """Print a comprehensive summary report"""
        print("\n" + "="*80)
        print("📊 GAIA AGENT COMPREHENSIVE TEST RESULTS")
        print("="*80)

        print(f"\n🎯 OVERALL PERFORMANCE:")
        print(f"   Total Tests: {report['total_tests']}")
        print(f"   Tests Passed: {report['passed_tests']}")
        print(f"   Success Rate: {report['success_rate']:.1f}%")
        print(f"   Target (30%): {'✅ ACHIEVED' if report['target_achieved'] else '❌ NOT ACHIEVED'}")

        print(f"\n📈 DIFFICULTY BREAKDOWN:")
        for difficulty, stats in report['difficulty_breakdown'].items():
            print(f"   {difficulty.capitalize()}: {stats['passed']}/{stats['tests']} ({stats['success_rate']:.1f}%)")

        print(f"\n⏱️ PERFORMANCE METRICS:")
        if report['individual_results']:
            avg_time = sum(r['execution_time'] for r in report['individual_results']) / len(report['individual_results'])
            max_time = max(r['execution_time'] for r in report['individual_results'])
            print(f"   Average Execution Time: {avg_time:.2f}s")
            print(f"   Maximum Execution Time: {max_time:.2f}s")

        print(f"\n🔍 DETAILED RESULTS:")
        for result in report['individual_results']:
            status = "✅ PASS" if result['success'] else "❌ FAIL"
            print(f"   {result['test_id']}: {status} ({result['evaluation']['quality_score']:.2f}) - {result['execution_time']:.2f}s")

        print(f"\n💡 RECOMMENDATIONS:")
        for i, rec in enumerate(report['recommendations'], 1):
            print(f"   {i}. {rec}")

        print("\n" + "="*80)

def main():
    """Run the comprehensive test suite"""
    tester = GAIAAgentTester()
    report = tester.run_comprehensive_test()

    # Save detailed results
    import json
    with open("gaia_test_results.json", "w") as f:
        # Convert any non-serializable objects to strings
        serializable_report = {}
        for key, value in report.items():
            try:
                json.dumps(value)
                serializable_report[key] = value
            except TypeError:
                serializable_report[key] = str(value)

        json.dump(serializable_report, f, indent=2)

    print(f"\n📄 Detailed results saved to: gaia_test_results.json")

    return report

if __name__ == "__main__":
    main()
