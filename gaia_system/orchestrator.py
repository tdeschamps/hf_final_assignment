"""
GAIA System Orchestrator - Enhanced with direct answer capability
Uses modular agents with LLM-first approach and immediate answers for simple questions
"""

import os
import time
import logging
from typing import Dict, List, Any, Optional
from concurrent.futures import ThreadPoolExecutor

from .core.models import AgentRequest, AgentResponse
from .agents.direct_answer_agent import DirectAnswerAgent
from .agents import (
    MathematicalReasoningAgent,
    ValidationAgent,
    WebResearchAgent,
    FileProcessingAgent,
    VideoAnalysisAgent,
    AudioAnalysisAgent,
    ImageAnalysisAgent
)

# LangChain imports for LLM
try:
    from langchain_openai import ChatOpenAI
    from langchain.schema import HumanMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

logger = logging.getLogger(__name__)


class GAIAOrchestrator:
    """Clean GAIA Orchestrator using modular agents"""

    def __init__(self, model_name: str = "gpt-4-turbo-preview"):
        self.model_name = model_name

        # Initialize modular agents
        self.agents = {
            "direct_answer": DirectAnswerAgent(),
            "math": MathematicalReasoningAgent(),
            "validation": ValidationAgent(),
            "web_research": WebResearchAgent(),
            "file_processing": FileProcessingAgent(),
            "video_analysis": VideoAnalysisAgent(),
            "audio_analysis": AudioAnalysisAgent(),
            "image_analysis": ImageAnalysisAgent()
        }

        # Initialize LLM for final synthesis
        if LANGCHAIN_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            self.llm = ChatOpenAI(
                model=model_name,
                temperature=0.1,
                api_key=os.getenv("OPENAI_API_KEY")
            )
        else:
            self.llm = None
            logger.warning("LLM not available for final synthesis")

        self.executor = ThreadPoolExecutor(max_workers=4)
        logger.info(f"GAIA Orchestrator initialized with {len(self.agents)} agents")

    def process_question(
        self,
        question: str,
        files: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        video_urls: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Main entry point for processing GAIA questions"""

        start_time = time.time()

        try:
            # Step 0: Try direct LLM answer for simple questions (if no file attachments)
            if not files and not images and not video_urls:
                direct_answer = self.agents["direct_answer"].try_direct_llm_answer(question)
                if direct_answer:
                    execution_time = time.time() - start_time
                    logger.info(f"Direct answer provided for simple question in {execution_time:.2f}s")
                    return {
                        "answer": direct_answer["answer"],
                        "confidence": direct_answer["confidence"],
                        "reasoning": f"Direct LLM answer (simple question): {direct_answer.get('reasoning', 'Question assessed as straightforward')}",
                        "agent_responses": {"direct_answer": direct_answer},
                        "execution_time": execution_time
                    }

            # Step 1: Analyze what agents are needed
            required_agents = self._analyze_requirements(question, files, images, video_urls)
            logger.info(f"Question analysis complete. Required agents: {list(required_agents.keys())}")

            # Step 2: Execute relevant agents
            agent_responses = self._execute_agents(question, required_agents)
            logger.info(f"Agent execution complete. {len(agent_responses)} responses received")

            # Step 3: Synthesize final answer
            final_answer = self._synthesize_answer(question, agent_responses)

            # Step 4: Calculate confidence and create response
            confidence = self._calculate_confidence(agent_responses)

            execution_time = time.time() - start_time

            return {
                "answer": final_answer,
                "confidence": confidence,
                "reasoning": f"Multi-agent processing completed in {execution_time:.2f}s",
                "agent_responses": {k: self._serialize_response(v) for k, v in agent_responses.items()},
                "execution_time": execution_time
            }

        except Exception as e:
            logger.error(f"Orchestrator error: {e}")
            return {
                "answer": f"Error processing question: {str(e)}",
                "confidence": 0.0,
                "reasoning": f"Processing failed: {str(e)}",
                "agent_responses": {},
                "execution_time": time.time() - start_time
            }

    def _analyze_requirements(
        self,
        question: str,
        files: Optional[List[str]],
        images: Optional[List[str]],
        video_urls: Optional[List[str]]
    ) -> Dict[str, Dict[str, Any]]:
        """Analyze question to determine which agents are needed"""

        required_agents = {}
        question_lower = question.lower()

        # Check for mathematical requirements
        math_indicators = ["calculate", "compute", "sum", "average", "percentage", "ratio", "math", "formula"]
        has_math_operators = any(op in question for op in ["+", "-", "*", "/", "×", "÷", "%"])

        if any(indicator in question_lower for indicator in math_indicators) or has_math_operators:
            required_agents["math"] = {"question": question}

        # Check for web search requirements
        web_indicators = ["search", "find", "look up", "latest", "current", "recent", "news", "who is", "what is"]
        if any(indicator in question_lower for indicator in web_indicators):
            required_agents["web_research"] = {"question": question}

        # Process files
        if files:
            for file_path in files:
                if file_path.endswith(('.mp3', '.wav', '.m4a', '.ogg', '.flac')):
                    required_agents["audio_analysis"] = {
                        "question": question,
                        "input_data": {"audio_path": file_path}
                    }
                else:
                    required_agents["file_processing"] = {
                        "question": question,
                        "input_data": {"file_path": file_path}
                    }

        # Process images
        if images:
            for image_path in images:
                required_agents["image_analysis"] = {
                    "question": question,
                    "input_data": {"image_path": image_path}
                }

        # Process video URLs
        if video_urls:
            for video_url in video_urls:
                required_agents["video_analysis"] = {
                    "question": question,
                    "input_data": {"video_url": video_url}
                }

        # Always add validation as final step
        required_agents["validation"] = {"question": question}

        return required_agents

    def _execute_agents(self, question: str, required_agents: Dict[str, Dict[str, Any]]) -> Dict[str, AgentResponse]:
        """Execute the required agents"""

        responses = {}
        futures = {}

        # Submit all agent tasks
        for agent_name, agent_config in required_agents.items():
            if agent_name not in self.agents:
                logger.warning(f"Unknown agent: {agent_name}")
                continue

            # Create agent request
            request = AgentRequest(
                question=agent_config.get("question", question),
                input_data=agent_config.get("input_data", {})
            )

            # Submit agent execution
            future = self.executor.submit(self.agents[agent_name].execute, request)
            futures[agent_name] = future

        # Collect responses
        for agent_name, future in futures.items():
            try:
                # Set timeout based on agent type
                timeout = 180 if agent_name in ["video_analysis", "audio_analysis"] else 60
                response = future.result(timeout=timeout)
                responses[agent_name] = response
                logger.info(f"{agent_name} completed with confidence {response.confidence}")

            except Exception as e:
                logger.error(f"Agent {agent_name} failed: {e}")
                responses[agent_name] = AgentResponse(
                    agent_type=agent_name,
                    content={"error": str(e)},
                    confidence=0.0
                )

        return responses

    def _synthesize_answer(self, question: str, responses: Dict[str, AgentResponse]) -> str:
        """Synthesize final answer from agent responses"""

        # Filter successful responses
        successful_responses = {
            k: v for k, v in responses.items()
            if v.confidence > 0.0 and "error" not in v.content
        }

        if not successful_responses:
            return "Unable to generate answer due to agent failures"

        # Use LLM synthesis if available
        if self.llm:
            return self._llm_synthesis(question, successful_responses)
        else:
            return self._simple_synthesis(question, successful_responses)

    def _llm_synthesis(self, question: str, responses: Dict[str, AgentResponse]) -> str:
        """Use LLM to synthesize final answer"""

        # Prepare context from agent responses
        context_parts = []

        for agent_name, response in responses.items():
            context_parts.append(f"=== {agent_name.upper()} AGENT ===")
            context_parts.append(f"Confidence: {response.confidence:.2f}")

            # Extract key content
            content = response.content
            if "answer" in content:
                context_parts.append(f"Answer: {content['answer']}")
            if "analysis" in content:
                context_parts.append(f"Analysis: {content['analysis'][:200]}...")
            if "solution" in content:
                context_parts.append(f"Solution: {content['solution'][:200]}...")

            context_parts.append("")

        context_text = "\n".join(context_parts)

        prompt = f"""
Question: {question}

Agent Analysis Results:
{context_text}

Based on the agent findings above, provide a precise, direct answer to the question.
Focus on extracting the most relevant information and presenting it clearly.
If multiple agents provide conflicting information, prioritize higher confidence responses.
Provide ONLY the answer - no explanations, reasoning, or meta-commentary.
"""

        try:
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            answer = response.content.strip()

            # Clean up common LLM prefixes
            prefixes = ["The answer is:", "Answer:", "Based on the analysis:", "According to"]
            for prefix in prefixes:
                if answer.lower().startswith(prefix.lower()):
                    answer = answer[len(prefix):].strip()

            return answer

        except Exception as e:
            logger.error(f"LLM synthesis failed: {e}")
            return self._simple_synthesis(question, responses)

    def _simple_synthesis(self, question: str, responses: Dict[str, AgentResponse]) -> str:
        """Simple rule-based synthesis fallback"""

        # Sort by confidence
        sorted_responses = sorted(responses.items(), key=lambda x: x[1].confidence, reverse=True)

        # Extract answer from highest confidence agent
        for agent_name, response in sorted_responses:
            content = response.content

            # Look for direct answers
            if "answer" in content and content["answer"]:
                return str(content["answer"])

            # Look for solutions (math agent)
            if "solution" in content and content["solution"]:
                return str(content["solution"])

            # Look for analysis results
            if "analysis" in content and content["analysis"]:
                analysis = str(content["analysis"])
                # Try to extract a short answer
                if len(analysis) < 200:
                    return analysis

        return "Unable to determine answer from available information"

    def _calculate_confidence(self, responses: Dict[str, AgentResponse]) -> float:
        """Calculate overall confidence score"""

        if not responses:
            return 0.0

        # Weight different agents
        weights = {
            "math": 0.3,
            "web_research": 0.25,
            "file_processing": 0.2,
            "audio_analysis": 0.25,
            "video_analysis": 0.25,
            "image_analysis": 0.15,
            "validation": 0.1
        }

        weighted_confidence = 0.0
        total_weight = 0.0

        for agent_name, response in responses.items():
            weight = weights.get(agent_name, 0.1)
            if response.confidence > 0.0:
                weighted_confidence += response.confidence * weight
            total_weight += weight

        return min(weighted_confidence / max(total_weight, 1.0), 1.0)

    def _serialize_response(self, response: AgentResponse) -> Dict[str, Any]:
        """Serialize agent response for JSON output"""
        return {
            "agent_type": response.agent_type,
            "confidence": response.confidence,
            "content": response.content
        }
