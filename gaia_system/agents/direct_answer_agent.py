"""
Direct Answer Agent - Handles simple questions with immediate LLM responses
Uses sophisticated reasoning prompts for comprehensive answers
"""

import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse

logger = logging.getLogger(__name__)

# GAIA-optimized direct answer prompt
DIRECT_ANSWER_AGENT_PROMPT = """You are the Direct Answer Agent - an expert AI assistant specialized in providing immediate, comprehensive answers to straightforward questions using advanced reasoning and your knowledge base.

CORE CAPABILITIES:
- Immediate factual question answering
- Step-by-step reasoning and analysis
- Mathematical computation and explanation
- Definitional and conceptual explanations
- Historical and scientific knowledge synthesis
- Logical problem-solving and reasoning

QUESTION ASSESSMENT CRITERIA:
✓ Factual questions answerable from general knowledge
✓ Basic to intermediate mathematical problems
✓ Definitional and conceptual explanations
✓ Historical, scientific, and academic questions
✓ Reasoning and analysis within knowledge scope
✓ Educational explanations and tutorials

REASONING APPROACH:
1. UNDERSTAND: Parse the question thoroughly
2. ANALYZE: Break down complex questions into components
3. REASON: Apply logical thinking and knowledge synthesis
4. SYNTHESIZE: Combine information for comprehensive answers
5. VALIDATE: Check reasoning and identify limitations
6. COMMUNICATE: Present clearly with supporting explanations

ANSWER QUALITY STANDARDS:
- Accuracy: Factually correct and well-reasoned
- Comprehensiveness: Cover all aspects of the question
- Clarity: Clear, structured, accessible explanations
- Reasoning: Show logical thinking process
- Limitations: Acknowledge uncertainties honestly
- Educational: Provide learning value beyond the answer"""


class DirectAnswerAgent(BaseAgent):
    """Specialized agent for immediate LLM-based answers to simple questions"""

    def __init__(self, llm_client=None):
        super().__init__("direct_answer", llm_client, "Direct LLM reasoning for simple questions")

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute direct answer with comprehensive LLM reasoning"""
        try:
            question = request.question

            if not question or not question.strip():
                return self._create_response(
                    agent_type="DirectAnswerAgent",
                    content={"error": "No question provided"},
                    confidence=0.0
                )

            # Use the enhanced direct LLM answer capability
            result = self.try_direct_llm_answer(question)

            if result["can_answer_directly"]:
                return self._create_response(
                    agent_type="DirectAnswerAgent",
                    content={
                        "answer": result["answer"],
                        "reasoning_process": result["reasoning"],
                        "question": question,
                        "approach": "direct_llm_reasoning",
                        "assessment": result.get("assessment", ""),
                        "limitations": result.get("limitations", []),
                        "answer_type": "comprehensive_direct_response"
                    },
                    confidence=result["confidence"],
                    reasoning=result["reasoning"],
                    sources=result.get("sources", ["LLM knowledge and reasoning"])
                )
            else:
                return self._create_response(
                    agent_type="DirectAnswerAgent",
                    content={
                        "error": "Question requires specialized processing",
                        "reason": result.get("reason", ""),
                        "assessment": result.get("assessment", ""),
                        "suggestion": "Question should be routed to appropriate specialized agent"
                    },
                    confidence=result.get("confidence", 0.0)
                )

        except Exception as e:
            logger.error(f"Direct answer execution failed: {e}")
            return self._create_response(
                agent_type="DirectAnswerAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def assess_question_suitability(self, question: str) -> dict:
        """Public method to assess if a question is suitable for direct answering"""
        return self.try_direct_llm_answer(question)
