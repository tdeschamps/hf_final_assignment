"""
Base Agent - Clean LLM-first implementation
No fallback complexity, simple and focused
"""

import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Any

from .models import AgentRequest, AgentResponse

logger = logging.getLogger(__name__)

# Simple LangChain check - no fallback complexity
try:
    from langchain_openai import ChatOpenAI
    from langchain.schema import HumanMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False


class BaseAgent(ABC):
    """Clean base class for all agents - LLM-first approach"""

    def __init__(self, agent_type: str, llm_client=None, description: str = ""):
        self.agent_type = agent_type
        self.description = description
        self.llm = llm_client or self._create_llm_client()
        logger.info(f"Initialized {agent_type} agent")

    def _create_llm_client(self):
        """Create LLM client - simple, no fallbacks"""
        if not LANGCHAIN_AVAILABLE:
            logger.warning(f"{self.agent_type}: LangChain not available")
            return None

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning(f"{self.agent_type}: OpenAI API key not found")
            return None

        try:
            model_name = os.getenv("GAIA_MODEL", "gpt-4o")
            return ChatOpenAI(
                model=model_name,
                temperature=0.1,
                api_key=api_key
            )
        except Exception as e:
            logger.error(f"{self.agent_type}: Failed to create LLM client: {e}")
            return None

    def _call_llm(self, prompt: str) -> str:
        """Simple LLM call with basic error handling"""
        if not self.llm:
            raise Exception("LLM not available")

        try:
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            return response.content.strip()
        except Exception as e:
            logger.error(f"{self.agent_type}: LLM call failed: {e}")
            raise Exception(f"LLM call failed: {e}")

    def try_direct_llm_answer(self, question: str) -> Dict[str, Any]:
        """
        Attempt to answer simple questions directly with LLM reasoning
        Returns structured response with confidence assessment
        """
        if not question or not question.strip():
            return {"can_answer_directly": False, "reason": "No question provided"}

        # First, assess if this is a simple question suitable for direct LLM answer
        assessment_prompt = f"""
Assess whether this question can be answered directly using your knowledge and reasoning capabilities,
without requiring external tools, file processing, or specialized analysis.

Question: "{question}"

Consider these factors:
1. Is this a factual question answerable from general knowledge?
2. Does it require mathematical computation you can handle?
3. Is it a reasoning/analysis question within your capabilities?
4. Does it NOT require: file uploads, image analysis, video processing, web searches, specialized calculations?

Simple questions suitable for direct answer:
- General knowledge: "What is the capital of France?"
- Basic math: "What is 15% of 200?"
- Definitions: "What is photosynthesis?"
- Historical facts: "When did World War II end?"
- Simple reasoning: "Why do seasons change?"
- Explanations: "How does a bicycle work?"

Complex questions requiring tools:
- "Analyze this video file"
- "What's the latest news about X?"
- "Solve this complex mathematical equation with steps"
- "Process this document"
- "What's in this image?"

Respond with:
- Can Answer Directly: [true/false]
- Confidence: [0.0-1.0 how confident you are this is answerable directly]
- Reasoning: [brief explanation of your assessment]
- Question Type: [factual/mathematical/definitional/reasoning/complex]
"""

        try:
            assessment_response = self._call_llm(assessment_prompt)

            # Parse assessment
            can_answer = "can answer directly: true" in assessment_response.lower()

            # Extract confidence
            confidence = 0.5  # default
            if "confidence:" in assessment_response.lower():
                try:
                    conf_line = [line for line in assessment_response.split('\n') if 'confidence:' in line.lower()][0]
                    confidence = float(conf_line.split(':')[1].strip())
                except Exception:
                    pass

            if can_answer and confidence >= 0.7:
                # Proceed with direct answer
                direct_answer = self._generate_direct_llm_answer(question)
                return {
                    "can_answer_directly": True,
                    "confidence": confidence,
                    "assessment": assessment_response,
                    "answer": direct_answer["answer"],
                    "reasoning": direct_answer["reasoning"],
                    "sources": direct_answer["sources"],
                    "limitations": direct_answer["limitations"]
                }
            else:
                return {
                    "can_answer_directly": False,
                    "confidence": confidence,
                    "assessment": assessment_response,
                    "reason": "Question requires specialized processing or external tools"
                }

        except Exception as e:
            logger.error(f"Direct LLM assessment failed: {e}")
            return {
                "can_answer_directly": False,
                "reason": f"Assessment failed: {e}"
            }

    def _generate_direct_llm_answer(self, question: str) -> Dict[str, Any]:
        """Generate comprehensive direct answer using LLM reasoning"""

        answer_prompt = f"""
You are an expert AI assistant tasked with providing comprehensive, accurate answers using your knowledge and reasoning capabilities.

Question: "{question}"

Instructions:
1. ANALYZE the question thoroughly to understand what is being asked
2. REASON through your approach step-by-step
3. PROVIDE a clear, comprehensive answer using your knowledge
4. EXPLAIN your reasoning process
5. IDENTIFY any limitations or uncertainties in your response
6. CITE the type of knowledge used (general knowledge, logical reasoning, etc.)

Response Format:
- Answer: [Your comprehensive answer to the question]
- Reasoning Process: [Explain how you approached and solved this question]
- Knowledge Sources: [What types of knowledge/reasoning you used]
- Confidence Level: [How confident you are in this answer: High/Medium/Low]
- Limitations: [Any important caveats, uncertainties, or scope limitations]
- Follow-up Considerations: [Related aspects the user might want to explore]

Quality Standards:
✓ Be accurate and factual
✓ Explain your reasoning clearly
✓ Acknowledge uncertainties honestly
✓ Provide comprehensive coverage
✓ Use clear, accessible language
✓ Structure information logically

Begin your analysis and provide a thorough response:
"""

        try:
            full_response = self._call_llm(answer_prompt)

            # Parse the structured response
            answer = self._extract_section(full_response, "Answer:")
            reasoning = self._extract_section(full_response, "Reasoning Process:")
            knowledge_sources = self._extract_section(full_response, "Knowledge Sources:")
            confidence_text = self._extract_section(full_response, "Confidence Level:")
            limitations = self._extract_section(full_response, "Limitations:")

            # Convert confidence to numeric
            confidence_numeric = 0.8  # default
            if confidence_text:
                if "high" in confidence_text.lower():
                    confidence_numeric = 0.9
                elif "medium" in confidence_text.lower():
                    confidence_numeric = 0.7
                elif "low" in confidence_text.lower():
                    confidence_numeric = 0.5

            return {
                "answer": answer or full_response,
                "reasoning": reasoning or "Direct LLM reasoning and knowledge application",
                "sources": [knowledge_sources or "LLM knowledge base and reasoning"],
                "limitations": [limitations] if limitations else ["Answer based on training data; may not reflect latest information"],
                "confidence": confidence_numeric,
                "full_response": full_response
            }

        except Exception as e:
            logger.error(f"Direct answer generation failed: {e}")
            return {
                "answer": "Unable to generate direct answer",
                "reasoning": f"Direct answer failed: {e}",
                "sources": [],
                "limitations": ["Direct LLM answer generation failed"],
                "confidence": 0.0
            }

    def _extract_section(self, text: str, section_header: str) -> str:
        """Extract content from a specific section in formatted response"""
        lines = text.split('\n')
        section_content = []
        in_section = False

        for line in lines:
            if line.strip().startswith(section_header):
                in_section = True
                # Get content after the header
                header_content = line.split(section_header, 1)
                if len(header_content) > 1 and header_content[1].strip():
                    section_content.append(header_content[1].strip())
                continue

            if in_section:
                # Stop if we hit another section header (starts with capital letter and ends with colon)
                if line.strip() and ':' in line and line.strip().split(':')[0].strip() and line.strip().split(':')[0].strip()[0].isupper():
                    break
                if line.strip():
                    section_content.append(line.strip())

        return ' '.join(section_content).strip() if section_content else ""

    def _create_response(self, agent_type: str, content: Dict[str, Any], confidence: float,
                        reasoning: str = "", sources: List[str] = None) -> AgentResponse:
        """Helper to create standardized responses with enhanced flexibility"""
        return AgentResponse(
            agent_type=agent_type,
            content=content,
            confidence=confidence,
            reasoning=reasoning,
            sources=sources or []
        )

    @abstractmethod
    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute agent task - implemented by subclasses"""
        pass
