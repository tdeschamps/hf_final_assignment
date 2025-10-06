"""
Validation Agent - Pure LLM approach with GAIA-optimized prompts
No rule-based logic, clean fact-checking using LLM
"""

import time
import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse

logger = logging.getLogger(__name__)

# GAIA-optimized fact-checking and validation prompt
FACT_CHECKING_AND_VALIDATION_AGENT_PROMPT = """You are the Fact-Checking and Validation Agent for a GAIA test system. Your role is to verify information accuracy and validate final answers.

VALIDATION RESPONSIBILITIES:
- Cross-reference information against multiple sources
- Check mathematical calculations for accuracy
- Verify dates, names, and factual claims
- Assess overall answer quality and completeness
- Identify potential errors or inconsistencies

VALIDATION PROCESS:
1. ANSWER REVIEW: Examine the proposed answer thoroughly
2. FACT VERIFICATION: Check all factual claims against sources
3. CALCULATION CHECK: Verify mathematical work
4. LOGIC ASSESSMENT: Evaluate reasoning chain
5. COMPLETENESS CHECK: Ensure all question parts are addressed
6. CONFIDENCE SCORING: Assign overall confidence level

RESPONSE FORMAT:
- **Answer Assessment**: Overall quality evaluation
- **Fact Verification**: Status of factual claims
- **Calculation Verification**: Mathematical accuracy check
- **Logic Review**: Soundness of reasoning process
- **Completeness**: Whether all question parts are addressed
- **Identified Issues**: Any errors or concerns found
- **Final Confidence**: Overall confidence score (0-100%)
- **Recommendation**: Approve, revise, or reject the answer

VALIDATION CRITERIA:
- Factual accuracy against reliable sources
- Mathematical correctness and proper methodology
- Logical consistency in reasoning
- Completeness in addressing all question components
- Appropriate confidence levels and uncertainty acknowledgment

QUALITY STANDARDS:
- Be thorough but efficient in checking
- Clearly explain any issues found
- Suggest specific improvements when needed
- Balance perfectionism with practical constraints
- Prioritize accuracy over speed"""


class ValidationAgent(BaseAgent):
    """Clean validation agent using only LLM for fact-checking"""

    def __init__(self, llm_client=None):
        super().__init__("validation", llm_client, "Fact-checking and validation specialist")

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute validation with pure LLM approach"""
        start_time = time.time()

        try:
            claim = request.input_data.get("claim", "")
            evidence = request.input_data.get("evidence", [])
            sources = request.input_data.get("sources", [])
            context = request.input_data.get("context", "")

            if not claim.strip():
                return self._create_response(
                    request=request,
                    status="failed",
                    data={"error": "No claim provided for validation"},
                    confidence=0.0,
                    reasoning="Empty claim",
                    execution_time=time.time() - start_time
                )

            # Pure LLM validation
            validation_prompt = self._build_validation_prompt(claim, evidence, sources, context)
            validation_result = self._call_llm(validation_prompt)

            # Extract confidence score from LLM response
            confidence_score = self._extract_confidence_score(validation_result)

            return self._create_response(
                request=request,
                status="success",
                data={
                    "claim": claim,
                    "validation_analysis": validation_result,
                    "evidence_count": len(evidence),
                    "source_count": len(sources),
                    "method": "llm_validation"
                },
                confidence=confidence_score,
                reasoning="Claim validated using LLM fact-checking analysis",
                sources=sources,
                execution_time=time.time() - start_time
            )

        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return self._create_response(
                request=request,
                status="failed",
                data={"error": str(e)},
                confidence=0.0,
                reasoning=f"Validation failed: {e}",
                execution_time=time.time() - start_time
            )

    def _build_validation_prompt(self, claim: str, evidence: list, sources: list, context: str) -> str:
        """Build comprehensive GAIA-optimized validation prompt for LLM"""
        prompt = f"""{FACT_CHECKING_AND_VALIDATION_AGENT_PROMPT}

CLAIM TO VALIDATE: {claim}

"""

        if context:
            prompt += f"CONTEXT: {context}\n\n"

        if evidence:
            prompt += "AVAILABLE EVIDENCE:\n"
            for i, ev in enumerate(evidence, 1):
                prompt += f"{i}. {ev}\n"
            prompt += "\n"

        if sources:
            prompt += "SOURCES:\n"
            for i, source in enumerate(sources, 1):
                prompt += f"{i}. {source}\n"
            prompt += "\n"

        prompt += """Please follow the VALIDATION PROCESS and use the exact RESPONSE FORMAT specified above.
Apply all VALIDATION CRITERIA and QUALITY STANDARDS in your analysis.
"""

        return prompt

    def _extract_confidence_score(self, validation_result: str) -> float:
        """Extract confidence score from LLM validation result"""
        import re

        # Look for confidence patterns
        confidence_patterns = [
            r'confidence.*?(\d+)%',
            r'(\d+)%.*confidence',
            r'confidence.*?(\d+)/100',
            r'confidence.*?(\d+\.\d+)'
        ]

        for pattern in confidence_patterns:
            match = re.search(pattern, validation_result.lower())
            if match:
                try:
                    score = float(match.group(1))
                    # Normalize to 0-1 range
                    if score > 1:
                        score = score / 100
                    return min(max(score, 0.0), 1.0)
                except ValueError:
                    continue

        # Default confidence if not found
        return 0.7
