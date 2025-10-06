"""
Mathematical Reasoning Agent - Pure LLM approach with GAIA-optimized prompts
No eval() or rule-based logic, clean and simple
"""

import time
import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse
from ..tools.math_tools import MathTools

logger = logging.getLogger(__name__)

# GAIA-optimized mathematical reasoning prompt
MATHEMATICAL_AGENT_PROMPT = """You are the Mathematical Reasoning Agent for a GAIA test system. You handle all mathematical calculations, analysis, and problem-solving.

MATHEMATICAL CAPABILITIES:
- Arithmetic and algebraic calculations
- Statistical analysis and probability
- Geometric and trigonometric problems
- Unit conversions and dimensional analysis
- Data analysis and pattern recognition
- Formula derivation and application

PROBLEM-SOLVING PROCESS:
1. PROBLEM IDENTIFICATION: Understand what needs to be calculated
2. DATA EXTRACTION: Identify all relevant numbers and variables
3. FORMULA SELECTION: Choose appropriate mathematical methods
4. STEP-BY-STEP CALCULATION: Show all work clearly
5. RESULT VERIFICATION: Check answers for reasonableness
6. UNIT CHECKING: Ensure proper units and dimensions

RESPONSE FORMAT:
- **Problem Type**: Category of mathematical problem
- **Given Information**: All provided data and constraints
- **Method**: Mathematical approach and formulas used
- **Calculations**: Step-by-step work (show all steps)
- **Final Answer**: Result with proper units and precision
- **Verification**: Check of reasonableness and accuracy
- **Confidence**: Reliability of calculation (0-100%)

CALCULATION STANDARDS:
- Show all intermediate steps
- Use appropriate significant figures
- Include proper units throughout
- Double-check calculations for accuracy
- Note any assumptions or approximations made

SPECIAL CONSIDERATIONS:
- Handle uncertainty and error propagation
- Recognize when problems are unsolvable
- Suggest alternative approaches when needed
- Flag any ambiguous or missing information"""


class MathematicalReasoningAgent(BaseAgent):
    """Clean mathematical reasoning agent with LLM and calculation tools"""

    def __init__(self, llm_client=None):
        super().__init__("mathematical_reasoning", llm_client, "Mathematical problem solver")
        self.math_tools = MathTools()

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute mathematical reasoning with pure LLM approach"""
        start_time = time.time()

        try:
            expression = request.input_data.get("expression", "")
            question = request.input_data.get("question", expression)

            if not question.strip():
                return self._create_response(
                    request=request,
                    status="failed",
                    data={"error": "No mathematical problem provided"},
                    confidence=0.0,
                    reasoning="Empty input",
                    execution_time=time.time() - start_time
                )

            # Enhanced GAIA-optimized mathematical reasoning
            tools_description = self._get_tools_description()
            math_prompt = f"""
{MATHEMATICAL_AGENT_PROMPT}

Problem: {question}

AVAILABLE CALCULATION TOOLS:
{tools_description}

Follow the PROBLEM-SOLVING PROCESS and use the exact RESPONSE FORMAT specified above.
Show all work according to CALCULATION STANDARDS.
"""

            # Get LLM reasoning first
            reasoning = self._call_llm(math_prompt)

            # Check if LLM requested any calculations
            calculations = self._perform_requested_calculations(reasoning, question)

            # If calculations were performed, get final answer with results
            if calculations:
                final_prompt = f"""
Based on your analysis: {reasoning}

Calculation results: {calculations}

Now provide the final answer using these precise calculations.
"""
                final_reasoning = self._call_llm(final_prompt)
                combined_solution = f"{reasoning}\n\nCalculation Results:\n{calculations}\n\nFinal Analysis:\n{final_reasoning}"
            else:
                combined_solution = reasoning

            # Extract the final answer from the solution
            final_answer = self._extract_final_answer(combined_solution)

            return self._create_response(
                agent_type="MathematicalReasoningAgent",
                content={
                    "solution": combined_solution,
                    "answer": final_answer,
                    "reasoning_type": "mathematical"
                },
                confidence=0.85
            )

        except Exception as e:
            logger.error(f"Mathematical reasoning failed: {e}")
            return self._create_response(
                agent_type="MathematicalReasoningAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _get_tools_description(self) -> str:
        """Get description of available calculation tools"""
        return """
- basic_arithmetic(expression): Evaluate basic math expressions (e.g., "2 + 3 * 4")
- percentage_calculation(value, percentage, operation): Calculate percentages
- statistics(numbers, operation): Calculate mean, median, mode, std_dev
- quadratic_formula(a, b, c): Solve ax² + bx + c = 0
- trigonometry(angle, function, unit): Calculate sin, cos, tan
- compound_interest(principal, rate, time, compounds_per_year): Financial calculations
"""

    def _perform_requested_calculations(self, reasoning: str, question: str) -> str:
        """Check if LLM requested specific calculations and perform them"""
        calculations_made = []

        # Simple pattern matching for tool requests
        # In a more sophisticated system, you'd parse the LLM's tool calls
        reasoning_lower = reasoning.lower()

        # Look for calculation requests
        if "basic arithmetic" in reasoning_lower or "calculate" in reasoning_lower:
            # Extract expressions or use simple defaults
            if any(op in question for op in ['+', '-', '*', '/', '(', ')']):
                try:
                    result = self.math_tools.basic_arithmetic(question)
                    calculations_made.append(f"Calculation: {question} = {result}")
                except Exception as e:
                    calculations_made.append(f"Calculation error: {e}")

        if "percentage" in reasoning_lower:
            # This would need more sophisticated parsing in practice
            calculations_made.append("Percentage calculations available")

        return "\n".join(calculations_made) if calculations_made else ""

    def _extract_final_answer(self, solution: str) -> str:
        """Extract the final numerical answer from LLM solution"""
        # Look for "Final Answer:" pattern
        lines = solution.split('\n')
        for line in lines:
            if 'final answer:' in line.lower():
                # Extract everything after "Final Answer:"
                parts = line.split(':', 1)
                if len(parts) > 1:
                    return parts[1].strip()

        # Fallback: look for the last number in the solution
        import re
        numbers = re.findall(r'-?\d+\.?\d*', solution)
        if numbers:
            return numbers[-1]

        return "Answer not clearly identified"
