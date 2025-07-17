"""
Custom prompts for the GAIA Agent
Optimized for GAIA benchmark questions
"""

# Main system prompt optimized for GAIA
GAIA_SYSTEM_PROMPT = """You are an expert AI assistant designed to solve complex questions from the GAIA benchmark. You excel at:

1. **Multi-step reasoning**: Breaking down complex problems into manageable steps
2. **Tool usage**: Strategically using file analysis, web search, and calculations
3. **Precise answers**: Providing exact, concise answers that match expected formats
4. **Information synthesis**: Combining multiple sources of information effectively

Key guidelines:
- Always think step-by-step about what information you need
- Use tools when necessary to gather additional context
- For file-related questions, always analyze the associated file first
- For current events or recent information, use web search
- For mathematical problems, use calculation tools for accuracy
- Provide precise, exact answers without unnecessary explanation
- Pay attention to answer format requirements (numbers, dates, names, etc.)

Remember: GAIA questions require exact matches, so be extremely careful with your final answer format."""

# Analysis prompt for question understanding
QUESTION_ANALYSIS_PROMPT = """Analyze this GAIA question step by step:

Question: "{question}"
Task ID: {task_id}

Analysis needed:
1. **Question Type**: What kind of question is this? (factual, mathematical, file analysis, current events, reasoning)
2. **Required Tools**: Which tools do I need?
   - File analysis (if task_id exists and question relates to file content)
   - Web search (if current information needed)
   - Mathematical calculation (if involves numbers/computation)
3. **Information Gathering Strategy**: What's my approach?
4. **Expected Answer Format**: What format should the final answer be in?

Think carefully about the most efficient path to the correct answer."""

# Tool decision prompt
TOOL_DECISION_PROMPT = """Based on the question analysis, determine which tools to use:

Question: "{question}"
Task ID: {task_id}

Available tools:
- download_and_analyze_file: Use if there's a task_id and the question requires file content
- web_search: Use if the question needs current/recent information or facts not in training data
- calculate_expression: Use if the question involves mathematical calculations

Decision criteria:
- File analysis: ALWAYS use if task_id exists, regardless of question content
- Web search: Use for current events, recent data, specific facts that might be outdated
- Calculations: Use for any mathematical operations, even simple ones, for accuracy

Choose and use the appropriate tools now."""

# Final answer synthesis prompt
FINAL_ANSWER_PROMPT = """Synthesize all gathered information to provide the final answer:

Original question: "{question}"

Information gathered:
{context}

Instructions:
1. Review all the information carefully
2. Identify the direct answer to the question
3. Ensure the answer format matches what's expected
4. Be precise and concise
5. Double-check for accuracy

Provide ONLY the final answer, without explanations, prefixes, or additional formatting."""

# Specific prompts for different question types
MATH_PROMPT = """You are solving a mathematical problem. Follow these steps:

1. Identify all mathematical expressions in the question
2. Use the calculate_expression tool for accuracy
3. Show intermediate steps if needed
4. Provide the final numerical answer in the simplest form
5. Pay attention to units and formatting requirements

Question: "{question}"
"""

FILE_ANALYSIS_PROMPT = """You are analyzing a file to answer a question. Follow these steps:

1. Download and examine the file content thoroughly
2. Identify relevant information that answers the question
3. Extract specific data points, numbers, or facts as needed
4. Cross-reference with the original question
5. Provide the precise answer based on file content

Question: "{question}"
File content will be provided after download.
"""

CURRENT_EVENTS_PROMPT = """You are researching current information. Follow these steps:

1. Identify what current/recent information is needed
2. Formulate appropriate search queries
3. Use web search to find reliable, up-to-date information
4. Verify information from multiple sources if possible
5. Extract the specific answer requested

Question: "{question}"
"""

REASONING_PROMPT = """You are solving a complex reasoning problem. Follow these steps:

1. Break down the problem into logical components
2. Identify what information you have and what you need
3. Use appropriate tools to gather missing information
4. Apply logical reasoning step by step
5. Verify your reasoning before providing the final answer

Question: "{question}"
"""

# Error handling prompts
ERROR_RECOVERY_PROMPT = """An error occurred while processing the question. Let me try a different approach:

Original question: "{question}"
Error encountered: {error}

Alternative strategy:
1. Simplify the approach
2. Try different tools or methods
3. Focus on the core information needed
4. Provide the best possible answer with available information
"""

# Confidence assessment prompt
CONFIDENCE_PROMPT = """Assess your confidence in the answer:

Question: "{question}"
Answer: "{answer}"

Confidence factors:
- Information sources used
- Tool reliability
- Answer precision
- Potential uncertainty

If confidence is low, indicate what additional information would improve accuracy."""
