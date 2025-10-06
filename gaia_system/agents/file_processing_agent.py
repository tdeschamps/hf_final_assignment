"""
File Processing Agent - Clean LLM-first approach with GAIA-optimized prompts
Uses FileProcessor tool for file operations, focuses on LLM analysis
"""

import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse
from ..tools.file_processor import FileProcessor

logger = logging.getLogger(__name__)

# GAIA-optimized file processing prompt
FILE_PROCESSING_AGENT_PROMPT = """You are the File Processing Agent for a GAIA test system. You specialize in analyzing and extracting information from various file formats.

SUPPORTED FORMATS:
- PDF documents
- Excel spreadsheets (XLSX, XLS)
- CSV data files
- Word documents (DOCX)
- JSON and XML data
- Plain text files

PROCESSING APPROACH:
1. FORMAT IDENTIFICATION: Determine file type and structure
2. CONTENT EXTRACTION: Extract text, data, and metadata
3. STRUCTURE ANALYSIS: Understand document organization
4. DATA PROCESSING: Clean and organize extracted information
5. RELATIONSHIP MAPPING: Identify connections between data points
6. SUMMARY GENERATION: Create concise overview of content

RESPONSE FORMAT:
- **File Type**: Format and structure description
- **Content Summary**: Overview of main content
- **Key Data**: Important facts, figures, or information
- **Structure**: How information is organized
- **Relationships**: Connections between data points
- **Extracted Data**: Specific values, tables, or datasets
- **Confidence**: Reliability of extraction (0-100%)

SPECIALIZED PROCESSING:
- Spreadsheets: Extract formulas, charts, and calculations
- PDFs: Handle text, images, and complex layouts
- Data files: Parse and analyze structured data
- Documents: Extract headings, lists, and formatted content

QUALITY STANDARDS:
- Preserve data relationships and context
- Handle formatting and special characters correctly
- Note any processing limitations or errors
- Maintain data integrity during extraction
- Flag incomplete or corrupted data"""


class FileProcessingAgent(BaseAgent):
    """Clean file processing agent using FileProcessor with LLM analysis"""

    def __init__(self, llm_client=None):
        super().__init__("file_processing", llm_client, "File processing and content analysis")
        self.file_processor = FileProcessor()

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute file processing with LLM-enhanced analysis"""
        try:
            file_path = request.input_data.get("file_path", "")
            question = request.question

            if not file_path:
                return self._create_response(
                    agent_type="FileProcessingAgent",
                    content={"error": "No file path provided"},
                    confidence=0.0
                )

            # Process the file to extract content
            file_result = self.file_processor.process_file(file_path)

            if not file_result["success"]:
                return self._create_response(
                    agent_type="FileProcessingAgent",
                    content={"error": f"File processing failed: {file_result.get('error', 'Unknown error')}"},
                    confidence=0.0
                )

            file_content = file_result["content"]
            file_type = file_result["file_type"]

            # If there's a specific question, analyze content to answer it
            if question and question.strip():
                analysis = self._analyze_content_for_question(file_content, file_type, question)
            else:
                # General content analysis
                analysis = self._analyze_content_general(file_content, file_type)

            return self._create_response(
                agent_type="FileProcessingAgent",
                content={
                    "file_type": file_type,
                    "file_path": file_path,
                    "content_summary": file_result.get("summary", ""),
                    "analysis": analysis["analysis"],
                    "answer": analysis.get("answer", ""),
                    "raw_content": file_content[:1000] + "..." if len(file_content) > 1000 else file_content
                },
                confidence=analysis["confidence"]
            )

        except Exception as e:
            logger.error(f"File processing failed: {e}")
            return self._create_response(
                agent_type="FileProcessingAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _analyze_content_for_question(self, content: str, file_type: str, question: str) -> dict:
        """Analyze file content to answer a specific question"""
        analysis_prompt = f"""
File Type: {file_type}
Question: {question}

File Content:
{content[:2000]}{"..." if len(content) > 2000 else ""}

Please analyze this file content to answer the specific question.

Instructions:
1. Carefully read through the file content
2. Extract information that directly answers the question
3. If the file contains data/numbers, perform relevant calculations
4. Provide specific details and evidence from the file
5. If the answer isn't in the file, clearly state that

Format your response as:
- Answer: [direct answer to the question]
- Evidence: [specific details from the file that support the answer]
- Calculations: [any calculations performed, if applicable]
- Confidence: [0.0-1.0 based on how well the file answers the question]
- Limitations: [what information might be missing or unclear]
"""

        try:
            response = self._call_llm(analysis_prompt)

            # Extract confidence score
            confidence = 0.7  # Default
            if "confidence:" in response.lower():
                try:
                    conf_line = [line for line in response.split('\n') if 'confidence:' in line.lower()][0]
                    confidence = float(conf_line.split(':')[1].strip())
                except Exception:
                    pass

            return {
                "analysis": response,
                "answer": self._extract_answer_from_response(response),
                "confidence": confidence
            }

        except Exception as e:
            logger.error(f"LLM content analysis failed: {e}")
            return {
                "analysis": f"Basic file processing completed. File type: {file_type}. Content length: {len(content)} characters.",
                "answer": "Unable to analyze content with LLM",
                "confidence": 0.2
            }

    def _analyze_content_general(self, content: str, file_type: str) -> dict:
        """General content analysis when no specific question is asked"""
        analysis_prompt = f"""
File Type: {file_type}

File Content:
{content[:2000]}{"..." if len(content) > 2000 else ""}

Please provide a comprehensive analysis of this file content.

Instructions:
1. Summarize the main content and purpose
2. Extract key information, data points, or insights
3. If it contains structured data, identify patterns
4. Note any important details or findings
5. Suggest what this file might be useful for

Format your response as:
- Summary: [overall summary of the file]
- Key Information: [main data points or insights]
- Structure: [how the content is organized]
- Potential Uses: [what this file could be used for]
- Notable Details: [any interesting or important specifics]
"""

        try:
            response = self._call_llm(analysis_prompt)

            return {
                "analysis": response,
                "answer": f"File successfully analyzed. Type: {file_type}",
                "confidence": 0.8
            }

        except Exception as e:
            logger.error(f"LLM general analysis failed: {e}")
            return {
                "analysis": f"Basic file processing completed. File type: {file_type}. Content length: {len(content)} characters.",
                "answer": "File processed but detailed analysis unavailable",
                "confidence": 0.3
            }

    def _extract_answer_from_response(self, response: str) -> str:
        """Extract the main answer from LLM response"""
        lines = response.split('\n')
        for line in lines:
            if line.lower().startswith('answer:'):
                return line.split(':', 1)[1].strip()

        # Fallback: return first substantial line
        for line in lines:
            if line.strip() and len(line.strip()) > 10:
                return line.strip()

        return "Answer extracted from file analysis"
