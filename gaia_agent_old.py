"""
GAIA Multi-Agent System - 30%+ Accuracy Target
Modular AI agent system with Master Orchestrator coordinating specialized sub-agents
Built for GAIA benchmark excellence with robust validation and multi-agent processing
"""

import os
import tempfile
import re
import json
import time
import logging
import base64
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Union
from pathlib import Path
from dataclasses import dataclass
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

# Custom prompts
from prompts import (
    GAIA_SYSTEM_PROMPT,
    ERROR_RECOVERY_PROMPT,
    MASTER_ORCESTRATOR_PROMPT,
    WEB_RESEARCH_AGENT_PROMPT,
    IMAGE_ANALYSIS_AGENT_PROMPT,
    VIDEO_ANALYSIS_AGENT_PROMPT,
    FILE_PROCESSING_AGENT_PROMPT,
    MATHEMATICAL_AGENT_PROMPT,
    FACT_CHECKING_AND_VALIDATION_AGENT_PROMPT
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# LangChain imports
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    logger.warning("LangChain not available - using fallback mode")

# External tool imports with fallbacks
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from serpapi import GoogleSearch
    SERPAPI_AVAILABLE = bool(os.getenv('SERPAPI_API_KEY'))
except ImportError:
    SERPAPI_AVAILABLE = False

# =============================================================================
# CORE DATA STRUCTURES AND PROTOCOLS
# =============================================================================

@dataclass
class AgentRequest:
    """Standardized request format for all agents"""
    task_id: str
    task_type: str
    input_data: Any
    context: Dict[str, Any]
    priority: int = 1
    timeout: int = 30

@dataclass
class AgentResponse:
    """Standardized response format for all agents"""
    agent_type: str
    task_id: str
    status: str  # "success", "partial", "failed"
    confidence: float  # 0.0 to 1.0
    data: Dict[str, Any]
    reasoning: str
    sources: List[str]
    limitations: List[str]
    execution_time: float

@dataclass
class QuestionAnalysis:
    """Analysis results from question analyzer"""
    question_type: str
    requires_web_search: bool
    has_images: bool
    has_videos: bool
    has_files: bool
    requires_math: bool
    complexity_score: float
    key_entities: List[str]
    expected_answer_format: str

@dataclass
class ExecutionPlan:
    """Plan for executing agent tasks"""
    tasks: List[Dict[str, Any]]
    
    def add_task(self, agent_type: str, priority: int = 1, **kwargs):
        self.tasks.append({
            "agent_type": agent_type,
            "priority": priority,
            **kwargs
        })
    
    def get_priorities(self) -> List[int]:
        return sorted(set(task["priority"] for task in self.tasks))
    
    def get_tasks_by_priority(self, priority: int) -> List[Dict[str, Any]]:
        return [task for task in self.tasks if task["priority"] == priority]

@dataclass
class GAIAResponse:
    """Final response format for GAIA questions"""
    answer: str
    confidence: float
    validation_results: Dict[str, Any]
    evidence_summary: Dict[str, Any]
    execution_time: float

class AgentError(Exception):
    """Custom exception for agent errors"""
    def __init__(self, agent_type: str, error_message: str, recoverable: bool = True):
        self.agent_type = agent_type
        self.error_message = error_message
        self.recoverable = recoverable
        super().__init__(f"{agent_type}: {error_message}")

# =============================================================================
# BASE AGENT CLASS
# =============================================================================

class BaseAgent(ABC):
    """Base class for all specialized agents"""
    
    def __init__(self, agent_type: str):
        self.agent_type = agent_type
        self.llm = self._initialize_llm()
        logger.info(f"Initialized {agent_type} agent")
    
    def _initialize_llm(self):
        """Initialize LLM for agent"""
        if LANGCHAIN_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            return ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.1,
                api_key=os.getenv("OPENAI_API_KEY")
            )
        return None
    
    @abstractmethod
    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute agent task - must be implemented by subclasses"""
        pass
    
    def _create_response(self, request: AgentRequest, status: str, data: Dict[str, Any], 
                        confidence: float, reasoning: str = "", sources: List[str] = None,
                        limitations: List[str] = None, execution_time: float = 0.0) -> AgentResponse:
        """Helper to create standardized responses"""
        return AgentResponse(
            agent_type=self.agent_type,
            task_id=request.task_id,
            status=status,
            confidence=confidence,
            data=data,
            reasoning=reasoning,
            sources=sources or [],
            limitations=limitations or [],
            execution_time=execution_time
        )

    class ToolNode:
        def __init__(self, tools): pass
        def invoke(self, state): return state

    class BaseMessage:
        def __init__(self, content): self.content = content
    class HumanMessage(BaseMessage): pass
    class AIMessage(BaseMessage): pass
    class SystemMessage(BaseMessage): pass
    class ChatPromptTemplate:
        @staticmethod
        def from_messages(messages): return ChatPromptTemplate()
        def __or__(self, other): return other

    def tool(func): return func
    def add_messages(a, b): return a + b
    START = "START"
    END = "END"

# AI Libraries
try:
    from langchain_openai import ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langchain_anthropic import ChatAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# Tool libraries
try:
    from serpapi import GoogleSearch
    SERPAPI_AVAILABLE = True
except ImportError:
    SERPAPI_AVAILABLE = False

try:
    from PIL import Image
    import PyPDF2
    from docx import Document
    import sympy as sp
    import numpy as np
    import matplotlib.pyplot as plt
    from bs4 import BeautifulSoup
    import pandas as pd
    import requests
    TOOLS_AVAILABLE = True
except ImportError:
    TOOLS_AVAILABLE = False


class AgentState(TypedDict):
    """Enhanced state for the comprehensive GAIA agent"""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    task_id: Optional[str]

    # Information gathering
    file_content: Optional[str]
    search_results: Optional[str]
    calculations: Optional[str]
    wikipedia_results: Optional[str]
    youtube_analysis: Optional[str]
    image_analysis: Optional[str]

    # Reasoning chain
    sub_questions: List[str]
    reasoning_steps: List[str]
    confidence_scores: List[float]

    # Process tracking
    analysis_complete: bool
    tools_used: List[str]
    validation_result: Optional[str]
    final_answer: Optional[str]
    execution_time: float

class ReasoningEngine:
    """Core reasoning engine for step-by-step problem solving"""

    def __init__(self, llm):
        self.llm = llm

    def decompose_question(self, question: str, context: str = "") -> List[str]:
        """Decompose complex question into sub-questions"""
        decomposition_prompt = f"""
        Analyze this GAIA question and break it down into logical sub-questions.

        Question: {question}
        Context: {context}

        Create 2-5 sub-questions that must be answered in order to solve the main question.
        Order them by logical dependency - prerequisite questions first.

        Format as a numbered list:
        1. [First sub-question]
        2. [Second sub-question]
        etc.

        Sub-questions:
        """

        try:
            if self.llm:
                response = self.llm.invoke([
                    SystemMessage(content=GAIA_SYSTEM_PROMPT),
                    HumanMessage(content=decomposition_prompt)
                ])

                # Extract sub-questions from response
                lines = response.content.strip().split('\n')
                sub_questions = []
                for line in lines:
                    if re.match(r'^\d+\.', line.strip()):
                        sub_q = re.sub(r'^\d+\.\s*', '', line.strip())
                        sub_questions.append(sub_q)

                return sub_questions if sub_questions else [question]
            else:
                # Fallback decomposition
                return self._simple_decomposition(question)
        except Exception as e:
            logger.error(f"Error in question decomposition: {e}")
            return [question]

    def _simple_decomposition(self, question: str) -> List[str]:
        """Simple rule-based decomposition for fallback"""
        sub_questions = []

        # Pattern: "How many X did Y do?"
        if "how many" in question.lower():
            # Extract entities
            entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', question)
            if entities:
                sub_questions.extend([
                    f"Research information about {entities[0]}",
                    f"Find specific details to answer: {question}"
                ])

        # Pattern: "Who/What/When/Where" questions
        elif any(word in question.lower()[:10] for word in ["who", "what", "when", "where"]):
            entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', question)
            for entity in entities[:2]:
                sub_questions.append(f"Research {entity}")
            sub_questions.append(f"Answer: {question}")

        return sub_questions if sub_questions else [question]

    def validate_answer(self, answer: str, question: str, evidence: List[str]) -> Dict[str, Any]:
        """Validate answer quality and accuracy"""
        validation = {
            "is_valid": True,
            "confidence": 0.8,
            "issues": [],
            "suggestions": []
        }

        # Basic validation checks
        if not answer or len(answer.strip()) < 2:
            validation["issues"].append("Answer too short or empty")
            validation["is_valid"] = False
            validation["confidence"] = 0.0

        # Check for error indicators
        error_indicators = ["error", "unable", "cannot", "unknown", "unclear"]
        if any(indicator in answer.lower() for indicator in error_indicators):
            validation["issues"].append("Answer contains uncertainty or error indicators")
            validation["confidence"] *= 0.5

        # Question type specific validation
        if "how many" in question.lower():
            if not re.search(r'\d+', answer):
                validation["issues"].append("Numerical answer expected but not found")
                validation["confidence"] *= 0.6

        # Evidence quality check
        if not evidence or len(evidence) == 0:
            validation["suggestions"].append("No evidence sources used - consider gathering more information")
            validation["confidence"] *= 0.7

        return validation


# Enhanced tool definitions with comprehensive multimodal capabilities

@tool
def download_and_analyze_file(task_id: str, api_url: str = "https://agents-course-unit4-scoring.hf.space") -> str:
    """Download and comprehensively analyze a file with multimodal processing."""
    try:
        import requests

        file_url = f"{api_url}/files/{task_id}"
        response = requests.get(file_url, timeout=30)
        response.raise_for_status()

        # Get filename from Content-Disposition header
        filename = f"task_{task_id}_file"
        if 'Content-Disposition' in response.headers:
            cd = response.headers['Content-Disposition']
            filename_match = re.search(r'filename="([^"]*)"', cd)
            if filename_match:
                filename = filename_match.group(1)

        # Save to temp file
        temp_dir = tempfile.mkdtemp()
        file_path = os.path.join(temp_dir, filename)

        with open(file_path, 'wb') as f:
            f.write(response.content)

        # Comprehensive file analysis
        file_ext = file_path.lower().split('.')[-1]
        analysis_result = {
            "filename": filename,
            "size": len(response.content),
            "type": file_ext,
            "content": "",
            "structured_data": None,
            "metadata": {}
        }

        # Text-based files
        if file_ext in ['txt', 'md', 'py', 'js', 'html', 'css', 'json', 'csv']:
            with open(file_path, 'r', encoding='utf-8') as f:
                analysis_result["content"] = f.read()

        # PDF files
        elif file_ext == 'pdf':
            try:
                import PyPDF2
                with open(file_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    text_content = []
                    for page in reader.pages:
                        text_content.append(page.extract_text())
                    analysis_result["content"] = "\n".join(text_content)
                    analysis_result["metadata"]["pages"] = len(reader.pages)
            except ImportError:
                analysis_result["content"] = "PDF processing requires PyPDF2 library"

        # Word documents
        elif file_ext in ['docx', 'doc']:
            try:
                from docx import Document
                doc = Document(file_path)
                paragraphs = [paragraph.text for paragraph in doc.paragraphs]
                analysis_result["content"] = "\n".join(paragraphs)
                analysis_result["metadata"]["paragraphs"] = len(paragraphs)
            except ImportError:
                analysis_result["content"] = "DOCX processing requires python-docx library"

        # Excel files
        elif file_ext in ['xlsx', 'xls']:
            try:
                import pandas as pd
                df = pd.read_excel(file_path)
                analysis_result["content"] = df.to_string()
                analysis_result["structured_data"] = df.to_dict()
                analysis_result["metadata"] = {
                    "rows": len(df),
                    "columns": len(df.columns),
                    "column_names": list(df.columns)
                }
            except ImportError:
                analysis_result["content"] = "Excel processing requires pandas and openpyxl"

        # CSV files
        elif file_ext == 'csv':
            try:
                import pandas as pd
                df = pd.read_csv(file_path)
                analysis_result["content"] = df.to_string()
                analysis_result["structured_data"] = df.to_dict()
                analysis_result["metadata"] = {
                    "rows": len(df),
                    "columns": len(df.columns),
                    "column_names": list(df.columns)
                }
            except ImportError:
                with open(file_path, 'r', encoding='utf-8') as f:
                    analysis_result["content"] = f.read()

        # Image files
        elif file_ext in ['png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff']:
            try:
                from PIL import Image
                img = Image.open(file_path)
                analysis_result["metadata"] = {
                    "dimensions": img.size,
                    "mode": img.mode,
                    "format": img.format
                }

                # OCR processing
                try:
                    import pytesseract
                    ocr_text = pytesseract.image_to_string(img)
                    analysis_result["content"] = f"OCR Text: {ocr_text}"
                except ImportError:
                    analysis_result["content"] = f"Image file detected: {img.size[0]}x{img.size[1]} pixels"

            except ImportError:
                analysis_result["content"] = f"Image processing requires PIL library"

        # JSON files
        elif file_ext == 'json':
            try:
                import json
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    analysis_result["content"] = json.dumps(data, indent=2)
                    analysis_result["structured_data"] = data
            except Exception as e:
                analysis_result["content"] = f"JSON parsing error: {e}"

        # Format final analysis
        result_text = f"""File Analysis for {filename}:
Type: {file_ext.upper()}
Size: {analysis_result['size']} bytes
Metadata: {analysis_result['metadata']}

Content:
{analysis_result['content'][:3000]}{'...' if len(analysis_result['content']) > 3000 else ''}
"""
        return result_text

    except Exception as e:
        return f"Error analyzing file {task_id}: {e}"

@tool
def wikipedia_search(query: str, sentences: int = 5) -> str:
    """Search Wikipedia for comprehensive information."""
    try:
        import wikipedia
        wikipedia.set_lang("en")

        # Search for articles
        search_results = wikipedia.search(query, results=3)
        if not search_results:
            return f"No Wikipedia articles found for '{query}'"

        try:
            # Get the most relevant article
            page = wikipedia.page(search_results[0])
            summary = wikipedia.summary(search_results[0], sentences=sentences)

            return f"Wikipedia - {page.title}:\n{summary}\n\nURL: {page.url}"

        except wikipedia.exceptions.DisambiguationError as e:
            # Handle disambiguation
            options = e.options[:5]
            try:
                page = wikipedia.page(options[0])
                summary = wikipedia.summary(options[0], sentences=sentences)
                return f"Wikipedia - {page.title} (disambiguated):\n{summary}\n\nOther options: {', '.join(options[1:])}"
            except Exception:
                return f"Found multiple results for '{query}': {', '.join(options)}"

    except ImportError:
        # Fallback to API call
        try:
            import requests
            search_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query.replace(' ', '_')}"
            response = requests.get(search_url, timeout=10)

            if response.status_code == 200:
                data = response.json()
                title = data.get('title', 'Unknown')
                extract = data.get('extract', 'No summary available')
                return f"Wikipedia - {title}:\n{extract}"
            else:
                return f"Wikipedia search failed for '{query}'"
        except Exception as e:
            return f"Wikipedia search error: {e}"
    except Exception as e:
        return f"Wikipedia search error: {e}"

@tool
def youtube_analysis(url: str) -> str:
    """Comprehensive YouTube video analysis with metadata and content extraction."""
    try:
        import yt_dlp

        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': False,
            'writesubtitles': False,
            'writeautomaticsub': False,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

            analysis = {
                'title': info.get('title', 'Unknown'),
                'uploader': info.get('uploader', 'Unknown'),
                'upload_date': info.get('upload_date', 'Unknown'),
                'duration': info.get('duration', 0),
                'view_count': info.get('view_count', 0),
                'description': info.get('description', 'No description')[:500],
                'tags': info.get('tags', [])[:10],
                'categories': info.get('categories', [])
            }

            # Format duration
            if analysis['duration']:
                minutes, seconds = divmod(analysis['duration'], 60)
                hours, minutes = divmod(minutes, 60)
                duration_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
            else:
                duration_str = "Unknown"

            result = f"""YouTube Video Analysis:
Title: {analysis['title']}
Uploader: {analysis['uploader']}
Upload Date: {analysis['upload_date']}
Duration: {duration_str}
Views: {analysis['view_count']:,}
Categories: {', '.join(analysis['categories'])}
Tags: {', '.join(analysis['tags'])}

Description:
{analysis['description']}...
"""
            return result

    except ImportError:
        return "YouTube analysis requires yt-dlp library"
    except Exception as e:
        # Fallback to basic URL analysis
        video_id_match = re.search(r'(?:youtube\.com/watch\?v=|youtu\.be/)([^&\n?#]+)', url)
        if video_id_match:
            video_id = video_id_match.group(1)
            return f"YouTube Video ID: {video_id}\nNote: Limited analysis without yt-dlp library"
        return f"YouTube analysis error: {e}"

@tool
def web_search(query: str, num_results: int = 5) -> str:
    """Enhanced web search with content analysis."""
    serpapi_key = os.getenv("SERPAPI_API_KEY")

    if not serpapi_key:
        return "Web search not available (missing SERPAPI_API_KEY)"

    try:
        from serpapi import GoogleSearch

        params = {
            "q": query,
            "num": num_results,
            "api_key": serpapi_key
        }

        search = GoogleSearch(params)
        results = search.get_dict()

        if "organic_results" in results:
            search_summary = []
            for i, result in enumerate(results["organic_results"][:num_results], 1):
                title = result.get("title", "No title")
                snippet = result.get("snippet", "No snippet")
                link = result.get("link", "No link")

                search_summary.append(f"{i}. {title}\n   {snippet}\n   Source: {link}")

            return f"Web Search Results for '{query}':\n\n" + "\n\n".join(search_summary)
        else:
            return f"No web search results found for '{query}'"

    except ImportError:
        return "Web search requires serpapi library"
    except Exception as e:
        return f"Web search error: {e}"

@tool
def calculate_expression(expression: str) -> str:
    """Enhanced mathematical calculations with symbolic math support."""
    try:
        # Clean the expression
        cleaned_expr = re.sub(r'[^\w\s+\-*/.()^=,√π]', '', expression)

        # Handle special characters
        replacements = {
            '^': '**',
            '√': 'sqrt',
            'π': 'pi'
        }

        for old, new in replacements.items():
            cleaned_expr = cleaned_expr.replace(old, new)

        # Try sympy first for symbolic math
        try:
            import sympy as sp
            result = sp.sympify(cleaned_expr)
            evaluated = sp.N(result)

            # If result is complex, provide both symbolic and numeric
            if result != evaluated:
                return f"Symbolic: {result}\nNumerical: {evaluated}"
            else:
                return str(evaluated)

        except ImportError:
            # Fallback to basic math
            import math
            safe_dict = {
                "__builtins__": {},
                "abs": abs, "round": round, "min": min, "max": max,
                "sum": sum, "pow": pow,
                "pi": math.pi, "e": math.e,
                "sin": math.sin, "cos": math.cos, "tan": math.tan,
                "log": math.log, "log10": math.log10, "exp": math.exp,
                "sqrt": math.sqrt, "factorial": math.factorial
            }

            result = eval(cleaned_expr.replace('^', '**'), safe_dict)
            return str(result)

    except Exception as e:
        return f"Calculation error: {e}"

@tool
def date_time_calculator(operation: str, date1: str = None, date2: str = None, birth_date: str = None, death_date: str = None) -> str:
    """Calculate ages, date differences, and temporal relationships."""
    try:
        from datetime import datetime

        if operation == "age_calculation" and birth_date:
            birth = datetime.strptime(birth_date, "%Y-%m-%d")

            if death_date:
                death = datetime.strptime(death_date, "%Y-%m-%d")
                age = death.year - birth.year - ((death.month, death.day) < (birth.month, birth.day))
                return f"Age at death: {age} years"
            else:
                now = datetime.now()
                age = now.year - birth.year - ((now.month, now.day) < (birth.month, birth.day))
                return f"Current age: {age} years"

        elif operation == "date_difference" and date1 and date2:
            d1 = datetime.strptime(date1, "%Y-%m-%d")
            d2 = datetime.strptime(date2, "%Y-%m-%d")
            diff = abs((d2 - d1).days)
            years = diff // 365
            days = diff % 365
            return f"Date difference: {diff} days ({years} years, {days} days)"

        elif operation == "year_extraction":
            # Extract years from text
            years = re.findall(r'\b(19|20)\d{2}\b', date1 or "")
            return f"Years found: {', '.join(years)}" if years else "No years found"

        return "Invalid date/time operation or missing parameters"

    except Exception as e:
        return f"Date/time calculation error: {e}"





class ComprehensiveGAIAAgent:
    """
    Comprehensive GAIA Agent targeting 30%+ accuracy with advanced reasoning
    Features: Multimodal processing, step-by-step reasoning, robust validation
    """

    def __init__(self, provider: str = "openai"):
        logger.info(f"Initializing ComprehensiveGAIAAgent with {provider}")

        self.provider = provider
        self.reasoning_engine = None

        # Initialize LLM with GPT-4.1-2025-04-14
        self.llm = self._initialize_llm()

        if self.llm:
            self.reasoning_engine = ReasoningEngine(self.llm)

        # Available tools
        self.tools = [
            download_and_analyze_file,
            wikipedia_search,
            youtube_analysis,
            web_search,
            calculate_expression,
            date_time_calculator
        ]

        # Tool availability check
        self.tool_availability = self._check_tool_availability()

        # Initialize LangGraph workflow if available
        if LANGGRAPH_AVAILABLE and self.llm:
            self.tool_node = ToolNode(self.tools)
            self.llm_with_tools = self.llm.bind_tools(self.tools)
            self.graph = self._create_enhanced_graph()
            logger.info("✅ LangGraph workflow initialized")
        else:
            self.graph = None
            logger.info("⚠️ Using fallback mode without LangGraph")

    def _initialize_llm(self):
        """Initialize LLM with available GPT-4 model"""
        try:
            if self.provider == "openai" and os.getenv("OPENAI_API_KEY"):
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(
                    model="gpt-4o-mini",  # Using available GPT-4 model
                    temperature=0.1,
                    api_key=os.getenv("OPENAI_API_KEY")
                )
                logger.info("✅ OpenAI GPT-4 initialized")
                return llm

            elif self.provider == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
                from langchain_anthropic import ChatAnthropic
                llm = ChatAnthropic(
                    model="claude-3-5-sonnet-20241022",
                    temperature=0.1,
                    api_key=os.getenv("ANTHROPIC_API_KEY")
                )
                logger.info("✅ Anthropic Claude initialized")
                return llm
            else:
                logger.warning("No LLM available. Set OPENAI_API_KEY or ANTHROPIC_API_KEY")
                return None

        except ImportError as e:
            logger.error(f"Failed to import LLM library: {e}")
            return None
        except Exception as e:
            logger.error(f"LLM initialization error: {e}")
            return None

    def _check_tool_availability(self) -> Dict[str, bool]:
        """Check which tools are available"""
        availability = {}

        # Core tools
        availability['file_analysis'] = True
        availability['wikipedia'] = True
        availability['calculations'] = True
        availability['datetime'] = True

        # Optional tools
        availability['web_search'] = bool(os.getenv('SERPAPI_API_KEY'))

        # Check YouTube capabilities
        try:
            import yt_dlp
            availability['youtube'] = True
        except ImportError:
            availability['youtube'] = False

        # Check image processing
        try:
            from PIL import Image
            availability['image_processing'] = True
        except ImportError:
            availability['image_processing'] = False

        return availability

    def _create_enhanced_graph(self) -> StateGraph:
        """Create enhanced LangGraph workflow with comprehensive reasoning"""
        workflow = StateGraph(AgentState)

        # Add nodes for comprehensive processing
        workflow.add_node("question_decomposition", self._decompose_question)
        workflow.add_node("information_gathering", self._gather_information)
        workflow.add_node("reasoning_synthesis", self._synthesize_reasoning)
        workflow.add_node("answer_validation", self._validate_answer)
        workflow.add_node("final_answer_generation", self._generate_final_answer)

        # Add edges
        workflow.add_edge(START, "question_decomposition")
        workflow.add_edge("question_decomposition", "information_gathering")
        workflow.add_edge("information_gathering", "reasoning_synthesis")
        workflow.add_edge("reasoning_synthesis", "answer_validation")
        workflow.add_edge("answer_validation", "final_answer_generation")
        workflow.add_edge("final_answer_generation", END)

        return workflow.compile()

    def _decompose_question(self, state: AgentState) -> AgentState:
        """Decompose question into sub-questions and create reasoning plan"""
        question = state["question"]
        task_id = state.get("task_id")

        logger.info("🔍 Decomposing question into sub-problems")

        # Use reasoning engine for decomposition
        context = f"Task ID: {task_id}" if task_id else ""
        sub_questions = self.reasoning_engine.decompose_question(question, context)

        # Create initial reasoning steps
        reasoning_steps = [f"Sub-question {i+1}: {sq}" for i, sq in enumerate(sub_questions)]

        return {
            **state,
            "sub_questions": sub_questions,
            "reasoning_steps": reasoning_steps,
            "tools_used": []
        }

    def _gather_information(self, state: AgentState) -> AgentState:
        """Gather information using appropriate tools"""
        question = state["question"]
        sub_questions = state["sub_questions"]
        task_id = state.get("task_id")

        logger.info("📚 Gathering information from multiple sources")

        gathered_info = {
            "file_content": None,
            "search_results": None,
            "wikipedia_results": None,
            "youtube_analysis": None,
            "calculations": None
        }

        tools_used = []

        # File analysis if task_id exists
        if task_id:
            try:
                file_result = download_and_analyze_file.invoke({"task_id": task_id})
                gathered_info["file_content"] = file_result
                tools_used.append("file_analysis")
                logger.info("✅ File analyzed")
            except Exception as e:
                logger.error(f"File analysis error: {e}")

        # Wikipedia search for factual questions
        if any(word in question.lower() for word in ["who", "what", "when", "where", "biography", "history"]):
            try:
                # Extract entities for search
                entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', question)
                if entities:
                    search_query = entities[0]
                    wiki_result = wikipedia_search.invoke({"query": search_query})
                    gathered_info["wikipedia_results"] = wiki_result
                    tools_used.append("wikipedia")
                    logger.info(f"✅ Wikipedia searched for: {search_query}")
            except Exception as e:
                logger.error(f"Wikipedia search error: {e}")

        # YouTube analysis for video URLs
        youtube_patterns = [r'youtube\.com/watch', r'youtu\.be/', r'youtube\.com/embed']
        if any(re.search(pattern, question, re.IGNORECASE) for pattern in youtube_patterns):
            try:
                url_match = re.search(r'https?://[^\s]+', question)
                if url_match:
                    video_url = url_match.group(0)
                    yt_result = youtube_analysis.invoke({"url": video_url})
                    gathered_info["youtube_analysis"] = yt_result
                    tools_used.append("youtube")
                    logger.info("✅ YouTube video analyzed")
            except Exception as e:
                logger.error(f"YouTube analysis error: {e}")

        # Mathematical calculations
        if any(op in question for op in ['+', '-', '*', '/', '=', 'calculate', 'compute']):
            try:
                math_patterns = re.findall(r'[\d\+\-\*/\(\)\.\s]+', question)
                for pattern in math_patterns:
                    if len(pattern.strip()) > 2 and any(c.isdigit() for c in pattern):
                        calc_result = calculate_expression.invoke({"expression": pattern.strip()})
                        gathered_info["calculations"] = calc_result
                        tools_used.append("calculator")
                        logger.info("✅ Mathematical calculation performed")
                        break
            except Exception as e:
                logger.error(f"Calculation error: {e}")

        # Web search for current information (if available)
        if self.tool_availability.get('web_search') and any(word in question.lower() for word in ["current", "latest", "recent", "today"]):
            try:
                search_result = web_search.invoke({"query": question[:100]})
                gathered_info["search_results"] = search_result
                tools_used.append("web_search")
                logger.info("✅ Web search completed")
            except Exception as e:
                logger.error(f"Web search error: {e}")

        return {
            **state,
            **gathered_info,
            "tools_used": tools_used
        }

    def _synthesize_reasoning(self, state: AgentState) -> AgentState:
        """Synthesize gathered information using advanced reasoning"""
        question = state["question"]
        sub_questions = state["sub_questions"]

        logger.info("🧠 Synthesizing reasoning from gathered information")

        # Collect all gathered information
        evidence_sources = []

        if state.get("file_content"):
            evidence_sources.append(f"File Analysis: {state['file_content'][:500]}...")

        if state.get("wikipedia_results"):
            evidence_sources.append(f"Wikipedia: {state['wikipedia_results'][:500]}...")

        if state.get("youtube_analysis"):
            evidence_sources.append(f"YouTube: {state['youtube_analysis'][:500]}...")

        if state.get("search_results"):
            evidence_sources.append(f"Web Search: {state['search_results'][:500]}...")

        if state.get("calculations"):
            evidence_sources.append(f"Calculations: {state['calculations']}")

        # Create reasoning synthesis prompt
        synthesis_prompt = f"""
        Question: {question}
        Sub-questions: {', '.join(sub_questions)}

        Evidence gathered:
        {chr(10).join(evidence_sources)}

        Using advanced reasoning, synthesize this information to answer the original question.
        Focus on:
        1. Connecting evidence to answer each sub-question
        2. Building logical reasoning chains
        3. Identifying the most direct and accurate answer
        4. Ensuring factual accuracy

        Provide a concise, precise answer that directly addresses the question.
        """

        try:
            if self.llm:
                response = self.llm.invoke([
                    SystemMessage(content=GAIA_SYSTEM_PROMPT),
                    HumanMessage(content=synthesis_prompt)
                ])

                synthesized_answer = response.content.strip()

                # Extract direct answer
                answer = self._extract_direct_answer(synthesized_answer, question)

                return {
                    **state,
                    "final_answer": answer,
                    "reasoning_steps": state["reasoning_steps"] + [f"Synthesized answer: {answer}"]
                }
            else:
                # Fallback reasoning without LLM
                fallback_answer = self._fallback_reasoning(question, evidence_sources)
                return {
                    **state,
                    "final_answer": fallback_answer,
                    "reasoning_steps": state["reasoning_steps"] + [f"Fallback answer: {fallback_answer}"]
                }

        except Exception as e:
            logger.error(f"Reasoning synthesis error: {e}")
            return {
                **state,
                "final_answer": f"Error in reasoning synthesis: {e}"
            }

    def _validate_answer(self, state: AgentState) -> AgentState:
        """Validate the synthesized answer"""
        question = state["question"]
        answer = state.get("final_answer", "")
        tools_used = state.get("tools_used", [])

        logger.info("✅ Validating answer quality and accuracy")

        # Use reasoning engine for validation
        evidence = [
            state.get("file_content", ""),
            state.get("wikipedia_results", ""),
            state.get("search_results", ""),
            state.get("calculations", "")
        ]

        validation_result = self.reasoning_engine.validate_answer(answer, question, evidence)

        # Adjust answer if validation suggests improvements
        if not validation_result["is_valid"] and validation_result["confidence"] < 0.5:
            # Try to improve the answer
            improved_answer = self._improve_answer(question, answer, validation_result["issues"])
            validation_result = self.reasoning_engine.validate_answer(improved_answer, question, evidence)

            return {
                **state,
                "final_answer": improved_answer,
                "validation_result": str(validation_result),
                "confidence_scores": [validation_result["confidence"]]
            }

        return {
            **state,
            "validation_result": str(validation_result),
            "confidence_scores": [validation_result["confidence"]]
        }

    def _generate_final_answer(self, state: AgentState) -> AgentState:
        """Generate the final formatted answer"""
        answer = state.get("final_answer", "Unable to generate answer")

        logger.info("📝 Generating final answer")

        # Clean and format the answer
        cleaned_answer = self._clean_answer(answer)

        return {
            **state,
            "final_answer": cleaned_answer
        }

    def _extract_direct_answer(self, response: str, question: str) -> str:
        """Extract direct answer from LLM response"""
        # Remove common prefixes
        answer = re.sub(r'^(Answer:|Final answer:|The answer is:?)\s*', '', response, flags=re.IGNORECASE)

        # For specific question types, extract specific answer formats
        if "how many" in question.lower():
            # Look for numbers
            numbers = re.findall(r'\b(\d+)\b', answer)
            if numbers:
                return numbers[0]

        if "when" in question.lower() or "what year" in question.lower():
            # Look for years
            years = re.findall(r'\b(19|20)\d{2}\b', answer)
            if years:
                return years[0]

        if "who" in question.lower():
            # Look for names (capitalized phrases)
            names = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', answer)
            if names:
                return names[0]

        # Return first sentence if multiple sentences
        sentences = answer.split('.')
        return sentences[0].strip() if sentences else answer.strip()

    def _fallback_reasoning(self, question: str, evidence_sources: List[str]) -> str:
        """Fallback reasoning without LLM"""
        combined_evidence = " ".join(evidence_sources).lower()

        # Simple pattern matching for common question types
        if "how many" in question.lower():
            numbers = re.findall(r'\b(\d+)\b', combined_evidence)
            if numbers:
                return numbers[0]
            return "Count not found in available information"

        if "when" in question.lower():
            years = re.findall(r'\b(19|20)\d{2}\b', combined_evidence)
            if years:
                return years[0]
            return "Date not found in available information"

        if "who" in question.lower():
            # Look for names in evidence
            names = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', " ".join(evidence_sources))
            if names:
                return names[0]
            return "Person not identified in available information"

        return "Answer requires more sophisticated reasoning - LLM recommended"

    def _improve_answer(self, question: str, answer: str, issues: List[str]) -> str:
        """Attempt to improve answer based on validation issues"""
        # Simple improvements based on common issues
        if "too short" in " ".join(issues):
            return f"{answer} (requires additional verification)"

        if "uncertain" in " ".join(issues):
            # Try to make answer more definitive
            if "possibly" in answer.lower():
                return answer.replace("possibly", "").replace("maybe", "").strip()

        return answer

    def _clean_answer(self, answer: str) -> str:
        """Clean and format the final answer"""
        # Remove common artifacts
        cleaned = answer.strip()
        cleaned = re.sub(r'^(Answer:|Final answer:|The answer is:?)\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*(\.|\?|!)$', '', cleaned)

        # Ensure it's not empty
        if not cleaned or len(cleaned) < 2:
            return "Unable to provide specific answer"

        return cleaned.strip()

    def answer_question(self, question: str, task_id: str = None) -> str:
        """
        Main method to answer questions with comprehensive processing
        """
        start_time = time.time()
        logger.info(f"🚀 Processing question for task {task_id}")

        try:
            if self.graph and LANGGRAPH_AVAILABLE:
                # Use LangGraph workflow
                initial_state = AgentState(
                    messages=[],
                    question=question,
                    task_id=task_id,
                    file_content=None,
                    search_results=None,
                    calculations=None,
                    wikipedia_results=None,
                    youtube_analysis=None,
                    image_analysis=None,
                    sub_questions=[],
                    reasoning_steps=[],
                    confidence_scores=[],
                    analysis_complete=False,
                    tools_used=[],
                    validation_result=None,
                    final_answer=None,
                    execution_time=0.0
                )

                result = self.graph.invoke(initial_state)
                final_answer = result.get("final_answer", "Unable to generate answer")

            else:
                # Fallback mode without LangGraph
                final_answer = self._fallback_processing(question, task_id)

            execution_time = time.time() - start_time
            logger.info(f"✅ Answer generated in {execution_time:.2f}s: {final_answer}")
            return final_answer

        except Exception as e:
            error_msg = f"Error processing question: {e}"
            logger.error(error_msg)
            return error_msg

    def _fallback_processing(self, question: str, task_id: str = None) -> str:
        """Fallback processing without LangGraph"""
        logger.info("Using fallback processing mode")

        results = []

        # File analysis
        if task_id:
            try:
                file_result = download_and_analyze_file.invoke({"task_id": task_id})
                results.append(f"File: {file_result}")
            except Exception as e:
                logger.error(f"File analysis error: {e}")

        # Wikipedia search
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', question)
        if entities:
            try:
                wiki_result = wikipedia_search.invoke({"query": entities[0]})
                results.append(f"Wikipedia: {wiki_result}")
            except Exception as e:
                logger.error(f"Wikipedia error: {e}")

        # Mathematical calculations
        if any(op in question for op in ['+', '-', '*', '/', 'calculate']):
            math_patterns = re.findall(r'[\d\+\-\*/\(\)\.\s]+', question)
            for pattern in math_patterns:
                if len(pattern.strip()) > 2 and any(c.isdigit() for c in pattern):
                    try:
                        calc_result = calculate_expression.invoke({"expression": pattern.strip()})
                        results.append(f"Calculation: {calc_result}")
                        break
                    except Exception as e:
                        logger.error(f"Calculation error: {e}")

        # Extract direct answer
        if results:
            return self._extract_direct_answer_from_results(question, results)
        else:
            return "Unable to gather sufficient information to answer the question"

    def _extract_direct_answer_from_results(self, question: str, results: List[str]) -> str:
        """Extract direct answer from gathered results"""
        combined_text = " ".join(results).lower()

        if "how many" in question.lower():
            numbers = re.findall(r'\b(\d+)\b', combined_text)
            if numbers:
                return numbers[0]

        if "when" in question.lower():
            years = re.findall(r'\b(19|20)\d{2}\b', combined_text)
            if years:
                return years[0]

        if "who" in question.lower():
            names = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', " ".join(results))
            if names:
                return names[0]

        # Return first substantial result
        for result in results:
            if len(result.strip()) > 20:
                sentences = result.split('.')
                for sentence in sentences:
                    if len(sentence.strip()) > 15:
                        return sentence.strip()

        return "Answer requires additional analysis"

    # Compatibility method
    def __call__(self, question: str, task_id: str = None) -> str:
        """Compatibility method for existing code"""
        return self.answer_question(question, task_id)

# Factory function and aliases for compatibility
def create_gaia_agent(provider: str = "openai") -> ComprehensiveGAIAAgent:
    """Factory function to create a comprehensive GAIA agent"""
    return ComprehensiveGAIAAgent(provider=provider)

# Compatibility aliases
GAIAAgent = ComprehensiveGAIAAgent
OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))
ANTHROPIC_AVAILABLE = bool(os.getenv("ANTHROPIC_API_KEY"))
SERPAPI_AVAILABLE = bool(os.getenv('SERPAPI_API_KEY'))
TOOLS_AVAILABLE = True
