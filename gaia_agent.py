"""
Enhanced GAIA Agent with Multi-Agent Architecture
Following the Master Orchestrator pattern with specialized sub-agents
"""

import os
import json
import time
import logging
import re
import tempfile
import difflib
import importlib.util
from typing import Dict, List, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import uuid

# Import prompts
from prompts import (
    MASTER_ORCHESTRATOR_PROMPT,
    WEB_RESEARCH_AGENT_PROMPT,
    IMAGE_ANALYSIS_AGENT_PROMPT,
    VIDEO_ANALYSIS_AGENT_PROMPT,
    AUDIO_ANALYSIS_AGENT_PROMPT,
    FILE_PROCESSING_AGENT_PROMPT,
    MATHEMATICAL_AGENT_PROMPT,
    FACT_CHECKING_AND_VALIDATION_AGENT_PROMPT
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dependency checking
LANGCHAIN_AVAILABLE = True
try:
    from langchain_openai import ChatOpenAI
    from langchain.schema import HumanMessage
except ImportError:
    LANGCHAIN_AVAILABLE = False
    logger.warning("LangChain not available")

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
    """Base class for all specialized agents with LLM integration"""

    def __init__(self, agent_type: str, agent_prompt: str):
        self.agent_type = agent_type
        self.agent_prompt = agent_prompt
        self.llm = self._initialize_llm()
        self.tools = self._initialize_tools()
        logger.info(f"Initialized {agent_type} agent with LLM: {self.llm is not None}")

    def _initialize_llm(self):
        """Initialize LLM for agent"""
        if LANGCHAIN_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            # Get model from environment variable
            model_name = os.getenv("GAIA_MODEL", "gpt-4.1-2025-04-14")
            return ChatOpenAI(
                model=model_name,
                temperature=0.1,
                api_key=os.getenv("OPENAI_API_KEY")
            )
        return None

    def _initialize_tools(self) -> Dict[str, callable]:
        """Initialize tools available to this agent"""
        return {
            "analyze_text": self._analyze_text_tool,
            "extract_data": self._extract_data_tool,
            "format_output": self._format_output_tool,
            "validate_result": self._validate_result_tool
        }

    def _analyze_text_tool(self, text: str, analysis_type: str = "general") -> Dict[str, Any]:
        """Tool for analyzing text content"""
        return {
            "word_count": len(text.split()),
            "char_count": len(text),
            "analysis_type": analysis_type,
            "key_phrases": self._extract_key_phrases(text)
        }

    def _extract_data_tool(self, content: str, data_type: str = "general") -> Dict[str, Any]:
        """Tool for extracting structured data from content"""
        extracted = {
            "data_type": data_type,
            "extracted_items": [],
            "confidence": 0.7
        }

        if data_type == "numbers":
            numbers = re.findall(r'\d+(?:\.\d+)?', content)
            extracted["extracted_items"] = [float(n) for n in numbers]
        elif data_type == "dates":
            date_patterns = [
                r'\d{4}-\d{2}-\d{2}',
                r'\d{1,2}/\d{1,2}/\d{4}',
                r'[A-Za-z]+ \d{1,2}, \d{4}'
            ]
            dates = []
            for pattern in date_patterns:
                dates.extend(re.findall(pattern, content))
            extracted["extracted_items"] = dates
        elif data_type == "emails":
            emails = re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', content)
            extracted["extracted_items"] = emails

        return extracted

    def _format_output_tool(self, data: Any, format_type: str = "text") -> str:
        """Tool for formatting output data"""
        if format_type == "list":
            if isinstance(data, list):
                return ", ".join(str(item) for item in data)
            else:
                return str(data)
        elif format_type == "json":
            return json.dumps(data, indent=2)
        elif format_type == "clean_text":
            text = str(data)
            # Clean up common formatting issues
            text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
            text = text.strip()
            return text
        else:
            return str(data)

    def _validate_result_tool(self, result: Any, validation_type: str = "general") -> Dict[str, Any]:
        """Tool for validating results"""
        validation = {
            "is_valid": True,
            "confidence": 0.8,
            "issues": [],
            "validation_type": validation_type
        }

        if validation_type == "non_empty":
            if not result or (isinstance(result, str) and not result.strip()):
                validation["is_valid"] = False
                validation["issues"].append("Result is empty")
        elif validation_type == "numeric":
            try:
                float(str(result))
            except (ValueError, TypeError):
                validation["is_valid"] = False
                validation["issues"].append("Result is not numeric")
        elif validation_type == "list_format":
            if not isinstance(result, (list, str)):
                validation["is_valid"] = False
                validation["issues"].append("Result is not in list format")

        return validation

    def _extract_key_phrases(self, text: str, max_phrases: int = 5) -> List[str]:
        """Extract key phrases from text"""
        # Simple key phrase extraction
        words = text.lower().split()
        # Filter out common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'among', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'cannot', 'this', 'that', 'these', 'those'}
        key_words = [word for word in words if len(word) > 3 and word not in stop_words]
        return key_words[:max_phrases]

    def _call_llm_with_prompt(self, user_input: str, context: Dict[str, Any] = None) -> str:
        """Call LLM with agent-specific prompt"""
        if not self.llm:
            return "LLM not available"

        try:
            # Prepare context
            context_str = ""
            if context:
                context_str = f"\n\nContext:\n{json.dumps(context, indent=2)}"

            # Create full prompt
            full_prompt = f"{self.agent_prompt}\n\nUser Request: {user_input}{context_str}"

            messages = [HumanMessage(content=full_prompt)]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return f"LLM processing failed: {str(e)}"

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

# =============================================================================
# SPECIALIZED AGENTS
# =============================================================================

class WebResearchAgent(BaseAgent):
    """Agent specialized in web research and information gathering"""

    def __init__(self):
        super().__init__("WebResearch", WEB_RESEARCH_AGENT_PROMPT)

    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()

        try:
            question = request.input_data.get("question", "")
            query = request.input_data.get("query", "")
            num_results = request.input_data.get("num_results", 5)

            # If no specific query provided, generate one from the question using LLM
            if not query and question:
                query = self._generate_search_query(question)

            if not SERPAPI_AVAILABLE:
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning="SerpAPI not available",
                    limitations=["Web search requires SerpAPI key"]
                )

            # Perform search
            search_results = self._perform_search(query, num_results)
            if not search_results:
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning="No search results found"
                )

            # Enhance results with LLM analysis
            analyzed_results = self._analyze_search_results(question, search_results)

            confidence = min(0.9, len(search_results) * 0.15)

            return self._create_response(
                request, "success",
                data={
                    "results": analyzed_results,
                    "query": query,
                    "original_question": question,
                    "analysis": analyzed_results.get("analysis", {})
                },
                confidence=confidence,
                reasoning=f"Found and analyzed {len(search_results)} relevant search results",
                sources=[r["link"] for r in search_results],
                execution_time=time.time() - start_time
            )

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Web search failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _generate_search_query(self, question: str) -> str:
        """Generate optimal search query using LLM"""
        if not self.llm:
            # Fallback: extract key terms
            return self._extract_search_terms(question)

        try:
            prompt = f"""
            Based on this question, generate an optimal search query for finding relevant information:

            Question: {question}

            Provide only the search query, no explanations.
            """

            query = self._call_llm_with_prompt(prompt)
            return query.strip().strip('"\'')
        except Exception as e:
            logger.warning(f"LLM query generation failed: {e}")
            return self._extract_search_terms(question)

    def _extract_search_terms(self, question: str) -> str:
        """Extract search terms from question (fallback method)"""
        # Remove question words and extract key terms
        question_words = {'what', 'when', 'where', 'who', 'how', 'why', 'is', 'are', 'was', 'were', 'do', 'does', 'did'}
        words = question.lower().split()
        key_terms = [word for word in words if len(word) > 2 and word not in question_words]
        return " ".join(key_terms[:5])  # Limit to 5 terms

    def _perform_search(self, query: str, num_results: int) -> List[Dict[str, Any]]:
        """Perform the actual search using SerpAPI"""
        try:
            search = GoogleSearch({
                "q": query,
                "api_key": os.getenv('SERPAPI_API_KEY'),
                "num": num_results,
                "hl": "en",
                "gl": "us"
            })

            results = search.get_dict()

            if "organic_results" not in results:
                return []

            processed_results = []
            for result in results["organic_results"][:num_results]:
                processed_results.append({
                    "title": result.get("title", ""),
                    "snippet": result.get("snippet", ""),
                    "link": result.get("link", ""),
                    "relevance_score": self._calculate_relevance(query, result.get("snippet", ""))
                })

            return processed_results
        except Exception as e:
            logger.error(f"Search execution failed: {e}")
            return []

    def _analyze_search_results(self, question: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze search results using LLM to extract relevant information"""
        if not self.llm or not results:
            return {"results": results, "analysis": {"method": "basic_ranking"}}

        try:
            # Prepare results for LLM analysis
            results_text = ""
            for i, result in enumerate(results[:3]):  # Analyze top 3 results
                results_text += f"\nResult {i+1}:\nTitle: {result['title']}\nContent: {result['snippet']}\n"

            analysis_prompt = f"""
            Question: {question}

            Search Results:
            {results_text}

            Analyze these search results and provide:
            1. Which result(s) best answer the question
            2. Key facts that answer the question
            3. Confidence level (0-1) in the information found
            4. Any gaps or limitations in the information

            Format your response as structured information.
            """

            analysis_response = self._call_llm_with_prompt(analysis_prompt)

            # Extract key information from analysis
            analysis = {
                "llm_analysis": analysis_response,
                "method": "llm_enhanced",
                "processed_results": len(results)
            }

            return {
                "results": results,
                "analysis": analysis
            }

        except Exception as e:
            logger.warning(f"LLM analysis failed: {e}")
            return {"results": results, "analysis": {"method": "basic_ranking", "error": str(e)}}

    def _calculate_relevance(self, query: str, snippet: str) -> float:
        """Calculate relevance score between query and snippet"""
        if not snippet:
            return 0.0

        query_words = set(query.lower().split())
        snippet_words = set(snippet.lower().split())
        intersection = query_words.intersection(snippet_words)
        return len(intersection) / max(len(query_words), 1)

class ImageAnalysisAgent(BaseAgent):
    """Agent specialized in image analysis and visual reasoning"""

    def __init__(self):
        super().__init__("ImageAnalysis", IMAGE_ANALYSIS_AGENT_PROMPT)

    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()

        try:
            image_path = request.input_data.get("image_path", "")
            question = request.input_data.get("question", "")

            if not os.path.exists(image_path):
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning=f"Image file not found: {image_path}",
                    execution_time=time.time() - start_time
                )

            # Basic image analysis
            basic_analysis = self._perform_basic_image_analysis(image_path)

            # Enhanced analysis with LLM if available
            enhanced_analysis = self._perform_enhanced_image_analysis(image_path, question, basic_analysis)

            # Combine analyses
            final_analysis = {**basic_analysis, **enhanced_analysis}

            confidence = 0.8 if self.llm and enhanced_analysis.get("llm_analysis") else 0.5

            return self._create_response(
                request, "success",
                data=final_analysis,
                confidence=confidence,
                reasoning="Image analysis completed with LLM enhancement" if self.llm else "Basic image analysis completed",
                execution_time=time.time() - start_time
            )

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Image analysis failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _perform_basic_image_analysis(self, image_path: str) -> Dict[str, Any]:
        """Perform basic image analysis without LLM"""
        try:
            from PIL import Image
            img = Image.open(image_path)

            analysis = {
                "format": img.format,
                "mode": img.mode,
                "size": img.size,
                "has_transparency": img.mode in ("RGBA", "LA") or "transparency" in img.info,
                "file_size": os.path.getsize(image_path),
                "analysis_method": "basic_pil"
            }

            # Extract basic visual features
            analysis["visual_features"] = self._extract_visual_features(img)

            return analysis

        except ImportError:
            return {
                "analysis_method": "file_info_only",
                "file_size": os.path.getsize(image_path) if os.path.exists(image_path) else 0,
                "error": "PIL library not available for image analysis"
            }
        except Exception as e:
            return {
                "analysis_method": "failed",
                "error": str(e)
            }

    def _extract_visual_features(self, img) -> Dict[str, Any]:
        """Extract basic visual features from image"""
        try:
            # Convert to RGB if needed
            if img.mode != 'RGB':
                rgb_img = img.convert('RGB')
            else:
                rgb_img = img

            # Basic color analysis
            colors = rgb_img.getcolors(maxcolors=256*256*256)
            if colors:
                dominant_color = max(colors, key=lambda x: x[0])[1]
                color_count = len(colors)
            else:
                dominant_color = None
                color_count = 0

            # Image characteristics
            width, height = img.size
            aspect_ratio = width / height if height > 0 else 0

            return {
                "dominant_color": dominant_color,
                "color_count": color_count,
                "aspect_ratio": round(aspect_ratio, 2),
                "is_grayscale": img.mode in ('L', 'LA'),
                "pixel_count": width * height
            }
        except Exception as e:
            return {"extraction_error": str(e)}

    def _perform_enhanced_image_analysis(self, image_path: str, question: str, basic_analysis: Dict) -> Dict[str, Any]:
        """Perform enhanced image analysis using LLM"""
        if not self.llm:
            return {"enhancement_method": "none", "reason": "LLM not available"}

        try:
            # Prepare context for LLM
            context = {
                "image_path": image_path,
                "basic_analysis": basic_analysis,
                "specific_question": question
            }

            # Create enhanced analysis prompt
            analysis_prompt = f"""
            I need to analyze an image to answer this question: {question}

            Basic image information:
            - Format: {basic_analysis.get('format', 'unknown')}
            - Size: {basic_analysis.get('size', 'unknown')}
            - Mode: {basic_analysis.get('mode', 'unknown')}
            - Analysis focus: {self._determine_analysis_focus(question)}

            Based on this image analysis task, provide:
            1. What specific visual elements should I look for?
            2. What text content might be present?
            3. What objects or scenes might be relevant?
            4. How should I structure the analysis to answer the question?

            Special considerations:
            - If this is chess-related: Focus on board position, piece identification, game state
            - If this involves spatial reasoning: Consider positioning, relationships, patterns
            - If this requires counting: Look for systematic approaches to identify and count elements

            Focus on providing actionable analysis steps that will lead to a complete answer.
            """

            llm_guidance = self._call_llm_with_prompt(analysis_prompt, context)

            # Perform text extraction if relevant
            text_content = self._extract_text_from_image(image_path) if "text" in question.lower() or "read" in question.lower() else ""

            enhanced_analysis = {
                "llm_analysis": llm_guidance,
                "enhancement_method": "llm_guided",
                "text_extraction": text_content,
                "analysis_focus": self._determine_analysis_focus(question)
            }

            # If this is a specific question about image content, try to answer it
            if question and question.strip():
                answer_attempt = self._attempt_image_question_answer(question, basic_analysis, text_content)
                enhanced_analysis["question_answer"] = answer_attempt

            # Add specialized chess analysis if detected
            if enhanced_analysis.get("analysis_focus") == "chess_analysis":
                chess_analysis = self._perform_chess_analysis(question, basic_analysis, text_content)
                enhanced_analysis["chess_analysis"] = chess_analysis

            return enhanced_analysis

        except Exception as e:
            return {
                "enhancement_method": "failed",
                "error": str(e)
            }

    def _get_visual_content_description(self, basic_analysis: Dict, analysis_focus: str, question: str) -> str:
        """Generate detailed visual content description using LLM"""
        if not self.llm:
            return "Visual content analysis not available without LLM"

        try:
            # Create specialized prompts based on analysis focus
            if analysis_focus == "chess_analysis":
                visual_prompt = f"""
                Analyze this chess image based on the following information:
                - Image format: {basic_analysis.get('format', 'unknown')}
                - Image size: {basic_analysis.get('size', 'unknown')}
                - Visual features: {basic_analysis.get('visual_features', {})}

                Question: {question}

                For chess analysis, please describe:
                1. Board orientation and perspective (if identifiable from image properties)
                2. Likely piece arrangement patterns based on visual characteristics
                3. Color distribution that might indicate piece positions
                4. Any text or notation visible that could help understand the position
                5. Overall board state assessment

                Focus on visual elements that would help answer the specific chess question.
                """
            else:
                visual_prompt = f"""
                Analyze this image for the question: {question}

                Image information:
                - Format: {basic_analysis.get('format', 'unknown')}
                - Size: {basic_analysis.get('size', 'unknown')}
                - Visual features: {basic_analysis.get('visual_features', {})}
                - Analysis focus: {analysis_focus}

                Provide a detailed description of what visual elements would be relevant for answering this question.
                """

            description = self._call_llm_with_prompt(visual_prompt)
            return description

        except Exception as e:
            return f"Visual content analysis failed: {str(e)}"

    def _perform_chess_analysis(self, question: str, basic_analysis: Dict, text_content: str) -> Dict[str, Any]:
        """Specialized chess analysis using LLM with chess domain knowledge"""
        if not self.llm:
            return {"analysis_method": "basic", "reason": "LLM not available for chess analysis"}

        try:
            chess_prompt = f"""
            You are analyzing a chess position image to answer this question: {question}

            Available information:
            - Image format: {basic_analysis.get('format', 'unknown')}
            - Image size: {basic_analysis.get('size', 'unknown')}
            - Visual features: {basic_analysis.get('visual_features', {})}
            - Extracted text/notation: "{text_content}"

            For chess analysis, please provide:

            1. BOARD ASSESSMENT:
               - Determine board orientation (White/Black at bottom)
               - Identify overall position characteristics
               - Note any visible notation or coordinates

            2. PIECE ANALYSIS:
               - Systematically analyze each square if possible
               - Identify piece types and colors
               - Look for piece patterns that suggest specific positions

            3. GAME STATE EVALUATION:
               - Assess if any pieces appear to be in check
               - Look for potential checkmate patterns
               - Identify any special positions (castling rights, en passant, etc.)

            4. SPECIFIC QUESTION RESPONSE:
               - Address the exact question asked
               - Provide reasoning based on visual analysis
               - Note any limitations in the analysis

            5. CONFIDENCE ASSESSMENT:
               - Rate confidence in the analysis (0-100%)
               - Identify what elements are clear vs uncertain
               - Suggest what additional information would improve accuracy

            Focus on providing a detailed, systematic analysis that directly answers the question.
            If the image quality or angle makes certain determinations difficult, explicitly note these limitations.
            """

            chess_analysis = self._call_llm_with_prompt(chess_prompt)

            return {
                "method": "specialized_chess_analysis",
                "analysis": chess_analysis,
                "confidence": 0.85,
                "focus_areas": ["board_orientation", "piece_identification", "game_state", "position_analysis"]
            }

        except Exception as e:
            return {
                "method": "failed",
                "error": str(e)
            }

    def _extract_text_from_image(self, image_path: str) -> str:
        """Extract text from image using OCR"""
        try:
            # Try using pytesseract if available
            import pytesseract
            from PIL import Image

            img = Image.open(image_path)
            text = pytesseract.image_to_string(img)
            return text.strip()
        except ImportError:
            return "OCR not available (pytesseract required)"
        except Exception as e:
            return f"Text extraction failed: {str(e)}"

    def _determine_analysis_focus(self, question: str) -> str:
        """Determine what the analysis should focus on based on the question"""
        question_lower = question.lower()

        if any(word in question_lower for word in ["chess", "board", "piece", "king", "queen", "knight", "bishop", "rook", "pawn", "checkmate", "move", "position"]):
            return "chess_analysis"
        elif any(word in question_lower for word in ["text", "read", "writing", "words"]):
            return "text_extraction"
        elif any(word in question_lower for word in ["chart", "graph", "data", "number"]):
            return "data_visualization"
        elif any(word in question_lower for word in ["object", "thing", "item", "what is"]):
            return "object_recognition"
        elif any(word in question_lower for word in ["color", "colours"]):
            return "color_analysis"
        else:
            return "general_analysis"

    def _attempt_image_question_answer(self, question: str, basic_analysis: Dict, text_content: str) -> str:
        """Attempt to answer a specific question about the image"""
        if not self.llm:
            return "Cannot answer specific questions without LLM"

        try:
            # Determine analysis focus to customize the approach
            analysis_focus = self._determine_analysis_focus(question)

            # Get visual content description
            visual_description = self._get_visual_content_description(basic_analysis, analysis_focus, question)

            answer_prompt = f"""
            Question about an image: {question}

            Available image information:
            - Basic analysis: {json.dumps(basic_analysis, indent=2)}
            - Extracted text: "{text_content}"
            - Visual content analysis: {visual_description}
            - Analysis focus: {analysis_focus}

            Based on this comprehensive information, provide a direct answer to the question.
            If this is a chess-related question, focus on board position, piece identification, and game state analysis.
            If the information is insufficient, explain what additional analysis would be needed.
            """

            answer = self._call_llm_with_prompt(answer_prompt)
            return answer

        except Exception as e:
            return f"Could not generate answer: {str(e)}"

class VideoAnalysisAgent(BaseAgent):
    """Agent specialized in video content analysis and YouTube quote extraction"""

    def __init__(self):
        super().__init__("VideoAnalysis", VIDEO_ANALYSIS_AGENT_PROMPT)
        self.supported_platforms = ["youtube", "local_file"]

        # Check for video processing dependencies
        self.yt_dlp_available = self._check_yt_dlp()
        self.whisper_available = self._check_whisper()

    def _check_yt_dlp(self) -> bool:
        """Check if yt-dlp is available for YouTube downloads"""
        try:
            import importlib.util
            spec = importlib.util.find_spec("yt_dlp")
            return spec is not None
        except ImportError:
            logger.warning("yt-dlp not available for YouTube video processing")
            return False

    def _check_whisper(self) -> bool:
        """Check if Whisper is available for transcription"""
        try:
            import importlib.util
            spec = importlib.util.find_spec("whisper")
            return spec is not None
        except ImportError:
            logger.warning("Whisper not available for audio transcription")
            return False

    def _analyze_video_content_with_llm(self, metadata: Dict, transcript: str, question: str) -> Dict[str, Any]:
        """Analyze video content using LLM for enhanced understanding"""
        if not self.llm:
            return {"analysis_method": "basic", "reason": "LLM not available"}

        try:
            analysis_prompt = f"""
            Video metadata: {metadata}
            Transcript: {transcript[:3000]}...  # Truncate for context window

            Question: {question}

            Please analyze this video content and:
            1. Provide a comprehensive summary of the video
            2. Extract key topics and themes discussed
            3. Identify speakers or participants if mentioned
            4. Answer the specific question if possible
            5. Highlight any relevant quotes or important statements

            Focus on providing actionable insights from the video content.
            """

            analysis_result = self._call_llm_with_prompt(analysis_prompt)

            return {
                "analysis_method": "llm_enhanced",
                "llm_analysis": analysis_result,
                "confidence": 0.85
            }

        except Exception as e:
            return {
                "analysis_method": "failed",
                "error": str(e)
            }

    def _enhance_quote_extraction_with_llm(self, transcript: str, target_question: str, found_segments: List[Dict]) -> Dict[str, Any]:
        """Use LLM to improve quote extraction accuracy"""
        if not self.llm or not found_segments:
            return {}

        try:
            # Prepare context with found segments
            segments_text = "\n".join([
                f"Timestamp {seg.get('timestamp', 'unknown')}: {seg.get('text', '')}"
                for seg in found_segments[:5]  # Limit to first 5 matches
            ])

            enhancement_prompt = f"""
            Target question: {target_question}

            Found transcript segments:
            {segments_text}

            Please help improve the quote extraction by:
            1. Identifying which segment best matches the target question
            2. Determining if there's a clear answer or response
            3. Providing the most relevant quote that answers the question
            4. Assessing the accuracy of the match (0-100%)

            Return the best quote and explanation of why it matches.
            """

            enhancement_result = self._call_llm_with_prompt(enhancement_prompt)

            return {
                "llm_enhancement": enhancement_result,
                "enhanced": True
            }

        except Exception as e:
            return {"enhancement_error": str(e)}

    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()

        try:
            input_data = request.input_data
            context = request.context.get("query_context", {})

            # Determine if this is a YouTube URL or local file
            if isinstance(input_data, str) and ("youtube.com" in input_data or "youtu.be" in input_data):
                return self._process_youtube_video(input_data, context, request, start_time)
            elif isinstance(input_data, dict) and "video_path" in input_data:
                return self._process_local_video(input_data["video_path"], context, request, start_time)
            else:
                # Handle legacy format
                video_path = input_data.get("video_path", input_data if isinstance(input_data, str) else "")

                if "youtube.com" in video_path or "youtu.be" in video_path:
                    return self._process_youtube_video(video_path, context, request, start_time)
                else:
                    return self._process_local_video(video_path, context, request, start_time)

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Video analysis failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _process_youtube_video(self, video_url: str, context: Dict, request: AgentRequest, start_time: float) -> AgentResponse:
        """Process YouTube video with specialized quote extraction"""

        if not self.yt_dlp_available:
            return self._create_response(
                request, "failed", {},
                confidence=0.0,
                reasoning="yt-dlp required for YouTube video processing",
                limitations=["Install yt-dlp: pip install yt-dlp"],
                execution_time=time.time() - start_time
            )

        try:
            import yt_dlp
            import tempfile
            import os

            # Extract video metadata
            with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
                info = ydl.extract_info(video_url, download=False)

                video_metadata = {
                    "title": info.get("title", "Unknown"),
                    "duration": info.get("duration", 0),
                    "uploader": info.get("uploader", "Unknown"),
                    "upload_date": info.get("upload_date", "Unknown"),
                    "view_count": info.get("view_count", 0),
                    "video_id": info.get("id", "")
                }

            # Check if this is a quote extraction request
            if context.get("type") == "specific_quote":
                return self._extract_specific_quote(video_url, context, video_metadata, request, start_time)
            else:
                return self._general_video_analysis(video_url, video_metadata, request, start_time)

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"YouTube video processing failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _extract_specific_quote(self, video_url: str, context: Dict, metadata: Dict, request: AgentRequest, start_time: float) -> AgentResponse:
        """Extract specific quotes from YouTube video"""

        target_question = context.get("target_question", "")
        target_speaker = context.get("speaker", "")

        if not self.whisper_available:
            return self._create_response(
                request, "failed", {},
                confidence=0.0,
                reasoning="Whisper required for quote extraction",
                limitations=["Install whisper: pip install openai-whisper"],
                execution_time=time.time() - start_time
            )

        try:
            import yt_dlp
            import whisper
            import tempfile
            import difflib

            # Download audio only
            with tempfile.TemporaryDirectory() as temp_dir:
                audio_path = os.path.join(temp_dir, "audio.mp3")

                ydl_opts = {
                    'format': 'bestaudio/best',
                    'outtmpl': audio_path.replace('.mp3', '.%(ext)s'),
                    'quiet': True
                }

                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([video_url])

                # Find the actual audio file (extension might differ)
                audio_files = [f for f in os.listdir(temp_dir) if f.startswith("audio")]
                if not audio_files:
                    raise Exception("Failed to download audio")

                actual_audio_path = os.path.join(temp_dir, audio_files[0])

                # Transcribe with Whisper
                model = whisper.load_model("base")  # Use base model for speed
                result = model.transcribe(actual_audio_path, verbose=False)

                # Extract quotes
                quote_result = self._find_quote_in_transcript(
                    result, target_question, target_speaker, metadata
                )

                confidence = 0.8 if quote_result.get("found") else 0.1

                return self._create_response(
                    request, "success" if quote_result.get("found") else "partial",
                    data={
                        "video_metadata": metadata,
                        "quote_extraction": quote_result,
                        "transcript_available": True
                    },
                    confidence=confidence,
                    reasoning=quote_result.get("reasoning", "Quote extraction completed"),
                    sources=[video_url],
                    execution_time=time.time() - start_time
                )

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Quote extraction failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _find_quote_in_transcript(self, transcript_result: Dict, target_question: str, target_speaker: str, metadata: Dict) -> Dict:
        """Find specific quote in transcript using fuzzy matching enhanced with LLM"""

        import difflib

        segments = transcript_result.get("segments", [])
        if not segments:
            return {
                "found": False,
                "reasoning": "No transcript segments available"
            }

        # Find question segments using fuzzy matching
        question_matches = []
        for i, segment in enumerate(segments):
            text = segment.get("text", "").strip()

            # Calculate similarity
            similarity = difflib.SequenceMatcher(
                None,
                target_question.lower(),
                text.lower()
            ).ratio()

            if similarity > 0.6:  # 60% similarity threshold
                question_matches.append({
                    "segment_index": i,
                    "segment": segment,
                    "similarity": similarity,
                    "text": text,
                    "timestamp": f"{segment.get('start', 0):.1f}s"
                })

        if not question_matches:
            # Try partial matching for key phrases
            key_words = target_question.lower().split()
            for i, segment in enumerate(segments):
                text = segment.get("text", "").lower()
                matches = sum(1 for word in key_words if word in text)
                if matches >= len(key_words) * 0.5:  # At least 50% of words match
                    question_matches.append({
                        "segment_index": i,
                        "segment": segment,
                        "similarity": matches / len(key_words),
                        "text": segment.get("text", "").strip(),
                        "timestamp": f"{segment.get('start', 0):.1f}s"
                    })

        if not question_matches:
            return {
                "found": False,
                "reasoning": f"Target question '{target_question}' not found in transcript",
                "transcript_length": len(segments),
                "search_attempted": True
            }

        # Sort by similarity and find responses
        question_matches.sort(key=lambda x: x["similarity"], reverse=True)

        # Use LLM to enhance quote extraction if available
        llm_enhancement = self._enhance_quote_extraction_with_llm(
            transcript_result.get("text", ""), target_question, question_matches
        )

        best_match = question_matches[0]

        # Find response in subsequent segments
        response_candidates = []
        start_index = best_match["segment_index"] + 1

        # Look at next 5 segments for responses
        for i in range(start_index, min(start_index + 5, len(segments))):
            response_segment = segments[i]
            response_text = response_segment.get("text", "").strip()

            if len(response_text) > 3:  # Meaningful response
                response_candidates.append({
                    "text": response_text,
                    "start": response_segment.get("start", 0),
                    "end": response_segment.get("end", 0),
                    "segment_index": i
                })

        if not response_candidates:
            result = {
                "found": False,
                "reasoning": "Found question but no clear response",
                "question_found": best_match["text"],
                "question_timestamp": best_match["timestamp"],
                "similarity": best_match["similarity"]
            }
        else:
            # Return the first substantial response
            best_response = response_candidates[0]

            result = {
                "found": True,
                "question": best_match["text"],
                "question_timestamp": best_match["timestamp"],
                "question_similarity": best_match["similarity"],
                "quote": best_response["text"],
                "response_timestamp": f"{best_response['start']:.1f}s",
                "speaker": target_speaker if target_speaker else "Unknown Speaker",
                "confidence_score": min(0.9, best_match["similarity"] * 0.8 + 0.2),
                "reasoning": f"Found question with {best_match['similarity']:.1%} similarity and located response"
            }

        # Add LLM enhancement if available
        if llm_enhancement:
            result["llm_enhancement"] = llm_enhancement

        return result

    def _general_video_analysis(self, video_url: str, metadata: Dict, request: AgentRequest, start_time: float) -> AgentResponse:
        """General video analysis with LLM enhancement"""

        analysis_data = {
            "video_metadata": metadata,
            "analysis_type": "general",
            "transcript_available": self.whisper_available,
            "processing_capabilities": {
                "quote_extraction": self.whisper_available,
                "metadata_extraction": True,
                "audio_analysis": self.whisper_available,
                "llm_analysis": bool(self.llm)
            }
        }

        transcript_text = ""

        # If Whisper is available, extract basic transcript
        if self.whisper_available:
            try:
                import yt_dlp
                import whisper
                import tempfile

                with tempfile.TemporaryDirectory() as temp_dir:
                    audio_path = os.path.join(temp_dir, "audio.mp3")

                    ydl_opts = {
                        'format': 'bestaudio/best',
                        'outtmpl': audio_path.replace('.mp3', '.%(ext)s'),
                        'quiet': True
                    }

                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([video_url])

                    audio_files = [f for f in os.listdir(temp_dir) if f.startswith("audio")]
                    if audio_files:
                        actual_audio_path = os.path.join(temp_dir, audio_files[0])

                        model = whisper.load_model("base")
                        result = model.transcribe(actual_audio_path, verbose=False)

                        transcript_text = result.get("text", "")
                        analysis_data["transcript"] = {
                            "text": transcript_text,
                            "segments_count": len(result.get("segments", [])),
                            "language": result.get("language", "unknown")
                        }

            except Exception as e:
                analysis_data["transcript_error"] = str(e)

        # Enhance with LLM analysis if available
        if self.llm and transcript_text:
            question = request.input_data.get("question", "Please analyze this video content")
            llm_analysis = self._analyze_video_content_with_llm(metadata, transcript_text, question)
            analysis_data["llm_analysis"] = llm_analysis

        confidence = 0.85 if (self.llm and transcript_text) else (0.7 if self.whisper_available else 0.4)

        return self._create_response(
            request, "success",
            data=analysis_data,
            confidence=confidence,
            reasoning="Video metadata and enhanced analysis completed with LLM insights" if self.llm else "Video metadata and general analysis completed",
            sources=[video_url],
            execution_time=time.time() - start_time
        )

    def _process_local_video(self, video_path: str, context: Dict, request: AgentRequest, start_time: float) -> AgentResponse:
        """Process local video file"""

        if not os.path.exists(video_path):
            return self._create_response(
                request, "failed", {},
                confidence=0.0,
                reasoning=f"Video file not found: {video_path}",
                execution_time=time.time() - start_time
            )

        # Basic video file analysis
        analysis = {
            "file_size": os.path.getsize(video_path),
            "file_extension": os.path.splitext(video_path)[1],
            "processing_status": "local_file_analysis"
        }

        # Enhanced analysis if Whisper is available
        if self.whisper_available and context.get("type") == "specific_quote":
            try:
                import whisper

                model = whisper.load_model("base")
                result = model.transcribe(video_path, verbose=False)

                target_question = context.get("target_question", "")
                target_speaker = context.get("speaker", "")

                quote_result = self._find_quote_in_transcript(
                    result, target_question, target_speaker, {"title": os.path.basename(video_path)}
                )

                analysis["quote_extraction"] = quote_result
                confidence = 0.7 if quote_result.get("found") else 0.3

            except Exception as e:
                analysis["transcription_error"] = str(e)
                confidence = 0.2
        else:
            confidence = 0.3

        return self._create_response(
            request, "success" if confidence > 0.5 else "partial",
            data=analysis,
            confidence=confidence,
            reasoning="Local video file analysis completed",
            limitations=["Advanced video analysis requires additional dependencies"] if not self.whisper_available else [],
            execution_time=time.time() - start_time
        )

class AudioAnalysisAgent(BaseAgent):
    """Agent specialized in audio file analysis and speech processing"""

    def __init__(self):
        super().__init__("AudioAnalysis", AUDIO_ANALYSIS_AGENT_PROMPT)
        self.supported_formats = [".mp3", ".wav", ".m4a", ".ogg", ".flac"]

        # Check for audio processing dependencies
        self.whisper_available = self._check_whisper()

    def _check_whisper(self) -> bool:
        """Check if OpenAI Whisper is available for audio transcription"""
        try:
            import whisper
            return True
        except ImportError:
            logger.warning("OpenAI Whisper not available for audio transcription")
            return False

    def _check_audio_format(self, file_path: str) -> bool:
        """Check if the file format is supported for audio processing"""
        return any(file_path.lower().endswith(fmt) for fmt in self.supported_formats)

    def _transcribe_audio(self, file_path: str) -> str:
        """Transcribe audio file using Whisper"""
        if not self.whisper_available:
            return "ERROR: Whisper not available for audio transcription"

        try:
            import whisper

            # Load Whisper model (using base model for balance of speed/accuracy)
            model = whisper.load_model("base")

            # Transcribe the audio
            result = model.transcribe(file_path)

            return result["text"]

        except Exception as e:
            logger.error(f"Audio transcription failed: {e}")
            return f"ERROR: Audio transcription failed - {e}"

    def _analyze_transcription_with_llm(self, transcription: str, question: str) -> Dict[str, Any]:
        """Analyze transcription using LLM to extract specific information"""
        if not self.llm:
            return {"analysis_method": "basic", "reason": "LLM not available"}

        try:
            analysis_prompt = f"""
            Audio transcription: {transcription}

            Question about the audio: {question}

            Please analyze this transcription and:
            1. Extract the specific information requested in the question
            2. If it's about ingredients, list them alphabetically and comma-separated
            3. If it's about a recipe, identify the main components
            4. Provide a confidence score for your extraction

            Focus on direct extraction of the requested information.
            """

            analysis_result = self._call_llm_with_prompt(analysis_prompt)

            return {
                "analysis_method": "llm_enhanced",
                "llm_analysis": analysis_result,
                "confidence": 0.8
            }

        except Exception as e:
            return {
                "analysis_method": "failed",
                "error": str(e)
            }

    def _extract_ingredients_from_text(self, text: str, question: str) -> str:
        """Extract ingredients from transcribed recipe text"""
        # Use LLM if available for better extraction
        if self.llm:
            try:
                ingredient_prompt = f"""
                Recipe transcription: {text}
                Question: {question}

                Extract only the ingredient names (no measurements) from this recipe transcription.
                Return them as a comma-separated list, alphabetically sorted.
                Only include actual food ingredients, not cooking actions or utensils.

                Example format: "flour, sugar, eggs, butter"
                """

                result = self._call_llm_with_prompt(ingredient_prompt)
                # Clean up the result
                result = result.strip().strip('"\'')
                return result

            except Exception as e:
                logger.warning(f"LLM ingredient extraction failed: {e}")
                # Fall back to basic extraction

        # Basic extraction method (fallback)
        return self._basic_ingredient_extraction(text)

    def _basic_ingredient_extraction(self, text: str) -> str:
        """Basic ingredient extraction without LLM"""
        # Common ingredient keywords to help identify ingredients
        ingredient_indicators = [
            "cup", "cups", "teaspoon", "teaspoons", "tablespoon", "tablespoons",
            "pound", "pounds", "ounce", "ounces", "gram", "grams", "liter", "liters",
            "pinch", "dash", "handful", "bunch", "clove", "cloves", "piece", "pieces"
        ]

        # Split text into sentences and words
        sentences = text.split('.')
        ingredients = set()

        for sentence in sentences:
            words = sentence.lower().split()

            # Look for measurement indicators that usually precede ingredients
            for i, word in enumerate(words):
                if any(indicator in word for indicator in ingredient_indicators):
                    # Look for the ingredient name after measurements
                    for j in range(i + 1, min(i + 4, len(words))):
                        potential_ingredient = words[j].strip(',').strip()
                        # Filter out common non-ingredient words
                        if (len(potential_ingredient) > 2 and
                            potential_ingredient not in ['and', 'or', 'of', 'the', 'a', 'an', 'to', 'for', 'in', 'with']):
                            # Clean up the ingredient name
                            clean_ingredient = potential_ingredient.replace(',', '').replace(';', '')
                            if clean_ingredient:
                                ingredients.add(clean_ingredient)

        # Additional parsing for direct mentions of ingredients
        # Pattern for "add [ingredient]" or "use [ingredient]"
        import re
        action_pattern = r'\b(?:add|use|include|mix|combine|with)\s+(?:some\s+)?(?:fresh\s+)?(?:ripe\s+)?([a-zA-Z\s]+?)(?:\s+(?:and|or|,)|\.|$)'
        matches = re.findall(action_pattern, text.lower())

        for match in matches:
            clean_match = match.strip()
            if len(clean_match) > 2 and clean_match not in ['and', 'or', 'the', 'a', 'an']:
                ingredients.add(clean_match)

        # Convert to sorted list and return as comma-separated string
        ingredient_list = sorted(list(ingredients))

        # If no ingredients found, try a simpler approach
        if not ingredient_list:
            # Look for food-related words
            food_words = []
            words = text.lower().split()
            for word in words:
                word = word.strip('.,!?()[]{}')
                if (len(word) > 3 and
                    not word.isdigit() and
                    word not in ['this', 'that', 'with', 'from', 'make', 'recipe', 'need', 'want']):
                    food_words.append(word)

            # Take unique food words and sort
            ingredient_list = sorted(list(set(food_words)))

        return ", ".join(ingredient_list) if ingredient_list else "No ingredients could be extracted from the audio"

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute audio analysis task"""
        start_time = time.time()

        try:
            question = request.input_data.get("question", "")
            file_path = request.input_data.get("file_path", "")

            logger.info(f"Processing audio file: {file_path}")

            # Check if file format is supported
            if not self._check_audio_format(file_path):
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning="File format not supported for audio analysis",
                    limitations=["Only supports: " + ", ".join(self.supported_formats)],
                    execution_time=time.time() - start_time
                )

            # Transcribe the audio
            transcription = self._transcribe_audio(file_path)

            if transcription.startswith("ERROR"):
                return self._create_response(
                    request, "failed", {"error": transcription},
                    confidence=0.0,
                    reasoning="Audio transcription failed",
                    limitations=["Whisper dependency required for audio processing"],
                    execution_time=time.time() - start_time
                )

            # Analyze with LLM if available
            llm_analysis = self._analyze_transcription_with_llm(transcription, question)

            # Determine what type of extraction is needed and perform it
            if "ingredient" in question.lower() and ("list" in question.lower() or "recipe" in question.lower()):
                # Extract ingredients specifically
                result = self._extract_ingredients_from_text(transcription, question)
            else:
                # For other questions, try to answer using LLM or return transcription
                if self.llm:
                    try:
                        answer_prompt = f"""
                        Audio transcription: {transcription}
                        Question: {question}

                        Based on the transcription, provide a direct answer to the question.
                        """
                        result = self._call_llm_with_prompt(answer_prompt)
                    except Exception:
                        result = transcription
                else:
                    result = transcription

            confidence = 0.9 if self.llm and llm_analysis.get("analysis_method") == "llm_enhanced" else 0.7

            return self._create_response(
                request, "success",
                {
                    "result": result,
                    "transcription": transcription,
                    "llm_analysis": llm_analysis,
                    "processing_method": "whisper + llm" if self.llm else "whisper_only"
                },
                confidence=confidence,
                reasoning="Audio file transcribed and analyzed with LLM enhancement" if self.llm else "Audio file transcribed successfully",
                limitations=[] if self.whisper_available else ["Advanced audio analysis requires Whisper"],
                execution_time=time.time() - start_time
            )

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Audio analysis failed: {str(e)}",
                execution_time=time.time() - start_time
            )


class FileProcessingAgent(BaseAgent):
    """Agent specialized in processing various file formats with LLM enhancement"""

    def __init__(self):
        super().__init__("FileProcessing", FILE_PROCESSING_AGENT_PROMPT)

    def _analyze_content_with_llm(self, content: str, file_type: str, question: str = "") -> Dict[str, Any]:
        """Analyze file content using LLM for enhanced insights"""
        if not self.llm:
            return {"analysis_method": "basic", "reason": "LLM not available"}

        try:
            # Customize prompt based on file type
            if file_type in ['.xlsx', '.xls']:
                analysis_prompt = f"""
                Excel file content analysis:
                {content[:2000]}

                Question: {question if question else "Please analyze this Excel data"}

                Please analyze this Excel file and:
                1. Summarize the structure (sheets, columns, data types)
                2. Extract key numerical data and patterns
                3. Identify any calculations or formulas that might be relevant
                4. Answer the specific question using the available data
                5. Note any limitations in the analysis due to data availability

                Focus on extracting actionable insights from the tabular data.
                """
            elif file_type == '.csv':
                analysis_prompt = f"""
                CSV data analysis:
                {content[:2000]}

                Question: {question if question else "Please analyze this CSV data"}

                Please analyze this CSV data and:
                1. Identify the data structure and column relationships
                2. Extract statistical insights and patterns
                3. Answer the specific question using the data
                4. Suggest calculations or operations that might be relevant

                Focus on data-driven insights.
                """
            else:
                analysis_prompt = f"""
                File type: {file_type}
                Content: {content[:2000]}...  # Truncate for context window

                Question: {question if question else "Please analyze this file content"}

                Please analyze this file content and:
                1. Summarize the main content and purpose
                2. Extract key information and data points
                3. Identify any patterns or insights
                4. Answer the specific question if provided
                5. Suggest potential use cases or applications

                Provide actionable insights and structured analysis.
                """

            analysis_result = self._call_llm_with_prompt(analysis_prompt)

            return {
                "analysis_method": "llm_enhanced",
                "llm_analysis": analysis_result,
                "confidence": 0.85
            }

        except Exception as e:
            return {
                "analysis_method": "failed",
                "error": str(e)
            }

    def _extract_structured_data_with_llm(self, content: str, data_type: str) -> Dict[str, Any]:
        """Extract structured data using LLM"""
        if not self.llm:
            return {}

        try:
            # Customize extraction based on data type
            if data_type in ['.xlsx', '.xls']:
                extraction_prompt = f"""
                Excel data content: {content[:1500]}

                Please extract and analyze this Excel data:
                1. Identify all numerical values and their context
                2. Calculate sums, averages, or other relevant statistics
                3. Extract key data relationships and patterns
                4. Identify any formulas or calculations that should be performed
                5. Provide specific answers to any numerical questions

                Focus on providing precise numerical results and calculations.
                """
            elif data_type == '.csv':
                extraction_prompt = f"""
                CSV data content: {content[:1500]}

                Please extract structured information from this CSV:
                1. Identify data types and statistical summaries
                2. Calculate relevant aggregations (sums, counts, averages)
                3. Extract patterns and insights
                4. Provide specific numerical answers if applicable

                Focus on data analysis and calculations.
                """
            else:
                extraction_prompt = f"""
                Data type: {data_type}
                Content: {content[:1500]}

                Please extract structured information from this {data_type} content:
                1. Main entities or records
                2. Key attributes and values
                3. Relationships between data points
                4. Data quality assessment
                5. Statistical summary if applicable

                Format the response as structured data.
                """

            extraction_result = self._call_llm_with_prompt(extraction_prompt)

            return {
                "llm_extraction": extraction_result,
                "extracted": True
            }

        except Exception as e:
            return {"extraction_error": str(e)}

    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()

        try:
            file_path = request.input_data.get("file_path", "")
            question = request.input_data.get("question", "")

            if not os.path.exists(file_path):
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning=f"File not found: {file_path}",
                    execution_time=time.time() - start_time
                )

            file_ext = os.path.splitext(file_path)[1].lower()

            # Process file based on type
            if file_ext in ['.txt', '.md']:
                data = self._process_text_file(file_path)
            elif file_ext == '.json':
                data = self._process_json_file(file_path)
            elif file_ext == '.csv':
                data = self._process_csv_file(file_path)
            elif file_ext in ['.xlsx', '.xls']:
                data = self._process_excel_file(file_path)
            elif file_ext == '.pdf':
                data = self._process_pdf_file(file_path)
            else:
                data = self._process_generic_file(file_path)

            # Enhance with LLM analysis if available and successful
            if self.llm and data.get("success") and data.get("content"):
                llm_analysis = self._analyze_content_with_llm(
                    data["content"], file_ext, question
                )
                data["llm_analysis"] = llm_analysis

                # Additional structured extraction for certain file types
                if file_ext in ['.csv', '.json', '.xlsx', '.xls']:
                    structured_extraction = self._extract_structured_data_with_llm(
                        str(data.get("content", ""))[:1000], file_ext
                    )
                    if structured_extraction:
                        data["structured_extraction"] = structured_extraction

            confidence = 0.9 if (self.llm and data.get("success")) else (0.8 if data.get("success") else 0.2)

            return self._create_response(
                request, "success" if data.get("success") else "partial",
                data=data,
                confidence=confidence,
                reasoning=f"Processed {file_ext} file with LLM enhancement" if self.llm else f"Processed {file_ext} file",
                execution_time=time.time() - start_time
            )

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"File processing failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _process_text_file(self, file_path: str) -> Dict[str, Any]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return {
            "success": True,
            "content": content,
            "char_count": len(content),
            "line_count": content.count('\n') + 1,
            "word_count": len(content.split())
        }

    def _process_json_file(self, file_path: str) -> Dict[str, Any]:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {
            "success": True,
            "data": data,
            "structure": self._analyze_json_structure(data)
        }

    def _process_csv_file(self, file_path: str) -> Dict[str, Any]:
        try:
            import pandas as pd
            df = pd.read_csv(file_path)
            return {
                "success": True,
                "rows": df.shape[0],
                "columns": df.shape[1],
                "column_names": list(df.columns),
                "sample_data": df.head().to_dict(),
                "data_types": df.dtypes.to_dict()
            }
        except ImportError:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()[:10]
            return {
                "success": False,
                "content": ''.join(lines),
                "note": "pandas not available, showing first 10 lines"
            }

    def _process_excel_file(self, file_path: str) -> Dict[str, Any]:
        """Process Excel files (.xlsx, .xls)"""
        try:
            import pandas as pd

            # Try to read the Excel file
            # First, try to read all sheets to get an overview
            excel_file = pd.ExcelFile(file_path)
            sheet_names = excel_file.sheet_names

            result = {
                "success": True,
                "file_type": "excel",
                "sheet_names": sheet_names,
                "total_sheets": len(sheet_names),
                "sheets_data": {}
            }

            # Process each sheet (limit to first 3 sheets to avoid overwhelming)
            for sheet_name in sheet_names[:3]:
                try:
                    df = pd.read_excel(file_path, sheet_name=sheet_name)
                    sheet_data = {
                        "rows": df.shape[0],
                        "columns": df.shape[1],
                        "column_names": list(df.columns),
                        "data_types": df.dtypes.astype(str).to_dict(),
                        "sample_data": df.head(5).to_dict('records') if not df.empty else [],
                        "summary_stats": {}
                    }

                    # Add summary statistics for numeric columns
                    numeric_cols = df.select_dtypes(include=['number']).columns
                    if len(numeric_cols) > 0:
                        sheet_data["summary_stats"] = df[numeric_cols].describe().to_dict()

                    # Store the actual data for LLM processing (limited to avoid memory issues)
                    if df.shape[0] <= 1000:  # Only store full data for smaller datasets
                        sheet_data["full_data"] = df.to_dict('records')

                    result["sheets_data"][sheet_name] = sheet_data

                except Exception as sheet_error:
                    result["sheets_data"][sheet_name] = {
                        "error": f"Could not process sheet: {str(sheet_error)}"
                    }

            # Create a summary content for LLM analysis
            content_summary = f"Excel file with {len(sheet_names)} sheet(s): {', '.join(sheet_names)}\n"
            for sheet_name, sheet_data in result["sheets_data"].items():
                if "error" not in sheet_data:
                    content_summary += f"\nSheet '{sheet_name}': {sheet_data['rows']} rows, {sheet_data['columns']} columns\n"
                    content_summary += f"Columns: {', '.join(sheet_data['column_names'])}\n"
                    if sheet_data.get("sample_data"):
                        content_summary += f"Sample data: {str(sheet_data['sample_data'][:2])}\n"

            result["content"] = content_summary
            return result

        except ImportError:
            return {
                "success": False,
                "error": "pandas not available for Excel processing",
                "note": "Install pandas and openpyxl to process Excel files: pip install pandas openpyxl"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Excel processing failed: {str(e)}",
                "file_path": file_path
            }

    def _process_pdf_file(self, file_path: str) -> Dict[str, Any]:
        try:
            import PyPDF2
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                text = ""
                for page in reader.pages[:3]:  # First 3 pages
                    text += page.extract_text()
            return {
                "success": True,
                "content": text,
                "page_count": len(reader.pages),
                "char_count": len(text)
            }
        except ImportError:
            return {
                "success": False,
                "note": "PyPDF2 not available for PDF processing"
            }

    def _process_generic_file(self, file_path: str) -> Dict[str, Any]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return {
                "success": True,
                "content": content[:1000],  # First 1000 chars
                "note": "Generic text processing"
            }
        except UnicodeDecodeError:
            return {
                "success": False,
                "note": "Binary file - cannot process as text",
                "file_size": os.path.getsize(file_path)
            }

    def _analyze_json_structure(self, data: Any, max_depth: int = 3) -> Dict[str, Any]:
        """Analyze JSON structure"""
        if max_depth <= 0:
            return {"type": "max_depth_reached"}

        if isinstance(data, dict):
            return {
                "type": "object",
                "keys": list(data.keys())[:10],  # First 10 keys
                "key_count": len(data)
            }
        elif isinstance(data, list):
            return {
                "type": "array",
                "length": len(data),
                "sample_element": self._analyze_json_structure(data[0], max_depth-1) if data else None
            }
        else:
            return {"type": type(data).__name__}

class MathematicalReasoningAgent(BaseAgent):
    """Agent specialized in mathematical calculations and reasoning with LLM enhancement"""

    def __init__(self):
        super().__init__("MathematicalReasoning", MATHEMATICAL_AGENT_PROMPT)

    def _analyze_math_problem_with_llm(self, problem: str) -> Dict[str, Any]:
        """Analyze mathematical problem using LLM for step-by-step solution"""
        if not self.llm:
            return {"analysis_method": "basic", "reason": "LLM not available"}

        try:
            math_prompt = f"""
            Mathematical problem: {problem}

            Please solve this mathematical problem step by step:
            1. Identify the type of problem (algebra, arithmetic, calculus, etc.)
            2. Break down the problem into smaller steps
            3. Show the solution process clearly
            4. Provide the final answer
            5. Verify the solution if possible

            Be precise and show all work clearly.
            """

            analysis_result = self._call_llm_with_prompt(math_prompt)

            return {
                "analysis_method": "llm_enhanced",
                "llm_solution": analysis_result,
                "confidence": 0.9
            }

        except Exception as e:
            return {
                "analysis_method": "failed",
                "error": str(e)
            }

    def _solve_word_problem_with_llm(self, word_problem: str) -> Dict[str, Any]:
        """Solve word problems using LLM"""
        if not self.llm:
            return {}

        try:
            word_problem_prompt = f"""
            Word problem: {word_problem}

            Please solve this word problem:
            1. Extract the mathematical information from the text
            2. Identify what we need to find
            3. Set up the mathematical equation(s)
            4. Solve step by step
            5. Interpret the result in the context of the problem

            Show clear reasoning for each step.
            """

            solution_result = self._call_llm_with_prompt(word_problem_prompt)

            return {
                "word_problem_solution": solution_result,
                "solved": True
            }

        except Exception as e:
            return {"word_problem_error": str(e)}

    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()

        try:
            expression = request.input_data.get("expression", "")
            problem_type = request.input_data.get("type", "calculation")

            # Handle different types of mathematical problems
            if problem_type == "word_problem" or len(expression.split()) > 10:
                # Likely a word problem - use LLM for comprehensive solution
                llm_solution = self._solve_word_problem_with_llm(expression)

                # Also try basic calculation if there's a clear expression
                basic_result = None
                if any(op in expression for op in ['+', '-', '*', '/', '=']):
                    basic_result = self._safe_calculate(expression)

                confidence = 0.85 if llm_solution.get("solved") else 0.3

                return self._create_response(
                    request, "success" if llm_solution.get("solved") else "partial",
                    data={
                        "llm_solution": llm_solution,
                        "basic_calculation": basic_result,
                        "problem_type": "word_problem"
                    },
                    confidence=confidence,
                    reasoning="Word problem solved with LLM assistance" if llm_solution.get("solved") else "Attempted word problem solution",
                    execution_time=time.time() - start_time
                )
            else:
                # Direct mathematical expression
                basic_result = self._safe_calculate(expression)

                # Enhance with LLM analysis
                llm_analysis = self._analyze_math_problem_with_llm(expression)

                confidence = 0.95 if (basic_result.get("success") and self.llm) else (0.9 if basic_result.get("success") else 0.1)

                return self._create_response(
                    request, "success" if basic_result.get("success") else "failed",
                    data={
                        "calculation_result": basic_result,
                        "llm_analysis": llm_analysis,
                        "problem_type": "calculation"
                    },
                    confidence=confidence,
                    reasoning=basic_result.get("reasoning", "Mathematical calculation with LLM enhancement"),
                    execution_time=time.time() - start_time
                )

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Mathematical reasoning failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _safe_calculate(self, expression: str) -> Dict[str, Any]:
        """Safely evaluate mathematical expressions"""
        try:
            # Clean expression
            cleaned = re.sub(r'[^0-9+\-*/.() ]', '', expression)

            if not cleaned.strip():
                return {
                    "success": False,
                    "reasoning": "No valid mathematical expression found"
                }

            # Safe evaluation with restricted namespace
            allowed_names = {
                "__builtins__": {},
                "abs": abs, "round": round, "min": min, "max": max,
                "sum": sum, "pow": pow, "divmod": divmod,
            }

            result = eval(cleaned, allowed_names, {})

            return {
                "success": True,
                "expression": expression,
                "cleaned_expression": cleaned,
                "result": result,
                "reasoning": f"Evaluated: {cleaned} = {result}"
            }

        except Exception as e:
            return {
                "success": False,
                "expression": expression,
                "error": str(e),
                "reasoning": f"Could not evaluate expression: {str(e)}"
            }

class ValidationAgent(BaseAgent):
    """Agent specialized in fact-checking and validation with LLM enhancement"""

    def __init__(self):
        super().__init__("Validation", FACT_CHECKING_AND_VALIDATION_AGENT_PROMPT)

    def _validate_claim_with_llm(self, claim: str, evidence: List[str], sources: List[str]) -> Dict[str, Any]:
        """Use LLM for comprehensive fact-checking and validation"""
        if not self.llm:
            return {"analysis_method": "basic", "reason": "LLM not available"}

        try:
            # Prepare evidence and sources context
            evidence_text = "\n".join([f"Evidence {i+1}: {ev}" for i, ev in enumerate(evidence)])
            sources_text = "\n".join([f"Source {i+1}: {src}" for i, src in enumerate(sources)])

            validation_prompt = f"""
            Claim to validate: {claim}

            Available evidence:
            {evidence_text}

            Sources:
            {sources_text}

            Please perform a comprehensive fact-check analysis:
            1. Assess the validity of the claim based on provided evidence
            2. Identify any contradictions or supporting information
            3. Evaluate the credibility of sources
            4. Determine if more evidence is needed
            5. Provide a confidence score (0-100%) for the claim's validity
            6. Suggest additional verification steps if needed

            Be thorough and objective in your analysis.
            """

            validation_result = self._call_llm_with_prompt(validation_prompt)

            return {
                "analysis_method": "llm_enhanced",
                "llm_validation": validation_result,
                "confidence": 0.85
            }

        except Exception as e:
            return {
                "analysis_method": "failed",
                "error": str(e)
            }

    def _cross_reference_with_llm(self, claim: str, multiple_sources: List[str]) -> Dict[str, Any]:
        """Cross-reference claim across multiple sources using LLM"""
        if not self.llm or len(multiple_sources) < 2:
            return {}

        try:
            sources_analysis_prompt = f"""
            Claim: {claim}

            Multiple sources to analyze:
            {chr(10).join([f"Source {i+1}: {src}" for i, src in enumerate(multiple_sources)])}

            Please cross-reference this claim across all sources:
            1. Compare how each source addresses the claim
            2. Identify agreements and discrepancies
            3. Assess the reliability of each source
            4. Determine the overall consensus
            5. Flag any potential biases or inconsistencies

            Provide a comprehensive cross-reference analysis.
            """

            cross_ref_result = self._call_llm_with_prompt(sources_analysis_prompt)

            return {
                "cross_reference_analysis": cross_ref_result,
                "sources_compared": len(multiple_sources)
            }

        except Exception as e:
            return {"cross_reference_error": str(e)}

    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()

        try:
            claim = request.input_data.get("claim", "")
            evidence = request.input_data.get("evidence", [])
            sources = request.input_data.get("sources", [])

            # Basic validation
            basic_validation = self._validate_claim(claim, evidence, sources)

            # Enhanced LLM validation
            llm_validation = self._validate_claim_with_llm(claim, evidence, sources)

            # Cross-reference analysis if multiple sources
            cross_reference = self._cross_reference_with_llm(claim, sources)

            # Combine results for final assessment
            final_confidence = basic_validation.get("confidence", 0.5)
            if llm_validation.get("analysis_method") == "llm_enhanced":
                # Weight LLM analysis more heavily
                final_confidence = (final_confidence * 0.3) + (llm_validation.get("confidence", 0.5) * 0.7)

            validation_result = {
                **basic_validation,
                "llm_validation": llm_validation,
                "final_confidence": final_confidence,
                "enhanced_analysis": bool(self.llm)
            }

            if cross_reference:
                validation_result["cross_reference"] = cross_reference

            return self._create_response(
                request, "success",
                data=validation_result,
                confidence=final_confidence,
                reasoning="Comprehensive validation with LLM fact-checking" if self.llm else "Basic validation completed",
                sources=sources,
                execution_time=time.time() - start_time
            )

        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Validation failed: {str(e)}",
                execution_time=time.time() - start_time
            )

    def _validate_claim(self, claim: str, evidence: List[str], sources: List[str]) -> Dict[str, Any]:
        """Validate a claim against available evidence"""

        # Simple validation logic
        validation_score = 0.5  # Default neutral

        if evidence:
            # Check if claim keywords appear in evidence
            claim_words = set(claim.lower().split())
            evidence_text = " ".join(evidence).lower()

            matching_words = sum(1 for word in claim_words if word in evidence_text)
            validation_score = min(0.9, 0.3 + (matching_words / len(claim_words)) * 0.6)

        if sources:
            # Boost confidence if we have sources
            validation_score = min(0.95, validation_score + len(sources) * 0.05)

        status = "validated" if validation_score > 0.7 else "questionable" if validation_score < 0.4 else "uncertain"

        return {
            "claim": claim,
            "confidence": validation_score,
            "status": status,
            "evidence_count": len(evidence),
            "source_count": len(sources),
            "reasoning": f"Validation based on {len(evidence)} evidence items and {len(sources)} sources"
        }

# =============================================================================
# TASK PLANNER AND EXECUTION ENGINE
# =============================================================================

class TaskPlanner:
    """Plans task execution based on question analysis"""

    def __init__(self):
        self.priority_map = {
            "file_processing": 1,
            "audio_analysis": 1,
            "image_analysis": 2,
            "video_analysis": 2,
            "web_research": 3,
            "mathematical_reasoning": 4,
            "validation": 5
        }

    def analyze_question(self, question: str, files: List[str] = None, images: List[str] = None) -> QuestionAnalysis:
        """Analyze question to determine required capabilities"""

        question_lower = question.lower()

        # Detect requirements
        requires_web_search = any(word in question_lower for word in [
            "search", "find", "look up", "latest", "current", "recent", "news"
        ])

        requires_math = (
            any(word in question_lower for word in [
                "calculate", "compute", "sum", "average", "percentage", "ratio", "math", "formula"
            ]) or
            # Also detect simple arithmetic patterns
            any(op in question for op in ["+", "-", "*", "/", "×", "÷"]) or
            # Detect number patterns that suggest math
            bool(re.search(r'\d+\s*[\+\-\*\/×÷]\s*\d+', question))
        )

        # Question type classification
        if "what" in question_lower and "is" in question_lower:
            question_type = "factual"
        elif requires_math:
            question_type = "mathematical"
        elif "compare" in question_lower or "difference" in question_lower:
            question_type = "comparison"
        elif "analyze" in question_lower or "explain" in question_lower:
            question_type = "analytical"
        else:
            question_type = "general"

        # Complexity scoring
        complexity_indicators = [
            len(question.split()) > 20,
            question.count('?') > 1,
            requires_math,
            requires_web_search,
            bool(files),
            bool(images)
        ]
        complexity_score = sum(complexity_indicators) / len(complexity_indicators)

        # Extract key entities (simple approach)
        key_entities = [word for word in question.split()
                       if len(word) > 3 and word.isalpha()
                       and word.lower() not in ["what", "when", "where", "who", "how", "why"]][:5]

        return QuestionAnalysis(
            question_type=question_type,
            requires_web_search=requires_web_search,
            has_images=bool(images),
            has_videos=bool(files and any(f.endswith(('.mp4', '.avi', '.mov')) for f in files)),
            has_files=bool(files),
            requires_math=requires_math,
            complexity_score=complexity_score,
            key_entities=key_entities,
            expected_answer_format="text"
        )

    def create_execution_plan(self, analysis: QuestionAnalysis, question: str, files: List[str] = None, images: List[str] = None) -> ExecutionPlan:
        """Create execution plan based on analysis"""

        plan = ExecutionPlan(tasks=[])

        # Add tasks based on requirements
        if analysis.has_files and files:
            for file_path in files:
                # Check if this is an audio file
                audio_extensions = ['.mp3', '.wav', '.m4a', '.ogg', '.flac']
                if any(file_path.lower().endswith(ext) for ext in audio_extensions):
                    plan.add_task("audio_analysis",
                                 priority=self.priority_map["audio_analysis"],
                                 file_path=file_path)
                else:
                    plan.add_task("file_processing",
                                 priority=self.priority_map["file_processing"],
                                 file_path=file_path)

        if analysis.has_images and images:
            for image_path in images:
                plan.add_task("image_analysis",
                             priority=self.priority_map["image_analysis"],
                             image_path=image_path)

        if analysis.requires_web_search:
            plan.add_task("web_research",
                         priority=self.priority_map["web_research"],
                         query=" ".join(analysis.key_entities))

        if analysis.requires_math:
            # Extract mathematical expression from question
            math_expression = self._extract_math_expression(question)
            plan.add_task("mathematical_reasoning",
                         priority=self.priority_map["mathematical_reasoning"],
                         expression=math_expression)

        # Always add validation
        plan.add_task("validation",
                     priority=self.priority_map["validation"])

        return plan

    def _extract_math_expression(self, question: str) -> str:
        """Extract mathematical expression from question"""
        import re

        # Look for arithmetic patterns
        math_patterns = [
            r'\d+\s*[\+\-\*\/×÷]\s*\d+',  # Simple arithmetic
            r'what\s+is\s+(\d+\s*[\+\-\*\/×÷]\s*\d+)',  # "What is X + Y"
            r'calculate\s+(\d+\s*[\+\-\*\/×÷]\s*\d+)',  # "Calculate X + Y"
        ]

        for pattern in math_patterns:
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                if match.groups():
                    return match.group(1)
                else:
                    return match.group(0)

        # If no pattern found, return the question
        return question

class ExecutionEngine:
    """Coordinates execution of specialized agents"""

    def __init__(self):
        self.agents = {
            "web_research": WebResearchAgent(),
            "image_analysis": ImageAnalysisAgent(),
            "video_analysis": VideoAnalysisAgent(),
            "audio_analysis": AudioAnalysisAgent(),
            "file_processing": FileProcessingAgent(),
            "mathematical_reasoning": MathematicalReasoningAgent(),
            "validation": ValidationAgent()
        }

        self._executor = None

    @property
    def executor(self):
        """Lazy initialization of ThreadPoolExecutor"""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=4)
        return self._executor

    def execute_plan(self, plan: ExecutionPlan, question: str, context: Dict[str, Any] = None) -> Dict[str, AgentResponse]:
        """Execute the task plan and return agent responses"""

        results = {}
        context = context or {}

        # Execute tasks by priority
        for priority in plan.get_priorities():
            priority_tasks = plan.get_tasks_by_priority(priority)

            # Submit tasks for this priority level
            futures = {}
            for task in priority_tasks:
                agent_type = task["agent_type"]

                if agent_type not in self.agents:
                    logger.warning(f"Unknown agent type: {agent_type}")
                    continue

                # Create agent request
                request = AgentRequest(
                    task_id=str(uuid.uuid4()),
                    task_type=agent_type,
                    input_data=self._prepare_input_data(task, question, context),
                    context=context,
                    priority=priority
                )

                # Submit task
                future = self.executor.submit(self.agents[agent_type].execute, request)
                futures[agent_type] = future

            # Collect results for this priority level
            for agent_type, future in futures.items():
                try:
                    # Set timeout based on agent type - some agents need more time
                    if agent_type == "image_analysis":
                        timeout = 120  # 2 minutes for image analysis
                        logger.info(f"Using extended timeout of {timeout}s for image analysis")
                    elif agent_type in ["video_analysis", "audio_analysis"]:
                        timeout = 180  # 3 minutes for video/audio analysis
                        logger.info(f"Using extended timeout of {timeout}s for {agent_type}")
                    else:
                        timeout = 60  # 1 minute for other agents

                    response = future.result(timeout=timeout)
                    results[agent_type] = response

                    # Update context with results for next priority level
                    if response.status == "success":
                        context[f"{agent_type}_results"] = response.data

                except Exception as e:
                    if "TimeoutError" in str(type(e)):
                        logger.error(f"Agent {agent_type} timed out after {timeout}s")
                    logger.error(f"Agent {agent_type} failed: {e}")
                    results[agent_type] = AgentResponse(
                        agent_type=agent_type,
                        task_id="",
                        status="failed",
                        confidence=0.0,
                        data={"error": str(e)},
                        reasoning=f"Agent execution failed: {str(e)}",
                        sources=[],
                        limitations=[],
                        execution_time=0.0
                    )

        return results

    def _prepare_input_data(self, task: Dict[str, Any], question: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare input data for agent based on task"""

        base_data = {
            "question": question,
            "context": context
        }

        # Add task-specific data
        if "file_path" in task:
            base_data["file_path"] = task["file_path"]

        if "image_path" in task:
            base_data["image_path"] = task["image_path"]

        if "query" in task:
            base_data["query"] = task["query"]

        if "expression" in task:
            base_data["expression"] = task["expression"]

        return base_data

# =============================================================================
# MASTER ORCHESTRATOR
# =============================================================================

class MasterOrchestrator:
    """Master Orchestrator that coordinates all specialized agents"""

    def __init__(self, model_name: str = "gpt-4.1-2025-04-14"):
        self.model_name = model_name
        self.planner = TaskPlanner()
        self.execution_engine = ExecutionEngine()

        # Initialize LLM for final reasoning
        if LANGCHAIN_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            self.llm = ChatOpenAI(
                model=model_name,
                temperature=0.1,
                api_key=os.getenv("OPENAI_API_KEY")
            )
        else:
            self.llm = None
            logger.warning("LLM not available for orchestrator")

        logger.info("Master Orchestrator initialized")

    def process_question(self, question: str, files: List[str] = None, images: List[str] = None, video_urls: List[str] = None) -> GAIAResponse:
        """Main entry point for processing GAIA questions"""

        start_time = time.time()

        try:
            # Check if this is a video quote extraction query
            if self._is_video_quote_query(question, video_urls):
                return self._process_video_quote_query(question, video_urls[0] if video_urls else None)

            # Standard processing
            # Step 1: Analyze question
            analysis = self.planner.analyze_question(question, files, images)
            logger.info(f"Question analysis completed: {analysis.question_type}, complexity: {analysis.complexity_score:.2f}")

            # Step 2: Create execution plan
            plan = self.planner.create_execution_plan(analysis, question, files, images)
            logger.info(f"Execution plan created with {len(plan.tasks)} tasks")

            # Step 3: Execute plan
            agent_responses = self.execution_engine.execute_plan(plan, question)
            logger.info(f"Plan execution completed, {len(agent_responses)} agent responses")

            # Step 4: Synthesize final answer
            final_answer = self._synthesize_answer(question, analysis, agent_responses)

            # Step 5: Validate and score confidence
            confidence = self._calculate_confidence(agent_responses)
            validation_results = self._get_validation_summary(agent_responses)

            execution_time = time.time() - start_time

            return GAIAResponse(
                answer=final_answer,
                confidence=confidence,
                validation_results=validation_results,
                evidence_summary=self._create_evidence_summary(agent_responses),
                execution_time=execution_time
            )

        except Exception as e:
            logger.error(f"Master orchestrator error: {e}")
            return GAIAResponse(
                answer=f"Error processing question: {str(e)}",
                confidence=0.0,
                validation_results={"error": str(e)},
                evidence_summary={},
                execution_time=time.time() - start_time
            )

    def _synthesize_answer(self, question: str, analysis: QuestionAnalysis, responses: Dict[str, AgentResponse]) -> str:
        """Synthesize final answer from agent responses"""

        # Collect successful responses
        successful_responses = {k: v for k, v in responses.items() if v.status == "success"}

        if not successful_responses:
            return "Unable to generate answer due to agent failures"

        # Use LLM for synthesis if available
        if self.llm:
            return self._llm_synthesis(question, analysis, successful_responses)
        else:
            return self._rule_based_synthesis(question, analysis, successful_responses)

    def _llm_synthesis(self, question: str, analysis: QuestionAnalysis, responses: Dict[str, AgentResponse]) -> str:
        """Use LLM to synthesize answer"""

        # Prepare context
        context_parts = []

        for agent_type, response in responses.items():
            context_parts.append(f"=== {agent_type.upper()} AGENT ===")
            context_parts.append(f"Status: {response.status}")
            context_parts.append(f"Confidence: {response.confidence:.2f}")
            context_parts.append(f"Key Data: {json.dumps(response.data, indent=2)}")
            context_parts.append(f"Reasoning: {response.reasoning}")
            if response.sources:
                context_parts.append(f"Sources: {', '.join(response.sources)}")
            context_parts.append("")

        context_text = "\n".join(context_parts)

        prompt = f"""
{MASTER_ORCHESTRATOR_PROMPT}

QUESTION TO ANSWER:
{question}

AGENT FINDINGS:
{context_text}

Based on the agent findings above, extract and output ONLY the precise answer to the question. No explanations, no reasoning, no additional text - just the exact answer GAIA expects.
"""

        try:
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            # Clean up the response to ensure it's just the answer
            answer = response.content.strip()

            # Remove common prefixes that might be added despite instructions
            prefixes_to_remove = [
                "The answer is: ",
                "Answer: ",
                "Based on the analysis: ",
                "According to the findings: ",
                "The result is: "
            ]

            for prefix in prefixes_to_remove:
                if answer.lower().startswith(prefix.lower()):
                    answer = answer[len(prefix):].strip()

            return answer
        except Exception as e:
            logger.error(f"LLM synthesis error: {e}")
            return self._rule_based_synthesis(question, analysis, responses)

    def _rule_based_synthesis(self, question: str, analysis: QuestionAnalysis, responses: Dict[str, AgentResponse]) -> str:
        """Rule-based answer synthesis fallback"""

        # Prioritize agents by confidence and relevance
        sorted_responses = sorted(
            [(k, v) for k, v in responses.items() if v.status == "success"],
            key=lambda x: x[1].confidence,
            reverse=True
        )

        # Extract direct answers based on agent type and confidence
        for agent_type, response in sorted_responses:

            if agent_type == "mathematical_reasoning":
                math_data = response.data
                if math_data.get("success") and "result" in math_data:
                    return str(math_data["result"])

            elif agent_type == "audio_analysis":
                audio_data = response.data
                if "result" in audio_data:
                    # Audio analysis often contains the direct answer
                    result = str(audio_data["result"]).strip()
                    if result and not result.startswith("ERROR"):
                        return result

            elif agent_type == "file_processing":
                file_data = response.data
                if file_data.get("success"):
                    # Look for specific content that might be the answer
                    content = file_data.get("content", "")
                    if isinstance(content, str) and len(content.strip()) < 200:
                        return content.strip()

            elif agent_type == "web_research":
                web_data = response.data
                if web_data.get("results"):
                    # Extract the most relevant snippet
                    best_result = web_data["results"][0]
                    snippet = best_result.get("snippet", "")
                    if snippet:
                        # Try to extract a specific answer from the snippet
                        lines = snippet.split(".")
                        for line in lines:
                            if len(line.strip()) < 100 and line.strip():
                                return line.strip()
                        return snippet[:100].strip() + "..."

        # If no specific answer found, return error message
        return "Unable to determine answer from available information"

    def _calculate_confidence(self, responses: Dict[str, AgentResponse]) -> float:
        """Calculate overall confidence score"""

        if not responses:
            return 0.0

        # Weight different agents
        weights = {
            "mathematical_reasoning": 0.3,
            "web_research": 0.25,
            "file_processing": 0.2,
            "audio_analysis": 0.25,
            "image_analysis": 0.15,
            "validation": 0.1
        }

        weighted_confidence = 0.0
        total_weight = 0.0

        for agent_type, response in responses.items():
            weight = weights.get(agent_type, 0.1)
            if response.status == "success":
                weighted_confidence += response.confidence * weight
            total_weight += weight

        return weighted_confidence / max(total_weight, 1.0)

    def _get_validation_summary(self, responses: Dict[str, AgentResponse]) -> Dict[str, Any]:
        """Get validation summary from agent responses"""

        validation_summary = {
            "total_agents": len(responses),
            "successful_agents": sum(1 for r in responses.values() if r.status == "success"),
            "failed_agents": sum(1 for r in responses.values() if r.status == "failed"),
            "agent_details": {}
        }

        for agent_type, response in responses.items():
            validation_summary["agent_details"][agent_type] = {
                "status": response.status,
                "confidence": response.confidence,
                "limitations": response.limitations
            }

        return validation_summary

    def _create_evidence_summary(self, responses: Dict[str, AgentResponse]) -> Dict[str, Any]:
        """Create evidence summary from agent responses"""

        evidence = {
            "sources": [],
            "data_points": [],
            "reasoning_chain": []
        }

        for agent_type, response in responses.items():
            if response.status == "success":
                evidence["sources"].extend(response.sources)
                evidence["data_points"].append({
                    "agent": agent_type,
                    "confidence": response.confidence,
                    "key_data": response.data
                })
                evidence["reasoning_chain"].append(f"{agent_type}: {response.reasoning}")

        return evidence

    def _is_video_quote_query(self, question: str, video_urls: List[str] = None) -> bool:
        """Detect if this is a video quote extraction query"""
        question_lower = question.lower()

        # Check for quote extraction patterns
        quote_patterns = [
            "what does",
            "say in response to",
            "responds to",
            "reply to",
            "answer to",
            "quote",
            "dialogue"
        ]

        has_quote_pattern = any(pattern in question_lower for pattern in quote_patterns)
        has_video_url = bool(video_urls and any("youtube.com" in url or "youtu.be" in url for url in video_urls))

        return has_quote_pattern and has_video_url

    def _process_video_quote_query(self, question: str, video_url: str) -> GAIAResponse:
        """Process video quote extraction queries"""
        start_time = time.time()

        try:
            # Parse the query to extract components
            query_components = self._parse_quote_query(question)

            # Create specialized video analysis request
            video_request = AgentRequest(
                task_id=f"video_quote_{uuid.uuid4()}",
                task_type="specific_quote",
                input_data=video_url,
                context={
                    "query_context": {
                        "type": "specific_quote",
                        "target_question": query_components.get("target_question", ""),
                        "speaker": query_components.get("speaker", ""),
                        "response_type": "dialogue_response"
                    }
                }
            )

            # Execute video analysis
            video_agent = self.execution_engine.agents.get("video_analysis")
            if not video_agent:
                return GAIAResponse(
                    answer="Video analysis agent not available",
                    confidence=0.0,
                    validation_results={"error": "Video agent unavailable"},
                    evidence_summary={},
                    execution_time=time.time() - start_time
                )

            video_response = video_agent.execute(video_request)

            # Format the answer
            if video_response.status == "success":
                quote_data = video_response.data.get("quote_extraction", {})
                if quote_data.get("found"):
                    answer = self._format_quote_answer(quote_data, query_components)
                    confidence = quote_data.get("confidence_score", 0.7)
                else:
                    answer = f"Could not find the requested quote in the video. {quote_data.get('reasoning', '')}"
                    confidence = 0.1
            else:
                answer = f"Video processing failed: {video_response.reasoning}"
                confidence = 0.0

            # Create validation summary
            validation_results = {
                "video_processed": video_response.status == "success",
                "quote_found": quote_data.get("found", False) if video_response.status == "success" else False,
                "processing_method": "youtube_transcript_analysis",
                "confidence_breakdown": {
                    "video_access": 0.9 if video_response.status == "success" else 0.0,
                    "transcript_quality": quote_data.get("confidence_score", 0.0) if video_response.status == "success" else 0.0,
                    "quote_matching": quote_data.get("question_similarity", 0.0) if video_response.status == "success" else 0.0
                }
            }

            # Create evidence summary
            evidence_summary = {
                "sources": [video_url],
                "video_metadata": video_response.data.get("video_metadata", {}),
                "processing_details": {
                    "agent_type": "video_analysis",
                    "query_type": "specific_quote",
                    "target_components": query_components
                }
            }

            return GAIAResponse(
                answer=answer,
                confidence=confidence,
                validation_results=validation_results,
                evidence_summary=evidence_summary,
                execution_time=time.time() - start_time
            )

        except Exception as e:
            logger.error(f"Video quote processing error: {e}")
            return GAIAResponse(
                answer=f"Error processing video quote query: {str(e)}",
                confidence=0.0,
                validation_results={"error": str(e)},
                evidence_summary={},
                execution_time=time.time() - start_time
            )

    def _parse_quote_query(self, question: str) -> Dict[str, str]:
        """Extract key components from quote-seeking questions"""
        import re

        # Example: "What does Teal'c say in response to 'Isn't that hot?'"
        components = {}

        # Extract speaker name
        speaker_patterns = [
            r'what does ([^\\s]+) say',
            r'([^\\s]+) says?',
            r'([^\\s]+) responds?'
        ]

        for pattern in speaker_patterns:
            match = re.search(pattern, question.lower())
            if match:
                components["speaker"] = match.group(1).title()
                break

        # Extract target question/phrase in quotes
        quote_patterns = [
            r'["\']([^"\']+)["\']',
            r'"([^"]+)"',
            r"'([^']+)'"
        ]

        for pattern in quote_patterns:
            match = re.search(pattern, question)
            if match:
                components["target_question"] = match.group(1)
                break

        # Extract response context
        if "in response to" in question.lower():
            components["query_type"] = "response_quote"
        elif "says" in question.lower():
            components["query_type"] = "general_quote"
        else:
            components["query_type"] = "unknown"

        return components

    def _format_quote_answer(self, quote_data: Dict, query_components: Dict) -> str:
        """Format the extracted quote into a proper answer"""

        speaker = query_components.get("speaker", "Speaker")
        target_question = query_components.get("target_question", "the question")
        response_quote = quote_data.get("quote", "")
        timestamp = quote_data.get("response_timestamp", "unknown time")

        if query_components.get("query_type") == "response_quote":
            answer = f'In response to "{target_question}", {speaker} says: "{response_quote}"'
        else:
            answer = f'{speaker} says: "{response_quote}"'

        if timestamp != "unknown time":
            answer += f" (at {timestamp})"

        # Add confidence information if available
        question_similarity = quote_data.get("question_similarity", 0)
        if question_similarity > 0:
            answer += f" [Question match: {question_similarity:.1%}]"

        return answer

# =============================================================================
# MAIN GAIA AGENT CLASS (for compatibility)
# =============================================================================

class GAIAAgent:
    """Main GAIA Agent class that wraps the Master Orchestrator"""

    def __init__(self, model_name: str = "gpt-4.1-2025-04-14"):
        self.orchestrator = MasterOrchestrator(model_name)
        self.model_name = model_name
        logger.info(f"GAIA Agent initialized with model: {model_name}")

    def process_question(self, question: str, files: List[str] = None, images: List[str] = None, video_urls: List[str] = None) -> Dict:
        """Process a GAIA question and return formatted response"""

        # Handle both string paths and dict formats for compatibility
        file_paths = []
        if files:
            for f in files:
                if isinstance(f, dict):
                    file_paths.append(f.get("path", ""))
                else:
                    file_paths.append(f)  # Assume it's already a path string

        # Extract video URLs from files if they contain YouTube links
        if not video_urls:
            video_urls = []

        # Check if any files are actually video URLs
        if files:
            for f in files:
                file_str = f if isinstance(f, str) else str(f)
                if "youtube.com" in file_str or "youtu.be" in file_str:
                    video_urls.append(file_str)

        # Process with orchestrator
        gaia_response = self.orchestrator.process_question(question, file_paths, images, video_urls)

        # Format response for compatibility
        return {
            "answer": gaia_response.answer,
            "confidence": gaia_response.confidence,
            "reasoning": f"Multi-agent processing completed in {gaia_response.execution_time:.2f}s",
            "evidence": gaia_response.evidence_summary,
            "validation": gaia_response.validation_results,
            "execution_time": gaia_response.execution_time
        }
