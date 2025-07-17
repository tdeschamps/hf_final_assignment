"""
Enhanced GAIA Agent with Multi-Agent Architecture
Following the Master Orchestrator pattern with specialized sub-agents
"""

import os
import json
import time
import logging
import re
from typing import Dict, List, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import uuid

# Import prompts
from prompts import MASTER_ORCHESTRATOR_PROMPT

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

# =============================================================================
# SPECIALIZED AGENTS
# =============================================================================

class WebResearchAgent(BaseAgent):
    """Agent specialized in web research and information gathering"""
    
    def __init__(self):
        super().__init__("WebResearch")
    
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            query = request.input_data.get("query", "")
            num_results = request.input_data.get("num_results", 5)
            
            if not SERPAPI_AVAILABLE:
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning="SerpAPI not available",
                    limitations=["Web search requires SerpAPI key"]
                )
            
            search = GoogleSearch({
                "q": query,
                "api_key": os.getenv('SERPAPI_API_KEY'),
                "num": num_results,
                "hl": "en",
                "gl": "us"
            })
            
            results = search.get_dict()
            
            if "organic_results" not in results:
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning="No search results found"
                )
            
            processed_results = []
            for result in results["organic_results"][:num_results]:
                processed_results.append({
                    "title": result.get("title", ""),
                    "snippet": result.get("snippet", ""),
                    "link": result.get("link", ""),
                    "relevance_score": self._calculate_relevance(query, result.get("snippet", ""))
                })
            
            confidence = min(0.8, len(processed_results) * 0.15)
            
            return self._create_response(
                request, "success",
                data={"results": processed_results, "query": query},
                confidence=confidence,
                reasoning=f"Found {len(processed_results)} relevant search results",
                sources=[r["link"] for r in processed_results],
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Web search failed: {str(e)}",
                execution_time=time.time() - start_time
            )
    
    def _calculate_relevance(self, query: str, snippet: str) -> float:
        """Calculate relevance score between query and snippet"""
        query_words = set(query.lower().split())
        snippet_words = set(snippet.lower().split())
        intersection = query_words.intersection(snippet_words)
        return len(intersection) / max(len(query_words), 1)

class ImageAnalysisAgent(BaseAgent):
    """Agent specialized in image analysis and visual reasoning"""
    
    def __init__(self):
        super().__init__("ImageAnalysis")
    
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            image_path = request.input_data.get("image_path", "")
            
            if not os.path.exists(image_path):
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning=f"Image file not found: {image_path}",
                    execution_time=time.time() - start_time
                )
            
            # Basic image analysis with PIL
            try:
                from PIL import Image
                img = Image.open(image_path)
                
                analysis = {
                    "format": img.format,
                    "mode": img.mode,
                    "size": img.size,
                    "has_transparency": img.mode in ("RGBA", "LA") or "transparency" in img.info,
                    "file_size": os.path.getsize(image_path)
                }
                
                # Enhanced analysis if OpenAI available
                if self.llm and os.getenv("OPENAI_API_KEY"):
                    analysis.update(self._analyze_with_llm(image_path, ""))
                
                confidence = 0.7 if self.llm else 0.4
                
                return self._create_response(
                    request, "success",
                    data=analysis,
                    confidence=confidence,
                    reasoning="Image successfully analyzed",
                    execution_time=time.time() - start_time
                )
                
            except ImportError:
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning="PIL library not available for image analysis",
                    limitations=["Image analysis requires PIL"],
                    execution_time=time.time() - start_time
                )
                
        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Image analysis failed: {str(e)}",
                execution_time=time.time() - start_time
            )
    
    def _analyze_with_llm(self, image_path: str, context: str) -> Dict[str, Any]:
        """Enhanced image analysis using LLM vision capabilities"""
        # This would implement OpenAI Vision API integration
        return {
            "description": "Enhanced analysis would require OpenAI Vision API",
            "objects_detected": [],
            "text_content": "",
            "visual_elements": []
        }

class VideoAnalysisAgent(BaseAgent):
    """Agent specialized in video content analysis"""
    
    def __init__(self):
        super().__init__("VideoAnalysis")
    
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            video_path = request.input_data.get("video_path", "")
            
            if not os.path.exists(video_path):
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning=f"Video file not found: {video_path}"
                )
            
            # Basic video file analysis
            analysis = {
                "file_size": os.path.getsize(video_path),
                "file_extension": os.path.splitext(video_path)[1],
                "processing_status": "basic_analysis_only"
            }
            
            # TODO: Implement video processing with opencv or similar
            
            return self._create_response(
                request, "partial",
                data=analysis,
                confidence=0.3,
                reasoning="Basic video file analysis completed",
                limitations=["Advanced video analysis not implemented"],
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            return self._create_response(
                request, "failed", {"error": str(e)},
                confidence=0.0,
                reasoning=f"Video analysis failed: {str(e)}",
                execution_time=time.time() - start_time
            )

class FileProcessingAgent(BaseAgent):
    """Agent specialized in processing various file formats"""
    
    def __init__(self):
        super().__init__("FileProcessing")
    
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            file_path = request.input_data.get("file_path", "")
            
            if not os.path.exists(file_path):
                return self._create_response(
                    request, "failed", {},
                    confidence=0.0,
                    reasoning=f"File not found: {file_path}"
                )
            
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext in ['.txt', '.md']:
                data = self._process_text_file(file_path)
            elif file_ext == '.json':
                data = self._process_json_file(file_path)
            elif file_ext == '.csv':
                data = self._process_csv_file(file_path)
            elif file_ext == '.pdf':
                data = self._process_pdf_file(file_path)
            else:
                data = self._process_generic_file(file_path)
            
            confidence = 0.8 if data.get("success") else 0.2
            
            return self._create_response(
                request, "success" if data.get("success") else "partial",
                data=data,
                confidence=confidence,
                reasoning=f"Processed {file_ext} file",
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
    """Agent specialized in mathematical calculations and reasoning"""
    
    def __init__(self):
        super().__init__("MathematicalReasoning")
    
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            expression = request.input_data.get("expression", "")
            
            result = self._safe_calculate(expression)
            
            confidence = 0.9 if result.get("success") else 0.1
            
            return self._create_response(
                request, "success" if result.get("success") else "failed",
                data=result,
                confidence=confidence,
                reasoning=result.get("reasoning", "Mathematical calculation"),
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
    """Agent specialized in fact-checking and validation"""
    
    def __init__(self):
        super().__init__("Validation")
    
    def execute(self, request: AgentRequest) -> AgentResponse:
        start_time = time.time()
        
        try:
            claim = request.input_data.get("claim", "")
            evidence = request.input_data.get("evidence", [])
            sources = request.input_data.get("sources", [])
            
            validation_result = self._validate_claim(claim, evidence, sources)
            
            return self._create_response(
                request, "success",
                data=validation_result,
                confidence=validation_result.get("confidence", 0.5),
                reasoning=validation_result.get("reasoning", "Validation completed"),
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
                    response = future.result(timeout=30)
                    results[agent_type] = response
                    
                    # Update context with results for next priority level
                    if response.status == "success":
                        context[f"{agent_type}_results"] = response.data
                        
                except Exception as e:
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
    
    def __init__(self, model_name: str = "gpt-4o-mini"):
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
    
    def process_question(self, question: str, files: List[str] = None, images: List[str] = None) -> GAIAResponse:
        """Main entry point for processing GAIA questions"""
        
        start_time = time.time()
        
        try:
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
            context_parts.append(f"=== {agent_type.upper()} ===")
            context_parts.append(f"Confidence: {response.confidence:.2f}")
            context_parts.append(f"Data: {json.dumps(response.data, indent=2)}")
            context_parts.append(f"Reasoning: {response.reasoning}")
            context_parts.append("")
        
        context_text = "\n".join(context_parts)
        
        prompt = f"""
        {MASTER_ORCHESTRATOR_PROMPT}
        
        Question: {question}
        
        Agent Results:
        {context_text}
        
        Please provide a comprehensive answer to the question based on the agent results.
        Focus on accuracy and cite specific evidence when possible.
        """
        
        try:
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM synthesis error: {e}")
            return self._rule_based_synthesis(question, analysis, responses)
    
    def _rule_based_synthesis(self, question: str, analysis: QuestionAnalysis, responses: Dict[str, AgentResponse]) -> str:
        """Rule-based answer synthesis fallback"""
        
        answer_parts = []
        
        # Prioritize different types of evidence
        if "mathematical_reasoning" in responses and responses["mathematical_reasoning"].status == "success":
            math_data = responses["mathematical_reasoning"].data
            if math_data.get("success"):
                answer_parts.append(f"Mathematical result: {math_data.get('result')}")
        
        if "web_research" in responses and responses["web_research"].status == "success":
            web_data = responses["web_research"].data
            if web_data.get("results"):
                best_result = web_data["results"][0]
                answer_parts.append(f"According to web search: {best_result.get('snippet', '')}")
        
        if "file_processing" in responses and responses["file_processing"].status == "success":
            file_data = responses["file_processing"].data
            if file_data.get("success"):
                answer_parts.append(f"Based on file analysis: {str(file_data.get('content', ''))[:200]}...")
        
        if not answer_parts:
            return "Unable to determine answer from available information"
        
        return " ".join(answer_parts)
    
    def _calculate_confidence(self, responses: Dict[str, AgentResponse]) -> float:
        """Calculate overall confidence score"""
        
        if not responses:
            return 0.0
        
        # Weight different agents
        weights = {
            "mathematical_reasoning": 0.3,
            "web_research": 0.25,
            "file_processing": 0.2,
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

# =============================================================================
# MAIN GAIA AGENT CLASS (for compatibility)
# =============================================================================

class GAIAAgent:
    """Main GAIA Agent class that wraps the Master Orchestrator"""
    
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.orchestrator = MasterOrchestrator(model_name)
        self.model_name = model_name
        logger.info(f"GAIA Agent initialized with model: {model_name}")
    
    def process_question(self, question: str, files: List[str] = None, images: List[str] = None) -> Dict:
        """Process a GAIA question and return formatted response"""
        
        # Handle both string paths and dict formats for compatibility
        file_paths = []
        if files:
            for f in files:
                if isinstance(f, dict):
                    file_paths.append(f.get("path", ""))
                else:
                    file_paths.append(f)  # Assume it's already a path string
        
        # Process with orchestrator
        gaia_response = self.orchestrator.process_question(question, file_paths, images)
        
        # Format response for compatibility
        return {
            "answer": gaia_response.answer,
            "confidence": gaia_response.confidence,
            "reasoning": f"Multi-agent processing completed in {gaia_response.execution_time:.2f}s",
            "evidence": gaia_response.evidence_summary,
            "validation": gaia_response.validation_results,
            "execution_time": gaia_response.execution_time
        }
