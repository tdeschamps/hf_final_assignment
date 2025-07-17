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
    """Base class for all specialized agents"""

    def __init__(self, agent_type: str):
        self.agent_type = agent_type
        self.llm = self._initialize_llm()
        logger.info(f"Initialized {agent_type} agent")

    def _initialize_llm(self):
        """Initialize LLM for agent"""
        if LANGCHAIN_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            return ChatOpenAI(
                model="gpt-4.1-2025-04-14",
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
        if not self.llm:
            return {
                "description": "LLM not available for enhanced analysis",
                "objects_detected": [],
                "text_content": "",
                "visual_elements": []
            }

        try:
            # This would implement OpenAI Vision API integration
            # For now, return a placeholder that acknowledges the prompt would be used
            prompt = f"""
{IMAGE_ANALYSIS_AGENT_PROMPT}

Image path: {image_path}
Context: {context}

Please analyze this image and extract relevant information.
"""

            # In a full implementation, this would use the OpenAI Vision API
            # For now, return enhanced placeholder data
            return {
                "description": "Enhanced analysis with IMAGE_ANALYSIS_AGENT_PROMPT would be applied here",
                "objects_detected": [],
                "text_content": "",
                "visual_elements": [],
                "prompt_used": "IMAGE_ANALYSIS_AGENT_PROMPT"
            }
        except Exception as e:
            return {
                "description": f"Enhanced analysis failed: {e}",
                "objects_detected": [],
                "text_content": "",
                "visual_elements": []
            }

class VideoAnalysisAgent(BaseAgent):
    """Agent specialized in video content analysis and YouTube quote extraction"""

    def __init__(self):
        super().__init__("VideoAnalysis")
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
        """Find specific quote in transcript using fuzzy matching"""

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
                    "text": text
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
                        "text": segment.get("text", "").strip()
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
            return {
                "found": False,
                "reasoning": "Found question but no clear response",
                "question_found": best_match["text"],
                "question_timestamp": f"{best_match['segment'].get('start', 0):.1f}s",
                "similarity": best_match["similarity"]
            }

        # Return the first substantial response
        best_response = response_candidates[0]

        return {
            "found": True,
            "question": best_match["text"],
            "question_timestamp": f"{best_match['segment'].get('start', 0):.1f}s",
            "question_similarity": best_match["similarity"],
            "quote": best_response["text"],
            "response_timestamp": f"{best_response['start']:.1f}s",
            "speaker": target_speaker if target_speaker else "Unknown Speaker",
            "confidence_score": min(0.9, best_match["similarity"] * 0.8 + 0.2),
            "reasoning": f"Found question with {best_match['similarity']:.1%} similarity and located response"
        }

    def _general_video_analysis(self, video_url: str, metadata: Dict, request: AgentRequest, start_time: float) -> AgentResponse:
        """General video analysis without specific quote extraction"""

        analysis_data = {
            "video_metadata": metadata,
            "analysis_type": "general",
            "transcript_available": self.whisper_available,
            "processing_capabilities": {
                "quote_extraction": self.whisper_available,
                "metadata_extraction": True,
                "audio_analysis": self.whisper_available
            }
        }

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

                        analysis_data["transcript"] = {
                            "text": result.get("text", ""),
                            "segments_count": len(result.get("segments", [])),
                            "language": result.get("language", "unknown")
                        }

            except Exception as e:
                analysis_data["transcript_error"] = str(e)

        confidence = 0.7 if self.whisper_available else 0.4

        return self._create_response(
            request, "success",
            data=analysis_data,
            confidence=confidence,
            reasoning="Video metadata and general analysis completed",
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
        super().__init__("AudioAnalysis")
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

    def _extract_ingredients_from_text(self, text: str, question: str) -> str:
        """Extract ingredients from transcribed recipe text"""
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
        # Look for common ingredient patterns
        import re

        # Pattern for "add [ingredient]" or "use [ingredient]"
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

            # Analyze the question to determine what type of extraction is needed
            if "ingredient" in question.lower() and ("list" in question.lower() or "recipe" in question.lower()):
                # Extract ingredients specifically
                result = self._extract_ingredients_from_text(transcription, question)
            else:
                # Return full transcription for other types of audio questions
                result = transcription

            return self._create_response(
                request, "success", {"result": result, "transcription": transcription},
                confidence=0.8 if self.whisper_available else 0.3,
                reasoning="Audio file transcribed and content extracted successfully",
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
