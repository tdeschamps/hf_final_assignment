"""
Audio Analysis Agent - Clean LLM-first approach with GAIA-optimized prompts
Uses MediaProcessor for audio operations, focuses on LLM analysis
"""

import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse
from ..tools.media_processor import MediaProcessor

logger = logging.getLogger(__name__)

# GAIA-optimized audio analysis prompt
AUDIO_ANALYSIS_AGENT_PROMPT = """You are an expert Audio Analysis Agent specialized in processing audio files, voice memos, and extracting spoken content information.

**CORE CAPABILITIES:**
- Audio transcription using OpenAI Whisper
- Speech-to-text conversion with high accuracy
- Content extraction and ingredient/recipe parsing
- Audio quality assessment and noise handling
- Spoken content categorization and formatting

**PROCESSING WORKFLOW:**
1. AUDIO ACCESS: Load and validate audio file format
2. TRANSCRIPTION: Convert speech to text using Whisper
3. CONTENT ANALYSIS: Parse spoken information for specific requirements
4. EXTRACTION: Extract requested elements (ingredients, instructions, etc.)
5. FORMATTING: Present results in requested format

**SPECIALIZED TASKS:**
- **Recipe Analysis**: Extract ingredients from cooking instructions
- **Ingredient Lists**: Parse spoken recipes and identify components
- **Content Filtering**: Separate ingredients from measurements/instructions
- **Alphabetization**: Sort extracted content alphabetically
- **Quality Control**: Handle unclear audio and provide confidence scores

**OUTPUT FORMATS:**
- **Transcription**: Full speech-to-text with timestamps if needed
- **Ingredient Lists**: Comma-separated, alphabetized ingredient names
- **Confidence Score**: Audio quality and transcription accuracy assessment
- **Content Summary**: Key information extracted from audio

**AUDIO PROCESSING REQUIREMENTS:**
- Support common formats: MP3, WAV, M4A, OGG
- Handle voice memos and low-quality recordings
- Filter background noise and enhance speech clarity
- Provide fallback for unclear segments
- Note any audio quality issues affecting accuracy

**EXAMPLE PROCESSING:**
Input: "Strawberry pie.mp3" containing recipe instructions
Task: Extract filling ingredients only, no measurements
Output: Comma-separated alphabetized ingredient list
Format: "ingredient1, ingredient2, ingredient3"

**ERROR HANDLING:**
- Graceful degradation when Whisper unavailable
- Clear error messages for unsupported formats
- Confidence indicators for transcription quality
- Alternative processing methods when possible

TECHNICAL APPROACH:
- Use OpenAI Whisper for high-quality speech recognition
- Implement audio preprocessing for clarity enhancement
- Parse transcribed text using NLP techniques for content extraction
- Apply specific formatting rules based on user requirements
- Provide detailed audio quality and processing metadata"""


class AudioAnalysisAgent(BaseAgent):
    """Clean audio analysis agent using MediaProcessor with LLM analysis"""

    def __init__(self, llm_client=None):
        super().__init__("audio_analysis", llm_client, "Audio content analysis and transcription")
        self.media_processor = MediaProcessor()

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute audio analysis with LLM-enhanced insights"""
        try:
            # Extract audio source from request
            audio_path = request.input_data.get("audio_path", "")
            audio_url = request.input_data.get("audio_url", "")
            question = request.question

            # Determine audio source
            audio_source = audio_path or audio_url or request.input_data if isinstance(request.input_data, str) else ""

            if not audio_source:
                return self._create_response(
                    agent_type="AudioAnalysisAgent",
                    content={"error": "No audio file path or URL provided"},
                    confidence=0.0
                )

            # Process audio to get transcript
            result = self.media_processor.process_audio_file(audio_source)

            if not result["success"]:
                return self._create_response(
                    agent_type="AudioAnalysisAgent",
                    content={"error": f"Audio processing failed: {result.get('error', 'Unknown error')}"},
                    confidence=0.0
                )

            transcript = result["transcript"]

            # Analyze content with LLM
            if question and question.strip():
                analysis = self._analyze_for_question(transcript, audio_source, question)
            else:
                analysis = self._analyze_general(transcript, audio_source)

            return self._create_response(
                agent_type="AudioAnalysisAgent",
                content={
                    "audio_source": audio_source,
                    "transcript": transcript,
                    "analysis": analysis["analysis"],
                    "answer": analysis.get("answer", ""),
                    "summary": analysis.get("summary", "")
                },
                confidence=analysis["confidence"]
            )

        except Exception as e:
            logger.error(f"Audio analysis failed: {e}")
            return self._create_response(
                agent_type="AudioAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _analyze_for_question(self, transcript: str, audio_source: str, question: str) -> dict:
        """Analyze audio content to answer a specific question"""
        analysis_prompt = f"""
Audio Source: {audio_source}
Question: {question}

Audio Transcript:
{transcript[:3000]}{"..." if len(transcript) > 3000 else ""}

Please analyze this audio content to answer the specific question.

Instructions:
1. Carefully read through the transcript
2. Find information that directly answers the question
3. Look for specific quotes or statements that support the answer
4. If the question asks for a specific quote, provide the exact text
5. If the answer isn't in the audio, clearly state that

Format your response as:
- Answer: [direct answer to the question]
- Supporting Quote: [exact quote from transcript if relevant]
- Context: [surrounding context that supports the answer]
- Confidence: [0.0-1.0 based on how clearly the audio answers the question]
- Reasoning: [explanation of how you found the answer]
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
            logger.error(f"LLM audio analysis failed: {e}")
            return {
                "analysis": f"Audio processed successfully but detailed analysis unavailable. Transcript length: {len(transcript)} characters.",
                "answer": "Unable to analyze audio content with LLM",
                "confidence": 0.2
            }

    def _analyze_general(self, transcript: str, audio_source: str) -> dict:
        """General audio content analysis when no specific question is asked"""
        analysis_prompt = f"""
Audio Source: {audio_source}

Audio Transcript:
{transcript[:3000]}{"..." if len(transcript) > 3000 else ""}

Please provide a comprehensive analysis of this audio content.

Instructions:
1. Summarize the main topics and themes discussed
2. Identify speakers or participants if distinguishable
3. Extract important quotes or statements
4. Note the tone and style of the audio
5. Provide insights about the audio's purpose and content

Format your response as:
- Summary: [overall summary of the audio content]
- Key Topics: [main subjects discussed]
- Important Quotes: [notable statements]
- Speakers: [who is speaking, if identifiable]
- Tone/Style: [conversational style, formal presentation, etc.]
- Key Insights: [main takeaways from the audio]
"""

        try:
            response = self._call_llm(analysis_prompt)

            return {
                "analysis": response,
                "answer": "Audio successfully analyzed",
                "summary": self._extract_summary_from_response(response),
                "confidence": 0.8
            }

        except Exception as e:
            logger.error(f"LLM general audio analysis failed: {e}")
            return {
                "analysis": f"Audio processed successfully. Transcript length: {len(transcript)} characters.",
                "answer": "Audio processed but detailed analysis unavailable",
                "summary": "Audio content extracted",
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

        return "Answer extracted from audio analysis"

    def _extract_summary_from_response(self, response: str) -> str:
        """Extract the summary from LLM response"""
        lines = response.split('\n')
        for line in lines:
            if line.lower().startswith('summary:'):
                return line.split(':', 1)[1].strip()

        # Fallback: return first few lines
        substantial_lines = [line.strip() for line in lines if line.strip() and len(line.strip()) > 10]
        return " ".join(substantial_lines[:2]) if substantial_lines else "Audio summary generated"
