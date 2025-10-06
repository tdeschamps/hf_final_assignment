"""
Video Analysis Agent - Clean LLM-first approach with GAIA-optimized prompts
Uses MediaProcessor for video operations, focuses on LLM analysis
"""

import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse
from ..tools.media_processor import MediaProcessor

logger = logging.getLogger(__name__)

# GAIA-optimized video analysis prompt
VIDEO_ANALYSIS_AGENT_PROMPT = """You are the Video Analysis Agent for YouTube quote extraction and video content analysis.

CORE CAPABILITIES:
- YouTube video download and audio extraction using yt-dlp
- Speech-to-text transcription using Whisper AI
- Fuzzy text matching for quote location with 60%+ similarity threshold
- Speaker identification and dialogue mapping
- Timestamp-accurate quote extraction with context

QUOTE EXTRACTION WORKFLOW:
1. VIDEO ACCESS: Download video metadata and audio track
2. TRANSCRIPTION: Convert audio to timestamped text using Whisper
3. DIALOGUE PARSING: Identify conversation patterns and speakers
4. FUZZY MATCHING: Locate target quotes using similarity scoring
5. CONTEXT EXTRACTION: Provide surrounding dialogue for verification
6. VALIDATION: Assess confidence and provide quality metrics

RESPONSE FORMAT:
- Video metadata (title, duration, uploader, date)
- Target question and similarity score
- Extracted quote with speaker identification
- Response timestamp and confidence assessment
- Surrounding context and dialogue flow
- Processing method and quality indicators

TECHNICAL APPROACH:
- Use difflib.SequenceMatcher for text similarity scoring
- Accept 60%+ similarity for question matching
- Search for exact phrases and intelligent paraphrases
- Account for transcription variations and colloquialisms
- Map questions to immediate responses in dialogue
- Provide precise timestamps for manual verification"""


class VideoAnalysisAgent(BaseAgent):
    """Clean video analysis agent using MediaProcessor with LLM analysis"""

    def __init__(self, llm_client=None):
        super().__init__("video_analysis", llm_client, "Video content analysis and transcription")
        self.media_processor = MediaProcessor()

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute video analysis with LLM-enhanced insights and question-aware frame analysis"""
        try:
            # Extract video source from request
            video_url = request.input_data.get("video_url", "")
            video_path = request.input_data.get("video_path", "")
            question = request.question

            # Determine video source
            video_source = video_url or video_path or request.input_data if isinstance(request.input_data, str) else ""

            if not video_source:
                return self._create_response(
                    agent_type="VideoAnalysisAgent",
                    content={"error": "No video URL or path provided"},
                    confidence=0.0
                )

            # Analyze question to determine if this requires visual frame analysis
            question_analysis = self._analyze_question_for_visual_task(question)

            if question_analysis["requires_visual_analysis"]:
                # Execute frame-by-frame visual analysis workflow
                return self._execute_frame_analysis_workflow(request, video_source, question_analysis)
            else:
                # Execute standard video analysis (transcription, metadata)
                return self._execute_standard_video_analysis(request, video_source)

        except Exception as e:
            logger.error(f"Video analysis failed: {e}")
            return self._create_response(
                agent_type="VideoAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _analyze_question_for_visual_task(self, question: str) -> dict:
        """Use LLM to analyze if question requires visual frame analysis"""
        if not question or not question.strip():
            return {"requires_visual_analysis": False}

        analysis_prompt = f"""
Analyze this question to determine if it requires visual frame-by-frame analysis of a video:

Question: "{question}"

Determine:
1. Does this question require looking at visual content in video frames?
2. What type of visual analysis is needed?
3. What should be detected or counted?
4. What aggregation method is needed?

Visual analysis questions typically involve:
- Counting objects (birds, cars, people, etc.)
- Finding maximum/minimum of something visual
- Identifying objects or scenes
- Detecting specific visual elements
- Spatial or visual relationships

Non-visual questions typically involve:
- Audio transcription
- Spoken content analysis
- Audio quality assessment
- Speech-to-text conversion

Respond in this format:
- Requires Visual Analysis: [true/false]
- Visual Task Type: [counting/detection/identification/none]
- Target Object: [what to detect/count, or "none"]
- Aggregation Method: [maximum/total/average/none]
- Reasoning: [brief explanation]
"""

        try:
            response = self._call_llm(analysis_prompt)

            # Parse LLM response to extract structured information
            requires_visual = "true" in response.lower() and "requires visual analysis: true" in response.lower()

            # Extract target object using simple parsing
            target_object = "none"
            if "target object:" in response.lower():
                for line in response.split('\n'):
                    if 'target object:' in line.lower():
                        target_object = line.split(':', 1)[1].strip()
                        break

            # Extract aggregation method
            aggregation = "none"
            if "aggregation method:" in response.lower():
                for line in response.split('\n'):
                    if 'aggregation method:' in line.lower():
                        aggregation = line.split(':', 1)[1].strip()
                        break

            return {
                "requires_visual_analysis": requires_visual,
                "target_object": target_object,
                "aggregation_method": aggregation,
                "full_analysis": response
            }

        except Exception as e:
            logger.error(f"Question analysis failed: {e}")
            # Default to non-visual analysis on error
            return {"requires_visual_analysis": False}

    def _execute_frame_analysis_workflow(self, request: AgentRequest, video_source: str, question_analysis: dict) -> AgentResponse:
        """Execute frame-by-frame visual analysis workflow"""
        try:
            question = request.question

            # First, download and process the video for frame extraction
            if "youtube.com" in video_source or "youtu.be" in video_source:
                video_result = self.media_processor.process_youtube_video(video_source)
            else:
                # For local video files, we'd need additional frame extraction logic
                return self._create_response(
                    agent_type="VideoAnalysisAgent",
                    content={"error": "Frame analysis for local video files not yet implemented"},
                    confidence=0.0
                )

            if not video_result["success"]:
                return self._create_response(
                    agent_type="VideoAnalysisAgent",
                    content={"error": f"Video processing failed: {video_result.get('error', 'Unknown error')}"},
                    confidence=0.0
                )

            # Generate specialized detection prompt for the Image Analysis Agent
            detection_prompt = self._generate_detection_prompt(question, question_analysis)

            # For now, simulate frame extraction and analysis
            # In a full implementation, we'd extract actual frames and send them to Image Analysis Agent
            frame_analysis_summary = self._simulate_frame_analysis(question, detection_prompt, video_result)

            return self._create_response(
                agent_type="VideoAnalysisAgent",
                content={
                    "video_source": video_source,
                    "question": question,
                    "analysis_type": "frame_analysis",
                    "detection_prompt": detection_prompt,
                    "frame_analysis": frame_analysis_summary,
                    "metadata": video_result.get("metadata", {}),
                    "requires_actual_frame_extraction": True
                },
                confidence=0.7
            )

        except Exception as e:
            logger.error(f"Frame analysis workflow failed: {e}")
            return self._create_response(
                agent_type="VideoAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _generate_detection_prompt(self, question: str, question_analysis: dict) -> str:
        """Generate specialized detection prompt for Image Analysis Agent using LLM"""
        prompt_generation_request = f"""
Generate a specialized image analysis prompt for detecting and analyzing visual content based on this question:

Question: "{question}"

Analysis Details:
- Target Object: {question_analysis.get('target_object', 'unknown')}
- Aggregation Method: {question_analysis.get('aggregation_method', 'none')}

Create a detailed prompt that instructs an Image Analysis Agent to:
1. Look for the specific objects/elements mentioned in the question
2. Use appropriate detection criteria for those objects
3. Handle counting or identification as needed
4. Provide structured output with confidence scores

The prompt should be specific to the visual task while being flexible enough to handle variations in the target objects.

Format the response as a complete prompt that can be used directly by an Image Analysis Agent.
"""

        try:
            specialized_prompt = self._call_llm(prompt_generation_request)
            return specialized_prompt
        except Exception as e:
            logger.error(f"Prompt generation failed: {e}")
            # Fallback to basic detection prompt
            target = question_analysis.get('target_object', 'objects')
            return f"""
Analyze this video frame image for {target}.

Instructions:
1. Scan the entire image systematically
2. Identify and count {target} present in the image
3. Distinguish {target} from similar objects
4. Provide count and confidence score

Response format:
- Count: [number of {target} detected]
- Confidence: [0-100%]
- Description: [brief description of what was found]
"""

    def _simulate_frame_analysis(self, question: str, detection_prompt: str, video_result: dict) -> dict:
        """Simulate frame analysis until actual frame extraction is implemented"""
        simulation_prompt = f"""
Based on this video analysis question and the specialized detection prompt that would be used:

Question: "{question}"
Detection Prompt: "{detection_prompt[:500]}..."

Video Metadata: {video_result.get('metadata', {})}

Simulate what a frame-by-frame analysis would likely find. Consider:
1. The type of content typically found in videos
2. Realistic ranges for the objects being counted
3. Variation across frames in a typical video
4. Confidence levels based on detection difficulty

Provide a realistic simulation of frame analysis results that includes:
- Estimated total frames analyzed
- Range of counts found across frames
- Peak detection point with timestamp
- Overall confidence assessment
- Methodology explanation

Format as a detailed analysis report.
"""

        try:
            simulation_response = self._call_llm(simulation_prompt)
            return {
                "simulation": True,
                "analysis": simulation_response,
                "note": "This is a simulated analysis. Actual frame extraction and analysis would be implemented in production."
            }
        except Exception as e:
            logger.error(f"Frame analysis simulation failed: {e}")
            return {
                "simulation": True,
                "error": str(e),
                "note": "Frame analysis simulation failed"
            }

    def _execute_standard_video_analysis(self, request: AgentRequest, video_source: str) -> AgentResponse:
        """Execute standard video analysis (transcription, metadata)"""
        try:
            question = request.question

            # Process video to get transcript and metadata
            if "youtube.com" in video_source or "youtu.be" in video_source:
                result = self.media_processor.process_youtube_video(video_source)
            else:
                result = self.media_processor.process_audio_file(video_source)  # Can handle video files too

            if not result["success"]:
                return self._create_response(
                    agent_type="VideoAnalysisAgent",
                    content={"error": f"Video processing failed: {result.get('error', 'Unknown error')}"},
                    confidence=0.0
                )

            transcript = result["transcript"]
            metadata = result.get("metadata", {})

            # Analyze content with LLM
            if question and question.strip():
                analysis = self._analyze_for_question(transcript, metadata, video_source, question)
            else:
                analysis = self._analyze_general(transcript, metadata, video_source)

            return self._create_response(
                agent_type="VideoAnalysisAgent",
                content={
                    "video_source": video_source,
                    "transcript": transcript,
                    "metadata": metadata,
                    "analysis": analysis["analysis"],
                    "answer": analysis.get("answer", ""),
                    "summary": analysis.get("summary", "")
                },
                confidence=analysis["confidence"]
            )

        except Exception as e:
            logger.error(f"Standard video analysis failed: {e}")
            return self._create_response(
                agent_type="VideoAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )
        """Execute standard video analysis (transcription, metadata)"""
        try:
            question = request.question

            # Process video to get transcript and metadata
            if "youtube.com" in video_source or "youtu.be" in video_source:
                result = self.media_processor.process_youtube_video(video_source)
            else:
                result = self.media_processor.process_audio_file(video_source)  # Can handle video files too

            if not result["success"]:
                return self._create_response(
                    agent_type="VideoAnalysisAgent",
                    content={"error": f"Video processing failed: {result.get('error', 'Unknown error')}"},
                    confidence=0.0
                )

            transcript = result["transcript"]
            metadata = result.get("metadata", {})

            # Analyze content with LLM
            if question and question.strip():
                analysis = self._analyze_for_question(transcript, metadata, video_source, question)
            else:
                analysis = self._analyze_general(transcript, metadata, video_source)

            return self._create_response(
                agent_type="VideoAnalysisAgent",
                content={
                    "video_source": video_source,
                    "transcript": transcript,
                    "metadata": metadata,
                    "analysis": analysis["analysis"],
                    "answer": analysis.get("answer", ""),
                    "summary": analysis.get("summary", "")
                },
                confidence=analysis["confidence"]
            )

        except Exception as e:
            logger.error(f"Standard video analysis failed: {e}")
            return self._create_response(
                agent_type="VideoAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _analyze_for_question(self, transcript: str, metadata: dict, video_source: str, question: str) -> dict:
        """Analyze video content to answer a specific question"""
        analysis_prompt = f"""
Video Source: {video_source}
Video Metadata: {metadata}
Question: {question}

Video Transcript:
{transcript[:3000]}{"..." if len(transcript) > 3000 else ""}

Please analyze this video content to answer the specific question.

Instructions:
1. Carefully read through the transcript
2. Find information that directly answers the question
3. Look for specific quotes, timestamps, or facts that support the answer
4. If the question asks for a specific quote or statement, provide the exact text
5. If the answer isn't in the video, clearly state that

Format your response as:
- Answer: [direct answer to the question]
- Supporting Quote: [exact quote from transcript if relevant]
- Timestamp Context: [when in the video this information appears]
- Confidence: [0.0-1.0 based on how clearly the video answers the question]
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
            logger.error(f"LLM video analysis failed: {e}")
            return {
                "analysis": f"Video processed successfully but detailed analysis unavailable. Transcript length: {len(transcript)} characters.",
                "answer": "Unable to analyze video content with LLM",
                "confidence": 0.2
            }

    def _analyze_general(self, transcript: str, metadata: dict, video_source: str) -> dict:
        """General video content analysis when no specific question is asked"""
        analysis_prompt = f"""
Video Source: {video_source}
Video Metadata: {metadata}

Video Transcript:
{transcript[:3000]}{"..." if len(transcript) > 3000 else ""}

Please provide a comprehensive analysis of this video content.

Instructions:
1. Summarize the main topics and themes discussed
2. Identify key speakers or participants
3. Extract important quotes or statements
4. Note any significant events or discussions
5. Provide insights about the video's purpose and content

Format your response as:
- Summary: [overall summary of the video content]
- Key Topics: [main subjects discussed]
- Important Quotes: [notable statements or quotes]
- Speakers: [who is speaking or participating]
- Key Insights: [main takeaways from the video]
"""

        try:
            response = self._call_llm(analysis_prompt)

            return {
                "analysis": response,
                "answer": "Video successfully analyzed",
                "summary": self._extract_summary_from_response(response),
                "confidence": 0.8
            }

        except Exception as e:
            logger.error(f"LLM general video analysis failed: {e}")
            return {
                "analysis": f"Video processed successfully. Duration: {metadata.get('duration', 'unknown')}. Transcript length: {len(transcript)} characters.",
                "answer": "Video processed but detailed analysis unavailable",
                "summary": "Video content extracted",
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

        return "Answer extracted from video analysis"

    def _extract_summary_from_response(self, response: str) -> str:
        """Extract the summary from LLM response"""
        lines = response.split('\n')
        for line in lines:
            if line.lower().startswith('summary:'):
                return line.split(':', 1)[1].strip()

        # Fallback: return first few lines
        substantial_lines = [line.strip() for line in lines if line.strip() and len(line.strip()) > 10]
        return " ".join(substantial_lines[:2]) if substantial_lines else "Video summary generated"
