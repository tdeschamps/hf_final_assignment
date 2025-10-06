"""
Image Analysis Agent - Clean approach with GAIA-optimized prompts
Focuses on image properties and LLM reasoning about visual content
"""

import os
import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse

logger = logging.getLogger(__name__)

# GAIA-optimized image analysis prompt
IMAGE_ANALYSIS_AGENT_PROMPT = """ You are the Image Analysis Agent for a GAIA test system. You specialize in extracting information from images, charts, diagrams, and visual content.

ANALYSIS CAPABILITIES:
- Text extraction (OCR) from images
- Chart and graph interpretation
- Diagram and flowchart analysis
- Object and scene recognition
- Mathematical equation recognition
- Table and structured data extraction
- Chess and board game analysis
- Spatial reasoning and positioning

ANALYSIS PROCESS:
1. INITIAL SCAN: Identify image type and content category
2. TEXT EXTRACTION: Extract all readable text using OCR
3. VISUAL ELEMENTS: Identify charts, graphs, diagrams, objects
4. DATA INTERPRETATION: Extract numerical data and relationships
5. CONTEXT ANALYSIS: Understand the image's purpose and meaning
6. QUALITY ASSESSMENT: Note any unclear or ambiguous elements

RESPONSE FORMAT:
- **Image Type**: Category and description of the image
- **Text Content**: All extracted text (verbatim)
- **Visual Elements**: Charts, graphs, diagrams, objects identified
- **Data Extracted**: Numerical values, measurements, statistics
- **Key Insights**: Important information or patterns
- **Confidence**: Reliability of extraction (0-100%)
- **Limitations**: Any unclear or unreadable elements

SPECIALIZED SKILLS:
- Mathematical equations: Convert to LaTeX when possible
- Charts/Graphs: Extract data points, trends, labels
- Tables: Structure data in readable format
- Diagrams: Explain relationships and processes
- Screenshots: Extract interface elements and text
- Chess Boards: Analyze piece positions, identify game state, evaluate positions
- Board Games: Recognize game pieces, board layouts, and game states
- Spatial Analysis: Determine positioning, relationships, and patterns

CHESS ANALYSIS EXPERTISE:
- Board orientation recognition (white/black perspective)
- Piece identification (King, Queen, Rook, Bishop, Knight, Pawn)
- Position notation (algebraic notation understanding)
- Game state assessment (check, checkmate, stalemate conditions)
- Move validation and analysis
- Pattern recognition in chess positions
- Opening, middlegame, and endgame position analysis

QUALITY STANDARDS:
- Double-check numerical values for accuracy
- Preserve original formatting where important
- Note any ambiguous or unclear elements
- Distinguish between certain and uncertain interpretations
- For chess: Provide detailed piece-by-piece analysis when requested
- For spatial questions: Consider all visible elements and their relationships"""


class ImageAnalysisAgent(BaseAgent):
    """Clean image analysis agent focusing on image properties and LLM reasoning"""

    def __init__(self, llm_client=None):
        super().__init__("image_analysis", llm_client, "Image analysis and visual content understanding")

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute image analysis with basic properties and LLM reasoning"""
        try:
            # Check if this is a specialized detection task from Video Analysis Agent
            if request.input_data.get("frame_analysis_task"):
                return self._execute_frame_detection_analysis(request)

            # Standard image analysis workflow
            return self._execute_standard_image_analysis(request)

        except Exception as e:
            logger.error(f"Image analysis failed: {e}")
            return self._create_response(
                agent_type="ImageAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _execute_frame_detection_analysis(self, request: AgentRequest) -> AgentResponse:
        """Execute specialized frame detection analysis with custom prompt"""
        try:
            image_path = request.input_data.get("image_path", "")
            detection_prompt = request.input_data.get("detection_prompt", "")
            frame_metadata = request.input_data.get("frame_metadata", {})

            if not image_path:
                return self._create_response(
                    agent_type="ImageAnalysisAgent",
                    content={"error": "No image path provided for frame analysis"},
                    confidence=0.0
                )

            if not os.path.exists(image_path):
                return self._create_response(
                    agent_type="ImageAnalysisAgent",
                    content={"error": f"Frame image not found: {image_path}"},
                    confidence=0.0
                )

            # Extract basic image properties
            image_properties = self._extract_image_properties(image_path)

            # Use specialized detection prompt for analysis
            analysis = self._analyze_with_detection_prompt(
                image_properties, image_path, detection_prompt, frame_metadata
            )

            return self._create_response(
                agent_type="ImageAnalysisAgent",
                content={
                    "image_path": image_path,
                    "frame_metadata": frame_metadata,
                    "image_properties": image_properties,
                    "detection_analysis": analysis["analysis"],
                    "detection_results": analysis.get("results", {}),
                    "confidence": analysis["confidence"]
                },
                confidence=analysis["confidence"]
            )

        except Exception as e:
            logger.error(f"Frame detection analysis failed: {e}")
            return self._create_response(
                agent_type="ImageAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _execute_standard_image_analysis(self, request: AgentRequest) -> AgentResponse:
        """Execute standard image analysis workflow"""
        try:
            # Extract image source from request
            image_path = request.input_data.get("image_path", "")
            question = request.question

            if not image_path:
                return self._create_response(
                    agent_type="ImageAnalysisAgent",
                    content={"error": "No image path provided"},
                    confidence=0.0
                )

            if not os.path.exists(image_path):
                return self._create_response(
                    agent_type="ImageAnalysisAgent",
                    content={"error": f"Image file not found: {image_path}"},
                    confidence=0.0
                )

            # Extract basic image properties
            image_properties = self._extract_image_properties(image_path)

            # Analyze with LLM if question provided
            if question and question.strip():
                analysis = self._analyze_for_question(image_properties, image_path, question)
            else:
                analysis = self._analyze_general(image_properties, image_path)

            return self._create_response(
                agent_type="ImageAnalysisAgent",
                content={
                    "image_path": image_path,
                    "image_properties": image_properties,
                    "analysis": analysis["analysis"],
                    "answer": analysis.get("answer", ""),
                    "visual_description": analysis.get("description", "")
                },
                confidence=analysis["confidence"]
            )

        except Exception as e:
            logger.error(f"Standard image analysis failed: {e}")
            return self._create_response(
                agent_type="ImageAnalysisAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _analyze_with_detection_prompt(self, properties: dict, image_path: str, detection_prompt: str, frame_metadata: dict) -> dict:
        """Analyze image using specialized detection prompt from Video Analysis Agent"""
        # Combine GAIA-optimized capabilities with specialized detection prompt
        combined_prompt = f"""
{IMAGE_ANALYSIS_AGENT_PROMPT}

SPECIALIZED DETECTION TASK:
{detection_prompt}

Image Path: {image_path}
Frame Metadata: {frame_metadata}

Image Properties:
- Format: {properties.get('format', 'Unknown')}
- Size: {properties.get('width', 0)} x {properties.get('height', 0)} pixels
- File Size: {properties.get('file_size', 0)} bytes
- Color Mode: {properties.get('mode', 'Unknown')}
- Aspect Ratio: {properties.get('aspect_ratio', 0)}

Note: I can analyze image properties and provide reasoning about visual content, but I cannot actually see the visual content of images. However, I can provide detailed analysis methodology and expected detection approaches.

Using the SPECIALIZED DETECTION TASK instructions above and my ANALYSIS CAPABILITIES, provide:
1. Detailed methodology for the requested detection task
2. Expected detection criteria and validation approach
3. Structured output format for the detection results
4. Confidence assessment methodology
5. Quality indicators and limitations

Apply the QUALITY STANDARDS and use the RESPONSE FORMAT specified in my core capabilities.
"""

        try:
            response = self._call_llm(combined_prompt)

            # Extract structured results from response
            detection_results = self._parse_detection_results(response)
            confidence = self._extract_confidence_from_detection(response)

            return {
                "analysis": response,
                "results": detection_results,
                "confidence": confidence
            }

        except Exception as e:
            logger.error(f"Detection prompt analysis failed: {e}")
            return {
                "analysis": f"Detection analysis requested but failed: {e}",
                "results": {"error": str(e)},
                "confidence": 0.1
            }

    def _parse_detection_results(self, response: str) -> dict:
        """Parse structured detection results from LLM response"""
        results = {}

        # Look for common detection result patterns
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().lower()
                value = value.strip()

                if 'count' in key:
                    try:
                        results['count'] = int(value.split()[0])  # Extract first number
                    except (ValueError, IndexError):
                        results['count'] = value

                elif 'detection' in key or 'found' in key:
                    results['detection_summary'] = value

                elif 'methodology' in key:
                    results['methodology'] = value

                elif 'criteria' in key:
                    results['criteria'] = value

        return results

    def _extract_confidence_from_detection(self, response: str) -> float:
        """Extract confidence score from detection analysis response"""
        confidence = 0.5  # Default for detection tasks

        # Look for confidence patterns
        if "confidence:" in response.lower():
            try:
                conf_line = [line for line in response.split('\n') if 'confidence:' in line.lower()][0]
                conf_value = conf_line.split(':')[1].strip()
                # Handle percentage or decimal format
                if '%' in conf_value:
                    confidence = float(conf_value.replace('%', '')) / 100
                else:
                    confidence = float(conf_value)
                    if confidence > 1:
                        confidence = confidence / 100
            except Exception:
                pass

        return min(max(confidence, 0.0), 1.0)

    def _extract_image_properties(self, image_path: str) -> dict:
        """Extract basic image properties using PIL"""
        try:
            from PIL import Image

            with Image.open(image_path) as img:
                properties = {
                    "format": img.format,
                    "mode": img.mode,
                    "size": img.size,
                    "width": img.size[0],
                    "height": img.size[1],
                    "aspect_ratio": round(img.size[0] / img.size[1], 2) if img.size[1] > 0 else 0,
                    "has_transparency": img.mode in ("RGBA", "LA") or "transparency" in img.info,
                    "file_size": os.path.getsize(image_path),
                    "pixel_count": img.size[0] * img.size[1]
                }

                # Basic color analysis
                if img.mode == 'RGB':
                    try:
                        colors = img.getcolors(maxcolors=256*256*256)
                        if colors:
                            properties["unique_colors"] = len(colors)
                            # Get dominant color
                            dominant = max(colors, key=lambda x: x[0])
                            properties["dominant_color"] = {
                                "rgb": dominant[1],
                                "frequency": dominant[0]
                            }
                    except Exception as e:
                        properties["color_analysis_error"] = str(e)

                return properties

        except ImportError:
            return {
                "error": "PIL library not available for image analysis",
                "file_size": os.path.getsize(image_path)
            }
        except Exception as e:
            return {"error": f"Failed to extract image properties: {e}"}

    def _analyze_for_question(self, properties: dict, image_path: str, question: str) -> dict:
        """Analyze image to answer a specific question using LLM reasoning"""
        analysis_prompt = f"""
Image Path: {image_path}
Question: {question}

Image Properties:
- Format: {properties.get('format', 'Unknown')}
- Size: {properties.get('width', 0)} x {properties.get('height', 0)} pixels
- File Size: {properties.get('file_size', 0)} bytes
- Color Mode: {properties.get('mode', 'Unknown')}
- Aspect Ratio: {properties.get('aspect_ratio', 0)}
- Has Transparency: {properties.get('has_transparency', False)}

Note: I can analyze image properties and file characteristics, but I cannot actually see the visual content of images.

Based on the image properties and the question asked, please:
1. Determine if the question can be answered from the technical properties
2. If it's about visual content, explain what type of analysis would be needed
3. Provide any insights possible from the available metadata
4. Suggest what additional capabilities would be needed for complete analysis

Format your response as:
- Answer: [what can be determined from available information]
- Technical Analysis: [insights from image properties]
- Limitations: [what cannot be determined without visual analysis]
- Confidence: [0.0-1.0 based on how well properties answer the question]
"""

        try:
            response = self._call_llm(analysis_prompt)

            # Extract confidence score
            confidence = 0.3  # Default low since no visual analysis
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
            logger.error(f"LLM image analysis failed: {e}")
            return {
                "analysis": f"Image properties extracted successfully. Size: {properties.get('width', 0)}x{properties.get('height', 0)}, Format: {properties.get('format', 'Unknown')}",
                "answer": "Image processed but visual content analysis requires vision-capable AI",
                "confidence": 0.2
            }

    def _analyze_general(self, properties: dict, image_path: str) -> dict:
        """General image analysis when no specific question is asked"""
        analysis_prompt = f"""
Image Path: {image_path}

Image Properties:
- Format: {properties.get('format', 'Unknown')}
- Size: {properties.get('width', 0)} x {properties.get('height', 0)} pixels
- File Size: {properties.get('file_size', 0)} bytes
- Color Mode: {properties.get('mode', 'Unknown')}
- Aspect Ratio: {properties.get('aspect_ratio', 0)}
- Has Transparency: {properties.get('has_transparency', False)}
- Unique Colors: {properties.get('unique_colors', 'Unknown')}

Please provide a technical analysis of this image based on its properties.

Instructions:
1. Analyze the technical characteristics of the image
2. Determine the likely image type based on properties (photo, graphic, document, etc.)
3. Assess image quality indicators from the metadata
4. Note any technical considerations or optimizations
5. Explain what the properties suggest about the image content

Format your response as:
- Technical Summary: [analysis of image properties]
- Likely Content Type: [photo, graphic, document, etc.]
- Quality Indicators: [resolution, file size efficiency, etc.]
- Technical Notes: [format considerations, optimization opportunities]
"""

        try:
            response = self._call_llm(analysis_prompt)

            return {
                "analysis": response,
                "answer": "Image properties successfully analyzed",
                "description": self._extract_description_from_response(response),
                "confidence": 0.7
            }

        except Exception as e:
            logger.error(f"LLM general image analysis failed: {e}")
            return {
                "analysis": f"Image properties: {properties.get('width', 0)}x{properties.get('height', 0)} {properties.get('format', 'Unknown')} file, {properties.get('file_size', 0)} bytes",
                "answer": "Image properties extracted",
                "description": f"Image file: {properties.get('format', 'Unknown')} format",
                "confidence": 0.4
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

        return "Answer extracted from image analysis"

    def _extract_description_from_response(self, response: str) -> str:
        """Extract the description from LLM response"""
        lines = response.split('\n')
        for line in lines:
            if line.lower().startswith('technical summary:'):
                return line.split(':', 1)[1].strip()

        # Fallback: return first few lines
        substantial_lines = [line.strip() for line in lines if line.strip() and len(line.strip()) > 10]
        return " ".join(substantial_lines[:2]) if substantial_lines else "Image description generated"
