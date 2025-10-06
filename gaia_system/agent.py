"""
GAIA Agent - Clean modular implementation
Main entry point maintaining API compatibility
"""

import logging
from typing import Dict, List, Optional

from .orchestrator import GAIAOrchestrator

logger = logging.getLogger(__name__)


class GAIAAgent:
    """Main GAIA Agent class - clean modular implementation"""

    def __init__(self, model_name: str = "gpt-4-turbo-preview"):
        self.orchestrator = GAIAOrchestrator(model_name)
        self.model_name = model_name
        logger.info(f"GAIA Agent initialized with model: {model_name}")

    def process_question(
        self,
        question: str,
        files: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        video_urls: Optional[List[str]] = None
    ) -> Dict:
        """Process a GAIA question and return formatted response"""

        # Handle compatibility with dict file formats
        file_paths = []
        if files:
            for f in files:
                if isinstance(f, dict):
                    file_paths.append(f.get("path", ""))
                else:
                    file_paths.append(f)

        # Extract video URLs from files if they contain YouTube links
        video_list = list(video_urls) if video_urls else []

        # Check if any files are actually video URLs
        if files:
            for f in files:
                file_str = f if isinstance(f, str) else str(f)
                if "youtube.com" in file_str or "youtu.be" in file_str:
                    video_list.append(file_str)
                    # Remove from file_paths if it was added there
                    if file_str in file_paths:
                        file_paths.remove(file_str)

        # Process with orchestrator
        try:
            result = self.orchestrator.process_question(
                question=question,
                files=file_paths if file_paths else None,
                images=images,
                video_urls=video_list if video_list else None
            )

            # Ensure compatibility with expected response format
            return {
                "answer": result["answer"],
                "confidence": result["confidence"],
                "reasoning": result["reasoning"],
                "evidence": result.get("agent_responses", {}),
                "validation": {"status": "completed"},
                "execution_time": result["execution_time"]
            }

        except Exception as e:
            logger.error(f"GAIA Agent processing failed: {e}")
            return {
                "answer": f"Error processing question: {str(e)}",
                "confidence": 0.0,
                "reasoning": f"Processing failed: {str(e)}",
                "evidence": {},
                "validation": {"status": "failed", "error": str(e)},
                "execution_time": 0.0
            }


# Backward compatibility aliases
MasterOrchestrator = GAIAOrchestrator
