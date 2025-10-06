"""
Media Processor Tool - Audio/video/image handling
Assumes dependencies exist, no fallback complexity
"""

import os
import logging
from typing import Dict, Any

# Assume dependencies exist - fail fast if not
import whisper
import yt_dlp
from PIL import Image

logger = logging.getLogger(__name__)


class MediaProcessor:
    """Simple media processor for audio, video, and images"""

    def __init__(self):
        # Load Whisper model once for audio transcription
        self.whisper_model = whisper.load_model("base")

    def process_audio(self, file_path: str) -> Dict[str, Any]:
        """Process audio file and return transcription"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        # Transcribe audio
        result = self.whisper_model.transcribe(file_path)

        return {
            "transcription": result["text"],
            "language": result.get("language", "unknown"),
            "segments": result.get("segments", []),
            "media_type": "audio"
        }

    def process_video_url(self, video_url: str) -> Dict[str, Any]:
        """Process video URL and extract transcript"""
        ydl_opts = {
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitleslangs': ['en'],
            'skip_download': True,
            'quiet': True
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Extract video info
            info = ydl.extract_info(video_url, download=False)

            # Try to get transcript
            transcript = self._extract_transcript(info)

            return {
                "title": info.get("title", ""),
                "duration": info.get("duration", 0),
                "transcript": transcript,
                "url": video_url,
                "media_type": "video"
            }

    def process_image(self, image_path: str) -> Dict[str, Any]:
        """Process image and extract basic information"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        with Image.open(image_path) as img:
            # Basic image analysis
            return {
                "size": img.size,
                "format": img.format,
                "mode": img.mode,
                "has_transparency": img.mode in ("RGBA", "LA") or "transparency" in img.info,
                "media_type": "image"
            }

    def extract_text_from_image(self, image_path: str) -> str:
        """Extract text from image using OCR (basic implementation)"""
        # This is a placeholder - in real implementation you'd use pytesseract
        # For now, return a note that OCR would be needed
        return "[OCR text extraction would require pytesseract]"

    def _extract_transcript(self, video_info: Dict) -> str:
        """Extract transcript from video info"""
        # Look for subtitles in the video info
        subtitles = video_info.get("subtitles", {})
        automatic_captions = video_info.get("automatic_captions", {})

        # Try English subtitles first
        for sub_dict in [subtitles, automatic_captions]:
            if "en" in sub_dict:
                # In real implementation, you'd download and parse the subtitle file
                # For now, return a placeholder
                return "[Transcript would be extracted from subtitles]"

        return "[No transcript available]"

    def download_audio_from_video(self, video_url: str, output_path: str = None) -> str:
        """Download audio from video URL"""
        if not output_path:
            output_path = "temp_audio.%(ext)s"

        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': output_path,
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '192',
            }],
            'quiet': True
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])

        # Return the actual output filename
        return output_path.replace('%(ext)s', 'mp3')
