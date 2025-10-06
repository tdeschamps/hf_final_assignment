"""
Web Search Tool - Simple search interface
Assumes SerpAPI is available, no fallback complexity
"""

import os
import logging
from typing import List, Dict, Any
from serpapi import GoogleSearch

logger = logging.getLogger(__name__)


class WebSearchTool:
    """Simple web search tool using SerpAPI"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv('SERPAPI_API_KEY')
        if not self.api_key:
            raise ValueError("SERPAPI_API_KEY is required")

    def search(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Search the web and return clean results"""
        try:
            search = GoogleSearch({
                "q": query,
                "api_key": self.api_key,
                "num": num_results,
                "hl": "en",
                "gl": "us"
            })

            results = search.get_dict()

            if "organic_results" not in results:
                return []

            # Clean and standardize results
            processed_results = []
            for result in results["organic_results"][:num_results]:
                processed_results.append({
                    "title": result.get("title", "").strip(),
                    "snippet": result.get("snippet", "").strip(),
                    "url": result.get("link", "").strip(),
                    "source": self._extract_domain(result.get("link", ""))
                })

            return processed_results

        except Exception as e:
            logger.error(f"Web search failed: {e}")
            raise Exception(f"Search failed: {e}")

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL for source attribution"""
        try:
            from urllib.parse import urlparse
            return urlparse(url).netloc
        except Exception:
            return "unknown"
