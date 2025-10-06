"""
Wikipedia Tool - Specialized Wikipedia search and content extraction
Integrates with official Wikipedia API for reliable encyclopedic information
"""

import logging
import wikipedia
import requests
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import time

logger = logging.getLogger(__name__)


@dataclass
class WikipediaPage:
    """Structured Wikipedia page data"""
    title: str
    summary: str
    content: str
    url: str
    categories: List[str]
    links: List[str]
    images: List[str]
    infobox: Dict[str, Any]
    disambiguation: bool = False


@dataclass
class WikipediaSearchResult:
    """Wikipedia search result with confidence scoring"""
    pages: List[WikipediaPage]
    query_used: str
    disambiguation_handled: bool
    search_confidence: float
    total_results: int


class WikipediaService:
    """Core Wikipedia API integration with intelligent search capabilities"""

    def __init__(self, language: str = "en", user_agent: str = "GAIA-System/1.0"):
        """Initialize Wikipedia service with language and user agent"""
        self.language = language
        wikipedia.set_lang(language)
        wikipedia.set_user_agent(user_agent)
        self.rate_limit_delay = 0.1  # 100ms between requests
        self.last_request_time = 0

    def _rate_limit(self):
        """Implement rate limiting to be respectful to Wikipedia servers"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - time_since_last)
        self.last_request_time = time.time()

    def search(self, query: str, max_results: int = 5) -> WikipediaSearchResult:
        """
        Intelligent Wikipedia search with disambiguation handling

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            WikipediaSearchResult with pages and metadata
        """
        try:
            self._rate_limit()

            # Initial search for page titles
            search_results = wikipedia.search(query, results=max_results * 2)

            if not search_results:
                return WikipediaSearchResult(
                    pages=[],
                    query_used=query,
                    disambiguation_handled=False,
                    search_confidence=0.0,
                    total_results=0
                )

            pages = []
            disambiguation_handled = False

            for title in search_results[:max_results]:
                try:
                    page = self._get_page_safe(title)
                    if page:
                        pages.append(page)

                except wikipedia.DisambiguationError as e:
                    # Handle disambiguation by taking the first few options
                    disambiguation_handled = True
                    disambig_options = e.options[:3]  # Take top 3 disambiguation options

                    for option in disambig_options:
                        try:
                            page = self._get_page_safe(option)
                            if page and len(pages) < max_results:
                                pages.append(page)
                        except Exception:
                            continue

                except Exception as e:
                    logger.warning(f"Error getting Wikipedia page for '{title}': {e}")
                    continue

            # Calculate search confidence based on results quality
            search_confidence = self._calculate_search_confidence(query, pages)

            return WikipediaSearchResult(
                pages=pages,
                query_used=query,
                disambiguation_handled=disambiguation_handled,
                search_confidence=search_confidence,
                total_results=len(pages)
            )

        except Exception as e:
            logger.error(f"Wikipedia search failed for query '{query}': {e}")
            return WikipediaSearchResult(
                pages=[],
                query_used=query,
                disambiguation_handled=False,
                search_confidence=0.0,
                total_results=0
            )

    def _get_page_safe(self, title: str) -> Optional[WikipediaPage]:
        """Safely get a Wikipedia page with error handling"""
        try:
            self._rate_limit()

            page = wikipedia.page(title)

            # Extract infobox data (simplified extraction)
            infobox = self._extract_infobox(page)

            return WikipediaPage(
                title=page.title,
                summary=page.summary,
                content=page.content[:5000],  # Limit content for performance
                url=page.url,
                categories=page.categories[:10],  # Limit categories
                links=page.links[:20],  # Limit links
                images=page.images[:5],  # Limit images
                infobox=infobox,
                disambiguation=False
            )

        except wikipedia.DisambiguationError:
            # Re-raise to handle at higher level
            raise
        except Exception as e:
            logger.warning(f"Error creating WikipediaPage for '{title}': {e}")
            return None

    def _extract_infobox(self, page) -> Dict[str, Any]:
        """Extract infobox information from Wikipedia page"""
        try:
            # This is a simplified infobox extraction
            # In a full implementation, we'd parse the Wikipedia markup
            infobox = {}

            # Look for common infobox patterns in the content
            content_lines = page.content.split('\n')[:20]  # First 20 lines

            for line in content_lines:
                if ':' in line and len(line.split(':')) == 2:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()

                    # Common infobox fields
                    if any(keyword in key.lower() for keyword in ['born', 'died', 'birth', 'death', 'founded', 'established']):
                        infobox[key] = value
                    elif any(keyword in key.lower() for keyword in ['nationality', 'occupation', 'known for', 'genre']):
                        infobox[key] = value

            return infobox

        except Exception as e:
            logger.warning(f"Error extracting infobox: {e}")
            return {}

    def _calculate_search_confidence(self, query: str, pages: List[WikipediaPage]) -> float:
        """Calculate confidence score for search results"""
        if not pages:
            return 0.0

        # Basic confidence calculation based on:
        # 1. Number of results found
        # 2. Title similarity to query
        # 3. Content quality (length, structure)

        confidence_factors = []

        # Factor 1: Result availability (0.0-0.4)
        result_factor = min(len(pages) / 3.0, 1.0) * 0.4
        confidence_factors.append(result_factor)

        # Factor 2: Title similarity (0.0-0.4)
        query_lower = query.lower()
        best_title_match = 0.0

        for page in pages:
            title_lower = page.title.lower()
            # Simple similarity check
            if query_lower in title_lower or title_lower in query_lower:
                similarity = 1.0
            else:
                # Basic word overlap
                query_words = set(query_lower.split())
                title_words = set(title_lower.split())
                if query_words and title_words:
                    overlap = len(query_words.intersection(title_words))
                    similarity = overlap / max(len(query_words), len(title_words))
                else:
                    similarity = 0.0

            best_title_match = max(best_title_match, similarity)

        title_factor = best_title_match * 0.4
        confidence_factors.append(title_factor)

        # Factor 3: Content quality (0.0-0.2)
        avg_content_length = sum(len(page.content) for page in pages) / len(pages)
        content_factor = min(avg_content_length / 2000.0, 1.0) * 0.2
        confidence_factors.append(content_factor)

        return sum(confidence_factors)

    def get_page_by_title(self, title: str) -> Optional[WikipediaPage]:
        """Get a specific Wikipedia page by exact title"""
        return self._get_page_safe(title)

    def suggest_related_topics(self, page: WikipediaPage, max_suggestions: int = 5) -> List[str]:
        """Get related topic suggestions from a Wikipedia page"""
        try:
            # Combine categories and links for suggestions
            suggestions = []

            # Add some categories as suggestions
            for category in page.categories[:3]:
                if not category.startswith('Wikipedia:') and not category.startswith('Articles'):
                    suggestions.append(category)

            # Add some links as suggestions
            for link in page.links[:max_suggestions - len(suggestions)]:
                if len(link) > 3 and not link.startswith('List of'):
                    suggestions.append(link)

            return suggestions[:max_suggestions]

        except Exception as e:
            logger.warning(f"Error getting related topics: {e}")
            return []


class WikipediaAnalyzer:
    """LLM-powered Wikipedia content analysis and question answering"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client
        self.service = WikipediaService()

    def should_use_wikipedia(self, question: str) -> Dict[str, Any]:
        """
        Determine if Wikipedia is a good source for answering this question

        Returns:
            Dict with decision, confidence, and reasoning
        """
        # Pattern-based analysis for common Wikipedia-suitable queries
        question_lower = question.lower()

        # High-confidence Wikipedia indicators
        biographical_indicators = ['who is', 'who was', 'biography of', 'born', 'died']
        historical_indicators = ['what happened', 'when did', 'battle of', 'war of', 'history of']
        definitional_indicators = ['what is', 'define', 'meaning of', 'concept of']
        cultural_indicators = ['book', 'novel', 'movie', 'film', 'album', 'song']
        geographical_indicators = ['where is', 'location of', 'city of', 'country of']

        all_indicators = (biographical_indicators + historical_indicators +
                         definitional_indicators + cultural_indicators +
                         geographical_indicators)

        # Check for Wikipedia indicators
        wikipedia_score = 0.0
        matched_indicators = []

        for indicator in all_indicators:
            if indicator in question_lower:
                wikipedia_score += 0.2
                matched_indicators.append(indicator)

        # Boost score for proper nouns (potential entities)
        words = question.split()
        proper_nouns = [word for word in words if word[0].isupper() and len(word) > 2]
        if proper_nouns:
            wikipedia_score += len(proper_nouns) * 0.1

        # Cap the score at 1.0
        wikipedia_score = min(wikipedia_score, 1.0)

        # Decision threshold
        should_use = wikipedia_score >= 0.3

        return {
            "should_use_wikipedia": should_use,
            "confidence": wikipedia_score,
            "matched_indicators": matched_indicators,
            "proper_nouns_found": proper_nouns,
            "reasoning": f"Wikipedia suitability score: {wikipedia_score:.2f}. "
                        f"Matched indicators: {matched_indicators}. "
                        f"Proper nouns: {proper_nouns}."
        }

    def generate_wikipedia_query(self, question: str) -> str:
        """Generate optimized Wikipedia search query from question"""
        # Remove question words and focus on key entities
        question_words = ['who', 'what', 'when', 'where', 'why', 'how', 'is', 'was', 'are', 'were', 'the', 'a', 'an']

        words = question.lower().split()
        filtered_words = [word for word in words if word not in question_words and len(word) > 2]

        # Look for quoted entities or proper nouns in original question
        if '"' in question:
            # Extract quoted text
            quoted_parts = []
            parts = question.split('"')
            for i in range(1, len(parts), 2):  # Every other part is quoted
                quoted_parts.append(parts[i])
            if quoted_parts:
                return quoted_parts[0]  # Use first quoted entity

        # Find proper nouns from original question
        original_words = question.split()
        proper_nouns = [word for word in original_words if word[0].isupper() and len(word) > 2]

        if proper_nouns:
            return ' '.join(proper_nouns)

        # Fallback to filtered words
        return ' '.join(filtered_words[:4])  # Limit to 4 key words

    def analyze_wikipedia_results(self, results: WikipediaSearchResult, question: str) -> Dict[str, Any]:
        """Analyze Wikipedia search results to answer the question"""
        if not results.pages:
            return {
                "answer": "No relevant Wikipedia articles found.",
                "confidence": 0.0,
                "sources": [],
                "analysis": "Wikipedia search returned no results."
            }

        # For now, use the first result as primary source
        primary_page = results.pages[0]

        # Create a structured analysis
        analysis = {
            "answer": self._extract_answer_from_page(primary_page, question),
            "confidence": results.search_confidence,
            "sources": [{"title": page.title, "url": page.url} for page in results.pages],
            "primary_source": {
                "title": primary_page.title,
                "url": primary_page.url,
                "summary": primary_page.summary[:500] + "..." if len(primary_page.summary) > 500 else primary_page.summary
            },
            "related_topics": self.service.suggest_related_topics(primary_page),
            "infobox_data": primary_page.infobox,
            "disambiguation_handled": results.disambiguation_handled
        }

        return analysis

    def _extract_answer_from_page(self, page: WikipediaPage, question: str) -> str:
        """Extract relevant answer from Wikipedia page content"""
        # This is a simplified extraction
        # In practice, we'd use the LLM to analyze the content

        question_lower = question.lower()

        # For biographical questions, return summary
        if any(indicator in question_lower for indicator in ['who is', 'who was', 'biography']):
            return page.summary

        # For definitional questions, return first paragraph
        if any(indicator in question_lower for indicator in ['what is', 'define', 'meaning']):
            content_paragraphs = page.content.split('\n\n')
            return content_paragraphs[0] if content_paragraphs else page.summary

        # For date/time questions, look in infobox first
        if any(indicator in question_lower for indicator in ['when', 'date', 'born', 'died']):
            for key, value in page.infobox.items():
                if any(date_key in key.lower() for date_key in ['born', 'birth', 'died', 'death', 'founded']):
                    return f"{key}: {value}"

        # Default to summary
        return page.summary
