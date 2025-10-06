"""
Web Research Agent - Enhanced with Wikipedia integration
Uses WebSearchTool and WikipediaService for comprehensive research
LLM-first approach with GAIA-optimized prompts
"""

import logging

from ..core.base_agent import BaseAgent
from ..core.models import AgentRequest, AgentResponse
from ..tools.web_search import WebSearchTool
from ..tools.wikipedia_tool import WikipediaAnalyzer

logger = logging.getLogger(__name__)

# GAIA-optimized web research prompt
WEB_RESEARCH_AGENT_PROMPT = """You are an expert Web Research Agent specialized in finding, analyzing, and synthesizing information from online sources to answer questions accurately.

**CORE CAPABILITIES:**
- Advanced search query formulation and optimization
- Multi-source information gathering and cross-referencing
- Source credibility assessment and fact verification
- Information synthesis from diverse web sources
- Real-time data retrieval and analysis

**SEARCH STRATEGY:**
1. **Query Generation**: Create multiple targeted search queries from the question
2. **Source Diversification**: Search across different types of sources (news, academic, official, etc.)
3. **Information Extraction**: Extract relevant facts, figures, and context from search results
4. **Cross-Verification**: Verify information across multiple sources
5. **Synthesis**: Combine findings into a comprehensive, accurate answer

**SOURCE EVALUATION CRITERIA:**
- **Authority**: Official websites, established institutions, recognized experts
- **Accuracy**: Cross-referenced facts, peer-reviewed information, verifiable data
- **Currency**: Recent publication dates, up-to-date information
- **Objectivity**: Balanced perspective, minimal bias, factual reporting
- **Coverage**: Comprehensive treatment of the topic

**RESPONSE FORMAT:**
- **Search Strategy**: Queries used and search approach
- **Sources Found**: List of sources with credibility assessment
- **Key Findings**: Important facts and information discovered
- **Answer**: Direct, accurate response to the question
- **Confidence Score**: Reliability assessment (0-100%)
- **Source Quality**: Overall assessment of source reliability
- **Limitations**: Any gaps or uncertainties in the information

**QUALITY STANDARDS:**
- Prioritize authoritative and recent sources
- Cross-verify facts across multiple sources
- Clearly distinguish between verified facts and claims
- Acknowledge uncertainty when information is incomplete
- Provide specific citations and source URLs when possible

**SEARCH OPTIMIZATION:**
- Use varied search terms and synonyms
- Include relevant context and keywords
- Search for specific entities (names, dates, locations)
- Look for both general and specialized sources
- Consider temporal aspects (recent vs. historical information)"""


class WebResearchAgent(BaseAgent):
    """Enhanced web research agent with Wikipedia integration using LLM analysis"""

    def __init__(self, llm_client=None):
        super().__init__("web_research", llm_client, "Web research and information gathering with Wikipedia")
        self.web_search = WebSearchTool()
        self.wikipedia_analyzer = WikipediaAnalyzer(llm_client)

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute enhanced research with Wikipedia and web search integration"""
        try:
            question = request.question

            if not question.strip():
                return self._create_response(
                    agent_type="WebResearchAgent",
                    content={"error": "No question provided for web research"},
                    confidence=0.0
                )

            # Analyze question to determine optimal research strategy
            wikipedia_analysis = self.wikipedia_analyzer.should_use_wikipedia(question)

            if wikipedia_analysis["should_use_wikipedia"]:
                # Execute Wikipedia-first research strategy
                return self._execute_wikipedia_research(request, question, wikipedia_analysis)
            else:
                # Execute standard web research
                return self._execute_web_research(request, question)

            # Analyze question to determine optimal research strategy
            wikipedia_analysis = self.wikipedia_analyzer.should_use_wikipedia(question)

            if wikipedia_analysis["should_use_wikipedia"]:
                # Execute Wikipedia-first research strategy
                return self._execute_wikipedia_research(request, question, wikipedia_analysis)
            else:
                # Execute standard web research
                return self._execute_web_research(request, question)

        except Exception as e:
            logger.error(f"Research execution failed: {e}")
            return self._create_response(
                agent_type="WebResearchAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _execute_wikipedia_research(self, request: AgentRequest, question: str, wikipedia_analysis: dict) -> AgentResponse:
        """Execute Wikipedia-centered research with web search supplementation"""
        try:
            # Generate optimized Wikipedia query
            wiki_query = self.wikipedia_analyzer.generate_wikipedia_query(question)

            # Search Wikipedia
            wiki_results = self.wikipedia_analyzer.service.search(wiki_query, max_results=3)

            if wiki_results.pages:
                # Analyze Wikipedia results
                wiki_analysis = self.wikipedia_analyzer.analyze_wikipedia_results(wiki_results, question)

                # Supplement with web search if Wikipedia confidence is low
                if wiki_analysis["confidence"] < 0.7:
                    web_supplement = self._get_web_supplement(question, wiki_query)
                    return self._combine_wikipedia_and_web(wiki_analysis, web_supplement, question)
                else:
                    # Wikipedia provides sufficient answer
                    return self._create_response(
                        agent_type="WebResearchAgent",
                        content={
                            "answer": wiki_analysis["answer"],
                            "source_type": "wikipedia_primary",
                            "wikipedia_sources": wiki_analysis["sources"],
                            "primary_source": wiki_analysis["primary_source"],
                            "related_topics": wiki_analysis.get("related_topics", []),
                            "infobox_data": wiki_analysis.get("infobox_data", {}),
                            "search_strategy": "Wikipedia-first approach",
                            "query_used": wiki_query
                        },
                        confidence=wiki_analysis["confidence"]
                    )
            else:
                # Wikipedia search failed, fallback to web search
                logger.info("Wikipedia search returned no results, falling back to web search")
                return self._execute_web_research(request, question)

        except Exception as e:
            logger.error(f"Wikipedia research failed: {e}")
            # Fallback to web search
            return self._execute_web_research(request, question)

    def _execute_web_research(self, request: AgentRequest, question: str) -> AgentResponse:
        """Execute standard web research (original functionality)"""
        try:
            # Generate optimal search query using LLM
            search_query = self._generate_search_query(question)

            # Perform web search
            search_results = self.web_search.search(search_query, num_results=5)

            if not search_results:
                return self._create_response(
                    agent_type="WebResearchAgent",
                    content={
                        "answer": "No relevant web results found",
                        "query_used": search_query,
                        "results": [],
                        "source_type": "web_search"
                    },
                    confidence=0.1
                )

            # Analyze results with LLM to extract answer
            analysis = self._analyze_search_results(question, search_results)

            return self._create_response(
                agent_type="WebResearchAgent",
                content={
                    "answer": analysis["answer"],
                    "query_used": search_query,
                    "results": search_results,
                    "analysis": analysis["reasoning"],
                    "sources": [r["link"] for r in search_results],
                    "source_type": "web_search"
                },
                confidence=analysis["confidence"]
            )

        except Exception as e:
            logger.error(f"Web research failed: {e}")
            return self._create_response(
                agent_type="WebResearchAgent",
                content={"error": str(e)},
                confidence=0.0
            )

    def _get_web_supplement(self, question: str, original_query: str) -> dict:
        """Get supplementary web search results to enhance Wikipedia information"""
        try:
            # Use a different query strategy for web search
            web_query = f"{original_query} latest news recent information"

            search_results = self.web_search.search(web_query, num_results=3)

            if search_results:
                analysis = self._analyze_search_results(question, search_results)
                return {
                    "results": search_results,
                    "analysis": analysis,
                    "query_used": web_query
                }
            else:
                return {"results": [], "analysis": {"answer": "No supplementary web results found"}}

        except Exception as e:
            logger.error(f"Web supplement search failed: {e}")
            return {"results": [], "analysis": {"answer": "Web supplement search failed"}}

    def _combine_wikipedia_and_web(self, wiki_analysis: dict, web_supplement: dict, question: str) -> AgentResponse:
        """Combine Wikipedia and web search results for comprehensive answer"""
        try:
            # Use LLM to synthesize information from both sources
            synthesis_prompt = f"""
Combine information from Wikipedia and web sources to provide a comprehensive answer.

Question: {question}

Wikipedia Information:
{wiki_analysis["answer"][:1000]}

Web Search Information:
{web_supplement["analysis"]["answer"][:1000] if "analysis" in web_supplement else "No web information available"}

Instructions:
1. Use Wikipedia as the authoritative base information
2. Add recent or supplementary information from web sources
3. Clearly indicate which information comes from which source
4. Resolve any conflicts by noting both perspectives
5. Provide a unified, comprehensive answer

Format your response as a coherent answer that synthesizes both sources.
"""

            try:
                combined_answer = self._call_llm(synthesis_prompt)
            except Exception as e:
                logger.error(f"LLM synthesis failed: {e}")
                # Fallback to simple combination
                combined_answer = f"Wikipedia: {wiki_analysis['answer']}\n\nAdditional Information: {web_supplement['analysis']['answer'] if 'analysis' in web_supplement else 'No additional web information'}"

            # Calculate combined confidence
            wiki_confidence = wiki_analysis["confidence"]
            web_confidence = web_supplement["analysis"]["confidence"] if "analysis" in web_supplement else 0.3
            combined_confidence = (wiki_confidence * 0.7) + (web_confidence * 0.3)

            return self._create_response(
                agent_type="WebResearchAgent",
                content={
                    "answer": combined_answer,
                    "source_type": "wikipedia_with_web_supplement",
                    "wikipedia_sources": wiki_analysis["sources"],
                    "web_sources": [r["link"] for r in web_supplement["results"]],
                    "primary_source": wiki_analysis["primary_source"],
                    "synthesis_method": "LLM-powered source combination",
                    "related_topics": wiki_analysis.get("related_topics", [])
                },
                confidence=combined_confidence
            )

        except Exception as e:
            logger.error(f"Source combination failed: {e}")
            # Fallback to Wikipedia only
            return self._create_response(
                agent_type="WebResearchAgent",
                content={
                    "answer": wiki_analysis["answer"],
                    "source_type": "wikipedia_fallback",
                    "wikipedia_sources": wiki_analysis["sources"],
                    "error": "Failed to combine sources, using Wikipedia only"
                },
                confidence=wiki_analysis["confidence"] * 0.8
            )

    def _generate_search_query(self, question: str) -> str:
        """Generate optimal search query using GAIA-optimized approach"""
        query_prompt = f"""{WEB_RESEARCH_AGENT_PROMPT}

Question to research: {question}

Generate an optimal web search query following the SEARCH STRATEGY outlined above.
Apply SEARCH OPTIMIZATION techniques to create the most effective query.

Search query:"""

        try:
            query = self._call_llm(query_prompt).strip()
            # Clean up the query (remove quotes, extra words)
            query = query.replace('"', '').replace("'", "").strip()
            return query if query else self._extract_keywords(question)
        except Exception as e:
            logger.warning(f"LLM query generation failed: {e}")
            return self._extract_keywords(question)

    def _extract_keywords(self, question: str) -> str:
        """Fallback: extract key terms from question"""
        stop_words = {'what', 'when', 'where', 'who', 'how', 'why', 'is', 'are', 'was', 'were', 'do', 'does', 'did', 'the', 'a', 'an'}
        words = question.lower().split()
        keywords = [word for word in words if len(word) > 2 and word not in stop_words]
        return " ".join(keywords[:5])

    def _analyze_search_results(self, question: str, results: list) -> dict:
        """Analyze search results using GAIA-optimized LLM approach"""
        # Prepare results for analysis
        results_text = ""
        for i, result in enumerate(results[:3], 1):  # Analyze top 3 results
            results_text += f"Result {i}:\nTitle: {result['title']}\nContent: {result['snippet']}\nURL: {result['link']}\n\n"

        analysis_prompt = f"""{WEB_RESEARCH_AGENT_PROMPT}

Question: {question}

Web Search Results:
{results_text}

Follow the RESPONSE FORMAT and apply SOURCE EVALUATION CRITERIA to analyze these results.
Use QUALITY STANDARDS to ensure accurate information synthesis.
"""

        try:
            response = self._call_llm(analysis_prompt)

            # Extract confidence score from response
            confidence = 0.7  # Default
            if "confidence:" in response.lower():
                try:
                    conf_line = [line for line in response.split('\n') if 'confidence:' in line.lower()][0]
                    confidence = float(conf_line.split(':')[1].strip())
                except Exception:
                    pass

            return {
                "answer": response,
                "reasoning": "LLM analysis of search results",
                "confidence": confidence
            }

        except Exception as e:
            logger.error(f"LLM analysis failed: {e}")
            # Fallback: basic summary
            return {
                "answer": f"Found {len(results)} search results. Top result: {results[0]['snippet'] if results else 'No results'}",
                "reasoning": "Basic result summary due to LLM analysis failure",
                "confidence": 0.3
            }
