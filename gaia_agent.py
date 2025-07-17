"""
Advanced GAIA Agent using LangGraph framework
Handles complex multi-step reasoning tasks with tools and sophisticated prompting
"""

import os
import tempfile
import re
from typing import List, Optional, TypedDict, Annotated
from pathlib import Path

# Custom prompts
from prompts import (
    GAIA_SYSTEM_PROMPT,
    QUESTION_ANALYSIS_PROMPT,
    FINAL_ANSWER_PROMPT
)

# LangGraph and LangChain imports
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

# AI Libraries
try:
    from langchain_openai import ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langchain_anthropic import ChatAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# Tool libraries
try:
    from serpapi import GoogleSearch
    SERPAPI_AVAILABLE = True
except ImportError:
    SERPAPI_AVAILABLE = False

try:
    from PIL import Image
    import PyPDF2
    from docx import Document
    import sympy as sp
    import numpy as np
    import matplotlib.pyplot as plt
    from bs4 import BeautifulSoup
    import pandas as pd
    import requests
    TOOLS_AVAILABLE = True
except ImportError:
    TOOLS_AVAILABLE = False


class AgentState(TypedDict):
    """State for the GAIA agent graph"""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    task_id: Optional[str]
    file_content: Optional[str]
    search_results: Optional[str]
    calculations: Optional[str]
    analysis_complete: bool
    final_answer: Optional[str]


# Tool definitions
@tool
def download_and_analyze_file(task_id: str, api_url: str = "https://agents-course-unit4-scoring.hf.space") -> str:
    """Download and analyze a file associated with a task_id."""
    try:
        file_url = f"{api_url}/files/{task_id}"
        response = requests.get(file_url, timeout=30)
        response.raise_for_status()

        # Get filename from Content-Disposition header if available
        filename = f"task_{task_id}_file"
        if 'Content-Disposition' in response.headers:
            cd = response.headers['Content-Disposition']
            filename_match = re.search(r'filename="([^"]*)"', cd)
            if filename_match:
                filename = filename_match.group(1)

        # Save to temp file
        temp_dir = tempfile.mkdtemp()
        file_path = os.path.join(temp_dir, filename)

        with open(file_path, 'wb') as f:
            f.write(response.content)

        # Analyze file based on extension
        file_ext = file_path.lower().split('.')[-1]
        content = ""

        if file_ext in ['txt', 'md', 'py', 'js', 'html', 'css', 'json', 'csv']:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

        elif file_ext == 'pdf':
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                content = "\n".join([page.extract_text() for page in reader.pages])

        elif file_ext in ['docx', 'doc']:
            doc = Document(file_path)
            content = "\n".join([paragraph.text for paragraph in doc.paragraphs])

        elif file_ext in ['xlsx', 'xls']:
            df = pd.read_excel(file_path)
            content = df.to_string()

        elif file_ext in ['png', 'jpg', 'jpeg', 'gif', 'bmp']:
            img = Image.open(file_path)
            content = f"Image file: {filename}, Size: {img.size}, Mode: {img.mode}"
            # TODO: Add vision model integration for image analysis

        return content[:5000]  # Limit content length

    except Exception as e:
        return f"Error downloading/analyzing file for task {task_id}: {e}"


@tool
def web_search(query: str, num_results: int = 3) -> str:
    """Perform web search using SerpAPI."""
    serpapi_key = os.getenv("SERPAPI_API_KEY")

    if not serpapi_key or not SERPAPI_AVAILABLE:
        return "Web search not available (missing SerpAPI key or library)"

    try:
        params = {
            "q": query,
            "num": num_results,
            "api_key": serpapi_key
        }

        search = GoogleSearch(params)
        results = search.get_dict()

        if "organic_results" in results:
            search_summary = []
            for result in results["organic_results"][:num_results]:
                title = result.get("title", "")
                snippet = result.get("snippet", "")
                link = result.get("link", "")
                search_summary.append(f"Title: {title}\nSnippet: {snippet}\nLink: {link}\n")

            return "\n".join(search_summary)

        return "No search results found"

    except Exception as e:
        return f"Web search error: {e}"


@tool
def calculate_expression(expression: str) -> str:
    """Perform mathematical calculations using sympy."""
    try:
        # Clean the expression
        expression = re.sub(r'[^\w\s+\-*/.()^=,]', '', expression)

        # Use sympy for symbolic math
        result = sp.sympify(expression)
        evaluated = sp.N(result)

        return str(evaluated)

    except Exception as e:
        try:
            # Fallback to basic eval (be careful in production!)
            result = eval(expression.replace('^', '**'))
            return str(result)
        except Exception:
            return f"Calculation error: {e}"





class GAIAAgent:
    """Advanced GAIA Agent using LangGraph framework"""

    def __init__(self):
        print("GAIAAgent initialized with LangGraph framework.")

        # Initialize LLM
        self.llm = None
        if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.1,
                api_key=os.getenv("OPENAI_API_KEY")
            )
            print("✅ OpenAI LLM initialized")
        elif ANTHROPIC_AVAILABLE and os.getenv("ANTHROPIC_API_KEY"):
            self.llm = ChatAnthropic(
                model="claude-3-haiku-20240307",
                temperature=0.1,
                api_key=os.getenv("ANTHROPIC_API_KEY")
            )
            print("✅ Anthropic LLM initialized")
        else:
            print("⚠️ No LLM available. Set OPENAI_API_KEY or ANTHROPIC_API_KEY")
            return

        # Available tools
        self.tools = [download_and_analyze_file, web_search, calculate_expression]

        # Create tool node
        self.tool_node = ToolNode(self.tools)

        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        # Create the graph
        self.graph = self._create_graph()

        print("✅ LangGraph agent graph created")

    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("analyze_question", self._analyze_question)
        workflow.add_node("decide_tools", self._decide_tools)
        workflow.add_node("use_tools", self.tool_node)
        workflow.add_node("generate_answer", self._generate_answer)

        # Add edges
        workflow.add_edge(START, "analyze_question")
        workflow.add_edge("analyze_question", "decide_tools")
        workflow.add_conditional_edges(
            "decide_tools",
            self._should_use_tools,
            {
                "use_tools": "use_tools",
                "generate_answer": "generate_answer"
            }
        )
        workflow.add_edge("use_tools", "generate_answer")
        workflow.add_edge("generate_answer", END)

        return workflow.compile()

    def _analyze_question(self, state: AgentState) -> AgentState:
        """Analyze the question and determine approach"""
        question = state["question"]

        analysis_prompt = ChatPromptTemplate.from_messages([
            ("system", GAIA_SYSTEM_PROMPT),
            ("human", QUESTION_ANALYSIS_PROMPT.format(question=question, task_id=state.get("task_id", "None")))
        ])

        chain = analysis_prompt | self.llm
        response = chain.invoke({"question": question})

        # Add analysis to messages
        messages = state["messages"] + [
            HumanMessage(content=f"Question: {question}"),
            AIMessage(content=response.content)
        ]

        return {
            **state,
            "messages": messages,
            "analysis_complete": True
        }

    def _decide_tools(self, state: AgentState) -> AgentState:
        """Decide which tools to use based on question analysis"""
        question = state["question"]
        task_id = state.get("task_id")

        # Check if we need tools
        tool_prompt = f"""
        Question: {question}
        Task ID: {task_id}

        Based on this question, determine which tools you need to use:
        1. download_and_analyze_file (if task_id exists and question relates to file content)
        2. web_search (if question needs current information)
        3. calculate_expression (if question involves math)

        Use the appropriate tools to gather the information needed.
        """

        response = self.llm_with_tools.invoke([
            SystemMessage(content=GAIA_SYSTEM_PROMPT),
            HumanMessage(content=tool_prompt)
        ])

        return {
            **state,
            "messages": state["messages"] + [response]
        }

    def _should_use_tools(self, state: AgentState) -> str:
        """Determine if tools should be used"""
        last_message = state["messages"][-1]

        # Check if the last message has tool calls
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return "use_tools"
        else:
            return "generate_answer"

    def _generate_answer(self, state: AgentState) -> AgentState:
        """Generate the final answer"""
        question = state["question"]

        # Extract information from messages
        file_content = state.get("file_content", "None")
        search_results = state.get("search_results", "None")
        calculations = state.get("calculations", "None")

        # Look for tool results in messages
        for msg in state["messages"]:
            if hasattr(msg, 'content') and isinstance(msg.content, str):
                if "file content:" in msg.content.lower():
                    file_content = msg.content
                elif "search results:" in msg.content.lower():
                    search_results = msg.content
                elif "calculation" in msg.content.lower():
                    calculations = msg.content

        final_prompt = ChatPromptTemplate.from_messages([
            ("system", GAIA_SYSTEM_PROMPT),
            ("human", FINAL_ANSWER_PROMPT.format(
                question=question,
                context="\n".join([
                    f"File content: {file_content}",
                    f"Search results: {search_results}",
                    f"Calculations: {calculations}"
                ])
            ))
        ])

        chain = final_prompt | self.llm
        response = chain.invoke({
            "question": question,
            "file_content": file_content,
            "search_results": search_results,
            "calculations": calculations
        })

        # Clean up the answer
        answer = response.content.strip()
        answer = re.sub(r'^(Answer:|Final answer:|The answer is:?)\s*', '', answer, flags=re.IGNORECASE)
        answer = re.sub(r'\s*(\.|\?|!)$', '', answer)
        answer = answer.strip()

        return {
            **state,
            "final_answer": answer,
            "messages": state["messages"] + [response]
        }

    def __call__(self, question: str, task_id: str = None) -> str:
        """Process a question and return the answer"""
        print(f"GAIAAgent processing question for task {task_id}")

        if not self.llm:
            return "No LLM available. Please set OPENAI_API_KEY or ANTHROPIC_API_KEY."

        try:
            # Initialize state
            initial_state = AgentState(
                messages=[],
                question=question,
                task_id=task_id,
                file_content=None,
                search_results=None,
                calculations=None,
                analysis_complete=False,
                final_answer=None
            )

            # Run the graph
            result = self.graph.invoke(initial_state)

            final_answer = result.get("final_answer", "Unable to generate answer")
            print(f"GAIAAgent returning answer: {final_answer}")
            return final_answer

        except Exception as e:
            error_msg = f"Error processing question: {e}"
            print(error_msg)
            return error_msg


def create_gaia_agent() -> GAIAAgent:
    """Factory function to create a GAIA agent"""
    return GAIAAgent()
