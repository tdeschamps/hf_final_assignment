"""
Core data models for the GAIA agent system
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from datetime import datetime


@dataclass
class AgentRequest:
    """Request object for agent operations"""
    question: str
    input_data: Dict[str, Any] = field(default_factory=dict)
    agent_type: Optional[str] = None
    attachments: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class AgentResponse:
    """Response object from agent operations"""
    agent_type: str
    content: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    status: str = "success"
    reasoning: str = ""
    sources: List[str] = field(default_factory=list)
    execution_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class GaiaRequest:
    """Main request object for GAIA system"""
    question: str
    attachments: List[str] = field(default_factory=list)
    category: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class GaiaResponse:
    """Main response object from GAIA system"""
    question: str
    answer: str
    confidence: float
    reasoning: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    agent_responses: List[AgentResponse] = field(default_factory=list)
    execution_time: float = 0.0
    status: str = "success"
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ValidationResult:
    """Result from validation operations"""
    is_valid: bool
    confidence: float
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    reasoning: str = ""
