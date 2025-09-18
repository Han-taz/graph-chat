"""LangGraph 상태 정의"""

from typing import Annotated, Any, TypedDict

from langgraph.graph import add_messages


class BaseState(TypedDict):
    """모든 워크플로우를 위한 기본 상태"""

    session_id: str
    user_id: str | None
    metadata: dict[str, Any]


class ChatState(BaseState):
    """채팅 워크플로우를 위한 상태"""

    messages: Annotated[list[dict[str, str]], add_messages]
    current_question: str | None
    context: str | None
    search_results: list[dict[str, Any]] | None
    intent: str | None
    


class DocumentProcessingState(BaseState):
    """문서 처리 워크플로우를 위한 상태"""

    document_path: str
    document_type: str
    content: str | None
    chunks: list[str] | None
    embeddings: list[list[float]] | None
    processing_status: str
    error_message: str | None


class QuestionGenerationState(BaseState):
    """질문 생성 워크플로우를 위한 상태"""

    topic: str
    difficulty: str
    question_count: int
    generated_questions: list[dict[str, Any]] | None
    validation_results: dict[str, Any] | None


class SearchState(BaseState):
    """검색 워크플로우를 위한 상태"""

    query: str
    search_type: str  # semantic, keyword, hybrid
    filters: dict[str, Any] | None
    results: list[dict[str, Any]] | None
    reranked_results: list[dict[str, Any]] | None
    total_count: int | None


class AnalysisState(BaseState):
    """State for analysis workflows"""

    input_data: dict[str, Any]
    analysis_type: str
    intermediate_results: dict[str, Any] | None
    final_results: dict[str, Any] | None
    summary: str | None


class WorkflowState(TypedDict):
    """Generic workflow state that can be extended"""

    # Core fields
    workflow_id: str
    workflow_name: str
    status: str  # pending, in_progress, completed, failed

    # Input/Output
    input_data: dict[str, Any]
    output_data: dict[str, Any] | None

    # Execution tracking
    current_step: str | None
    completed_steps: list[str]
    error: str | None

    # Metadata
    metadata: dict[str, Any]


class MultiAgentState(BaseState):
    """State for multi-agent workflows"""

    agents: list[str]
    current_agent: str | None
    agent_results: dict[str, Any]
    final_output: str | None
    coordination_plan: dict[str, Any] | None
