"""멀티턴 컨텍스트 지원을 포함한 인텐트 라우터 노드"""

from typing import Any, Dict, List

from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.workflows.clients import LLMClient, get_llm_client
from app.workflows.nodes.base import BaseNode, NodeConfig
from app.workflows.nodes.context_resolver import ContextResolver
from app.workflows.prompts import get_prompt_manager

logger = get_logger(__name__)


class IntentClassification(BaseModel):
    """인텐트 분류 결과 모델"""

    intent: str = Field(
        description="One of: general_knowledge, document_search, web_search, hybrid_search"
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0", ge=0.0, le=1.0
    )
    reasoning: str = Field(
        description="Brief explanation of classification", max_length=200
    )
    requires_context: bool = Field(
        description="Whether previous conversation context is needed"
    )
    context_references: List[str] = Field(
        default_factory=list,
        description="List of pronouns or references that need context resolution",
    )


class IntentRouterNode(BaseNode):
    """
    멀티턴 컨텍스트 지원으로 사용자 인텐트를 분류하는 라우터 노드

    이 노드는 사용자 쿼리와 대화 기록을 분석하여 쿼리가
    다음 중 무엇을 필요로 하는지 결정합니다:
    1. 일반 지식 응답
    2. 문서 검색
    3. 웹 검색
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        config: NodeConfig | None = None,
        prompt_manager=None,
    ):
        """
        인텐트 라우터 노드 초기화

        Args:
            llm_client: LLM 클라이언트
            config: 노드 구성
            prompt_manager: 프롬프트 매니저
        """
        if config is None:
            config = NodeConfig(
                name="intent_router",
                description="Routes queries based on intent classification",
                required_inputs=["messages", "current_question"],
                required_outputs=["intent", "resolved_query"],
            )

        super().__init__(config)

        self.llm_client = llm_client or get_llm_client()
        self.prompt_manager = prompt_manager or get_prompt_manager()
        self.context_resolver = ContextResolver()

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        인텐트 분류 처리

        Args:
            state: 현재 워크플로우 상태

        Returns:
            업데이트된 상태
        """
        current_query = state.get("question", "")  # 수정된 필드명
        conversation_history = state.get("messages", [])

        if not current_query:
            self._logger.warning("No query provided for intent classification")
            state["intent"] = "general_knowledge"
            state["resolved_query"] = ""
            return state

        # 분류를 위한 프롬프트 구성
        classification_prompt = self._build_classification_prompt()
        messages = [{"role": "system", "content": classification_prompt}]

        # 대화 기록이 있으면 컨텍스트 추가
        if conversation_history:
            context_text = self.context_resolver.extract_context_for_prompt(
                conversation_history
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"{context_text}Current query to classify: {current_query}",
                }
            )
        else:
            messages.append(
                {"role": "user", "content": f"Query to classify: {current_query}"}
            )

        # 구조화된 응답 생성
        try:
            classification = await self.llm_client.generate_structured(
                messages=messages, response_model=IntentClassification
            )

            # 분류 결과로 상태 업데이트
            state["intent"] = classification.intent
            state["intent_confidence"] = classification.confidence
            state["intent_reasoning"] = classification.reasoning
            state["requires_context"] = classification.requires_context
            state["context_references"] = classification.context_references

            # 컨텍스트가 필요하고 기록이 있으면 쿼리 해결
            if classification.requires_context and conversation_history:
                resolved_query = await self.context_resolver.resolve_context(
                    self.llm_client,
                    current_query,
                    conversation_history,
                    classification.context_references,
                    self.prompt_manager
                )
                state["resolved_query"] = resolved_query
            else:
                state["resolved_query"] = current_query

            # 분류 로깅
            self._logger.info(
                f"Intent classified: {classification.intent} "
                f"(confidence: {classification.confidence:.2f})"
            )
            if classification.requires_context:
                self._logger.info(
                    f"Context references found: {classification.context_references}"
                )

            # 인텐트에 따른 다음 노드 결정
            state["__next_node__"] = self._determine_next_node(classification.intent)

        except Exception as e:
            self._logger.error(f"Intent classification failed: {e}")
            # 에러 시 일반 지식으로 기본 설정
            state["intent"] = "general_knowledge"
            state["intent_confidence"] = 0.0
            state["intent_reasoning"] = f"Classification failed: {str(e)}"
            state["resolved_query"] = current_query
            state["__next_node__"] = "general_knowledge_node"

        return state

    def _build_classification_prompt(self) -> str:
        """
        분류 프롬프트 구성

        Returns:
            분류를 위한 시스템 프롬프트
        """
        try:
            # 프롬프트 매니저에서 프롬프트 템플릿 가져오기
            return self.prompt_manager.get_by_role("system", "intent_classification")
        except KeyError:
            # 템플릿을 찾을 수 없는 경우 기본 프롬프트 사용
            self._logger.warning(
                "intent_classification prompt not found, using default prompt"
            )
            return """You are an intent classification system for a chatbot.
            Analyze the user's query and classify it into one of three categories:

            1. general_knowledge: Questions that can be answered with general knowledge, facts, or reasoning
            2. document_search: Questions that require searching through specific documents or files
            3. web_search: Questions that require current information from the web

            Also identify if the query contains references (like "it", "that", "this") that need
            context from previous conversation to understand.

            Provide your classification with confidence score and brief reasoning."""

    def _determine_next_node(self, intent: str) -> str:
        """
        인텐트에 따른 다음 노드 결정

        Args:
            intent: 분류된 인텐트

        Returns:
            다음 노드 이름
        """
        node_mapping = {
            "document_search": "document_search_node",
            "web_search": "web_search_node",
            "general_knowledge": "general_knowledge_node",
        }
        return node_mapping.get(intent, "general_knowledge_node")