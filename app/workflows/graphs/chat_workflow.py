"""챗봇 메인 워크플로우 그래프"""

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.core.logging import get_logger
from app.workflows.nodes.document_search import DocumentSearchNode
from app.workflows.nodes.general import GeneralAssistantNode
from app.workflows.nodes.intent_router import IntentRouterNode
from app.workflows.nodes.web_search import WebSearchNode

logger = get_logger(__name__)


class ChatState(TypedDict):
    """챗봇 워크플로우 상태 - 메모리 시스템 통합"""

    # 입력
    question: str
    user_id: Optional[str]
    org_id: Optional[str]  # 조직 ID 추가
    session_id: Optional[str]
    user_location: Optional[str]  # 사용자 위치 정보

    # 의도 분류
    intent: Optional[str]
    confidence: Optional[float]
    intent_metadata: Optional[Dict[str, Any]]

    # 검색 관련
    needs_search: bool
    search_queries: Annotated[List[str], operator.add]  # 병렬 검색 쿼리들
    original_query: Optional[str]  # 원본 쿼리
    optimized_query: Optional[str]  # 최적화된 쿼리
    search_results: Annotated[List[Dict], operator.add]  # 웹 검색 결과
    search_context: Optional[str]  # 웹 검색 컨텍스트

    # 문서 검색 관련
    document_search_results: Optional[List[Dict]]  # 문서 검색 결과
    document_search_context: Optional[str]  # 문서 검색 컨텍스트

    # 메모리 및 컨텍스트 관리
    conversation_context: Optional[Dict[str, Any]]  # 종합 대화 컨텍스트
    recent_memories: Optional[List[Dict[str, Any]]]  # 관련 장기 메모리
    user_profile: Optional[Dict[str, Any]]  # 사용자 프로필
    context_summary: Optional[str]  # 컨텍스트 요약

    # 기존 이름 유지 (하위 호환성)
    conversation_history: Optional[List[Dict[str, Any]]]  # 이전 대화 기록

    # 응답
    response: Optional[str]
    response_metadata: Optional[Dict[str, Any]]
    suggestions: Optional[List[str]]  # 후속 질문 제안

    # 워크플로우 메타데이터
    last_node: Optional[str]
    error: Optional[str]
    execution_path: Annotated[List[str], operator.add]  # 실행 경로 추적
    memory_stored: Optional[bool]  # 메모리 저장 여부


class ChatWorkflow:
    """메인 챗봇 워크플로우"""

    def __init__(
        self,
        enable_parallel_search: bool = True,
        max_search_results: int = 5,
    ):
        """
        워크플로우 초기화

        Args:
            enable_parallel_search: 병렬 검색 활성화 여부
            max_search_results: 최대 검색 결과 수
        """
        self.enable_parallel_search = enable_parallel_search
        self.max_search_results = max_search_results

        # 노드 초기화
        self.intent_router = IntentRouterNode()
        self.general_assistant = GeneralAssistantNode()
        self.web_search = WebSearchNode(max_results=max_search_results)
        self.document_search = DocumentSearchNode(k=max_search_results)

        # 그래프 컴파일
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """LangGraph 워크플로우 구성"""

        # StateGraph 초기화
        builder = StateGraph(ChatState)

        # 노드 추가
        builder.add_node("classify_intent", self._classify_intent)
        builder.add_node("prepare_search", self._prepare_search)
        builder.add_node("web_search", self._web_search)
        builder.add_node("document_search", self._document_search)
        builder.add_node("hybrid_search", self._hybrid_search)
        builder.add_node("parallel_search", self._parallel_search)
        builder.add_node("merge_results", self._merge_results)
        builder.add_node("generate_response", self._generate_response)
        builder.add_node("handle_error", self._handle_error)

        # 엣지 추가 - 병렬 실행을 위한 구성
        # START에서 의도 분류 시작
        builder.add_edge(START, "classify_intent")

        # 의도 분류 후 조건부 라우팅
        builder.add_conditional_edges(
            "classify_intent",
            self._route_after_intent,
            {
                "document_search": "document_search",
                "prepare_search": "prepare_search",
                "hybrid_search": "hybrid_search",
                "direct_answer": "generate_response",
                "error": "handle_error",
            }
        )

        # 검색 준비 후 병렬 검색 또는 단일 검색
        builder.add_conditional_edges(
            "prepare_search",
            self._route_search_type,
            {
                "parallel": "parallel_search",
                "single": "web_search",
            }
        )

        # 병렬 검색 실행 (Send API 사용)
        builder.add_edge("parallel_search", "merge_results")

        # 검색 후 응답 생성
        builder.add_edge("web_search", "generate_response")
        builder.add_edge("document_search", "generate_response")

        # 병렬 결과 병합 후 응답 생성
        builder.add_edge("merge_results", "generate_response")

        # 하이브리드 검색 시 두 검색 병렬 실행
        builder.add_edge("hybrid_search", "merge_results")

        # 응답 생성 및 에러 처리는 END로
        builder.add_edge("generate_response", END)
        builder.add_edge("handle_error", END)

        # 그래프 컴파일
        return builder.compile()

    async def _classify_intent(self, state: ChatState) -> Dict[str, Any]:
        """의도 분류 노드"""
        try:
            # 실행 경로 추가
            execution_path = ["classify_intent"]

            # 의도 분류 실행
            result = await self.intent_router.process({
                "question": state["question"],
                "user_id": state.get("user_id"),
                "session_id": state.get("session_id"),
            })

            # 검색이 필요한 의도인지 확인
            intent = result.get("intent")
            needs_search = intent in ["web_search", "document_search", "hybrid_search"]

            return {
                "intent": result.get("intent"),
                "confidence": result.get("intent_confidence", 0.0),
                "intent_metadata": result.get("intent_reasoning"),
                "needs_search": needs_search,
                "execution_path": execution_path,
                "last_node": "classify_intent",
            }
        except Exception as e:
            logger.error(f"의도 분류 실패: {e}")
            return {
                "error": str(e),
                "execution_path": ["classify_intent"],
                "last_node": "classify_intent",
            }

    def _route_after_intent(self, state: ChatState) -> str:
        """의도 분류 후 라우팅"""
        if state.get("error"):
            return "error"

        intent = state.get("intent")
        if intent == "document_search":
            return "document_search"
        elif intent == "web_search":
            return "prepare_search"
        elif intent == "hybrid_search":
            return "hybrid_search"
        elif intent == "general_knowledge":
            return "direct_answer"
        else:
            return "direct_answer"

    async def _prepare_search(self, state: ChatState) -> Dict[str, Any]:
        """검색 준비 - 병렬 검색을 위한 쿼리 생성"""
        from app.workflows.nodes.query_optimizer import QueryOptimizer

        question = state["question"]
        intent = state.get("intent", "general")
        user_id = state.get("user_id")

        # 쿼리 최적화
        optimizer = QueryOptimizer()
        optimized_query = await optimizer.optimize(
            query=question,
            intent=intent,
            context=state.get("conversation_history"),
            user_location=state.get("user_location", "서울"),  # 기본값: 서울
            timestamp=self._get_timestamp_obj(),
        )

        # 검색 변형 생성
        queries = optimizer.generate_search_variants(optimized_query, max_variants=3)

        logger.info(f"Search queries prepared: {queries}")

        return {
            "search_queries": queries,
            "original_query": question,
            "optimized_query": optimized_query,
            "execution_path": ["prepare_search"],
            "last_node": "prepare_search",
        }

    def _route_search_type(self, state: ChatState) -> str:
        """검색 타입 라우팅 (병렬 또는 단일)"""
        if self.enable_parallel_search and len(state.get("search_queries", [])) > 1:
            return "parallel"
        return "single"

    async def _web_search(self, state: ChatState) -> Dict[str, Any]:
        """단일 웹 검색 실행"""
        try:
            query = state.get("search_queries", [state["question"]])[0]
            result = await self.web_search.search(query)

            search_context = ""
            if result["success"] and result["results"]:
                search_context = self.web_search.format_results_for_llm(
                    result["results"]
                )

            return {
                "search_results": [result],
                "search_context": search_context,
                "execution_path": ["web_search"],
                "last_node": "web_search",
            }
        except Exception as e:
            logger.error(f"웹 검색 실패: {e}")
            return {
                "error": str(e),
                "execution_path": ["web_search"],
                "last_node": "web_search",
            }

    def _parallel_search(self, state: ChatState) -> List[Send]:
        """병렬 검색을 위한 Send 명령 생성"""
        # Send API를 사용하여 각 쿼리를 병렬로 검색
        sends = []
        for query in state.get("search_queries", []):
            sends.append(
                Send(
                    "web_search",
                    {
                        "question": state["question"],
                        "search_queries": [query],
                        "user_id": state.get("user_id"),
                        "session_id": state.get("session_id"),
                    }
                )
            )

        # 실행 경로 업데이트
        return {
            "execution_path": ["parallel_search"],
            "last_node": "parallel_search",
            "sends": sends,  # Send 명령들 반환
        }

    async def _merge_results(self, state: ChatState) -> Dict[str, Any]:
        """병렬 검색 결과 병합 (웹 + 문서)"""
        web_results = state.get("search_results", [])
        doc_results = state.get("document_search_results", [])

        # 모든 결과를 하나의 컨텍스트로 병합
        merged_context = []
        seen_urls = set()

        for result_set in all_results:
            if result_set.get("success") and result_set.get("results"):
                for item in result_set["results"]:
                    # URL 중복 제거
                    url = item.get("link") if isinstance(item, dict) else item.link
                    if url not in seen_urls:
                        seen_urls.add(url)
                        if isinstance(item, dict):
                            merged_context.append(
                                f"[{item.get('title', '')}]\n"
                                f"{item.get('snippet', '')}\n"
                                f"출처: {url}"
                            )
                        else:
                            merged_context.append(
                                f"[{item.title}]\n"
                                f"{item.snippet}\n"
                                f"출처: {item.link}"
                            )

        return {
            "search_context": "\n\n".join(merged_context),
            "execution_path": ["merge_results"],
            "last_node": "merge_results",
        }

    async def _document_search(self, state: ChatState) -> Dict[str, Any]:
        """문서 검색 실행"""
        try:
            query = state.get("optimized_query") or state["question"]
            result = await self.document_search.process({
                "question": query,
                "optimized_query": query,
            })

            return {
                "document_search_results": result.get("document_search_results", []),
                "search_context": result.get("document_search_context", ""),
                "execution_path": ["document_search"],
                "last_node": "document_search",
            }
        except Exception as e:
            logger.error(f"문서 검색 실패: {e}")
            return {
                "error": str(e),
                "execution_path": ["document_search"],
                "last_node": "document_search",
            }

    def _hybrid_search(self, state: ChatState) -> List[Send]:
        """하이브리드 검색 (문서 + 웹 병렬)"""
        sends = []
        question = state["question"]

        # 문서 검색 Send
        sends.append(
            Send(
                "document_search",
                {
                    "question": question,
                    "optimized_query": state.get("optimized_query", question),
                    "user_id": state.get("user_id"),
                    "session_id": state.get("session_id"),
                }
            )
        )

        # 웹 검색 Send
        sends.append(
            Send(
                "web_search",
                {
                    "question": question,
                    "search_queries": [state.get("optimized_query", question)],
                    "user_id": state.get("user_id"),
                    "session_id": state.get("session_id"),
                }
            )
        )

        return {
            "execution_path": ["hybrid_search"],
            "last_node": "hybrid_search",
            "sends": sends,
        }

    async def _generate_response(self, state: ChatState) -> Dict[str, Any]:
        """최종 응답 생성"""
        try:
            # 컨텍스트 준비 (웹 검색 + 문서 검색 결과 모두 포함)
            web_context = state.get("search_context", "")
            doc_context = state.get("document_search_context", "")

            # 컨텍스트 결합
            context_parts = []
            if doc_context:
                context_parts.append("[내부 문서]\n" + doc_context)
            if web_context:
                context_parts.append("[웹 검색]\n" + web_context)

            context = "\n\n".join(context_parts) if context_parts else ""

            # 응답 생성
            result = await self.general_assistant.generate_response(
                question=state["question"],
                context=context if context else None,
            )

            return {
                "response": result.get("response"),
                "response_metadata": result.get("metadata"),
                "confidence": result.get("confidence"),
                "execution_path": ["generate_response"],
                "last_node": "generate_response",
            }
        except Exception as e:
            logger.error(f"응답 생성 실패: {e}")
            return {
                "error": str(e),
                "response": "죄송합니다. 답변을 생성하는 중 오류가 발생했습니다.",
                "execution_path": ["generate_response"],
                "last_node": "generate_response",
            }

    async def _handle_error(self, state: ChatState) -> Dict[str, Any]:
        """에러 처리"""
        error_msg = state.get("error", "알 수 없는 오류가 발생했습니다.")
        logger.error(f"워크플로우 에러: {error_msg}")

        return {
            "response": f"처리 중 오류가 발생했습니다: {error_msg}",
            "execution_path": ["handle_error"],
            "last_node": "handle_error",
        }

    async def run(
        self,
        question: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        config: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        워크플로우 실행

        Args:
            question: 사용자 질문
            user_id: 사용자 ID
            session_id: 세션 ID
            config: 실행 설정 (max_concurrency 등)

        Returns:
            실행 결과
        """
        # 초기 상태 설정
        initial_state = {
            "question": question,
            "user_id": user_id,
            "session_id": session_id,
            "needs_search": False,
            "search_queries": [],
            "search_results": [],
            "execution_path": [],
        }

        # 설정 기본값
        if config is None:
            config = {"max_concurrency": 3}  # 병렬 실행 제한

        try:
            # 그래프 실행
            result = await self.graph.ainvoke(initial_state, config)

            logger.info(
                f"워크플로우 완료 - 경로: {' -> '.join(result.get('execution_path', []))}"
            )

            return {
                "success": True,
                "response": result.get("response"),
                "intent": result.get("intent"),
                "confidence": result.get("confidence"),
                "execution_path": result.get("execution_path"),
                "metadata": {
                    "last_node": result.get("last_node"),
                    "search_performed": bool(result.get("search_results")),
                    "parallel_search": self.enable_parallel_search,
                }
            }
        except Exception as e:
            logger.error(f"워크플로우 실행 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "response": "죄송합니다. 요청을 처리할 수 없습니다.",
            }

    async def stream(
        self,
        question: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        config: Optional[Dict] = None,
    ):
        """
        스트리밍 모드로 워크플로우 실행

        Args:
            question: 사용자 질문
            user_id: 사용자 ID
            session_id: 세션 ID
            config: 실행 설정

        Yields:
            중간 실행 결과
        """
        initial_state = {
            "question": question,
            "user_id": user_id,
            "session_id": session_id,
            "needs_search": False,
            "search_queries": [],
            "search_results": [],
            "execution_path": [],
        }

        if config is None:
            config = {"max_concurrency": 3}

        try:
            # 스트리밍 실행
            async for event in self.graph.astream(initial_state, config):
                # 각 노드 실행 결과를 스트리밍
                for node_name, node_output in event.items():
                    yield {
                        "node": node_name,
                        "output": node_output,
                        "timestamp": self._get_timestamp(),
                    }
        except Exception as e:
            logger.error(f"스트리밍 실행 실패: {e}")
            yield {
                "error": str(e),
                "node": "error",
                "timestamp": self._get_timestamp(),
            }

    def _get_timestamp(self) -> str:
        """현재 타임스탬프 반환"""
        from datetime import datetime
        return datetime.now().isoformat()

    def _get_timestamp_obj(self) -> "datetime":
        """현재 타임스탬프 객체 반환"""
        from datetime import datetime
        return datetime.now()


# 편의 함수
def create_chat_workflow(
    enable_parallel_search: bool = True,
    max_search_results: int = 5,
) -> ChatWorkflow:
    """
    챗봇 워크플로우 생성

    Args:
        enable_parallel_search: 병렬 검색 활성화
        max_search_results: 최대 검색 결과 수

    Returns:
        ChatWorkflow 인스턴스
    """
    return ChatWorkflow(
        enable_parallel_search=enable_parallel_search,
        max_search_results=max_search_results,
    )


# 기본 워크플로우 인스턴스
default_workflow = None


def get_default_workflow() -> ChatWorkflow:
    """기본 워크플로우 인스턴스 반환 (싱글톤)"""
    global default_workflow
    if default_workflow is None:
        default_workflow = create_chat_workflow()
    return default_workflow