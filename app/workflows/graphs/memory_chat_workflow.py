"""메모리 시스템이 통합된 챗봇 워크플로우"""

import asyncio
import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict
import uuid

from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import PostgresStore

from app.core.logging import get_logger
from app.memory import MemorySystemManager, MultiUserMemoryManager, SessionManager, ContextManager
from app.workflows.nodes.document_search import DocumentSearchNode
from app.workflows.nodes.general import GeneralAssistantNode
from app.workflows.nodes.intent_router import IntentRouterNode
from app.workflows.nodes.web_search import WebSearchNode

logger = get_logger(__name__)


# 기존 ChatState 재사용
from app.workflows.graphs.chat_workflow import ChatState


class MemoryEnabledChatWorkflow:
    """메모리 시스템이 통합된 챗봇 워크플로우"""

    def __init__(
        self,
        enable_parallel_search: bool = True,
        max_search_results: int = 5,
        db_uri: Optional[str] = None
    ):
        """
        메모리 기반 워크플로우 초기화

        Args:
            enable_parallel_search: 병렬 검색 활성화 여부
            max_search_results: 최대 검색 결과 수
            db_uri: 데이터베이스 URI
        """
        self.enable_parallel_search = enable_parallel_search
        self.max_search_results = max_search_results

        # 메모리 시스템 매니저들
        self.memory_system_manager = None
        self.memory_manager = None
        self.session_manager = None
        self.context_manager = None

        # 노드 초기화
        self.intent_router = IntentRouterNode()
        self.general_assistant = GeneralAssistantNode()
        self.web_search = WebSearchNode(max_results=max_search_results)
        self.document_search = DocumentSearchNode(k=max_search_results)

        # 그래프 관련
        self.checkpointer = None
        self.store = None
        self.graph = None

    async def initialize_memory_system(self, db_uri: Optional[str] = None):
        """메모리 시스템 초기화"""
        try:
            # 메모리 시스템 매니저 초기화
            self.memory_system_manager = MemorySystemManager(db_uri)
            self.checkpointer, self.store = await self.memory_system_manager.setup_production_system()

            # 개별 매니저들 초기화
            self.memory_manager = MultiUserMemoryManager(self.checkpointer, self.store)
            self.session_manager = SessionManager(self.checkpointer, self.store)
            self.context_manager = ContextManager(self.memory_manager)

            # 그래프 컴파일
            self.graph = await self._build_memory_graph()

            logger.info("메모리 기반 워크플로우 초기화 완료")

        except Exception as e:
            logger.error(f"메모리 시스템 초기화 실패: {e}")
            raise

    async def _build_memory_graph(self) -> StateGraph:
        """메모리 시스템이 통합된 LangGraph 구성"""

        # StateGraph 초기화
        builder = StateGraph(ChatState)

        # 노드 추가
        builder.add_node("load_context", self._load_context)
        builder.add_node("classify_intent", self._classify_intent)
        builder.add_node("prepare_search", self._prepare_search)
        builder.add_node("web_search", self._web_search)
        builder.add_node("document_search", self._document_search)
        builder.add_node("hybrid_search", self._hybrid_search)
        builder.add_node("parallel_search", self._parallel_search)
        builder.add_node("merge_results", self._merge_results)
        builder.add_node("generate_response", self._generate_response)
        builder.add_node("store_memory", self._store_memory)
        builder.add_node("handle_error", self._handle_error)

        # 엣지 구성
        builder.add_edge(START, "load_context")
        builder.add_edge("load_context", "classify_intent")

        # 의도 분류 후 라우팅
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

        # 검색 후 응답 생성
        builder.add_edge("document_search", "generate_response")
        builder.add_edge("web_search", "generate_response")
        builder.add_edge("merge_results", "generate_response")

        # 검색 준비 후 병렬 처리
        builder.add_conditional_edges(
            "prepare_search",
            self._route_search_type,
            {
                "parallel": "parallel_search",
                "single": "web_search",
            }
        )

        builder.add_edge("parallel_search", "merge_results")
        builder.add_edge("hybrid_search", "merge_results")

        # 응답 생성 후 메모리 저장
        builder.add_edge("generate_response", "store_memory")
        builder.add_edge("store_memory", END)
        builder.add_edge("handle_error", END)

        # 체크포인터와 스토어와 함께 컴파일
        return builder.compile(
            checkpointer=self.checkpointer,
            store=self.store
        )

    async def _load_context(self, state: ChatState) -> Dict[str, Any]:
        """대화 컨텍스트 로드"""
        try:
            org_id = state.get("org_id")
            user_id = state.get("user_id")
            session_id = state.get("session_id")
            question = state.get("question", "")

            if not all([org_id, user_id, session_id]):
                logger.warning("org_id, user_id, session_id가 모두 필요합니다")
                return {"execution_path": ["load_context"]}

            # 대화 컨텍스트 로드
            conversation_context = await self.context_manager.get_conversation_context(
                org_id, user_id, session_id, question
            )

            # 세션 활동 업데이트
            await self.session_manager.update_session_activity(
                org_id, user_id, session_id, increment_message_count=False
            )

            return {
                "conversation_context": conversation_context,
                "recent_memories": conversation_context.get("relevant_memories", []),
                "user_profile": conversation_context.get("user_profile", {}),
                "context_summary": conversation_context.get("context_summary", ""),
                "conversation_history": conversation_context.get("recent_messages", []),
                "execution_path": ["load_context"],
                "last_node": "load_context",
            }

        except Exception as e:
            logger.error(f"컨텍스트 로드 실패: {e}")
            return {
                "error": str(e),
                "execution_path": ["load_context"],
                "last_node": "load_context",
            }

    async def _classify_intent(self, state: ChatState) -> Dict[str, Any]:
        """의도 분류 (컨텍스트 포함)"""
        try:
            # 컨텍스트 정보 포함하여 의도 분류
            enhanced_state = {
                "question": state["question"],
                "user_id": state.get("user_id"),
                "session_id": state.get("session_id"),
                "context_summary": state.get("context_summary", ""),
                "recent_memories": state.get("recent_memories", [])
            }

            result = await self.intent_router.process(enhanced_state)

            needs_search = result.get("intent") in ["web_search", "document_search", "hybrid_search"]

            return {
                "intent": result.get("intent"),
                "confidence": result.get("intent_confidence", 0.0),
                "intent_metadata": result.get("intent_reasoning"),
                "needs_search": needs_search,
                "execution_path": ["classify_intent"],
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
        else:
            return "direct_answer"

    async def _prepare_search(self, state: ChatState) -> Dict[str, Any]:
        """검색 준비"""
        # 기존 로직과 동일하지만 컨텍스트 활용
        from app.workflows.nodes.query_optimizer import QueryOptimizer

        try:
            optimizer = QueryOptimizer()

            # 컨텍스트를 활용한 쿼리 최적화
            context_info = {
                "context_summary": state.get("context_summary", ""),
                "recent_memories": state.get("recent_memories", [])
            }

            optimized_query = await optimizer.optimize(
                state["question"],
                context=context_info
            )

            search_queries = [optimized_query]
            if len(optimized_query) > 10:
                variations = await optimizer.generate_variations(optimized_query, max_variations=2)
                search_queries.extend(variations)

            return {
                "optimized_query": optimized_query,
                "search_queries": search_queries,
                "execution_path": ["prepare_search"],
                "last_node": "prepare_search",
            }

        except Exception as e:
            logger.error(f"검색 준비 실패: {e}")
            return {
                "error": str(e),
                "execution_path": ["prepare_search"],
                "last_node": "prepare_search",
            }

    def _route_search_type(self, state: ChatState) -> str:
        """검색 타입 라우팅"""
        search_queries = state.get("search_queries", [])
        return "parallel" if len(search_queries) > 1 and self.enable_parallel_search else "single"

    # 기존 검색 및 응답 생성 메서드들은 원본과 동일하게 유지
    async def _web_search(self, state: ChatState) -> Dict[str, Any]:
        """웹 검색"""
        try:
            result = await self.web_search.process(state)
            return {**result, "execution_path": ["web_search"], "last_node": "web_search"}
        except Exception as e:
            logger.error(f"웹 검색 실패: {e}")
            return {"error": str(e), "execution_path": ["web_search"], "last_node": "web_search"}

    async def _document_search(self, state: ChatState) -> Dict[str, Any]:
        """문서 검색"""
        try:
            result = await self.document_search.process(state)
            return {**result, "execution_path": ["document_search"], "last_node": "document_search"}
        except Exception as e:
            logger.error(f"문서 검색 실패: {e}")
            return {"error": str(e), "execution_path": ["document_search"], "last_node": "document_search"}

    async def _hybrid_search(self, state: ChatState) -> Dict[str, Any]:
        """하이브리드 검색"""
        try:
            # 병렬로 문서 검색과 웹 검색 실행
            sends = [
                Send("document_search", state),
                Send("web_search", state)
            ]

            return {
                "execution_path": ["hybrid_search"],
                "last_node": "hybrid_search",
                "sends": sends,
            }
        except Exception as e:
            logger.error(f"하이브리드 검색 실패: {e}")
            return {"error": str(e), "execution_path": ["hybrid_search"], "last_node": "hybrid_search"}

    async def _parallel_search(self, state: ChatState) -> Dict[str, Any]:
        """병렬 검색"""
        try:
            search_queries = state.get("search_queries", [state.get("question", "")])
            sends = []

            for query in search_queries:
                search_state = {**state, "question": query}
                sends.append(Send("web_search", search_state))

            return {
                "execution_path": ["parallel_search"],
                "last_node": "parallel_search",
                "sends": sends,
            }
        except Exception as e:
            logger.error(f"병렬 검색 실패: {e}")
            return {"error": str(e), "execution_path": ["parallel_search"], "last_node": "parallel_search"}

    async def _merge_results(self, state: ChatState) -> Dict[str, Any]:
        """검색 결과 병합"""
        try:
            web_context = state.get("search_context", "")
            doc_context = state.get("document_search_context", "")

            context_parts = []
            if doc_context:
                context_parts.append("[내부 문서]\n" + doc_context)
            if web_context:
                context_parts.append("[웹 검색]\n" + web_context)

            merged_context = "\n\n".join(context_parts)

            return {
                "search_context": merged_context,
                "execution_path": ["merge_results"],
                "last_node": "merge_results",
            }
        except Exception as e:
            logger.error(f"결과 병합 실패: {e}")
            return {"error": str(e), "execution_path": ["merge_results"], "last_node": "merge_results"}

    async def _generate_response(self, state: ChatState) -> Dict[str, Any]:
        """컨텍스트 기반 응답 생성"""
        try:
            # 모든 컨텍스트 정보를 종합하여 응답 생성
            web_context = state.get("search_context", "")
            doc_context = state.get("document_search_context", "")
            conversation_context = state.get("context_summary", "")

            # 컨텍스트 결합
            context_parts = []
            if conversation_context:
                context_parts.append("[대화 맥락]\n" + conversation_context)
            if doc_context:
                context_parts.append("[내부 문서]\n" + doc_context)
            if web_context:
                context_parts.append("[웹 검색]\n" + web_context)

            enhanced_context = "\n\n".join(context_parts) if context_parts else ""

            # 응답 생성
            result = await self.general_assistant.generate_response(
                question=state["question"],
                context=enhanced_context if enhanced_context else None,
            )

            # 후속 제안 생성
            suggestions = []
            if result.get("success"):
                try:
                    org_id = state.get("org_id")
                    user_id = state.get("user_id")
                    session_id = state.get("session_id")

                    if all([org_id, user_id, session_id]):
                        suggestions = await self.context_manager.get_contextual_suggestions(
                            org_id, user_id, session_id, state.get("conversation_context", {})
                        )
                except Exception as e:
                    logger.error(f"후속 제안 생성 실패: {e}")

            return {
                "response": result.get("response"),
                "response_metadata": result.get("metadata"),
                "confidence": result.get("confidence"),
                "suggestions": suggestions,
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

    async def _store_memory(self, state: ChatState) -> Dict[str, Any]:
        """상호작용을 장기 메모리에 저장"""
        try:
            org_id = state.get("org_id")
            user_id = state.get("user_id")
            session_id = state.get("session_id")
            question = state.get("question", "")
            response = state.get("response", "")

            if not all([org_id, user_id, session_id]) or not question or not response:
                logger.debug("메모리 저장을 위한 필수 정보 부족")
                return {
                    "memory_stored": False,
                    "execution_path": ["store_memory"],
                    "last_node": "store_memory",
                }

            # 상호작용을 장기 메모리에 저장
            await self.context_manager.store_interaction_memory(
                org_id, user_id, session_id,
                user_message=question,
                assistant_response=response,
                context_used=state.get("conversation_context", {}),
                interaction_metadata={
                    "intent": state.get("intent"),
                    "confidence": state.get("confidence"),
                    "search_performed": bool(state.get("search_context") or state.get("document_search_context")),
                    "suggestions_generated": len(state.get("suggestions", []))
                }
            )

            # 세션 활동 업데이트 (메시지 카운트 증가)
            await self.session_manager.update_session_activity(
                org_id, user_id, session_id, increment_message_count=True
            )

            return {
                "memory_stored": True,
                "execution_path": ["store_memory"],
                "last_node": "store_memory",
            }

        except Exception as e:
            logger.error(f"메모리 저장 실패: {e}")
            return {
                "memory_stored": False,
                "error": f"메모리 저장 오류: {str(e)}",
                "execution_path": ["store_memory"],
                "last_node": "store_memory",
            }

    async def _handle_error(self, state: ChatState) -> Dict[str, Any]:
        """에러 처리"""
        error_msg = state.get("error", "알 수 없는 오류가 발생했습니다.")
        logger.error(f"워크플로우 에러: {error_msg}")

        return {
            "response": f"처리 중 오류가 발생했습니다: {error_msg}",
            "memory_stored": False,
            "execution_path": ["handle_error"],
            "last_node": "handle_error",
        }

    async def run(
        self,
        question: str,
        org_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        config: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        메모리 기반 워크플로우 실행

        Args:
            question: 사용자 질문
            org_id: 조직 ID
            user_id: 사용자 ID
            session_id: 세션 ID (없으면 새로 생성)
            config: 실행 설정

        Returns:
            실행 결과
        """
        try:
            # 세션 ID 처리
            if not session_id:
                session_id = await self.session_manager.create_session(
                    org_id, user_id, "chat"
                )

            # 초기 상태 설정
            initial_state = {
                "question": question,
                "org_id": org_id,
                "user_id": user_id,
                "session_id": session_id,
                "needs_search": False,
                "search_queries": [],
                "search_results": [],
                "execution_path": [],
            }

            # LangGraph 설정
            graph_config = {
                "configurable": {
                    "thread_id": f"org_{org_id}_user_{user_id}_session_{session_id}",
                    "org_id": org_id,
                    "user_id": user_id,
                    "session_id": session_id
                }
            }

            if config:
                graph_config.update(config)

            # 그래프 실행
            result = await self.graph.ainvoke(initial_state, graph_config)

            logger.info(
                f"메모리 워크플로우 완료 - 경로: {' -> '.join(result.get('execution_path', []))}"
            )

            return {
                "success": True,
                "response": result.get("response"),
                "session_id": session_id,
                "intent": result.get("intent"),
                "confidence": result.get("confidence"),
                "suggestions": result.get("suggestions", []),
                "execution_path": result.get("execution_path"),
                "memory_stored": result.get("memory_stored", False),
                "context_used": bool(result.get("conversation_context")),
                "metadata": {
                    "last_node": result.get("last_node"),
                    "search_performed": bool(result.get("search_results") or result.get("document_search_results")),
                    "memory_enabled": True,
                }
            }

        except Exception as e:
            logger.error(f"메모리 워크플로우 실행 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "response": "죄송합니다. 요청을 처리할 수 없습니다.",
                "session_id": session_id,
            }

    async def close(self):
        """리소스 정리"""
        if self.memory_system_manager:
            await self.memory_system_manager.close()


# 편의 함수
async def create_memory_chat_workflow(
    enable_parallel_search: bool = True,
    max_search_results: int = 5,
    db_uri: Optional[str] = None
) -> MemoryEnabledChatWorkflow:
    """메모리 기반 채팅 워크플로우 생성 및 초기화"""
    workflow = MemoryEnabledChatWorkflow(
        enable_parallel_search=enable_parallel_search,
        max_search_results=max_search_results
    )

    await workflow.initialize_memory_system(db_uri)

    return workflow