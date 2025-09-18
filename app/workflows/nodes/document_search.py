"""문서 검색 노드 - PGVectorStore 기반"""

from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from app.core.logging import get_logger
from app.db.pgvector_manager import get_pgvector_manager
from app.workflows.nodes.base import BaseNode

logger = get_logger(__name__)


class DocumentSearchNode(BaseNode):
    """문서 검색 노드 - 내부 문서 벡터 DB 검색"""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        search_type: str = "similarity",
        k: int = 5,
        score_threshold: float = 0.7,
    ):
        """문서 검색 노드 초기화

        Args:
            collection_name: PGVector 컬렉션 이름
            search_type: 검색 타입 (similarity, mmr, similarity_score_threshold)
            k: 반환할 문서 수
            score_threshold: 유사도 임계값 (similarity_score_threshold 타입일 때)
        """
        super().__init__()
        self.pgvector_manager = get_pgvector_manager(collection_name)
        self.search_type = search_type
        self.k = k
        self.score_threshold = score_threshold

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """문서 검색 수행

        Args:
            state: 워크플로우 상태
                - question: 사용자 질문
                - optimized_query: 최적화된 쿼리 (있으면 사용)

        Returns:
            검색 결과가 포함된 상태
        """
        try:
            # 검색 쿼리 결정
            query = state.get("optimized_query") or state.get("question")

            if not query:
                logger.warning("검색 쿼리가 없습니다")
                return {
                    "document_search_results": [],
                    "document_search_context": "",
                    "error": "검색 쿼리가 없습니다",
                }

            logger.info(f"문서 검색 시작: query='{query}', type={self.search_type}")

            # 검색 수행
            if self.search_type == "similarity":
                results = await self._similarity_search(query)
            elif self.search_type == "mmr":
                results = await self._mmr_search(query)
            elif self.search_type == "similarity_score_threshold":
                results = await self._similarity_search_with_threshold(query)
            else:
                logger.warning(f"알 수 없는 검색 타입: {self.search_type}")
                results = await self._similarity_search(query)

            # 검색 결과 포맷팅
            formatted_results = self._format_results(results)
            context = self._create_context(results)

            logger.info(f"문서 검색 완료: {len(results)}개 문서 발견")

            return {
                "document_search_results": formatted_results,
                "document_search_context": context,
                "document_search_performed": True,
                "document_count": len(results),
            }

        except Exception as e:
            logger.error(f"문서 검색 실패: {e}")
            return {
                "document_search_results": [],
                "document_search_context": "",
                "document_search_performed": False,
                "error": str(e),
            }

    async def _similarity_search(self, query: str) -> List[Document]:
        """유사도 검색

        Args:
            query: 검색 쿼리

        Returns:
            검색된 문서 리스트
        """
        return await self.pgvector_manager.similarity_search(
            query=query,
            k=self.k
        )

    async def _mmr_search(self, query: str) -> List[Document]:
        """MMR 검색 (다양성 보장)

        Args:
            query: 검색 쿼리

        Returns:
            검색된 문서 리스트
        """
        return await self.pgvector_manager.max_marginal_relevance_search(
            query=query,
            k=self.k,
            fetch_k=self.k * 4,  # 초기에 더 많이 가져와서 다양성 확보
            lambda_mult=0.5  # 유사도와 다양성 균형
        )

    async def _similarity_search_with_threshold(self, query: str) -> List[Document]:
        """임계값 기반 유사도 검색

        Args:
            query: 검색 쿼리

        Returns:
            임계값 이상의 문서 리스트
        """
        results_with_scores = await self.pgvector_manager.similarity_search_with_score(
            query=query,
            k=self.k
        )

        # 점수 필터링 (코사인 유사도는 -1 ~ 1, 보통 0 ~ 1로 정규화)
        filtered_results = [
            doc for doc, score in results_with_scores
            if score >= self.score_threshold
        ]

        if len(filtered_results) < len(results_with_scores):
            logger.debug(
                f"점수 필터링: {len(results_with_scores)}개 → {len(filtered_results)}개"
            )

        return filtered_results

    def _format_results(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """검색 결과 포맷팅

        Args:
            documents: 검색된 문서 리스트

        Returns:
            포맷된 결과 리스트
        """
        formatted = []
        for idx, doc in enumerate(documents, 1):
            formatted.append({
                "rank": idx,
                "content": doc.page_content,
                "metadata": doc.metadata,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", None),
                "chunk_id": doc.metadata.get("chunk_id", None),
            })
        return formatted

    def _create_context(self, documents: List[Document]) -> str:
        """LLM에 전달할 컨텍스트 생성

        Args:
            documents: 검색된 문서 리스트

        Returns:
            컨텍스트 문자열
        """
        if not documents:
            return ""

        context_parts = []
        for idx, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "문서")
            page = doc.metadata.get("page", "")
            if page:
                source_info = f"{source} (페이지 {page})"
            else:
                source_info = source

            context_parts.append(
                f"[문서 {idx}] {source_info}\n"
                f"{doc.page_content}\n"
            )

        return "\n---\n".join(context_parts)

    async def search_with_rerank(
        self,
        query: str,
        rerank_model: Optional[str] = None
    ) -> List[Document]:
        """검색 후 재순위화 (향후 구현)

        Args:
            query: 검색 쿼리
            rerank_model: 재순위화 모델

        Returns:
            재순위화된 문서 리스트
        """
        # 1단계: 초기 검색
        initial_results = await self._similarity_search(query)

        # 2단계: 재순위화 (향후 구현)
        # TODO: Cohere Rerank, Cross-encoder 등 구현

        return initial_results

    def get_retriever(self, **kwargs):
        """리트리버 인스턴스 반환

        Args:
            **kwargs: 리트리버 설정 오버라이드

        Returns:
            VectorStoreRetriever 인스턴스
        """
        search_kwargs = {
            "k": self.k,
        }

        if self.search_type == "similarity_score_threshold":
            search_kwargs["score_threshold"] = self.score_threshold

        retriever_config = {
            "search_type": self.search_type,
            "search_kwargs": search_kwargs
        }
        retriever_config.update(kwargs)

        return self.pgvector_manager.as_retriever(**retriever_config)