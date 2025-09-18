"""PGVectorStore 매니저 - LangChain PGVectorStore 래퍼"""

import asyncio
from typing import Dict, List, Optional, Any

from langchain_core.documents import Document
from langchain_postgres import PGVectorStore, PGEngine

from app.core.config import settings
from app.core.logging import get_logger
from app.db.embeddings import get_embedding_client

logger = get_logger(__name__)


class PGVectorManager:
    """PGVectorStore 관리 클래스"""

    def __init__(self, collection_name: str = None):
        """PGVectorStore 매니저 초기화

        Args:
            collection_name: 컬렉션 이름 (기본값: settings.PGVECTOR_COLLECTION)
        """
        self.collection_name = collection_name or settings.PGVECTOR_COLLECTION
        self.embedding_client = get_embedding_client()
        self.pg_engine = None
        self.vector_store = None
        self._initialized = False

    async def _initialize_store(self):
        """PGVectorStore 초기화 (비동기)"""
        if self._initialized:
            return

        try:
            # PGEngine 생성
            self.pg_engine = PGEngine.from_connection_string(
                url=settings.DATABASE_URL  # asyncpg URL 사용
            )

            # 테이블 초기화 (이미 존재하는 경우 스킵)
            try:
                await self.pg_engine.ainit_vectorstore_table(
                    table_name=self.collection_name,
                    vector_size=settings.VECTOR_DIMENSION
                )
            except Exception as e:
                # 테이블이 이미 존재하는 경우 무시
                if "already exists" in str(e):
                    logger.debug(f"테이블 '{self.collection_name}'이 이미 존재함")
                else:
                    raise

            # PGVectorStore 생성
            self.vector_store = await PGVectorStore.create(
                engine=self.pg_engine,
                table_name=self.collection_name,
                embedding_service=self.embedding_client.get_embeddings_model()
            )

            self._initialized = True
            logger.info(f"PGVectorStore 초기화 완료: collection={self.collection_name}")
        except Exception as e:
            logger.error(f"PGVectorStore 초기화 실패: {e}")
            raise

    async def ensure_initialized(self):
        """초기화 보장"""
        if not self._initialized:
            await self._initialize_store()

    async def add_documents(
        self,
        documents: List[Document],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """문서 추가

        Args:
            documents: LangChain Document 리스트
            ids: 문서 ID 리스트 (선택사항)

        Returns:
            추가된 문서 ID 리스트
        """
        await self.ensure_initialized()
        try:
            doc_ids = await self.vector_store.aadd_documents(documents, ids=ids)
            logger.info(f"{len(documents)}개 문서 추가 완료")
            return doc_ids
        except Exception as e:
            logger.error(f"문서 추가 실패: {e}")
            raise

    async def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """텍스트 추가

        Args:
            texts: 텍스트 리스트
            metadatas: 메타데이터 리스트
            ids: 문서 ID 리스트

        Returns:
            추가된 문서 ID 리스트
        """
        await self.ensure_initialized()
        try:
            doc_ids = await self.vector_store.aadd_texts(
                texts=texts,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"{len(texts)}개 텍스트 추가 완료")
            return doc_ids
        except Exception as e:
            logger.error(f"텍스트 추가 실패: {e}")
            raise

    async def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """유사도 검색

        Args:
            query: 검색 쿼리
            k: 반환할 문서 수
            filter: 메타데이터 필터

        Returns:
            유사한 문서 리스트
        """
        await self.ensure_initialized()
        try:
            results = await self.vector_store.asimilarity_search(
                query=query,
                k=k,
                filter=filter
            )
            logger.debug(f"'{query}' 검색 결과: {len(results)}개")
            return results
        except Exception as e:
            logger.error(f"유사도 검색 실패: {e}")
            raise

    async def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """점수와 함께 유사도 검색

        Args:
            query: 검색 쿼리
            k: 반환할 문서 수
            filter: 메타데이터 필터

        Returns:
            (문서, 점수) 튜플 리스트
        """
        await self.ensure_initialized()
        try:
            results = await self.vector_store.asimilarity_search_with_score(
                query=query,
                k=k,
                filter=filter
            )
            logger.debug(f"'{query}' 검색 결과 (점수 포함): {len(results)}개")
            return results
        except Exception as e:
            logger.error(f"점수 포함 검색 실패: {e}")
            raise

    async def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """MMR(Maximum Marginal Relevance) 검색

        Args:
            query: 검색 쿼리
            k: 반환할 문서 수
            fetch_k: 초기 검색할 문서 수
            lambda_mult: 다양성 조절 파라미터 (0: 최대 다양성, 1: 최대 유사도)
            filter: 메타데이터 필터

        Returns:
            MMR 기준으로 선택된 문서 리스트
        """
        await self.ensure_initialized()
        try:
            results = await self.vector_store.amax_marginal_relevance_search(
                query=query,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=lambda_mult,
                filter=filter
            )
            logger.debug(f"MMR 검색 결과: {len(results)}개")
            return results
        except Exception as e:
            logger.error(f"MMR 검색 실패: {e}")
            raise

    def as_retriever(self, **kwargs):
        """리트리버로 변환

        Args:
            **kwargs: 리트리버 설정
                - search_type: "similarity", "mmr", "similarity_score_threshold"
                - search_kwargs: 검색 파라미터 딕셔너리

        Returns:
            VectorStoreRetriever 인스턴스
        """
        default_kwargs = {
            "search_type": "similarity",
            "search_kwargs": {"k": 4}
        }
        default_kwargs.update(kwargs)

        return self.vector_store.as_retriever(**default_kwargs)

    def delete_collection(self):
        """컬렉션 삭제"""
        try:
            # 테이블 삭제 후 재생성
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            # 테이블 삭제
            loop.run_until_complete(
                self.pg_engine.adrop_vectorstore_table(
                    table_name=self.collection_name
                )
            )

            # 테이블 재생성
            loop.run_until_complete(
                self.pg_engine.ainit_vectorstore_table(
                    table_name=self.collection_name,
                    vector_size=settings.VECTOR_DIMENSION
                )
            )

            loop.close()

            logger.info(f"컬렉션 '{self.collection_name}' 삭제 및 재생성 완료")
        except Exception as e:
            logger.error(f"컬렉션 삭제 실패: {e}")
            raise

    def get_collection_info(self) -> Dict[str, Any]:
        """컬렉션 정보 조회

        Returns:
            컬렉션 정보 딕셔너리
        """
        try:
            # PGVectorStore는 직접적인 정보 조회 메서드가 없으므로
            # 기본 정보만 반환
            return {
                "collection_name": self.collection_name,
                "distance_strategy": "cosine",
                "vector_dimension": settings.VECTOR_DIMENSION,
                "database": settings.DB_NAME,
            }
        except Exception as e:
            logger.error(f"컬렉션 정보 조회 실패: {e}")
            return {}


# 싱글톤 인스턴스 관리
_pgvector_managers: Dict[str, PGVectorManager] = {}


def get_pgvector_manager(collection_name: str = None) -> PGVectorManager:
    """PGVectorManager 싱글톤 인스턴스 반환

    Args:
        collection_name: 컬렉션 이름

    Returns:
        PGVectorManager 인스턴스
    """
    collection = collection_name or settings.PGVECTOR_COLLECTION

    if collection not in _pgvector_managers:
        _pgvector_managers[collection] = PGVectorManager(collection)

    return _pgvector_managers[collection]