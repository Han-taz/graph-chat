"""메모리 시스템 매니저 - PostgreSQL 기반 장/단기 메모리"""

import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import uuid

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import PostgresStore
from cachetools import TTLCache

from app.core.config import settings
from app.core.logging import get_logger
from app.db.embeddings import get_embedding_client

logger = get_logger(__name__)


class MemorySystemManager:
    """PostgreSQL 기반 장/단기 메모리 시스템 매니저"""

    def __init__(self, db_uri: Optional[str] = None):
        self.db_uri = db_uri or settings.DATABASE_URL_SYNC
        self.embedding_client = get_embedding_client()
        self.pool: Optional[AsyncConnectionPool] = None
        self.checkpointer: Optional[AsyncPostgresSaver] = None
        self.store: Optional[PostgresStore] = None

        # 캐시 설정
        self.cache = {
            'user_profiles': TTLCache(maxsize=1000, ttl=300),  # 5분
            'recent_messages': TTLCache(maxsize=5000, ttl=60),  # 1분
            'memory_search': TTLCache(maxsize=2000, ttl=600),  # 10분
        }

    async def setup_production_system(self) -> Tuple[AsyncPostgresSaver, PostgresStore]:
        """프로덕션 메모리 시스템 설정"""
        try:
            # psycopg 연결 풀 생성
            self.pool = AsyncConnectionPool(
                conninfo=self.db_uri,
                min_size=2,
                max_size=10,
                kwargs={"autocommit": True, "row_factory": dict_row}
            )

            # 체크포인터 설정 (풀 사용)
            self.checkpointer = AsyncPostgresSaver(self.pool)
            await self.checkpointer.setup()

            # PostgresStore용 별도 동기 연결 생성
            sync_conn = psycopg.connect(self.db_uri, autocommit=True, row_factory=dict_row)
            self.store = PostgresStore(
                conn=sync_conn,
                index={
                    "dims": settings.VECTOR_DIMENSION,
                    "embed": self.embedding_client.get_embeddings_model(),
                    "fields": ["content", "summary", "context"]
                }
            )
            await asyncio.to_thread(self.store.setup)

            logger.info("메모리 시스템 초기화 완료")
            return self.checkpointer, self.store

        except Exception as e:
            logger.error(f"메모리 시스템 초기화 실패: {e}")
            raise

    async def close(self):
        """리소스 정리"""
        if self.checkpointer and hasattr(self.checkpointer, 'aclose'):
            await self.checkpointer.aclose()
        if self.pool:
            await self.pool.close()
        logger.info("메모리 시스템 연결 종료")


class MultiUserMemoryManager:
    """멀티 사용자 메모리 관리 클래스"""

    def __init__(self, checkpointer: AsyncPostgresSaver, store: PostgresStore):
        self.checkpointer = checkpointer
        self.store = store

        # 캐시
        self.cache = {
            'memory_search': TTLCache(maxsize=2000, ttl=600),
            'user_profiles': TTLCache(maxsize=1000, ttl=300)
        }

    def get_thread_id(self, org_id: str, user_id: str, session_id: str) -> str:
        """계층적 스레드 ID 생성"""
        return f"org_{org_id}_user_{user_id}_session_{session_id}"

    def get_memory_namespace(self, org_id: str, user_id: str) -> Tuple[str, ...]:
        """장기 메모리 네임스페이스 생성"""
        return ("organizations", org_id, "users", user_id, "memories")

    def get_session_namespace(self, org_id: str, user_id: str) -> Tuple[str, ...]:
        """세션 네임스페이스 생성"""
        return ("organizations", org_id, "users", user_id, "sessions")

    def get_profile_namespace(self, org_id: str, user_id: str) -> Tuple[str, ...]:
        """사용자 프로필 네임스페이스 생성"""
        return ("organizations", org_id, "users", user_id, "profile")

    def get_user_config(self, org_id: str, user_id: str, session_id: str) -> Dict[str, Any]:
        """사용자별 LangGraph 설정 생성"""
        return {
            "configurable": {
                "thread_id": self.get_thread_id(org_id, user_id, session_id),
                "user_id": user_id,
                "org_id": org_id,
                "session_id": session_id
            }
        }

    async def store_user_memory(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        memory_data: Dict[str, Any]
    ) -> str:
        """사용자별 장기 메모리 저장"""
        try:
            namespace = self.get_memory_namespace(org_id, user_id)
            key = f"session_{session_id}_{datetime.now().isoformat()}_{uuid.uuid4().hex[:8]}"

            enhanced_data = {
                **memory_data,
                "org_id": org_id,
                "user_id": user_id,
                "session_id": session_id,
                "timestamp": datetime.now().isoformat(),
                "memory_type": memory_data.get("memory_type", "conversation")
            }

            await asyncio.to_thread(
                self.store.put,
                namespace,  # 첫 번째 위치 인수
                key,  # 두 번째 위치 인수
                enhanced_data  # 세 번째 위치 인수
            )

            logger.debug(f"사용자 메모리 저장 완료: {org_id}/{user_id}/{session_id}")
            return key

        except Exception as e:
            logger.error(f"사용자 메모리 저장 실패: {e}")
            raise

    async def search_user_memories(
        self,
        org_id: str,
        user_id: str,
        query: str,
        limit: int = 5,
        memory_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """사용자별 장기 메모리 검색 (의미 검색)"""
        try:
            # 캐시 키 생성
            cache_key = f"{org_id}:{user_id}:{hash(query)}:{limit}:{memory_type}"

            if cache_key in self.cache['memory_search']:
                logger.debug(f"캐시에서 메모리 검색 결과 반환: {cache_key}")
                return self.cache['memory_search'][cache_key]

            namespace = self.get_memory_namespace(org_id, user_id)

            # 필터 구성
            filter_dict = {"org_id": org_id, "user_id": user_id}
            if memory_type:
                filter_dict["memory_type"] = memory_type

            # 검색 실행 (namespace_prefix 첫 번째 위치 인수로 제공)
            try:
                results = await asyncio.to_thread(
                    self.store.search,
                    namespace,  # 첫 번째 위치 인수
                    query=query,
                    filter=filter_dict,
                    limit=limit
                )
            except Exception as e:
                logger.error(f"메모리 검색 실패: {e}")
                return []

            # 결과 포맷팅
            formatted_results = [
                {
                    "key": result.key,
                    "content": result.value.get("content", ""),
                    "summary": result.value.get("summary", ""),
                    "context": result.value.get("context", ""),
                    "relevance_score": result.score,
                    "timestamp": result.value.get("timestamp"),
                    "session_id": result.value.get("session_id"),
                    "memory_type": result.value.get("memory_type", "conversation")
                }
                for result in results
            ]

            # 캐시에 저장
            self.cache['memory_search'][cache_key] = formatted_results

            logger.debug(f"사용자 메모리 검색 완료: {org_id}/{user_id}, {len(formatted_results)}개 결과")
            return formatted_results

        except Exception as e:
            logger.error(f"사용자 메모리 검색 실패: {e}")
            return []

    async def get_user_profile(self, org_id: str, user_id: str) -> Dict[str, Any]:
        """사용자 프로필 조회"""
        try:
            # 캐시 확인
            cache_key = f"{org_id}:{user_id}"
            if cache_key in self.cache['user_profiles']:
                return self.cache['user_profiles'][cache_key]

            namespace = self.get_profile_namespace(org_id, user_id)

            profile = await asyncio.to_thread(
                self.store.get,
                namespace,  # 첫 번째 위치 인수
                "current"  # 두 번째 위치 인수
            )

            if profile:
                profile_data = profile.value
                self.cache['user_profiles'][cache_key] = profile_data
                return profile_data

            # 기본 프로필 반환
            default_profile = {
                "org_id": org_id,
                "user_id": user_id,
                "created_at": datetime.now().isoformat(),
                "preferences": {},
                "interaction_count": 0
            }

            return default_profile

        except Exception as e:
            logger.error(f"사용자 프로필 조회 실패: {e}")
            return {
                "org_id": org_id,
                "user_id": user_id,
                "error": str(e)
            }

    async def update_user_profile(
        self,
        org_id: str,
        user_id: str,
        profile_data: Dict[str, Any]
    ):
        """사용자 프로필 업데이트"""
        try:
            namespace = self.get_profile_namespace(org_id, user_id)

            # 기존 프로필 조회
            current_profile = await self.get_user_profile(org_id, user_id)

            # 프로필 업데이트
            updated_profile = {
                **current_profile,
                **profile_data,
                "updated_at": datetime.now().isoformat()
            }

            await asyncio.to_thread(
                self.store.put,
                namespace,  # 첫 번째 위치 인수
                "current",  # 두 번째 위치 인수
                updated_profile  # 세 번째 위치 인수
            )

            # 캐시 무효화
            cache_key = f"{org_id}:{user_id}"
            self.cache['user_profiles'].pop(cache_key, None)

            logger.debug(f"사용자 프로필 업데이트 완료: {org_id}/{user_id}")

        except Exception as e:
            logger.error(f"사용자 프로필 업데이트 실패: {e}")
            raise

    async def get_recent_messages(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """최근 메시지 조회 (단기 메모리에서)"""
        try:
            config = self.get_user_config(org_id, user_id, session_id)

            # 체크포인트에서 상태 조회
            state = await self.checkpointer.aget(config)

            if state and hasattr(state, 'values'):
                # state.values가 메서드인지 속성인지 확인
                values = state.values() if callable(state.values) else state.values
                if values and isinstance(values, dict) and "messages" in values:
                    messages = values["messages"]
                    return messages[-limit:] if len(messages) > limit else messages

            return []

        except Exception as e:
            logger.error(f"최근 메시지 조회 실패: {e}")
            return []

    async def delete_user_session(
        self,
        org_id: str,
        user_id: str,
        session_id: str
    ):
        """특정 세션 삭제"""
        try:
            # 체크포인터에서 세션 삭제
            config = self.get_user_config(org_id, user_id, session_id)

            # 세션의 모든 체크포인트 조회 및 삭제
            checkpoints = []
            async for checkpoint in self.checkpointer.alist(config):
                checkpoints.append(checkpoint.id)

            for checkpoint_id in checkpoints:
                await self.checkpointer.adelete(checkpoint_id)

            # 세션 메타데이터 삭제
            session_namespace = self.get_session_namespace(org_id, user_id)
            await asyncio.to_thread(
                self.store.delete,
                session_namespace,  # 첫 번째 위치 인수
                session_id  # 두 번째 위치 인수
            )

            logger.info(f"세션 삭제 완료: {org_id}/{user_id}/{session_id}")

        except Exception as e:
            logger.error(f"세션 삭제 실패: {e}")
            raise