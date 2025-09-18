"""세션 관리 시스템 - 멀티 사용자, 멀티 세션 관리"""

import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import uuid

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import PostgresStore

from app.core.logging import get_logger

logger = get_logger(__name__)


class SessionManager:
    """멀티 사용자 세션 관리 클래스"""

    def __init__(self, checkpointer: AsyncPostgresSaver, store: PostgresStore):
        self.checkpointer = checkpointer
        self.store = store
        self.active_sessions: Dict[str, datetime] = {}

    def _get_session_namespace(self, org_id: str, user_id: str) -> tuple:
        """세션 네임스페이스 생성"""
        return ("organizations", org_id, "users", user_id, "sessions")

    def _generate_session_id(self, session_type: str = "chat") -> str:
        """새 세션 ID 생성"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        short_uuid = uuid.uuid4().hex[:8]
        return f"{session_type}_{timestamp}_{short_uuid}"

    async def create_session(
        self,
        org_id: str,
        user_id: str,
        session_type: str = "chat",
        initial_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """새 세션 생성"""
        try:
            session_id = self._generate_session_id(session_type)
            session_namespace = self._get_session_namespace(org_id, user_id)

            # 세션 메타데이터 구성
            session_metadata = {
                "session_id": session_id,
                "org_id": org_id,
                "user_id": user_id,
                "session_type": session_type,
                "created_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat(),
                "status": "active",
                "message_count": 0,
                "initial_context": initial_context or {},
                "settings": {
                    "auto_save": True,
                    "context_window": 20,
                    "max_memory_items": 100
                }
            }

            # 세션 저장
            await asyncio.to_thread(
                self.store.put,
                session_namespace,  # 첫 번째 위치 인수
                session_id,  # 두 번째 위치 인수
                session_metadata  # 세 번째 위치 인수
            )

            # 활성 세션 추적
            session_key = f"{org_id}:{user_id}:{session_id}"
            self.active_sessions[session_key] = datetime.now()

            logger.info(f"새 세션 생성: {org_id}/{user_id}/{session_id}")
            return session_id

        except Exception as e:
            logger.error(f"세션 생성 실패: {e}")
            raise

    async def get_session_metadata(
        self,
        org_id: str,
        user_id: str,
        session_id: str
    ) -> Optional[Dict[str, Any]]:
        """세션 메타데이터 조회"""
        try:
            session_namespace = self._get_session_namespace(org_id, user_id)

            result = await asyncio.to_thread(
                self.store.get,
                session_namespace,  # 첫 번째 위치 인수
                session_id  # 두 번째 위치 인수
            )

            if result:
                return result.value

            return None

        except Exception as e:
            logger.error(f"세션 메타데이터 조회 실패: {e}")
            return None

    async def update_session_activity(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        increment_message_count: bool = True
    ):
        """세션 활동 업데이트"""
        try:
            session_metadata = await self.get_session_metadata(org_id, user_id, session_id)

            if session_metadata:
                # 활동 시간 및 메시지 수 업데이트
                session_metadata["last_activity"] = datetime.now().isoformat()

                if increment_message_count:
                    session_metadata["message_count"] = session_metadata.get("message_count", 0) + 1

                # 업데이트 저장
                session_namespace = self._get_session_namespace(org_id, user_id)
                await asyncio.to_thread(
                    self.store.put,
                    session_namespace,  # 첫 번째 위치 인수
                    session_id,  # 두 번째 위치 인수
                    session_metadata  # 세 번째 위치 인수
                )

                # 활성 세션 추적 업데이트
                session_key = f"{org_id}:{user_id}:{session_id}"
                self.active_sessions[session_key] = datetime.now()

        except Exception as e:
            logger.error(f"세션 활동 업데이트 실패: {e}")

    async def list_user_sessions(
        self,
        org_id: str,
        user_id: str,
        limit: int = 50,
        include_inactive: bool = False
    ) -> List[Dict[str, Any]]:
        """사용자의 모든 세션 목록"""
        try:
            session_namespace = self._get_session_namespace(org_id, user_id)

            # 모든 세션 검색
            results = await asyncio.to_thread(
                self.store.search,
                session_namespace,  # 첫 번째 위치 인수
                query="",
                filter={"org_id": org_id, "user_id": user_id},
                limit=limit * 2  # 필터링을 위해 더 많이 가져옴
            )

            sessions = []
            for result in results:
                session_data = result.value

                # 활성 세션 필터링
                if not include_inactive and session_data.get("status") != "active":
                    continue

                sessions.append({
                    "session_id": result.key,
                    "session_type": session_data.get("session_type", "chat"),
                    "created_at": session_data.get("created_at"),
                    "last_activity": session_data.get("last_activity"),
                    "message_count": session_data.get("message_count", 0),
                    "status": session_data.get("status", "unknown")
                })

            # 최근 활동 순으로 정렬
            sessions.sort(
                key=lambda x: x["last_activity"] or "1970-01-01T00:00:00",
                reverse=True
            )

            return sessions[:limit]

        except Exception as e:
            logger.error(f"사용자 세션 목록 조회 실패: {e}")
            return []

    async def get_session_history(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """특정 세션의 대화 히스토리"""
        try:
            thread_id = f"org_{org_id}_user_{user_id}_session_{session_id}"
            config = {"configurable": {"thread_id": thread_id}}

            checkpoints = []
            count = 0

            # 체크포인트 히스토리 조회
            async for checkpoint in self.checkpointer.alist(config):
                if limit and count >= limit:
                    break

                checkpoint_data = {
                    "checkpoint_id": checkpoint.id,
                    "timestamp": checkpoint.timestamp,
                    "step": checkpoint.step,
                    "state": checkpoint.values,
                    "metadata": checkpoint.metadata
                }

                checkpoints.append(checkpoint_data)
                count += 1

            # 시간순 정렬 (최신 순)
            checkpoints.sort(key=lambda x: x["timestamp"], reverse=True)

            logger.debug(f"세션 히스토리 조회: {org_id}/{user_id}/{session_id}, {len(checkpoints)}개")
            return checkpoints

        except Exception as e:
            logger.error(f"세션 히스토리 조회 실패: {e}")
            return []

    async def archive_session(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        archive_reason: str = "user_request"
    ):
        """세션 아카이브 (비활성화)"""
        try:
            session_metadata = await self.get_session_metadata(org_id, user_id, session_id)

            if session_metadata:
                # 상태를 archived로 변경
                session_metadata.update({
                    "status": "archived",
                    "archived_at": datetime.now().isoformat(),
                    "archive_reason": archive_reason
                })

                # 업데이트 저장
                session_namespace = self._get_session_namespace(org_id, user_id)
                await asyncio.to_thread(
                    self.store.put,
                    session_namespace,  # 첫 번째 위치 인수
                    session_id,  # 두 번째 위치 인수
                    session_metadata  # 세 번째 위치 인수
                )

                # 활성 세션에서 제거
                session_key = f"{org_id}:{user_id}:{session_id}"
                self.active_sessions.pop(session_key, None)

                logger.info(f"세션 아카이브 완료: {org_id}/{user_id}/{session_id}")

        except Exception as e:
            logger.error(f"세션 아카이브 실패: {e}")
            raise

    async def delete_session(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        delete_checkpoints: bool = True
    ):
        """세션 완전 삭제"""
        try:
            if delete_checkpoints:
                # 체크포인터에서 세션 데이터 삭제
                thread_id = f"org_{org_id}_user_{user_id}_session_{session_id}"
                config = {"configurable": {"thread_id": thread_id}}

                # 모든 체크포인트 조회 및 삭제
                checkpoint_ids = []
                async for checkpoint in self.checkpointer.alist(config):
                    checkpoint_ids.append(checkpoint.id)

                for checkpoint_id in checkpoint_ids:
                    await self.checkpointer.adelete(checkpoint_id)

            # 세션 메타데이터 삭제
            session_namespace = self._get_session_namespace(org_id, user_id)
            await asyncio.to_thread(
                self.store.delete,
                namespace=session_namespace,
                key=session_id
            )

            # 활성 세션에서 제거
            session_key = f"{org_id}:{user_id}:{session_id}"
            self.active_sessions.pop(session_key, None)

            logger.info(f"세션 삭제 완료: {org_id}/{user_id}/{session_id}")

        except Exception as e:
            logger.error(f"세션 삭제 실패: {e}")
            raise

    async def cleanup_inactive_sessions(
        self,
        inactive_hours: int = 24,
        dry_run: bool = True
    ) -> List[str]:
        """비활성 세션 정리"""
        try:
            cutoff_time = datetime.now() - timedelta(hours=inactive_hours)
            cleanup_candidates = []

            # 활성 세션에서 오래된 것 찾기
            for session_key, last_activity in list(self.active_sessions.items()):
                if last_activity < cutoff_time:
                    cleanup_candidates.append(session_key)

                    if not dry_run:
                        # 세션 아카이브
                        org_id, user_id, session_id = session_key.split(":")
                        await self.archive_session(
                            org_id, user_id, session_id,
                            f"auto_cleanup_after_{inactive_hours}_hours"
                        )

            if dry_run:
                logger.info(f"정리 대상 세션: {len(cleanup_candidates)}개 (dry_run=True)")
            else:
                logger.info(f"비활성 세션 정리 완료: {len(cleanup_candidates)}개")

            return cleanup_candidates

        except Exception as e:
            logger.error(f"비활성 세션 정리 실패: {e}")
            return []

    async def get_session_statistics(
        self,
        org_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """세션 통계 조회"""
        try:
            stats = {
                "active_sessions": len(self.active_sessions),
                "total_organizations": 0,
                "total_users": 0,
                "session_types": {},
                "recent_activity": []
            }

            # 조직 및 사용자별 필터링
            if org_id and user_id:
                # 특정 사용자 통계
                sessions = await self.list_user_sessions(org_id, user_id, include_inactive=True)
                stats.update({
                    "user_total_sessions": len(sessions),
                    "user_active_sessions": len([s for s in sessions if s["status"] == "active"]),
                    "user_session_types": {}
                })

                for session in sessions:
                    session_type = session.get("session_type", "unknown")
                    stats["user_session_types"][session_type] = stats["user_session_types"].get(session_type, 0) + 1

            # 전체 활성 세션 분석
            org_set = set()
            user_set = set()

            for session_key in self.active_sessions.keys():
                parts = session_key.split(":")
                if len(parts) >= 3:
                    org_set.add(parts[0])
                    user_set.add(f"{parts[0]}:{parts[1]}")

            stats.update({
                "total_organizations": len(org_set),
                "total_users": len(user_set)
            })

            return stats

        except Exception as e:
            logger.error(f"세션 통계 조회 실패: {e}")
            return {"error": str(e)}

    def is_session_active(self, org_id: str, user_id: str, session_id: str) -> bool:
        """세션 활성 상태 확인"""
        session_key = f"{org_id}:{user_id}:{session_id}"
        return session_key in self.active_sessions