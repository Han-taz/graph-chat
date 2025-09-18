"""컨텍스트 관리 시스템 - 대화 컨텍스트 유지 및 검색"""

import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Any

from app.core.logging import get_logger
from app.workflows.clients import get_llm_client
from .memory_manager import MultiUserMemoryManager

logger = get_logger(__name__)


class ContextManager:
    """대화 컨텍스트 관리 클래스"""

    def __init__(self, memory_manager: MultiUserMemoryManager):
        self.memory_manager = memory_manager
        self.llm_client = get_llm_client()

    async def get_conversation_context(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        current_message: str,
        context_window: int = 10,
        memory_search_limit: int = 3
    ) -> Dict[str, Any]:
        """종합적인 대화 컨텍스트 구성"""
        try:
            logger.debug(f"컨텍스트 구성 시작: {org_id}/{user_id}/{session_id}")

            # 1. 현재 세션의 최근 메시지 (단기 메모리)
            recent_messages = await self._get_recent_messages(
                org_id, user_id, session_id, context_window
            )

            # 2. 관련된 장기 메모리 검색 (의미 검색)
            # 이름 관련 질문인 경우 특별 처리
            if any(keyword in current_message for keyword in ["내 이름", "제 이름", "이름이 뭐", "이름을 알려"]):
                # 먼저 이름 선언을 찾기 위해 검색
                name_memories = await self.memory_manager.search_user_memories(
                    org_id, user_id, "이름은", limit=memory_search_limit * 2
                )

                # "내 이름은" 패턴이 있는 메모리 우선 선택
                name_declaration_memories = []
                other_memories = []

                for mem in name_memories:
                    content = mem.get("content", "")
                    if "내 이름은" in content or "제 이름은" in content:
                        name_declaration_memories.append(mem)
                    else:
                        other_memories.append(mem)

                # 이름 선언 메모리가 있으면 우선 사용
                if name_declaration_memories:
                    relevant_memories = name_declaration_memories[:memory_search_limit]
                    logger.debug(f"이름 선언 메모리 찾음: {len(relevant_memories)}개")
                else:
                    # 없으면 일반 검색 결과 사용
                    relevant_memories = await self.memory_manager.search_user_memories(
                        org_id, user_id, current_message, limit=memory_search_limit
                    )
            else:
                # 일반적인 메모리 검색
                relevant_memories = await self.memory_manager.search_user_memories(
                    org_id, user_id, current_message, limit=memory_search_limit
                )

            # 3. 사용자 프로필 및 선호도
            user_profile = await self.memory_manager.get_user_profile(org_id, user_id)

            # 4. 세션별 특수 컨텍스트
            session_context = await self._get_session_context(
                org_id, user_id, session_id
            )

            # 5. 컨텍스트 요약 생성
            context_summary = await self._generate_context_summary(
                recent_messages, relevant_memories, user_profile, current_message
            )

            # 메모리에서 찾은 중요 정보 직접 추가
            if relevant_memories:
                memory_info = []
                for mem in relevant_memories[:3]:  # 상위 3개
                    content = mem.get("content", "")
                    if content:
                        memory_info.append(content)
                if memory_info:
                    context_summary = f"[이전 대화 내용]\n" + "\n".join(memory_info) + f"\n\n[현재 상황]\n{context_summary}"

            context = {
                "recent_messages": recent_messages,
                "relevant_memories": [
                    {
                        "content": mem["content"],
                        "summary": mem["summary"],
                        "relevance_score": mem["relevance_score"],
                        "session_id": mem.get("session_id"),
                        "timestamp": mem.get("timestamp"),
                        "memory_type": mem.get("memory_type", "conversation")
                    }
                    for mem in relevant_memories
                ],
                "user_profile": user_profile,
                "session_context": session_context,
                "context_summary": context_summary,
                "context_generated_at": datetime.now().isoformat()
            }

            logger.debug(
                f"컨텍스트 구성 완료: {len(recent_messages)}개 최근 메시지, "
                f"{len(relevant_memories)}개 관련 메모리"
            )
            return context

        except Exception as e:
            logger.error(f"컨텍스트 구성 실패: {e}")
            return {
                "recent_messages": [],
                "relevant_memories": [],
                "user_profile": {},
                "session_context": {},
                "context_summary": "",
                "error": str(e)
            }

    async def _get_recent_messages(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        limit: int
    ) -> List[Dict[str, Any]]:
        """최근 메시지 가져오기 (단기 메모리)"""
        try:
            messages = await self.memory_manager.get_recent_messages(
                org_id, user_id, session_id, limit
            )

            # 메시지 포맷팅
            formatted_messages = []
            for msg in messages:
                if isinstance(msg, dict):
                    formatted_messages.append({
                        "role": msg.get("role", "unknown"),
                        "content": msg.get("content", ""),
                        "timestamp": msg.get("timestamp", datetime.now().isoformat()),
                        "type": msg.get("type", "text")
                    })
                else:
                    # LangChain Message 객체인 경우
                    formatted_messages.append({
                        "role": getattr(msg, "role", "unknown"),
                        "content": getattr(msg, "content", ""),
                        "timestamp": datetime.now().isoformat(),
                        "type": "text"
                    })

            return formatted_messages

        except Exception as e:
            logger.error(f"최근 메시지 조회 실패: {e}")
            return []

    async def _get_session_context(
        self,
        org_id: str,
        user_id: str,
        session_id: str
    ) -> Dict[str, Any]:
        """세션별 특수 컨텍스트 조회"""
        try:
            # 세션 메타데이터에서 컨텍스트 정보 추출
            session_namespace = self.memory_manager.get_session_namespace(org_id, user_id)

            session_data = await asyncio.to_thread(
                self.memory_manager.store.get,
                namespace=session_namespace,
                key=session_id
            )

            if session_data:
                session_info = session_data.value
                return {
                    "session_type": session_info.get("session_type", "chat"),
                    "created_at": session_info.get("created_at"),
                    "message_count": session_info.get("message_count", 0),
                    "initial_context": session_info.get("initial_context", {}),
                    "settings": session_info.get("settings", {})
                }

            return {}

        except Exception as e:
            logger.error(f"세션 컨텍스트 조회 실패: {e}")
            return {}

    async def _generate_context_summary(
        self,
        recent_messages: List[Dict[str, Any]],
        relevant_memories: List[Dict[str, Any]],
        user_profile: Dict[str, Any],
        current_message: str
    ) -> str:
        """AI를 사용한 컨텍스트 요약 생성"""
        try:
            # 컨텍스트 요약을 위한 프롬프트 구성
            summary_prompt = self._build_summary_prompt(
                recent_messages, relevant_memories, user_profile, current_message
            )

            # LLM을 사용한 요약 생성
            response = await self.llm_client.generate(
                messages=[{"role": "user", "content": summary_prompt}],
                temperature=0.3,  # 일관된 요약을 위해 낮은 temperature
                max_tokens=200
            )

            return response.strip() if response else ""

        except Exception as e:
            logger.error(f"컨텍스트 요약 생성 실패: {e}")
            return f"컨텍스트 요약 생성 중 오류 발생: {str(e)}"

    def _build_summary_prompt(
        self,
        recent_messages: List[Dict[str, Any]],
        relevant_memories: List[Dict[str, Any]],
        user_profile: Dict[str, Any],
        current_message: str
    ) -> str:
        """컨텍스트 요약을 위한 프롬프트 구성"""

        # 최근 대화 요약
        recent_conversation = ""
        if recent_messages:
            recent_parts = []
            for msg in recent_messages[-5:]:  # 최근 5개만
                role = msg.get("role", "unknown")
                content = msg.get("content", "")[:100]  # 100자로 제한
                recent_parts.append(f"{role}: {content}")
            recent_conversation = "\n".join(recent_parts)

        # 관련 메모리 요약 (원본 내용도 포함)
        memory_context = ""
        if relevant_memories:
            memory_parts = []
            for mem in relevant_memories:
                content = mem.get("content", "")[:150]  # 원본 내용
                summary = mem.get("summary", "")[:80]
                if content:
                    memory_parts.append(f"- {content}")
                elif summary:
                    memory_parts.append(f"- {summary}")
            memory_context = "\n".join(memory_parts)

        # 사용자 정보 요약
        user_info = ""
        if user_profile:
            preferences = user_profile.get("preferences", {})
            interaction_count = user_profile.get("interaction_count", 0)
            user_info = f"상호작용 횟수: {interaction_count}, 선호도: {preferences}"

        prompt = f"""다음 정보를 바탕으로 현재 대화의 컨텍스트를 요약해주세요:

현재 사용자 메시지: {current_message[:100]}

최근 대화:
{recent_conversation}

관련 이전 대화:
{memory_context}

사용자 정보: {user_info}

중요: 사용자의 이름, 선호도 등 개인정보가 있다면 반드시 포함하세요.
위 정보를 종합하여 현재 대화의 맥락과 사용자 정보를 간결한 한국어로 요약해주세요."""

        return prompt

    async def store_interaction_memory(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_response: str,
        context_used: Dict[str, Any],
        interaction_metadata: Optional[Dict[str, Any]] = None
    ):
        """상호작용을 장기 메모리에 저장"""
        try:
            # 상호작용 요약 생성
            interaction_summary = await self._generate_interaction_summary(
                user_message, assistant_response
            )

            # 메모리 데이터 구성
            memory_data = {
                "content": f"사용자: {user_message}\n어시스턴트: {assistant_response}",
                "summary": interaction_summary,
                "context": context_used.get("context_summary", ""),
                "memory_type": "conversation",
                "user_message": user_message,
                "assistant_response": assistant_response,
                "interaction_metadata": interaction_metadata or {},
                "context_sources": {
                    "recent_messages_count": len(context_used.get("recent_messages", [])),
                    "relevant_memories_count": len(context_used.get("relevant_memories", [])),
                    "had_user_profile": bool(context_used.get("user_profile"))
                }
            }

            # 장기 메모리에 저장
            memory_key = await self.memory_manager.store_user_memory(
                org_id, user_id, session_id, memory_data
            )

            # 사용자 프로필 업데이트 (상호작용 횟수 증가)
            await self._update_user_interaction_count(org_id, user_id)

            logger.debug(f"상호작용 메모리 저장 완료: {memory_key}")
            return memory_key

        except Exception as e:
            logger.error(f"상호작용 메모리 저장 실패: {e}")
            raise

    async def _generate_interaction_summary(
        self,
        user_message: str,
        assistant_response: str
    ) -> str:
        """상호작용 요약 생성"""
        try:
            summary_prompt = f"""다음 대화를 한 줄로 간결하게 요약해주세요:

사용자: {user_message[:200]}
어시스턴트: {assistant_response[:200]}

핵심 주제와 사용자의 요청 내용을 중심으로 요약해주세요."""

            response = await self.llm_client.generate(
                messages=[{"role": "user", "content": summary_prompt}],
                temperature=0.3,
                max_tokens=100
            )

            return response.strip() if response else f"사용자가 {user_message[:50]}...에 대해 질문함"

        except Exception as e:
            logger.error(f"상호작용 요약 생성 실패: {e}")
            return f"사용자가 {user_message[:30]}...에 대해 질문함"

    async def _update_user_interaction_count(self, org_id: str, user_id: str):
        """사용자 상호작용 횟수 업데이트"""
        try:
            user_profile = await self.memory_manager.get_user_profile(org_id, user_id)

            interaction_count = user_profile.get("interaction_count", 0) + 1
            last_interaction = datetime.now().isoformat()

            await self.memory_manager.update_user_profile(
                org_id, user_id,
                {
                    "interaction_count": interaction_count,
                    "last_interaction": last_interaction
                }
            )

        except Exception as e:
            logger.error(f"사용자 상호작용 횟수 업데이트 실패: {e}")

    async def get_contextual_suggestions(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        current_context: Dict[str, Any]
    ) -> List[str]:
        """컨텍스트 기반 대화 제안 생성"""
        try:
            # 최근 대화와 메모리를 바탕으로 제안 생성
            suggestions_prompt = f"""현재 대화 상황을 바탕으로 사용자가 다음에 물어볼 만한 질문 3개를 제안해주세요:

현재 컨텍스트: {current_context.get('context_summary', '')}

최근 대화 주제:
{chr(10).join([f"- {mem.get('summary', '')}" for mem in current_context.get('relevant_memories', [])[:3]])}

자연스럽고 도움이 될 만한 후속 질문을 간단한 문장으로 제안해주세요."""

            response = await self.llm_client.generate(
                messages=[{"role": "user", "content": suggestions_prompt}],
                temperature=0.7,
                max_tokens=150
            )

            # 응답을 줄 단위로 분리하여 제안 목록 생성
            suggestions = []
            if response:
                lines = response.strip().split('\n')
                for line in lines:
                    line = line.strip()
                    if line and (line.startswith('-') or line.startswith('•') or line[0].isdigit()):
                        # 불필요한 접두사 제거
                        clean_line = line.lstrip('-•123456789. ').strip()
                        if clean_line:
                            suggestions.append(clean_line)

            return suggestions[:3]  # 최대 3개만 반환

        except Exception as e:
            logger.error(f"컨텍스트 기반 제안 생성 실패: {e}")
            return []

    async def analyze_conversation_patterns(
        self,
        org_id: str,
        user_id: str,
        days: int = 7
    ) -> Dict[str, Any]:
        """사용자의 대화 패턴 분석"""
        try:
            # 최근 메모리 검색
            memories = await self.memory_manager.search_user_memories(
                org_id, user_id, "", limit=50
            )

            # 패턴 분석
            analysis = {
                "total_interactions": len(memories),
                "common_topics": [],
                "interaction_frequency": {},
                "preferred_interaction_times": [],
                "memory_retention": {}
            }

            # 주제별 분석
            topics = {}
            for memory in memories:
                summary = memory.get("summary", "")
                # 간단한 키워드 추출 (실제로는 더 정교한 NLP 분석 필요)
                words = summary.split()[:3]  # 처음 3단어를 주제로 간주
                topic_key = " ".join(words)
                topics[topic_key] = topics.get(topic_key, 0) + 1

            # 상위 주제들
            analysis["common_topics"] = sorted(
                topics.items(), key=lambda x: x[1], reverse=True
            )[:5]

            return analysis

        except Exception as e:
            logger.error(f"대화 패턴 분석 실패: {e}")
            return {"error": str(e)}