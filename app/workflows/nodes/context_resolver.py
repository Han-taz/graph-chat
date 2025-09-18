"""컨텍스트 해결 유틸리티"""

from typing import Dict, List

from app.core.logging import get_logger

logger = get_logger(__name__)


class ContextResolver:
    """대화 컨텍스트 해결을 위한 유틸리티 클래스"""

    @staticmethod
    def format_history(history: List[Dict[str, str]]) -> str:
        """
        대화 기록을 포맷팅

        Args:
            history: 대화 기록

        Returns:
            포맷팅된 대화 기록 문자열
        """
        if not history:
            return ""

        formatted = []
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            formatted.append(f"{role.capitalize()}: {content}")

        return "\n".join(formatted)

    @staticmethod
    async def resolve_context(
        llm_client,
        query: str,
        history: List[Dict[str, str]],
        references: List[str],
        prompt_manager=None
    ) -> str:
        """
        쿼리의 컨텍스트 참조 해결

        Args:
            llm_client: LLM 클라이언트
            query: 참조가 포함된 현재 쿼리
            history: 대화 기록
            references: 해결할 참조 목록
            prompt_manager: 프롬프트 매니저 (선택사항)

        Returns:
            참조가 해결된 쿼리
        """
        if not references:
            return query

        # 프롬프트 매니저가 없으면 기본 가져오기
        if prompt_manager is None:
            from app.workflows.prompts import get_prompt_manager
            prompt_manager = get_prompt_manager()

        # 컨텍스트 해결 프롬프트 생성
        history_text = ContextResolver.format_history(history)

        try:
            # 프롬프트 템플릿 사용
            system_prompt = prompt_manager.get("context_resolution_system")
            user_prompt = prompt_manager.get(
                "context_resolution_user",
                history_text=history_text,
                query=query,
                references=', '.join(references)
            )
        except KeyError:
            # 템플릿을 찾을 수 없는 경우 기본 프롬프트 사용
            logger.warning("Context resolution prompts not found, using defaults")
            system_prompt = "You are a context resolution assistant."
            user_prompt = f"""
            Given the conversation history, rewrite the following query by replacing
            pronouns and references with their specific meanings from the context.

            Conversation history:
            {history_text}

            Current query: {query}
            References to resolve: {', '.join(references)}

            Rewritten query (be specific and complete):
            """

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            resolved = await llm_client.generate(messages=messages)
            logger.info(f"Context resolved: {query} -> {resolved}")
            return resolved.strip()

        except Exception as e:
            logger.error(f"Context resolution failed: {e}")
            return query  # 실패 시 원본 쿼리 반환

    @staticmethod
    def extract_context_for_prompt(
        conversation_history: List[Dict[str, str]]
    ) -> str:
        """
        프롬프트를 위한 컨텍스트 추출

        Args:
            conversation_history: 대화 기록

        Returns:
            프롬프트에 포함할 컨텍스트 텍스트
        """
        if not conversation_history:
            return ""

        context_text = "Previous conversation:\n"
        for msg in conversation_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            context_text += f"{role.capitalize()}: {content}\n"
        context_text += "\n---\n\n"

        return context_text