"""일반 지식 기반 답변 노드"""

from typing import Any, Dict, Optional

from app.core.logging import get_logger
from app.workflows.clients import LLMClient, get_llm_client
from app.workflows.prompts.manager import get_prompt_manager

logger = get_logger(__name__)


class GeneralAssistantNode:
    """LLM의 기본 지식을 활용한 일반 답변 생성 노드"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        stream: bool = False,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ):
        """
        일반 답변 노드 초기화

        Args:
            llm_client: LLM 클라이언트 (None이면 기본 클라이언트 사용)
            stream: 스트리밍 응답 여부
            temperature: 응답 창의성 제어 (0.0-1.0)
            max_tokens: 최대 토큰 수
        """
        self.llm_client = llm_client or get_llm_client()
        self.prompt_manager = get_prompt_manager()
        self.stream = stream
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def generate_response(
        self,
        question: str,
        context: Optional[str] = None,
        user_preferences: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        일반 지식 기반 답변 생성

        Args:
            question: 사용자 질문
            context: 추가 컨텍스트 (선택사항)
            user_preferences: 사용자 선호도 설정 (선택사항)

        Returns:
            답변 결과 딕셔너리
        """
        try:
            # 시스템 프롬프트 가져오기
            system_prompt = self.prompt_manager.get_by_role(
                "system",
                "general_assistant",
                timestamp=self._get_timestamp(),
                model_name=self.llm_client.model,
            )

            # 컨텍스트가 있으면 시스템 프롬프트에 추가
            if context:
                memory_section = f"\nPREVIOUS CONVERSATIONS AND MEMORY:\n{context}\n"
                system_prompt = system_prompt.replace("[MEMORY_SECTION]", memory_section)
                logger.debug(f"컨텍스트 포함된 시스템 프롬프트:\n{system_prompt}")
            else:
                system_prompt = system_prompt.replace("[MEMORY_SECTION]", "")
                logger.debug("컨텍스트 없음")

            # 사용자 프롬프트 구성 (컨텍스트는 이미 시스템 프롬프트에 포함됨)
            user_prompt = question

            # 메시지 구성
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            # LLM 호출
            if self.stream:
                response = await self._generate_streaming_response(messages)
            else:
                response = await self._generate_standard_response(messages)

            # 신뢰도 계산
            confidence = self._calculate_confidence(response["content"])

            return {
                "success": True,
                "response": response["content"],
                "confidence": confidence,
                "metadata": {
                    "node": "general_assistant",
                    "model": self.llm_client.model,
                    "temperature": self.temperature,
                    "streaming": self.stream,
                },
            }

        except Exception as e:
            logger.error(f"일반 답변 생성 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "fallback_response": self._get_fallback_response(),
            }

    async def _generate_standard_response(
        self, messages: list[Dict[str, str]]
    ) -> Dict[str, str]:
        """
        표준 응답 생성

        Args:
            messages: 대화 메시지 목록

        Returns:
            응답 내용
        """
        response = await self.llm_client.generate(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        # None 체크 및 예외 발생
        if response is None:
            logger.error(f"LLM이 None 반환. Messages: {messages}")
            raise ValueError("LLM이 응답을 생성하지 못했습니다 (None 반환)")

        return {"content": response}

    async def _generate_streaming_response(
        self, messages: list[Dict[str, str]]
    ) -> Dict[str, str]:
        """
        스트리밍 응답 생성

        Args:
            messages: 대화 메시지 목록

        Returns:
            전체 응답 내용
        """
        full_response = ""
        async for chunk in self.llm_client.stream(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        ):
            if chunk is not None:
                full_response += chunk

        # 빈 응답 처리
        if not full_response:
            raise ValueError("LLM 스트리밍이 빈 응답을 생성했습니다")

        return {"content": full_response}

    def _build_user_prompt(
        self, question: str, context: Optional[str] = None
    ) -> str:
        """
        사용자 프롬프트 구성

        Args:
            question: 사용자 질문
            context: 추가 컨텍스트

        Returns:
            구성된 프롬프트
        """
        if context:
            return f"컨텍스트: {context}\n\n질문: {question}"
        return question

    def _calculate_confidence(self, response: str) -> float:
        """
        응답 신뢰도 계산

        Args:
            response: LLM 응답

        Returns:
            신뢰도 점수 (0.0-1.0)
        """
        # None 또는 빈 문자열 체크
        if response is None or response == "":
            return 0.0

        # 간단한 휴리스틱 기반 신뢰도 계산
        confidence = 0.5  # 기본 신뢰도

        # 응답 길이 기반 조정
        if len(response) > 100:
            confidence += 0.2
        if len(response) > 500:
            confidence += 0.1

        # 불확실성 표현 체크
        uncertainty_phrases = [
            "아마도", "추측", "확실하지 않", "가능성",
            "일 수도", "인 것 같", "정확히는 모르겠"
        ]
        for phrase in uncertainty_phrases:
            if phrase in response:
                confidence -= 0.1
                break

        # 확신 표현 체크
        certainty_phrases = [
            "확실히", "분명히", "명확히", "정확히",
            "틀림없이", "반드시"
        ]
        for phrase in certainty_phrases:
            if phrase in response:
                confidence += 0.1
                break

        # 범위 제한
        return max(0.0, min(1.0, confidence))

    def _get_timestamp(self) -> str:
        """현재 타임스탬프 반환"""
        from datetime import datetime
        return datetime.now().isoformat()

    def _get_fallback_response(self) -> str:
        """폴백 응답 반환"""
        return "죄송합니다. 현재 답변을 생성할 수 없습니다. 잠시 후 다시 시도해 주세요."

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        LangGraph 노드 처리 함수

        Args:
            state: 워크플로우 상태

        Returns:
            업데이트된 상태
        """
        question = state.get("question", "")
        context = state.get("context")

        # 답변 생성
        result = await self.generate_response(
            question=question,
            context=context,
            user_preferences=state.get("user_preferences"),
        )

        # 상태 업데이트
        state["general_response"] = result
        state["last_node"] = "general_assistant"

        if result["success"]:
            state["response"] = result["response"]
            state["confidence"] = result["confidence"]
        else:
            state["error"] = result.get("error")
            state["response"] = result.get("fallback_response")

        return state


# 편의 함수
async def create_general_response(
    question: str,
    context: Optional[str] = None,
    stream: bool = False,
) -> Dict[str, Any]:
    """
    일반 지식 기반 답변 생성 (간편 함수)

    Args:
        question: 사용자 질문
        context: 추가 컨텍스트
        stream: 스트리밍 여부

    Returns:
        답변 결과
    """
    node = GeneralAssistantNode(stream=stream)
    return await node.generate_response(question, context)