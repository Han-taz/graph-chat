"""생성 메서드를 포함한 기본 LLM 클라이언트"""

import asyncio
import time
from collections.abc import AsyncGenerator
from typing import Any, Dict, List, Optional, TypeVar

import httpx
from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.core.constants import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from app.core.exceptions import LLMException
from app.core.logging import get_logger
from app.workflows.clients.health_monitor import HealthMonitor
from app.workflows.clients.models import LLMProvider
from app.workflows.clients.provider_manager import ProviderManager
from app.workflows.clients import streaming, structured_output

logger = get_logger(__name__)

# Generic type for Pydantic models
T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """
    대규모 언어 모델과 상호작용하기 위한 향상된 클라이언트.

    기능:
    - 다중 Provider 지원 (Azure, Gemini, OpenAI)
    - Provider 간 자동 폴백
    - Provider 상태를 위한 서킷 브레이커 패턴
    - 연결 풀링 및 리소스 관리
    - 지수 백오프를 사용한 자동 재시도
    - 요청/응답 모니터링
    - 비동기 컨텍스트 매니저 지원
    """

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        streaming: bool = False,
        max_concurrent_requests: int = 10,
        enable_fallback: bool = True,
        circuit_breaker_threshold: int = 3,
        circuit_breaker_timeout: int = 60,
    ):
        """향상된 설정으로 LLM 클라이언트 초기화"""
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming
        self.enable_fallback = enable_fallback and settings.LLM_FALLBACK_ENABLED

        # Rate limiting
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._request_count = 0
        self._total_tokens = 0

        # Initialize managers
        self.provider_manager = ProviderManager()
        self.health_monitor = HealthMonitor(
            circuit_breaker_threshold=circuit_breaker_threshold,
            circuit_breaker_timeout=circuit_breaker_timeout,
        )

        # Initialize providers
        self._initialize(model)

    def _initialize(self, model: Optional[str] = None) -> None:
        """Provider 및 상태 모니터링 초기화"""
        self.provider_manager.initialize_providers(model)

        # Store model name
        self.model = model or "default"

        # Register providers with health monitor
        for provider in self.provider_manager.get_available_providers():
            self.health_monitor.register_provider(provider)

        logger.info(
            f"LLMClient initialized with "
            f"primary={self.provider_manager.primary_provider}, "
            f"fallbacks={self.provider_manager.fallback_providers}"
        )

    async def __aenter__(self):
        """비동기 컨텍스트 매니저 진입"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """비동기 컨텍스트 매니저 종료 - 리소스 정리"""
        await self.close()

    async def close(self):
        """모든 Provider 클라이언트 종료 및 리소스 정리"""
        await self.provider_manager.close_all()

    @property
    def stats(self) -> Dict[str, Any]:
        """클라이언트 사용 통계 조회"""
        return {
            "requests_made": self._request_count,
            "total_tokens_processed": self._total_tokens,
            "primary_provider": (
                self.provider_manager.primary_provider.value
                if self.provider_manager.primary_provider
                else None
            ),
            "available_providers": [
                p.value for p in self.provider_manager.get_available_providers()
            ],
            "provider_health": self.health_monitor.get_health_stats(),
        }

    def _get_available_providers(self) -> List[LLMProvider]:
        """선호도 순서로 사용 가능한 Provider 목록 조회"""
        providers = []

        # Add primary if available
        primary = self.provider_manager.primary_provider
        if primary and self.health_monitor.is_provider_available(primary):
            providers.append(primary)

        # Add fallbacks if enabled
        if self.enable_fallback:
            for provider in self.provider_manager.fallback_providers:
                if self.health_monitor.is_provider_available(provider):
                    providers.append(provider)

        return providers

    def _prepare_params(
        self,
        provider: LLMProvider,
        messages: List[Dict[str, str]],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """API 호출을 위한 파라미터 준비"""
        provider_config = self.provider_manager.get_provider(provider)
        if not provider_config:
            raise ValueError(f"Provider {provider} not configured")

        # Check if model requires temperature=1.0
        temperature = kwargs.get("temperature", self.temperature)
        if (
            provider == LLMProvider.AZURE
            and self.provider_manager.is_temperature_restricted_model(
                provider_config.model
            )
        ):
            if temperature != 1.0:
                logger.debug(
                    f"Model {provider_config.model} requires temperature=1.0, "
                    f"adjusting from {temperature}"
                )
                temperature = 1.0

        params = {
            "model": provider_config.model,
            "messages": messages,
            "temperature": temperature,
        }

        # Handle max_tokens differently for different providers
        if provider == LLMProvider.AZURE:
            params["max_completion_tokens"] = kwargs.get("max_tokens", self.max_tokens)
        else:
            params["max_tokens"] = kwargs.get("max_tokens", self.max_tokens)

        # Add any additional kwargs
        for key, value in kwargs.items():
            if key not in ["temperature", "max_tokens"]:
                params[key] = value

        return params

    async def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        자동 폴백을 사용하여 LLM으로부터 응답 생성

        Args:
            messages: 'role'과 'content'를 포함한 메시지 딕셔너리 목록
            **kwargs: 모델을 위한 추가 파라미터

        Returns:
            생성된 응답 텍스트

        Raises:
            LLMException: 모든 Provider가 실패한 경우
        """
        async with self._semaphore:
            start_time = time.time()
            available_providers = self._get_available_providers()

            if not available_providers:
                raise LLMException(
                    detail="No LLM providers available",
                    extra={"provider_health": self.stats["provider_health"]},
                )

            last_error = None
            for provider in available_providers:
                try:
                    provider_config = self.provider_manager.get_provider(provider)
                    if not provider_config:
                        continue

                    logger.info(f"Attempting generation with {provider}")

                    # Prepare parameters
                    params = self._prepare_params(provider, messages, kwargs)

                    # Try with retries for this provider
                    async for attempt in AsyncRetrying(
                        stop=stop_after_attempt(2),
                        wait=wait_exponential(multiplier=1, min=2, max=5),
                        retry=retry_if_exception_type((httpx.RequestError,)),
                    ):
                        with attempt:
                            response = await provider_config.client.chat.completions.create(
                                **params
                            )

                    # Update statistics
                    self._request_count += 1
                    if response.usage:
                        self._total_tokens += response.usage.total_tokens

                    # Record success
                    self.health_monitor.record_success(provider)

                    logger.info(f"Successfully generated response with {provider}")
                    return response.choices[0].message.content

                except Exception as e:
                    last_error = e
                    logger.warning(f"Provider {provider} failed: {e}")
                    self.health_monitor.record_failure(provider, e)

                    # Continue to next provider if available
                    if provider != available_providers[-1]:
                        logger.info("Falling back to next provider...")
                        continue

            # All providers failed
            duration = time.time() - start_time
            raise LLMException(
                detail=f"All LLM providers failed. Last error: {last_error!s}",
                extra={
                    "duration_seconds": duration,
                    "providers_tried": [p.value for p in available_providers],
                    "provider_health": self.stats["provider_health"],
                },
            ) from last_error

    async def invoke(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        LLM 호출 (동기 스타일의 비동기 호출)
        일관성을 위한 generate 메서드의 별칭
        """
        return await self.generate(messages, **kwargs)

    async def ainvoke(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        비동기 LLM 호출 (명시적 비동기 버전)
        generate 메서드의 별칭
        """
        return await self.generate(messages, **kwargs)

    async def generate_structured(
        self,
        messages: List[Dict[str, str]],
        response_model: type[T],
        **kwargs
    ) -> T:
        """Pydantic 모델을 사용하여 구조화된 응답 생성"""
        return await structured_output.generate_structured(
            self, messages, response_model, **kwargs
        )

    async def stream_generate(
        self, messages: List[Dict[str, str]], **kwargs
    ) -> AsyncGenerator[str, None]:
        """LLM으로부터 응답을 스트리밍으로 생성"""
        async for chunk in streaming.stream_generate(self, messages, **kwargs):
            yield chunk

    async def stream(
        self, messages: List[Dict[str, str]], **kwargs
    ) -> AsyncGenerator[str, None]:
        """LLM으로부터 응답 스트리밍"""
        async for chunk in self.stream_generate(messages, **kwargs):
            yield chunk

    async def astream(
        self, messages: List[Dict[str, str]], **kwargs
    ) -> AsyncGenerator[str, None]:
        """LLM으로부터 비동기 응답 스트리밍"""
        async for chunk in self.stream_generate(messages, **kwargs):
            yield chunk

    def update_parameters(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ):
        """클라이언트 파라미터 업데이트"""
        if temperature is not None:
            self.temperature = temperature

        if max_tokens is not None:
            self.max_tokens = max_tokens

        if model is not None:
            # Re-initialize with new model
            self._initialize(model)