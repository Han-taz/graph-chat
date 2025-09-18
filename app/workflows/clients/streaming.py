"""LLM 클라이언트를 위한 스트리밍 기능"""

from collections.abc import AsyncGenerator
from typing import Any, Dict, List

from app.core.exceptions import LLMException
from app.core.logging import get_logger

logger = get_logger(__name__)


async def stream_generate(
    client,
    messages: List[Dict[str, str]],
    **kwargs
) -> AsyncGenerator[str, None]:
    """
    자동 폴백을 사용하여 LLM으로부터 응답을 스트리밍으로 생성

    Args:
        client: LLMClient 인스턴스
        messages: 메시지 딕셔너리 목록
        **kwargs: 추가 파라미터

    Yields:
        응답 청크

    Raises:
        LLMException: 모든 Provider가 실패한 경우
    """
    available_providers = client._get_available_providers()

    if not available_providers:
        raise LLMException(
            detail="No LLM providers available for streaming",
            extra={"provider_health": client.stats["provider_health"]},
        )

    last_error = None
    for provider in available_providers:
        try:
            provider_config = client.provider_manager.get_provider(provider)
            if not provider_config:
                continue

            logger.info(f"Attempting streaming with {provider}")

            # Prepare parameters
            params = client._prepare_params(provider, messages, kwargs)
            params["stream"] = True

            # Stream response
            stream = await provider_config.client.chat.completions.create(**params)

            # Track if we got any response
            got_response = False

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    got_response = True
                    yield chunk.choices[0].delta.content

            # Record success if we got any response
            if got_response:
                client.health_monitor.record_success(provider)
                logger.info(f"Successfully streamed response with {provider}")
                return

        except Exception as e:
            last_error = e
            logger.warning(f"Streaming provider {provider} failed: {e}")
            client.health_monitor.record_failure(provider, e)

            # Continue to next provider if available
            if provider != available_providers[-1]:
                logger.info("Falling back to next provider for streaming...")
                continue

    # All providers failed
    raise LLMException(
        detail=f"All streaming providers failed. Last error: {last_error!s}",
        extra={
            "providers_tried": [p.value for p in available_providers],
            "provider_health": client.stats["provider_health"],
        },
    ) from last_error