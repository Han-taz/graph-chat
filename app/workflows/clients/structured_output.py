"""LLM 클라이언트를 위한 구조화된 출력 기능"""

import time
from typing import Any, Dict, List, Type, TypeVar

import httpx
from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.exceptions import LLMException
from app.core.logging import get_logger
from app.workflows.clients.models import LLMProvider

logger = get_logger(__name__)

# Generic type for Pydantic models
T = TypeVar("T", bound=BaseModel)


async def generate_structured(
    client,
    messages: List[Dict[str, str]],
    response_model: Type[T],
    **kwargs
) -> T:
    """
    Pydantic 모델을 사용하여 구조화된 응답 생성

    Args:
        client: LLMClient 인스턴스
        messages: 메시지 딕셔너리 목록
        response_model: 응답 구조를 위한 Pydantic 모델 클래스
        **kwargs: 추가 파라미터

    Returns:
        파싱된 데이터를 포함한 response_model 인스턴스

    Raises:
        LLMException: 모든 Provider가 실패하거나 파싱이 실패한 경우
    """
    async with client._semaphore:
        start_time = time.time()
        available_providers = client._get_available_providers()

        if not available_providers:
            raise LLMException(
                detail="No LLM providers available for structured output",
                extra={"provider_health": client.stats["provider_health"]},
            )

        last_error = None
        for provider in available_providers:
            try:
                provider_config = client.provider_manager.get_provider(provider)
                if not provider_config:
                    continue

                logger.info(f"Attempting structured generation with {provider}")

                # Try native structured output for Azure
                if provider == LLMProvider.AZURE and hasattr(
                    provider_config.client.beta.chat.completions, "parse"
                ):
                    result = await _try_native_structured_output(
                        client, provider, provider_config, messages, response_model, kwargs
                    )
                    if result:
                        return result

                # Fallback to JSON mode
                result = await _try_json_mode(
                    client, provider, provider_config, messages, response_model, kwargs
                )
                if result:
                    return result

            except Exception as e:
                last_error = e
                logger.warning(f"Structured generation with {provider} failed: {e}")
                client.health_monitor.record_failure(provider, e)

                # Continue to next provider if available
                if provider != available_providers[-1]:
                    logger.info("Falling back to next provider for structured output...")
                    continue

        # All providers failed
        duration = time.time() - start_time
        raise LLMException(
            detail=f"All providers failed for structured output. Last error: {last_error!s}",
            extra={
                "duration_seconds": duration,
                "providers_tried": [p.value for p in available_providers],
                "provider_health": client.stats["provider_health"],
                "response_model": response_model.__name__,
            },
        ) from last_error


async def _try_native_structured_output(
    client,
    provider: LLMProvider,
    provider_config,
    messages: List[Dict[str, str]],
    response_model: Type[T],
    kwargs: Dict[str, Any],
) -> T | None:
    """Azure의 네이티브 구조화된 출력(parse 메서드) 시도"""
    try:
        # Check if model requires temperature=1.0
        temperature = kwargs.get("temperature", client.temperature)
        if client.provider_manager.is_temperature_restricted_model(provider_config.model):
            if temperature != 1.0:
                logger.debug(
                    f"Model {provider_config.model} requires temperature=1.0, "
                    f"adjusting from {temperature}"
                )
                temperature = 1.0

        # Use Azure OpenAI's native parse method
        params = {
            "model": provider_config.model,
            "messages": messages,
            "response_format": response_model,
            "temperature": temperature,
            "max_completion_tokens": kwargs.get("max_tokens", client.max_tokens),
        }

        # Add any additional kwargs
        for key, value in kwargs.items():
            if key not in ["temperature", "max_tokens"]:
                params[key] = value

        # Call the parse method
        response = await provider_config.client.beta.chat.completions.parse(**params)

        # Update statistics
        client._request_count += 1
        if response.usage:
            client._total_tokens += response.usage.total_tokens

        # Record success
        client.health_monitor.record_success(provider)

        # Return the parsed object
        parsed_result = response.choices[0].message.parsed
        if parsed_result is None:
            raise ValueError("Parsed result is None")

        logger.info(f"Successfully generated structured response with {provider}")
        return parsed_result

    except Exception as e:
        logger.warning(f"Native structured output failed for {provider}: {e}")
        return None


async def _try_json_mode(
    client,
    provider: LLMProvider,
    provider_config,
    messages: List[Dict[str, str]],
    response_model: Type[T],
    kwargs: Dict[str, Any],
) -> T | None:
    """구조화된 출력을 위한 JSON 모드 폴백 시도"""
    try:
        # Create enhanced messages with JSON schema
        enhanced_messages = messages.copy()
        json_instruction = (
            f"\nYou must respond with valid JSON that matches this schema:\n"
            f"{response_model.model_json_schema()}"
        )

        if enhanced_messages and enhanced_messages[-1]["role"] == "user":
            enhanced_messages[-1]["content"] += json_instruction
        else:
            enhanced_messages.append({
                "role": "system",
                "content": f"Respond only with valid JSON matching this schema: "
                f"{response_model.model_json_schema()}"
            })

        # Prepare parameters
        params = client._prepare_params(provider, enhanced_messages, kwargs)

        # Add response_format for providers that support it
        if provider in [LLMProvider.AZURE, LLMProvider.OPENAI]:
            params["response_format"] = {"type": "json_object"}

        # Try with retries
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(2),
            wait=wait_exponential(multiplier=1, min=2, max=5),
            retry=retry_if_exception_type((httpx.RequestError,)),
        ):
            with attempt:
                response = await provider_config.client.chat.completions.create(**params)

        # Update statistics
        client._request_count += 1
        if response.usage:
            client._total_tokens += response.usage.total_tokens

        # Parse the JSON response
        content = response.choices[0].message.content

        # Clean up markdown code blocks if present
        content = _clean_json_content(content)

        # Parse the JSON into the Pydantic model
        result = response_model.model_validate_json(content)

        # Record success
        client.health_monitor.record_success(provider)

        logger.info(f"Successfully generated structured response with {provider} using JSON mode")
        return result

    except Exception as parse_error:
        logger.warning(f"Failed to parse JSON from {provider}: {parse_error}")
        raise ValueError(
            f"Failed to parse response as {response_model.__name__}: {parse_error}"
        ) from parse_error


def _clean_json_content(content: str) -> str:
    """JSON 컨텐츠에서 마크다운 코드 블록 제거"""
    if "```json" in content:
        start = content.find("```json") + 7
        end = content.find("```", start)
        if end > start:
            return content[start:end].strip()
    elif "```" in content:
        start = content.find("```") + 3
        end = content.find("```", start)
        if end > start:
            return content[start:end].strip()
    return content