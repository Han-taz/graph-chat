"""LLM 클라이언트용 데이터 모델"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from openai import AsyncAzureOpenAI, AsyncOpenAI


class LLMProvider(str, Enum):
    """지원되는 LLM Provider"""

    AZURE = "azure"
    GEMINI = "gemini"
    OPENAI = "openai"


@dataclass
class ProviderConfig:
    """LLM Provider 설정"""

    name: LLMProvider
    client: AsyncOpenAI | AsyncAzureOpenAI
    model: str
    is_azure: bool = False


@dataclass
class ProviderHealth:
    """Provider의 상태 정보"""

    provider: LLMProvider
    is_healthy: bool = True
    last_error: Exception | None = None
    last_failure_time: datetime | None = None
    failure_count: int = 0
    circuit_open_until: datetime | None = None