"""폴백 지원을 포함한 LLM 클라이언트 패키지"""

from app.workflows.clients.base_client import LLMClient
from app.workflows.clients.models import LLMProvider, ProviderConfig, ProviderHealth

# Singleton instance
_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """LLM 클라이언트 싱글턴 조회 또는 생성"""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


__all__ = [
    "LLMClient",
    "LLMProvider",
    "ProviderConfig",
    "ProviderHealth",
    "get_llm_client",
]