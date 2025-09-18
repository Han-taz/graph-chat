"""LLM 클라이언트용 Provider 관리"""

from typing import Dict, List, Optional

from openai import AsyncAzureOpenAI, AsyncOpenAI

from app.core.config import settings
from app.core.logging import get_logger
from app.workflows.clients.models import LLMProvider, ProviderConfig

logger = get_logger(__name__)


class ProviderManager:
    """LLM Provider 초기화 및 설정 관리"""

    def __init__(self):
        """Provider 매니저 초기화"""
        self.providers: Dict[LLMProvider, ProviderConfig] = {}
        self.primary_provider: Optional[LLMProvider] = None
        self.fallback_providers: List[LLMProvider] = []

    def initialize_providers(self, model: Optional[str] = None) -> None:
        """설정된 모든 Provider 초기화"""
        # Azure OpenAI
        if settings.AZURE_OPENAI_API_KEY:
            self._init_azure(model)

        # Gemini (OpenAI-compatible endpoint)
        if settings.GEMINI_API_KEY:
            self._init_gemini(model)

        # OpenAI
        if settings.OPENAI_API_KEY:
            self._init_openai(model)

        # Set primary and fallback providers
        self.primary_provider = LLMProvider(settings.LLM_PRIMARY_PROVIDER)
        self.fallback_providers = [
            LLMProvider(p) for p in settings.LLM_FALLBACK_PROVIDERS
        ]

        logger.info(
            f"Providers initialized: primary={self.primary_provider}, "
            f"fallbacks={self.fallback_providers}"
        )

    def _init_azure(self, model: Optional[str] = None) -> None:
        """Azure OpenAI Provider 초기화"""
        azure_client = AsyncAzureOpenAI(
            api_key=settings.AZURE_OPENAI_API_KEY,
            api_version=settings.AZURE_OPENAI_API_VERSION,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            timeout=settings.LLM_PROVIDER_TIMEOUT,
            max_retries=0,
        )
        self.providers[LLMProvider.AZURE] = ProviderConfig(
            name=LLMProvider.AZURE,
            client=azure_client,
            model=model or settings.AZURE_OPENAI_DEPLOYMENT_NAME,
            is_azure=True,
        )
        logger.debug("Azure OpenAI provider initialized")

    def _init_gemini(self, model: Optional[str] = None) -> None:
        """Gemini Provider 초기화"""
        gemini_client = AsyncOpenAI(
            api_key=settings.GEMINI_API_KEY,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=settings.LLM_PROVIDER_TIMEOUT,
            max_retries=0,
        )
        self.providers[LLMProvider.GEMINI] = ProviderConfig(
            name=LLMProvider.GEMINI,
            client=gemini_client,
            model=model or settings.GEMINI_MODEL,
        )
        logger.debug("Gemini provider initialized")

    def _init_openai(self, model: Optional[str] = None) -> None:
        """OpenAI Provider 초기화"""
        openai_client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY,
            timeout=settings.LLM_PROVIDER_TIMEOUT,
            max_retries=0,
        )
        self.providers[LLMProvider.OPENAI] = ProviderConfig(
            name=LLMProvider.OPENAI,
            client=openai_client,
            model=model or settings.OPENAI_MODEL,
        )
        logger.debug("OpenAI provider initialized")

    def get_provider(self, provider: LLMProvider) -> Optional[ProviderConfig]:
        """Provider 설정 조회"""
        return self.providers.get(provider)

    def get_available_providers(self) -> List[LLMProvider]:
        """초기화된 Provider 목록 조회"""
        return list(self.providers.keys())

    async def close_all(self) -> None:
        """모든 Provider 클라이언트 종료"""
        for provider_config in self.providers.values():
            try:
                await provider_config.client.close()
                logger.debug(f"Closed {provider_config.name} client")
            except Exception as e:
                logger.error(f"Error closing {provider_config.name} client: {e}")

    def is_temperature_restricted_model(self, model: str) -> bool:
        """모델이 temperature=1.0만 지원하는지 확인 (예: o1 모델)"""
        restricted_models = ["gpt-5", "o1-preview", "o1-mini", "gpt-4o", "gpt-4o-mini"]
        return any(restricted in model.lower() for restricted in restricted_models)