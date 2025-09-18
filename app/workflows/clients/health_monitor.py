"""LLM Provider를 위한 상태 모니터링 및 서킷 브레이커"""

from datetime import datetime, timedelta
from typing import Any, Dict

from app.core.logging import get_logger
from app.workflows.clients.models import LLMProvider, ProviderHealth

logger = get_logger(__name__)


class HealthMonitor:
    """LLM Provider의 상태 관리 및 서킷 브레이커 관리"""

    def __init__(
        self,
        circuit_breaker_threshold: int = 3,
        circuit_breaker_timeout: int = 60,
    ):
        """
        헬스 모니터 초기화

        Args:
            circuit_breaker_threshold: 서킷을 열기 전 실패 횟수
            circuit_breaker_timeout: 서킷을 닫기 전 대기 시간(초)
        """
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.circuit_breaker_timeout = circuit_breaker_timeout
        self.provider_health: Dict[LLMProvider, ProviderHealth] = {}

    def register_provider(self, provider: LLMProvider) -> None:
        """상태 모니터링을 위한 Provider 등록"""
        self.provider_health[provider] = ProviderHealth(provider=provider)

    def is_provider_available(self, provider: LLMProvider) -> bool:
        """Provider 사용 가능 여부 확인 (서킷 브레이커 상태가 아닌지)"""
        if provider not in self.provider_health:
            return False

        health = self.provider_health[provider]

        # Check circuit breaker
        if health.circuit_open_until:
            if datetime.now() < health.circuit_open_until:
                return False
            else:
                # Circuit breaker timeout expired, reset
                health.circuit_open_until = None
                health.failure_count = 0
                health.is_healthy = True
                logger.info(f"Circuit breaker closed for {provider}")

        return health.is_healthy

    def record_failure(self, provider: LLMProvider, error: Exception) -> None:
        """Provider 실패 기록 및 서킷 브레이커 열기 결정"""
        if provider not in self.provider_health:
            return

        health = self.provider_health[provider]
        health.last_error = error
        health.last_failure_time = datetime.now()
        health.failure_count += 1

        # Open circuit breaker if threshold reached
        if health.failure_count >= self.circuit_breaker_threshold:
            health.is_healthy = False
            health.circuit_open_until = datetime.now() + timedelta(
                seconds=self.circuit_breaker_timeout
            )
            logger.warning(
                f"Circuit breaker opened for {provider} after {health.failure_count} failures. "
                f"Will retry at {health.circuit_open_until}"
            )

    def record_success(self, provider: LLMProvider) -> None:
        """Provider 호출 성공 기록"""
        if provider not in self.provider_health:
            return

        health = self.provider_health[provider]
        health.failure_count = 0
        health.is_healthy = True
        health.last_error = None

    def get_health_stats(self) -> Dict[str, Dict[str, Any]]:
        """모든 Provider의 상태 통계 조회"""
        return {
            provider.value: {
                "is_healthy": health.is_healthy,
                "failure_count": health.failure_count,
                "last_error": str(health.last_error) if health.last_error else None,
                "circuit_open_until": (
                    health.circuit_open_until.isoformat()
                    if health.circuit_open_until
                    else None
                ),
            }
            for provider, health in self.provider_health.items()
        }