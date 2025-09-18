"""워크플로우 노드를 위한 기본 클래스"""

import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from app.core.logging import get_logger

logger = get_logger(__name__)


class NodeConfig(BaseModel):
    """노드 설정"""

    name: str
    description: str | None = None
    retry_count: int = Field(default=0, ge=0, le=5)
    timeout: float | None = Field(default=None, gt=0)
    required_inputs: list[str] = Field(default_factory=list)
    required_outputs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class NodeMetrics:
    """노드 실행 메트릭스"""

    def __init__(self):
        self.execution_count: int = 0
        self.success_count: int = 0
        self.failure_count: int = 0
        self.total_duration: float = 0.0
        self.last_execution_time: float | None = None
        self.last_error: Exception | None = None

    @property
    def average_duration(self) -> float:
        """평균 실행 시간 조회"""
        if self.execution_count == 0:
            return 0.0
        return self.total_duration / self.execution_count

    @property
    def success_rate(self) -> float:
        """성공률 퍼센트 조회"""
        if self.execution_count == 0:
            return 0.0
        return (self.success_count / self.execution_count) * 100


class BaseNode(ABC):
    """Enhanced base class for all workflow nodes"""

    def __init__(self, config: NodeConfig | None = None):
        """
        Initialize the node

        Args:
            config: Node configuration
        """
        self.config = config or NodeConfig(name=self.__class__.__name__)
        self.metrics = NodeMetrics()
        self._logger = get_logger(f"{__name__}.{self.config.name}")

    @abstractmethod
    async def process(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        Process the node logic (to be implemented by subclasses)

        Args:
            state: Current workflow state

        Returns:
            Updated state
        """
        pass

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        Execute the node with error handling and metrics

        Args:
            state: Current workflow state

        Returns:
            Updated state
        """
        start_time = time.time()
        self.metrics.execution_count += 1

        try:
            # Validate required inputs
            self._validate_inputs(state)

            # Log execution start
            self._logger.info(f"Executing node: {self.config.name}")

            # Execute with retry logic if configured
            if self.config.retry_count > 0:
                result = await self._execute_with_retry(state)
            else:
                result = await self.process(state)

            # Validate required outputs
            self._validate_outputs(result)

            # Update metrics
            self.metrics.success_count += 1
            duration = time.time() - start_time
            self.metrics.total_duration += duration
            self.metrics.last_execution_time = duration

            self._logger.info(
                f"Node {self.config.name} executed successfully in {duration:.2f}s"
            )

            return result

        except Exception as e:
            self.metrics.failure_count += 1
            self.metrics.last_error = e
            duration = time.time() - start_time

            self._logger.error(
                f"Node {self.config.name} failed after {duration:.2f}s: {e}"
            )

            # Re-raise the exception
            raise

    async def _execute_with_retry(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute with retry logic"""
        last_error = None

        for attempt in range(self.config.retry_count + 1):
            try:
                if attempt > 0:
                    self._logger.info(f"Retry attempt {attempt}/{self.config.retry_count}")

                return await self.process(state)

            except Exception as e:
                last_error = e
                if attempt < self.config.retry_count:
                    wait_time = 2 ** attempt  # Exponential backoff
                    self._logger.warning(
                        f"Attempt {attempt + 1} failed, retrying in {wait_time}s: {e}"
                    )
                    await self._sleep(wait_time)
                else:
                    break

        raise last_error

    def _validate_inputs(self, state: dict[str, Any]) -> None:
        """Validate required inputs exist in state"""
        missing = [key for key in self.config.required_inputs if key not in state]
        if missing:
            raise ValueError(f"Missing required inputs: {missing}")

    def _validate_outputs(self, state: dict[str, Any]) -> None:
        """Validate required outputs exist in state"""
        missing = [key for key in self.config.required_outputs if key not in state]
        if missing:
            raise ValueError(f"Missing required outputs: {missing}")

    async def _sleep(self, seconds: float) -> None:
        """Async sleep (can be mocked in tests)"""
        import asyncio
        await asyncio.sleep(seconds)

    def get_metrics(self) -> dict[str, Any]:
        """Get node execution metrics"""
        return {
            "name": self.config.name,
            "execution_count": self.metrics.execution_count,
            "success_count": self.metrics.success_count,
            "failure_count": self.metrics.failure_count,
            "success_rate": f"{self.metrics.success_rate:.1f}%",
            "average_duration": f"{self.metrics.average_duration:.2f}s",
            "last_execution_time": f"{self.metrics.last_execution_time:.2f}s"
                if self.metrics.last_execution_time else "N/A",
            "last_error": str(self.metrics.last_error)
                if self.metrics.last_error else None,
        }
