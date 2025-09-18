"""프롬프트 관리를 위한 데이터 모델"""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PromptType(str, Enum):
    """지원되는 프롬프트 타입"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    FUNCTION = "function"


class PromptMetadata(BaseModel):
    """프롬프트 템플릿 메타데이터"""

    name: str
    version: str = "1.0"
    type: PromptType = PromptType.USER
    description: str | None = None
    variables: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    deprecated: bool = False
    deprecated_message: str | None = None


class PromptTemplate(BaseModel):
    """메타데이터와 컨텐츠를 포함한 완전한 프롬프트 템플릿"""

    metadata: PromptMetadata
    template: str
    examples: list[dict[str, str]] | None = None
    default_values: dict[str, Any] | None = None

    def format(self, **kwargs) -> str:
        """
        제공된 변수로 템플릿 포맷팅

        Args:
            **kwargs: 템플릿에 대체할 변수들

        Returns:
            포맷팅된 프롬프트 문자열

        Raises:
            ValueError: 필수 변수가 누락된 경우
        """
        # 기본값과 병합
        format_args = {}
        if self.default_values:
            format_args.update(self.default_values)
        format_args.update(kwargs)

        # 필수 변수 확인
        missing_vars = set(self.metadata.variables) - set(format_args.keys())
        if missing_vars:
            raise ValueError(f"Missing required variables: {missing_vars}")

        # 템플릿 포맷팅
        try:
            return self.template.format(**format_args)
        except KeyError as e:
            raise ValueError(f"Template formatting error: {e}") from e