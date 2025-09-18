"""프롬프트 매니저 - 메인 인터페이스"""

from pathlib import Path
from typing import Optional, Union

from app.core.logging import get_logger
from app.workflows.prompts.base_manager import BasePromptManager
from app.workflows.prompts.version_manager import PromptVersionManager

logger = get_logger(__name__)

# 싱글턴 인스턴스
_prompt_manager: Optional['PromptManager'] = None


class PromptManager(BasePromptManager):
    """프로덕션용 프롬프트 매니저 (버전 관리 포함)"""

    def __init__(
        self,
        base_dir: Union[str, Path] | None = None,
        version: Optional[str] = None,
        auto_reload: bool = False,
        cache_enabled: bool = True,
        validate_on_load: bool = True,
        enable_versioning: bool = True,
    ):
        """
        프롬프트 매니저 초기화

        Args:
            base_dir: 프롬프트 템플릿 기본 디렉토리
            version: 사용할 버전 (None이면 현재 버전)
            auto_reload: 파일 변경 시 자동 재로드
            cache_enabled: 캐싱 활성화
            validate_on_load: 로드 시 템플릿 검증
            enable_versioning: 버전 관리 활성화
        """
        # 기본 디렉토리 설정
        self.templates_dir = Path(base_dir) if base_dir else Path("app/workflows/prompts/templates")
        self.enable_versioning = enable_versioning

        # 버전 관리 초기화
        if enable_versioning:
            self.version_manager = PromptVersionManager(self.templates_dir)

            # 버전 설정
            if version:
                self.version_manager.set_current_version(version)

            # 버전별 디렉토리를 base_dir로 설정
            actual_base_dir = self.version_manager.get_version_path()
        else:
            self.version_manager = None
            actual_base_dir = self.templates_dir

        # 부모 클래스 초기화
        super().__init__(
            base_dir=actual_base_dir,
            auto_reload=auto_reload,
            cache_enabled=cache_enabled,
            validate_on_load=validate_on_load
        )

    def get_by_role(
        self,
        role: str,
        name: str,
        **kwargs
    ) -> str:
        """
        역할별로 프롬프트 조회

        Args:
            role: 역할 (system, user, assistant)
            name: 프롬프트 이름
            **kwargs: 템플릿 변수

        Returns:
            포맷팅된 프롬프트

        Example:
            manager.get_by_role("system", "general_assistant")
            manager.get_by_role("user", "question_template", topic="AI", context="...")
        """
        # 역할별 디렉토리에서 프롬프트 찾기
        role_based_name = f"{role}/{name}"

        # 먼저 역할별 경로로 시도
        try:
            return self.get(role_based_name, **kwargs)
        except KeyError:
            # 실패하면 일반 이름으로 시도
            return self.get(name, **kwargs)

    def list_by_role(self, role: str) -> list[str]:
        """
        특정 역할의 프롬프트 목록 조회

        Args:
            role: 역할 (system, user, assistant)

        Returns:
            프롬프트 이름 목록
        """
        all_prompts = self.list_prompts()
        role_prompts = []

        for prompt_name in all_prompts:
            # 역할 디렉토리에 있는 프롬프트 필터링
            if prompt_name.startswith(f"{role}/"):
                # 역할 프리픽스 제거
                clean_name = prompt_name.replace(f"{role}/", "")
                role_prompts.append(clean_name)

        return role_prompts

    def get_current_version(self) -> str:
        """현재 버전 조회"""
        if self.version_manager:
            return self.version_manager.current_version
        return "v1"

    def list_versions(self) -> list[str]:
        """사용 가능한 버전 목록 조회"""
        if self.version_manager:
            return self.version_manager.list_versions()
        return ["v1"]


def get_prompt_manager(
    base_dir: Union[str, Path] | None = None,
    version: Optional[str] = None,
    reset: bool = False
) -> PromptManager:
    """
    프롬프트 매니저 싱글턴 인스턴스 조회

    Args:
        base_dir: 프롬프트 템플릿 기본 디렉토리
        version: 사용할 버전 (None이면 현재 버전)
        reset: 기존 인스턴스를 리셋하고 새로 생성

    Returns:
        프롬프트 매니저 인스턴스

    Example:
        # 기본 사용
        manager = get_prompt_manager()

        # 특정 버전 사용
        manager = get_prompt_manager(version="v2")

        # 커스텀 디렉토리 사용
        manager = get_prompt_manager(base_dir="custom/prompts")
    """
    global _prompt_manager

    if _prompt_manager is None or reset:
        _prompt_manager = PromptManager(
            base_dir=base_dir,
            version=version,
            cache_enabled=True,
            auto_reload=False,
            validate_on_load=True,
            enable_versioning=True
        )

    return _prompt_manager


# 편의 함수들
def get_system_prompt(name: str, **kwargs) -> str:
    """시스템 프롬프트 조회"""
    manager = get_prompt_manager()
    return manager.get_by_role("system", name, **kwargs)


def get_user_prompt(name: str, **kwargs) -> str:
    """사용자 프롬프트 조회"""
    manager = get_prompt_manager()
    return manager.get_by_role("user", name, **kwargs)


def get_assistant_prompt(name: str, **kwargs) -> str:
    """어시스턴트 프롬프트 조회"""
    manager = get_prompt_manager()
    return manager.get_by_role("assistant", name, **kwargs)


# 하위 호환성을 위한 export
__all__ = [
    "PromptManager",
    "get_prompt_manager",
    "get_system_prompt",
    "get_user_prompt",
    "get_assistant_prompt",
]