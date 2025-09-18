"""프롬프트 캐싱 및 레지스트리 관리"""

from pathlib import Path
from typing import Any, Dict, Optional

from app.core.logging import get_logger
from app.workflows.prompts.models import PromptTemplate

logger = get_logger(__name__)


class PromptCache:
    """프롬프트 캐시 관리자"""

    def __init__(self, cache_enabled: bool = True):
        """
        캐시 초기화

        Args:
            cache_enabled: 캐싱 활성화 여부
        """
        self.cache_enabled = cache_enabled
        self._prompt_cache: Dict[str, PromptTemplate] = {}
        self._file_cache: Dict[Path, Dict[str, Any]] = {}
        self._file_timestamps: Dict[Path, float] = {}
        self._prompt_registry: Dict[str, Path] = {}

    def get_prompt(self, name: str) -> Optional[PromptTemplate]:
        """
        캐시에서 프롬프트 조회

        Args:
            name: 프롬프트 이름

        Returns:
            캐시된 프롬프트 템플릿 또는 None
        """
        if not self.cache_enabled:
            return None
        return self._prompt_cache.get(name)

    def set_prompt(self, name: str, template: PromptTemplate, file_path: Path) -> None:
        """
        프롬프트를 캐시에 저장

        Args:
            name: 프롬프트 이름
            template: 프롬프트 템플릿
            file_path: 원본 파일 경로
        """
        if self.cache_enabled:
            self._prompt_cache[name] = template
            self._prompt_registry[name] = file_path
            logger.debug(f"Cached prompt: {name}")

    def get_file_data(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """
        파일 데이터 캐시 조회

        Args:
            file_path: 파일 경로

        Returns:
            캐시된 파일 데이터 또는 None
        """
        if not self.cache_enabled:
            return None
        return self._file_cache.get(file_path)

    def set_file_data(self, file_path: Path, data: Dict[str, Any]) -> None:
        """
        파일 데이터를 캐시에 저장

        Args:
            file_path: 파일 경로
            data: 파일 데이터
        """
        if self.cache_enabled:
            self._file_cache[file_path] = data
            self._file_timestamps[file_path] = file_path.stat().st_mtime

    def is_file_modified(self, file_path: Path) -> bool:
        """
        파일이 수정되었는지 확인

        Args:
            file_path: 파일 경로

        Returns:
            파일이 수정되었으면 True
        """
        if file_path not in self._file_timestamps:
            return True

        try:
            current_mtime = file_path.stat().st_mtime
            return current_mtime > self._file_timestamps[file_path]
        except:
            return True

    def clear(self) -> None:
        """캐시 전체 삭제"""
        self._prompt_cache.clear()
        self._file_cache.clear()
        self._file_timestamps.clear()
        self._prompt_registry.clear()
        logger.info("Prompt cache cleared")

    def remove_prompt(self, name: str) -> None:
        """
        특정 프롬프트를 캐시에서 제거

        Args:
            name: 프롬프트 이름
        """
        if name in self._prompt_cache:
            del self._prompt_cache[name]
            if name in self._prompt_registry:
                del self._prompt_registry[name]
            logger.debug(f"Removed prompt from cache: {name}")

    def list_cached_prompts(self) -> list[str]:
        """캐시된 프롬프트 이름 목록 반환"""
        return list(self._prompt_cache.keys())

    def get_registry(self) -> Dict[str, Path]:
        """프롬프트 레지스트리 반환"""
        return self._prompt_registry.copy()

    @property
    def size(self) -> int:
        """캐시된 프롬프트 개수"""
        return len(self._prompt_cache)