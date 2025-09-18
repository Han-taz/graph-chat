"""프롬프트 매니저 기본 클래스"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.core.logging import get_logger
from app.workflows.prompts.cache import PromptCache
from app.workflows.prompts.loader import PromptLoader
from app.workflows.prompts.models import PromptTemplate, PromptType

logger = get_logger(__name__)


class BasePromptManager:
    """
    LLM 애플리케이션을 위한 프로덕션 레디 프롬프트 매니저

    기능:
    - YAML 및 텍스트 파일에서 프롬프트 로드
    - 중첩된 디렉토리 구조 지원
    - 템플릿 변수 대체
    - 프롬프트 버전 관리 및 변형
    - 성능을 위한 인메모리 캐싱
    - 스레드 안전 작업
    - 포괄적인 에러 처리
    """

    def __init__(
        self,
        base_dir: Union[str, Path] | None = None,
        auto_reload: bool = False,
        cache_enabled: bool = True,
        validate_on_load: bool = True,
    ):
        """
        프롬프트 매니저 초기화

        Args:
            base_dir: 프롬프트 템플릿이 있는 기본 디렉토리
            auto_reload: 파일 변경 시 자동으로 템플릿 재로드
            cache_enabled: 인메모리 캐싱 활성화
            validate_on_load: 로드 시 템플릿 검증
        """
        self.base_dir = (
            Path(base_dir) if base_dir else Path("app/workflows/prompts/templates")
        )
        self.auto_reload = auto_reload
        self.validate_on_load = validate_on_load

        # 캐시 및 로더 초기화
        self.cache = PromptCache(cache_enabled)
        self.loader = PromptLoader()

        # 초기화 시 모든 프롬프트 로드
        self._load_all_prompts()

        logger.info(f"PromptManager initialized with base_dir: {self.base_dir}")

    def _load_all_prompts(self) -> None:
        """기본 디렉토리에서 모든 프롬프트 로드 (역할별 디렉토리 포함)"""
        if not self.base_dir.exists():
            logger.warning(f"Base directory does not exist: {self.base_dir}")
            return

        # 모든 YAML 및 텍스트 파일 찾기 (하위 디렉토리 포함)
        yaml_files = list(self.base_dir.rglob("*.yaml")) + list(
            self.base_dir.rglob("*.yml")
        )
        txt_files = list(self.base_dir.rglob("*.txt"))

        total_files = len(yaml_files) + len(txt_files)
        logger.info(f"Found {total_files} prompt files to load")

        # YAML 파일 로드
        for yaml_file in yaml_files:
            try:
                self._load_yaml_prompt(yaml_file)
            except Exception as e:
                logger.error(f"Failed to load YAML prompt {yaml_file}: {e}")

        # 텍스트 파일 로드
        for txt_file in txt_files:
            try:
                self._load_text_prompt(txt_file)
            except Exception as e:
                logger.error(f"Failed to load text prompt {txt_file}: {e}")

        logger.info(f"Successfully loaded {self.cache.size} prompts")

    def _load_yaml_prompt(self, file_path: Path) -> None:
        """YAML 프롬프트 파일 로드 (역할별 경로 처리)"""
        # 캐시 확인
        if self.auto_reload and not self.cache.is_file_modified(file_path):
            logger.debug(f"Using cached YAML data for {file_path}")
            return

        # YAML 로드
        data = self.loader.load_yaml_file(file_path)
        self.cache.set_file_data(file_path, data)

        # 역할별 디렉토리 경로 추출 (예: system/, user/, assistant/)
        relative_path = file_path.relative_to(self.base_dir)
        path_parts = relative_path.parts[:-1]  # 파일명 제외
        path_prefix = "/".join(path_parts) if path_parts else ""

        # 단일 프롬프트 또는 여러 프롬프트 처리
        if "prompts" in data:
            # 여러 프롬프트가 있는 파일
            for prompt_data in data["prompts"]:
                template = self.loader.parse_yaml_prompt(prompt_data, file_path)
                if self.validate_on_load:
                    self._validate_prompt(template)

                # 역할 경로가 있으면 프롬프트 이름에 추가
                prompt_name = template.metadata.name
                if path_prefix:
                    prompt_name = f"{path_prefix}/{prompt_name}"

                self.cache.set_prompt(prompt_name, template, file_path)
        else:
            # 단일 프롬프트 파일
            template = self.loader.parse_yaml_prompt(data, file_path)
            if self.validate_on_load:
                self._validate_prompt(template)

            # 역할 경로가 있으면 프롬프트 이름에 추가
            prompt_name = template.metadata.name
            if path_prefix:
                prompt_name = f"{path_prefix}/{prompt_name}"

            self.cache.set_prompt(prompt_name, template, file_path)

    def _load_text_prompt(self, file_path: Path) -> None:
        """텍스트 프롬프트 파일 로드"""
        # 캐시 확인
        if self.auto_reload and not self.cache.is_file_modified(file_path):
            logger.debug(f"Using cached text data for {file_path}")
            return

        # 텍스트 로드
        content = self.loader.load_text_file(file_path)
        template = self.loader.parse_text_prompt(content, file_path)

        if self.validate_on_load:
            self._validate_prompt(template)

        self.cache.set_prompt(template.metadata.name, template, file_path)

    def _validate_prompt(self, template: PromptTemplate) -> None:
        """
        프롬프트 템플릿 검증

        Args:
            template: 검증할 프롬프트 템플릿

        Raises:
            ValueError: 검증 실패 시
        """
        # 템플릿에 실제로 존재하는 변수 추출
        import re
        pattern = r"\{(\w+)\}"
        actual_vars = set(re.findall(pattern, template.template))

        # 선언된 변수와 비교
        declared_vars = set(template.metadata.variables)

        # 누락된 변수 확인
        undeclared_vars = actual_vars - declared_vars
        if undeclared_vars:
            logger.warning(
                f"Prompt '{template.metadata.name}' has undeclared variables: {undeclared_vars}"
            )

    def get(
        self,
        name: str,
        version: str | None = None,
        variant: str | None = None,
        **kwargs
    ) -> str:
        """
        프롬프트 조회 및 포맷팅

        Args:
            name: 프롬프트 이름
            version: 특정 버전 (선택사항)
            variant: 프롬프트 변형 (선택사항)
            **kwargs: 템플릿 변수

        Returns:
            포맷팅된 프롬프트 문자열

        Raises:
            KeyError: 프롬프트를 찾을 수 없는 경우
            ValueError: 템플릿 포맷팅 실패 시
        """
        # 변형이나 버전이 있는 경우 이름 조정
        if variant:
            name = f"{name}_{variant}"
        if version:
            name = f"{name}_v{version}"

        # 자동 재로드가 활성화된 경우 파일 확인
        if self.auto_reload:
            registry = self.cache.get_registry()
            if name in registry:
                file_path = registry[name]
                if self.cache.is_file_modified(file_path):
                    logger.debug(f"Reloading modified prompt: {name}")
                    if file_path.suffix in [".yaml", ".yml"]:
                        self._load_yaml_prompt(file_path)
                    else:
                        self._load_text_prompt(file_path)

        # 캐시에서 프롬프트 조회
        template = self.cache.get_prompt(name)
        if not template:
            raise KeyError(f"Prompt not found: {name}")

        # 사용 중단된 프롬프트 경고
        if template.metadata.deprecated:
            logger.warning(
                f"Using deprecated prompt '{name}': {template.metadata.deprecated_message}"
            )

        # 템플릿 포맷팅
        return template.format(**kwargs)

    def list_prompts(
        self,
        tag: str | None = None,
        type: PromptType | None = None
    ) -> List[str]:
        """
        사용 가능한 프롬프트 목록 조회

        Args:
            tag: 필터링할 태그
            type: 필터링할 프롬프트 타입

        Returns:
            프롬프트 이름 목록
        """
        prompts = []

        for name in self.cache.list_cached_prompts():
            template = self.cache.get_prompt(name)
            if not template:
                continue

            # 태그 필터링
            if tag and tag not in template.metadata.tags:
                continue

            # 타입 필터링
            if type and template.metadata.type != type:
                continue

            prompts.append(name)

        return sorted(prompts)

    def reload(self, name: str | None = None) -> None:
        """
        프롬프트 재로드

        Args:
            name: 재로드할 특정 프롬프트 이름 (None이면 전체 재로드)
        """
        if name:
            # 특정 프롬프트 재로드
            registry = self.cache.get_registry()
            if name not in registry:
                raise KeyError(f"Prompt not found: {name}")

            file_path = registry[name]
            self.cache.remove_prompt(name)

            if file_path.suffix in [".yaml", ".yml"]:
                self._load_yaml_prompt(file_path)
            else:
                self._load_text_prompt(file_path)

            logger.info(f"Reloaded prompt: {name}")
        else:
            # 전체 재로드
            self.cache.clear()
            self._load_all_prompts()
            logger.info("Reloaded all prompts")