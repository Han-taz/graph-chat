"""프롬프트 버전 관리자"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from app.core.logging import get_logger
from app.workflows.prompts.models import PromptTemplate

logger = get_logger(__name__)


class VersionInfo:
    """버전 정보 클래스"""

    def __init__(self, version: str, created_at: str, description: str, status: str):
        self.version = version
        self.created_at = created_at
        self.description = description
        self.status = status

    def is_active(self) -> bool:
        """활성 버전인지 확인"""
        return self.status == "active"

    def __repr__(self) -> str:
        return f"VersionInfo(version={self.version}, status={self.status})"


class PromptVersionManager:
    """프롬프트 버전 관리자"""

    def __init__(self, base_dir: Path):
        """
        버전 관리자 초기화

        Args:
            base_dir: 템플릿 기본 디렉토리
        """
        self.base_dir = base_dir
        self.versions: Dict[str, VersionInfo] = {}
        self.current_version: Optional[str] = None
        self.migration_rules: Dict[str, Dict] = {}

        self._load_version_config()

    def _load_version_config(self) -> None:
        """버전 설정 파일 로드"""
        version_file = self.base_dir / "versions.yaml"

        if not version_file.exists():
            logger.warning(f"Version config not found: {version_file}")
            # 기본 버전 설정
            self.current_version = "v1"
            self.versions["v1"] = VersionInfo(
                version="v1",
                created_at=datetime.now().isoformat(),
                description="Default version",
                status="active"
            )
            return

        try:
            with open(version_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)

            # 현재 버전 설정
            self.current_version = config.get("versions", {}).get("current", "v1")

            # 사용 가능한 버전 로드
            for version_data in config.get("versions", {}).get("available", []):
                version = version_data["version"]
                self.versions[version] = VersionInfo(
                    version=version,
                    created_at=version_data.get("created_at", ""),
                    description=version_data.get("description", ""),
                    status=version_data.get("status", "inactive")
                )

            # 마이그레이션 규칙 로드
            self.migration_rules = config.get("migration_rules", {})

            logger.info(f"Loaded {len(self.versions)} versions, current: {self.current_version}")

        except Exception as e:
            logger.error(f"Failed to load version config: {e}")
            # 기본값 설정
            self.current_version = "v1"
            self.versions["v1"] = VersionInfo(
                version="v1",
                created_at=datetime.now().isoformat(),
                description="Default version",
                status="active"
            )

    def get_version_path(self, version: Optional[str] = None) -> Path:
        """
        버전별 템플릿 경로 조회

        Args:
            version: 버전 (None이면 현재 버전)

        Returns:
            버전 디렉토리 경로
        """
        version = version or self.current_version
        return self.base_dir / version

    def list_versions(self) -> List[str]:
        """사용 가능한 버전 목록 조회"""
        return list(self.versions.keys())

    def get_version_info(self, version: str) -> Optional[VersionInfo]:
        """버전 정보 조회"""
        return self.versions.get(version)

    def set_current_version(self, version: str) -> bool:
        """
        현재 버전 설정

        Args:
            version: 설정할 버전

        Returns:
            성공 여부
        """
        if version not in self.versions:
            logger.error(f"Version not found: {version}")
            return False

        version_info = self.versions[version]
        if not version_info.is_active():
            logger.warning(f"Version {version} is not active (status: {version_info.status})")

        self.current_version = version
        logger.info(f"Current version set to: {version}")
        return True

    def migrate_prompt(self, prompt_name: str, from_version: str, to_version: str) -> Optional[str]:
        """
        프롬프트 이름 마이그레이션

        Args:
            prompt_name: 원본 프롬프트 이름
            from_version: 원본 버전
            to_version: 대상 버전

        Returns:
            마이그레이션된 프롬프트 이름
        """
        migration_key = f"{from_version}_to_{to_version}"
        rules = self.migration_rules.get(migration_key, {})

        # 이름 변경 규칙 확인
        for rename_rule in rules.get("rename", []):
            if rename_rule.get("old") == prompt_name:
                new_name = rename_rule.get("new")
                logger.info(f"Migrated prompt name: {prompt_name} -> {new_name}")
                return new_name

        # deprecated 확인
        if prompt_name in rules.get("deprecated", []):
            logger.warning(f"Prompt '{prompt_name}' is deprecated in {to_version}")

        return prompt_name

    def validate_version(self, version: str) -> bool:
        """
        버전 유효성 검증

        Args:
            version: 검증할 버전

        Returns:
            유효한 버전인지 여부
        """
        if version not in self.versions:
            return False

        version_path = self.get_version_path(version)
        return version_path.exists()

    def create_new_version(self, version: str, base_version: Optional[str] = None) -> bool:
        """
        새 버전 생성

        Args:
            version: 새 버전 이름
            base_version: 복사할 기본 버전 (None이면 빈 버전)

        Returns:
            성공 여부
        """
        if version in self.versions:
            logger.error(f"Version already exists: {version}")
            return False

        version_path = self.get_version_path(version)

        try:
            # 디렉토리 생성
            version_path.mkdir(parents=True, exist_ok=True)

            # 기본 버전에서 복사
            if base_version and base_version in self.versions:
                base_path = self.get_version_path(base_version)
                if base_path.exists():
                    import shutil
                    for file in base_path.glob("*.yaml"):
                        shutil.copy2(file, version_path / file.name)
                    logger.info(f"Copied templates from {base_version} to {version}")

            # 버전 정보 추가
            self.versions[version] = VersionInfo(
                version=version,
                created_at=datetime.now().isoformat(),
                description=f"New version based on {base_version}" if base_version else "New version",
                status="testing"
            )

            # 설정 파일 업데이트
            self._save_version_config()

            logger.info(f"Created new version: {version}")
            return True

        except Exception as e:
            logger.error(f"Failed to create version {version}: {e}")
            return False

    def _save_version_config(self) -> None:
        """버전 설정 파일 저장"""
        version_file = self.base_dir / "versions.yaml"

        config = {
            "versions": {
                "current": self.current_version,
                "available": [
                    {
                        "version": v.version,
                        "created_at": v.created_at,
                        "description": v.description,
                        "status": v.status
                    }
                    for v in self.versions.values()
                ]
            },
            "migration_rules": self.migration_rules
        }

        try:
            with open(version_file, "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, default_flow_style=False, allow_unicode=True)
            logger.info("Version config saved")
        except Exception as e:
            logger.error(f"Failed to save version config: {e}")