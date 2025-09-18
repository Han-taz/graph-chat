"""프롬프트 파일 로딩 및 파싱 기능"""

from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import ValidationError

from app.core.logging import get_logger
from app.workflows.prompts.models import PromptMetadata, PromptTemplate, PromptType

logger = get_logger(__name__)


class PromptLoader:
    """프롬프트 파일 로더"""

    @staticmethod
    def load_yaml_file(file_path: Path) -> Dict[str, Any]:
        """
        YAML 파일 로드

        Args:
            file_path: YAML 파일 경로

        Returns:
            파싱된 YAML 데이터

        Raises:
            ValueError: YAML 파싱 실패 시
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if not data:
                    raise ValueError(f"Empty YAML file: {file_path}")
                return data
        except yaml.YAMLError as e:
            raise ValueError(f"Failed to parse YAML file {file_path}: {e}") from e
        except Exception as e:
            raise ValueError(f"Error reading file {file_path}: {e}") from e

    @staticmethod
    def load_text_file(file_path: Path) -> str:
        """
        텍스트 파일 로드

        Args:
            file_path: 텍스트 파일 경로

        Returns:
            파일 내용

        Raises:
            ValueError: 파일 읽기 실패 시
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                if not content.strip():
                    raise ValueError(f"Empty text file: {file_path}")
                return content
        except Exception as e:
            raise ValueError(f"Error reading file {file_path}: {e}") from e

    @staticmethod
    def parse_yaml_prompt(data: Dict[str, Any], file_path: Path) -> PromptTemplate:
        """
        YAML 데이터를 프롬프트 템플릿으로 파싱

        Args:
            data: YAML 데이터
            file_path: 원본 파일 경로 (에러 메시지용)

        Returns:
            파싱된 프롬프트 템플릿

        Raises:
            ValueError: 파싱 실패 시
        """
        try:
            # 메타데이터 추출
            metadata_dict = data.get("metadata", {})
            if "name" not in metadata_dict:
                # 파일명을 기본 이름으로 사용
                metadata_dict["name"] = file_path.stem

            # 타입 변환
            if "type" in metadata_dict:
                metadata_dict["type"] = PromptType(metadata_dict["type"])

            metadata = PromptMetadata(**metadata_dict)

            # 템플릿 추출
            template = data.get("template", "")
            if not template:
                raise ValueError("Template content is required")

            # 프롬프트 템플릿 생성
            return PromptTemplate(
                metadata=metadata,
                template=template,
                examples=data.get("examples"),
                default_values=data.get("default_values"),
            )
        except ValidationError as e:
            raise ValueError(f"Invalid prompt structure in {file_path}: {e}") from e
        except Exception as e:
            raise ValueError(f"Failed to parse prompt from {file_path}: {e}") from e

    @staticmethod
    def parse_text_prompt(content: str, file_path: Path) -> PromptTemplate:
        """
        텍스트 파일을 프롬프트 템플릿으로 파싱

        Args:
            content: 파일 내용
            file_path: 원본 파일 경로

        Returns:
            파싱된 프롬프트 템플릿
        """
        # 파일명을 프롬프트 이름으로 사용
        name = file_path.stem

        # 간단한 메타데이터 생성
        metadata = PromptMetadata(
            name=name,
            type=PromptType.USER,
            description=f"Text prompt from {file_path.name}",
        )

        return PromptTemplate(
            metadata=metadata,
            template=content.strip(),
        )