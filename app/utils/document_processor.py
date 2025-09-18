"""문서 처리 유틸리티 - 청킹 및 임베딩"""

from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.core.logging import get_logger

logger = get_logger(__name__)


class DocumentProcessor:
    """문서 처리 클래스 - 청킹 및 메타데이터 관리"""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None
    ):
        """문서 처리기 초기화

        Args:
            chunk_size: 청크 크기
            chunk_overlap: 청크 간 중첩 크기
            separators: 텍스트 분할 구분자
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # 한국어 + 영어 최적화 구분자
        default_separators = [
            "\n\n",  # 단락
            "\n",    # 줄바꿈
            ".",     # 문장 (영어)
            "。",    # 문장 (일본어/중국어)
            "!",     # 느낌표
            "?",     # 물음표
            ";",     # 세미콜론
            ",",     # 쉼표
            " ",     # 공백
            "",      # 문자
        ]

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or default_separators,
            length_function=len,
        )

    def process_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """텍스트를 청크로 분할

        Args:
            text: 원본 텍스트
            metadata: 문서 메타데이터

        Returns:
            Document 청크 리스트
        """
        if not text.strip():
            logger.warning("빈 텍스트 입력")
            return []

        # 텍스트 분할
        chunks = self.text_splitter.split_text(text)

        # Document 객체 생성
        documents = []
        base_metadata = metadata or {}

        for idx, chunk in enumerate(chunks):
            chunk_metadata = {
                **base_metadata,
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "chunk_size": len(chunk),
            }

            documents.append(
                Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                )
            )

        logger.info(f"텍스트를 {len(documents)}개 청크로 분할")
        return documents

    def process_documents(
        self,
        documents: List[Document],
        preserve_metadata: bool = True
    ) -> List[Document]:
        """Document 리스트를 청크로 분할

        Args:
            documents: 원본 Document 리스트
            preserve_metadata: 원본 메타데이터 보존 여부

        Returns:
            청크된 Document 리스트
        """
        all_chunks = []

        for doc_idx, doc in enumerate(documents):
            # 원본 메타데이터
            base_metadata = doc.metadata if preserve_metadata else {}
            base_metadata["original_doc_index"] = doc_idx

            # 텍스트 분할
            chunks = self.text_splitter.split_text(doc.page_content)

            # 청크별 Document 생성
            for chunk_idx, chunk in enumerate(chunks):
                chunk_metadata = {
                    **base_metadata,
                    "chunk_index": chunk_idx,
                    "total_chunks": len(chunks),
                }

                all_chunks.append(
                    Document(
                        page_content=chunk,
                        metadata=chunk_metadata
                    )
                )

        logger.info(f"{len(documents)}개 문서를 {len(all_chunks)}개 청크로 분할")
        return all_chunks

    def process_file(
        self,
        file_path: Path,
        file_type: Optional[str] = None,
        encoding: str = "utf-8"
    ) -> List[Document]:
        """파일을 읽고 청크로 분할

        Args:
            file_path: 파일 경로
            file_type: 파일 타입 (자동 감지)
            encoding: 텍스트 인코딩

        Returns:
            Document 청크 리스트
        """
        file_path = Path(file_path)

        if not file_path.exists():
            logger.error(f"파일이 존재하지 않음: {file_path}")
            return []

        # 파일 타입 자동 감지
        if not file_type:
            file_type = file_path.suffix.lower()

        # 텍스트 파일 읽기
        if file_type in [".txt", ".md", ".log"]:
            try:
                text = file_path.read_text(encoding=encoding)
                metadata = {
                    "source": str(file_path),
                    "file_name": file_path.name,
                    "file_type": file_type,
                }
                return self.process_text(text, metadata)
            except Exception as e:
                logger.error(f"파일 읽기 실패: {e}")
                return []

        # PDF 파일 읽기
        elif file_type == ".pdf":
            return self.process_pdf(file_path)

        # TODO: DOCX, PPTX 등 다른 파일 타입 지원
        else:
            logger.warning(f"지원하지 않는 파일 타입: {file_type}")
            return []

    def process_pdf(self, file_path: Path) -> List[Document]:
        """PDF 파일 처리

        Args:
            file_path: PDF 파일 경로

        Returns:
            Document 청크 리스트
        """
        try:
            from pypdf import PdfReader
        except ImportError:
            logger.error("pypdf가 설치되지 않음. 'pip install pypdf' 실행 필요")
            return []

        try:
            reader = PdfReader(str(file_path))
            documents = []

            # 각 페이지 처리
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()

                if not text.strip():
                    continue

                # 페이지별 메타데이터
                page_metadata = {
                    "source": str(file_path),
                    "file_name": file_path.name,
                    "file_type": ".pdf",
                    "page": page_num,
                    "total_pages": len(reader.pages),
                }

                # 페이지 텍스트를 청크로 분할
                page_chunks = self.process_text(text, page_metadata)
                documents.extend(page_chunks)

            logger.info(f"PDF 처리 완료: {file_path.name} ({len(reader.pages)}페이지, {len(documents)}개 청크)")
            return documents

        except Exception as e:
            logger.error(f"PDF 처리 실패: {e}")
            return []

    def create_summary_chunk(
        self,
        documents: List[Document],
        max_length: int = 500
    ) -> Optional[Document]:
        """문서 요약 청크 생성

        Args:
            documents: 문서 리스트
            max_length: 최대 요약 길이

        Returns:
            요약 Document
        """
        if not documents:
            return None

        # 모든 텍스트 결합
        all_text = " ".join([doc.page_content for doc in documents])

        # 간단한 요약 (처음 N자)
        summary = all_text[:max_length]
        if len(all_text) > max_length:
            summary += "..."

        return Document(
            page_content=summary,
            metadata={
                "type": "summary",
                "source_count": len(documents),
                "total_length": len(all_text),
            }
        )