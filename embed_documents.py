"""문서 임베딩 및 저장 스크립트"""

import asyncio
import sys
from pathlib import Path
from typing import List, Optional

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from langchain_core.documents import Document

from app.core.logging import get_logger
from app.db.pgvector_manager import get_pgvector_manager
from app.utils.document_processor import DocumentProcessor

logger = get_logger(__name__)


async def embed_sample_documents():
    """샘플 문서 임베딩 및 저장"""
    print("\n" + "="*50)
    print("샘플 문서 임베딩")
    print("="*50)

    # 문서 처리기 초기화
    processor = DocumentProcessor(
        chunk_size=500,  # 작은 청크로 테스트
        chunk_overlap=50
    )

    # PGVector 매니저 초기화
    manager = get_pgvector_manager()

    # 샘플 문서들 (실제 내용)
    sample_docs = [
        {
            "title": "LangGraph 소개",
            "content": """
LangGraph는 LLM을 사용하여 상태 기반 멀티 액터 애플리케이션을 구축하기 위한 라이브러리입니다.

주요 특징:
1. 순환 그래프 지원: 대부분의 에이전트 아키텍처에 필수적인 순환을 지원합니다.
2. 상태 관리: 각 노드가 상태를 읽고 업데이트할 수 있습니다.
3. 인간 개입: interrupt_before와 interrupt_after로 인간 승인을 받을 수 있습니다.
4. 스트리밍: 각 노드의 출력을 실시간으로 스트리밍할 수 있습니다.
5. 병렬 처리: Send API를 통해 여러 노드를 병렬로 실행할 수 있습니다.

LangGraph는 복잡한 대화형 AI 시스템, 멀티 에이전트 협업, 워크플로우 자동화에 적합합니다.
StateGraph를 사용하여 노드와 엣지를 정의하고, compile()로 실행 가능한 그래프를 만듭니다.
            """,
            "metadata": {"source": "langgraph_guide.md", "category": "framework", "language": "ko"}
        },
        {
            "title": "PGVector와 벡터 검색",
            "content": """
PGVector는 PostgreSQL에서 벡터 유사도 검색을 지원하는 강력한 확장입니다.

핵심 기능:
- 벡터 저장: 고차원 벡터를 효율적으로 저장
- 유사도 검색: 코사인 유사도, L2 거리, 내적 기반 검색
- 인덱싱: IVFFlat, HNSW 인덱스로 빠른 검색
- SQL 통합: 일반 SQL 쿼리와 벡터 검색 결합 가능

사용 사례:
1. 시맨틱 검색: 의미 기반 문서 검색
2. 추천 시스템: 유사 아이템 추천
3. RAG 시스템: 검색 증강 생성
4. 이미지 검색: 이미지 임베딩 기반 검색

LangChain과 통합하여 PGVectorStore를 사용하면 쉽게 벡터 DB를 구축할 수 있습니다.
            """,
            "metadata": {"source": "pgvector_manual.pdf", "category": "database", "language": "ko"}
        },
        {
            "title": "Azure OpenAI 서비스",
            "content": """
Azure OpenAI는 Microsoft Azure에서 제공하는 엔터프라이즈급 AI 서비스입니다.

제공 모델:
- GPT-4: 최신 대규모 언어 모델
- GPT-3.5-Turbo: 빠르고 효율적인 모델
- Embeddings: text-embedding-ada-002, text-embedding-3-small/large
- DALL-E: 이미지 생성 모델
- Whisper: 음성 인식 모델

장점:
1. 엔터프라이즈 보안: VNet, Private Endpoint 지원
2. 규정 준수: SOC2, HIPAA, ISO 인증
3. 콘텐츠 필터링: 유해 콘텐츠 자동 차단
4. 높은 가용성: SLA 99.9% 보장
5. 비용 관리: 상세한 사용량 모니터링

Azure OpenAI는 프로덕션 환경에서 안정적으로 AI를 활용할 수 있게 해줍니다.
            """,
            "metadata": {"source": "azure_openai_overview.pptx", "category": "ai_service", "language": "ko"}
        },
        {
            "title": "FastAPI 프레임워크",
            "content": """
FastAPI는 현대적이고 빠른 웹 API를 구축하기 위한 Python 프레임워크입니다.

주요 특징:
- 높은 성능: Starlette와 Pydantic 기반으로 Node.js와 Go에 필적
- 자동 문서화: OpenAPI(Swagger) 문서 자동 생성
- 타입 힌트: Python 타입 힌트로 자동 검증과 직렬화
- 비동기 지원: async/await 네이티브 지원
- 의존성 주입: 강력한 의존성 주입 시스템

장점:
1. 개발 속도: 200-300% 빠른 개발
2. 버그 감소: 타입 체크로 40% 버그 감소
3. 직관적: 훌륭한 에디터 지원
4. 표준 기반: OpenAPI, JSON Schema
5. 프로덕션 준비: Uvicorn으로 높은 성능

FastAPI는 마이크로서비스, RESTful API, 실시간 애플리케이션에 이상적입니다.
            """,
            "metadata": {"source": "fastapi_docs.md", "category": "web_framework", "language": "ko"}
        },
        {
            "title": "RAG 시스템 구축",
            "content": """
RAG(Retrieval Augmented Generation)는 검색과 생성을 결합한 AI 시스템입니다.

구성 요소:
1. 문서 처리: 문서를 청크로 분할
2. 임베딩: 청크를 벡터로 변환
3. 벡터 저장: 벡터 DB에 저장
4. 검색: 쿼리와 유사한 청크 검색
5. 생성: 검색 결과를 컨텍스트로 답변 생성

구현 단계:
- 데이터 수집 및 전처리
- 청킹 전략 결정 (크기, 중첩)
- 임베딩 모델 선택
- 벡터 DB 설정 (PGVector, Pinecone 등)
- 검색 알고리즘 구현
- 프롬프트 엔지니어링
- LLM 통합

RAG는 할루시네이션을 줄이고 최신 정보를 제공하는 효과적인 방법입니다.
            """,
            "metadata": {"source": "rag_architecture.pdf", "category": "ai_pattern", "language": "ko"}
        }
    ]

    all_chunks = []

    # 각 문서를 처리하고 청크 생성
    for doc_info in sample_docs:
        print(f"\n📄 처리 중: {doc_info['title']}")

        # 문서를 청크로 분할
        chunks = processor.process_text(
            text=doc_info["content"],
            metadata={
                **doc_info["metadata"],
                "title": doc_info["title"]
            }
        )

        print(f"   → {len(chunks)}개 청크 생성")
        all_chunks.extend(chunks)

    # PGVector에 저장
    if all_chunks:
        print(f"\n💾 총 {len(all_chunks)}개 청크를 PGVector에 저장 중...")
        try:
            doc_ids = manager.add_documents(all_chunks)
            print(f"✅ {len(doc_ids)}개 문서 저장 완료")
            return True
        except Exception as e:
            print(f"❌ 저장 실패: {e}")
            return False

    return False


async def embed_files_from_directory(
    directory: Path,
    file_patterns: Optional[List[str]] = None
):
    """디렉토리의 파일들을 임베딩

    Args:
        directory: 파일 디렉토리
        file_patterns: 파일 패턴 리스트 (예: ["*.md", "*.txt"])
    """
    print("\n" + "="*50)
    print(f"디렉토리 파일 임베딩: {directory}")
    print("="*50)

    directory = Path(directory)
    if not directory.exists():
        print(f"❌ 디렉토리가 존재하지 않음: {directory}")
        return

    # 파일 패턴 기본값
    if not file_patterns:
        file_patterns = ["*.txt", "*.md", "*.log"]

    # 문서 처리기 초기화
    processor = DocumentProcessor(
        chunk_size=1000,
        chunk_overlap=200
    )

    # PGVector 매니저
    manager = get_pgvector_manager()

    # 파일 찾기 및 처리
    all_chunks = []
    for pattern in file_patterns:
        files = list(directory.glob(pattern))
        print(f"\n📁 {pattern}: {len(files)}개 파일 발견")

        for file_path in files:
            print(f"   📄 {file_path.name}")
            chunks = processor.process_file(file_path)
            all_chunks.extend(chunks)

    # 임베딩 및 저장
    if all_chunks:
        print(f"\n💾 총 {len(all_chunks)}개 청크 저장 중...")
        try:
            doc_ids = manager.add_documents(all_chunks)
            print(f"✅ 저장 완료")
        except Exception as e:
            print(f"❌ 저장 실패: {e}")


async def clear_collection(collection_name: Optional[str] = None):
    """컬렉션 초기화

    Args:
        collection_name: 컬렉션 이름
    """
    print("\n" + "="*50)
    print("컬렉션 초기화")
    print("="*50)

    manager = get_pgvector_manager(collection_name)

    try:
        manager.delete_collection()
        print(f"✅ 컬렉션 '{collection_name or 'documents'}' 삭제 완료")

        # 다시 생성
        manager._initialize_store()
        print(f"✅ 컬렉션 재생성 완료")
    except Exception as e:
        print(f"❌ 초기화 실패: {e}")


async def test_embedded_search():
    """임베딩된 문서 검색 테스트"""
    print("\n" + "="*50)
    print("임베딩 검색 테스트")
    print("="*50)

    manager = get_pgvector_manager()

    test_queries = [
        "LangGraph의 병렬 처리 기능",
        "벡터 데이터베이스 인덱싱",
        "Azure OpenAI 보안 기능",
        "FastAPI 성능",
        "RAG 시스템 구성 요소",
    ]

    for query in test_queries:
        print(f"\n🔍 검색: {query}")
        print("-" * 30)

        try:
            # 유사도 검색
            results = manager.similarity_search_with_score(query, k=2)

            for doc, score in results:
                source = doc.metadata.get("source", "unknown")
                title = doc.metadata.get("title", "")
                print(f"   [{score:.3f}] {title} ({source})")
                print(f"   내용: {doc.page_content[:100]}...")

        except Exception as e:
            print(f"❌ 검색 실패: {e}")


async def main():
    """메인 함수"""
    import argparse

    parser = argparse.ArgumentParser(description="문서 임베딩 도구")
    parser.add_argument("--clear", action="store_true", help="컬렉션 초기화")
    parser.add_argument("--sample", action="store_true", help="샘플 문서 임베딩")
    parser.add_argument("--dir", type=str, help="디렉토리 경로")
    parser.add_argument("--test", action="store_true", help="검색 테스트")

    args = parser.parse_args()

    print("\n🚀 문서 임베딩 도구 시작\n")

    # 컬렉션 초기화
    if args.clear:
        await clear_collection()

    # 샘플 문서 임베딩
    if args.sample or (not args.dir and not args.test):
        await embed_sample_documents()

    # 디렉토리 파일 임베딩
    if args.dir:
        await embed_files_from_directory(Path(args.dir))

    # 검색 테스트
    if args.test:
        await test_embedded_search()

    print("\n✅ 완료\n")


if __name__ == "__main__":
    # 사용 예시:
    # python embed_documents.py --sample          # 샘플 문서 임베딩
    # python embed_documents.py --clear           # 컬렉션 초기화
    # python embed_documents.py --dir ./docs      # 디렉토리 임베딩
    # python embed_documents.py --test            # 검색 테스트
    asyncio.run(main())