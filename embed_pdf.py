"""PDF 문서 임베딩 스크립트"""

import asyncio
import sys
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.core.logging import get_logger
from app.db.pgvector_manager import get_pgvector_manager
from app.utils.document_processor import DocumentProcessor

logger = get_logger(__name__)


async def embed_pdf_file(pdf_path: str):
    """PDF 파일 임베딩 및 저장

    Args:
        pdf_path: PDF 파일 경로
    """
    pdf_path = Path(pdf_path)

    print("\n" + "="*50)
    print(f"PDF 파일 임베딩: {pdf_path.name}")
    print("="*50)

    if not pdf_path.exists():
        print(f"❌ 파일이 존재하지 않음: {pdf_path}")
        return False

    # 문서 처리기 초기화 (PDF는 더 큰 청크 사용)
    processor = DocumentProcessor(
        chunk_size=800,  # PDF는 더 큰 청크
        chunk_overlap=100
    )

    # PGVector 매니저
    manager = get_pgvector_manager()

    # 매니저 초기화
    await manager.ensure_initialized()

    try:
        # PDF 처리
        print(f"\n📄 PDF 처리 중...")
        chunks = processor.process_pdf(pdf_path)

        if not chunks:
            print("❌ PDF에서 텍스트를 추출할 수 없습니다")
            return False

        print(f"✅ {len(chunks)}개 청크 생성")

        # 청크 미리보기
        print("\n📝 첫 번째 청크 미리보기:")
        print("-" * 40)
        print(chunks[0].page_content[:300] + "...")
        print("-" * 40)

        # 메타데이터 확인
        print(f"\n📋 메타데이터:")
        first_metadata = chunks[0].metadata
        print(f"   - 파일명: {first_metadata.get('file_name')}")
        print(f"   - 페이지: {first_metadata.get('page')}/{first_metadata.get('total_pages')}")
        print(f"   - 청크 인덱스: {first_metadata.get('chunk_index')}/{first_metadata.get('total_chunks')}")

        # PGVector에 저장
        print(f"\n💾 PGVector에 저장 중...")
        doc_ids = await manager.add_documents(chunks)
        print(f"✅ {len(doc_ids)}개 청크 저장 완료")

        # 검색 테스트
        await test_pdf_search(pdf_path.stem)

        return True

    except Exception as e:
        print(f"❌ PDF 임베딩 실패: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_pdf_search(document_name: str):
    """임베딩된 PDF 검색 테스트

    Args:
        document_name: 문서 이름 (검색 키워드)
    """
    print("\n" + "="*50)
    print("PDF 검색 테스트")
    print("="*50)

    manager = get_pgvector_manager()
    await manager.ensure_initialized()

    # 머신러닝 관련 검색어
    test_queries = [
        "머신러닝이란",
        "기계학습",
        "machine learning",
        "지도학습",
        "비지도학습",
        "딥러닝",
        "신경망",
        document_name,  # 문서 제목으로도 검색
    ]

    for query in test_queries[:5]:  # 처음 5개만 테스트
        print(f"\n🔍 검색: {query}")
        print("-" * 30)

        try:
            # 유사도 검색
            results = await manager.similarity_search_with_score(query, k=2)

            if results:
                for doc, score in results:
                    page = doc.metadata.get("page", "?")
                    file_name = doc.metadata.get("file_name", "unknown")
                    print(f"   [{score:.3f}] {file_name} (페이지 {page})")
                    print(f"   내용: {doc.page_content[:150]}...")
            else:
                print("   검색 결과 없음")

        except Exception as e:
            print(f"❌ 검색 실패: {e}")


async def check_collection_status():
    """컬렉션 상태 확인"""
    print("\n" + "="*50)
    print("컬렉션 상태")
    print("="*50)

    manager = get_pgvector_manager()
    await manager.ensure_initialized()
    info = manager.get_collection_info()

    print(f"📊 컬렉션 정보:")
    print(f"   - 이름: {info['collection_name']}")
    print(f"   - 데이터베이스: {info['database']}")
    print(f"   - 벡터 차원: {info['vector_dimension']}")
    print(f"   - 거리 전략: {info['distance_strategy']}")


async def main():
    """메인 함수"""
    print("\n🚀 PDF 임베딩 도구 시작\n")

    # 컬렉션 상태 확인
    await check_collection_status()

    # PDF 파일 경로
    pdf_path = "/Users/kevin/project/chatbot-project/docs/01장 머신러닝이란 이강희.pdf"

    # PDF 임베딩
    success = await embed_pdf_file(pdf_path)

    if success:
        print("\n✅ PDF 임베딩 완료!")
        print("\n💡 이제 워크플로우에서 '머신러닝', '기계학습' 등으로 검색해보세요.")
    else:
        print("\n❌ PDF 임베딩 실패")
        print("\n💡 pypdf 설치 확인: pip install pypdf")

    print("\n" + "="*50)


if __name__ == "__main__":
    asyncio.run(main())