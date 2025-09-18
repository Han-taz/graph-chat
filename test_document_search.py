#!/usr/bin/env python3
"""문서 검색 기능 테스트"""

import asyncio
import sys
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.core.logging import get_logger
from app.workflows.graphs.chat_workflow import create_chat_workflow

logger = get_logger(__name__)


async def test_document_search():
    """임베딩된 PDF 문서 검색 테스트"""
    print("\n" + "="*50)
    print("문서 검색 기능 테스트")
    print("="*50)

    # 워크플로우 생성
    workflow = create_chat_workflow()

    # 문서 검색 관련 질문들
    test_questions = [
        "머신러닝이란 무엇인가요?",
        "기계학습의 종류는?",
        "지도학습과 비지도학습의 차이점은?",
        "딥러닝에 대해 알려주세요",
        "신경망이란 무엇인가요?"
    ]

    for question in test_questions:
        print(f"\n🔍 질문: {question}")
        print("-" * 40)

        try:
            # 워크플로우 실행
            result = await workflow.run(
                question=question,
                user_id="test_user",
                session_id="test_session"
            )

            print(f"의도: {result.get('intent')}")
            print(f"실행 경로: {' -> '.join(result.get('execution_path', []))}")
            print(f"문서 검색 결과 수: {result.get('document_count', 0)}")

            if result.get("document_search_performed"):
                print("✅ 문서 검색 수행됨")
                response = result.get("response", "")
                # 응답 요약 출력 (너무 길면 잘라서)
                summary = response[:200] + "..." if len(response) > 200 else response
                print(f"응답: {summary}")
            else:
                print("❌ 문서 검색 수행되지 않음")
                print(f"응답: {result.get('response', '')[:100]}...")

        except Exception as e:
            print(f"❌ 테스트 실패: {e}")
            import traceback
            traceback.print_exc()


async def test_document_search_direct():
    """DocumentSearchNode 직접 테스트"""
    print("\n" + "="*50)
    print("DocumentSearchNode 직접 테스트")
    print("="*50)

    from app.workflows.nodes.document_search import DocumentSearchNode

    # 문서 검색 노드 생성
    doc_search = DocumentSearchNode(k=3)

    test_queries = [
        "머신러닝이란",
        "지도학습",
        "딥러닝 신경망"
    ]

    for query in test_queries:
        print(f"\n🔍 검색: {query}")
        print("-" * 30)

        try:
            # 직접 검색 수행
            result = await doc_search.process({
                "question": query,
                "optimized_query": query
            })

            search_results = result.get("document_search_results", [])
            print(f"검색 결과: {len(search_results)}개")

            for idx, doc_result in enumerate(search_results[:2], 1):  # 처음 2개만
                source = doc_result.get("source", "unknown")
                page = doc_result.get("page", "?")
                content = doc_result.get("content", "")[:100] + "..."
                print(f"  [{idx}] {source} (페이지 {page})")
                print(f"      {content}")

        except Exception as e:
            print(f"❌ 검색 실패: {e}")
            import traceback
            traceback.print_exc()


async def main():
    """메인 함수"""
    print("\n🚀 문서 검색 테스트 시작")

    # PGVector 연결 상태 확인
    from app.db.pgvector_manager import get_pgvector_manager
    manager = get_pgvector_manager()
    await manager.ensure_initialized()
    info = manager.get_collection_info()
    print(f"\n📊 PGVector 정보: {info['collection_name']} ({info['vector_dimension']}차원)")

    # 직접 검색 테스트
    await test_document_search_direct()

    # 워크플로우 통합 테스트
    await test_document_search()

    print("\n✅ 모든 테스트 완료")


if __name__ == "__main__":
    asyncio.run(main())