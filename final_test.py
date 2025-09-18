#!/usr/bin/env python3
"""최종 문서 검색 테스트"""

import asyncio
import sys
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.workflows.graphs.chat_workflow import create_chat_workflow


async def main():
    """최종 테스트"""
    print("\n🚀 최종 문서 검색 테스트")

    # 워크플로우 생성
    workflow = create_chat_workflow()

    # 문서 검색을 명시한 질문들
    test_questions = [
        "내가 업로드한 문서에서 머신러닝이란 무엇인지 알려주세요",
        "문서에서 지도학습에 대해 검색해주세요",
        "업로드된 PDF에서 딥러닝 관련 내용을 찾아주세요",
        "내부 문서에서 신경망에 대한 설명을 찾아주세요"
    ]

    for question in test_questions:
        print(f"\n🔍 질문: {question}")
        print("-" * 60)

        try:
            result = await workflow.run(
                question=question,
                user_id="test_user",
                session_id="test_session"
            )

            print(f"성공: {result.get('success')}")
            print(f"의도: {result.get('intent')}")
            print(f"실행경로: {' -> '.join(result.get('execution_path', []))}")

            # 메타데이터에서 문서 검색 여부 확인
            metadata = result.get('metadata', {})
            search_performed = metadata.get('search_performed', False)
            print(f"검색 수행: {search_performed}")

            if result.get('response'):
                response = result.get('response')
                summary = response[:300] + "..." if len(response) > 300 else response
                print(f"응답: {summary}")

            if result.get('error'):
                print(f"에러: {result.get('error')}")

        except Exception as e:
            print(f"예외 발생: {e}")
            import traceback
            traceback.print_exc()

        print()  # 빈 줄 추가


if __name__ == "__main__":
    asyncio.run(main())