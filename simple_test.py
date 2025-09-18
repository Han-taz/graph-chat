#!/usr/bin/env python3
"""간단한 문서 검색 테스트"""

import asyncio
import sys
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.workflows.graphs.chat_workflow import create_chat_workflow


async def main():
    """간단한 테스트"""
    print("\n🚀 간단한 문서 검색 테스트")

    # 워크플로우 생성
    workflow = create_chat_workflow()

    # 간단한 질문 테스트
    question = "머신러닝이란 무엇인가요?"

    print(f"\n질문: {question}")

    try:
        result = await workflow.run(
            question=question,
            user_id="test_user",
            session_id="test_session"
        )

        print(f"성공: {result.get('success')}")
        print(f"의도: {result.get('intent')}")
        print(f"실행경로: {result.get('execution_path')}")
        if result.get('response'):
            print(f"응답: {result.get('response')[:100]}...")
        if result.get('error'):
            print(f"에러: {result.get('error')}")

    except Exception as e:
        print(f"예외 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())