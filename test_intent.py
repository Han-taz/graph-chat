#!/usr/bin/env python3
"""의도 분류 테스트"""

import asyncio
import sys
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.workflows.nodes.intent_router import IntentRouterNode


async def main():
    """의도 분류 테스트"""
    print("\n🚀 의도 분류 테스트")

    # IntentRouterNode 생성
    intent_router = IntentRouterNode()

    # 머신러닝 관련 질문들
    test_questions = [
        "머신러닝이란 무엇인가요?",
        "지도학습과 비지도학습의 차이점은?",
        "딥러닝에 대해 설명해주세요",
        "신경망이란?",
        "파이썬이란 무엇인가요?",  # 이건 general_knowledge로 분류되어야 함
        "오늘 날씨가 어떤가요?",  # 이건 web_search로 분류되어야 함
    ]

    for question in test_questions:
        print(f"\n질문: {question}")
        print("-" * 30)

        try:
            result = await intent_router.process({
                "question": question,
                "user_id": "test_user",
                "session_id": "test_session"
            })

            intent = result.get("intent")
            confidence = result.get("intent_confidence", 0.0)
            reasoning = result.get("intent_reasoning", "")

            print(f"의도: {intent}")
            print(f"신뢰도: {confidence:.2f}")
            print(f"근거: {reasoning}")

        except Exception as e:
            print(f"에러: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())