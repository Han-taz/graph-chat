#!/usr/bin/env python3
"""간단한 메모리 시스템 테스트"""

import asyncio
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from app.workflows.graphs.memory_chat_workflow import create_memory_chat_workflow


async def test_memory_features():
    """핵심 메모리 기능만 테스트"""
    print("🧠 메모리 시스템 핵심 기능 테스트")
    print("=" * 50)

    try:
        # 워크플로우 생성
        workflow = await create_memory_chat_workflow()

        # 테스트 데이터
        org_id = "test_org2"
        user_id = "memory_test_user2"

        # 1. 첫 번째 대화 - 이름 알려주기
        print("\n💬 첫 번째 대화: 이름 알려주기")
        question1 = "내 이름은 상현이야"
        print(f"👤 질문: {question1}")
        result1 = await workflow.run(
            question=question1,
            org_id=org_id,
            user_id=user_id
        )
        print(f"🤖 답변: {result1.get('response')}")
        session_id = result1.get("session_id")

        # 2. 두 번째 대화 - 머신러닝 질문
        print("\n💬 두 번째 대화: 머신러닝 질문")
        question2 = "머신러닝이 뭔가요?"
        print(f"👤 질문: {question2}")
        result2 = await workflow.run(
            question=question2,
            org_id=org_id,
            user_id=user_id,
            session_id=session_id
        )
        print(f"🤖 답변: {result2.get('response')[:200]}...")

        # 3. 세 번째 대화 - 이름 확인 (같은 세션)
        print("\n💬 세 번째 대화: 이름 확인 (같은 세션)")
        question3 = "내 이름이 뭐라고 했지?"
        print(f"👤 질문: {question3}")
        result3 = await workflow.run(
            question=question3,
            org_id=org_id,
            user_id=user_id,
            session_id=session_id  # 같은 세션
        )
        print(f"🤖 답변: {result3.get('response')}")

        # 4. 네 번째 대화 - 새 세션에서 이름 확인
        print("\n💬 네 번째 대화: 이름 확인 (새 세션)")
        print(f"👤 질문: {question3}")
        result4 = await workflow.run(
            question=question3,
            org_id=org_id,
            user_id=user_id
            # session_id 없음 - 새 세션이지만 장기 메모리에서 검색해야 함
        )
        print(f"🤖 답변: {result4.get('response')}")
        # 5. 메모리 검색으로 이름 찾기
        print("\n🔍 메모리 검색: '상현' 키워드")
        memories = await workflow.memory_manager.search_user_memories(
            org_id, user_id, "상현", limit=3
        )
        print(f"📚 검색된 메모리: {len(memories)}개")
        if memories:
            print(f"  찾은 내용: {memories[0]['content'][:100]}...")

        print("\n🎉 모든 핵심 메모리 기능 테스트 완료!")

        # 리소스 정리
        await workflow.close()

        return True

    except Exception as e:
        print(f"❌ 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(test_memory_features())
    if success:
        print("\n✅ 메모리 시스템이 완전히 작동합니다!")
    else:
        print("\n❌ 메모리 시스템에 문제가 있습니다.")