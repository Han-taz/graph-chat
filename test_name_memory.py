#!/usr/bin/env python3
"""이름 기억 테스트"""

import asyncio
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from app.workflows.graphs.memory_chat_workflow import create_memory_chat_workflow


async def test_name_memory():
    """이름 기억 테스트"""
    print("🧠 이름 기억 테스트")
    print("=" * 50)

    workflow = await create_memory_chat_workflow()

    org_id = "test_org"
    user_id = "test_user"

    # 1. 이름 알려주기
    print("\n1️⃣ 이름 알려주기")
    question1 = "내 이름은 상현이야"
    print(f"👤: {question1}")
    result1 = await workflow.run(
        question=question1,
        org_id=org_id,
        user_id=user_id
    )
    print(f"🤖: {result1.get('response')}")
    session_id = result1.get("session_id")

    # 2. 바로 이름 물어보기 (같은 세션)
    print("\n2️⃣ 바로 이름 물어보기 (같은 세션)")
    question2 = "내 이름이 뭐야?"
    print(f"👤: {question2}")
    result2 = await workflow.run(
        question=question2,
        org_id=org_id,
        user_id=user_id,
        session_id=session_id
    )
    print(f"🤖: {result2.get('response')}")

    # 3. 새 세션에서 이름 물어보기
    print("\n3️⃣ 새 세션에서 이름 물어보기")
    print(f"👤: {question2}")
    result3 = await workflow.run(
        question=question2,
        org_id=org_id,
        user_id=user_id
        # 새 세션
    )
    print(f"🤖: {result3.get('response')}")

    # 4. 메모리 검색 직접 확인
    print("\n4️⃣ 메모리 직접 검색")

    # 이름으로 검색
    memories = await workflow.memory_manager.search_user_memories(
        org_id, user_id, "상현", limit=3
    )
    print(f"'상현' 검색 결과: {len(memories)}개")
    for mem in memories:
        print(f"  - {mem['content'][:50]}...")

    # 질문으로 검색
    memories2 = await workflow.memory_manager.search_user_memories(
        org_id, user_id, "내 이름이 뭐야", limit=3
    )
    print(f"\n'내 이름이 뭐야' 검색 결과: {len(memories2)}개")
    for mem in memories2:
        print(f"  - {mem['content'][:50]}...")

    await workflow.close()


if __name__ == "__main__":
    asyncio.run(test_name_memory())