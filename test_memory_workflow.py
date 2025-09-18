#!/usr/bin/env python3
"""메모리 시스템이 통합된 워크플로우 테스트"""

import asyncio
import sys
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.workflows.graphs.memory_chat_workflow import create_memory_chat_workflow


async def test_memory_chat_workflow():
    """메모리 기반 채팅 워크플로우 테스트"""
    print("\n🚀 메모리 기반 챗봇 워크플로우 테스트 시작")
    print("="*60)

    try:
        # 메모리 워크플로우 생성 및 초기화
        print("📋 워크플로우 초기화 중...")
        workflow = await create_memory_chat_workflow(
            enable_parallel_search=True,
            max_search_results=5
        )

        # 테스트 데이터
        org_id = "test_org"
        user_id = "test_user"
        test_conversations = [
            {
                "question": "안녕하세요! 저는 머신러닝을 공부하고 있습니다.",
                "expected_intent": "general_knowledge"
            },
            {
                "question": "내가 업로드한 문서에서 지도학습에 대해 알려주세요",
                "expected_intent": "document_search"
            },
            {
                "question": "지금까지 우리가 이야기한 머신러닝 내용을 요약해주세요",
                "expected_intent": "general_knowledge"
            },
            {
                "question": "딥러닝과 머신러닝의 차이점은 무엇인가요?",
                "expected_intent": "document_search"
            }
        ]

        session_id = None  # 첫 번째 대화에서 세션 생성

        # 대화 시뮬레이션
        for i, conv in enumerate(test_conversations, 1):
            print(f"\n💬 대화 {i}: {conv['question']}")
            print("-" * 50)

            try:
                # 워크플로우 실행
                result = await workflow.run(
                    question=conv["question"],
                    org_id=org_id,
                    user_id=user_id,
                    session_id=session_id  # 첫 번째는 None, 이후는 재사용
                )

                # 세션 ID 저장 (첫 번째 대화 후)
                if not session_id and result.get("session_id"):
                    session_id = result["session_id"]
                    print(f"📝 세션 생성됨: {session_id}")

                # 결과 출력
                print(f"✅ 성공: {result.get('success', False)}")
                print(f"🎯 의도: {result.get('intent', 'unknown')}")
                print(f"📊 신뢰도: {result.get('confidence', 0):.2f}")
                print(f"🛤️  실행 경로: {' -> '.join(result.get('execution_path', []))}")
                print(f"💾 메모리 저장: {result.get('memory_stored', False)}")
                print(f"🧠 컨텍스트 사용: {result.get('context_used', False)}")

                # 응답 출력
                response = result.get("response", "")
                if response:
                    summary = response[:200] + "..." if len(response) > 200 else response
                    print(f"💭 응답: {summary}")

                # 후속 제안
                suggestions = result.get("suggestions", [])
                if suggestions:
                    print(f"💡 후속 제안:")
                    for j, suggestion in enumerate(suggestions, 1):
                        print(f"    {j}. {suggestion}")

                # 에러 체크
                if result.get("error"):
                    print(f"❌ 에러: {result['error']}")

            except Exception as e:
                print(f"❌ 대화 {i} 실패: {e}")
                import traceback
                traceback.print_exc()

        # 세션 정보 조회
        print(f"\n📊 세션 정보 조회")
        print("="*40)

        try:
            # 사용자 세션 목록
            sessions = await workflow.session_manager.list_user_sessions(org_id, user_id)
            print(f"👤 사용자 세션 수: {len(sessions)}")

            if sessions:
                for session in sessions[:3]:  # 최대 3개만 표시
                    print(f"  - {session['session_id']}: {session['message_count']}개 메시지")

            # 세션 통계
            stats = await workflow.session_manager.get_session_statistics(org_id, user_id)
            print(f"📈 세션 통계:")
            print(f"  - 활성 세션: {stats.get('active_sessions', 0)}")
            print(f"  - 총 세션: {stats.get('user_total_sessions', 0)}")

        except Exception as e:
            print(f"❌ 세션 정보 조회 실패: {e}")

        # 메모리 검색 테스트
        print(f"\n🔍 메모리 검색 테스트")
        print("="*40)

        try:
            # 장기 메모리 검색
            memories = await workflow.memory_manager.search_user_memories(
                org_id, user_id, "머신러닝", limit=3
            )

            print(f"🧠 관련 메모리 {len(memories)}개 발견:")
            for i, memory in enumerate(memories, 1):
                print(f"  {i}. 관련도: {memory['relevance_score']:.3f}")
                print(f"     내용: {memory['summary'][:100]}...")
                print(f"     시간: {memory['timestamp']}")

        except Exception as e:
            print(f"❌ 메모리 검색 실패: {e}")

        print(f"\n✅ 모든 테스트 완료")

        # 리소스 정리
        await workflow.close()

    except Exception as e:
        print(f"❌ 워크플로우 테스트 실패: {e}")
        import traceback
        traceback.print_exc()


async def test_session_management():
    """세션 관리 기능 테스트"""
    print("\n🗂️  세션 관리 기능 테스트")
    print("="*40)

    try:
        workflow = await create_memory_chat_workflow()

        org_id = "test_org"
        user_id = "session_test_user"

        # 여러 세션 생성
        session_ids = []
        for i in range(3):
            session_id = await workflow.session_manager.create_session(
                org_id, user_id, f"test_session_{i}"
            )
            session_ids.append(session_id)
            print(f"📝 세션 {i+1} 생성: {session_id}")

        # 각 세션에서 대화
        for i, session_id in enumerate(session_ids):
            result = await workflow.run(
                question=f"세션 {i+1}에서의 테스트 메시지입니다.",
                org_id=org_id,
                user_id=user_id,
                session_id=session_id
            )
            print(f"💬 세션 {i+1} 대화 완료")

        # 세션 목록 조회
        sessions = await workflow.session_manager.list_user_sessions(org_id, user_id)
        print(f"\n👤 총 {len(sessions)}개 세션:")
        for session in sessions:
            print(f"  - {session['session_id']}: {session['message_count']}개 메시지")

        await workflow.close()

    except Exception as e:
        print(f"❌ 세션 관리 테스트 실패: {e}")


async def main():
    """메인 테스트 함수"""
    try:
        # 기본 메모리 워크플로우 테스트
        await test_memory_chat_workflow()

        # 세션 관리 테스트
        await test_session_management()

    except Exception as e:
        print(f"❌ 전체 테스트 실패: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())