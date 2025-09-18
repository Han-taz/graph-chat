"""워크플로우 테스트 스크립트"""

import asyncio
import sys
import time
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.core.logging import get_logger
from app.workflows.graphs.chat_workflow import create_chat_workflow

logger = get_logger(__name__)


async def test_basic_workflow():
    """기본 워크플로우 테스트"""
    print("\n" + "="*50)
    print("기본 워크플로우 테스트")
    print("="*50)

    # 워크플로우 생성
    workflow = create_chat_workflow(
        enable_parallel_search=False,  # 단일 검색 모드
        max_search_results=3
    )

    # 테스트 질문들
    test_questions = [
        "파이썬이란 무엇인가요?",
        "오늘 날씨 어때?",
        "LangGraph의 장점은 무엇인가요?",
    ]

    for question in test_questions:
        print(f"\n질문: {question}")
        print("-" * 30)

        try:
            result = await workflow.run(question)

            if result["success"]:
                print(f"의도: {result.get('intent', 'N/A')}")
                print(f"신뢰도: {result.get('confidence', 0):.2f}")
                print(f"실행 경로: {' -> '.join(result.get('execution_path', []))}")
                print(f"\n응답: {result['response'][:200]}...")  # 처음 200자만
            else:
                print(f"오류: {result.get('error', 'Unknown error')}")

        except Exception as e:
            print(f"실행 오류: {e}")


async def test_parallel_workflow():
    """병렬 검색 워크플로우 테스트"""
    print("\n" + "="*50)
    print("병렬 검색 워크플로우 테스트")
    print("="*50)

    # 병렬 검색 활성화
    workflow = create_chat_workflow(
        enable_parallel_search=True,
        max_search_results=5
    )

    question = "인공지능의 최신 동향은?"
    print(f"\n질문: {question}")
    print("-" * 30)

    try:
        result = await workflow.run(
            question,
            config={"max_concurrency": 3}  # 동시 실행 제한
        )

        if result["success"]:
            print(f"의도: {result.get('intent', 'N/A')}")
            print(f"신뢰도: {result.get('confidence', 0):.2f}")
            print(f"실행 경로: {' -> '.join(result.get('execution_path', []))}")
            print(f"병렬 검색: {result['metadata'].get('parallel_search', False)}")
            print(f"검색 수행: {result['metadata'].get('search_performed', False)}")
            print(f"\n응답: {result['response'][:300]}...")

    except Exception as e:
        print(f"실행 오류: {e}")


async def test_streaming_workflow():
    """스트리밍 워크플로우 테스트"""
    print("\n" + "="*50)
    print("스트리밍 워크플로우 테스트")
    print("="*50)

    workflow = create_chat_workflow()
    question = "Python과 JavaScript의 차이점은?"

    print(f"\n질문: {question}")
    print("-" * 30)
    print("스트리밍 이벤트:")

    try:
        async for event in workflow.stream(question):
            node = event.get("node", "unknown")
            if node != "error":
                print(f"  [{node}] 실행 완료")
                if node == "generate_response":
                    output = event.get("output", {})
                    response = output.get("response", "")
                    if response:
                        print(f"  응답 생성됨: {response[:100]}...")
            else:
                print(f"  오류 발생: {event.get('error')}")

    except Exception as e:
        print(f"스트리밍 오류: {e}")


async def test_token_streaming_latency():
    """토큰 스트리밍 지연 시간 측정"""
    print("\n" + "="*50)
    print("토큰 스트리밍 지연 시간 측정")
    print("="*50)

    # GeneralAssistantNode를 직접 사용하여 스트리밍 테스트
    from app.workflows.nodes.general import GeneralAssistantNode

    node = GeneralAssistantNode(stream=True)

    test_questions = [
        "안녕하세요",
        "파이썬의 장점은 무엇인가요?",
        "오늘 날씨가 어떤가요?",
    ]

    for question in test_questions:
        print(f"\n질문: {question}")
        print("-" * 30)

        # 시작 시간 기록
        start_time = time.perf_counter()
        first_token_time = None
        token_count = 0
        full_response = ""

        try:
            # 스트리밍 응답 생성
            messages = [
                {"role": "user", "content": question}
            ]

            # LLM 클라이언트 직접 사용
            from app.workflows.clients import get_llm_client
            llm_client = get_llm_client()

            print(f"스트리밍 시작...")

            async for chunk in llm_client.stream(
                messages=messages,
                temperature=0.7,
                max_tokens=500
            ):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                    time_to_first_token = first_token_time - start_time
                    print(f"⏱️  첫 토큰까지 시간: {time_to_first_token:.3f}초")

                token_count += 1
                full_response += chunk

                # 처음 몇 개 토큰만 출력
                if token_count <= 5:
                    print(f"   토큰 {token_count}: '{chunk}'")

            # 전체 시간 계산
            total_time = time.perf_counter() - start_time

            print(f"\n📊 스트리밍 통계:")
            print(f"   - 첫 토큰까지: {time_to_first_token:.3f}초")
            print(f"   - 전체 시간: {total_time:.3f}초")
            print(f"   - 총 토큰 수: {token_count}")
            print(f"   - 평균 토큰/초: {token_count / total_time:.1f}")
            print(f"   - 응답 길이: {len(full_response)}자")

        except Exception as e:
            print(f"스트리밍 오류: {e}")


async def test_workflow_latency():
    """워크플로우 전체 지연 시간 측정"""
    print("\n" + "="*50)
    print("워크플로우 전체 지연 시간 측정")
    print("="*50)

    workflow = create_chat_workflow()

    test_cases = [
        ("파이썬이란 무엇인가요?", False),  # 검색 없음
        ("오늘 날씨 어때?", True),  # 검색 있음
    ]

    for question, has_search in test_cases:
        print(f"\n질문: {question}")
        print(f"검색 예상: {has_search}")
        print("-" * 30)

        # 스트리밍 이벤트별 시간 측정
        start_time = time.perf_counter()
        event_times = {}

        try:
            async for event in workflow.stream(question):
                current_time = time.perf_counter() - start_time
                node = event.get("node", "unknown")

                if node not in event_times:
                    event_times[node] = current_time
                    print(f"  [{node:20}] {current_time:.3f}초")

            # 전체 시간
            total_time = time.perf_counter() - start_time

            print(f"\n📊 워크플로우 통계:")
            print(f"   - 전체 시간: {total_time:.3f}초")

            # 단계별 시간 계산
            if len(event_times) > 1:
                nodes = list(event_times.keys())
                for i in range(len(nodes) - 1):
                    duration = event_times[nodes[i+1]] - event_times[nodes[i]]
                    print(f"   - {nodes[i]} → {nodes[i+1]}: {duration:.3f}초")

        except Exception as e:
            print(f"워크플로우 오류: {e}")


async def main():
    """메인 테스트 함수"""
    print("\n🚀 LangGraph 워크플로우 테스트 시작\n")

    # 기본 테스트
    await test_basic_workflow()

    # 병렬 검색 테스트
    await test_parallel_workflow()

    # 스트리밍 테스트
    await test_streaming_workflow()

    # 토큰 스트리밍 지연 시간 측정
    await test_token_streaming_latency()

    # 워크플로우 전체 지연 시간 측정
    await test_workflow_latency()

    print("\n✅ 테스트 완료\n")


if __name__ == "__main__":
    # 이벤트 루프 실행
    asyncio.run(main())