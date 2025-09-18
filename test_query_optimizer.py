"""쿼리 최적화 테스트 스크립트"""

import asyncio
import sys
from datetime import datetime
from pathlib import Path

# 프로젝트 경로 추가
sys.path.append(str(Path(__file__).parent))

from app.workflows.nodes.query_optimizer import (
    QueryOptimizer,
    TimeResolver,
    LocationResolver,
    AbbreviationExpander,
)


def test_time_resolver():
    """시간 표현 해결 테스트"""
    print("\n" + "="*50)
    print("시간 표현 해결 테스트")
    print("="*50)

    resolver = TimeResolver(reference_date=datetime(2024, 12, 14))

    test_cases = [
        "오늘 서울 날씨",
        "어제 주식 시장",
        "이번주 일정",
        "지난달 매출",
        "올해 경제 전망",
    ]

    for test in test_cases:
        result = resolver.resolve_temporal_expression(test)
        print(f"원본: {test}")
        print(f"변환: {result}")
        print("-" * 30)


def test_location_resolver():
    """위치 정보 추가 테스트"""
    print("\n" + "="*50)
    print("위치 정보 추가 테스트")
    print("="*50)

    resolver = LocationResolver()

    test_cases = [
        ("날씨 어때?", None),
        ("날씨 어때?", "부산"),
        ("맛집 추천", "강남"),
        ("근처 병원", "서초구"),
    ]

    for query, location in test_cases:
        result = resolver.add_location_context(query, location)
        print(f"원본: {query}")
        print(f"위치: {location or '기본값'}")
        print(f"결과: {result}")
        print("-" * 30)


def test_abbreviation_expander():
    """축약어 확장 테스트"""
    print("\n" + "="*50)
    print("축약어 확장 테스트")
    print("="*50)

    expander = AbbreviationExpander()

    test_cases = [
        "삼전 주가",
        "하닉 실적",
        "카뱅 금리",
        "코스피 지수",
    ]

    for test in test_cases:
        result = expander.expand_abbreviations(test)
        print(f"원본: {test}")
        print(f"확장: {result}")
        print("-" * 30)


async def test_full_optimizer():
    """전체 최적화 테스트"""
    print("\n" + "="*50)
    print("전체 쿼리 최적화 테스트")
    print("="*50)

    optimizer = QueryOptimizer()

    test_cases = [
        {
            "query": "오늘 날씨 어때?",
            "intent": "web_search",
            "location": "서울",
        },
        {
            "query": "어제 삼전 주가",
            "intent": "web_search",
            "location": None,
        },
        {
            "query": "이번주 코스피 전망",
            "intent": "current_events",
            "location": None,
        },
        {
            "query": "근처 맛집 추천",
            "intent": "web_search",
            "location": "강남역",
        },
        {
            "query": "지난달 실업률",
            "intent": "current_events",
            "location": None,
        },
    ]

    for case in test_cases:
        optimized = await optimizer.optimize(
            query=case["query"],
            intent=case["intent"],
            user_location=case["location"],
            timestamp=datetime(2024, 12, 14),
        )

        variants = optimizer.generate_search_variants(optimized)

        print(f"원본 쿼리: {case['query']}")
        print(f"의도: {case['intent']}")
        print(f"위치: {case['location'] or '없음'}")
        print(f"최적화: {optimized}")
        print(f"변형:")
        for i, variant in enumerate(variants, 1):
            print(f"  {i}. {variant}")
        print("-" * 50)


async def test_workflow_integration():
    """워크플로우 통합 테스트"""
    print("\n" + "="*50)
    print("워크플로우 통합 테스트")
    print("="*50)

    from app.workflows.graphs.chat_workflow import create_chat_workflow

    workflow = create_chat_workflow()

    test_queries = [
        "오늘 날씨 어때?",
        "어제 삼전 주가",
        "근처 맛집 추천해줘",
    ]

    for query in test_queries:
        print(f"\n질문: {query}")
        print("-" * 30)

        try:
            result = await workflow.run(
                question=query,
                user_id="test_user",
                session_id="test_session",
            )

            if result["success"]:
                print(f"의도: {result.get('intent', 'N/A')}")
                # 최적화된 쿼리 확인
                metadata = result.get("metadata", {})
                print(f"검색 수행: {metadata.get('search_performed', False)}")

                # 실행 경로에서 prepare_search 확인
                if "prepare_search" in result.get("execution_path", []):
                    print("✓ 쿼리 최적화 실행됨")

        except Exception as e:
            print(f"오류: {e}")


async def main():
    """메인 테스트 함수"""
    print("\n🚀 쿼리 최적화 테스트 시작\n")

    # 개별 컴포넌트 테스트
    test_time_resolver()
    test_location_resolver()
    test_abbreviation_expander()

    # 통합 테스트
    await test_full_optimizer()
    await test_workflow_integration()

    print("\n✅ 테스트 완료\n")


if __name__ == "__main__":
    asyncio.run(main())