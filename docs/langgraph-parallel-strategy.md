# LangGraph 병렬 처리 전략

## 📋 개요

LangGraph의 병렬 처리 기능을 활용하여 웹 검색 파이프라인의 응답 속도를 개선하는 전략 문서입니다.

### 문제점
현재 선형적인 파이프라인 구조:
1. 의도 분류 (0.5초)
2. 웹 검색 API 호출 (1초)
3. 추가 정보 필요성 검증 (0.3초)
4. 필요시 웹 스크래핑 (2초)

**총 소요 시간: ~3.8초**

### 해결책
LangGraph의 병렬 처리를 통해 **53.9% 응답 시간 단축** 가능 (실제 사례: 4.97초 → 2.29초)

## 🚀 핵심 개념

### 1. Super-steps
- Google의 Pregel 시스템에서 영감을 받은 개념
- 병렬로 실행되는 노드들은 동일한 super-step에 속함
- 전체 super-step은 트랜잭션으로 처리 (하나라도 실패하면 전체 롤백)

### 2. Fan-out/Fan-in 패턴
```python
# Fan-out: 하나의 노드에서 여러 노드로 분기
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")  # 병렬 실행!
builder.add_edge(START, "node_c")

# Fan-in: 여러 노드가 하나로 수렴
builder.add_edge("node_a", "final_node")
builder.add_edge("node_b", "final_node")
builder.add_edge("node_c", "final_node")
```

### 3. State Reducers
```python
from typing import Annotated
import operator

class State(TypedDict):
    # operator.add를 사용하여 병렬 결과를 자동으로 병합
    search_results: Annotated[list, operator.add]
    contexts: Annotated[list, operator.add]
```

## 💡 구현 전략

### 1. 병렬 웹 검색 워크플로우 아키텍처

```python
from langgraph.graph import StateGraph, START, END
from typing import Annotated, TypedDict
import operator

class SearchState(TypedDict):
    question: str
    intent: str
    search_results: Annotated[list, operator.add]  # 병렬 결과 병합
    enriched_content: Annotated[list, operator.add]
    final_response: str
    confidence: float

def create_parallel_search_workflow():
    builder = StateGraph(SearchState)

    # 병렬 브랜치 1: 의도 분류와 기본 검색 동시 실행
    builder.add_edge(START, "intent_classification")
    builder.add_edge(START, "initial_search")

    # 병렬 브랜치 2: 다양한 검색 소스 동시 조회
    builder.add_node("parallel_search", ParallelSearchNode())
    builder.add_edge("initial_search", "parallel_search")

    # 조건부 스크래핑 (필요시에만)
    builder.add_conditional_edges(
        "merge_results",
        check_if_scraping_needed,
        {
            "sufficient": "generate_response",
            "needs_more": "web_scraping"
        }
    )

    return builder.compile()
```

### 2. 즉시 응답 스트리밍

```python
import asyncio
from typing import AsyncGenerator

async def streaming_search_workflow(query: str) -> AsyncGenerator:
    """점진적으로 결과를 스트리밍하여 체감 속도 개선"""

    # 단계 1: 즉시 기본 검색 시작
    initial_task = asyncio.create_task(serper_search(query))

    # 단계 2: 병렬로 의도 분류 및 관련 쿼리 생성
    intent_task = asyncio.create_task(classify_intent(query))
    related_queries_task = asyncio.create_task(generate_related_queries(query))

    # 단계 3: 첫 결과가 도착하면 즉시 스트리밍 시작
    initial_results = await initial_task
    yield {
        "type": "initial_response",
        "data": format_quick_answer(initial_results),
        "confidence": 0.6
    }

    # 단계 4: 추가 결과를 점진적으로 전송
    intent = await intent_task
    related = await related_queries_task

    if needs_more_context(initial_results, intent):
        # 병렬로 추가 정보 수집
        enriched_tasks = [
            asyncio.create_task(search_news(query)),
            asyncio.create_task(search_related(q)) for q in related[:3]
        ]

        for completed in asyncio.as_completed(enriched_tasks):
            result = await completed
            yield {
                "type": "enriched_response",
                "data": result,
                "confidence": calculate_confidence(result)
            }
```

### 3. 병렬 검색 노드 구현

```python
class ParallelSearchNode:
    """여러 검색 소스를 병렬로 조회하는 노드"""

    def __init__(self, max_concurrency: int = 3):
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.serper_client = SerperClient()

    async def __call__(self, state: SearchState) -> dict:
        """Super-step에서 병렬 실행"""
        question = state["question"]

        # 병렬 검색 작업들
        search_tasks = [
            self._rate_limited_search(question, "search"),
            self._rate_limited_search(question, "news"),
            self._get_knowledge_graph(question),
            self._get_related_searches(question)
        ]

        # gather with return_exceptions=True로 일부 실패 허용
        results = await asyncio.gather(*search_tasks, return_exceptions=True)

        # 성공한 결과만 필터링
        valid_results = []
        for r in results:
            if not isinstance(r, Exception):
                valid_results.extend(r if isinstance(r, list) else [r])
            else:
                logger.warning(f"Search task failed: {r}")

        return {"search_results": valid_results}

    async def _rate_limited_search(self, query: str, search_type: str):
        """API 제한을 고려한 검색"""
        async with self.semaphore:
            return await self.serper_client.search(
                query=query,
                search_type=search_type
            )
```

### 4. 동적 라우팅 구현

```python
def check_if_scraping_needed(state: SearchState) -> str:
    """컨텍스트 품질에 따라 동적으로 라우팅"""

    # 수집된 컨텐츠 길이 계산
    total_content_length = sum(
        len(r.get("snippet", ""))
        for r in state.get("search_results", [])
    )

    # 의도별 필요 컨텍스트 길이
    required_lengths = {
        "factual_question": 500,
        "general_inquiry": 800,
        "technical_question": 1200,
        "research_query": 1500
    }

    intent = state.get("intent", "general_inquiry")
    required = required_lengths.get(intent, 800)

    if total_content_length >= required:
        return "sufficient"
    elif state.get("confidence", 0) < 0.5:
        return "needs_more"
    else:
        return "sufficient"  # 낮은 신뢰도라도 충분한 경우

def smart_routing_with_fallback(state: SearchState) -> list[str]:
    """여러 경로를 동시에 탐색"""
    routes = []

    # 기본 응답 생성은 항상 실행
    routes.append("generate_initial_response")

    # 조건에 따라 추가 경로 활성화
    if state.get("intent") == "factual_question":
        routes.append("fetch_wikipedia")
        routes.append("fetch_knowledge_graph")

    if len(state.get("search_results", [])) < 3:
        routes.append("expand_search")

    return routes
```

### 5. Map-Reduce 패턴

```python
from langgraph.prebuilt import create_react_agent
from langgraph.graph import END

async def map_reduce_search(queries: list[str]) -> dict:
    """여러 쿼리를 병렬로 실행하고 결과 병합"""

    # Map phase: 각 쿼리를 병렬로 실행
    search_graphs = []
    for query in queries:
        subgraph = create_search_subgraph(query)
        search_graphs.append(subgraph)

    # 병렬 실행
    results = await asyncio.gather(*[
        graph.ainvoke({"query": q})
        for graph, q in zip(search_graphs, queries)
    ])

    # Reduce phase: 결과 병합 및 중복 제거
    merged_results = []
    seen_urls = set()

    for result_set in results:
        for item in result_set.get("results", []):
            if item["url"] not in seen_urls:
                merged_results.append(item)
                seen_urls.add(item["url"])

    # 관련성 순으로 정렬
    merged_results.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

    return {
        "merged_results": merged_results[:10],  # 상위 10개만
        "total_found": len(merged_results),
        "queries_executed": len(queries)
    }
```

## 🔧 성능 최적화 팁

### 1. 캐싱 레이어

```python
from functools import lru_cache
import hashlib
import redis
import json

class CachedSearchNode:
    def __init__(self):
        self.redis_client = redis.Redis(decode_responses=True)
        self.cache_ttl = 3600  # 1시간

    async def search_with_cache(self, query: str) -> dict:
        # 쿼리 해시 생성
        cache_key = f"search:{hashlib.md5(query.encode()).hexdigest()}"

        # 캐시 확인
        cached = self.redis_client.get(cache_key)
        if cached:
            return json.loads(cached)

        # 캐시 미스 시 실제 검색
        result = await self.serper_client.search(query)

        # 결과 캐싱
        self.redis_client.setex(
            cache_key,
            self.cache_ttl,
            json.dumps(result)
        )

        return result
```

### 2. 점진적 로딩

```python
class ProgressiveLoadingNode:
    """결과를 점진적으로 로드하여 초기 응답 속도 개선"""

    async def __call__(self, state: SearchState):
        query = state["question"]

        # Phase 1: 빠른 응답 (상위 3개만)
        quick_results = await self.serper_client.search(
            query=query,
            num=3
        )

        # 즉시 반환
        yield {"quick_results": quick_results, "phase": "initial"}

        # Phase 2: 백그라운드에서 추가 결과 수집
        if state.get("needs_more_context"):
            additional_results = await asyncio.gather(
                self.serper_client.search(query, num=10, offset=3),
                self.fetch_related_content(quick_results),
                return_exceptions=True
            )

            yield {"additional_results": additional_results, "phase": "enriched"}
```

### 3. 에러 처리 및 폴백

```python
class ResilientSearchNode:
    """에러에 강건한 검색 노드"""

    async def __call__(self, state: SearchState):
        primary_results = None
        fallback_results = []

        try:
            # 주 검색 시도
            primary_results = await asyncio.wait_for(
                self.primary_search(state["question"]),
                timeout=2.0  # 2초 타임아웃
            )
        except asyncio.TimeoutError:
            logger.warning("Primary search timed out")
        except Exception as e:
            logger.error(f"Primary search failed: {e}")

        # 폴백 검색 (병렬)
        if not primary_results:
            fallback_tasks = [
                self.cached_search(state["question"]),
                self.simplified_search(state["question"]),
                self.local_knowledge_search(state["question"])
            ]

            fallback_results = await asyncio.gather(
                *fallback_tasks,
                return_exceptions=True
            )

            # 성공한 것만 사용
            fallback_results = [
                r for r in fallback_results
                if not isinstance(r, Exception)
            ]

        return {
            "search_results": primary_results or fallback_results,
            "used_fallback": primary_results is None
        }
```

## 📊 예상 성능 개선

### 기존 선형 파이프라인
```
의도 분류 (0.5초)
    → 웹 검색 (1.0초)
    → 평가 (0.3초)
    → 스크래핑 (2.0초)
= 총 3.8초
```

### 병렬 처리 적용 후
```
[병렬 실행]
├─ 의도 분류 (0.5초)
├─ 웹 검색 (1.0초)
│   ├─ 일반 검색
│   ├─ 뉴스 검색     } 병렬 (1.0초)
│   └─ 지식 그래프
└─ 조건부 스크래핑 (0.5초, 필요시만)

= 총 1.5~2.0초 (50-60% 단축)
```

### 추가 최적화 가능 영역

1. **스트리밍 응답**: 첫 결과를 0.5초 내에 제공
2. **캐싱 적중**: 자주 검색되는 쿼리는 0.1초 내 응답
3. **예측 프리페칭**: 사용자가 입력 중일 때 미리 검색 시작

## 🎯 구현 우선순위

1. **Phase 1** (즉시 구현 가능)
   - 의도 분류와 초기 검색 병렬화
   - 기본적인 캐싱 레이어 추가

2. **Phase 2** (중기 목표)
   - Map-Reduce 패턴으로 다중 쿼리 검색
   - 스트리밍 응답 구현

3. **Phase 3** (장기 목표)
   - 예측 프리페칭
   - 머신러닝 기반 쿼리 최적화

## 📚 참고 자료

- [LangGraph 공식 문서 - Branching](https://langchain-ai.github.io/langgraph/how-tos/branching/)
- [Google Pregel Paper](https://dl.acm.org/doi/10.1145/1807167.1807184)
- [LangGraph Parallel Execution Examples](https://github.com/langchain-ai/langgraph/discussions/2212)