"""웹 검색 노드 - Serper API 사용"""

from typing import Any, Dict, List, Optional

from app.core.logging import get_logger
from app.integrations.serper import SearchResult, SerperClient

logger = get_logger(__name__)


class WebSearchNode:
    """Serper API를 사용한 웹 검색 노드"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_results: int = 10,
    ):
        """
        웹 검색 노드 초기화

        Args:
            api_key: Serper API 키 (None이면 환경변수에서 로드)
            max_results: 최대 검색 결과 수
        """
        self.client = SerperClient(api_key=api_key)
        self.max_results = max_results

    async def search(
        self,
        query: str,
        lang: str = "ko",
        country: str = "kr",
        num_results: Optional[int] = None,
        search_type: str = "search",
    ) -> Dict[str, Any]:
        """
        웹 검색 수행

        Args:
            query: 검색 쿼리
            lang: 검색 언어 (기본: ko)
            country: 검색 국가 (기본: kr)
            num_results: 반환할 결과 수
            search_type: 검색 타입 (search, news, images 등)

        Returns:
            검색 결과 딕셔너리
        """
        num = num_results or self.max_results

        try:
            # 검색 타입에 따라 적절한 메서드 호출
            if search_type == "news":
                result = await self.client.search_news(query, lang, country, num)
            elif search_type == "images":
                result = await self.client.search_images(query, lang, country, num)
            else:
                result = await self.client.search(query, lang, country, num)

            if result["success"]:
                return {
                    "success": True,
                    "query": query,
                    "results": result["results"][:self.max_results],
                    "metadata": {
                        "total_results": len(result["results"]),
                        "search_type": search_type,
                        "language": lang,
                        "country": country,
                    },
                    "raw_response": result.get("data"),
                }
            else:
                return result

        except Exception as e:
            logger.error(f"웹 검색 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": []
            }

    async def search_news(
        self,
        query: str,
        lang: str = "ko",
        country: str = "kr",
        num_results: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        뉴스 검색

        Args:
            query: 검색 쿼리
            lang: 검색 언어
            country: 검색 국가
            num_results: 반환할 결과 수

        Returns:
            뉴스 검색 결과
        """
        return await self.search(
            query=query,
            lang=lang,
            country=country,
            num_results=num_results,
            search_type="news",
        )

    async def search_images(
        self,
        query: str,
        lang: str = "ko",
        country: str = "kr",
        num_results: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        이미지 검색

        Args:
            query: 검색 쿼리
            lang: 검색 언어
            country: 검색 국가
            num_results: 반환할 결과 수

        Returns:
            이미지 검색 결과
        """
        return await self.search(
            query=query,
            lang=lang,
            country=country,
            num_results=num_results,
            search_type="images",
        )

    def format_results_for_llm(self, results: List[SearchResult]) -> str:
        """
        LLM이 사용하기 쉽도록 검색 결과 포맷팅

        Args:
            results: 검색 결과 리스트

        Returns:
            포맷팅된 텍스트
        """
        if not results:
            return "검색 결과가 없습니다."

        formatted = []
        for result in results:
            # SearchResult가 dict인 경우와 object인 경우 모두 처리
            if isinstance(result, dict):
                formatted.append(
                    f"[{result.get('position', '')}] {result.get('title', '')}\n"
                    f"   URL: {result.get('link', '')}\n"
                    f"   요약: {result.get('snippet', '')}"
                )
                if result.get('date'):
                    formatted.append(f"   날짜: {result['date']}")
            else:
                formatted.append(
                    f"[{result.position}] {result.title}\n"
                    f"   URL: {result.link}\n"
                    f"   요약: {result.snippet}"
                )
                if result.date:
                    formatted.append(f"   날짜: {result.date}")
            formatted.append("")  # 빈 줄 추가

        return "\n".join(formatted)

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        LangGraph 노드 처리 함수

        Args:
            state: 워크플로우 상태

        Returns:
            업데이트된 상태
        """
        query = state.get("search_query") or state.get("question", "")
        search_type = state.get("search_type", "search")

        if not query:
            logger.error("검색 쿼리가 없습니다")
            state["search_results"] = {
                "success": False,
                "error": "No search query provided",
            }
            return state

        # 검색 수행
        if search_type == "news":
            results = await self.search_news(query)
        elif search_type == "images":
            results = await self.search_images(query)
        else:
            results = await self.search(query)

        # 상태 업데이트
        state["search_results"] = results
        state["last_node"] = "web_search"

        # LLM을 위한 포맷팅된 결과 추가
        if results["success"] and results["results"]:
            formatted = self.format_results_for_llm(results["results"])
            state["search_context"] = formatted

        return state


# 편의 함수
async def web_search(
    query: str,
    api_key: Optional[str] = None,
    search_type: str = "search",
    num_results: int = 5,
) -> Dict[str, Any]:
    """
    웹 검색 수행 (간편 함수)

    Args:
        query: 검색 쿼리
        api_key: Serper API 키
        search_type: 검색 타입
        num_results: 결과 수

    Returns:
        검색 결과
    """
    node = WebSearchNode(api_key=api_key)
    return await node.search(
        query=query,
        num_results=num_results,
        search_type=search_type,
    )