"""Serper API 클라이언트"""

import json
from typing import Any, Dict, List, Optional

import aiohttp

from app.core.config import get_settings
from app.core.logging import get_logger
from app.integrations.serper.models import SearchResult

logger = get_logger(__name__)
settings = get_settings()


class SerperClient:
    """Serper API 비동기 클라이언트"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://google.serper.dev",
        timeout: int = 30,
    ):
        """
        Serper 클라이언트 초기화

        Args:
            api_key: Serper API 키 (None이면 환경변수에서 로드)
            base_url: Serper API 기본 URL
            timeout: API 요청 타임아웃 (초)
        """
        self.api_key = api_key or settings.SERPER_API_KEY
        if not self.api_key:
            logger.warning("Serper API key not found in settings")

        self.base_url = base_url
        self.timeout = aiohttp.ClientTimeout(total=timeout)

    async def _make_request(
        self,
        endpoint: str,
        payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        API 요청 수행

        Args:
            endpoint: API 엔드포인트
            payload: 요청 페이로드

        Returns:
            API 응답

        Raises:
            ValueError: API 키가 없는 경우
            aiohttp.ClientError: HTTP 요청 실패
        """
        if not self.api_key:
            raise ValueError("Serper API key is not configured")

        url = f"{self.base_url}/{endpoint}"
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }

        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.post(
                url,
                headers=headers,
                data=json.dumps(payload)
            ) as response:
                response.raise_for_status()
                return await response.json()

    async def search(
        self,
        query: str,
        lang: str = "ko",
        country: str = "kr",
        num: int = 10,
    ) -> Dict[str, Any]:
        """
        일반 웹 검색

        Args:
            query: 검색 쿼리
            lang: 검색 언어 (기본: ko)
            country: 검색 국가 (기본: kr)
            num: 반환할 결과 수 (기본: 10)

        Returns:
            검색 결과
        """
        payload = {
            "q": query,
            "gl": country,
            "hl": lang,
            "num": num,
        }

        try:
            data = await self._make_request("search", payload)
            return {
                "success": True,
                "data": data,
                "results": self._parse_organic_results(data),
            }
        except Exception as e:
            logger.error(f"검색 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
            }

    async def search_news(
        self,
        query: str,
        lang: str = "ko",
        country: str = "kr",
        num: int = 10,
    ) -> Dict[str, Any]:
        """
        뉴스 검색

        Args:
            query: 검색 쿼리
            lang: 검색 언어
            country: 검색 국가
            num: 반환할 결과 수

        Returns:
            뉴스 검색 결과
        """
        payload = {
            "q": query,
            "gl": country,
            "hl": lang,
            "num": num,
        }

        try:
            data = await self._make_request("news", payload)
            return {
                "success": True,
                "data": data,
                "results": self._parse_news_results(data),
            }
        except Exception as e:
            logger.error(f"뉴스 검색 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
            }

    async def search_images(
        self,
        query: str,
        lang: str = "ko",
        country: str = "kr",
        num: int = 10,
    ) -> Dict[str, Any]:
        """
        이미지 검색

        Args:
            query: 검색 쿼리
            lang: 검색 언어
            country: 검색 국가
            num: 반환할 결과 수

        Returns:
            이미지 검색 결과
        """
        payload = {
            "q": query,
            "gl": country,
            "hl": lang,
            "num": num,
        }

        try:
            data = await self._make_request("images", payload)
            return {
                "success": True,
                "data": data,
                "results": self._parse_image_results(data),
            }
        except Exception as e:
            logger.error(f"이미지 검색 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
            }

    def _parse_organic_results(self, data: Dict[str, Any]) -> List[SearchResult]:
        """일반 검색 결과 파싱"""
        results = []
        organic = data.get("organic", [])

        for idx, item in enumerate(organic):
            try:
                result = SearchResult(
                    title=item.get("title", ""),
                    link=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    position=idx + 1,
                    date=item.get("date"),
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"결과 파싱 실패: {e}")
                continue

        return results

    def _parse_news_results(self, data: Dict[str, Any]) -> List[SearchResult]:
        """뉴스 검색 결과 파싱"""
        results = []
        news = data.get("news", [])

        for idx, item in enumerate(news):
            try:
                result = SearchResult(
                    title=item.get("title", ""),
                    link=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    position=idx + 1,
                    date=item.get("date"),
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"뉴스 결과 파싱 실패: {e}")
                continue

        return results

    def _parse_image_results(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """이미지 검색 결과 파싱"""
        images = data.get("images", [])
        results = []

        for idx, item in enumerate(images):
            results.append({
                "title": item.get("title", ""),
                "imageUrl": item.get("imageUrl", ""),
                "link": item.get("link", ""),
                "thumbnailUrl": item.get("thumbnailUrl", ""),
                "position": idx + 1,
            })

        return results