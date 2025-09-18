"""검색 쿼리 최적화 모듈"""

import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from app.core.logging import get_logger

logger = get_logger(__name__)


class TimeResolver:
    """시간 관련 표현을 구체적인 날짜로 변환"""

    TEMPORAL_PATTERNS = {
        "오늘": 0,
        "어제": -1,
        "그제": -2,
        "내일": 1,
        "모레": 2,
        "이번주": "this_week",
        "저번주": "last_week",
        "지난주": "last_week",
        "이번달": "this_month",
        "저번달": "last_month",
        "지난달": "last_month",
        "올해": "this_year",
        "작년": "last_year",
        "내년": "next_year",
    }

    def __init__(self, reference_date: Optional[datetime] = None):
        """
        시간 해결자 초기화

        Args:
            reference_date: 기준 날짜 (None이면 현재 시간)
        """
        self.reference_date = reference_date or datetime.now()

    def resolve_temporal_expression(self, text: str) -> str:
        """
        시간 표현을 구체적인 날짜로 변환

        Args:
            text: 변환할 텍스트

        Returns:
            시간 표현이 변환된 텍스트
        """
        result = text

        for temporal_word, offset in self.TEMPORAL_PATTERNS.items():
            if temporal_word in text:
                replacement = self._get_date_string(offset)
                result = result.replace(temporal_word, replacement)

        return result

    def _get_date_string(self, offset) -> str:
        """오프셋에 따른 날짜 문자열 생성"""
        if isinstance(offset, int):
            # 일 단위 오프셋
            target_date = self.reference_date + timedelta(days=offset)
            return target_date.strftime("%Y-%m-%d")

        elif offset == "this_week":
            # 이번 주
            week_start = self.reference_date - timedelta(days=self.reference_date.weekday())
            week_end = week_start + timedelta(days=6)
            return f"{week_start.strftime('%Y-%m-%d')}~{week_end.strftime('%Y-%m-%d')}"

        elif offset == "last_week":
            # 지난 주
            week_start = self.reference_date - timedelta(days=self.reference_date.weekday() + 7)
            week_end = week_start + timedelta(days=6)
            return f"{week_start.strftime('%Y-%m-%d')}~{week_end.strftime('%Y-%m-%d')}"

        elif offset == "this_month":
            return self.reference_date.strftime("%Y년 %m월")

        elif offset == "last_month":
            last_month = self.reference_date.replace(day=1) - timedelta(days=1)
            return last_month.strftime("%Y년 %m월")

        elif offset == "this_year":
            return self.reference_date.strftime("%Y년")

        elif offset == "last_year":
            return str(self.reference_date.year - 1) + "년"

        elif offset == "next_year":
            return str(self.reference_date.year + 1) + "년"

        return ""


class LocationResolver:
    """위치 정보 해결 및 추가"""

    DEFAULT_LOCATIONS = {
        "날씨": "서울",
        "교통": "서울",
        "맛집": "강남",
        "병원": "서울",
    }

    def add_location_context(self, query: str, user_location: Optional[str] = None) -> str:
        """
        쿼리에 위치 정보 추가

        Args:
            query: 원본 쿼리
            user_location: 사용자 위치

        Returns:
            위치 정보가 추가된 쿼리
        """
        # 이미 위치 정보가 있는지 확인
        korean_cities = [
            "서울", "부산", "대구", "인천", "광주", "대전", "울산",
            "세종", "경기", "강원", "충북", "충남", "전북", "전남",
            "경북", "경남", "제주"
        ]

        has_location = any(city in query for city in korean_cities)

        if not has_location:
            # 키워드별 기본 위치 추가
            for keyword, default_loc in self.DEFAULT_LOCATIONS.items():
                if keyword in query:
                    location = user_location or default_loc
                    # "날씨" -> "서울 날씨"
                    query = query.replace(keyword, f"{location} {keyword}")
                    break
            else:
                # 일반적인 경우
                if user_location and any(kw in query for kw in ["어디", "근처", "주변"]):
                    query = f"{user_location} {query}"

        return query


class AbbreviationExpander:
    """축약어 및 별칭 확장"""

    ABBREVIATIONS = {
        "삼전": "삼성전자",
        "하닉": "하이닉스",
        "엘지": "LG전자",
        "현차": "현대자동차",
        "카뱅": "카카오뱅크",
        "네카라쿠배": "네이버 카카오 라인 쿠팡 배달의민족",
        "코스피": "KOSPI",
        "코스닥": "KOSDAQ",
        "나스닥": "NASDAQ",
        "S&P": "S&P 500",
    }

    def expand_abbreviations(self, query: str) -> str:
        """
        축약어를 전체 이름으로 확장

        Args:
            query: 원본 쿼리

        Returns:
            축약어가 확장된 쿼리
        """
        result = query

        for abbr, full in self.ABBREVIATIONS.items():
            if abbr in result:
                result = result.replace(abbr, full)

        return result


class QueryOptimizer:
    """검색 쿼리 최적화 메인 클래스"""

    def __init__(self):
        """쿼리 최적화기 초기화"""
        self.time_resolver = TimeResolver()
        self.location_resolver = LocationResolver()
        self.abbr_expander = AbbreviationExpander()

    async def optimize(
        self,
        query: str,
        intent: Optional[str] = None,
        context: Optional[List[Dict]] = None,
        user_location: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> str:
        """
        쿼리 최적화 수행

        Args:
            query: 원본 쿼리
            intent: 의도 분류 결과
            context: 대화 컨텍스트
            user_location: 사용자 위치
            timestamp: 기준 시간

        Returns:
            최적화된 쿼리
        """
        optimized = query

        # 1. 시간 표현 해결
        if timestamp:
            self.time_resolver.reference_date = timestamp
        optimized = self.time_resolver.resolve_temporal_expression(optimized)

        # 2. 위치 정보 추가
        optimized = self.location_resolver.add_location_context(optimized, user_location)

        # 3. 축약어 확장
        optimized = self.abbr_expander.expand_abbreviations(optimized)

        # 4. 대명사 해결 (컨텍스트 기반)
        if context:
            optimized = self._resolve_pronouns(optimized, context)

        # 5. 의도별 추가 최적화
        if intent:
            optimized = self._optimize_by_intent(optimized, intent)

        logger.info(f"Query optimized: '{query}' -> '{optimized}'")
        return optimized

    def _resolve_pronouns(self, query: str, context: List[Dict]) -> str:
        """
        대명사 및 지시어 해결

        Args:
            query: 쿼리
            context: 대화 컨텍스트

        Returns:
            대명사가 해결된 쿼리
        """
        pronouns = {
            "그것": None,
            "그거": None,
            "이것": None,
            "이거": None,
            "저것": None,
            "저거": None,
            "거기": None,
            "여기": None,
            "그곳": None,
        }

        # 컨텍스트에서 명사 추출 (간단한 구현)
        # 실제로는 더 정교한 NLP가 필요
        for msg in reversed(context[-3:]):  # 최근 3개 메시지만
            content = msg.get("content", "")
            # 간단한 명사 추출 (향후 개선 필요)
            nouns = re.findall(r'[가-힣]+(?:전자|자동차|은행|마트|병원|학교|회사)', content)
            if nouns:
                for pronoun in pronouns:
                    if pronoun in query:
                        query = query.replace(pronoun, nouns[0])
                        break

        return query

    def _optimize_by_intent(self, query: str, intent: str) -> str:
        """
        의도별 쿼리 최적화

        Args:
            query: 쿼리
            intent: 의도

        Returns:
            의도별로 최적화된 쿼리
        """
        if intent == "web_search":
            # 최신성 추가 - 이미 년도가 포함되어 있지 않은 경우만
            current_year = str(datetime.now().year)
            recent_years = [str(year) for year in range(2020, 2030)]  # 2020-2029 범위

            # 이미 년도가 있는지 확인
            has_year = any(year in query for year in recent_years)

            # 년도가 없고 최신 정보가 필요한 경우만 현재 년도 추가
            if not has_year and any(keyword in query for keyword in ["뉴스", "현황", "동향", "시세", "가격"]):
                query = f"{query} {current_year}"

        elif intent == "factual_question":
            # 정확성을 위한 키워드 추가
            if "정의" not in query and "뜻" not in query:
                query = f"{query} 정의"

        elif intent == "current_events":
            # 실시간 정보 키워드 추가
            if "실시간" not in query and "최신" not in query:
                query = f"{query} 최신"

        return query

    def generate_search_variants(self, optimized_query: str, max_variants: int = 3) -> List[str]:
        """
        최적화된 쿼리의 변형 생성

        Args:
            optimized_query: 최적화된 쿼리
            max_variants: 최대 변형 수

        Returns:
            쿼리 변형 리스트
        """
        variants = [optimized_query]

        # 1. 동의어 변형
        synonyms = {
            "가격": ["시세", "시가"],
            "날씨": ["기상", "일기예보"],
            "맛집": ["음식점", "레스토랑"],
        }

        for word, syns in synonyms.items():
            if word in optimized_query:
                for syn in syns[:1]:  # 첫 번째 동의어만
                    variant = optimized_query.replace(word, syn)
                    if variant not in variants:
                        variants.append(variant)

        # 2. 상세 쿼리 추가
        if len(variants) < max_variants:
            if "주가" in optimized_query:
                variants.append(f"{optimized_query} 전망")
            elif "날씨" in optimized_query:
                variants.append(f"{optimized_query} 강수확률")

        return variants[:max_variants]


# 편의 함수
async def optimize_search_query(
    query: str,
    intent: Optional[str] = None,
    user_location: Optional[str] = None,
) -> Tuple[str, List[str]]:
    """
    검색 쿼리 최적화 및 변형 생성

    Args:
        query: 원본 쿼리
        intent: 의도
        user_location: 사용자 위치

    Returns:
        (최적화된 쿼리, 변형 리스트) 튜플
    """
    optimizer = QueryOptimizer()

    optimized = await optimizer.optimize(
        query=query,
        intent=intent,
        user_location=user_location,
        timestamp=datetime.now(),
    )

    variants = optimizer.generate_search_variants(optimized)

    return optimized, variants