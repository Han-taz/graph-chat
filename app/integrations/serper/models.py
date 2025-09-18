"""Serper API 데이터 모델"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """검색 결과 모델"""

    title: str = Field(description="검색 결과 제목")
    link: str = Field(description="검색 결과 URL")
    snippet: str = Field(description="검색 결과 요약")
    position: int = Field(description="검색 결과 순위")
    date: Optional[str] = Field(None, description="게시 날짜")


class SerperSearchResponse(BaseModel):
    """Serper API 응답 모델"""

    searchParameters: Dict[str, Any] = Field(description="검색 파라미터")
    organic: List[Dict[str, Any]] = Field(default_factory=list, description="일반 검색 결과")
    answerBox: Optional[Dict[str, Any]] = Field(None, description="답변 박스")
    knowledgeGraph: Optional[Dict[str, Any]] = Field(None, description="지식 그래프")
    relatedSearches: Optional[List[Dict[str, str]]] = Field(None, description="관련 검색어")
    news: Optional[List[Dict[str, Any]]] = Field(None, description="뉴스 결과")
    images: Optional[List[Dict[str, Any]]] = Field(None, description="이미지 결과")