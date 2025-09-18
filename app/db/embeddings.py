"""Azure OpenAI 임베딩 클라이언트"""

from typing import List

from langchain_openai import AzureOpenAIEmbeddings

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingClient:
    """Azure OpenAI 임베딩 클라이언트"""

    def __init__(self):
        """임베딩 클라이언트 초기화"""
        self.embeddings = self._create_embeddings()

    def _create_embeddings(self) -> AzureOpenAIEmbeddings:
        """Azure OpenAI 임베딩 인스턴스 생성"""
        try:
            embeddings = AzureOpenAIEmbeddings(
                azure_endpoint=settings.AZURE_EMBEDDING_ENDPOINT,
                api_key=settings.AZURE_EMBEDDING_API_KEY,
                azure_deployment=settings.AZURE_EMBEDDING_DEPLOYMENT,
                model=settings.AZURE_EMBEDDING_MODEL,
                api_version=settings.AZURE_EMBEDDING_API_VERSION,
                dimensions=settings.VECTOR_DIMENSION,
            )
            logger.info(f"Azure 임베딩 클라이언트 초기화 완료: {settings.AZURE_EMBEDDING_MODEL}")
            return embeddings
        except Exception as e:
            logger.error(f"임베딩 클라이언트 초기화 실패: {e}")
            raise

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """여러 문서를 임베딩

        Args:
            texts: 임베딩할 텍스트 리스트

        Returns:
            임베딩 벡터 리스트
        """
        try:
            embeddings = await self.embeddings.aembed_documents(texts)
            logger.debug(f"{len(texts)}개 문서 임베딩 완료")
            return embeddings
        except Exception as e:
            logger.error(f"문서 임베딩 실패: {e}")
            raise

    async def embed_query(self, text: str) -> List[float]:
        """단일 쿼리를 임베딩

        Args:
            text: 임베딩할 텍스트

        Returns:
            임베딩 벡터
        """
        try:
            embedding = await self.embeddings.aembed_query(text)
            logger.debug("쿼리 임베딩 완료")
            return embedding
        except Exception as e:
            logger.error(f"쿼리 임베딩 실패: {e}")
            raise

    def get_embeddings_model(self) -> AzureOpenAIEmbeddings:
        """LangChain 호환 임베딩 모델 반환

        Returns:
            AzureOpenAIEmbeddings 인스턴스
        """
        return self.embeddings


# 싱글톤 인스턴스
_embedding_client = None


def get_embedding_client() -> EmbeddingClient:
    """임베딩 클라이언트 싱글톤 인스턴스 반환

    Returns:
        EmbeddingClient 인스턴스
    """
    global _embedding_client
    if _embedding_client is None:
        _embedding_client = EmbeddingClient()
    return _embedding_client