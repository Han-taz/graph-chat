"""Pydantic Settings를 사용한 애플리케이션 설정"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """애플리케이션 설정"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    # Azure OpenAI (Primary Provider)
    AZURE_OPENAI_API_KEY: str = Field(default="", env="AZURE_OPENAI_API_KEY")
    AZURE_OPENAI_ENDPOINT: str = Field(default="", env="AZURE_OPENAI_ENDPOINT")
    AZURE_OPENAI_API_VERSION: str = Field(default="", env="AZURE_OPENAI_API_VERSION")
    AZURE_OPENAI_DEPLOYMENT_NAME: str = Field(
        default="", env="AZURE_OPENAI_DEPLOYMENT_NAME"
    )

    # Gemini (Fallback Provider)
    GEMINI_API_KEY: str = Field(default="", env="GEMINI_API_KEY")
    GEMINI_MODEL: str = Field(default="gemini-2.0-flash-exp", env="GEMINI_MODEL")

    # OpenAI (Alternative Fallback Provider)
    OPENAI_API_KEY: str = Field(default="", env="OPENAI_API_KEY")
    OPENAI_MODEL: str = Field(default="gpt-4o-mini", env="OPENAI_MODEL")

    # LLM Provider Settings
    LLM_PRIMARY_PROVIDER: str = Field(default="azure", env="LLM_PRIMARY_PROVIDER")
    LLM_FALLBACK_PROVIDERS: list[str] = Field(
        default=["gemini", "openai"], env="LLM_FALLBACK_PROVIDERS"
    )
    LLM_PROVIDER_TIMEOUT: int = Field(default=30, env="LLM_PROVIDER_TIMEOUT")
    LLM_FALLBACK_ENABLED: bool = Field(default=True, env="LLM_FALLBACK_ENABLED")

    # Web Search API
    SERPER_API_KEY: str = Field(default="", env="SERPER_API_KEY")

    # Azure OpenAI Embedding Configuration
    AZURE_EMBEDDING_ENDPOINT: str = Field(default="", env="AZURE_EMBEDDING_ENDPOINT")
    AZURE_EMBEDDING_API_KEY: str = Field(default="", env="AZURE_EMBEDDING_API_KEY")
    AZURE_EMBEDDING_DEPLOYMENT: str = Field(default="", env="AZURE_EMBEDDING_DEPLOYMENT")
    AZURE_EMBEDDING_MODEL: str = Field(default="text-embedding-3-small", env="AZURE_EMBEDDING_MODEL")
    AZURE_EMBEDDING_API_VERSION: str = Field(default="2024-02-01", env="AZURE_EMBEDDING_API_VERSION")
    VECTOR_DIMENSION: int = Field(default=1536, env="VECTOR_DIMENSION")

    # PostgreSQL Database Configuration
    DB_HOST: str = Field(default="localhost", env="DB_HOST")
    DB_PORT: int = Field(default=5432, env="DB_PORT")
    DB_USER: str = Field(default="postgres", env="DB_USER")
    DB_PASSWORD: str = Field(default="postgres", env="DB_PASSWORD")
    DB_NAME: str = Field(default="postgres", env="DB_NAME")

    # PGVector Configuration
    PGVECTOR_ENABLED: bool = Field(default=True, env="PGVECTOR_ENABLED")
    PGVECTOR_COLLECTION: str = Field(default="documents", env="PGVECTOR_COLLECTION")

    @property
    def DATABASE_URL(self) -> str:
        """PostgreSQL 연결 URL 생성"""
        return f"postgresql+asyncpg://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"

    @property
    def DATABASE_URL_SYNC(self) -> str:
        """동기 PostgreSQL 연결 URL 생성"""
        return f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"

    # Project info
    # PROJECT_NAME: str = "LLM Chatbot"
    # VERSION: str = "0.1.0"
    # API_V1_STR: str = "/api/v1"

    # # Security
    # SECRET_KEY: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    # ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 8  # 8 days

    # # CORS
    # BACKEND_CORS_ORIGINS: List[str] = Field(
    #     default=["http://localhost:3000", "http://localhost:8000"]
    # )

    # # Database
    # POSTGRES_SERVER: str = Field(default="localhost")
    # POSTGRES_USER: str = Field(default="postgres")
    # POSTGRES_PASSWORD: str = Field(default="postgres")
    # POSTGRES_DB: str = Field(default="chatbot_db")
    # DATABASE_URL: Optional[str] = None

    # @computed_field
    # @property
    # def database_url_computed(self) -> str:
    #     """Compute database URL from individual components if not explicitly provided"""
    #     if self.DATABASE_URL:
    #         return self.DATABASE_URL
    #     return (
    #         f"postgresql+asyncpg://{self.POSTGRES_USER}:"
    #         f"{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}/"
    #         f"{self.POSTGRES_DB}"
    #     )

    # # OpenAI
    # OPENAI_API_KEY: Optional[str] = None
    # OPENAI_MODEL: str = "gpt-4-turbo-preview"
    # OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # # LangGraph
    # LANGGRAPH_CHECKPOINT_TYPE: str = "memory"  # memory or postgres

    # # Vector Store
    # VECTOR_DIMENSION: int = 1536  # OpenAI embedding dimension

    # # File Upload
    # MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10MB
    # ALLOWED_EXTENSIONS: List[str] = Field(
    #     default=[".ppt", ".pptx", ".pdf", ".docx", ".txt"]
    # )

    # # Logging
    # LOG_LEVEL: str = "INFO"

    # # Redis (optional for caching)
    # REDIS_URL: Optional[str] = None

    # @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    # @classmethod
    # def assemble_cors_origins(cls, v: Union[str, List[str]]) -> Union[List[str], str]:
    #     if isinstance(v, str) and not v.startswith("["):
    #         return [i.strip() for i in v.split(",")]
    #     elif isinstance(v, (list, str)):
    #         return v
    #     raise ValueError(f"Invalid CORS origins format: {v}")


settings = Settings()


def get_settings() -> Settings:
    """설정 인스턴스 반환"""
    return settings
