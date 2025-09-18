"""애플리케이션 상수"""

from enum import Enum


class WorkflowStatus(str, Enum):
    """워크플로우 실행 상태"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ChatRole(str, Enum):
    """채팅 메시지 역할"""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    FUNCTION = "function"


# Pagination defaults
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100

# Cache TTL (in seconds)
CACHE_TTL_SHORT = 300  # 5 minutes
CACHE_TTL_MEDIUM = 3600  # 1 hour
CACHE_TTL_LONG = 86400  # 24 hours

# File processing
CHUNK_SIZE = 1000  # Text chunk size for embeddings
CHUNK_OVERLAP = 200  # Overlap between chunks

# LLM parameters
DEFAULT_TEMPERATURE = 1.0
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TOP_P = 0.95

# Vector search
DEFAULT_SIMILARITY_THRESHOLD = 0.7
DEFAULT_TOP_K = 10
