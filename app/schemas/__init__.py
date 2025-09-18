"""Pydantic Schemas for API Request/Response Models"""

# Base schemas
from app.schemas.base import (
    BaseResponseSchema,
    BaseSchema,
    ErrorDetail,
    ErrorResponse,
    PaginatedResponse,
    PaginationParams,
)

# Chat schemas
from app.schemas.chat import (
    ChatMessageCreate,
    ChatMessageResponse,
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationResponse,
    ConversationUpdate,
    ConversationWithMessages,
    StreamChatChunk,
)

# Document schemas
from app.schemas.document import (
    DocumentCreate,
    DocumentProcessingStatus,
    DocumentResponse,
    DocumentSummary,
    DocumentType,
    DocumentUpdate,
    DocumentUpload,
    SearchRequest,
    SearchResponse,
    SearchResult,
)

__all__ = [
    "BaseResponseSchema",
    # Base
    "BaseSchema",
    # Chat
    "ChatMessageCreate",
    "ChatMessageResponse",
    "ChatRequest",
    "ChatResponse",
    "ConversationCreate",
    "ConversationResponse",
    "ConversationUpdate",
    "ConversationWithMessages",
    "DocumentCreate",
    "DocumentProcessingStatus",
    "DocumentResponse",
    "DocumentSummary",
    # Document
    "DocumentType",
    "DocumentUpdate",
    "DocumentUpload",
    "ErrorDetail",
    "ErrorResponse",
    "PaginatedResponse",
    "PaginationParams",
    "SearchRequest",
    "SearchResponse",
    "SearchResult",
    "StreamChatChunk",
]
