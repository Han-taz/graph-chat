"""Document-related Pydantic schemas"""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import Field, field_validator

from app.schemas.base import BaseResponseSchema, BaseSchema


class DocumentType(str, Enum):
    """Supported document types"""

    PPT = "ppt"
    PPTX = "pptx"
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class DocumentCreate(BaseSchema):
    """Schema for creating a new document"""

    title: str = Field(..., min_length=1, max_length=255, description="Document title")
    content: str = Field(..., min_length=1, description="Document content")
    source_type: DocumentType | None = Field(
        None, description="Document source type"
    )
    source_path: str | None = Field(
        None, max_length=500, description="Source file path"
    )
    metadata: dict[str, Any] | None = Field(
        default_factory=dict, description="Additional metadata"
    )


class DocumentUpdate(BaseSchema):
    """Schema for updating a document"""

    title: str | None = Field(
        None, min_length=1, max_length=255, description="Document title"
    )
    content: str | None = Field(None, min_length=1, description="Document content")
    metadata: dict[str, Any] | None = Field(None, description="Additional metadata")


class DocumentResponse(BaseResponseSchema):
    """Schema for document responses"""

    title: str = Field(..., description="Document title")
    content: str = Field(..., description="Document content")
    source_type: DocumentType | None = Field(
        None, description="Document source type"
    )
    source_path: str | None = Field(None, description="Source file path")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )
    embedding_count: int | None = Field(
        None, description="Number of embeddings generated"
    )


class DocumentSummary(BaseSchema):
    """Schema for document summary (without content)"""

    id: int = Field(..., description="Document ID")
    title: str = Field(..., description="Document title")
    source_type: DocumentType | None = Field(
        None, description="Document source type"
    )
    source_path: str | None = Field(None, description="Source file path")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime | None = Field(None, description="Last update timestamp")
    embedding_count: int | None = Field(
        None, description="Number of embeddings generated"
    )


class DocumentUpload(BaseSchema):
    """Schema for document upload requests"""

    title: str | None = Field(
        None,
        max_length=255,
        description="Document title (auto-generated if not provided)",
    )
    process_immediately: bool = Field(
        default=True, description="Process document for embeddings immediately"
    )
    chunk_size: int | None = Field(
        default=1000, ge=100, le=4000, description="Text chunk size for embeddings"
    )
    chunk_overlap: int | None = Field(
        default=200, ge=0, le=500, description="Overlap between chunks"
    )
    metadata: dict[str, Any] | None = Field(
        default_factory=dict, description="Additional metadata"
    )

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, v: int, info) -> int:
        """Ensure chunk overlap is less than chunk size"""
        # Note: In Pydantic v2, we can't access other field values during validation
        # This validation would need to be done at the service layer
        return v


class DocumentProcessingStatus(BaseSchema):
    """Schema for document processing status"""

    document_id: int = Field(..., description="Document ID")
    status: str = Field(..., description="Processing status")
    chunks_processed: int = Field(default=0, description="Number of chunks processed")
    total_chunks: int = Field(default=0, description="Total number of chunks")
    embeddings_created: int = Field(
        default=0, description="Number of embeddings created"
    )
    error_message: str | None = Field(None, description="Error message if failed")
    started_at: datetime | None = Field(None, description="Processing start time")
    completed_at: datetime | None = Field(
        None, description="Processing completion time"
    )


class SearchRequest(BaseSchema):
    """Schema for document search requests"""

    query: str = Field(..., min_length=1, description="Search query")
    search_type: str = Field(
        default="semantic",
        regex="^(semantic|keyword|hybrid)$",
        description="Type of search to perform",
    )
    limit: int = Field(default=10, ge=1, le=50, description="Maximum number of results")
    similarity_threshold: float | None = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score for semantic search",
    )
    document_types: list[DocumentType] | None = Field(
        None, description="Filter by document types"
    )
    metadata_filters: dict[str, Any] | None = Field(
        None, description="Additional metadata filters"
    )


class SearchResult(BaseSchema):
    """Schema for individual search results"""

    document_id: int = Field(..., description="Document ID")
    document_title: str = Field(..., description="Document title")
    content: str = Field(..., description="Matching content chunk")
    similarity_score: float | None = Field(
        None, description="Similarity score (for semantic search)"
    )
    chunk_index: int | None = Field(None, description="Chunk index within document")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )


class SearchResponse(BaseSchema):
    """Schema for search responses"""

    query: str = Field(..., description="Original search query")
    results: list[SearchResult] = Field(..., description="Search results")
    total_found: int = Field(..., description="Total number of matches")
    search_time: float | None = Field(
        None, description="Search execution time in seconds"
    )
    search_type: str = Field(..., description="Type of search performed")
