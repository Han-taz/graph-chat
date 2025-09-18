"""Chat-related Pydantic schemas"""

from typing import Any

from pydantic import Field, field_validator

from app.core.constants import ChatRole
from app.schemas.base import BaseResponseSchema, BaseSchema


class ChatMessageCreate(BaseSchema):
    """Schema for creating a new chat message"""

    role: ChatRole = Field(..., description="Message role")
    content: str = Field(..., min_length=1, description="Message content")
    metadata: dict[str, Any] | None = Field(
        default_factory=dict, description="Additional metadata"
    )


class ChatMessageResponse(BaseResponseSchema):
    """Schema for chat message responses"""

    conversation_id: int = Field(..., description="Conversation ID")
    role: ChatRole = Field(..., description="Message role")
    content: str = Field(..., description="Message content")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )


class ConversationCreate(BaseSchema):
    """Schema for creating a new conversation"""

    session_id: str = Field(..., min_length=1, description="Session identifier")
    user_id: str | None = Field(None, description="User identifier")
    title: str | None = Field(None, max_length=255, description="Conversation title")
    metadata: dict[str, Any] | None = Field(
        default_factory=dict, description="Additional metadata"
    )


class ConversationUpdate(BaseSchema):
    """Schema for updating a conversation"""

    title: str | None = Field(None, max_length=255, description="Conversation title")
    metadata: dict[str, Any] | None = Field(None, description="Additional metadata")


class ConversationResponse(BaseResponseSchema):
    """Schema for conversation responses"""

    session_id: str = Field(..., description="Session identifier")
    user_id: str | None = Field(None, description="User identifier")
    title: str | None = Field(None, description="Conversation title")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )
    message_count: int | None = Field(None, description="Number of messages")


class ConversationWithMessages(ConversationResponse):
    """Schema for conversation with messages"""

    messages: list[ChatMessageResponse] = Field(
        default_factory=list, description="Conversation messages"
    )


class ChatRequest(BaseSchema):
    """Schema for chat completion requests"""

    message: str = Field(..., min_length=1, description="User message")
    session_id: str = Field(..., min_length=1, description="Session identifier")
    conversation_id: int | None = Field(None, description="Conversation ID")
    stream: bool = Field(default=False, description="Enable streaming response")

    # LLM parameters
    temperature: float | None = Field(
        default=None, ge=0.0, le=2.0, description="Sampling temperature"
    )
    max_tokens: int | None = Field(
        default=None, ge=1, le=4000, description="Maximum tokens to generate"
    )

    # Context parameters
    use_context: bool = Field(
        default=True, description="Use document context for response"
    )
    context_limit: int | None = Field(
        default=5, ge=1, le=20, description="Maximum number of context documents"
    )

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float | None) -> float | None:
        """Validate temperature parameter"""
        if v is not None and (v < 0 or v > 2):
            raise ValueError("Temperature must be between 0 and 2")
        return v


class ChatResponse(BaseSchema):
    """Schema for chat completion responses"""

    message: str = Field(..., description="Assistant response")
    conversation_id: int = Field(..., description="Conversation ID")
    session_id: str = Field(..., description="Session identifier")

    # Response metadata
    model: str = Field(..., description="Model used for generation")
    usage: dict[str, Any] | None = Field(None, description="Token usage information")

    # Context information
    context_used: bool = Field(..., description="Whether context was used")
    context_sources: list[dict[str, Any]] | None = Field(
        None, description="Source documents used for context"
    )

    # Timing information
    response_time: float | None = Field(
        None, description="Response generation time in seconds"
    )


class StreamChatChunk(BaseSchema):
    """Schema for streaming chat response chunks"""

    chunk: str = Field(..., description="Response chunk")
    conversation_id: int = Field(..., description="Conversation ID")
    session_id: str = Field(..., description="Session identifier")
    is_final: bool = Field(default=False, description="Whether this is the final chunk")

    # Optional metadata for final chunk
    usage: dict[str, Any] | None = Field(
        None, description="Token usage (final chunk)"
    )
    context_sources: list[dict[str, Any]] | None = Field(
        None, description="Context sources (final chunk)"
    )
