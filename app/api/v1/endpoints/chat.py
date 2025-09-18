"""Chat endpoints demonstrating modern FastAPI patterns"""

import asyncio
import time
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import ChatRole
from app.core.exceptions import DatabaseException, LLMException
from app.db.session import get_session
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    StreamChatChunk,
)
from app.workflows.clients.llm_client import LLMClient, get_llm_client

router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Validation Error"},
        500: {"model": ErrorResponse, "description": "Internal Server Error"},
        503: {"model": ErrorResponse, "description": "LLM Service Unavailable"},
    },
)
async def chat_completion(
    request: ChatRequest,
    session: AsyncSession = Depends(get_session),
    llm_client: LLMClient = Depends(get_llm_client),
) -> ChatResponse:
    """
    Generate a chat completion response.

    This endpoint demonstrates:
    - Modern FastAPI dependency injection
    - Proper async/await patterns
    - Comprehensive error handling
    - Type-safe request/response models
    - Database session management
    """
    start_time = time.time()

    try:
        # Create or get conversation
        conversation_id = await _get_or_create_conversation(
            session, request.session_id, request.conversation_id
        )

        # Prepare messages for LLM
        messages = [{"role": ChatRole.USER.value, "content": request.message}]

        # Generate response using enhanced LLM client
        async with llm_client:
            response_text = await llm_client.generate(
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )

        # Store messages in database
        await _store_chat_messages(
            session, conversation_id, request.message, response_text
        )

        # Calculate response time
        response_time = time.time() - start_time

        return ChatResponse(
            message=response_text,
            conversation_id=conversation_id,
            session_id=request.session_id,
            model=llm_client.model,
            context_used=request.use_context,
            response_time=response_time,
        )

    except LLMException as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=e.detail,
        ) from e
    except DatabaseException as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database operation failed",
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {e!s}",
        ) from e


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Validation Error"},
        500: {"model": ErrorResponse, "description": "Internal Server Error"},
    },
)
async def stream_chat_completion(
    request: ChatRequest,
    session: AsyncSession = Depends(get_session),
    llm_client: LLMClient = Depends(get_llm_client),
) -> StreamingResponse:
    """
    Stream a chat completion response.

    This endpoint demonstrates:
    - Streaming responses with FastAPI
    - Async generators for efficient memory usage
    - Proper resource cleanup
    - SSE (Server-Sent Events) format
    """

    async def generate_stream() -> AsyncGenerator[str, None]:
        try:
            # Get or create conversation
            conversation_id = await _get_or_create_conversation(
                session, request.session_id, request.conversation_id
            )

            # Prepare messages
            messages = [{"role": ChatRole.USER.value, "content": request.message}]

            collected_response = ""

            # Stream response from LLM
            async with llm_client:
                async for chunk in llm_client.stream_generate(
                    messages=messages,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                ):
                    collected_response += chunk

                    # Create streaming chunk
                    stream_chunk = StreamChatChunk(
                        chunk=chunk,
                        conversation_id=conversation_id,
                        session_id=request.session_id,
                        is_final=False,
                    )

                    # Yield as SSE format
                    yield f"data: {stream_chunk.model_dump_json()}\n\n"

            # Send final chunk
            final_chunk = StreamChatChunk(
                chunk="",
                conversation_id=conversation_id,
                session_id=request.session_id,
                is_final=True,
            )
            yield f"data: {final_chunk.model_dump_json()}\n\n"

            # Store complete conversation
            await _store_chat_messages(
                session, conversation_id, request.message, collected_response
            )

        except Exception as e:
            # Send error as final chunk
            error_chunk = StreamChatChunk(
                chunk=f"Error: {e!s}",
                conversation_id=0,
                session_id=request.session_id,
                is_final=True,
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


async def _get_or_create_conversation(
    session: AsyncSession,
    session_id: str,
    conversation_id: int | None = None,
) -> int:
    """Get existing conversation or create new one"""
    # This would implement actual database logic
    # For now, return a placeholder ID
    return conversation_id or 1


async def _store_chat_messages(
    session: AsyncSession,
    conversation_id: int,
    user_message: str,
    assistant_message: str,
) -> None:
    """Store chat messages in database"""
    # This would implement actual database storage
    # For now, just validate the inputs
    if not user_message or not assistant_message:
        raise DatabaseException("Invalid message data")

    # Simulate async database operation
    await asyncio.sleep(0.01)
