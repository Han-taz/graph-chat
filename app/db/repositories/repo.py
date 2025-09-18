"""Database Repositories"""

from datetime import datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import NotFoundException
from app.db.models.schema import (
    Conversation,
    Document,
    Message,
    WorkflowExecution,
)


class BaseRepository:
    """Base repository with common CRUD operations"""

    def __init__(self, session: AsyncSession, model):
        self.session = session
        self.model = model

    async def create(self, **kwargs) -> Any:
        """Create a new record"""
        instance = self.model(**kwargs)
        self.session.add(instance)
        await self.session.commit()
        await self.session.refresh(instance)
        return instance

    async def get(self, id: int) -> Any | None:
        """Get a record by ID"""
        result = await self.session.execute(
            select(self.model).where(self.model.id == id)
        )
        return result.scalar_one_or_none()

    async def get_or_404(self, id: int) -> Any:
        """Get a record by ID or raise 404"""
        instance = await self.get(id)
        if not instance:
            raise NotFoundException(self.model.__name__, id)
        return instance

    async def list(self, skip: int = 0, limit: int = 100, **filters) -> list[Any]:
        """List records with pagination"""
        query = select(self.model)

        # Apply filters
        for key, value in filters.items():
            if hasattr(self.model, key) and value is not None:
                query = query.where(getattr(self.model, key) == value)

        query = query.offset(skip).limit(limit)
        result = await self.session.execute(query)
        return result.scalars().all()

    async def update(self, id: int, **kwargs) -> Any | None:
        """Update a record"""
        instance = await self.get(id)
        if not instance:
            return None

        for key, value in kwargs.items():
            if hasattr(instance, key):
                setattr(instance, key, value)

        await self.session.commit()
        await self.session.refresh(instance)
        return instance

    async def delete(self, id: int) -> bool:
        """Delete a record"""
        instance = await self.get(id)
        if not instance:
            return False

        await self.session.delete(instance)
        await self.session.commit()
        return True


class DocumentRepository(BaseRepository):
    """Repository for Document operations"""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Document)

    async def get_with_embeddings(self, id: int) -> Document | None:
        """Get document with its embeddings"""
        result = await self.session.execute(
            select(Document)
            .options(selectinload(Document.embeddings))
            .where(Document.id == id)
        )
        return result.scalar_one_or_none()

    async def search_by_title(self, query: str) -> list[Document]:
        """Search documents by title"""
        result = await self.session.execute(
            select(Document)
            .where(Document.title.ilike(f"%{query}%"))
            .order_by(Document.created_at.desc())
        )
        return result.scalars().all()


class ConversationRepository(BaseRepository):
    """Repository for Conversation operations"""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Conversation)

    async def get_by_session(self, session_id: str) -> Conversation | None:
        """Get conversation by session ID"""
        result = await self.session.execute(
            select(Conversation).where(Conversation.session_id == session_id)
        )
        return result.scalar_one_or_none()

    async def get_with_messages(
        self, id: int, limit: int = 50
    ) -> Conversation | None:
        """Get conversation with its messages"""
        result = await self.session.execute(
            select(Conversation)
            .options(selectinload(Conversation.messages))
            .where(Conversation.id == id)
        )
        conversation = result.scalar_one_or_none()

        if conversation and limit:
            # Limit messages to most recent
            conversation.messages = conversation.messages[-limit:]

        return conversation

    async def get_user_conversations(
        self, user_id: str, skip: int = 0, limit: int = 20
    ) -> list[Conversation]:
        """Get conversations for a user"""
        result = await self.session.execute(
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.updated_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return result.scalars().all()


class MessageRepository(BaseRepository):
    """Repository for Message operations"""

    def __init__(self, session: AsyncSession):
        super().__init__(session, Message)

    async def get_conversation_messages(
        self, conversation_id: int, skip: int = 0, limit: int = 50
    ) -> list[Message]:
        """Get messages for a conversation"""
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
            .offset(skip)
            .limit(limit)
        )
        return result.scalars().all()

    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> Message:
        """Add a message to a conversation"""
        message = await self.create(
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata=metadata or {},
        )

        # Update conversation updated_at
        await self.session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(updated_at=datetime.utcnow())
        )
        await self.session.commit()

        return message


class WorkflowExecutionRepository(BaseRepository):
    """Repository for Workflow Execution operations"""

    def __init__(self, session: AsyncSession):
        super().__init__(session, WorkflowExecution)

    async def get_by_session(self, session_id: str) -> list[WorkflowExecution]:
        """Get workflow executions by session ID"""
        result = await self.session.execute(
            select(WorkflowExecution)
            .where(WorkflowExecution.session_id == session_id)
            .order_by(WorkflowExecution.started_at.desc())
        )
        return result.scalars().all()

    async def update_status(
        self,
        id: int,
        status: str,
        output_data: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> WorkflowExecution | None:
        """Update workflow execution status"""
        update_data = {"status": status}

        if output_data is not None:
            update_data["output_data"] = output_data

        if error_message is not None:
            update_data["error_message"] = error_message

        if status in ["completed", "failed", "cancelled"]:
            update_data["completed_at"] = datetime.utcnow()

        return await self.update(id, **update_data)
