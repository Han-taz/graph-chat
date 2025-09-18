"""Database Base Configuration"""

from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import DeclarativeMeta

# Create Base class for SQLAlchemy models
Base: DeclarativeMeta = declarative_base()

# Import all models here to ensure they are registered with SQLAlchemy
# This is important for Alembic migrations
# Example:
# from app.db.models.user import User
# from app.db.models.document import Document
