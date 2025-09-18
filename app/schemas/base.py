"""Base Pydantic schemas and utilities"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BaseSchema(BaseModel):
    """Base schema with common configuration"""

    model_config = ConfigDict(
        # Use enum values instead of enum objects
        use_enum_values=True,
        # Validate assignment to prevent invalid updates
        validate_assignment=True,
        # Allow extra fields in input but don't include in output
        extra="forbid",
        # Use string format for datetime serialization
        json_encoders={
            datetime: lambda v: v.isoformat(),
        },
    )


class BaseResponseSchema(BaseSchema):
    """Base response schema with common fields"""

    id: int = Field(..., description="Unique identifier")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime | None = Field(None, description="Last update timestamp")


class PaginationParams(BaseModel):
    """Pagination parameters for list endpoints"""

    page: int = Field(default=1, ge=1, description="Page number (1-indexed)")
    page_size: int = Field(
        default=20, ge=1, le=100, description="Number of items per page"
    )

    @property
    def offset(self) -> int:
        """Calculate SQL offset from page and page_size"""
        return (self.page - 1) * self.page_size

    @property
    def limit(self) -> int:
        """Return page_size as limit"""
        return self.page_size


class PaginatedResponse(BaseSchema):
    """Paginated response wrapper"""

    items: list[Any] = Field(..., description="List of items")
    total: int = Field(..., description="Total number of items")
    page: int = Field(..., description="Current page number")
    page_size: int = Field(..., description="Number of items per page")
    pages: int = Field(..., description="Total number of pages")

    @classmethod
    def create(
        cls,
        items: list[Any],
        total: int,
        pagination: PaginationParams,
    ) -> "PaginatedResponse":
        """Create paginated response from items and pagination params"""
        pages = (total + pagination.page_size - 1) // pagination.page_size

        return cls(
            items=items,
            total=total,
            page=pagination.page,
            page_size=pagination.page_size,
            pages=pages,
        )


class ErrorDetail(BaseModel):
    """Error detail structure"""

    error_code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error message")
    details: dict[str, Any] | None = Field(
        None, description="Additional error details"
    )


class ErrorResponse(BaseModel):
    """Standard error response format"""

    error: ErrorDetail = Field(..., description="Error information")
    request_id: str | None = Field(None, description="Request tracking ID")
