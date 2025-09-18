"""핵심 애플리케이션 예외"""

from typing import Any

from fastapi import status


class AppException(Exception):
    """기본 애플리케이션 예외"""

    def __init__(
        self,
        detail: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str | None = None,
        extra: dict[str, Any] | None = None,
    ):
        self.detail = detail
        self.status_code = status_code
        self.error_code = error_code or self.__class__.__name__
        self.extra = extra or {}
        super().__init__(detail)


class ValidationException(AppException):
    """검증 오류 예외"""

    def __init__(self, detail: str, extra: dict[str, Any] | None = None):
        super().__init__(
            detail=detail,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code="VALIDATION_ERROR",
            extra=extra,
        )


class NotFoundException(AppException):
    """리소스를 찾을 수 없음 예외"""

    def __init__(self, resource: str, identifier: Any):
        super().__init__(
            detail=f"{resource} with identifier {identifier} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="NOT_FOUND",
            extra={"resource": resource, "identifier": str(identifier)},
        )


class UnauthorizedException(AppException):
    """인증되지 않은 접근 예외"""

    def __init__(self, detail: str = "Unauthorized access"):
        super().__init__(
            detail=detail,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="UNAUTHORIZED",
        )


class ForbiddenException(AppException):
    """금지된 접근 예외"""

    def __init__(self, detail: str = "Access forbidden"):
        super().__init__(
            detail=detail,
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="FORBIDDEN",
        )


class ConflictException(AppException):
    """리소스 충돌 예외"""

    def __init__(self, detail: str, extra: dict[str, Any] | None = None):
        super().__init__(
            detail=detail,
            status_code=status.HTTP_409_CONFLICT,
            error_code="CONFLICT",
            extra=extra,
        )


class ExternalServiceException(AppException):
    """외부 서비스 오류 예외"""

    def __init__(self, service: str, detail: str):
        super().__init__(
            detail=f"External service error: {detail}",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="EXTERNAL_SERVICE_ERROR",
            extra={"service": service},
        )


class DatabaseException(AppException):
    """데이터베이스 작업 예외"""

    def __init__(self, detail: str, operation: str | None = None):
        super().__init__(
            detail=f"Database error: {detail}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DATABASE_ERROR",
            extra={"operation": operation} if operation else {},
        )


class LLMException(AppException):
    """LLM 서비스 예외"""

    def __init__(
        self,
        detail: str,
        model: str | None = None,
        extra: dict[str, Any] | None = None,
    ):
        base_extra = {"model": model} if model else {}
        if extra:
            base_extra.update(extra)
        super().__init__(
            detail=f"LLM error: {detail}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="LLM_ERROR",
            extra=base_extra,
        )
