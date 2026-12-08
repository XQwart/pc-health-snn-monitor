from __future__ import annotations

from typing import Any

from fastapi import status


class AppError(Exception):
    """Base domain exception mapped to a JSON HTTP error response."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_detail: str = "Внутренняя ошибка сервера"
    detail: str
    extra: dict[str, Any] | None

    def __init__(
        self,
        detail: str | None = None,
        *,
        status_code: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        resolved_detail = detail if detail is not None else self.default_detail
        super().__init__(resolved_detail)
        if status_code is not None:
            self.status_code = status_code
        self.detail = resolved_detail
        self.extra = extra


class BadRequestError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    default_detail = "Некорректный запрос"


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    default_detail = "Ресурс не найден"


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    default_detail = "Конфликт состояния"


class PayloadTooLargeError(AppError):
    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    default_detail = "Превышен допустимый размер загрузки"


class UnprocessableEntityError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    default_detail = "Невозможно обработать данные"


class ExternalServiceError(AppError):
    status_code = status.HTTP_502_BAD_GATEWAY
    default_detail = "Ошибка внешнего сервиса"


class ServiceUnavailableError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    default_detail = "Сервис временно недоступен"
