"""
KrishiRakshak - Common Schemas
===============================
Shared response/request models.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    type: str
    message: str


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail


class HealthResponse(BaseModel):
    success: bool = True
    app_name: str
    version: str
    environment: str
    demo_mode: bool
    models_status: dict
    timestamp: datetime


class PaginationParams(BaseModel):
    page: int = 1
    per_page: int = 20

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.per_page


class PaginatedResponse(BaseModel):
    success: bool = True
    page: int
    per_page: int
    total: int
    total_pages: int
    data: list
