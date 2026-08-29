"""
models.py - Định nghĩa AuditEntry schema sử dụng Pydantic
"""
from pydantic import BaseModel, Field
from datetime import datetime


class AuditEntry(BaseModel):
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Thời điểm quyết định được đưa ra hoặc duyệt (ISO format)"
    )
    agent_id: str = Field(
        ...,
        description="ID của agent thực hiện đánh giá hoặc đề xuất hành động"
    )
    action: str = Field(
        ...,
        description="Hành động được đề xuất/thực hiện (vd: increase_credit_limit, send_email)"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Điểm tin cậy của đề xuất (từ 0.0 đến 1.0)"
    )
    reviewer_id: str = Field(
        ...,
        description="ID của người duyệt (operator_01) hoặc 'system' nếu tự động thực thi"
    )
    decision: str = Field(
        ...,
        description="Quyết định cuối cùng: 'approve', 'reject', 'edit', hoặc 'auto_executed'"
    )
