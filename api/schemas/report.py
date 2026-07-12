from pydantic import BaseModel
from datetime import datetime
from uuid import UUID

class ReportItem(BaseModel):
    report_id: UUID
    generated_at: datetime

class ReportsListResponse(BaseModel):
    reports: list[ReportItem]

class GenerateReportResponse(BaseModel):
    report_id: UUID
    status: str  # generating