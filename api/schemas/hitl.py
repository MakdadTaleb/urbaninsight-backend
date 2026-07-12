from pydantic import BaseModel
from typing import Optional
from uuid import UUID

class ShadowCandidate(BaseModel):
    id: str
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    estimated_height: float

class HITLIssue(BaseModel):
    issue_id: UUID
    building_id: Optional[UUID]
    fr: str
    type: str
    status: str
    current_height: Optional[float]
    candidates: Optional[list[ShadowCandidate]]

class HITLIssuesResponse(BaseModel):
    total: int
    resolved: int
    issues: list[HITLIssue]

class ResolveRequest(BaseModel):
    resolution: str
    resolution_value: Optional[dict] = None

class ResolveResponse(BaseModel):
    issue_id: UUID
    status: str