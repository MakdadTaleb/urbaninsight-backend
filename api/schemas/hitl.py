# ═══════════════════════════════════════════════════════════
# api/schemas/hitl.py
# ═══════════════════════════════════════════════════════════

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel


# ── Issue Types ───────────────────────────────────────────

IssueType = Literal[
    "low_detection_confidence",   # FR-2
    "no_shadow_found",            # FR-5
    "ambiguous_shadow",           # FR-5
    "implausible_height",        # يغطي not_found + implausible معاً
    "no_function_data",           # FR-6
]

IssueStatus = Literal["pending", "resolved", "ignored"]


class ShadowCandidate(BaseModel):
    length_m:           float
    direction_deg:      float
    estimated_height_m: float


from pydantic import BaseModel, model_serializer

class HitlIssue(BaseModel):
    issue_id:      str
    fr:            str
    type:          IssueType
    status:        IssueStatus
    building_id:   str
    centroid_lat:  Optional[float]
    centroid_lng:  Optional[float]
    detection_confidence: Optional[float] = None
    current_height_m:     Optional[float] = None
    shadow_candidates:    Optional[List[ShadowCandidate]] = None
    current_function:     Optional[str] = None

    @model_serializer(mode='wrap')
    def serialize(self, handler):
        data = handler(self)
        return {k: v for k, v in data.items() if v is not None}

class IssueListResponse(BaseModel):
    image_id:       str
    total:          int
    pending:        int
    resolved:       int
    ignored:        int
    issues:         List[HitlIssue]


# ── Resolve Request ───────────────────────────────────────

class ResolveRequest(BaseModel):
    action: Literal[
        "confirm",          # FR-2: نعم هذا مبنى
        "delete",           # FR-2: لا، احذفه
        "set_height",       # FR-5: أدخل ارتفاع يدوي
        "select_shadow",    # FR-5: اختر ظل من المرشحين
        "ignore",           # أي FR: تجاهل
        "set_function",     # FR-6: حدد الوظيفة يدوياً
    ]
    # FR-5: set_height
    corrected_height_m: Optional[float] = None
    # FR-5: select_shadow
    selected_shadow_index: Optional[int] = None
    # FR-6: set_function
    corrected_function: Optional[str] = None


class ResolveResponse(BaseModel):
    issue_id:       str
    status:         IssueStatus
    action_taken:   str
    recalculated:   bool
    pending_count:  int   # كم مشكلة باقية


# ── Finalize ──────────────────────────────────────────────

class FinalizeResponse(BaseModel):
    image_id:       str
    status:         str
    pdf_ready:      bool
    corrections_applied: int


class IgnoreAllResponse(BaseModel):
    image_id:      str
    ignored_count: int
    status:        str