from pydantic import BaseModel
from typing import Optional, List, Any


class ImageUploadResponse(BaseModel):
    image_id:      str
    location_name: Optional[str] = None
    status:        str
    warnings:      List[str]       = []
    hitl_required: bool            = False
    hitl_message:  Optional[str]   = None
    hitl_options:  Optional[List[dict]] = None

class ImageStatusResponse(BaseModel):
    image_id: str
    location_name: Optional[str] = None
    status:   str   # processing | awaiting_metadata | needs_review | completed | failed
    progress: int   # 0–100


class ImageListItem(BaseModel):
    id:          str
    location_name: Optional[str] = None
    status:      str
    image_url:   Optional[str] = None  
    gsd:         Optional[float] = None
    captured_at: Optional[str]  = None
    created_at:  Optional[str]  = None


class ImageListResponse(BaseModel):
    images: List[ImageListItem]


class BuildingResult(BaseModel):
    building_id:             str
    centroid_lat:            float
    centroid_lng:            float
    footprint_area:          float
    height:                  Optional[float] = None
    floors:                  Optional[int]   = None
    function:                str
    function_confidence:     float
    classification_reason:   str
    height_confidence:       Optional[str]   = None  # high | medium | low
    mask_url:                Optional[str]   = None


class MetadataManualRequest(BaseModel):
    timestamp: str  # YYYY-MM-DD HH:MM:SS

class MetadataSkipRequest(BaseModel):
    confirm_skip: bool


class UpdateLocationName(BaseModel):
    name: str



class BulkDeleteRequest(BaseModel):
    image_ids: List[str]

class BulkDeleteResponse(BaseModel):
    deleted:  List[str]   # نجح حذفها
    failed:   List[str]   # فشل أو processing
    errors:   List[str]   # سبب الفشل

class PaginatedImageListResponse(BaseModel):
    items:       List[ImageListItem]
    total:       int
    page:        int
    limit:       int
    total_pages: int
    has_next:    bool
    has_prev:    bool