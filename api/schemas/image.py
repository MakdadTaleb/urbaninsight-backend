from pydantic import BaseModel
from typing import Optional, List, Any


class ImageUploadResponse(BaseModel):
    image_id:      str
    status:        str
    warnings:      List[str]       = []
    hitl_required: bool            = False
    hitl_message:  Optional[str]   = None
    hitl_options:  Optional[List[dict]] = None

class ImageStatusResponse(BaseModel):
    image_id: str
    status:   str   # processing | awaiting_metadata | needs_review | completed | failed
    progress: int   # 0–100


class ImageListItem(BaseModel):
    id:          str
    status:      str
    image_url:   Optional[str] = None  
    gsd:         Optional[float] = None
    captured_at: Optional[str]  = None
    created_at:  Optional[str]  = None


class ImageListResponse(BaseModel):
    images: List[ImageListItem]


class ImageFileResponse(BaseModel):
    image_url:      str
    original_width:  int
    original_height: int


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


class FullResultsResponse(BaseModel):
    metrics:                 dict
    buildings:               List[BuildingResult]
    skip_height_estimation:  bool = False




class MetadataManualRequest(BaseModel):
    timestamp: str  # YYYY-MM-DD HH:MM:SS

class MetadataSkipRequest(BaseModel):
    confirm_skip: bool

# class MetadataManualRequest(BaseModel):
#     """Option B — المستخدم يدخل القيم يدوياً"""
#     sun_azimuth:   float
#     sun_elevation: float
#     captured_at:   Optional[str] = None