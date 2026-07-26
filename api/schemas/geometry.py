from typing import List, Literal, Optional

from pydantic import BaseModel, field_validator, model_validator


class GeoJSONGeometry(BaseModel):
    type:        Literal["Polygon"]
    coordinates: List[List[List[float]]]

    @field_validator("coordinates")
    @classmethod
    def validate_coordinates(cls, v):
        if not v or not v[0]:
            raise ValueError("coordinates must have at least one ring")
        if len(v[0]) < 4:  # 3 نقاط + إغلاق
            raise ValueError("Polygon ring must have at least 4 points (3 + closing)")
        return v


class GeometryChange(BaseModel):
    action:      Literal["add", "update", "delete"]
    building_id: Optional[str] = None
    geometry:    Optional[GeoJSONGeometry] = None

    @model_validator(mode="after")
    def validate_action_fields(self):
        if self.action in ("update", "delete") and not self.building_id:
            raise ValueError(f"action '{self.action}' requires building_id")
        if self.action in ("add", "update") and not self.geometry:
            raise ValueError(f"action '{self.action}' requires geometry")
        return self


class GeometryChangesRequest(BaseModel):
    changes: List[GeometryChange]

    @field_validator("changes")
    @classmethod
    def validate_changes(cls, v):
        if not v:
            raise ValueError("changes list cannot be empty")
        if len(v) > 100:
            raise ValueError("Too many changes in one request (max 100)")
        return v


class ChangeResult(BaseModel):
    action:      str
    building_id: Optional[str] = None
    area_m2:     Optional[float] = None


class ChangeError(BaseModel):
    index:  int
    action: Optional[str]
    error:  str


class GeometryChangesResponse(BaseModel):
    applied: int
    failed:  int
    results: List[ChangeResult]
    errors:  List[ChangeError]