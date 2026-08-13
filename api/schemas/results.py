from typing import Any, Dict, List, Optional
from pydantic import BaseModel

from api.schemas.hitl import HitlIssue, IssueListResponse


class BuildingResult(BaseModel):
    building_id:             str
    centroid_lat:            Optional[float]
    centroid_lng:            Optional[float]
    footprint_area_m2:       Optional[float]
    shape_ratio:             Optional[float]
    detection_confidence:    Optional[float]
    population_estimate:     Optional[float]
    # FR-5
    height_m:                Optional[float]
    floors:                  Optional[int]
    shadow_status:           Optional[str]
    height_confidence:       Optional[str]
    # FR-6
    function:                Optional[str]
    classification_reason:   Optional[str]
    match_distance_m:        Optional[float]


class LandUseResult(BaseModel):
    built_percentage:  Optional[float]
    green_percentage:  Optional[float]
    open_percentage:   Optional[float]
    road_percentage:   Optional[float]   
    built_m2:          Optional[float]
    green_m2:          Optional[float]
    open_m2:           Optional[float]
    road_m2:           Optional[float]  
    geojson_url:       Optional[str]


class DensityResult(BaseModel):
    total_buildings:        Optional[int]
    avg_height_m:           Optional[float]
    avg_floors:             Optional[float]
    total_floor_area_m2:    Optional[float]
    far:                    Optional[float]
    function_distribution:  Optional[Dict[str, Any]]


class TextualAnalysis(BaseModel):
    executive_summary:  Optional[str]
    density_analysis:   Optional[str]
    land_use_analysis:  Optional[str]
    risks_observations: Optional[str]
    recommendations:    Optional[str]


class ImageResultsResponse(BaseModel):
    image_id:               str
    location_name:          Optional[str] = None
    status:                 str
    buildings_geojson_url:  Optional[str]   
    buildings:              List[BuildingResult]
    land_use:               Optional[LandUseResult]
    density:                Optional[DensityResult]
    textual_analysis:       Optional[TextualAnalysis]
    population_heatmap_url: Optional[str]
    total_buildings:        int
    has_hitl_issues:        bool
    issues :                IssueListResponse