import cv2
import numpy as np
from rasterio.crs import CRS

def _simplify_coords(coords: list, epsilon: float = 2.0) -> list:
    """
    تبسيط ring واحد (list of [x,y]) بـ Douglas-Peucker.
    epsilon بالوحدات المكانية (متر إذا كانت UTM).
    """
    if len(coords) <= 3:
        return coords
    
    pts = np.array(coords, dtype=np.float32).reshape(-1, 1, 2)
    simplified = cv2.approxPolyDP(pts, epsilon, closed=True)
    return simplified.reshape(-1, 2).tolist()


def _simplify_polygon_geometry(geom: dict, epsilon: float = 2.0) -> dict:
    """
    تبسيط Polygon أو MultiPolygon بشكل recursive.
    """
    geom_type = geom["type"]
    
    if geom_type == "Polygon":
        # Polygon = [outer_ring, hole1, hole2, ...]
        new_rings = []
        for ring in geom["coordinates"]:
            simplified_ring = _simplify_coords(ring, epsilon)
            if len(simplified_ring) >= 3:
                new_rings.append(simplified_ring)
        geom["coordinates"] = new_rings
        return geom
    
    elif geom_type == "MultiPolygon":
        # MultiPolygon = [[outer, holes...], [outer, holes...], ...]
        new_polys = []
        for poly in geom["coordinates"]:
            new_rings = []
            for ring in poly:
                simplified_ring = _simplify_coords(ring, epsilon)
                if len(simplified_ring) >= 3:
                    new_rings.append(simplified_ring)
            if new_rings:
                new_polys.append(new_rings)
        geom["coordinates"] = new_polys
        return geom
    
    return geom  # Point, LineString — لا نبسّطها

def _get_epsilon(crs: str = None) -> float:
    """
    يحسب epsilon المناسب حسب نوع الـ CRS.
    """
    if not crs:
        return 2.0  # افتراضي بالمتر

    src_crs = CRS.from_string(crs)
    if src_crs.is_geographic:
        # degrees → نحوّل 2 متر لدرجات تقريباً
        # 1 degree ≈ 111,320 متر
        return 2.0 / 111_320
    else:
        # projected (UTM) → بالمتر مباشرة
        return 2.0