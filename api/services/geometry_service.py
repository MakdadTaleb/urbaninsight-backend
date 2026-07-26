# ═══════════════════════════════════════════════════════════
# api/services/geometry_service.py
# مسؤولية واحدة: العمليات الهندسية على المباني (add/update/delete)
# ═══════════════════════════════════════════════════════════

from __future__ import annotations

import json
import logging
import math
import uuid
from typing import List, Optional, Tuple

from utils.supabase_client import supabase
from utils.storage import BUCKET

logger = logging.getLogger(__name__)

# ── ثوابت ──────────────────────────────────────────────────
MIN_POLYGON_POINTS  = 3      # أقل عدد نقاط لـ polygon صالح
MAX_POLYGON_POINTS  = 1000   # حد أعلى معقول
MIN_AREA_M2         = 5.0    # أصغر مبنى منطقي (م²)
MAX_AREA_M2         = 50_000 # أكبر مبنى منطقي (م²)
FLOOR_HEIGHT_M      = 3.0


# ─────────────────────────────────────────────────────────
# Validation — مسؤولية واحدة
# ─────────────────────────────────────────────────────────

def validate_geometry(geometry: dict) -> Tuple[bool, str]:
    """
    يتحقق من صحة الـ GeoJSON Polygon.
    يرجع (is_valid, error_message).
    """
    if not geometry:
        return False, "geometry is required"

    if geometry.get("type") != "Polygon":
        return False, f"geometry type must be 'Polygon', got '{geometry.get('type')}'"

    coords = geometry.get("coordinates")
    if not coords or not isinstance(coords, list):
        return False, "geometry.coordinates is required"

    exterior = coords[0]
    if not isinstance(exterior, list):
        return False, "geometry.coordinates[0] must be a list of points"

    if len(exterior) < MIN_POLYGON_POINTS + 1:  # +1 لإغلاق الـ ring
        return False, f"Polygon must have at least {MIN_POLYGON_POINTS} points"

    if len(exterior) > MAX_POLYGON_POINTS:
        return False, f"Polygon exceeds maximum {MAX_POLYGON_POINTS} points"

    for i, pt in enumerate(exterior):
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return False, f"Point {i} is invalid: {pt}"
        lng, lat = pt[0], pt[1]
        if not (-180 <= lng <= 180):
            return False, f"Point {i}: longitude {lng} out of range [-180, 180]"
        if not (-90 <= lat <= 90):
            return False, f"Point {i}: latitude {lat} out of range [-90, 90]"

    # تأكد إن الـ ring مغلق (أول نقطة = آخر نقطة)
    if exterior[0] != exterior[-1]:
        geometry["coordinates"][0].append(exterior[0])

    return True, ""


# ─────────────────────────────────────────────────────────
# Geometric Calculations — مسؤولية واحدة
# ─────────────────────────────────────────────────────────

def compute_centroid(coordinates: list) -> Tuple[float, float]:
    """يحسب مركز الـ polygon (lat, lng)."""
    exterior = coordinates[0]
    n   = len(exterior) - 1  # نقطة الإغلاق مكررة
    lng = sum(pt[0] for pt in exterior[:n]) / n
    lat = sum(pt[1] for pt in exterior[:n]) / n
    return round(lat, 7), round(lng, 7)


def compute_area_m2(coordinates: list) -> float:
    """
    يحسب مساحة الـ polygon بـ Shoelace formula.
    الإحداثيات بـ lat/lng → تحويل تقريبي للمتر.
    """
    exterior = coordinates[0]
    n = len(exterior) - 1
    if n < 3:
        return 0.0

    # مركز الـ polygon للتحويل
    avg_lat = sum(pt[1] for pt in exterior[:n]) / n
    lat_m   = 111_320.0
    lng_m   = 111_320.0 * math.cos(math.radians(avg_lat))

    # Shoelace
    area = 0.0
    for i in range(n):
        x1 = exterior[i][0]     * lng_m
        y1 = exterior[i][1]     * lat_m
        x2 = exterior[i+1][0]   * lng_m
        y2 = exterior[i+1][1]   * lat_m
        area += (x1 * y2) - (x2 * y1)

    return round(abs(area) / 2.0, 2)


def compute_shape_ratio(coordinates: list) -> float:
    """
    يحسب نسبة الشكل (تقريب دائرية):
    shape_ratio = area / (perimeter² / 4π)
    قيمة 1.0 = دائرة كاملة، أقل = شكل ممدود/معقد
    """
    exterior = coordinates[0]
    n = len(exterior) - 1
    if n < 3:
        return 0.0

    avg_lat = sum(pt[1] for pt in exterior[:n]) / n
    lat_m   = 111_320.0
    lng_m   = 111_320.0 * math.cos(math.radians(avg_lat))

    perimeter = 0.0
    for i in range(n):
        dx = (exterior[i+1][0] - exterior[i][0]) * lng_m
        dy = (exterior[i+1][1] - exterior[i][1]) * lat_m
        perimeter += math.sqrt(dx**2 + dy**2)

    area = compute_area_m2(coordinates)
    if perimeter == 0:
        return 0.0

    return round(area / (perimeter**2 / (4 * math.pi)), 3)


def validate_area(area_m2: float) -> Tuple[bool, str]:
    """يتحقق إن المساحة منطقية."""
    if area_m2 < MIN_AREA_M2:
        return False, f"Area {area_m2}m² is too small (min {MIN_AREA_M2}m²)"
    if area_m2 > MAX_AREA_M2:
        return False, f"Area {area_m2}m² is too large (max {MAX_AREA_M2}m²)"
    return True, ""


# ─────────────────────────────────────────────────────────
# GeoJSON Storage Operations — مسؤولية واحدة
# ─────────────────────────────────────────────────────────

def _load_geojson(mask_path: str) -> dict:
    """يحمّل الـ GeoJSON من Storage."""
    raw = supabase.storage.from_(BUCKET).download(mask_path)
    return json.loads(raw)


def _save_geojson(mask_path: str, geojson: dict) -> None:
    """يرفع الـ GeoJSON المحدّث للـ Storage."""
    updated_bytes = json.dumps(geojson).encode("utf-8")
    supabase.storage.from_(BUCKET).update(
        path         = mask_path,
        file         = updated_bytes,
        file_options = {"content-type": "application/geo+json"},
    )


def _add_feature_to_geojson(
    mask_path:   str,
    building_id: str,
    geometry:    dict,
) -> None:
    """يضيف feature جديد للـ GeoJSON."""
    geojson = _load_geojson(mask_path)
    geojson["features"].append({
        "type":       "Feature",
        "geometry":   geometry,
        "properties": {"building_id": building_id},
    })
    _save_geojson(mask_path, geojson)
    logger.debug(f"GeoJSON: added building {building_id}")


def _update_feature_in_geojson(
    mask_path:   str,
    building_id: str,
    geometry:    dict,
) -> None:
    """يحدّث geometry مبنى موجود بالـ GeoJSON."""
    geojson  = _load_geojson(mask_path)
    updated  = False

    for feature in geojson["features"]:
        if feature["properties"].get("building_id") == building_id:
            feature["geometry"] = geometry
            updated = True
            break

    if not updated:
        logger.warning(f"GeoJSON: building {building_id} not found — appending")
        geojson["features"].append({
            "type":       "Feature",
            "geometry":   geometry,
            "properties": {"building_id": building_id},
        })

    _save_geojson(mask_path, geojson)
    logger.debug(f"GeoJSON: updated building {building_id}")


def _remove_feature_from_geojson(mask_path: str, building_id: str) -> None:
    """يحذف feature من الـ GeoJSON."""
    geojson = _load_geojson(mask_path)
    before  = len(geojson["features"])
    geojson["features"] = [
        f for f in geojson["features"]
        if f["properties"].get("building_id") != building_id
    ]
    after = len(geojson["features"])
    _save_geojson(mask_path, geojson)
    logger.debug(f"GeoJSON: removed building {building_id} ({before}→{after} features)")


def _get_image_mask_path(image_id: str) -> Optional[str]:
    """يجلب مسار الـ GeoJSON من أي مبنى بالصورة."""
    resp = (
        supabase.table("buildings")
        .select("mask_path")
        .eq("image_id", image_id)
        .limit(1)
        .execute()
    )
    if resp.data:
        return resp.data[0].get("mask_path")
    return None


# ─────────────────────────────────────────────────────────
# Action Handlers — كل action دالة مستقلة
# ─────────────────────────────────────────────────────────

async def _handle_update(
    change:    dict,
    image_id:  str,
    mask_path: str,
) -> dict:
    """يعدّل geometry مبنى موجود."""
    building_id = change.get("building_id")
    if not building_id:
        raise ValueError("update action requires building_id")

    geometry = change.get("geometry", {})
    is_valid, error = validate_geometry(geometry)
    if not is_valid:
        raise ValueError(f"Invalid geometry for building {building_id}: {error}")

    coords   = geometry["coordinates"]
    area_m2  = compute_area_m2(coords)
    is_valid_area, area_error = validate_area(area_m2)
    if not is_valid_area:
        raise ValueError(f"Building {building_id}: {area_error}")

    lat, lng      = compute_centroid(coords)
    shape_ratio   = compute_shape_ratio(coords)

    # تحديث DB
    supabase.table("buildings").update({
        "centroid_lat":  lat,
        "centroid_lng":  lng,
        "footprint_area": area_m2,
        "shape_ratio":   shape_ratio,
    }).eq("id", building_id).eq("image_id", image_id).execute()

    # تحديث GeoJSON
    _update_feature_in_geojson(mask_path, building_id, geometry)

    logger.info(
        f"update: building={building_id} | "
        f"area={area_m2}m² | centroid=({lat},{lng})"
    )
    return {"action": "update", "building_id": building_id, "area_m2": area_m2}


async def _handle_add(
    change:    dict,
    image_id:  str,
    mask_path: str,
) -> dict:
    """يضيف مبنى جديد رسمه المستخدم يدوياً."""
    geometry = change.get("geometry", {})
    is_valid, error = validate_geometry(geometry)
    if not is_valid:
        raise ValueError(f"Invalid geometry for new building: {error}")

    coords  = geometry["coordinates"]
    area_m2 = compute_area_m2(coords)
    is_valid_area, area_error = validate_area(area_m2)
    if not is_valid_area:
        raise ValueError(f"New building: {area_error}")

    lat, lng    = compute_centroid(coords)
    shape_ratio = compute_shape_ratio(coords)
    building_id = str(uuid.uuid4())

    # إضافة للـ DB
    supabase.table("buildings").insert({
        "id":                 building_id,
        "image_id":           image_id,
        "centroid_lat":       lat,
        "centroid_lng":       lng,
        "footprint_area":     area_m2,
        "shape_ratio":        shape_ratio,
        "detection_confidence": 1.0,   # يدوي = ثقة كاملة
        "mask_path":          mask_path,
        "bbox_x":             0, "bbox_y": 0,
        "bbox_width":         0, "bbox_height": 0,
    }).execute()

    # إضافة للـ GeoJSON
    _add_feature_to_geojson(mask_path, building_id, geometry)

    logger.info(
        f"add: new building={building_id} | "
        f"area={area_m2}m² | centroid=({lat},{lng})"
    )
    return {"action": "add", "building_id": building_id, "area_m2": area_m2}


async def _handle_delete(
    change:    dict,
    image_id:  str,
    mask_path: str,
) -> dict:
    """يحذف مبنى من DB + GeoJSON."""
    building_id = change.get("building_id")
    if not building_id:
        raise ValueError("delete action requires building_id")

    # تأكد إن المبنى ينتمي لهذه الصورة
    resp = (
        supabase.table("buildings")
        .select("id")
        .eq("id", building_id)
        .eq("image_id", image_id)
        .maybe_single()
        .execute()
    )
    if not resp.data:
        raise ValueError(f"Building {building_id} not found in image {image_id}")

    # حذف من الجداول المرتبطة
    supabase.table("building_heights").delete().eq("building_id", building_id).execute()
    supabase.table("building_functions").delete().eq("building_id", building_id).execute()
    supabase.table("hitl_issues").delete().eq("building_id", building_id).execute()
    supabase.table("buildings").delete().eq("id", building_id).execute()

    # حذف من GeoJSON
    _remove_feature_from_geojson(mask_path, building_id)

    logger.info(f"delete: building={building_id} removed from DB + GeoJSON")
    return {"action": "delete", "building_id": building_id}


# ─────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────

async def apply_geometry_changes(
    image_id: str,
    user_id:  str,
    changes:  list,
) -> dict:
    """
    يطبق batch من التغييرات الهندسية (add/update/delete).
    كل تغيير يُعالج مستقلاً — الفشل في واحد لا يوقف الباقين.
    """
    # تحقق من ownership
    image_resp = (
        supabase.table("images")
        .select("id, user_id")
        .eq("id", image_id)
        .single()
        .execute()
    )
    if not image_resp.data:
        raise ValueError(f"Image {image_id} not found")
    if image_resp.data["user_id"] != user_id:
        raise PermissionError("Access denied")

    if not changes:
        raise ValueError("changes list is empty")

    if len(changes) > 100:
        raise ValueError("Too many changes in one request (max 100)")

    # جلب mask_path
    mask_path = _get_image_mask_path(image_id)
    if not mask_path:
        raise ValueError(f"No buildings GeoJSON found for image {image_id}")

    # dispatch handlers
    handlers = {
        "update": _handle_update,
        "add":    _handle_add,
        "delete": _handle_delete,
    }

    results  = []
    errors   = []

    for i, change in enumerate(changes):
        action = change.get("action")

        if action not in handlers:
            errors.append({
                "index":  i,
                "action": action,
                "error":  f"Unknown action '{action}' — must be update/add/delete",
            })
            continue

        try:
            result = await handlers[action](change, image_id, mask_path)
            results.append(result)

        except ValueError as e:
            logger.warning(f"change[{i}] {action} failed: {e}")
            errors.append({"index": i, "action": action, "error": str(e)})

        except Exception as e:
            logger.error(f"change[{i}] {action} unexpected error: {e}")
            errors.append({"index": i, "action": action, "error": "Internal error"})

    logger.info(
        f"apply_geometry_changes: image={image_id} | "
        f"applied={len(results)} | failed={len(errors)}"
    )

    return {
        "applied":  len(results),
        "failed":   len(errors),
        "results":  results,
        "errors":   errors,
    }