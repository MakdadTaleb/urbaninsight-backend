import json
import asyncio
import json
import logging
from typing import Optional
from affine import Affine
from api.services.calculator import DensityMetrics, compute_building_population, compute_density_metrics
from api.services.compute_population import _enrich_buildings_with_population, _save_population_heatmap_geojson
from ml.llm.analyzer import UrbanAnalysisResult
from ml.yolo.runner import run_yolo
from repositories.analysis_metrics_repository import save_analysis_metrics
from repositories.analysis_metrics_repository import save_analysis_metrics
from repositories.lands_repository import save_land_use_results
from utils.supabase_client import supabase
from utils.storage import upload_geojson, download_file
from utils.geo import load_image_array
from repositories.buildings_repository import insert_building_from_accumulator, insert_building_functions_batch, insert_building_heights_batch, insert_buildings_batch
from repositories.images_repository import get_image_by_id_internal, update_image_status, update_image_status
from ml.segformer.runner import run_land_use, mask_to_geojson, compute_land_use_areas
from ml.unet.runner import run_shadow_detection
from ml.ray_casting.height_estimator import process_buildings_height
from ml.unet.pipeline import ShadowPipeline
from repositories.buildings_repository import update_building_height
import numpy as np
from ml.llm.analyzer import UrbanAnalysisInput, analyze_urban_area
from repositories.analysis_metrics_repository import save_textual_analysis
from ml.OSM.pipeline import run_osm_classification, match_buildings_to_osm
from repositories.buildings_repository import update_building_function
from rasterio.transform import array_bounds
from pyproj import Transformer

THRESHOLD_LOW_DETECTION_CONFIDENCE = 0.40

logger = logging.getLogger(__name__)



async def run_building_detection(
    image_id:    str,
    image_raw:   np.ndarray,     
    meta:        dict,
) -> list:
    buildings = run_yolo(image_raw, meta) 
    logger.info(f"run_building_detection: {len(buildings)} buildings for image {image_id}")

    # ملف GeoJSON واحد لكل الصورة — geometry فقط + building_id
    feature_collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry":   b["mask_geojson"],
                "properties": {"building_id": b["building_id"]},
            }
            for b in buildings
        ]
    }

    geojson_bytes = json.dumps(feature_collection).encode("utf-8")
    buildings_geojson_path = await upload_geojson(
        f"masks/buildings/{image_id}.geojson",
        geojson_bytes,
    )

    # حفظ كل مبنى بالـ DB
    for building in buildings:
        building["mask_path"] = buildings_geojson_path

    await insert_buildings_batch(image_id, buildings)

    await update_image_status(image_id, "processing", progress=45)

    return buildings


async def run_land_use_segmentation(
    image_id:  str,
    image_raw: np.ndarray,
    meta:      dict,
) -> dict:
    """
    FR-4 orchestrator — يستدعي فقط، لا يحسب ولا يخزن مباشرة.
    """

    # 1. inference
    land_use_result = run_land_use(image_raw)

    # 2. حساب المساحات
    areas = compute_land_use_areas(
        mask             = land_use_result["land_use_mask"],
        built_percentage = land_use_result["built_percentage"],
        green_percentage = land_use_result["green_percentage"],
        open_percentage  = land_use_result["open_percentage"],
        road_percentage  = land_use_result["road_percentage"],   # ← جديد
        gsd              = meta["gsd"],
    )

    # 3. تحويل mask → GeoJSON
    geojson       = mask_to_geojson(land_use_result["land_use_mask"], meta["transform"], crs=meta["crs"] )
    geojson_bytes = json.dumps(geojson).encode("utf-8")
    mask_path     = await upload_geojson(f"masks/landuse/{image_id}.geojson", geojson_bytes)

    # 4. حفظ بالـ DB
    await save_land_use_results(
        image_id         = image_id,
        built_percentage = land_use_result["built_percentage"],
        green_percentage = land_use_result["green_percentage"],
        open_percentage  = land_use_result["open_percentage"],
        road_percentage  = land_use_result["road_percentage"],   # ← جديد
        built_m2         = areas["built_m2"],
        green_m2         = areas["green_m2"],
        open_m2          = areas["open_m2"],
        road_m2          = areas["road_m2"],                     # ← جديد
        mask_path        = mask_path,
    )

    logger.info(
        f"FR-4 done: built={land_use_result['built_percentage']}% ({areas['built_m2']}m²) | "
        f"green={land_use_result['green_percentage']}% ({areas['green_m2']}m²) | "
        f"open={land_use_result['open_percentage']}% ({areas['open_m2']}m²) | "
        f"road={land_use_result['road_percentage']}% ({areas['road_m2']}m²)"    # ← جديد
    )

    # 5. أرجع كل شيء للـ pipeline (mask يبقى بالـ memory لـ FR-6)
    return {**land_use_result, **areas, "mask_path": mask_path}


async def run_shadow_and_height(
    image_raw: np.ndarray,
    buildings:  list,
    meta:       dict,
) -> list:

    image_uint8 = _percentile_normalize(image_raw)

    # ── 1. Shadow Detection ───────────────────────────────────
    shadow_result = run_shadow_detection(image_uint8)

    logger.info(
        f"FR-5 shadow: {len(shadow_result.shadow_objects)} objects | "
        f"{shadow_result.inference_time_ms:.0f}ms"
    )

    
    # ── 2. Ray Casting → height لكل مبنى ─────────────────────
    height_results = process_buildings_height(
        buildings         = buildings,
        shadow_mask       = shadow_result.binary_mask,
        sun_azimuth_deg   = meta["sun_azimuth"],
        sun_elevation_deg = meta["sun_elevation"],
        gsd               = meta["gsd"],
        skip_estimation   = meta.get("skip_height_estimation", False),
    )

    # ── 3. تحديث Accumulator + حفظ بـ DB ─────────────────────
    height_map = {r.building_id: r for r in height_results}
    heights_to_save = []

    for building in buildings:
        bid    = building["building_id"]
        result = height_map.get(bid)

        if result is None:
            # مبنى ما وصله ray casting (mask فشل مثلاً)
            building["shadow_status"]     = "not_found"
            building["height_m"]          = None
            building["shadow_length_m"]   = None
            building["floors"]            = None
            building["height_confidence"] = None
            continue

        # تحديث Accumulator
        building["shadow_status"]     = result.shadow_status
        building["height_m"]          = result.height_m
        building["shadow_length_m"]   = result.shadow_length_m
        building["floors"]            = result.floors
        building["height_confidence"] = result.height_confidence
        building["shadow_candidates"] = result.shadow_candidates  

        if result.height_m is not None:
            heights_to_save.append({
                "building_id":     bid,
                "shadow_length":   result.shadow_length_m,
                "height":          result.height_m,
                "floors":          result.floors,
                "confidence_level": result.height_confidence,
                "status":          result.shadow_status,
            })

        # ── batch insert ──
    await insert_building_heights_batch(heights_to_save)

    found      = sum(1 for b in buildings if b.get("shadow_status") == "found")
    not_found  = sum(1 for b in buildings if b.get("shadow_status") == "not_found")
    skipped    = sum(1 for b in buildings if b.get("shadow_status") == "skipped")
    ambiguous  = sum(1 for b in buildings if b.get("shadow_status") == "ambiguous")
    implausible= sum(1 for b in buildings if b.get("shadow_status") == "implausible")

    logger.info(
        f"FR-5 complete: found={found} | not_found={not_found} | "
        f"ambiguous={ambiguous} | implausible={implausible} | "
        f"skipped={skipped} | total={len(buildings)}"
    )

    return buildings


async def run_function_classification(
    image_id: str,
    buildings: list,
    image_array: np.ndarray,
    meta: dict,
) -> list:
    """FR-6 — يصنّف وظيفة كل بناية بمقارنة إحداثياتها مع عناصر OSM."""
    height, width = image_array.shape[:2]
    west, south, east, north = array_bounds(height, width, meta["transform"])

    crs = meta.get("crs")
    if crs and crs.upper() not in ("EPSG:4326", "WGS84", "OGC:CRS84"):
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        west, south = transformer.transform(west, south)
        east, north = transformer.transform(east, north)

    geojson = await asyncio.to_thread(
        run_osm_classification, south, west, north, east
    )

    if geojson is None:
        logger.warning(f"FR-6: OSM fetch failed for image {image_id}")
        for b in buildings:
            b["function"] = None
            b["classification_reason"] = "OSM fetch failed"
            b["classification_source"] = "no_data"
            b["source_osm_id"] = None
            b["match_distance_m"] = None
        return buildings

    buildings = match_buildings_to_osm(buildings, geojson["features"])

    rows = [
    {
        "building_id":           b["building_id"],
        "function":              b["function"] or "unknown",
        "classification_reason": b["classification_reason"],
        "classification_source": b["classification_source"],
        "source_osm_id":         b["source_osm_id"],
        "match_distance_m":      b["match_distance_m"],
        "status":                "auto",
    }
    for b in buildings
    ]
    await insert_building_functions_batch(rows)

    matched = sum(1 for b in buildings if b["function"] is not None)
    logger.info(f"FR-6 complete: {matched}/{len(buildings)} buildings matched to OSM")
    return buildings


async def run_density_metrics(
    image_id:        str,
    buildings:       list,
    land_use_result: Optional[dict] = None,
) -> DensityMetrics:
    """
    FR-8 orchestrator — يحسب ويحفظ مؤشرات الكثافة.
    يُستدعى بعد FR-5 (floors) وبعد FR-6 (function).
    """

    # 1. إثراء الـ accumulator بكثافة سكانية لكل مبنى
    buildings = _enrich_buildings_with_population(buildings)

    # 2. حساب مؤشرات المنطقة الكلية
    built_area_m2 = land_use_result.get("built_m2") if land_use_result else None
    metrics = compute_density_metrics(
        buildings     = buildings,
        built_area_m2 = built_area_m2,
    )

    # 3. حفظ المؤشرات في DB
    await save_analysis_metrics(image_id, metrics)

    # 4. توليد وحفظ heatmap GeoJSON في Storage
    try:
        await _save_population_heatmap_geojson(image_id, buildings)
    except Exception as e:
        logger.warning(f"population heatmap GeoJSON failed (non-critical): {e}")

    logger.info(
        f"FR-8 done: FAR={metrics.far} | "
        f"population≈{metrics.population_estimate} | "
        f"total_floor_area={metrics.total_floor_area_m2}m²"
    )

    return metrics


async def run_llm_analysis(
    image_id:        str,
    buildings:       list,
    land_use_result: Optional[dict],
    density_metrics, # DensityMetrics object
) -> UrbanAnalysisResult:
    """
    FR-9 orchestrator — يبني المدخلات ويستدعي اللـ LLM.
    يُستدعى بعد FR-8 (يحتاج كل النتائج السابقة).
    """

 
    # بناء المدخلات من كل الـ FRs
    input_data = UrbanAnalysisInput(
        total_buildings       = density_metrics.total_buildings,
        avg_footprint_m2      = _safe_avg(buildings, "footprint_area_m2"),
        built_percentage      = land_use_result.get("built_percentage") if land_use_result else None,
        green_percentage      = land_use_result.get("green_percentage") if land_use_result else None,
        open_percentage       = land_use_result.get("open_percentage")  if land_use_result else None,
        built_m2              = land_use_result.get("built_m2")         if land_use_result else None,
        green_m2              = land_use_result.get("green_m2")         if land_use_result else None,
        avg_height_m          = density_metrics.avg_height_m,
        avg_floors            = density_metrics.avg_floors,
        far                   = density_metrics.far,
        total_floor_area_m2   = density_metrics.total_floor_area_m2,
        population_estimate   = density_metrics.population_estimate,
        function_distribution = density_metrics.function_distribution,
    )
 
    result = await analyze_urban_area(input_data)
 
    # حفظ النص بالـ DB
    await save_textual_analysis(image_id, result)
 
    return result


async def _prepare_pipeline_data(image_id: str) -> tuple[bytes, np.ndarray, dict]:
    """
    يجلب الصورة من Storage ويبني الـ meta من DB.
    يرجع (image_bytes, image_array, meta)
    """

    image = await get_image_by_id_internal(image_id)
    if not image:
        raise Exception(f"Image {image_id} not found")

    image_bytes = await download_file(image["image_path"])
    image_array = load_image_array(image_bytes)

    meta = {
        "gsd":                    image["gsd"],
        "crs":                    image["crs"],
        "transform":              Affine(*image["transform"]),
        "sun_azimuth":            image.get("sun_azimuth"),
        "sun_elevation":          image.get("sun_elevation"),
        "skip_height_estimation": image.get("skip_height_estimation", False),
    }
    return image_array, meta


async def _prepare_meta_only(image_id: str) -> dict:
    """
    يجلب الـ meta من DB فقط بدون تنزيل الملف.
    يُستخدم عندما تكون image_bytes و image_array ممررة مباشرة.
    """
    image = await get_image_by_id_internal(image_id)
    if not image:
        raise Exception(f"Image {image_id} not found")

    return {
        "gsd":                    image["gsd"],
        "crs":                    image["crs"],
        "transform":              Affine(*image["transform"]),
        "sun_azimuth":            image.get("sun_azimuth"),
        "sun_elevation":          image.get("sun_elevation"),
        "skip_height_estimation": image.get("skip_height_estimation", False),
    }


def _percentile_normalize(img: np.ndarray) -> np.ndarray:
    """float32 خام → uint8 مع استثناء nodata."""
    if img.dtype == np.uint8:
        return img
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[2]):
        band    = img[:, :, i]
        nonzero = band[band > 0]
        if nonzero.size == 0:
            out[:, :, i] = 0
            continue
        p2, p98 = np.percentile(nonzero, (2, 98))
        out[:, :, i] = np.clip((band - p2) / max(p98 - p2, 1e-6) * 255, 0, 255)
    return out.astype(np.uint8)


async def _save_hitl_issues(image_id: str, issues: list) -> None:

    if not issues:
        return

    rows = []
    for issue in issues:
        # بيانات إضافية حسب النوع
        resolution_value = {}

        if issue["type"] == "ambiguous_shadow":
            resolution_value["candidates"] = issue.get("candidates", [])
        elif issue["type"] == "implausible_height":
            resolution_value["current_height"] = issue.get("current_height")

        rows.append({
            "image_id":         image_id,
            "building_id":      issue.get("building_id"),
            "fr":               issue["fr"],
            "type":             issue["type"],
            "status":           "pending",
            "resolution_value": resolution_value or None,
        })

        # ── batch insert ──
    supabase.table("hitl_issues").insert(rows).execute()

    logger.info(f"_save_hitl_issues: {len(rows)} issues saved")


def collect_hitl_issues(buildings: list) -> list:
    issues = []
    for b in buildings:
        bid = b["building_id"]

        # FR-2 — ثقة كشف منخفضة
        conf = b.get("detection_confidence")
        if conf is not None and conf < THRESHOLD_LOW_DETECTION_CONFIDENCE:
            issues.append({
                "building_id": bid,
                "fr":          "FR-2",
                "type":        "low_detection_confidence",
            })

        # FR-5 — shadow status
        shadow = b.get("shadow_status")

        if shadow == "implausible":
            issues.append({
                "building_id":    bid,
                "fr":             "FR-5",
                "type":           "implausible_height",
                "current_height": b.get("height_m"),
            })
        
        elif shadow == "not_found":
            issues.append({
                "building_id":    bid,
                "fr":             "FR-5",
                "type":           "no_shadow_found",
                "current_height": b.get("height_m"),  # None لو not_found
            })
        
        elif shadow == "ambiguous":
            issues.append({
                "building_id": bid,
                "fr":          "FR-5",
                "type":        "ambiguous_shadow",
                "candidates":  b.get("shadow_candidates", []),
            })

        # FR-6 — ما فيه وظيفة من OSM
        if b.get("classification_source") == "no_data":
            issues.append({
                "building_id": bid,
                "fr":          "FR-6",
                "type":        "no_function_data",
            })

    return issues


def _safe_avg(buildings: list, field: str) -> Optional[float]:
    """متوسط field من قائمة المباني مع تجاهل None."""
    values = [b.get(field) for b in buildings if b.get(field) is not None]
    return round(sum(values) / len(values), 2) if values else None
