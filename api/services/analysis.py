import json
import asyncio
import json
import logging
from typing import Optional
from affine import Affine
from api.services.calculator import DensityMetrics, compute_density_metrics
from ml.llm.analyzer import UrbanAnalysisResult
from ml.yolo.runner import run_yolo
from repositories.analysis_metrics_repository import save_analysis_metrics
from repositories.analysis_metrics_repository import save_analysis_metrics
from repositories.lands_repository import save_land_use_results
from utils.supabase_client import supabase
from utils.storage import upload_geojson, download_file
from utils.geo import load_image_array
from repositories.buildings_repository import insert_building_from_accumulator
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
logger = logging.getLogger(__name__)



async def run_building_detection(
    image_id:    str,
    image_bytes: bytes,     # ← كانت image_raw: np.ndarray
    meta:        dict,
) -> list:
    buildings = run_yolo(image_bytes, meta) 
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
        await insert_building_from_accumulator(image_id, building)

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
        built_m2         = areas["built_m2"],
        green_m2         = areas["green_m2"],
        open_m2          = areas["open_m2"],
        mask_path        = mask_path,
    )

    logger.info(
        f"FR-4 done: built={land_use_result['built_percentage']}% ({areas['built_m2']}m²) | "
        f"green={land_use_result['green_percentage']}% ({areas['green_m2']}m²) | "
        f"open={land_use_result['open_percentage']}% ({areas['open_m2']}m²)"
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

        # حفظ بـ DB — فقط لو فيه نتيجة (found أو implausible)
        if result.height_m is not None:
            await update_building_height(
                building_id       = bid,
                shadow_length     = result.shadow_length_m,
                height            = result.height_m,
                floors            = result.floors,
                confidence_level  = result.height_confidence,
                status            = result.shadow_status,
            )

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

    geojson = run_osm_classification(south, west, north, east)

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

    for b in buildings:
        await update_building_function(
            building_id            = b["building_id"],
            function                = b["function"] or "unknown",
            classification_reason   = b["classification_reason"],
            classification_source   = b["classification_source"],
            source_osm_id            = b["source_osm_id"],
            match_distance_m         = b["match_distance_m"],
        )

    matched = sum(1 for b in buildings if b["function"] is not None)
    logger.info(f"FR-6 complete: {matched}/{len(buildings)} buildings matched to OSM")
    return buildings

async def save_analysis_outputs(image_id: str, buildings: list, osm_data: dict):
    """حفظ CSV + JSON مربوطين باليوزر عبر image_id"""
    try:
        import csv
        import json
        import io
        from utils.storage import upload_file

        # JSON من OSM
        osm_bytes = json.dumps(osm_data, ensure_ascii=False, indent=2).encode("utf-8")
        osm_path = await upload_file(osm_bytes, f"{image_id}_osm.json", "application/json")

        # CSV المباني
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=[
            "building_id", "centroid_lat", "centroid_lng",
            "footprint_area", "height", "floors",
            "function", "confidence", "reason"
        ])
        writer.writeheader()
        for b in buildings:
            height_data = b.get("building_heights", [{}])
            fn_data = b.get("building_functions", [{}])
            writer.writerow({
                "building_id":    b.get("id", ""),
                "centroid_lat":   b.get("centroid_lat", ""),
                "centroid_lng":   b.get("centroid_lng", ""),
                "footprint_area": b.get("footprint_area", ""),
                "height":         height_data[0].get("height", "") if height_data else "",
                "floors":         height_data[0].get("floors", "") if height_data else "",
                "function":       fn_data[0].get("function", "") if fn_data else "",
                "confidence":     fn_data[0].get("confidence", "") if fn_data else "",
                "reason":         fn_data[0].get("classification_reason", "") if fn_data else "",
            })
        csv_bytes = csv_buffer.getvalue().encode("utf-8")
        csv_path = await upload_file(csv_bytes, f"{image_id}_buildings.csv", "text/csv")

        supabase.table("images").update({
            "osm_json_path": osm_path,
            "csv_path": csv_path,
        }).eq("id", image_id).execute()

        print(f"✅ Outputs saved for image {image_id}")

    except Exception as e:
        print(f"⚠️ save_analysis_outputs error: {str(e)}")

async def run_density_metrics(
    image_id:     str,
    buildings:    list,
    land_use_result: Optional[dict] = None,
) -> DensityMetrics:
    """
    FR-8 orchestrator — يحسب ويحفظ مؤشرات الكثافة.
    يُستدعى بعد FR-5 (لأنه يحتاج floors).
    """
 
    # built_area_m2 من نتيجة FR-4 لو متوفرة
    built_area_m2 = land_use_result.get("built_m2") if land_use_result else None
 
    metrics = compute_density_metrics(
        buildings     = buildings,
        built_area_m2 = built_area_m2,
    )
 
    await save_analysis_metrics(image_id, metrics)
 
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
    يرجع (image_bytes, meta)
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
    return image_bytes, image_array, meta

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
    for issue in issues:
        supabase.table("hitl_issues").insert({
            "image_id":    image_id,
            "building_id": issue.get("building_id"),
            "fr":          issue["fr"],
            "type":        issue["type"],
            "status":      "pending",
        }).execute()



def collect_hitl_issues(buildings: list) -> list:
    issues = []
    for b in buildings:
        bid = b["building_id"]

        # FR-2 — ثقة منخفضة
        conf = b.get("detection_confidence")
        if conf is not None and conf < 0.60:
            issues.append({
                "building_id": bid,
                "fr":          "FR-2",
                "type":        "low_detection_confidence",
            })

        # FR-5 — shadow status
        shadow = b.get("shadow_status")
        if shadow == "not_found":
            issues.append({
                "building_id": bid,
                "fr":          "FR-5",
                "type":        "no_shadow_found",
            })
        elif shadow == "ambiguous":
            issues.append({
                "building_id": bid,
                "fr":          "FR-5",
                "type":        "ambiguous_shadow",
                "candidates":  b.get("shadow_candidates"),
            })
        elif shadow == "implausible":
            issues.append({
                "building_id": bid,
                "fr":          "FR-5",
                "type":        "implausible_height",
                "current_height": b.get("height_m"),
            })

        # FR-6 — ثقة وظيفة منخفضة
        if b.get("classification_source") in ("statistical_default", "no_data"):
            issues.append({
                "building_id": bid,
                "fr":          "FR-6",
                "type":        "low_function_confidence",
            })

    return issues


def _safe_avg(buildings: list, field: str) -> Optional[float]:
    """متوسط field من قائمة المباني مع تجاهل None."""
    values = [b.get(field) for b in buildings if b.get(field) is not None]
    return round(sum(values) / len(values), 2) if values else None


async def process_image(image_id: str):
    """المنسّق الرئيسي — بيتشغل من analysis_worker.py::process_image_task."""
    try:
        await update_image_status(image_id, "processing", progress=10)

        image_bytes, image_raw, meta = await _prepare_pipeline_data(image_id)

        # FR-2/3 (YOLO) و FR-4 (SegFormer) بالتوازي
        buildings, land_use_result = await asyncio.gather(
            run_building_detection(image_id, image_bytes, meta),
            run_land_use_segmentation(image_id, image_raw, meta),
        )
        await update_image_status(image_id, "processing", progress=55)

        # FR-5 — Shadow Detection + Ray Casting
        buildings = await run_shadow_and_height(
            image_raw = image_raw,
            buildings = buildings,
            meta      = meta,
        )
        await update_image_status(image_id, "processing", progress=70)

        # FR-6 — تصنيف الوظيفة عبر OSM
        buildings = await run_function_classification(
            image_id    = image_id,
            buildings   = buildings,
            image_array = image_raw,
            meta        = meta,
        )
        await update_image_status(image_id, "processing", progress=80)

        # FR-8 — مؤشرات الكثافة (بعد FR-5 لأنها بتحتاج floors)
        density_metrics = await run_density_metrics(
            image_id        = image_id,
            buildings       = buildings,
            land_use_result = land_use_result,
        )
        await update_image_status(image_id, "processing", progress=90)

        # FR-9 — تحليل نصي بالـ LLM (بعد FR-8 لأنها بتحتاج كل النتائج)
        await run_llm_analysis(
            image_id        = image_id,
            buildings       = buildings,
            land_use_result = land_use_result,
            density_metrics = density_metrics,
        )

        # جمع مشاكل الـ HITL + تحديد الحالة النهائية
        issues = collect_hitl_issues(buildings)
        if issues:
            await _save_hitl_issues(image_id, issues)
            await update_image_status(image_id, "needs_review", progress=100)
        else:
            await update_image_status(image_id, "completed", progress=100)

    except Exception as e:
        logger.error(f"process_image error: {e}")
        await update_image_status(image_id, "failed", progress=0)