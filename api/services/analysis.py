import json
import logging
from affine import Affine
from ml.yolo.runner import run_yolo
from repositories.lands_repository import save_land_use_results
from utils.supabase_client import supabase
from utils.storage import upload_geojson, download_file
from utils.geo import load_image_array
from repositories.buildings_repository import insert_building_from_accumulator
from repositories.images_repository import get_image_by_id_internal, update_image_status, update_image_status
from ml.segformer.runner import run_land_use, mask_to_geojson, compute_land_use_areas
import numpy as np
import asyncio


logger = logging.getLogger(__name__)

async def process_image(image_id: str):
    try:
        await update_image_status(image_id, "processing", progress=10)

        image_bytes, image_raw, meta = await _prepare_pipeline_data(image_id)

        # buildings, land_use_result = await asyncio.gather(
        #     run_building_detection(image_id, image_raw, meta),
        #     run_land_use_segmentation(image_id, image_raw, meta),
        # )
        # buildings = await run_building_detection(image_id, image_raw, meta),

        await run_land_use_segmentation(image_id, image_raw, meta),

        await update_image_status(image_id, "processing", progress=45)

        # FR-5, FR-6, FR-8 لاحقاً...

        # issues = collect_hitl_issues(buildings)
        # if issues:
        #     await _save_hitl_issues(image_id, issues)
        #     await update_image_status(image_id, "needs_review", progress=100)
        # else:
        #     await update_image_status(image_id, "completed", progress=100)

    except Exception as e:
        logger.error(f"process_image error: {e}")
        await update_image_status(image_id, "failed", progress=0)



async def run_building_detection(
    image_id:    str,
    image_bytes: bytes,
    meta:        dict,
) -> list:
    """
    FR-2 + FR-3 — YOLOv8-seg
    يرجع buildings list (Accumulator Pattern)
    """

    # 1. inference + merge + build accumulators
    buildings = run_yolo(image_bytes, meta)
    logger.info(f"run_building_detection: {len(buildings)} buildings for image {image_id}")

    # 2. حفظ كل مبنى في DB + رفع GeoJSON على Storage
    for building in buildings:

        # رفع mask_geojson على Storage
        geojson_bytes = json.dumps(building["mask_geojson"]).encode("utf-8")
        mask_path = await upload_geojson(
            f"masks/buildings/{building['building_id']}.geojson",
            geojson_bytes
        )

        # حفظ المسار في الـ accumulator
        building["mask_path"] = mask_path

        # حفظ في DB
        await insert_building_from_accumulator(image_id, building)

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
    geojson       = mask_to_geojson(land_use_result["land_use_mask"], meta["transform"])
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





async def run_function_classification(image_id: str, buildings: list) -> str:
    """FR-6 — KBS — بيرجع output_path"""
    try:
        from ml.inference import classify_functions
        from utils.storage import upload_model_output

        functions, output_image = await classify_functions(image_id, buildings)

        for f in functions:
            supabase.table("building_functions").insert({
                "building_id": f["building_id"],
                "function": f["function"],
                "confidence": f["confidence"],
                "classification_reason": f["reason"],
                "status": "active"
            }).execute()

        if output_image:
            return await upload_model_output(output_image, image_id, "kbs")
        return ""
    except Exception as e:
        print(f"⚠️ run_function_classification error: {str(e)}")
        return ""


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


async def run_density_metrics(image_id: str):
    """FR-8 — Rule-Based Density Metrics"""
    try:
        buildings = supabase.table("buildings").select(
            "*, building_heights(*), building_functions(*)"
        ).eq("image_id", image_id).execute()

        data = buildings.data if buildings.data else []
        total_buildings = len(data)

        total_floor_area = sum(
            b["footprint_area"] * (b["building_heights"][0]["floors"] if b.get("building_heights") else 1)
            for b in data
        )
        avg_height = sum(
            b["building_heights"][0]["height"] if b.get("building_heights") else 0
            for b in data
        ) / total_buildings if total_buildings > 0 else 0

        avg_floors = sum(
            b["building_heights"][0]["floors"] if b.get("building_heights") else 0
            for b in data
        ) / total_buildings if total_buildings > 0 else 0

        land_use = supabase.table("land_use_results").select(
            "built_percentage"
        ).eq("image_id", image_id).single().execute()

        built_area = land_use.data["built_percentage"] if land_use.data else 0
        far = total_floor_area / built_area if built_area > 0 else 0
        population_estimate = int(total_floor_area / 25)

        function_dist = {}
        for b in data:
            if b.get("building_functions"):
                fn = b["building_functions"][0]["function"]
                function_dist[fn] = function_dist.get(fn, 0) + 1

        supabase.table("analysis_metrics").insert({
            "image_id": image_id,
            "total_buildings": total_buildings,
            "avg_height": avg_height,
            "avg_floors": avg_floors,
            "total_floor_area": total_floor_area,
            "FAR": far,
            "population_estimate": population_estimate,
            "function_distribution": function_dist
        }).execute()

    except Exception as e:
        print(f"⚠️ run_density_metrics error: {str(e)}")


async def run_text_analysis(image_id: str):
    """FR-9 — Phi-3 Mini LLM Text Analysis"""
    try:
        from ml.inference import generate_text_analysis
        metrics = supabase.table("analysis_metrics").select(
            "*"
        ).eq("image_id", image_id).single().execute()

        text = await generate_text_analysis(metrics.data)

        supabase.table("analysis_metrics").update({
            "textual_analysis": text
        }).eq("image_id", image_id).execute()

    except Exception as e:
        print(f"⚠️ run_text_analysis error: {str(e)}")


async def _prepare_pipeline_data(image_id: str) -> tuple[bytes, dict]:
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
        "gsd":                    image["gsd"] * 111_320,
        "crs":                    image["crs"],
        "transform":              Affine(*image["transform"]),
        "sun_azimuth":            image.get("sun_azimuth"),
        "sun_elevation":          image.get("sun_elevation"),
        "skip_height_estimation": image.get("skip_height_estimation", False),
    }
    return image_bytes, image_array, meta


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
        if b["detection_confidence"] < 0.60:
            issues.append({
                "building_id": bid,
                "fr":          "FR-2",
                "type":        "low_detection_confidence",
            })

        # FR-5 — shadow status (يُضاف لاحقاً)
        if b.get("shadow_status") == "not_found":
            issues.append({
                "building_id": bid,
                "fr":          "FR-5",
                "type":        "no_shadow_found",
            })
        elif b.get("shadow_status") == "ambiguous":
            issues.append({
                "building_id": bid,
                "fr":          "FR-5",
                "type":        "ambiguous_shadow",
            })
        elif b.get("shadow_status") == "implausible":
            issues.append({
                "building_id": bid,
                "fr":          "FR-5",
                "type":        "implausible_height",
                "current_height": b.get("height_m"),
            })

        # FR-6 — ثقة وظيفة منخفضة
        if b.get("function_confidence", 1.0) < 0.60:
            issues.append({
                "building_id": bid,
                "fr":          "FR-6",
                "type":        "low_function_confidence",
            })

    return issues