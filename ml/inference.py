import asyncio
from typing import Optional


# ============================================================
# FR-2 — YOLOv8 Building Detection
# ============================================================
async def detect_buildings(image_path: str) -> tuple[list, bytes]:
    """
    الموديل: YOLOv8-seg مدرب على SpaceNet
    بيرجع (buildings, output_image_bytes)
    """
    try:
        # TODO: uncomment لما يكون الموديل جاهز
        # from ultralytics import YOLO
        # model = YOLO("ml/weights/yolo_buildings.pt")
        # results = model(image_path)
        # buildings = parse_yolo_results(results)
        # output_image = results[0].plot()  # صورة مع bounding boxes

        # Mock مؤقت للتطوير
        buildings = [
            {
                "bbox_x": 100, "bbox_y": 150,
                "bbox_width": 80, "bbox_height": 60,
                "footprint_area": 320.0,
                "centroid_lat": 33.484,
                "centroid_lng": 36.275,
                "confidence": 0.92
            }
        ]
        output_image = None  # TODO: ترجع bytes لما يكون الموديل جاهز
        return buildings, output_image
    except Exception as e:
        print(f"⚠️ detect_buildings error: {str(e)}")
        return [], None


# ============================================================
# FR-3 — SAM Segmentation
# ============================================================
async def segment_buildings(image_id: str, buildings: list) -> bytes:
    """
    الموديل: SAM (Segment Anything Model)
    بيرجع output_image_bytes
    """
    try:
        # TODO: uncomment لما يكون الموديل جاهز
        # from segment_anything import SamPredictor, sam_model_registry
        # sam = sam_model_registry["vit_h"](checkpoint="ml/weights/sam.pth")
        # predictor = SamPredictor(sam)
        # masks = predictor.predict(...)
        # output_image = draw_masks(masks)

        # Mock مؤقت
        output_image = None  # TODO: ترجع bytes لما يكون الموديل جاهز
        return output_image
    except Exception as e:
        print(f"⚠️ segment_buildings error: {str(e)}")
        return None


# ============================================================
# FR-4 — SegFormer Land Use Classification
# ============================================================
async def classify_land_use(image_id: str) -> dict:
    """
    الموديل: SegFormer مدرب على LoveDA/DeepGlobe
    بيرجع dict مع output_image_bytes
    """
    try:
        # TODO: uncomment لما يكون الموديل جاهز
        # from transformers import SegformerForSemanticSegmentation
        # model = SegformerForSemanticSegmentation.from_pretrained("ml/weights/segformer")
        # result = model(image)
        # output_image = colorize_segmentation(result)

        # Mock مؤقت
        return {
            "built": 67.0,
            "green": 22.0,
            "open": 11.0,
            "mask_path": "",
            "output_image": None  # TODO: ترجع bytes لما يكون الموديل جاهز
        }
    except Exception as e:
        print(f"⚠️ classify_land_use error: {str(e)}")
        return {"built": 0, "green": 0, "open": 0, "mask_path": "", "output_image": None}


# ============================================================
# FR-5 — U-Net Shadow Detection + Height Estimation
# ============================================================
async def estimate_heights(image_id: str, buildings: list) -> tuple[list, bytes]:
    """
    الموديل: U-Net مدرب على AISD + S-EO
    الارتفاع = طول الظل × tan(زاوية الشمس)
    بيرجع (heights, output_image_bytes)
    """
    try:
        # TODO: uncomment لما يكون الموديل جاهز
        # import torch
        # from ml.segmentation import UNet
        # model = UNet()
        # model.load_state_dict(torch.load("ml/weights/unet_shadow.pth"))
        # shadows = model(image)
        # output_image = draw_shadows(shadows)

        # Mock مؤقت
        heights = []
        for b in buildings:
            heights.append({
                "building_id": b.get("id"),
                "shadow_length": 8.5,
                "height": 12.4,
                "floors": 4,
                "confidence_level": "high",
                "status": "completed"
            })
        output_image = None  # TODO: ترجع bytes لما يكون الموديل جاهز
        return heights, output_image
    except Exception as e:
        print(f"⚠️ estimate_heights error: {str(e)}")
        return [], None


# ============================================================
# FR-6 — OSM + KBS Function Classification
# ============================================================
async def classify_functions(image_id: str, buildings: list) -> tuple[list, bytes]:
    """
    OSM Overpass API + KBS Classifier
    بيرجع (functions, output_image_bytes)
    """
    try:
        from ml.OSM.fetcher import fetch_osm_buildings
        from ml.OSM.classifier import classify_building, detect_granularity

        functions = []

        for b in buildings:
            lat = b.get("centroid_lat", 0)
            lng = b.get("centroid_lng", 0)

            offset = 0.0005
            osm_data = fetch_osm_buildings(
                south=lat - offset,
                west=lng - offset,
                north=lat + offset,
                east=lng + offset
            )

            function = "residential"
            confidence = 0.70
            reason = "No OSM data — default residential"

            if osm_data:
                elements = osm_data.get("elements", [])
                if elements:
                    tags = elements[0].get("tags", {})
                    cls, reason = classify_building(tags)
                    cls = detect_granularity(tags, cls)

                    class_map = {
                        "commercial":       ("commercial", 0.90),
                        "educational":      ("educational", 0.90),
                        "industrial":       ("industrial", 0.88),
                        "medical":          ("health", 0.90),
                        "office":           ("commercial", 0.85),
                        "religious":        ("civic", 0.85),
                        "civic":            ("civic", 0.85),
                        "transport":        ("transport", 0.85),
                        "residential":      ("residential", 0.85),
                        "residential_unit": ("residential", 0.80),
                        "unknown":          ("residential", 0.60),
                    }

                    function, confidence = class_map.get(
                        cls, ("residential", 0.70)
                    )

            # إذا confidence < 60% → HITL
            if confidence < 0.60:
                await create_hitl_issue(
                    image_id=image_id,
                    building_id=b.get("id"),
                    fr="FR-6",
                    issue_type="low_function_confidence"
                )

            functions.append({
                "building_id": b.get("id"),
                "function": function,
                "confidence": confidence,
                "reason": reason
            })

        output_image = None  # TODO: ترجع bytes لما يكون الموديل جاهز
        return functions, output_image

    except Exception as e:
        print(f"⚠️ classify_functions error: {str(e)}")
        return [], None


# ============================================================
# FR-9 — Phi-3 Mini LLM Text Analysis
# ============================================================
async def generate_text_analysis(metrics: dict) -> str:
    """
    الموديل: Phi-3 Mini (Text Only)
    مدخلات: أرقام فقط من FR-3,4,5,8
    """
    try:
        # TODO: uncomment لما يكون الموديل جاهز
        # from transformers import AutoModelForCausalLM, AutoTokenizer
        # model = AutoModelForCausalLM.from_pretrained("ml/weights/phi3-mini")

        total = metrics.get("total_buildings", 0)
        avg_h = metrics.get("avg_height", 0)
        far = metrics.get("FAR", 0)
        pop = metrics.get("population_estimate", 0)

        return (
            f"Urban analysis detected {total} buildings with an average height of {avg_h:.1f}m. "
            f"The Floor Area Ratio (FAR) is {far:.2f} — source: FR-8. "
            f"Estimated population: {pop} residents. "
            f"The area shows {'high' if far > 2 else 'moderate'} urban density."
        )
    except Exception as e:
        print(f"⚠️ generate_text_analysis error: {str(e)}")
        return "Text analysis unavailable."


# ============================================================
# Helper — HITL Issue Creator
# ============================================================
async def create_hitl_issue(
    image_id: str,
    building_id: Optional[str],
    fr: str,
    issue_type: str
):
    try:
        from utils.supabase_client import supabase
        supabase.table("hitl_issues").insert({
            "image_id": image_id,
            "building_id": building_id,
            "fr": fr,
            "type": issue_type,
            "status": "pending"
        }).execute()
    except Exception as e:
        print(f"⚠️ create_hitl_issue error: {str(e)}")