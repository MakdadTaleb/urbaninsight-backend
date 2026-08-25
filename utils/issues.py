import json
import logging

logger = logging.getLogger(__name__)

def _extract_building_ids_by_type(issues_raw: list) -> tuple:
    """
    يفرز الـ building_ids حسب نوع الـ issue، تحضيراً للـ batch fetch.
    """
    height_building_ids = [
        i["building_id"] for i in issues_raw
        if i["type"] in ("implausible_height", "no_shadow_found")
    ]
    function_building_ids = [
        i["building_id"] for i in issues_raw
        if i["type"] == "no_function_data"
    ]
    return height_building_ids, function_building_ids

def _count_issue_statuses(issues: list) -> tuple:
    """
    يحسب عدد الـ issues حسب الحالة: pending / resolved / ignored.
    """
    pending  = sum(1 for i in issues if i["status"] == "pending")
    resolved = sum(1 for i in issues if i["status"] == "resolved")
    ignored  = sum(1 for i in issues if i["status"] == "ignored")
    return pending, resolved, ignored

def _build_issues_list(issues_raw: list, heights_map: dict, functions_map: dict) -> list:
    """
    يبني قائمة الـ issues النهائية، مع إضافة الحقول الخاصة بكل نوع.
    """
    issues = []
    for i in issues_raw:
        try:
            
            building   = i.get("buildings") or {}
            resolution = i.get("resolution_value") or {}

             # ── parse resolution_value ──────────────────

            if isinstance(resolution, str):
                try:
                    resolution = json.loads(resolution)
                except (json.JSONDecodeError, TypeError):
                    resolution = {}
            elif resolution is None:
                resolution = {}   

            issue = {
                "issue_id":    i["id"],
                "fr":          i["fr"],
                "type":        i["type"],
                "status":      i["status"],
                "building_id": i["building_id"],
                "centroid_lat": building.get("centroid_lat"),
                "centroid_lng": building.get("centroid_lng"),
            }

            
            # بيانات إضافية حسب النوع
            if i["type"] == "low_detection_confidence":
                issue["detection_confidence"] = building.get("detection_confidence")
 
            elif i["type"] in ("implausible_height", "no_shadow_found"):
                issue["current_height_m"] = heights_map.get(i["building_id"])
 
            elif i["type"] == "ambiguous_shadow":
                issue["shadow_candidates"] = resolution.get("candidates", [])
 
            elif i["type"] == "no_function_data":
                issue["current_function"] = functions_map.get(i["building_id"])
 
            issues.append(issue)
 
        except Exception as e:
            logger.error(f"get_image_issues: failed to process issue {i.get('id')} | {e}")
            continue  # نكمل باقي الـ issues بدل ما نوقف كل شيء
 
    return issues