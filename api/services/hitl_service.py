# ═══════════════════════════════════════════════════════════
# api/services/hitl_service.py
# ═══════════════════════════════════════════════════════════

from __future__ import annotations

import logging
import math
from typing import Optional
from repositories.buildings_repository import delete_building
from utils.supabase_client import supabase
from api.services.analysis import (
    run_density_metrics,
    run_llm_analysis,
)
from repositories.images_repository import get_image_by_id_internal
logger = logging.getLogger(__name__)

FLOOR_HEIGHT_M = 3.0


# ─────────────────────────────────────────────────────────
# GET issues
# ─────────────────────────────────────────────────────────

async def get_image_issues(image_id: str, user_id: str) -> dict:
    """
    يجلب كل HITL issues لصورة معينة مع بيانات المبنى لكل issue.
    يتحقق من ownership.
    """
    try:
        # تحقق من ownership
        image_resp = (
            supabase.table("images")
            .select("id, user_id, status")
            .eq("id", image_id)
            .single()
            .execute()
        )
        if not image_resp or not image_resp.data:
            raise ValueError(f"Image {image_id} not found")
        if image_resp.data["user_id"] != user_id:
            raise PermissionError("Access denied")

    except ValueError:
        raise
    except PermissionError:
        raise
    except Exception as e:
        logger.error(f"get_image_issues: ownership check failed | {e}")
        raise ValueError(f"Failed to verify image ownership: {e}")

    try:
        # جلب الـ issues مع بيانات المبنى
        issues_resp = (
            supabase.table("hitl_issues")
            .select(
                "id, fr, type, status, building_id, resolution_value, "
                "buildings(centroid_lat, centroid_lng, detection_confidence)"
            )
            .eq("image_id", image_id)
            .order("created_at")
            .execute()
        )
        issues_raw = issues_resp.data or []

    except Exception as e:
        logger.error(f"get_image_issues: failed to fetch issues | image={image_id} | {e}")
        raise RuntimeError(f"Failed to fetch HITL issues: {e}")

    issues = []
    for i in issues_raw:
        try:
            building   = i.get("buildings") or {}
            resolution = i.get("resolution_value") or {}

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
                try:
                    height_resp = (
                        supabase.table("building_heights")
                        .select("height")
                        .eq("building_id", i["building_id"])
                        .maybe_single()
                        .execute()
                    )
                    issue["current_height_m"] = (
                        height_resp.data.get("height")
                        if height_resp and height_resp.data
                        else None
                    )
                except Exception as e:
                    logger.warning(f"get_image_issues: failed to fetch height for building {i['building_id']} | {e}")
                    issue["current_height_m"] = None

            elif i["type"] == "ambiguous_shadow":
                issue["shadow_candidates"] = resolution.get("candidates", [])

            elif i["type"] == "no_function_data":
                try:
                    func_resp = (
                        supabase.table("building_functions")
                        .select("function")
                        .eq("building_id", i["building_id"])
                        .maybe_single()
                        .execute()
                    )
                    issue["current_function"] = (
                        func_resp.data.get("function")
                        if func_resp and func_resp.data
                        else None
                    )
                except Exception as e:
                    logger.warning(f"get_image_issues: failed to fetch function for building {i['building_id']} | {e}")
                    issue["current_function"] = None

            issues.append(issue)

        except Exception as e:
            logger.error(f"get_image_issues: failed to process issue {i.get('id')} | {e}")
            continue  # نكمل باقي الـ issues بدل ما نوقف كل شيء

    pending  = sum(1 for i in issues if i["status"] == "pending")
    resolved = sum(1 for i in issues if i["status"] == "resolved")
    ignored  = sum(1 for i in issues if i["status"] == "ignored")

    logger.info(
        f"get_image_issues: image={image_id} | "
        f"total={len(issues)} | pending={pending} | "
        f"resolved={resolved} | ignored={ignored}"
    )

    return {
        "image_id": image_id,
        "total":    len(issues),
        "pending":  pending,
        "resolved": resolved,
        "ignored":  ignored,
        "issues":   issues,
    }


# ─────────────────────────────────────────────────────────
# RESOLVE — دالة واحدة تعالج كل الأنواع
# ─────────────────────────────────────────────────────────

async def resolve_issue(
    issue_id: str,
    user_id:  str,
    action:   str,
    corrected_height_m:    Optional[float] = None,
    selected_shadow_index: Optional[int]   = None,
    corrected_function:    Optional[str]   = None,
) -> dict:
    """
    يحل HITL issue واحد ويطبق التصحيح على البيانات.
    كل action له handler منفصل — Single Responsibility.
    """
    # جلب الـ issue + التحقق من ownership عبر image_id
    issue_resp = (
        supabase.table("hitl_issues")
        .select("*, images(user_id, id)")
        .eq("id", issue_id)
        .single()
        .execute()
    )
    if not issue_resp.data:
        raise ValueError(f"Issue {issue_id} not found")

    issue = issue_resp.data
    if issue["images"]["user_id"] != user_id:
        raise PermissionError("Access denied")
    if issue["status"] != "pending":
        raise ValueError(f"Issue already {issue['status']}")

    image_id   = issue["images"]["id"]
    building_id = issue["building_id"]
    issue_type  = issue["type"]

    # ── dispatch حسب action ──────────────────────────────
    recalculated = False

    if action == "ignore":
        await _mark_issue(issue_id, "ignored", {"action": "ignored"})

    elif action == "confirm":
        # FR-2: المستخدم أكد إنه مبنى — لا تغيير بالبيانات
        await _mark_issue(issue_id, "resolved", {"action": "confirmed"})

    elif action == "delete":
        # FR-2: مو مبنى — احذفه من DB
        await delete_building(building_id)
        await _mark_issue(issue_id, "resolved", {"action": "deleted"})
        recalculated = True

    elif action == "set_height":
        # FR-5: المستخدم أدخل ارتفاع يدوي
        if corrected_height_m is None or corrected_height_m <= 0:
            raise ValueError("corrected_height_m must be a positive number")
        await _apply_manual_height(building_id, issue_id, corrected_height_m)
        recalculated = True

    elif action == "select_shadow":
        if selected_shadow_index is None:
            raise ValueError("selected_shadow_index required")

        candidates = _parse_shadow_candidates(issue.get("resolution_value"))

        if not candidates:
            raise ValueError("No shadow candidates found for this issue")
        if selected_shadow_index >= len(candidates):
            raise ValueError(
                f"Invalid index {selected_shadow_index} — only {len(candidates)} candidates"
            )

        candidate = candidates[selected_shadow_index]
        await _apply_manual_height(
            building_id, issue_id,
            candidate["estimated_height_m"],
        )
        recalculated = True

    elif action == "set_function":
        # FR-6: المستخدم حدد الوظيفة يدوياً
        if not corrected_function:
            raise ValueError("corrected_function required")
        await _apply_manual_function(building_id, issue_id, corrected_function)
        recalculated = True

    else:
        raise ValueError(f"Unknown action: {action}")

    # عدد المشاكل المتبقية
    pending_count = (
        supabase.table("hitl_issues")
        .select("id", count="exact")
        .eq("image_id", image_id)
        .eq("status", "pending")
        .execute()
    ).count or 0

    return {
        "issue_id":      issue_id,
        "status":        "ignored" if action == "ignore" else "resolved",
        "action_taken":  action,
        "recalculated":  recalculated,
        "pending_count": pending_count,
    }


# ─────────────────────────────────────────────────────────
# FINALIZE
# ─────────────────────────────────────────────────────────

async def finalize_review(image_id: str, user_id: str) -> dict:
    """
    ينهي مرحلة المراجعة:
    1. يتأكد مو فيه issues pending
    2. يعيد حساب density_metrics بالبيانات المصحّحة
    3. يعيد استدعاء LLM بالبيانات المحدّثة
    4. يغير status لـ completed
    """
    # تحقق من ownership
    image_resp = (
        supabase.table("images")
        .select("id, user_id, status")
        .eq("id", image_id)
        .single()
        .execute()
    )
    if not image_resp.data:
        raise ValueError(f"Image {image_id} not found")
    if image_resp.data["user_id"] != user_id:
        raise PermissionError("Access denied")
    if image_resp.data["status"] not in ("needs_review", "completed"):
        raise ValueError(f"Image status is '{image_resp.data['status']}' — not reviewable")

    # تأكد مو فيه pending issues
    pending_count = (
        supabase.table("hitl_issues")
        .select("id", count="exact")
        .eq("image_id", image_id)
        .eq("status", "pending")
        .execute()
    ).count or 0

    if pending_count > 0:
        raise ValueError(
            f"{pending_count} issues still pending — resolve or ignore them first"
        )

    # إحصاء التصحيحات الفعلية
    corrections = (
        supabase.table("hitl_issues")
        .select("id", count="exact")
        .eq("image_id", image_id)
        .eq("status", "resolved")
        .execute()
    ).count or 0

    # إعادة الحساب لو فيه تصحيحات
    if corrections > 0:
        await _recalculate_after_corrections(image_id)

    # تحديث status
    supabase.table("images").update({
        "status": "completed",
        "progress": 100,
    }).eq("id", image_id).execute()

    logger.info(
        f"finalize_review: image={image_id} | "
        f"corrections={corrections}"
    )

    return {
        "image_id":            image_id,
        "status":              "completed",
        "pdf_ready":           False,   # يصير True بعد FR-10
        "corrections_applied": corrections,
    }


async def ignore_all_issues(image_id: str, user_id: str) -> dict:
    """
    يتجاهل كل الـ issues الـ pending دفعة واحدة.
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

    # تحديث كل الـ pending issues دفعة واحدة
    result = (
        supabase.table("hitl_issues")
        .update({
            "status":           "ignored",
            "resolution":       "ignored",
            "resolution_value": {"action": "bulk_ignored"},
        })
        .eq("image_id", image_id)
        .eq("status", "pending")
        .execute()
    )

    ignored_count = len(result.data) if result.data else 0

    logger.info(f"ignore_all_issues: image={image_id} | ignored={ignored_count}")

    return {
        "image_id":      image_id,
        "ignored_count": ignored_count,
        "status":        "all_ignored",
    }

# ─────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────

async def _mark_issue(
    issue_id:   str,
    status:     str,
    resolution: dict,
) -> None:
    supabase.table("hitl_issues").update({
        "status":           status,
        "resolution_value": resolution,
    }).eq("id", issue_id).execute()




async def _apply_manual_height(
    building_id: str,
    issue_id:    str,
    height_m:    float,
) -> None:
    """يطبق ارتفاع يدوي — insert لو ما فيه row، update لو موجود."""
    floors = max(1, round(height_m / FLOOR_HEIGHT_M))

    data = {
        "building_id":      building_id,
        "height":           height_m,
        "floors":           floors,
        "status":           "manual",
        "confidence_level": "high",
    }

    # تحقق إذا فيه row موجود
    existing = (
        supabase.table("building_heights")
        .select("id")
        .eq("building_id", building_id)
        .maybe_single()
        .execute()
    )

    if existing and existing.data:
        # row موجود → update
        supabase.table("building_heights").update(data).eq(
            "building_id", building_id
        ).execute()
    else:
        # ما فيه row → insert
        supabase.table("building_heights").insert(data).execute()

    await _mark_issue(issue_id, "resolved", {
        "action":   "manual_height",
        "height_m": height_m,
        "floors":   floors,
    })
    logger.info(
        f"Manual height applied: building={building_id} "
        f"h={height_m}m floors={floors}"
    )


async def _apply_manual_function(
    building_id: str,
    issue_id:    str,
    function:    str,
) -> None:
    """يطبق وظيفة يدوية."""
    supabase.table("building_functions").upsert({
        "building_id":           building_id,
        "function":              function,
        "classification_source": "manual",
        "classification_reason": "User correction via HITL",
        "status":                "manual",
    }, on_conflict="building_id").execute()
    await _mark_issue(issue_id, "resolved", {
        "action":   "manual_function",
        "function": function,
    })
    logger.info(f"Manual function applied: building={building_id} fn={function}")


async def _recalculate_after_corrections(image_id: str) -> None:
    """
    يعيد حساب density_metrics + LLM بعد تصحيحات المستخدم.
    يستورد من analysis.py لتجنب تكرار اللوجيك.
    """
    try:
        # جلب المباني المحدّثة من DB
        buildings_resp = (
            supabase.table("buildings")
            .select(
                "id, footprint_area, "
                "building_heights(height, floors), "
                "building_functions(function)"
            )
            .eq("image_id", image_id)
            .execute()
        )
        buildings = []
        for b in buildings_resp.data or []:
            heights = b.get("building_heights") or {}
            h = heights[0] if isinstance(heights, list) else heights

            functions = b.get("building_functions") or {}
            f = functions[0] if isinstance(functions, list) else functions

            buildings.append({
                "building_id":      b["id"],
                "footprint_area_m2": b.get("footprint_area"),
                "height_m":         h.get("height"),
                "floors":           h.get("floors"),
                "function":         f.get("function"),
            })

        # land_use من DB
        lu_resp = (
            supabase.table("land_use_results")
            .select("*")
            .eq("image_id", image_id)
            .maybe_single()
            .execute()
        )
        land_use_result = lu_resp.data

        # إعادة حساب FR-8
        density_metrics = await run_density_metrics(
            image_id        = image_id,
            buildings       = buildings,
            land_use_result = land_use_result,
        )

        # إعادة استدعاء FR-9
        await run_llm_analysis(
            image_id        = image_id,
            buildings       = buildings,
            land_use_result = land_use_result,
            density_metrics = density_metrics,
        )

        logger.info(f"Recalculation complete for image {image_id}")

    except Exception as e:
        logger.error(f"_recalculate_after_corrections error: {e}")
        # لا نرمي exception — الـ finalize يكتمل حتى لو الـ recalculate فشل


def _parse_shadow_candidates(resolution_value) -> list:
    """
    يستخرج shadow candidates من resolution_value بغض النظر عن شكلها.
    resolution_value ممكن تكون: string JSON | list | dict فيه "candidates"
    """
    import json

    if not resolution_value:
        return []

    if isinstance(resolution_value, str):
        try:
            resolution_value = json.loads(resolution_value)
        except json.JSONDecodeError:
            return []

    if isinstance(resolution_value, list):
        return resolution_value

    if isinstance(resolution_value, dict):
        return resolution_value.get("candidates", [])

    return []