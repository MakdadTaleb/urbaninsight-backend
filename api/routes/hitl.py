# from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
# from api.auth import get_current_user
# from api.schemas.hitl import HITLIssuesResponse, ResolveRequest, ResolveResponse
# from utils.supabase_client import supabase

# router = APIRouter(tags=["hitl"])


# @router.get("/images/{image_id}/issues", response_model=HITLIssuesResponse)
# async def get_issues(image_id: str, user=Depends(get_current_user)):
#     try:
#         response = supabase.table("hitl_issues").select("*").eq(
#             "image_id", image_id
#         ).execute()

#         issues = response.data if response.data else []
#         resolved = len([i for i in issues if i["status"] == "resolved"])

#         return HITLIssuesResponse(
#             total=len(issues),
#             resolved=resolved,
#             issues=issues
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.get("/buildings/{building_id}/image")
# async def get_building_image(building_id: str, user=Depends(get_current_user)):
#     try:
#         building = supabase.table("buildings").select("*").eq(
#             "id", building_id
#         ).single().execute()

#         if not building.data:
#             raise HTTPException(status_code=404, detail="Building not found")

#         from utils.storage import get_image_url
#         image = supabase.table("images").select(
#             "image_path, original_width, original_height"
#         ).eq("id", building.data["image_id"]).single().execute()

#         return {
#             "building_id": building_id,
#             "image_url": get_image_url(image.data["image_path"]),
#             "original_width": image.data["original_width"],
#             "original_height": image.data["original_height"],
#             "bbox_x": building.data["bbox_x"],
#             "bbox_y": building.data["bbox_y"],
#             "bbox_width": building.data["bbox_width"],
#             "bbox_height": building.data["bbox_height"]
#         }
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.post("/issues/{issue_id}/resolve", response_model=ResolveResponse)
# async def resolve_issue(
#     issue_id: str,
#     body: ResolveRequest,
#     user=Depends(get_current_user)
# ):
#     try:
#         # التحقق من وجود الـ issue
#         issue = supabase.table("hitl_issues").select("*").eq(
#             "id", issue_id
#         ).single().execute()

#         if not issue.data:
#             raise HTTPException(status_code=404, detail="Issue not found")

#         # تحديث القرار
#         supabase.table("hitl_issues").update({
#             "status": "resolved",
#             "resolution": body.resolution,
#             "resolution_value": str(body.resolution_value) if body.resolution_value else None,
#             "resolved_at": "now()"
#         }).eq("id", issue_id).execute()

#         return ResolveResponse(
#             issue_id=issue_id,
#             status="resolved"
#         )
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.post("/images/{image_id}/finalize")
# async def finalize_review(
#     image_id: str,
#     background_tasks: BackgroundTasks,
#     user=Depends(get_current_user)
# ):
#     try:
#         from repositories.images_repository import update_image_status
#         from api.services.analysis import process_image
#         from fastapi import BackgroundTasks

#         # إرجاع status لـ processing وإعادة الحساب
#         await update_image_status(image_id, "processing", 0)
#         background_tasks.add_task(process_image, image_id)

#         return {
#             "image_id": image_id,
#             "status": "processing"
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))