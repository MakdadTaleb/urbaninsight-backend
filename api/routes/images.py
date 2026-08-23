import json
import asyncio
import logging
from typing import Optional
from fastapi import APIRouter, Form, Response, UploadFile, File, Depends, HTTPException,APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from api.auth import get_current_user
from api.services.dxf.dxf_service import create_dxf_export
from api.services.image_delete_service import handle_image_delete
from api.services.image_upload_service import handle_image_upload, handle_metadata_file
from api.services.report_service import create_report
from api.services.report_service import create_report
from api.services.run_pipeline import process_image
from utils.storage import delete_file, get_signed_url, get_signed_urls_batch
from utils.supabase_client import supabase
from api.schemas.image import (
    BulkDeleteRequest, BulkDeleteResponse, ImageListItem, ImageUploadResponse, 
    ImageListResponse, MetadataManualRequest, MetadataSkipRequest, PaginatedImageListResponse, UpdateLocationName
)
from repositories.images_repository import (
     get_user_images, get_image_by_id, get_user_images_paginated, search_user_images, update_image_status
)
from api.services.image_upload_service import (
    handle_metadata_manual,
    handle_metadata_skip
)
from api.schemas.results import ImageResultsResponse
from api.services.results_service import get_image_results
from repositories.images_repository import (
    get_user_images, get_image_by_id, delete_image, get_user_images_filtered
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/images", tags=["images"])

# ============================================================
# POST /api/images — رفع صورة جديدة
# ============================================================

@router.post("", response_model=ImageUploadResponse)
async def upload_image(
    file:          UploadFile      = File(...),
    location_name: Optional[str]   = Form(None),
    user=Depends(get_current_user),
):
    contents = await file.read()
    return await handle_image_upload(
        contents      = contents,
        filename      = file.filename,
        user_id       = user.id,
        location_name = location_name,
    )

# Option A — XML أو JSON
@router.post("/{image_id}/metadata/file", response_model=ImageUploadResponse)
async def provide_metadata_file(
    image_id: str,
    file: UploadFile = File(...),
    user=Depends(get_current_user)
):
    file_contents = await file.read()
    return await handle_metadata_file(image_id, user.id, file_contents, file.filename)


# Option B — Manual timestamp
@router.post("/{image_id}/metadata/manual", response_model=ImageUploadResponse)
async def provide_metadata_manual(
    image_id: str,
    body: MetadataManualRequest,
    user=Depends(get_current_user)
):
    return await handle_metadata_manual(image_id, user.id, body.timestamp)


# Option C — Skip
@router.post("/{image_id}/metadata/skip", response_model=ImageUploadResponse)
async def skip_height_estimation(
    image_id: str,
    body: MetadataSkipRequest,
    user=Depends(get_current_user)
):
    return await handle_metadata_skip(image_id, user.id, body.confirm_skip)


# ============================================================
# GET /api/images — قائمة صور المستخدم
# ============================================================

@router.get("", response_model=ImageListResponse)
async def get_images(
    status:  Optional[str] = None,
    sort_by: str           = "created_at",
    order:   str            = "desc",
    user=Depends(get_current_user),
) -> ImageListResponse:

    images = await get_user_images_filtered(
        user_id = user.id,
        status  = status,
        sort_by = sort_by,
        order   = order,
    )

    # اجمع كل الـ paths الموجودة بطلب واحد
    thumbnail_paths = [
        img["thumbnail_path"] for img in images
        if img.get("thumbnail_path")
    ]
    signed_urls = get_signed_urls_batch(thumbnail_paths, expires_in=86400)

    items = []
    for img in images:
        path = img.get("thumbnail_path")
        items.append(ImageListItem(
            id            = img["id"],
            status        = img["status"],
            location_name = img.get("location_name"),
            image_url     = signed_urls.get(path) if path else None,
            gsd           = img.get("gsd"),
            captured_at   = img.get("captured_at"),
            created_at    = img.get("created_at"),
        ))
    return ImageListResponse(images=items)


@router.get("/paginated", response_model=PaginatedImageListResponse)
async def get_images_paginated(
    page:    int           = 1,
    limit:   int           = 12,
    status:  Optional[str] = None,
    sort_by: str           = "created_at",
    order:   str           = "desc",
    user=Depends(get_current_user),
) -> PaginatedImageListResponse:
    """
    GET /api/images/paginated?page=1&limit=12
    GET /api/images/paginated?page=2&limit=12&status=completed
    GET /api/images/paginated?page=1&limit=12&sort_by=captured_at&order=asc
    """
    result = await get_user_images_paginated(
        user_id = user.id,
        status  = status,
        sort_by = sort_by,
        order   = order,
        page    = page,
        limit   = limit,
    )

    thumbnail_paths = [
        img["thumbnail_path"]
        for img in result["items"]
        if img.get("thumbnail_path")
    ]
    signed_urls = get_signed_urls_batch(thumbnail_paths, expires_in=86400)

    items = []
    for img in result["items"]:
        path = img.get("thumbnail_path")
        items.append(ImageListItem(
            id            = img["id"],
            status        = img["status"],
            location_name = img.get("location_name"),
            image_url     = signed_urls.get(path) if path else None,
            gsd           = img.get("gsd"),
            captured_at   = img.get("captured_at"),
            created_at    = img.get("created_at"),
        ))

    return PaginatedImageListResponse(
        items       = items,
        total       = result["total"],
        page        = result["page"],
        limit       = result["limit"],
        total_pages = result["total_pages"],
        has_next    = result["has_next"],
        has_prev    = result["has_prev"],
    )


@router.get("/{image_id}/status/stream")
async def stream_status(image_id: str, user=Depends(get_current_user)):
    async def event_generator():
        while True:
            image = await get_image_by_id(image_id, user.id)
            if not image:
                yield f"data: {json.dumps({'error': 'not_found'})}\n\n"
                break

            payload = {
                "progress": image.get("progress", 0),
                "status":   image["status"],
                "stage":    image.get("stage", ""),
            }
            yield f"data: {json.dumps(payload)}\n\n"

            if image["status"] in ("completed", "failed", "needs_review"):
                break

            await asyncio.sleep(2)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":       "keep-alive",
        }
    )



@router.get(
    "/{image_id}/results",
    response_model=ImageResultsResponse,
    summary="Get full analysis results for a single image",
)
async def get_results(image_id: str,user=Depends(get_current_user)) -> ImageResultsResponse:
    try:
        data = await get_image_results(image_id, user.id)
        return ImageResultsResponse(**data)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except PermissionError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this image.",
        )
    except Exception as e:
        logger.error(f"get_results error | image_id={image_id} | {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve results. Please try again.",
        )


# ============================================================
# GET /api/images/{id}/reports
# ============================================================


@router.post("/{image_id}/reports")
async def generate_report(
    image_id: str,
    user=Depends(get_current_user),
):
    """يولّد PDF ويرجع رابط تحميل صالح 24 ساعة."""
    try:
        result = await create_report(image_id, user.id)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"generate_report error | image={image_id} | {e}")
        raise HTTPException(status_code=500, detail="Failed to generate report")


# ============================================================
# GET /api/images/{id}/export/dxf
# ============================================================


@router.get("/{image_id}/export/dxf")
async def export_dxf(
    image_id: str,
    user=Depends(get_current_user),
):
    try:
        dxf_bytes = await create_dxf_export(image_id, user.id)
        filename  = f"UrbanInsight_{image_id[:8].upper()}.dxf"

        return Response(
            content    = dxf_bytes,
            media_type = "application/dxf",
            headers    = {
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length":      str(len(dxf_bytes)),
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"export_dxf error | image={image_id} | {e}")
        raise HTTPException(status_code=500, detail="Failed to generate DXF")


@router.patch("/{image_id}/name")
async def update_location_name(
    image_id: str,
    body:     UpdateLocationName,
    user=Depends(get_current_user),
):
    # تحقق من ownership
    img = supabase.table("images").select("user_id").eq("id", image_id).single().execute()
    if not img.data or img.data["user_id"] != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    supabase.table("images").update({
        "location_name": body.name
    }).eq("id", image_id).execute()

    return {"image_id": image_id, "location_name": body.name}


# ============================================================
# DELETE /api/images/{image_id}
# ============================================================

@router.delete("/{image_id}", status_code=204)
async def delete_image_endpoint(
    
    image_id: str,
    user=Depends(get_current_user),
):
    """
    يحذف المشروع كاملاً: الملفات من Storage + السجلات من DB.
    لا يُسمح بحذف مشروع قيد المعالجة.
    """
    try:
        await handle_image_delete(image_id, user.id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        logger.error(f"delete_image error | image={image_id} | {e}")
        raise HTTPException(status_code=500, detail="Failed to delete image")



@router.delete("", response_model=BulkDeleteResponse)
async def bulk_delete_images(
    body: BulkDeleteRequest,
    user=Depends(get_current_user),
):
    """
    يحذف قائمة مشاريع دفعة واحدة.
    يتخطى المشاريع قيد المعالجة ويكمل البقية.
    """
    deleted, failed, errors = [], [], []

    for image_id in body.image_ids:
        try:
            await handle_image_delete(image_id, user.id)
            deleted.append(image_id)
        except ValueError as e:
            failed.append(image_id)
            errors.append(f"{image_id}: {str(e)}")
        except PermissionError as e:
            failed.append(image_id)
            errors.append(f"{image_id}: {str(e)}")
        except Exception as e:
            failed.append(image_id)
            errors.append(f"{image_id}: unexpected error")
            logger.error(f"bulk_delete error | {image_id} | {e}")

    return BulkDeleteResponse(
        deleted=deleted,
        failed=failed,
        errors=errors,
    )


@router.get("/search", response_model=ImageListResponse)
async def search_images(
    q:    str,
    user=Depends(get_current_user),
) -> ImageListResponse:
    """
    بحث في اسم المنطقة.
    """
    if not q or len(q.strip()) < 2:
        raise HTTPException(
            status_code=400,
            detail="Search query must be at least 2 characters"
        )

    images = await search_user_images(user.id, q.strip())

    items = []
    for img in images:
        items.append(ImageListItem(
            id            = img["id"],
            status        = img["status"],
            location_name = img.get("location_name"),
            image_url     = None,    
            gsd           = img.get("gsd"),
            captured_at   = img.get("captured_at"),
            created_at    = img.get("created_at"),
        ))

    return ImageListResponse(images=items)


@router.patch("/{image_id}/retry")
async def retry_image(
    image_id: str,
    user=Depends(get_current_user),
):
    # 1. التحقق من الـ ownership والحالة
    img_resp = supabase.table("images").select(
        "id, user_id, status"
    ).eq("id", image_id).execute()

    if not img_resp.data:
        raise HTTPException(status_code=404, detail="Image not found")

    img = img_resp.data[0]

    if img["user_id"] != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    if img["status"] != "failed":
        raise HTTPException(
            status_code=400,
            detail="Only failed images can be retried"
        )

    # 2. تنظيف DB
    # buildings CASCADE يحذف building_heights و building_functions تلقائياً
    try:
        supabase.table("buildings").delete().eq("image_id", image_id).execute()
        supabase.table("land_use_results").delete().eq("image_id", image_id).execute()
        supabase.table("analysis_metrics").delete().eq("image_id", image_id).execute()
        supabase.table("hitl_issues").delete().eq("image_id", image_id).execute()
    except Exception as e:
        logger.error(f"retry DB cleanup error | {image_id} | {e}")
        raise HTTPException(status_code=500, detail="Cleanup failed")

    # 3. تنظيف Storage — نتائج الـ run السابق فقط
    # الـ GeoTIFF والـ thumbnail يبقيان — هم سبب وجود الـ retry
    _masks_to_clean = [
        f"masks/buildings/{image_id}.geojson",
        f"masks/landuse/{image_id}.geojson",
        f"masks/heatmap/{image_id}.geojson",
        f"reports/{image_id}.pdf",
    ]
    for path in _masks_to_clean:
        try:
            delete_file(path)
        except Exception as e:
            logger.warning(f"retry storage cleanup skipped {path}: {e}")

    # 4. إعادة الحالة وتشغيل الـ pipeline
    await update_image_status(image_id, "processing", progress=0, stage="retrying")
    asyncio.create_task(process_image(image_id))

    return {"message": "Retry started", "image_id": image_id}