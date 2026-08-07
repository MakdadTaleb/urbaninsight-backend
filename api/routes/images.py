import json
import asyncio
import logging
from typing import Optional
from fastapi import APIRouter, Form, Response, UploadFile, File, Depends, HTTPException,APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from api.auth import get_current_user
from api.services.dxf.dxf_service import create_dxf_export
from api.services.image_upload_service import handle_image_upload, handle_metadata_file
from api.services.report_service import create_report
from api.services.report_service import create_report
from utils.storage import get_signed_url
from utils.supabase_client import supabase
from api.schemas.image import (
    ImageListItem, ImageUploadResponse, 
    ImageListResponse, MetadataManualRequest, MetadataSkipRequest, UpdateLocationName
)
from repositories.images_repository import (
     get_user_images, get_image_by_id
)
from api.services.image_upload_service import (
    handle_metadata_manual,
    handle_metadata_skip
)
from api.schemas.results import ImageResultsResponse
from api.services.results_service import get_image_results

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

async def get_images(user=Depends(get_current_user)) -> ImageListResponse:

    images = await get_user_images(user.id)
    
    items = []
    for img in images:
        items.append(ImageListItem(
            id         = img["id"],
            location_name= img["location_name"],
            status     = img["status"],
            image_url  =  (
            get_signed_url(img["thumbnail_path"], expires_in=86400)
            if img.get("thumbnail_path") else None
            ), 
            gsd         = img.get("gsd"),
            captured_at = img.get("captured_at"),
            created_at  = img.get("created_at"),
        ))
    return ImageListResponse(images=items)


# ============================================================
# GET /api/images/{id}/status
# ============================================================

# @router.get("/{image_id}/status", response_model=ImageStatusResponse)
# async def get_image_status(image_id: str, user=Depends(get_current_user)):
#     image = await get_image_by_id(image_id, user.id)
#     if not image:
#         raise HTTPException(status_code=404, detail="Image not found")

#     return ImageStatusResponse(
#         image_id=image["id"],
#         status=image["status"],
#         progress=image.get("progress", 0)
#     )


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