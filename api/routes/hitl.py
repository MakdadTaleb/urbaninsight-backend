
import logging
from fastapi import APIRouter, Depends, HTTPException, status
from api.auth import get_current_user
from api.schemas.hitl import (
    IgnoreAllResponse,
    IssueListResponse,
    ResolveRequest,
    ResolveResponse,
    FinalizeResponse,
)
from api.services.hitl_service import (
    get_image_issues,
    ignore_all_issues,
    resolve_issue,
    finalize_review,
)

router = APIRouter(prefix="/images", tags=["hitl"])
logger = logging.getLogger(__name__)


# ── GET /api/images/{image_id}/issues ────────────────────

@router.get(
    "/{image_id}/issues",
    response_model=IssueListResponse,
    summary="Get all HITL issues for an image",
)
async def get_issues(image_id: str, user=Depends(get_current_user)) -> IssueListResponse:
    try:
        data = await get_image_issues(image_id, user.id)
        return IssueListResponse(**data)

    except ValueError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(e))
    except PermissionError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")
    except Exception as e:
        logger.error(f"get_issues error | image={image_id} | {e}")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


# ── POST /api/issues/{issue_id}/resolve ──────────────────

resolve_router = APIRouter(prefix="/issues", tags=["hitl"])

@resolve_router.post(
    "/{issue_id}/resolve",
    response_model=ResolveResponse,
    summary="Resolve a single HITL issue",
)
async def resolve(issue_id: str, body:ResolveRequest, user=Depends(get_current_user)) -> ResolveResponse:
    try:
        data = await resolve_issue(
            issue_id               = issue_id,
            user_id                = user.id,
            action                 = body.action,
            corrected_height_m     = body.corrected_height_m,
            selected_shadow_index  = body.selected_shadow_index,
            corrected_function     = body.corrected_function,
        )
        return ResolveResponse(**data)

    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(e))
    except PermissionError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")
    except Exception as e:
        logger.error(f"resolve_issue error | issue={issue_id} | {e}")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


# ── POST /api/images/{image_id}/finalize ─────────────────

@router.post(
    "/{image_id}/finalize",
    response_model=FinalizeResponse,
    summary="Finalize review and trigger recalculation",
)
async def finalize(image_id: str, user=Depends(get_current_user)) -> FinalizeResponse:
    try:
        data = await finalize_review(image_id, user.id)
        return FinalizeResponse(**data)

    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(e))
    except PermissionError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")
    except Exception as e:
        logger.error(f"finalize error | image={image_id} | {e}")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))






@router.post(
    "/{image_id}/issues/ignore-all",
    response_model=IgnoreAllResponse,
    summary="Ignore all pending HITL issues at once",
)
async def ignore_all(
    image_id: str,
    user=Depends(get_current_user),
) -> IgnoreAllResponse:
    try:
        data = await ignore_all_issues(image_id, user.id)
        return IgnoreAllResponse(**data)

    except ValueError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(e))
    except PermissionError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied")
    except Exception as e:
        logger.error(f"ignore_all error | image={image_id} | {e}")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))