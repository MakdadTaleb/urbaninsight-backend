from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, EmailStr, field_validator
from utils.supabase_client import supabase
from api.auth import get_current_user
import logging

router = APIRouter(prefix="/auth", tags=["auth"])
logger = logging.getLogger(__name__)


class AuthRequest(BaseModel):
    email: EmailStr

    password: str

    @field_validator("password")
    @classmethod
    def validate_password(cls, v):
        if len(v) < 6:
            raise ValueError("Password must be at least 6 characters")
        return v


@router.post("/register")
async def register(request: AuthRequest):
    try:
        response = supabase.auth.sign_up({
            "email": request.email,
            "password": request.password
        })

        # Supabase لا يرمي exception للإيميل المكرر
        # بل يرجع user بدون session
        if response.user is None:
            raise HTTPException(
                status_code=400,
                detail="Email already registered."
            )

        logger.info(f"register: success | email={request.email}")
        return {
            "message":       "Registration successful.",
            "user":          response.user.email,
            "access_token":  response.session.access_token if response.session else None,
            "refresh_token": response.session.refresh_token if response.session else None,
            "token_type":    "bearer"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"register: failed | email={request.email} | error={e}")
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/login")
async def login(request: AuthRequest):
    try:
        response = supabase.auth.sign_in_with_password({
            "email": request.email,
            "password": request.password
        })
        logger.info(f"login: success | email={request.email}")
        return {
            "access_token":  response.session.access_token,
            "refresh_token": response.session.refresh_token,
            "token_type":    "bearer"
        }
    except Exception as e:
        logger.error(f"login: failed | email={request.email} | error={e}")
        raise HTTPException(status_code=401, detail=str(e))


@router.post("/refresh")
async def refresh_token(refresh_token: str):
    try:
        response = supabase.auth.refresh_session(refresh_token)
        logger.info("refresh: success")
        return {
            "access_token":  response.session.access_token,
            "refresh_token": response.session.refresh_token,
            "token_type":    "bearer"
        }
    except Exception as e:
        logger.error(f"refresh: failed | error={e}")
        raise HTTPException(status_code=401, detail=str(e))


@router.post("/logout")
async def logout(user=Depends(get_current_user)):
    try:
        supabase.auth.sign_out()
        logger.info(f"logout: success | user={user.get('email')}")
        return {"message": "Logged out successfully."}
    except Exception as e:
        logger.error(f"logout: failed | error={e}")
        raise HTTPException(status_code=400, detail=str(e))