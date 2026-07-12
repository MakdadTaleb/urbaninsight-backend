from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from utils.supabase_client import supabase
from api.auth import get_current_user

router = APIRouter(prefix="/auth", tags=["auth"])


class AuthRequest(BaseModel):
    email: str
    password: str


@router.post("/register")
async def register(request: AuthRequest):
    try:
        response = supabase.auth.sign_up({
            "email": request.email,
            "password": request.password
        })
        return {
            "message": "Registration successful.",
            "user": response.user.email
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail="Registration failed") from e


@router.post("/login")
async def login(request: AuthRequest):
    try:
        response = supabase.auth.sign_in_with_password({
            "email": request.email,
            "password": request.password
        })
        return {
            "access_token": response.session.access_token,
            "token_type": "bearer"
        }
    except Exception as e:
        raise HTTPException(status_code=401, detail="Invalid credentials") from e


@router.post("/logout")
async def logout(user=Depends(get_current_user)):
    try:
        supabase.auth.sign_out()
        return {"message": "Logged out successfully."}
    except Exception as e:
        raise HTTPException(status_code=400, detail="Logout failed") from e