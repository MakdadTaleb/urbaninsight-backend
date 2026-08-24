# config.py
from pydantic_settings import BaseSettings
from functools import lru_cache


class MLConfig(BaseSettings):

    # ── Device ─────────────────────────────────
    yolo_device:      str = "cpu"
    segformer_device: str = "cpu"
    unet_device:      str = "cpu"

    # ── Weights ────────────────────────────────
    yolo_weights_path:      str = "models/yolo-seg8-building-detection-FR3&4.pt"
    segformer_weights_path: str = "models/segfromerB2-land_cover-FR4.pth"
    unet_weights_path:      str = "models/fsdnet_shadow.pth"

    # ── YOLO ───────────────────────────────────
    yolo_conf_threshold:  float = 0.25
    yolo_hitl_threshold:  float = 0.40
    yolo_merge_threshold: float = 0.15
    yolo_tile_size:       int   = 640
    yolo_overlap:         float = 0.25

    # ── SegFormer ──────────────────────────────
    segformer_tile_size:  int = 512
    segformer_stride:     int = 256
    segformer_batch_size: int = 8
    segformer_dtype:      str = "float32"

    class Config:
        env_file = ".env"
        extra    = "ignore"


class AppConfig(BaseSettings):

    # ── Supabase ───────────────────────────────
    supabase_url:         str
    supabase_service_key: str
    storage_bucket:       str

    # ── Auth ───────────────────────────────────
    jwt_secret:           str

    # ── Redis ──────────────────────────────────
    redis_url:            str = "redis://localhost:6379"

    # ── Google ─────────────────────────────────
    google_places_api_key: str = ""

    # ── LLM ────────────────────────────────────
    groq_api_key:  str = ""
    groq_api_url:  str = "https://api.groq.com/openai/v1/chat/completions"
    groq_model:    str = "mixtral-8x7b-32768"

    class Config:
        env_file = ".env"
        extra    = "ignore"


@lru_cache
def get_ml_config() -> MLConfig:
    return MLConfig()


@lru_cache
def get_app_config() -> AppConfig:
    return AppConfig()