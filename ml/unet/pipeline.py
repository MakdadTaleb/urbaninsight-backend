"""
UrbanInsight — FSDNet Shadow Detection Pipeline
FR-5 (Part 1) — Shadow Mask Generation

Model : U-Net (resnet34 encoder, scse attention) — FSDNet
Input : np.ndarray uint8 RGB (من load_image_array + percentile normalize)
Output: ShadowResult (raw_mask + binary_mask + shadow_objects)
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from segmentation_models_pytorch import Unet

logger = logging.getLogger(__name__)

WEIGHTS_PATH = "models/U-net-shadow-detection.ckpt"
THRESHOLD    = 0.3
MIN_SHADOW_AREA = 500  # أصغر مساحة بالبكسل تُعتبر ظل حقيقي


# ─────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────

@dataclass
class ShadowObject:
    label_id:  int
    area_px:   int
    bbox:      Tuple[int, int, int, int]  # x, y, w, h
    centroid:  Tuple[float, float]
    mask:      np.ndarray                 # binary [H, W]


@dataclass
class ShadowResult:
    raw_mask:       np.ndarray            # uint8 [H, W] — 0/255
    binary_mask:    np.ndarray            # uint8 [H, W] — 0/1
    shadow_objects: List[ShadowObject]
    inference_time_ms: float


# ─────────────────────────────────────────────────────────────
# ModelManager — Singleton thread-safe (نفس نمط SegFormer)
# ─────────────────────────────────────────────────────────────

class UNetModelManager:

    _instance:    Optional[UNetModelManager] = None
    _lock:        threading.Lock             = threading.Lock()
    _initialized: bool                       = False

    def __new__(cls, *args, **kwargs) -> UNetModelManager:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        weights_path: str = WEIGHTS_PATH,
        device:       str = "auto",
    ) -> None:
        if UNetModelManager._initialized:
            return
        with UNetModelManager._lock:
            if UNetModelManager._initialized:
                return

            self.device = self._resolve_device(device)
            logger.info(f"Loading FSDNet from {weights_path} | device={self.device}")

            t0 = time.perf_counter()
            self.model = self._load_model(weights_path)
            logger.info(f"FSDNet loaded in {time.perf_counter() - t0:.2f}s")

            UNetModelManager._initialized = True

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_model(self, weights_path: str) -> torch.nn.Module:
        ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)

        # إزالة prefix "net." من النوتبوك
        clean = {
            k.replace("net.", ""): v
            for k, v in state_dict.items()
            if k.startswith("net.")
        }

        model = Unet(
            encoder_name         = "resnet34",
            encoder_depth        = 5,
            encoder_weights      = None,
            decoder_use_batchnorm= True,
            decoder_channels     = (256, 128, 64, 32, 16),
            decoder_attention_type = "scse",
            in_channels          = 3,
            classes              = 1,
            activation           = None,
        )
        model.load_state_dict(clean)
        model.eval().to(self.device)
        return model

    def get_model(self) -> torch.nn.Module:
        return self.model

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance    = None
            cls._initialized = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────
# ShadowPipeline — Stateless inference + post-processing
# ─────────────────────────────────────────────────────────────

class ShadowPipeline:
    """
    المدخل : np.ndarray uint8 RGB (بعد percentile normalize)
    المخرج : ShadowResult
    """

    def __init__(
        self,
        model_manager:   UNetModelManager,
        threshold:       float = THRESHOLD,
        min_shadow_area: int   = MIN_SHADOW_AREA,
    ) -> None:
        self.model          = model_manager.get_model()
        self.device         = model_manager.device
        self.threshold      = threshold
        self.min_shadow_area= min_shadow_area

    # ── Public API ────────────────────────────────────────────

    def predict(self, image_uint8: np.ndarray) -> ShadowResult:
        """
        image_uint8: np.ndarray uint8 RGB [H, W, 3]
        يرجع ShadowResult
        """
        t0 = time.perf_counter()

        raw_mask    = self._run_inference(image_uint8)
        binary_mask, shadow_objects = self._process_mask(raw_mask)

        return ShadowResult(
            raw_mask          = raw_mask,
            binary_mask       = binary_mask,
            shadow_objects    = shadow_objects,
            inference_time_ms = (time.perf_counter() - t0) * 1000,
        )

    # ── Inference ─────────────────────────────────────────────

    def _run_inference(self, image_uint8: np.ndarray) -> np.ndarray:
        """
        يشغّل FSDNet على الصورة كاملة مع padding لمضاعف 32.
        يرجع raw_mask uint8 [H, W] — 0/255
        """
        pil_img = Image.fromarray(image_uint8).convert("RGB")
        tensor  = TF.to_tensor(pil_img)
        h, w    = tensor.shape[-2:]

        # padding لمضاعف 32 (شرط معمارية UNet)
        ph = ((h - 1) // 32 + 1) * 32
        pw = ((w - 1) // 32 + 1) * 32
        padded = TF.pad(tensor, (0, 0, pw - w, ph - h))

        with torch.no_grad():
            logits = self.model(padded.unsqueeze(0).to(self.device))
            probs  = torch.sigmoid(logits)

        # crop للحجم الأصلي
        probs = probs[..., :h, :w]
        mask  = (probs >= self.threshold).squeeze().cpu().numpy()

        return (mask * 255).astype(np.uint8)

    # ── Post-processing (من النوتبوك — Cell 19) ───────────────

    def _process_mask(
        self, raw_mask: np.ndarray
    ) -> Tuple[np.ndarray, List[ShadowObject]]:
        """
        تنظيف morphological + فصل shadow objects.
        يرجع (binary_mask [H,W] uint8, list[ShadowObject])
        """
        binary = (raw_mask > 127).astype(np.uint8)

        # Opening — إزالة noise صغير
        k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened  = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

        # Closing — ملء ثغرات صغيرة
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed  = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)

        # Connected Components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            closed, connectivity=8
        )

        shadow_objects = []
        cleaned_mask   = np.zeros_like(binary)

        for label_id in range(1, num_labels):  # 0 = خلفية
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < self.min_shadow_area:
                continue

            x  = stats[label_id, cv2.CC_STAT_LEFT]
            y  = stats[label_id, cv2.CC_STAT_TOP]
            w  = stats[label_id, cv2.CC_STAT_WIDTH]
            h  = stats[label_id, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[label_id]

            shadow_objects.append(ShadowObject(
                label_id = label_id,
                area_px  = int(area),
                bbox     = (x, y, w, h),
                centroid = (float(cx), float(cy)),
                mask     = (labels == label_id).astype(np.uint8),
            ))
            cleaned_mask[labels == label_id] = 1

        logger.info(
            f"Shadow detection: {len(shadow_objects)} objects found "
            f"(min_area={self.min_shadow_area}px)"
        )

        return cleaned_mask, shadow_objects
