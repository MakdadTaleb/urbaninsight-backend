from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    SegformerConfig,
    SegformerForSemanticSegmentation,
)

logger = logging.getLogger(__name__)

TRAIN_MEAN = np.array([0.4524, 0.4668, 0.3996], dtype=np.float32)
TRAIN_STD  = np.array([0.1943, 0.1742, 0.1839], dtype=np.float32)

NUM_CLASSES = 4
IGNORE_INDEX = 255

CLASS_NAMES: Dict[int, str] = {
    0: "Built-up",
    1: "Green",
    2: "Open",
    3: "Road",
}

CLASS_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    0:   (255,   0,   0),
    1:   (  0, 255,   0),
    2:   (  0,   0, 255),
    3:   (255, 255,   0),
    255: (  0,   0,   0),
}


@dataclass
class InferenceConfig:
    tile_size:   int   = 512
    stride:      int   = 256
    batch_size:  int   = 8
    use_tta:     bool  = False
    alpha_blend: float = 0.5


@dataclass
class SegmentationResult:
    mask:              np.ndarray
    probabilities:     np.ndarray
    class_stats:       Dict[str, float]
    inference_time_ms: float
    image_shape:       Tuple[int, int]


class ModelManager:
    _instance:    Optional[ModelManager] = None
    _lock:        threading.Lock         = threading.Lock()
    _initialized: bool                   = False

    def __new__(cls, *args, **kwargs) -> ModelManager:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_path: str,
        device:     str  = "auto",
        dtype:      str  = "float32",
        num_labels: int  = NUM_CLASSES,
        warmup:     bool = True,
    ) -> None:
        if ModelManager._initialized:
            return
        with ModelManager._lock:
            if ModelManager._initialized:
                return

            self.device = self._resolve_device(device)
            self.dtype  = self._resolve_dtype(dtype)

            if self.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                logger.warning("bfloat16 not supported — falling back to float32")
                self.dtype = torch.float32

            logger.info(f"Loading SegFormer from {model_path} | device={self.device} | dtype={self.dtype}")
            t0 = time.perf_counter()
            self.model = self._load_model(model_path, num_labels)

            if warmup:
                self._warmup()

            logger.info(f"SegFormer loaded in {time.perf_counter() - t0:.2f}s")
            ModelManager._initialized = True

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # ← جديد: تحقق أن CUDA متوفر قبل استخدامه
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning(
                "CUDA requested but not available — falling back to CPU"
            )
            return torch.device("cpu")
        
        return torch.device(device)

    @staticmethod
    def _resolve_dtype(dtype: str) -> torch.dtype:
        mapping = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        if dtype not in mapping:
            raise ValueError(f"Unsupported dtype: {dtype}")
        return mapping[dtype]

    def _load_model(
        self,
        model_path: str,
        num_labels: int,
    ) -> torch.nn.Module:
        logger.info("Loading local checkpoint only: %s", model_path)

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False,
        )

        # هذه بنية SegFormer-B2 فقط وليست أوزان موديل آخر.
        # الأوزان ستُحمّل حصريًا من ملفك المحلي .pth
        config = SegformerConfig(
            num_labels=num_labels,
            depths=[3, 4, 6, 3],
            hidden_sizes=[64, 128, 320, 512],
            patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2],
            num_attention_heads=[1, 2, 5, 8],
            sr_ratios=[8, 4, 2, 1],
            mlp_ratios=[4, 4, 4, 4],
            decoder_hidden_size=768,
            semantic_loss_ignore_index=IGNORE_INDEX,
            id2label=CLASS_NAMES,
            label2id={
                class_name: class_id
                for class_id, class_name in CLASS_NAMES.items()
            },
        )

        model = SegformerForSemanticSegmentation(config)

        # دعم أكثر من طريقة شائعة لحفظ checkpoint
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        if not isinstance(state_dict, dict):
            raise TypeError(
                "The local checkpoint does not contain a valid state_dict"
            )

        cleaned_state_dict = {}

        for key, value in state_dict.items():
            clean_key = key

            # إزالة prefixes التي قد تضيفها Lightning أو DataParallel
            for prefix in (
                "model.",
                "module.",
                "net.",
            ):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]

            cleaned_state_dict[clean_key] = value

        missing_keys, unexpected_keys = model.load_state_dict(
            cleaned_state_dict,
            strict=False,
        )

        logger.info(
            "Local checkpoint loaded: epoch=%s, val_miou=%s",
            checkpoint.get("epoch")
            if isinstance(checkpoint, dict)
            else None,
            checkpoint.get("val_miou")
            if isinstance(checkpoint, dict)
            else None,
        )

        if missing_keys:
            logger.warning(
                "Missing checkpoint keys (%d): %s",
                len(missing_keys),
                missing_keys[:10],
            )

        if unexpected_keys:
            logger.warning(
                "Unexpected checkpoint keys (%d): %s",
                len(unexpected_keys),
                unexpected_keys[:10],
            )

        model.to(
            device=self.device,
            dtype=self.dtype,
        )

        model.eval()

        return model

    def _warmup(self) -> None:
        logger.info("Warming up SegFormer...")
        dummy = torch.zeros(1, 3, 512, 512, device=self.device)
        with torch.no_grad():
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.dtype,
                enabled=(self.device.type == "cuda" and self.dtype != torch.float32),
            ):
                _ = self.model(pixel_values=dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        logger.info("Warm-up complete")

    def get_model(self) -> torch.nn.Module:
        return self.model

    def clear_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._instance    = None
            cls._initialized = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class SegmentationPipeline:
    """
    المدخل : np.ndarray float32 RGB خام (من load_image_array)
    المخرج : SegmentationResult
    """

    def __init__(self, model_manager: ModelManager, config: InferenceConfig) -> None:
        self.model_mgr = model_manager
        self.cfg       = config
        self.device    = model_manager.device
        self.dtype     = model_manager.dtype
        self.model     = model_manager.get_model()

    def predict(self, image_raw: np.ndarray) -> SegmentationResult:
        t0 = time.perf_counter()

        if image_raw is None or image_raw.size == 0:
            raise ValueError("Input image is empty or None")

        h_orig, w_orig = image_raw.shape[:2]

        # 1. percentile normalize → uint8
        image_uint8 = self._percentile_normalize(image_raw)

        # 2. pad
        image_padded, pad_h, pad_w = self._pad_image(image_uint8)
        h_pad, w_pad = image_padded.shape[:2]

        # 3. z-score normalize → float32
        image_norm = self._zscore_normalize(image_padded)

        # 4. tiling + inference
        tiles, positions = self._extract_tiles(image_norm, h_pad, w_pad)
        logits_accum     = self._run_model_on_tiles(tiles, positions, h_pad, w_pad)

        # 5. crop
        logits_crop = logits_accum[:, :h_orig, :w_orig]

        # 6. softmax → mask → stats
        probs = self._softmax(logits_crop)
        mask  = probs.argmax(axis=0).astype(np.uint8)
        stats = self._compute_class_stats(mask)

        return SegmentationResult(
            mask              = mask,
            probabilities     = probs,
            class_stats       = stats,
            inference_time_ms = (time.perf_counter() - t0) * 1000,
            image_shape       = (h_orig, w_orig),
        )

    def visualize(
        self,
        mask:               np.ndarray,
        original_image_rgb: Optional[np.ndarray] = None,
        alpha:              Optional[float]       = None,
    ) -> np.ndarray:
        alpha      = alpha if alpha is not None else self.cfg.alpha_blend
        color_mask = self._mask_to_rgb(mask)
        if original_image_rgb is None:
            return color_mask
        if original_image_rgb.shape[:2] != mask.shape:
            raise ValueError("Image and mask dimensions must match")
        return cv2.addWeighted(
            original_image_rgb.astype(np.float32), 1 - alpha,
            color_mask.astype(np.float32),          alpha, 0,
        ).astype(np.uint8)

    # ── Normalization ─────────────────────────────────────────

    @staticmethod
    def _percentile_normalize(img: np.ndarray) -> np.ndarray:
        if img.dtype == np.uint8:
            return img
        out = np.zeros_like(img, dtype=np.float32)
        for i in range(img.shape[2]):
            band    = img[:, :, i]
            nonzero = band[band > 0]
            if nonzero.size == 0:
                out[:, :, i] = 0
                continue
            p2, p98 = np.percentile(nonzero, (2, 98))
            out[:, :, i] = np.clip((band - p2) / max(p98 - p2, 1e-6) * 255, 0, 255)
        return out.astype(np.uint8)

    @staticmethod
    def _zscore_normalize(image_uint8: np.ndarray) -> np.ndarray:
        img = image_uint8.astype(np.float32) / 255.0
        return (img - TRAIN_MEAN) / TRAIN_STD

    # ── Padding + Tiling ──────────────────────────────────────

    def _pad_image(self, image: np.ndarray) -> Tuple[np.ndarray, int, int]:
        h, w  = image.shape[:2]
        ts    = self.cfg.tile_size
        pad_h = (ts - h % ts) % ts
        pad_w = (ts - w % ts) % ts
        if pad_h == 0 and pad_w == 0:
            return image, 0, 0
        padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        return padded, pad_h, pad_w

    def _extract_tiles(
        self, image_norm: np.ndarray, h: int, w: int
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        ts, st   = self.cfg.tile_size, self.cfg.stride
        tiles, positions = [], []
        for r0 in range(0, h - ts + 1, st):
            for c0 in range(0, w - ts + 1, st):
                tile = image_norm[r0:r0+ts, c0:c0+ts, :].transpose(2, 0, 1)
                tiles.append(tile)
                positions.append((r0, r0+ts, c0, c0+ts))
        return tiles, positions

    # ── Inference ─────────────────────────────────────────────

    def _run_model_on_tiles(
        self,
        tiles:     List[np.ndarray],
        positions: List[Tuple[int, int, int, int]],
        h: int, w: int,
    ) -> np.ndarray:
        accum  = np.zeros((NUM_CLASSES, h, w), dtype=np.float64)
        counts = np.zeros((h, w),              dtype=np.float64)
        bs     = self.cfg.batch_size

        for i in range(0, len(tiles), bs):
            batch_tiles = tiles[i: i + bs]
            batch_pos   = positions[i: i + bs]
            batch_tensor = torch.from_numpy(np.stack(batch_tiles, axis=0)).to(self.device)
            batch_logits = self._forward_with_tta(batch_tensor)

            for j, (r0, r1, c0, c1) in enumerate(batch_pos):
                accum[:, r0:r1, c0:c1] += batch_logits[j]
                counts[r0:r1, c0:c1]   += 1.0

        counts = np.maximum(counts, 1e-8)
        return (accum / counts[np.newaxis, :, :]).astype(np.float32)

    def _forward_with_tta(self, batch: torch.Tensor) -> np.ndarray:
        flips = [None]
        if self.cfg.use_tta:
            flips += [
                lambda x, d=3: torch.flip(x, dims=[d]),
                lambda x, d=2: torch.flip(x, dims=[d]),
            ]

        probs_sum: Optional[torch.Tensor] = None
        with torch.no_grad():
            for flip_fn in flips:
                x = flip_fn(batch) if flip_fn else batch
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.dtype,
                    enabled=(self.device.type == "cuda" and self.dtype != torch.float32),
                ):
                    logits = self.model(pixel_values=x).logits
                logits = F.interpolate(
                    logits, size=(batch.shape[2], batch.shape[3]),
                    mode="bilinear", align_corners=False,
                ).float()
                if flip_fn:
                    logits = flip_fn(logits)
                p = torch.softmax(logits, dim=1)
                probs_sum = p if probs_sum is None else probs_sum + p

        return (probs_sum / len(flips)).cpu().numpy()

    # ── Static helpers ────────────────────────────────────────

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - logits.max(axis=0, keepdims=True))
        return e / e.sum(axis=0, keepdims=True)

    @staticmethod
    def _compute_class_stats(mask: np.ndarray) -> Dict[str, float]:
        valid = mask[mask != IGNORE_INDEX]
        total = valid.size
        if total == 0:
            return {name: 0.0 for name in CLASS_NAMES.values()}
        return {
            CLASS_NAMES[cls]: round(float((valid == cls).sum() / total * 100), 2)
            for cls in CLASS_NAMES
        }

    @staticmethod
    def _mask_to_rgb(mask: np.ndarray) -> np.ndarray:
        rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for cls, color in CLASS_COLORS_RGB.items():
            rgb[mask == cls] = color
        return rgb