"""
UrbanInsight — YOLOv8 Inference Pipeline
"""
from ultralytics.utils import SETTINGS
import io
import os
import logging
import tempfile
import cv2
import numpy as np
import rasterio
from pathlib import Path
from ultralytics import YOLO
from typing import Optional, Tuple, List, Union

from ml.yolo.color_transfer import needs_color_transfer, color_transfer_lab

logger = logging.getLogger(__name__)

os.environ["WANDB_DISABLED"] = "true"
SETTINGS.update({"wandb": False})

SN2_MEAN = np.array([84.429, 80.701, 79.379], dtype=np.float32)
SN2_STD  = np.array([59.752, 57.528, 56.581], dtype=np.float32)


class UrbanInsightPipeline:

    def __init__(
        self,
        weights_path: str,
        tile_size:      int   = 640,
        overlap:        float = 0.25,
        conf:           float = 0.25,
        device:         str   = "cpu",
        color_transfer: bool  = True,
        sn2_mean: np.ndarray  = SN2_MEAN,
        sn2_std:  np.ndarray  = SN2_STD,
        
    ):
        self.tile_size      = tile_size
        self.step           = int(tile_size * (1 - overlap))
        self.conf           = conf
        self.color_transfer = color_transfer
        self.sn2_mean       = sn2_mean
        self.sn2_std        = sn2_std
        self._tmp_dir = Path(tempfile.mkdtemp())
        self.model          = YOLO(str(weights_path))
        self.device         = device
        logger.info(
            f"UrbanInsightPipeline ready — "
            f"tile={tile_size}px | step={self.step}px | conf={conf}"
        )

    def predict(
        self,
        image_raw: np.ndarray,
        draw_mode:  Optional[str] = None,
        mask_color: Tuple = (99, 102, 241),
        bbox_color: Tuple = (250, 204, 21),
        alpha:      float = 0.35,
    ) -> dict:
        """
        source: image path (str) أو image bytes
        draw_mode: 'mask' | 'bbox' | None — في production نضعها None
        """
        img = self._normalize(image_raw)
        if img is None:
            raise ValueError("Failed to load image")

        h, w = img.shape[:2]

        # v2: تصحيح شرطي بالأرقام (Z-score متوسط+تباين) بدل تطبيق دائم —
        # needs_color_transfer/color_transfer_lab من ml/yolo/color_transfer.py
        # (LAB + مرجع دراسة SpaceNet2 الحقيقية + Histogram Matching)
        if self.color_transfer and needs_color_transfer(img):
            img_processed = color_transfer_lab(img)
        else:
            img_processed = img.copy()

        detections, tiles_n = self._run_inference(img_processed)

        img_result = None
        if draw_mode and detections:
            img_result = self._draw(img.copy(), detections, draw_mode, mask_color, bbox_color, alpha)

        return {
            "image_original":  img,
            "image_result":    img_result,
            "detections":      detections,
            "n_buildings":     len(detections),
            "tiles_processed": tiles_n,
            "image_size":      (h, w),
        }

    # ── Private ──────────────────────────────────────────────────

    def _normalize(self, img: np.ndarray) -> np.ndarray:
        if img.dtype == np.uint8:
            return img
        img = img.astype(np.float32)
        for i in range(img.shape[2]):
            band    = img[:, :, i]
            nonzero = band[band > 0]
            if nonzero.size == 0:
                img[:, :, i] = 0
                continue
            p2, p98 = np.percentile(nonzero, (2, 98))
            img[:, :, i] = np.clip(
                (band - p2) / max(p98 - p2, 1e-6) * 255, 0, 255)
        return img.astype(np.uint8)
    
    def _predict_as_notebook(
        self,
        tile_rgb: np.ndarray,
        file_name: str,
    ):
        """
        يحفظ الصورة كـ JPEG بجودة 95 ثم يرسل المسار إلى YOLO،
        مطابقاً لطريقة الـ Notebook.
        """
        tmp_path = self._tmp_dir / file_name

        saved = cv2.imwrite(
            str(tmp_path),
            cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        if not saved:
            raise RuntimeError(
                f"Failed to save temporary YOLO image: {tmp_path}"
            )

        result = self.model.predict(
            str(tmp_path),
            verbose=False,
            conf=self.conf,
            imgsz=self.tile_size,
            device=self.device,
        )

        return result[0]
    
    
    
    def _run_inference(
        self,
        img: np.ndarray,
    ) -> Tuple[List[dict], int]:

        h, w = img.shape[:2]

        detections = []
        tiles_n = 0

        mean_val = float(img.mean())

        if mean_val < 2.0 or mean_val > 253.0:
            logger.warning(
                "_run_inference: image appears corrupted"
            )
            return detections, 0

        # ─────────────────────────────────────────────────────
        # حالة الصورة الأصغر من tile
        # ─────────────────────────────────────────────────────
        if h < self.tile_size or w < self.tile_size:

            result = self._predict_as_notebook(
                img,
                "full_img.jpg",
            )

            detections.extend(
                self._extract_detections(
                    result,
                    offset_x=0,
                    offset_y=0,
                    img_w=w,
                    img_h=h,
                )
            )

            return detections, 1

        # نصف مساحة التداخل
        margin = (self.tile_size - self.step) // 2

        # نفس tile origins الموجودة في الـ Notebook
        tile_origins = [
            (r0, c0)
            for r0 in range(
                0,
                h - self.tile_size + 1,
                self.step,
            )
            for c0 in range(
                0,
                w - self.tile_size + 1,
                self.step,
            )
        ]

        if not tile_origins:
            return detections, 0

        all_r0 = [origin[0] for origin in tile_origins]
        all_c0 = [origin[1] for origin in tile_origins]

        min_r0 = min(all_r0)
        max_r0 = max(all_r0)

        min_c0 = min(all_c0)
        max_c0 = max(all_c0)

        # ─────────────────────────────────────────────────────
        # Inference لكل tile
        # ─────────────────────────────────────────────────────
        for r0, c0 in tile_origins:

            tile = img[
                r0:r0 + self.tile_size,
                c0:c0 + self.tile_size,
            ]

            if tile.shape[:2] != (
                self.tile_size,
                self.tile_size,
            ):
                continue

            tile_mean = float(tile.mean())

            if tile_mean < 2.0 or tile_mean > 253.0:
                continue

            # منطقة امتلاك الـ tile بإحداثيات الصورة الكاملة
            core_top = (
                0
                if r0 == min_r0
                else r0 + margin
            )

            core_bottom = (
                h
                if r0 == max_r0
                else r0 + self.tile_size - margin
            )

            core_left = (
                0
                if c0 == min_c0
                else c0 + margin
            )

            core_right = (
                w
                if c0 == max_c0
                else c0 + self.tile_size - margin
            )

            # نفس طريقة الـ Notebook:
            # حفظ JPEG ثم إرسال المسار إلى YOLO
            result = self._predict_as_notebook(
                tile,
                f"tile_{r0}_{c0}.jpg",
            )

            tiles_n += 1

            tile_detections = self._extract_detections(
                result,
                offset_x=c0,
                offset_y=r0,
                img_w=w,
                img_h=h,
            )

            # ─────────────────────────────────────────────────
            # Core-region ownership filtering
            # ─────────────────────────────────────────────────
            for detection in tile_detections:

                pts = detection["mask_px"]

                if pts is None or len(pts) < 3:
                    continue

                # مطابق للـ Notebook:
                # متوسط نقاط حدود الـ polygon
                cy = float(pts[:, 1].mean())
                cx = float(pts[:, 0].mean())

                inside_core = (
                    core_top <= cy < core_bottom
                    and core_left <= cx < core_right
                )

                if not inside_core:
                    continue

                detections.append(detection)

        logger.info(
            "_run_inference: %d core-owned detections "
            "from %d tiles",
            len(detections),
            tiles_n,
        )

        return detections, tiles_n

    def _extract_detections(
        self, result, offset_x: int, offset_y: int,
        img_w: int, img_h: int
    ) -> List[dict]:
        dets = []
        if result.masks is None:
            return dets

        for i, mask in enumerate(result.masks.xy):
            pts = mask.astype(int).copy()
            pts[:, 0] = np.clip(pts[:, 0] + offset_x, 0, img_w - 1)
            pts[:, 1] = np.clip(pts[:, 1] + offset_y, 0, img_h - 1)

            x1 = int(pts[:, 0].min())
            y1 = int(pts[:, 1].min())
            x2 = int(pts[:, 0].max())
            y2 = int(pts[:, 1].max())

            conf = float(result.boxes.conf[i]) if result.boxes is not None else 0.0

            dets.append({
                "mask_px": pts,
                "bbox":    [x1, y1, x2, y2],
                "conf":    round(conf, 3),
            })
        return dets

    def _draw(self, img, detections, mode, mask_color, bbox_color, alpha):
        overlay = img.copy()
        for det in detections:
            pts  = det["mask_px"]
            bbox = det["bbox"]
            if mode in ("mask", "both"):
                cv2.fillPoly(overlay, [pts], mask_color)
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, bbox_color, 2)
            if mode in ("bbox", "both"):
                x1, y1, x2, y2 = bbox
                cv2.rectangle(img, (x1, y1), (x2, y2), bbox_color, 2)
        if mode in ("mask", "both"):
            img = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)
        return img
    

    def _load_image(self, source: Union[str, bytes]) -> Optional[np.ndarray]:
        try:
            if isinstance(source, bytes):
                # bytes مباشرة بدون temp file
                with rasterio.open(io.BytesIO(source)) as src:
                    if src.count >= 3:
                        img = src.read([1, 2, 3]).transpose(1, 2, 0)
                    else:
                        band = src.read(1)
                        img  = np.stack([band, band, band], axis=-1)
                return self._normalize(img)

            # path عادي
            path   = Path(source)
            suffix = path.suffix.lower()

            if suffix in (".tif", ".tiff"):
                with rasterio.open(str(path)) as src:
                    if src.count >= 3:
                        img = src.read([1, 2, 3]).transpose(1, 2, 0)
                    else:
                        band = src.read(1)
                        img  = np.stack([band, band, band], axis=-1)
            else:
                img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if img is None:
                    return None
                if len(img.shape) == 2:
                    img = np.stack([img, img, img], axis=-1)
                elif img.shape[2] == 4:
                    img = img[:, :, :3]
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            return self._normalize(img)

        except Exception as e:
            logger.error(f"_load_image error: {e}")
            return None