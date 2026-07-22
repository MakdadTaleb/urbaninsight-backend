"""
UrbanInsight — YOLOv8 Inference Pipeline
"""

import io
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



class UrbanInsightPipeline:

    def __init__(
        self,
        weights_path: str,
        tile_size:      int   = 640,
        overlap:        float = 0.25,
        conf:           float = 0.25,
        device:         str   = "cpu",
        color_transfer: bool  = True,
        
    ):
        self.tile_size      = tile_size
        self.step           = int(tile_size * (1 - overlap))
        self.conf           = conf
        self.color_transfer = color_transfer
        self._tmp_dir       = tempfile.mkdtemp()
        self.model          = YOLO(str(weights_path))
        self.device         = device
        logger.info(
            f"UrbanInsightPipeline ready — "
            f"tile={tile_size}px | step={self.step}px | conf={conf}"
        )

    def predict(
        self,
        image_raw: Union[str, bytes, bytearray, memoryview, np.ndarray],
        draw_mode:  Optional[str] = None,
        mask_color: Tuple = (99, 102, 241),
        bbox_color: Tuple = (250, 204, 21),
        alpha:      float = 0.35,
    ) -> dict:
        """
        source: image path (str) أو image bytes
        draw_mode: 'mask' | 'bbox' | None — في production نضعها None
        """
        if isinstance(image_raw, np.ndarray):
            img = self._normalize(image_raw)
        elif isinstance(image_raw, (str, bytes, bytearray, memoryview)):
            img = self._load_image(image_raw)
        else:
            raise TypeError(
                f"Unsupported image type: {type(image_raw).__name__}"
            )

        if img is None:
            raise ValueError("Failed to load image")

        h, w = img.shape[:2]

        img_processed = color_transfer_lab(img) if needs_color_transfer(img) else img.copy() 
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
        if not isinstance(img, np.ndarray):
            raise TypeError(
                f"_normalize expects numpy.ndarray, got {type(img).__name__}"
            )

        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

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


    def _run_inference(self, img: np.ndarray) -> Tuple[List[dict], int]:
        h, w       = img.shape[:2]
        detections = []
        tiles_n    = 0

        mean_val = img.mean()
        if mean_val < 2.0 or mean_val > 253.0:
            logger.warning("_run_inference: image appears corrupted")
            return detections, 0

        if h < self.tile_size or w < self.tile_size:
            tile_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            res = self.model.predict(
                tile_bgr, verbose=False,
                conf=self.conf, imgsz=self.tile_size, device=self.device
            )
            detections += self._extract_detections(res[0], 0, 0, w, h)
            return detections, 1

        for r0 in range(0, h - self.tile_size + 1, self.step):
            for c0 in range(0, w - self.tile_size + 1, self.step):
                tile = img[r0:r0+self.tile_size, c0:c0+self.tile_size]
                if tile.shape[:2] != (self.tile_size, self.tile_size):
                    continue
                if tile.mean() < 2.0 or tile.mean() > 253.0:
                    continue

                tile_bgr = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
                res = self.model.predict(
                    tile_bgr, verbose=False,
                    conf=self.conf, imgsz=self.tile_size, device=self.device
                )
                tiles_n += 1
                detections += self._extract_detections(res[0], c0, r0, w, h)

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
    

    def _load_image(
        self,
        source: Union[str, bytes, bytearray, memoryview],
    ) -> Optional[np.ndarray]:
        try:
            if isinstance(source, (bytes, bytearray, memoryview)):
                # GeoTIFF bytes مباشرة بدون temp file
                raw_bytes = bytes(source)
                with rasterio.open(io.BytesIO(raw_bytes)) as src:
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