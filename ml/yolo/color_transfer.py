"""
LAB Color Transfer — v2
شرطي: يطبق فقط لو الصورة بعيدة عن توزيع SpaceNet (بالمتوسط أو بالتباين).
المرجع محمّل من دراسة SpaceNet2 حقيقية (50 صورة، 1101 قصة بناية) —
sn2_color_contrast_study.json — مع fallback لقيم يدوية لو الملف مفقود.
التصحيح نفسو: Histogram Matching (CDF) لو المرجع فيه histograms، وإلا
mean/std rescale (الطريقة الأقدم).
"""
import json
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import cv2
import numpy as np

logger = logging.getLogger(__name__)

_STUDY_PATH_CANDIDATES = [
    Path("models/sn2_color_contrast_study.json"),
    Path(__file__).resolve().parent / "sn2_color_contrast_study.json",
]

Z_THRESHOLD_COMBINED   = 1.0
Z_THRESHOLD_CONTRAST   = 1.0
Z_THRESHOLD_PERCHANNEL = 1.5

_REF: Optional[dict] = None


def _load_reference() -> dict:
    """يحمّل مرة واحدة (module-level cache) ويعيد استخدامها بكل نداء لاحق."""
    global _REF
    if _REF is not None:
        return _REF

    for p in _STUDY_PATH_CANDIDATES:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            scene = data["scene_level"]
            _REF = {
                "mean":          {ch: scene["aggregate_LAB"][ch]["mean"] for ch in "LAB"},
                "std":           {ch: scene["aggregate_LAB"][ch]["std"] for ch in "LAB"},
                "contrast_mean": {ch: scene["contrast_distribution"][ch]["mean_of_stds"] for ch in "LAB"},
                "contrast_std":  {ch: scene["contrast_distribution"][ch]["std_of_stds"] for ch in "LAB"},
                "histograms":    {ch: np.array(scene["reference_histograms"][ch]) for ch in "LAB"},
            }
            logger.info(f"color_transfer: reference loaded from {p}")
            return _REF

    logger.warning(
        "color_transfer: sn2_color_contrast_study.json not found in %s — "
        "using manual fallback values (no contrast/histogram data)",
        _STUDY_PATH_CANDIDATES,
    )
    fallback_mean = {"L": 83.701, "A": 130.447, "B": 129.677}
    fallback_std  = {"L": 58.292, "A": 8.58, "B": 6.899}
    _REF = {
        "mean": fallback_mean, "std": fallback_std,
        "contrast_mean": fallback_std, "contrast_std": {"L": 10, "A": 2, "B": 2},
        "histograms": None,
    }
    return _REF


def _lab_mean_std(img_rgb: np.ndarray) -> Tuple[Dict, Dict]:
    lab  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mean = {"L": float(lab[:,:,0].mean()), "A": float(lab[:,:,1].mean()), "B": float(lab[:,:,2].mean())}
    std  = {"L": float(lab[:,:,0].std()),  "A": float(lab[:,:,1].std()),  "B": float(lab[:,:,2].std())}
    return mean, std


def needs_color_transfer(img_rgb: np.ndarray) -> bool:
    """
    v2: يفحص انحراف المتوسط *و* التباين (RMS Z-score)، مش المتوسط بس —
    صورة بمتوسط مطابق بس تباين مختلف كانت تفلت من الفحص القديم.
    """
    ref = _load_reference()
    mean, std = _lab_mean_std(img_rgb)

    mean_z = {ch: abs(mean[ch] - ref["mean"][ch]) / max(ref["std"][ch], 1e-6) for ch in "LAB"}
    combined_mean_z = float(np.sqrt(np.mean([mean_z[ch] ** 2 for ch in "LAB"])))

    contrast_z = {ch: abs(std[ch] - ref["contrast_mean"][ch]) / max(ref["contrast_std"][ch], 1e-6) for ch in "LAB"}
    combined_contrast_z = float(np.sqrt(np.mean([contrast_z[ch] ** 2 for ch in "LAB"])))

    return (
        combined_mean_z > Z_THRESHOLD_COMBINED
        or combined_contrast_z > Z_THRESHOLD_CONTRAST
        or any(v > Z_THRESHOLD_PERCHANNEL for v in mean_z.values())
    )


def _match_channel_to_histogram(channel_u8: np.ndarray, ref_hist_pmf: np.ndarray) -> np.ndarray:
    """CDF matching كلاسيكي — يحوّل قناة uint8 لتطابق histogram مرجعي (PMF)."""
    src_hist, _ = np.histogram(channel_u8, bins=256, range=(0, 255))
    src_cdf = np.cumsum(src_hist).astype(np.float64)
    src_cdf /= max(src_cdf[-1], 1e-12)
    ref_cdf = np.cumsum(ref_hist_pmf.astype(np.float64))
    ref_cdf /= max(ref_cdf[-1], 1e-12)
    lut = np.zeros(256, dtype=np.uint8)
    ref_idx = 0
    for src_val in range(256):
        while ref_idx < 255 and ref_cdf[ref_idx] < src_cdf[src_val]:
            ref_idx += 1
        lut[src_val] = ref_idx
    return lut[channel_u8]


def color_transfer_lab(img_rgb: np.ndarray) -> np.ndarray:
    """
    v2: Histogram Matching (يطابق شكل التوزيع كامل) لو المرجع فيه
    histograms محمّلة، وإلا mean/std rescale (الطريقة الأقدم، fallback فقط).
    """
    ref = _load_reference()
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    out = lab.copy()

    if ref.get("histograms") is not None:
        for i, ch in enumerate("LAB"):
            out[:, :, i] = _match_channel_to_histogram(lab[:, :, i], ref["histograms"][ch])
        return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)

    lab_f = lab.astype(np.float32)
    src_mean, src_std = _lab_mean_std(img_rgb)
    for i, ch in enumerate("LAB"):
        if src_std[ch] < 1e-6:
            continue
        out[:, :, i] = np.clip(
            (lab_f[:, :, i] - src_mean[ch]) / src_std[ch] * ref["std"][ch] + ref["mean"][ch], 0, 255
        ).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)