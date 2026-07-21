"""
LAB Color Transfer — Reinhard-style
شرطي: يطبق فقط لو الصورة بعيدة عن توزيع SpaceNet
"""
from typing import Dict, Tuple
import cv2
import numpy as np

DEFAULT_REF_LAB_MEAN = {'L': 83.701, 'A': 130.447, 'B': 129.677}
DEFAULT_REF_LAB_STD  = {'L': 58.292, 'A': 8.58,    'B': 6.899}

Z_THRESHOLD_COMBINED   = 1.0
Z_THRESHOLD_PERCHANNEL = 1.5


def _lab_mean_std(img_rgb: np.ndarray) -> Tuple[Dict, Dict]:
    lab  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mean = {'L': float(lab[:,:,0].mean()), 'A': float(lab[:,:,1].mean()), 'B': float(lab[:,:,2].mean())}
    std  = {'L': float(lab[:,:,0].std()),  'A': float(lab[:,:,1].std()),  'B': float(lab[:,:,2].std())}
    return mean, std


def needs_color_transfer(img_rgb: np.ndarray) -> bool:
    mean, _ = _lab_mean_std(img_rgb)
    z = {ch: abs(mean[ch] - DEFAULT_REF_LAB_MEAN[ch]) / max(DEFAULT_REF_LAB_STD[ch], 1e-6)
         for ch in ('L', 'A', 'B')}
    combined = float(np.sqrt(np.mean([z[ch]**2 for ch in ('L', 'A', 'B')])))
    return combined > Z_THRESHOLD_COMBINED or any(v > Z_THRESHOLD_PERCHANNEL for v in z.values())


def color_transfer_lab(img_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = lab.copy()
    src_mean, src_std = _lab_mean_std(img_rgb)
    for i, ch in enumerate(('L', 'A', 'B')):
        if src_std[ch] < 1e-6:
            continue
        out[:,:,i] = (
            (lab[:,:,i] - src_mean[ch]) / src_std[ch]
            * DEFAULT_REF_LAB_STD[ch] + DEFAULT_REF_LAB_MEAN[ch]
        )
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)