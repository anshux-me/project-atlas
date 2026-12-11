"""
High-FPS Local Segmentation, Morphological Mask Cleaning, and Spatial Geometry (Level 3).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from grounder import VisionGrounder


def extract_mask_geometry(
    mask: np.ndarray, frame_shape: Tuple[int, int]
) -> Optional[Dict[str, Any]]:
    """
    Clean binary mask (morphological open/close + largest connected component)
    and compute centroid, tight bbox, orientation_deg, and area directly from the mask.
    """
    h, w = frame_shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return None

    # Pick largest foreground component (label 0 is background)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    area_px = int(stats[best_idx, cv2.CC_STAT_AREA])
    if area_px < 25:
        return None

    comp_mask = (labels == best_idx).astype(np.uint8) * 255
    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])

    m = cv2.moments(comp_mask, binaryImage=True)
    if m["m00"] <= 0:
        return None
    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])

    # Principal-axis orientation from central moments
    mu20 = m["mu20"] / m["m00"]
    mu02 = m["mu02"] / m["m00"]
    mu11 = m["mu11"] / m["m00"]
    orientation_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(orientation_rad)

    return {
        "mask": comp_mask,
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / w, 4), round(cy / h, 4)],
        "bbox": [x, y, bw, bh],
        "orientation_deg": round(orientation_deg, 2),
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / (w * h), 3),
    }


class SegmenterTracker:
    """Combines async VisionGrounder with fast local HSV+morphology tracking."""

    def __init__(self, grounder: Optional[VisionGrounder] = None) -> None:
        self.grounder = grounder or VisionGrounder()
        self._frame_idx = 0
        self._status = "REACQUIRING"
        self._last_centroid: Optional[Tuple[float, float]] = None
        self._last_bbox: Optional[Tuple[int, int, int, int]] = None
        self._last_ts_ms: Optional[float] = None
        self._miss_count = 0
        self._max_jump_frac = 0.35

    def reset(self) -> None:
        """Reset tracking state for re-acquisition."""
        self._status = "REACQUIRING"
        self._last_centroid = None
        self._last_bbox = None
        self._miss_count = 0

    def process_frame(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]

        # Trigger async grounding on startup, periodic keyframes, or when not TRACKING
        if self._status != "TRACKING" or (self._frame_idx % 30 == 0):
            self.grounder.request_async(frame, description, timestamp_ms, min_interval_ms=500.0)

        grounding = self.grounder.get_latest()
        vlm_age_ms = (
            round(timestamp_ms - grounding.timestamp_ms, 1) if grounding is not None else -1.0
        )

        hsv_lower, hsv_upper = (
            (grounding.hsv_lower, grounding.hsv_upper)
            if grounding is not None
            else self.grounder._infer_hsv_from_prompt(description)
        )

        # Restrict search to expanded ROI when TRACKING, else full frame
        roi_offset = (0, 0)
        if self._status == "TRACKING" and self._last_bbox is not None:
            bx, by, bw, bh = self._last_bbox
            pad_x = max(40, int(bw * 0.8))
            pad_y = max(40, int(bh * 0.8))
            x0 = max(0, bx - pad_x)
            y0 = max(0, by - pad_y)
            x1 = min(w, bx + bw + pad_x)
            y1 = min(h, by + bh + pad_y)
            crop = frame[y0:y1, x0:x1]
            roi_offset = (x0, y0)
        else:
            crop = frame

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        raw_mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))
        geom = extract_mask_geometry(raw_mask, (crop.shape[0], crop.shape[1]))

        # Map crop coordinates back to full frame
        if geom is not None and roi_offset != (0, 0):
            ox, oy = roi_offset
            geom["centroid_px"] = [
                round(geom["centroid_px"][0] + ox, 2),
                round(geom["centroid_px"][1] + oy, 2),
            ]
            geom["centroid_norm"] = [
                round(geom["centroid_px"][0] / w, 4),
                round(geom["centroid_px"][1] / h, 4),
            ]
            gx, gy, gw, gh = geom["bbox"]
            geom["bbox"] = [gx + ox, gy + oy, gw, gh]

        # Reject impossible frame-to-frame teleports
        if geom is not None and self._last_centroid is not None and self._status == "TRACKING":
            dx = geom["centroid_px"][0] - self._last_centroid[0]
            dy = geom["centroid_px"][1] - self._last_centroid[1]
            jump = math.hypot(dx, dy)
            if jump > self._max_jump_frac * math.hypot(w, h):
                geom = None

        if geom is not None:
            self._miss_count = 0
            self._status = "TRACKING"
            self._last_centroid = (geom["centroid_px"][0], geom["centroid_px"][1])
            self._last_bbox = tuple(geom["bbox"])
        else:
            self._miss_count += 1
            self._status = "REACQUIRING" if self._miss_count <= 3 else "LOST"
            if self._status == "LOST":
                self._last_bbox = None

        dt_ms = (time.perf_counter() - t0) * 1000.0
        fps_instant = round(1000.0 / max(dt_ms, 0.01), 1)
        self._last_ts_ms = timestamp_ms
        idx = self._frame_idx
        self._frame_idx += 1

        if geom is None:
            return {
                "frame_idx": idx,
                "timestamp_ms": round(timestamp_ms, 2),
                "status": self._status,
                "centroid_px": None,
                "centroid_norm": None,
                "bbox": None,
                "orientation_deg": None,
                "area_px": 0,
                "area_pct": 0.0,
                "fps_instant": fps_instant,
                "vlm_sync_age_ms": vlm_age_ms,
                "_mask_crop": None,
                "_roi_offset": (0, 0),
            }

        return {
            "frame_idx": idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self._status,
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_age_ms,
            "_mask_crop": geom["mask"],
            "_roi_offset": roi_offset,
        }
