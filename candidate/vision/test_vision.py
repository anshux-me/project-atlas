"""
Verification & CPU FPS Benchmark for Level 3 Vision Pipeline.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grounder import VisionGrounder
from runner import draw_overlay
from segmenter_tracker import SegmenterTracker, extract_mask_geometry


def test_geometry_unit() -> None:
    """Verify centroid, area, and orientation_deg on a synthetic rotated rectangle."""
    mask = np.zeros((480, 640), dtype=np.uint8)
    center = (320, 240)
    size = (120, 40)
    angle_deg = 30.0
    rect = (center, size, angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(mask, [box], 255)

    geom = extract_mask_geometry(mask, (480, 640))
    assert geom is not None, "Geometry extraction returned None"
    cx, cy = geom["centroid_px"]
    assert abs(cx - 320.0) < 2.0 and abs(cy - 240.0) < 2.0, f"Bad centroid: {geom['centroid_px']}"
    assert abs(geom["area_px"] - 120 * 40) < 250, f"Bad area: {geom['area_px']}"
    assert abs(geom["orientation_deg"] - 30.0) < 3.0, f"Bad angle: {geom['orientation_deg']}"
    print(
        f"[PASS] Geometry unit test: centroid={geom['centroid_px']}, "
        f"area={geom['area_px']}px, angle={geom['orientation_deg']}deg"
    )


def test_e2e_and_benchmark() -> None:
    """End-to-end synthetic video test (TRACKING -> LOST -> REACQUIRING -> TRACKING) + FPS."""
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_path = out_dir / "annotated.mp4"

    tracker = SegmenterTracker(VisionGrounder(force_mock=True))
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
    )

    latencies_ms = []
    statuses = []
    with tracks_path.open("w", encoding="utf-8") as f:
        for i in range(60):
            frame = np.full((480, 640, 3), 35, dtype=np.uint8)
            # Frames 25..34: object absent/occluded to test LOST & re-acquisition
            if not (25 <= i <= 34):
                cx = 120 + i * 6
                cy = 240
                cv2.circle(frame, (cx, cy), 32, (0, 0, 220), -1)  # Red object in BGR

            t0 = time.perf_counter()
            rec = tracker.process_frame(frame, i * 33.33, "the red coffee mug")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            statuses.append(rec["status"])

            vis = draw_overlay(frame, rec)
            writer.write(vis)
            clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
            f.write(json.dumps(clean_rec) + "\n")

    writer.release()

    assert "TRACKING" in statuses[:25], "Did not track before occlusion"
    assert "LOST" in statuses[25:35], "Did not report LOST during absence"
    assert "TRACKING" in statuses[35:], "Did not re-acquire after occlusion"

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    avg_fps = 1000.0 / avg_ms
    assert avg_fps >= 15.0, f"FPS too low: {avg_fps:.1f}"
    print(
        f"[PASS] E2E & Benchmark: frames=60, avg={avg_ms:.2f}ms ({avg_fps:.1f} FPS), "
        f"p95={p95_ms:.2f}ms, statuses verified (TRACKING -> LOST -> TRACKING)"
    )


if __name__ == "__main__":
    test_geometry_unit()
    test_e2e_and_benchmark()
