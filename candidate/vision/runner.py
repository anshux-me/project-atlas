"""
CLI / Stream Runner for Level 3 Vision Pipeline.

Supports:
  --prompt "<plain English description>"
  --video <path.mp4>   OR   --live <camera_index | frame_dir>
Outputs:
  candidate/vision/out/tracks.jsonl
  candidate/vision/out/annotated.mp4
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker


def _iter_video(path: str) -> Iterator[Tuple[np.ndarray, float]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame, idx * (1000.0 / fps)
        idx += 1
    cap.release()


def _iter_live(source: str) -> Iterator[Tuple[np.ndarray, float]]:
    p = Path(source)
    if p.is_dir():
        files = sorted(
            [f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
        )
        for idx, f in enumerate(files):
            frame = cv2.imread(str(f))
            if frame is not None:
                yield frame, idx * (1000.0 / 30.0)
        return

    cam_idx = int(source) if source.isdigit() else 0
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live camera: {source}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    idx = 0
    failures = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 30:
                    raise RuntimeError("Webcam disconnected or failed to return frames.")
                continue
            failures = 0
            yield frame, idx * (1000.0 / 30.0)
            idx += 1
    finally:
        cap.release()


def draw_overlay(frame: np.ndarray, rec: dict, prompt: str = "") -> np.ndarray:
    out = frame.copy()
    mask_crop = rec.get("_mask_crop")
    ox, oy = rec.get("_roi_offset", (0, 0))
    if mask_crop is not None:
        mh, mw = mask_crop.shape[:2]
        roi = out[oy : oy + mh, ox : ox + mw]
        overlay = roi.copy()
        overlay[mask_crop > 0] = (0, 220, 0)
        cv2.addWeighted(overlay, 0.35, roi, 0.65, 0, roi)
        contours, _ = cv2.findContours(mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi, contours, -1, (0, 255, 255), 2)

    if rec["bbox"] is not None:
        x, y, w, h = rec["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 200, 0), 2)

    if rec["centroid_px"] is not None:
        cx, cy = int(rec["centroid_px"][0]), int(rec["centroid_px"][1])
        cv2.drawMarker(out, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        if rec["orientation_deg"] is not None:
            rad = math.radians(rec["orientation_deg"])
            ex = int(cx + 40 * math.cos(rad))
            ey = int(cy + 40 * math.sin(rad))
            cv2.arrowedLine(out, (cx, cy), (ex, ey), (255, 0, 255), 2)

    badge = f"{rec['status']} | FPS: {rec['fps_instant']} | Area: {rec['area_px']}px"
    cv2.putText(out, badge, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    if prompt:
        cv2.putText(out, f"Prompt: {prompt}", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Atlas Level 3 Vision Runner")
    parser.add_argument("--prompt", required=True, help="Plain-English object description")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to input video file")
    group.add_argument("--live", help="Camera index or directory of frames")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "out"))
    parser.add_argument("--mock", action="store_true", help="Force offline mock grounder")
    parser.add_argument("--preview", action="store_true", help="Show real-time OpenCV preview window")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_path = out_dir / "annotated.mp4"

    show_preview = args.preview or (args.live is not None and not Path(args.live).is_dir())
    tracker = SegmenterTracker(VisionGrounder(force_mock=args.mock))
    frames = _iter_video(args.video) if args.video else _iter_live(args.live)

    writer = None
    try:
        with tracks_path.open("w", encoding="utf-8") as f:
            for frame, ts_ms in frames:
                rec = tracker.process_frame(frame, ts_ms, args.prompt)
                vis = draw_overlay(frame, rec, args.prompt)
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (w, h))
                writer.write(vis)
                clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
                f.write(json.dumps(clean_rec) + "\n")

                if show_preview:
                    try:
                        cv2.imshow("Project Atlas - Level 3 Vision", vis)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), ord("Q"), 27):
                            break
                        elif key in (ord("s"), ord("S")):
                            shot_path = out_dir / f"screenshot_{rec['frame_idx']}.png"
                            cv2.imwrite(str(shot_path), vis)
                            print(f"[vision] Saved screenshot: {shot_path}")
                        elif key in (ord("r"), ord("R")):
                            tracker.reset()
                            print("[vision] Tracking reset.")
                    except cv2.error as exc:
                        print(f"[vision] GUI preview unavailable ({exc}); continuing headless.")
                        show_preview = False
    finally:
        if writer is not None:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    print(f"[vision] Saved {tracks_path} and {video_path}")


if __name__ == "__main__":
    main()
