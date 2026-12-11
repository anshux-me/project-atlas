# Level 3 Engineering Questionnaire — Answers

1. **Hybrid Architecture & Sampling Rate**:
   `VisionGrounder` (`candidate/vision/grounder.py`) runs plain-English VLM/LLM grounding asynchronously in a background `threading.Thread` so `SegmenterTracker.process_frame()` (`candidate/vision/segmenter_tracker.py`) never blocks on network calls. On CPU at `640x480`, the local HSV + morphology + connected-components loop measured **avg 0.85 ms (1171.3 FPS)** and **p95 1.50 ms** across 60 frames.

2. **Mask Image Processing**:
   Each frame's binary mask is cleaned with morphological opening and closing (`5x5` ellipse kernel) followed by `cv2.connectedComponentsWithStats` to select the largest foreground component. Centroid, area, and principal-axis orientation angle are computed directly from `cv2.moments` (`mu20, mu02, mu11`), and verified against a synthetic `30°` rotated rectangle (`centroid=[319.5, 239.5]`, `area=4936px`, `angle=30.27deg`).

3. **Failure & Re-Acquisition Handling**:
   Impossible frame-to-frame teleports (`> 35%` of frame diagonal) are rejected, and consecutive misses transition `TRACKING -> REACQUIRING` (up to 3 frames) `-> LOST` (`area_px = 0`, no mask hallucinated). While `REACQUIRING` or `LOST`, the tracker searches the full frame and triggers `VisionGrounder.request_async()` until the object re-enters.

4. **Live API Readiness**:
   The evaluator can set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (see `candidate/vision/.env.example`) and run `candidate/vision/.venv/bin/python candidate/vision/runner.py --prompt "<description>" --video <file>` (or `--live <cam|dir>`). An edge case that could still challenge the pipeline is a target object whose color closely matches the background under heavy lighting changes, where HSV thresholding alone may need learned feature/SAM masks.
