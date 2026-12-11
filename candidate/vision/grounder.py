"""
Async Plain-English Vision Grounder (Level 3).

Supports OpenAI-compatible and Gemini REST APIs via environment variables
(VISION_API_URL, VISION_API_KEY, VISION_MODEL) as well as an offline/mock
mode for local development and benchmarking without paid API keys.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GroundingResult:
    bbox_norm: Optional[Tuple[float, float, float, float]]  # (x, y, w, h) in [0, 1]
    hsv_lower: Tuple[int, int, int]
    hsv_upper: Tuple[int, int, int]
    confidence: float
    timestamp_ms: float
    source: str  # "api" | "mock"


_COLOR_HSV_MAP = {
    "red": ((0, 90, 70), (12, 255, 255)),
    "blue": ((95, 80, 60), (130, 255, 255)),
    "green": ((35, 70, 60), (85, 255, 255)),
    "yellow": ((18, 90, 90), (34, 255, 255)),
    "orange": ((10, 100, 90), (22, 255, 255)),
    "white": ((0, 0, 200), (180, 40, 255)),
    "black": ((0, 0, 0), (180, 255, 75)),
}


class VisionGrounder:
    """Non-blocking plain-English semantic grounder."""

    def __init__(self, force_mock: bool = False) -> None:
        self.api_url = os.environ.get("VISION_API_URL", "").strip()
        self.api_key = os.environ.get("VISION_API_KEY", "").strip()
        self.model = os.environ.get("VISION_MODEL", "gpt-4o-mini").strip()
        self.use_mock = force_mock or not (self.api_url and self.api_key)

        self._lock = threading.Lock()
        self._in_flight = False
        self._latest: Optional[GroundingResult] = None
        self._last_request_ms: float = -1e9

    def get_latest(self) -> Optional[GroundingResult]:
        with self._lock:
            return self._latest

    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight

    def request_async(
        self, frame: np.ndarray, prompt: str, timestamp_ms: float, min_interval_ms: float = 1000.0
    ) -> bool:
        """Trigger background grounding if not already running and interval elapsed."""
        with self._lock:
            if self._in_flight or (timestamp_ms - self._last_request_ms) < min_interval_ms:
                return False
            self._in_flight = True
            self._last_request_ms = timestamp_ms

        frame_copy = frame.copy()
        t = threading.Thread(
            target=self._worker, args=(frame_copy, prompt, timestamp_ms), daemon=True
        )
        t.start()
        return True

    def _worker(self, frame: np.ndarray, prompt: str, timestamp_ms: float) -> None:
        try:
            if self.use_mock:
                result = self._mock_ground(frame, prompt, timestamp_ms)
            else:
                result = self._api_ground(frame, prompt, timestamp_ms)
            with self._lock:
                self._latest = result
        except Exception:
            pass
        finally:
            with self._lock:
                self._in_flight = False

    def _infer_hsv_from_prompt(self, prompt: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        lower_prompt = prompt.lower()
        for color, bounds in _COLOR_HSV_MAP.items():
            if color in lower_prompt:
                return bounds
        return ((0, 60, 60), (180, 255, 255))

    def _mock_ground(self, frame: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        hsv_lower, hsv_upper = self._infer_hsv_from_prompt(prompt)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))
        ys, xs = np.where(mask > 0)
        h, w = frame.shape[:2]
        if len(xs) < 25:
            return GroundingResult(None, hsv_lower, hsv_upper, 0.0, timestamp_ms, "mock")
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bbox_norm = (x0 / w, y0 / h, (x1 - x0 + 1) / w, (y1 - y0 + 1) / h)
        return GroundingResult(bbox_norm, hsv_lower, hsv_upper, 0.9, timestamp_ms, "mock")

    def _api_ground(self, frame: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        sys_prompt = (
            "Locate the target object described by the user. "
            'Return ONLY JSON: {"found": true/false, "bbox_norm": [x, y, w, h]} '
            "with normalized [0,1] coordinates."
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
            "max_tokens": 120,
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", text, re.DOTALL)
        parsed = json.loads(match.group(0)) if match else {"found": False}
        hsv_lower, hsv_upper = self._infer_hsv_from_prompt(prompt)
        if not parsed.get("found") or "bbox_norm" not in parsed:
            return GroundingResult(None, hsv_lower, hsv_upper, 0.0, timestamp_ms, "api")
        bx, by, bw, bh = [float(v) for v in parsed["bbox_norm"]]
        return GroundingResult((bx, by, bw, bh), hsv_lower, hsv_upper, 0.95, timestamp_ms, "api")
