"""Vehicle detector - wraps an Ultralytics YOLO model with tracking enabled.

``track()`` returns detections plus an annotated frame. Track IDs come from the
built-in ByteTrack tracker (``persist=True``) so the same vehicle is not
re-counted across frames by the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    VEHICLE_CLASSES,
    EMERGENCY_VEHICLE_CLASSES,
    YOLO_CONFIDENCE,
    YOLO_DEVICE,
    YOLO_IMGSZ,
    YOLO_IOU,
)


@dataclass
class Detection:
    """One detected vehicle."""

    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int]
    is_emergency: bool = False


class VehicleDetector:
    """Lazy-loading YOLO detector. Safe to keep alive across the app lifetime."""

    def __init__(
        self,
        model_path,
        confidence: float = YOLO_CONFIDENCE,
        iou: float = YOLO_IOU,
        imgsz: int = YOLO_IMGSZ,
        device: str = YOLO_DEVICE,
        vehicle_classes: Optional[Dict[int, str]] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.vehicle_classes = dict(vehicle_classes or VEHICLE_CLASSES)
        self._model = None

    # ------------------------------------------------------------------
    def _load(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path, verbose=False)
        return self._model

    # ------------------------------------------------------------------
    def track(
        self,
        frame: np.ndarray,
    ) -> Tuple[List[Detection], np.ndarray]:
        """Run tracking detection on one frame.

        Returns ``(detections, annotated_frame_bgr)``.
        """
        model = self._load()
        results = model.track(
            frame,
            persist=True,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        result = results[0]

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            ids = boxes.id
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                if cls_id not in self.vehicle_classes:
                    continue
                # Check if this vehicle class is an emergency vehicle type
                is_emergency = cls_id in EMERGENCY_VEHICLE_CLASSES
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].cpu().numpy()]
                track_id = int(ids[i].item()) if ids is not None else None
                detections.append(
                    Detection(
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        cx=(x1 + x2) / 2.0, cy=(y1 + y2) / 2.0,
                        class_id=cls_id,
                        class_name=self.vehicle_classes[cls_id],
                        confidence=conf,
                        track_id=track_id,
                        is_emergency=is_emergency,  # type: ignore[attr-defined]
                    )
                )

        annotated = result.plot() if len(result.boxes or []) else np.asarray(frame).copy()
        return detections, np.asarray(annotated)