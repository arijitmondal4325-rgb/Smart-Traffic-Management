"""Video input module - opens the four directional recordings as camera feeds.

Design notes
------------
* Each direction is an independent ``DirectionVideo`` (an OpenCV ``VideoCapture``).
* ``read_frames()`` reads exactly one new frame per direction per call. This is
  the synchronisation contract: the pipeline advances all directions together,
  frame by frame, so a slow or short video never overtakes the others.
* A direction with no file or an unreadable file reports ``None`` frames and is
  flagged ``offline``. The rest of the system keeps running on the directions
  that are available.
* Live camera sources can replace any ``DirectionVideo`` later by providing a
  stream URL / device index - the reading contract stays ``read_frames()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np

from config import DIRECTIONS


@dataclass
class DirectionVideo:
    """A single directional video feed."""

    direction: str
    path: Optional[str] = None
    ok: bool = False
    error: str = ""
    fps: float = 0.0
    width: int = 0
    height: int = 0
    frame_count: int = 0
    frames_read: int = 0
    duration: float = 0.0
    _cap: object = field(default=None, repr=False)

    def open(self) -> None:
        if self.path is None or not cv2.os.path.exists(self.path):
            self.ok = False
            self.error = f"No video file found for {self.direction}."
            return
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            self.ok = False
            self.error = f"Could not open {self.path}"
            return
        self.ok = True
        self.error = ""
        self._cap = cap
        self.fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frames_read = 0
        self.duration = self.frame_count / self.fps if self.fps else 0.0

    def read(self) -> Optional[np.ndarray]:
        """Read the next frame. Returns None when finished / offline."""
        if not self.ok or self._cap is None:
            return None
        ret, frame = self._cap.read()
        if not ret:
            return None
        self.frames_read += 1
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self.ok = False


class CameraManager:
    """Manages the four directional video feeds."""

    def __init__(self, paths: Optional[Dict[str, Optional[str]]] = None) -> None:
        self.paths = paths or {d: None for d in DIRECTIONS}
        self.videos = {d: DirectionVideo(direction=d) for d in DIRECTIONS}
        for direction in DIRECTIONS:
            self.videos[direction].path = self.paths.get(direction)
        self.reopen()

    # ------------------------------------------------------------------
    def reopen(self) -> None:
        """(Re)open all four feeds, releasing any previous captures."""
        for direction in DIRECTIONS:
            self.videos[direction].release()
            self.videos[direction].path = self.paths.get(direction)
            self.videos[direction].frames_read = 0
            self.videos[direction].open()

    # ------------------------------------------------------------------
    def close(self) -> None:
        for direction in DIRECTIONS:
            self.videos[direction].release()

    # ------------------------------------------------------------------
    def read_frames(self, active_dirs: Optional[list[str]] = None) -> Dict[str, Optional[np.ndarray]]:
        """Read next frame only for active directions (green signal).
        Other directions return their last frame (paused) or None if offline.
        """
        if active_dirs is None:
            active_dirs = DIRECTIONS
        frames = {}
        for d in DIRECTIONS:
            if d in active_dirs:
                frames[d] = self.videos[d].read()
            else:
                # Paused - return last frame or None
                frames[d] = None
        return frames

    # ------------------------------------------------------------------
    @property
    def all_finished(self) -> bool:
        """True when every configured feed has run out of frames."""
        return all(v.frames_read >= v.frame_count or not v.ok for v in self.videos.values())

    @property
    def active_finished(self) -> bool:
        """True when every *ok* (uploaded) feed has finished."""
        return all(v.frames_read >= v.frame_count for v in self.videos.values() if v.ok)

    @property
    def any_available(self) -> bool:
        return any(v.ok for v in self.videos.values())

    # ------------------------------------------------------------------
    def info(self) -> Dict[str, Dict[str, object]]:
        """Status of every feed (used by the dashboard 'System Status' tab)."""
        info = {}
        for d in DIRECTIONS:
            v = self.videos[d]
            info[d] = {
                "offline": not v.ok,
                "path": v.path,
                "error": v.error,
                "fps": round(v.fps, 2),
                "width": v.width,
                "height": v.height,
                "frame_count": v.frame_count,
                "frames_read": v.frames_read,
                "duration_s": round(v.duration, 2),
                "finished": v.ok and v.frames_read >= v.frame_count,
            }
        return info