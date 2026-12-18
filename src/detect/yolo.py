"""
The YOLO seam: the only module in ``src/detect`` that imports ultralytics.

Everything the model offers beyond "people in this image" stops here, and so
does FR-32's pose model (``YoloPose``). The stage
sees a ``Detector`` Protocol with one method, so its tests inject a stub and need
no library, no weights and no network (NFR-R2, NFR-R8). Callers import this
module lazily, as `RallyClip.source` does for OpenCV.

Weights are a reproducibility problem, not a detail
----------------------------------------------------
``ultralytics`` downloads the weight file from GitHub on first use and caches it
outside the repository. It is not in git, not versioned by anything this project
controls, and the detections depend on it entirely. For a thesis that means a
result nobody else can reproduce from the repository alone.

``DEFAULT_WEIGHTS`` names the file and ``describe()`` reports the resolved path
and its size, so a run can at least say what it used. Pinning the ultralytics
version in ``requirements.txt`` and recording the file's checksum in CONTEXT.md
is the rest of the fix, and it is not done yet.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from src.dataset.schema import Rect

DEFAULT_WEIGHTS = "yolov8m.pt"
"""Measured on the reference clip: n, s, m and l all find 9-11 people on the
court, so the larger models buy nothing here, and m is the point where the
count stops improving. The difference between them is how much of the crowd
they find, which this stage discards anyway."""

DEFAULT_POSE_WEIGHTS = "yolov8m-pose.pt"
"""FR-32's pose model, the same size as ``DEFAULT_WEIGHTS``. Measured
2026-12-16 on the 18 USA - Brazil sets: over the second before each, every one
of 499 frames with a setter box has a pose overlapping it 0.64 or more, and the
weakest of his shoulder, elbow and wrist points scores 0.54 or more in 95% of
them. Fetched from GitHub on first use, like ``DEFAULT_WEIGHTS``."""

PERSON_CLASS = "person"
BALL_CLASS = "sports ball"


class YoloDetector:
    """A ``Detector`` backed by an ultralytics YOLO model.

    Loads the model once, on first use rather than in ``__init__``, so building
    the object costs nothing and a stage that is constructed and never run does
    not fetch 50 MB.
    """

    def __init__(
        self,
        weights: str = DEFAULT_WEIGHTS,
        confidence: float = 0.2,
        image_size: Optional[int] = None,
    ) -> None:
        """Record what to load. Nothing is loaded here.

        ``image_size`` is left at the library's default deliberately: measured on
        the reference clip, raising it to 960 or 1280 found no more players and
        in some frames found fewer, while costing three to six times the time.
        """
        self._weights = weights
        self._confidence = confidence
        self._image_size = image_size
        self._model: Any = None

    @property
    def model(self) -> Any:
        """Return the loaded model, loading it on first use."""
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self._weights)
        return self._model

    def people(self, image: Any) -> Sequence[tuple[Rect, float]]:
        """Return every person found in one image, as a box and a confidence."""
        options: dict[str, Any] = {"verbose": False, "conf": self._confidence}
        if self._image_size is not None:
            options["imgsz"] = self._image_size

        result = self.model(image, **options)[0]
        names = result.names

        found: list[tuple[Rect, float]] = []
        for box in result.boxes:
            if names[int(box.cls)] != PERSON_CLASS:
                continue
            left, top, right, bottom = (float(v) for v in box.xyxy[0].tolist())
            found.append(
                (
                    Rect(x=left, y=top, width=right - left, height=bottom - top),
                    float(box.conf),
                )
            )
        return found

    def balls(self, image: Any) -> Sequence[tuple[Rect, float]]:
        """Return every ball found in one image, as a box and a confidence.

        The same model and confidence as ``people``; FR-3 builds this detector
        at ``ball.min_confidence``, far lower than FR-2's, because the ball is
        small and fast and the path, not the confidence, rejects the noise.
        """
        options: dict[str, Any] = {"verbose": False, "conf": self._confidence}
        if self._image_size is not None:
            options["imgsz"] = self._image_size

        result = self.model(image, **options)[0]
        names = result.names

        found: list[tuple[Rect, float]] = []
        for box in result.boxes:
            if names[int(box.cls)] != BALL_CLASS:
                continue
            left, top, right, bottom = (float(v) for v in box.xyxy[0].tolist())
            found.append(
                (
                    Rect(x=left, y=top, width=right - left, height=bottom - top),
                    float(box.conf),
                )
            )
        return found

    def people_and_balls(
        self, image: Any
    ) -> tuple[list[tuple[Rect, float]], list[tuple[Rect, float]]]:
        """Return the people and the balls in one image from a single model call.

        At this detector's confidence; FR-2 drops people under its own
        threshold, so one call at FR-3's lower one serves both stages. A box
        under a threshold never suppresses one above it, so FR-2's people are
        the ones a separate call at its threshold would find.
        """
        options: dict[str, Any] = {"verbose": False, "conf": self._confidence}
        if self._image_size is not None:
            options["imgsz"] = self._image_size
        result = self.model(image, **options)[0]
        names = result.names
        people: list[tuple[Rect, float]] = []
        balls: list[tuple[Rect, float]] = []
        for box in result.boxes:
            name = names[int(box.cls)]
            if name not in (PERSON_CLASS, BALL_CLASS):
                continue
            left, top, right, bottom = (float(v) for v in box.xyxy[0].tolist())
            found = (Rect(x=left, y=top, width=right - left, height=bottom - top), float(box.conf))
            (people if name == PERSON_CLASS else balls).append(found)
        return people, balls

    def describe(self) -> dict[str, Any]:
        """Return what this detector is using, for the run record.

        Reports the resolved weight path and its size so a result can name the
        file it depended on. A loaded model is not required: an unloaded one
        reports the name it will load.
        """
        from pathlib import Path

        path = Path(self._weights)
        if self._model is not None:
            candidate = getattr(self._model, "ckpt_path", None)
            if candidate:
                path = Path(candidate)
        return {
            "weights": str(path),
            "weightsExist": path.is_file(),
            "weightsBytes": path.stat().st_size if path.is_file() else None,
            "confidence": self._confidence,
            "imageSize": self._image_size,
        }


class YoloPose:
    """FR-32's pose finder, backed by an ultralytics YOLO pose model.

    Loads the model on first use, as ``YoloDetector`` does. Each pose is a
    person's box, its confidence and 17 keypoints in the order of the schema's
    ``KEYPOINT_NAMES``, each ``(x, y, confidence)`` in image pixels.
    """

    def __init__(self, weights: str = DEFAULT_POSE_WEIGHTS, confidence: float = 0.1) -> None:
        """Record what to load. Nothing is loaded here."""
        self._weights = weights
        self._confidence = confidence
        self._model: Any = None

    @property
    def model(self) -> Any:
        """Return the loaded model, loading it on first use."""
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self._weights)
        return self._model

    def poses(
        self, image: Any
    ) -> list[tuple[Rect, float, list[tuple[float, float, float]]]]:
        """Return every person's pose found in one image."""
        result = self.model(image, verbose=False, conf=self._confidence)[0]
        found = []
        points = result.keypoints.xy.tolist()
        scores = result.keypoints.conf.tolist()
        for number, box in enumerate(result.boxes):
            left, top, right, bottom = (float(v) for v in box.xyxy[0].tolist())
            found.append(
                (
                    Rect(x=left, y=top, width=right - left, height=bottom - top),
                    float(box.conf),
                    [
                        (float(x), float(y), float(score))
                        for (x, y), score in zip(points[number], scores[number])
                    ],
                )
            )
        return found
