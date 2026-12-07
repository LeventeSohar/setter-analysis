"""Tests for court line detection (FR-4).

Every test but the integration section runs with no video, no image, no
OpenCV and no numpy: ``CourtDetector`` talks to a ``LineDetector`` Protocol,
and the classification works on ``LineSegment`` values the tests build
themselves (NFR-R8).

The synthetic frames are generated *from* a camera model, which is what makes
the interesting case testable without footage: a horizontal placed off the
floor plane — the net's lower edge — can be put in every frame at a known
offset and the detector must refuse to call it a court line.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.court.detector import (
    CONFIG_KEY_MAX_CROSS_ANGLE,
    CONFIG_KEY_MAX_FIT_RESIDUAL,
    CONFIG_KEY_MERGE_TOLERANCE,
    CONFIG_KEY_MIN_FRAME_SUPPORT,
    CONFIG_KEY_MIN_LINE_LENGTH,
    CONFIG_KEY_MIN_SIDE_ANGLE,
    CourtDetection,
    CourtDetector,
    CourtError,
    LineSegment,
)
from src.court.perspective import PerspectiveModel, fit
from src.courtmodel.model import CORNER_LINES, CourtLine, CourtModel
from src.dataset.schema import Point, Size

FRAME = Size(width=1280, height=720)

DEFAULTS = {
    CONFIG_KEY_MIN_LINE_LENGTH: 0.15,
    CONFIG_KEY_MAX_CROSS_ANGLE: 25.0,
    CONFIG_KEY_MIN_SIDE_ANGLE: 50.0,
    CONFIG_KEY_MERGE_TOLERANCE: 14.0,
    CONFIG_KEY_MIN_FRAME_SUPPORT: 0.6,
    CONFIG_KEY_MAX_FIT_RESIDUAL: 2.5,
}

# The camera fitted to the reference clip, to 0.44px across four lines.
REFERENCE_CAMERA = PerspectiveModel(a=-369.0, b=38982.0, c=36.78, max_residual=0.0)

# The net's lower edge on that clip: persistent, unoccluded, and 17px from
# where the far baseline belongs.
NET_EDGE_Y = 326.0


class StubConfig:
    """Minimal stand-in for the config object: dotted keys, no defaults."""

    def __init__(self, **overrides: object) -> None:
        self._values = dict(DEFAULTS)
        self._values.update(overrides)
        self.requested: list[str] = []

    def get(self, key: str) -> object:
        self.requested.append(key)
        if key not in self._values:
            raise KeyError(key)
        if self._values[key] is None:
            raise ValueError(f"config key {key} is declared but not set")
        return self._values[key]


class StubHoughConfig:
    """Config for the OpenCV detector's own five keys."""

    _VALUES = {
        "court.canny_low": 60,
        "court.canny_high": 180,
        "court.hough_threshold": 80,
        "court.hough_min_length_pixels": 90,
        "court.hough_max_gap_pixels": 12,
    }

    def get(self, key: str) -> object:
        return self._VALUES[key]


class StubLineDetector:
    """Returns a prepared set of segments per frame, so no image is needed."""

    def __init__(self, frames: list[list[LineSegment]]) -> None:
        self._frames = frames
        self.calls = 0

    def detect(self, image: object) -> tuple[LineSegment, ...]:
        segments = self._frames[self.calls]
        self.calls += 1
        return tuple(segments)


def cross(y: float, x0: float = 200.0, x1: float = 1000.0) -> LineSegment:
    """A horizontal segment at an image row, long enough to be a court line."""
    return LineSegment(start=Point(x=x0, y=y), end=Point(x=x1, y=y))


def left_side() -> LineSegment:
    """A sideline on the camera's left, steep enough to be one."""
    return LineSegment(start=Point(x=100.0, y=700.0), end=Point(x=300.0, y=300.0))


def right_side() -> LineSegment:
    """A sideline on the camera's right."""
    return LineSegment(start=Point(x=1100.0, y=700.0), end=Point(x=900.0, y=300.0))


def court_rows(court: CourtModel | None = None) -> dict[CourtLine, float]:
    """Return the image row each cross line projects to under the reference camera."""
    model = CourtModel() if court is None else court
    return {
        line: REFERENCE_CAMERA.image_y(model.line_distance(line))
        for line in model.cross_lines()
    }


def frames_of(
    *,
    include: list[CourtLine] | None = None,
    extra_rows: list[float] | None = None,
    sides: bool = True,
    count: int = 10,
) -> list[list[LineSegment]]:
    """Build identical frames holding the chosen court lines and any extras."""
    rows = court_rows()
    chosen = list(rows) if include is None else include
    segments = [cross(rows[line]) for line in chosen]
    segments.extend(cross(row) for row in (extra_rows or []))
    if sides:
        segments.extend([left_side(), right_side()])
    return [list(segments) for _ in range(count)]


def detect(frames: list[list[LineSegment]], **config: object) -> CourtDetection:
    """Run the detector over prepared frames."""
    return CourtDetector(StubConfig(**config)).classify(frames, FRAME)


# -- LineSegment geometry -----------------------------------------------------


def test_length_is_euclidean():
    segment = LineSegment(start=Point(x=0.0, y=0.0), end=Point(x=3.0, y=4.0))
    assert segment.length == pytest.approx(5.0)


def test_a_horizontal_segment_has_zero_angle():
    assert cross(100.0).angle_degrees == pytest.approx(0.0)


def test_angle_ignores_the_direction_a_detector_reported():
    forward = LineSegment(start=Point(x=0.0, y=0.0), end=Point(x=10.0, y=10.0))
    backward = LineSegment(start=Point(x=10.0, y=10.0), end=Point(x=0.0, y=0.0))
    assert forward.angle_degrees == pytest.approx(backward.angle_degrees)


def test_a_vertical_segment_has_a_ninety_degree_angle():
    segment = LineSegment(start=Point(x=5.0, y=0.0), end=Point(x=5.0, y=50.0))
    assert abs(segment.angle_degrees) == pytest.approx(90.0)


def test_angle_stays_within_plus_or_minus_ninety():
    for segment in (left_side(), right_side(), cross(10.0)):
        assert -90.0 < segment.angle_degrees <= 90.0


def test_midpoint_is_halfway():
    segment = LineSegment(start=Point(x=0.0, y=0.0), end=Point(x=10.0, y=20.0))
    assert (segment.midpoint.x, segment.midpoint.y) == (5.0, 10.0)


# -- the camera model ---------------------------------------------------------


def test_fit_recovers_a_known_camera():
    rows = [REFERENCE_CAMERA.image_y(d) for d in (0.0, 6.0, 9.0, 12.0, 18.0)]
    model = fit([0.0, 6.0, 9.0, 12.0, 18.0], rows)
    assert model.max_residual < 0.01


def test_fit_predicts_a_line_it_was_not_given():
    model = fit([0.0, 6.0, 9.0, 12.0], [REFERENCE_CAMERA.image_y(d) for d in (0, 6, 9, 12)])
    assert model.image_y(18.0) == pytest.approx(REFERENCE_CAMERA.image_y(18.0), abs=1.0)


def test_fit_needs_four_lines():
    """Three would fix three parameters exactly, so no residual could disagree."""
    assert fit([0.0, 6.0, 9.0], [691.0, 542.0, 482.0]) is None


def test_fit_accepts_exactly_four():
    assert fit([0.0, 6.0, 9.0, 12.0], [691.0, 542.0, 482.0, 430.0]) is not None


def test_the_reference_clip_lines_fit_to_under_a_pixel():
    """The four lines confirmed by eye on rally_0001."""
    model = fit([0.0, 6.0, 9.0, 12.0], [691.0, 542.0, 482.0, 430.0])
    assert model.max_residual < 1.0


def test_the_net_edge_costs_far_more_residual_than_the_true_line():
    """3.9px against 0.5px: the whole reason FR-4 fits a camera at all."""
    with_net = fit([0.0, 6.0, 9.0, 12.0, 18.0], [691.0, 542.0, 482.0, 430.0, 326.0])
    with_line = fit([0.0, 6.0, 9.0, 12.0, 18.0], [691.0, 542.0, 482.0, 430.0, 341.0])
    assert with_net.max_residual > 5.0 * with_line.max_residual


def test_fit_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError):
        fit([0.0, 6.0, 9.0, 12.0], [1.0, 2.0, 3.0])


def test_fit_rejects_repeated_distances():
    with pytest.raises(ValueError):
        fit([0.0, 6.0, 6.0, 12.0], [691.0, 542.0, 482.0, 430.0])


def test_is_consistent_compares_against_a_tolerance():
    model = PerspectiveModel(a=0.0, b=1.0, c=1.0, max_residual=3.0)
    assert model.is_consistent(3.0)
    assert not model.is_consistent(2.9)


# -- construction and config --------------------------------------------------


def test_reads_only_its_own_six_keys():
    config = StubConfig()
    CourtDetector(config)
    assert set(config.requested) == set(DEFAULTS)


def test_an_unset_key_fails_at_construction():
    with pytest.raises(ValueError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MERGE_TOLERANCE: None}))


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_rejects_an_out_of_range_length_fraction(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MIN_LINE_LENGTH: value}))


@pytest.mark.parametrize("value", [0.0, 90.0, -5.0])
def test_rejects_an_out_of_range_cross_angle(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MAX_CROSS_ANGLE: value}))


def test_rejects_a_side_angle_below_the_cross_angle():
    """Otherwise a segment would be both a cross line and a side line."""
    with pytest.raises(CourtError) as caught:
        CourtDetector(
            StubConfig(
                **{CONFIG_KEY_MAX_CROSS_ANGLE: 60.0, CONFIG_KEY_MIN_SIDE_ANGLE: 50.0}
            )
        )
    assert CONFIG_KEY_MIN_SIDE_ANGLE in str(caught.value)
    assert CONFIG_KEY_MAX_CROSS_ANGLE in str(caught.value)


def test_rejects_equal_angle_bounds():
    with pytest.raises(CourtError):
        CourtDetector(
            StubConfig(
                **{CONFIG_KEY_MAX_CROSS_ANGLE: 25.0, CONFIG_KEY_MIN_SIDE_ANGLE: 25.0}
            )
        )


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_rejects_a_non_positive_merge_tolerance(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MERGE_TOLERANCE: value}))


@pytest.mark.parametrize("value", [0.0, 1.5, -0.2])
def test_rejects_an_out_of_range_frame_support(value: float):
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MIN_FRAME_SUPPORT: value}))


def test_rejects_a_non_positive_fit_residual():
    with pytest.raises(CourtError):
        CourtDetector(StubConfig(**{CONFIG_KEY_MAX_FIT_RESIDUAL: 0.0}))


def test_construction_does_not_touch_the_detector():
    stub = StubLineDetector([[]])
    CourtDetector(StubConfig(), detector=stub)
    assert stub.calls == 0


def test_court_is_exposed():
    assert isinstance(CourtDetector(StubConfig()).court, CourtModel)


# -- the clean case -----------------------------------------------------------


def test_a_full_court_resolves():
    detection = detect(frames_of())
    assert detection.is_resolved


def test_a_full_court_finds_every_line():
    detection = detect(frames_of())
    assert len(detection.lines) == 7


def test_every_cross_line_is_labelled_correctly():
    rows = court_rows()
    detection = detect(frames_of())
    for line, row in rows.items():
        assert detection.lines[line].midpoint.y == pytest.approx(row, abs=1.0)


def test_the_left_sideline_is_the_one_on_the_cameras_left():
    detection = detect(frames_of())
    left = detection.lines[CourtLine.LEFT_SIDELINE]
    right = detection.lines[CourtLine.RIGHT_SIDELINE]
    assert left.midpoint.x < right.midpoint.x


def test_a_full_court_fits_a_camera_model():
    detection = detect(frames_of())
    assert detection.model is not None
    assert detection.model.max_residual < 1.0


def test_a_full_court_is_confident():
    assert detect(frames_of()).confidence > 0.9


def test_every_line_has_full_frame_support():
    detection = detect(frames_of())
    assert all(value == pytest.approx(1.0) for value in detection.support.values())


def test_has_corners_is_true_for_a_full_court():
    assert detect(frames_of()).has_corners()


def test_nothing_is_missing_from_a_full_court():
    assert detect(frames_of()).missing() == ()


# -- the net's lower edge -----------------------------------------------------


def test_the_net_edge_is_not_called_a_court_line():
    """The headline case: 17px off the floor plane, in every frame."""
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    rows = [segment.midpoint.y for segment in detection.lines.values()]
    assert NET_EDGE_Y not in rows


def test_the_net_edge_does_not_displace_the_far_baseline():
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    expected = court_rows()[CourtLine.FAR_BASELINE]
    assert detection.lines[CourtLine.FAR_BASELINE].midpoint.y == pytest.approx(
        expected, abs=1.0
    )


def test_the_net_edge_is_reported_as_rejected():
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    assert any(segment.midpoint.y == NET_EDGE_Y for segment in detection.rejected)


def test_a_rejected_near_miss_is_explained_as_the_net():
    detection = detect(frames_of(extra_rows=[NET_EDGE_Y]))
    assert any("net" in note for note in detection.notes)


def test_the_court_still_resolves_with_the_net_present():
    assert detect(frames_of(extra_rows=[NET_EDGE_Y])).is_resolved


def test_a_full_frame_banner_is_rejected_by_the_sideline_band():
    """The DECATHLON board sits above the court, outside the sidelines' span."""
    detection = detect(frames_of(extra_rows=[120.0]))
    assert any("outside the band" in note for note in detection.notes)


# -- an occluded far baseline, as on the reference clip ------------------------


def test_a_missing_far_baseline_leaves_the_court_unresolved():
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    assert not detection.is_resolved


def test_a_missing_corner_line_is_named():
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    assert any("FAR_BASELINE" in note for note in detection.notes)


def test_the_model_still_places_a_line_it_never_saw():
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    predicted = detection.predicted_y(CourtLine.FAR_BASELINE)
    assert predicted == pytest.approx(court_rows()[CourtLine.FAR_BASELINE], abs=2.0)


def test_a_predicted_line_is_not_reported_as_detected():
    """Inference must never be mistaken for detection."""
    detection = detect(
        frames_of(include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE])
    )
    assert CourtLine.FAR_BASELINE not in detection.lines
    assert CourtLine.FAR_BASELINE in detection.missing()


def test_the_net_edge_is_not_promoted_when_the_far_baseline_is_absent():
    """The exact failure seen on rally_0001 before the camera model existed."""
    detection = detect(
        frames_of(
            include=[l for l in court_rows() if l is not CourtLine.FAR_BASELINE],
            extra_rows=[NET_EDGE_Y],
        )
    )
    assert CourtLine.FAR_BASELINE not in detection.lines


def test_predicted_y_is_none_for_a_sideline():
    """The camera model maps distance along the court, not across it."""
    assert detect(frames_of()).predicted_y(CourtLine.LEFT_SIDELINE) is None


def test_predicted_y_is_none_without_a_model():
    assert CourtDetection().predicted_y(CourtLine.FAR_BASELINE) is None


# -- frame support ------------------------------------------------------------


def test_a_line_in_too_few_frames_is_dropped():
    frames = frames_of(count=10)
    frames[0].append(cross(600.0))
    detection = detect(frames)
    assert all(
        segment.midpoint.y != 600.0 for segment in detection.lines.values()
    )


def test_dropping_an_unsupported_line_is_reported():
    frames = frames_of(count=10)
    frames[0].append(cross(600.0))
    assert any("fewer than" in note for note in detect(frames).notes)


def test_a_line_in_most_frames_is_kept():
    rows = court_rows()
    frames = frames_of(count=10, include=list(rows))
    for frame in frames[:2]:
        frame.remove(cross(rows[CourtLine.CENTRE_LINE]))
    detection = detect(frames)
    assert CourtLine.CENTRE_LINE in detection.lines
    assert detection.support[CourtLine.CENTRE_LINE] == pytest.approx(0.8)


def test_support_is_reported_per_line():
    detection = detect(frames_of())
    assert set(detection.support) == set(detection.lines)


def test_confidence_is_capped_by_the_weakest_support():
    rows = court_rows()
    frames = frames_of(count=10, include=list(rows))
    for frame in frames[:3]:
        frame.remove(cross(rows[CourtLine.CENTRE_LINE]))
    assert detect(frames).confidence <= 0.7 + 1e-9


# -- merging fragments --------------------------------------------------------


def test_fragments_of_one_line_become_one_line():
    """A Hough transform splits a real line; the stage must not count them twice."""
    rows = court_rows()
    frames = frames_of()
    for frame in frames:
        frame.append(cross(rows[CourtLine.CENTRE_LINE] + 4.0, x0=300.0, x1=900.0))
    assert len(detect(frames).lines) == 7


def test_the_longest_fragment_represents_its_line():
    rows = court_rows()
    frames = frames_of()
    for frame in frames:
        frame.append(cross(rows[CourtLine.NEAR_BASELINE] + 3.0, x0=0.0, x1=1270.0))
    detection = detect(frames)
    assert detection.lines[CourtLine.NEAR_BASELINE].length == pytest.approx(1270.0)


# -- rejection ----------------------------------------------------------------


def test_a_short_segment_is_rejected():
    frames = frames_of()
    stub = cross(650.0, x0=500.0, x1=560.0)
    for frame in frames:
        frame.append(stub)
    assert stub in detect(frames).rejected


def test_a_diagonal_segment_is_rejected():
    """Neither flat enough for a cross line nor steep enough for a sideline."""
    frames = frames_of()
    diagonal = LineSegment(start=Point(x=300.0, y=400.0), end=Point(x=800.0, y=700.0))
    for frame in frames:
        frame.append(diagonal)
    assert diagonal in detect(frames).rejected


def test_no_frames_reports_rather_than_raising():
    detection = detect([])
    assert not detection.is_resolved
    assert detection.notes


def test_nothing_usable_reports_rather_than_raising():
    detection = detect([[cross(100.0, x0=0.0, x1=10.0)] for _ in range(5)])
    assert not detection.is_resolved
    assert detection.confidence == 0.0


def test_an_empty_detection_has_no_confidence():
    assert CourtDetection().confidence == 0.0


# -- errors -------------------------------------------------------------------


def test_court_error_base_takes_a_plain_message():
    assert str(CourtError("plain")) == "plain"


def test_a_zero_frame_size_raises():
    """Bad wiring raises; bad footage reports."""
    with pytest.raises(CourtError):
        CourtDetector(StubConfig()).detect([object()], Size(width=0, height=720))


def test_a_missing_opencv_becomes_a_court_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "src.court.hough":
            raise ModuleNotFoundError("No module named 'cv2'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(CourtError) as caught:
        CourtDetector(StubConfig()).detector
    assert "opencv-python" in str(caught.value)


def test_detect_calls_the_line_detector_once_per_frame():
    stub = StubLineDetector(frames_of(count=4))
    CourtDetector(StubConfig(), detector=stub).detect([object()] * 4, FRAME)
    assert stub.calls == 4


def test_detect_and_classify_agree():
    frames = frames_of(count=3)
    stub = StubLineDetector([list(frame) for frame in frames])
    through_detect = CourtDetector(StubConfig(), detector=stub).detect(
        [object()] * 3, FRAME
    )
    through_classify = CourtDetector(StubConfig()).classify(frames, FRAME)
    assert through_detect.lines.keys() == through_classify.lines.keys()


# -- corner lines -------------------------------------------------------------


def test_corner_lines_are_the_four_that_bound_the_court():
    assert CORNER_LINES == {
        CourtLine.NEAR_BASELINE,
        CourtLine.FAR_BASELINE,
        CourtLine.LEFT_SIDELINE,
        CourtLine.RIGHT_SIDELINE,
    }


def test_resolved_means_every_corner_line_was_found():
    detection = detect(frames_of())
    assert detection.is_resolved == CORNER_LINES.issubset(detection.lines)


def test_losing_a_sideline_loses_the_court():
    frames = [[segment for segment in frame if segment != right_side()] for frame in frames_of()]
    assert not detect(frames).is_resolved


# -- integration: the real Hough detector against a drawn court ---------------
#
# OpenCV is requested through a fixture, never imported at module level: a
# module-level pytest.importorskip skips the whole file, unit tests included.


@pytest.fixture
def cv2():
    """OpenCV, or skip just the tests that need a real detector."""
    return pytest.importorskip("cv2", reason="OpenCV is not installed")


@pytest.fixture
def drawn_court(cv2, tmp_path: Path) -> list[Path]:
    """Draw a court under the reference camera, plus the net's lower edge."""
    np = pytest.importorskip("numpy", reason="numpy is not installed")

    rows = court_rows()
    paths: list[Path] = []
    for index in range(4):
        image = np.full((FRAME.height, FRAME.width, 3), 40, dtype=np.uint8)
        for row in rows.values():
            cv2.line(image, (200, int(row)), (1080, int(row)), (235, 235, 235), 2)
        # The impostor: a long clean horizontal off the floor plane.
        cv2.line(
            image,
            (200, int(NET_EDGE_Y)),
            (1080, int(NET_EDGE_Y)),
            (235, 235, 235),
            2,
        )
        for segment in (left_side(), right_side()):
            cv2.line(
                image,
                (int(segment.start.x), int(segment.start.y)),
                (int(segment.end.x), int(segment.end.y)),
                (235, 235, 235),
                2,
            )
        path = tmp_path / f"frame_{index}.png"
        cv2.imwrite(str(path), image)
        paths.append(path)
    return paths


def test_the_hough_detector_finds_segments(drawn_court: list[Path], cv2):
    from src.court.hough import HoughLineDetector

    image = cv2.imread(str(drawn_court[0]))
    assert HoughLineDetector(StubHoughConfig()).detect(image)


def test_the_hough_detector_rejects_a_frame_of_the_wrong_shape(cv2):
    import numpy as np

    from src.court.hough import HoughLineDetector

    with pytest.raises(CourtError):
        HoughLineDetector(StubHoughConfig()).detect(np.zeros((2, 2, 2, 2)))


def test_the_hough_detector_rejects_no_frame(cv2):
    from src.court.hough import HoughLineDetector

    with pytest.raises(CourtError):
        HoughLineDetector(StubHoughConfig()).detect(None)


def test_the_cli_resolves_a_drawn_court(drawn_court: list[Path], capsys):
    import json

    from src.court.cli import main

    assert main([str(path) for path in drawn_court]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["isResolved"] is True
    assert summary["linesFound"] == 7


def test_the_cli_reports_the_camera_model(drawn_court: list[Path], capsys):
    import json

    from src.court.cli import main

    main([str(path) for path in drawn_court])
    model = json.loads(capsys.readouterr().out)["cameraModel"]
    assert model is not None
    assert model["maxResidualPixels"] < 2.5


def test_the_cli_writes_a_summary_file(drawn_court: list[Path], tmp_path: Path):
    import json

    from src.court.cli import main

    out = tmp_path / "court.json"
    assert main([str(path) for path in drawn_court] + ["--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["frameCount"] == 4


def test_the_cli_exits_one_on_a_missing_frame(tmp_path: Path, capsys, cv2):
    from src.court.cli import main

    assert main([str(tmp_path / "absent.png")]) == 1
    assert "error:" in capsys.readouterr().err


def test_the_cli_exits_one_on_mixed_frame_sizes(drawn_court, tmp_path: Path, cv2, capsys):
    """Frames of different sizes cannot be from one clip of a static camera."""
    import numpy as np

    from src.court.cli import main

    odd = tmp_path / "odd.png"
    cv2.imwrite(str(odd), np.zeros((100, 100, 3), dtype=np.uint8))
    assert main([str(drawn_court[0]), str(odd)]) == 1
    assert "same size" in capsys.readouterr().err


def test_the_cli_exits_two_when_no_court_resolves(tmp_path: Path, cv2, capsys):
    import numpy as np

    from src.court.cli import main

    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.zeros((720, 1280, 3), dtype=np.uint8))
    assert main([str(blank)]) == 2