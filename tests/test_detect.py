"""
Tests for FR-2, player detection.

The stage's whole job is deciding which detected people are on the court, so
that is what these test. The detector itself is behind a Protocol and every test
here injects a stub: no model, no weight file, no network, no OpenCV (NFR-R8).

The transform below is deliberately affine rather than a real homography. A
perspective transform would make every expected court position a computed number
nobody can check by eye, and these tests are about the filter, not the
projection — the projection is FR-6/7's and has its own tests. One perspective
case is kept, for the horizon.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import pytest

from src.courtmodel.model import CourtModel
from src.dataset.schema import Point, Rect
from src.detect.detector import (
    CONFIG_KEY_CONFIDENCE,
    CONFIG_KEY_COURT_MARGIN,
    CONFIG_KEY_FAR_MARGIN,
    CONFIG_KEY_MIN_BOX_HEIGHT,
    DetectError,
    Detection,
    DetectionResult,
    PlayerDetector,
)

# Maps pixels to metres with no perspective: x 100..1000 px is 0..9 m across,
# y 720..0 px is 0..18 m along. A foot at (100, 720) is the origin corner.
TRANSFORM = [
    [0.01, 0.0, -1.0],
    [0.0, -0.025, 18.0],
    [0.0, 0.0, 1.0],
]

COURT_MARGIN = 2.0
# Deliberately different from COURT_MARGIN, so a test can tell which one
# decided. Wider, as the shipped one is: a jump-serving server's airborne feet
# project several metres behind the far baseline.
FAR_MARGIN = 5.0

SETTINGS = {
    CONFIG_KEY_CONFIDENCE: 0.2,
    CONFIG_KEY_MIN_BOX_HEIGHT: 150.0,
    CONFIG_KEY_COURT_MARGIN: COURT_MARGIN,
    CONFIG_KEY_FAR_MARGIN: FAR_MARGIN,
}

COURT = CourtModel()


class StubConfig:
    """A config object with no loader behind it, keyed on dotted names."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


class StubDetector:
    """A ``Detector`` that returns what it was given, per image."""

    def __init__(self, per_image: Sequence[Sequence[tuple[Rect, float]]]) -> None:
        self._per_image = list(per_image)
        self.calls = 0

    def people(self, image: Any) -> Sequence[tuple[Rect, float]]:
        found = self._per_image[self.calls]
        self.calls += 1
        return found


def person_at(x: float, y: float, height: float = 200.0, confidence: float = 0.9):
    """Return a box whose bottom-centre is at ``(x, y)`` in pixels."""
    return (Rect(x=x - 30.0, y=y - height, width=60.0, height=height), confidence)


def court_person(across: float, along: float, **kwargs):
    """Return a box whose feet land at ``(across, along)`` in court metres."""
    return person_at(x=100.0 + across * 100.0, y=720.0 - along * 40.0, **kwargs)


@pytest.fixture(name="stage")
def stage_fixture() -> PlayerDetector:
    return PlayerDetector(StubConfig(SETTINGS))


def run(stage: PlayerDetector, *frames: Sequence[tuple[Rect, float]]) -> DetectionResult:
    """Run the stage over one stubbed detection list per frame."""
    return stage.detect(
        images=[object()] * len(frames),
        transform=TRANSFORM,
        detector=StubDetector(frames),
    )


#Construction validates every threshold


def test_an_unset_threshold_fails_at_construction() -> None:
    with pytest.raises(DetectError) as error:
        PlayerDetector(StubConfig({CONFIG_KEY_CONFIDENCE: 0.2}))
    assert CONFIG_KEY_MIN_BOX_HEIGHT in str(error.value)
    assert "not available" in str(error.value)


@pytest.mark.parametrize("value", (-0.1, 1.1))
def test_a_confidence_outside_zero_to_one_is_refused(value: float) -> None:
    with pytest.raises(DetectError) as error:
        PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_CONFIDENCE: value}))
    assert "between 0.0 and 1.0" in str(error.value)


@pytest.mark.parametrize(
    "key", (CONFIG_KEY_MIN_BOX_HEIGHT, CONFIG_KEY_COURT_MARGIN, CONFIG_KEY_FAR_MARGIN)
)
def test_a_negative_measurement_is_refused(key: str) -> None:
    with pytest.raises(DetectError) as error:
        PlayerDetector(StubConfig({**SETTINGS, key: -1.0}))
    assert "at least 0.0" in str(error.value)


@pytest.mark.parametrize("value", ("0.2", None, True))
def test_a_threshold_that_is_not_a_number_is_refused(value: object) -> None:
    """``True`` included: it is an int in Python and would pass as a confidence."""
    with pytest.raises(DetectError) as error:
        PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_CONFIDENCE: value}))
    assert "must be a number" in str(error.value)


def test_no_model_is_loaded_by_constructing_the_stage(stage: PlayerDetector) -> None:
    """The runner builds every stage and fails on config before fetching 50 MB."""
    assert stage.court == CourtModel()
    assert stage.confidence_threshold == pytest.approx(0.2)


#Keeping the people who are on the court


def test_a_player_on_the_court_is_kept(stage: PlayerDetector) -> None:
    result = run(stage, [court_person(4.5, 9.0)])
    assert len(result.detections) == 1
    placed = result.detections[0].court_position
    assert placed.x == pytest.approx(4.5)
    assert placed.y == pytest.approx(9.0)


def test_the_crowd_is_dropped(stage: PlayerDetector) -> None:
    """Behind the far baseline by a long way, which is where a crowd sits."""
    result = run(stage, [court_person(4.5, 40.0)])
    assert result.detections == ()
    assert result.rejected_off_court == 1


def test_confidence_does_not_decide(stage: PlayerDetector) -> None:
    """The finding this stage exists for: a spectator can outscore a player.

    Measured on the reference clip — a spectator at 0.60 and a court player at
    0.38. If confidence were the filter, this test would keep the wrong one.
    """
    spectator = court_person(4.5, 40.0, confidence=0.60)
    player = court_person(4.5, 9.0, confidence=0.38)
    result = run(stage, [spectator, player])

    assert len(result.detections) == 1
    assert result.detections[0].confidence == pytest.approx(0.38)
    assert result.detections[0].court_position.y == pytest.approx(9.0)


def test_a_detection_under_the_confidence_threshold_is_not_considered(
    stage: PlayerDetector,
) -> None:
    result = run(stage, [court_person(4.5, 9.0, confidence=0.1)])
    assert result.detections == ()
    assert result.people_found == 1
    assert result.rejected == 0, "below the threshold is not a rejection, it is unseen"


def test_a_short_box_is_dropped(stage: PlayerDetector) -> None:
    """Background people measure 55-166 px against a player's 185-297 px."""
    result = run(stage, [court_person(4.5, 9.0, height=100.0)])
    assert result.detections == ()
    assert result.rejected_short == 1


def test_a_box_exactly_at_the_height_limit_is_kept(stage: PlayerDetector) -> None:
    assert len(run(stage, [court_person(4.5, 9.0, height=150.0)]).detections) == 1


#The margin around the court


@pytest.mark.parametrize(
    "along",
    (
        -COURT_MARGIN + 0.1,
        0.0,
        COURT.net_y,
        COURT.length,
        COURT.length + FAR_MARGIN - 0.1,
    ),
)
def test_a_player_inside_the_court_and_margin_is_kept(
    along: float, stage: PlayerDetector
) -> None:
    """A server stands behind the baseline and a passer digs into the free zone."""
    assert len(run(stage, [court_person(4.5, along)]).detections) == 1


@pytest.mark.parametrize("along", (-COURT_MARGIN - 0.1, COURT.length + FAR_MARGIN + 0.1))
def test_a_player_outside_the_margin_is_dropped(
    along: float, stage: PlayerDetector
) -> None:
    assert run(stage, [court_person(4.5, along)]).detections == ()


@pytest.mark.parametrize("across", (-COURT_MARGIN - 0.1, COURT.width + COURT_MARGIN + 0.1))
def test_the_margin_applies_across_the_court_too(
    across: float, stage: PlayerDetector
) -> None:
    assert run(stage, [court_person(across, 9.0)]).detections == ()


def test_a_narrower_margin_drops_a_player_a_wider_one_keeps() -> None:
    """The margin is the only thing deciding, so changing it must change this."""
    wide = PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_COURT_MARGIN: 3.0}))
    narrow = PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_COURT_MARGIN: 0.5}))
    assert len(run(wide, [court_person(4.5, -2.5)]).detections) == 1
    assert run(narrow, [court_person(4.5, -2.5)]).detections == ()


def test_the_margin_is_in_metres_so_it_means_the_same_at_both_ends(
    stage: PlayerDetector,
) -> None:
    """A pixel margin would be worth several metres at the far baseline."""
    near = run(stage, [court_person(4.5, -1.5)])
    far = run(stage, [court_person(4.5, 19.5)])
    assert len(near.detections) == 1 and len(far.detections) == 1


#The far margin: a jump-serving server's feet project behind the far baseline


def test_an_unset_far_margin_fails_at_construction() -> None:
    partial = {k: v for k, v in SETTINGS.items() if k != CONFIG_KEY_FAR_MARGIN}
    with pytest.raises(DetectError, match=re.escape(CONFIG_KEY_FAR_MARGIN) + " is not available"):
        PlayerDetector(StubConfig(partial))


@pytest.mark.parametrize("value", ("8.0", None, True))
def test_a_far_margin_that_is_not_a_number_is_refused(value: object) -> None:
    with pytest.raises(DetectError, match=re.escape(CONFIG_KEY_FAR_MARGIN) + " must be a number"):
        PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_FAR_MARGIN: value}))


def test_a_server_beyond_the_court_margin_behind_the_far_baseline_is_kept(
    stage: PlayerDetector,
) -> None:
    """Mid-jump, his feet project further back than any player in the free zone."""
    along = COURT.length + (COURT_MARGIN + FAR_MARGIN) / 2
    assert len(run(stage, [court_person(COURT.width / 2, along)]).detections) == 1


def test_the_far_margin_does_not_widen_the_near_end(stage: PlayerDetector) -> None:
    """Only the far team serves; the near end keeps the court margin."""
    along = -(COURT_MARGIN + FAR_MARGIN) / 2
    result = run(stage, [court_person(COURT.width / 2, along)])
    assert result.detections == ()
    assert result.rejected_off_court == 1


def test_the_far_margin_does_not_widen_the_sidelines(stage: PlayerDetector) -> None:
    """Behind the far baseline but wide of the court is still the stands."""
    across = COURT.width + (COURT_MARGIN + FAR_MARGIN) / 2
    along = COURT.length + COURT_MARGIN / 2
    assert run(stage, [court_person(across, along)]).detections == ()


def test_the_far_margin_replaces_the_court_margin_rather_than_adding_to_it() -> None:
    """'Behind the far baseline the margin is detector.far_margin_metres instead.'

    A far margin of zero keeps someone on the far baseline and drops someone
    just behind it, though the court margin alone would have kept him.
    """
    stage = PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_FAR_MARGIN: 0.0}))
    just_behind = COURT.length + COURT_MARGIN / 2
    assert len(run(stage, [court_person(COURT.width / 2, COURT.length)]).detections) == 1
    assert run(stage, [court_person(COURT.width / 2, just_behind)]).detections == ()
    assert len(run(stage, [court_person(COURT.width / 2, -COURT_MARGIN / 2)]).detections) == 1


def test_a_wider_far_margin_keeps_a_server_a_narrower_one_drops() -> None:
    along = COURT.length + FAR_MARGIN
    wide = PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_FAR_MARGIN: FAR_MARGIN + 1.0}))
    narrow = PlayerDetector(StubConfig({**SETTINGS, CONFIG_KEY_FAR_MARGIN: FAR_MARGIN - 1.0}))
    assert len(run(wide, [court_person(COURT.width / 2, along)]).detections) == 1
    assert run(narrow, [court_person(COURT.width / 2, along)]).detections == ()


def test_the_far_margin_follows_the_court_it_is_given() -> None:
    """The far baseline is the court model's length, not a number of metres."""
    shorter = CourtModel(half_length=COURT.half_length - 2.0)
    stage = PlayerDetector(StubConfig(SETTINGS), court=shorter)
    along = shorter.length + FAR_MARGIN + 0.1
    assert along < COURT.length + FAR_MARGIN
    assert run(stage, [court_person(COURT.width / 2, along)]).detections == ()


#A point the transform cannot place


def test_a_point_on_the_horizon_is_reported_not_guessed(stage: PlayerDetector) -> None:
    """The divisor vanishes, and no position beats a very large wrong one."""
    horizon = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    result = stage.detect(
        images=[object()],
        transform=horizon,
        detector=StubDetector([[person_at(0.0, 400.0)]]),
    )
    assert result.detections == ()
    assert result.rejected_unplaceable == 1


#Frames


def test_every_frame_is_detected_in(stage: PlayerDetector) -> None:
    detector = StubDetector([[court_person(1.0, 2.0)], [court_person(2.0, 3.0)], []])
    result = stage.detect([object()] * 3, TRANSFORM, detector=detector)
    assert detector.calls == 3
    assert result.frame_count == 3
    assert result.counts_per_frame() == {0: 1, 1: 1, 2: 0}


def test_an_empty_frame_still_appears_in_the_counts(stage: PlayerDetector) -> None:
    """A frame where nobody was found is a fact, not a gap in the output."""
    assert run(stage, [], [court_person(4.5, 9.0)]).counts_per_frame() == {0: 0, 1: 1}


def test_detections_carry_the_frame_they_came_from(stage: PlayerDetector) -> None:
    result = run(stage, [court_person(1.0, 2.0)], [court_person(2.0, 3.0)])
    assert [d.frame_index for d in result.detections] == [0, 1]
    assert len(result.for_frame(1)) == 1


def test_frame_indices_may_be_given(stage: PlayerDetector) -> None:
    """Sampled stills are not frames 0, 1, 2 of the clip they came from."""
    result = stage.detect(
        [object()] * 2,
        TRANSFORM,
        detector=StubDetector([[court_person(1.0, 2.0)], [court_person(2.0, 3.0)]]),
        frame_indices=[0, 22],
    )
    assert [d.frame_index for d in result.detections] == [0, 22]


def test_mismatched_frame_indices_raise(stage: PlayerDetector) -> None:
    with pytest.raises(DetectError) as error:
        stage.detect(
            [object()] * 2, TRANSFORM, detector=StubDetector([[], []]), frame_indices=[0]
        )
    assert "must correspond" in str(error.value)


#Wiring faults raise; footage reports


def test_no_images_raises(stage: PlayerDetector) -> None:
    with pytest.raises(DetectError) as error:
        stage.detect([], TRANSFORM, detector=StubDetector([]))
    assert "no images" in str(error.value)


@pytest.mark.parametrize(
    "transform",
    (
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]],
    ),
)
def test_a_misshapen_transform_raises(transform, stage: PlayerDetector) -> None:
    with pytest.raises(DetectError) as error:
        stage.detect([object()], transform, detector=StubDetector([[]]))
    assert "3 rows of 3" in str(error.value)


def test_a_transform_holding_something_other_than_numbers_raises(
    stage: PlayerDetector,
) -> None:
    transform = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, "one"]]
    with pytest.raises(DetectError) as error:
        stage.detect([object()], transform, detector=StubDetector([[]]))
    assert "not a number" in str(error.value)


def test_footage_with_nobody_on_it_reports(stage: PlayerDetector) -> None:
    """An empty court is a finding, not a crash."""
    result = run(stage, [], [])
    assert result.detections == ()
    assert "no person was found on the court" in " ".join(result.notes)


def test_a_missing_detector_library_becomes_this_stage_s_error(
    stage: PlayerDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a bare ModuleNotFoundError from three frames down."""
    import builtins

    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "src.detect.yolo":
            raise ModuleNotFoundError("No module named 'ultralytics'")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(DetectError) as error:
        stage.detect([object()], TRANSFORM)
    assert "ultralytics" in str(error.value)
    assert "install" in str(error.value)


#What the result says about itself


def test_the_reasons_add_up(stage: PlayerDetector) -> None:
    """Every detected person is kept or counted under exactly one reason."""
    result = run(
        stage,
        [
            court_person(4.5, 9.0),
            court_person(4.5, 40.0),
            court_person(4.5, 9.0, height=100.0),
            court_person(4.5, 9.0, confidence=0.05),
        ],
    )
    assert result.people_found == 4
    assert len(result.detections) == 1
    assert result.rejected_off_court == 1
    assert result.rejected_short == 1
    assert result.rejected == 2, "the low-confidence one was never considered"


def test_the_notes_name_the_crowd(stage: PlayerDetector) -> None:
    result = run(stage, [court_person(4.5, 40.0), court_person(4.5, 9.0)])
    assert "off the court" in " ".join(result.notes)


def test_the_notes_report_the_range_per_frame(stage: PlayerDetector) -> None:
    """Six in one frame and none in the next is a different clip from three each."""
    result = run(stage, [court_person(1.0, 2.0)], [], [court_person(2.0, 3.0)])
    assert "kept 0 to 1 people per frame across 3 frames" in " ".join(result.notes)


def test_the_foot_point_is_the_box_bottom_centre() -> None:
    detection = Detection(
        frame_index=0,
        box=Rect(x=100.0, y=200.0, width=60.0, height=200.0),
        confidence=0.9,
        court_position=Point(x=0.0, y=0.0),
    )
    assert detection.foot_point == Point(x=130.0, y=400.0)


def test_an_empty_result_knows_it_is_empty() -> None:
    assert DetectionResult().rejected == 0
    assert DetectionResult().counts_per_frame() == {}
