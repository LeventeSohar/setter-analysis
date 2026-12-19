"""
Tests for ``tools/evaluate_labels.py``: FR-32's keypoints and FR-30's contact
scored against the developer's hand labels.

Each rule in the module docstring is a test here, with small synthetic labels
and predictions whose results are worked out by hand in the test: the torso
length from the four-point midpoints or one same-side pair, detection at
``MIN_CONFIDENCE``, correctness within ``PCK_FRACTION`` of the torso,
swap-tolerant correctness, hidden joints, frames without a torso, the
grouping, the contact errors and the CLI. The five input paths are patched to
temporary files, so nothing here reads ``data/`` or opens a video (NFR-R8).
Only the last tests read the shipped ``corpus/keypoint_labels.csv`` and
``corpus/contact_labels.csv``.

The tool imports nothing beyond the standard library, so importing it at the
top of this file is safe without OpenCV or YOLO.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Optional, Sequence

import pytest

from tools import evaluate_labels as el

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_KEYPOINT_LABELS = REPO_ROOT / "corpus" / "keypoint_labels.csv"
SHIPPED_CONTACT_LABELS = REPO_ROOT / "corpus" / "contact_labels.csv"
CLIPS_TABLE = REPO_ROOT / "corpus" / "clips.csv"

# The columns the labelling page's export writes (tools/labelling.py, the two
# `rows = [[...]]` header lines in its PAGE script).
KEYPOINT_COLUMNS = ("item", "clip_id", "frame", "kind", "joint", "visible", "x", "y")
CONTACT_COLUMNS = ("item", "clip_id", "contact_frame")
KINDS = ("contact", "approach")

CLIP = "usa-bra-vnl2026/rally_0001"
OTHER_MATCH_CLIP = "usa-bul-vnl2026/rally_0012"
FRAME = 194

FAR = (10_000.0, 10_000.0)
"""Where a prediction goes when it must match no label."""

# A torso with every point visible: shoulder midpoint (20, 0), hip midpoint
# (20, 100), so the torso is 100 px; each same-side pair is 100 px as well.
SQUARE_TORSO = {
    "left_shoulder": (0.0, 0.0),
    "right_shoulder": (40.0, 0.0),
    "left_hip": (0.0, 100.0),
    "right_hip": (40.0, 100.0),
}
SQUARE_TORSO_LENGTH = 100.0

WRIST = (0.0, 500.0)
"""A left wrist label on the x axis's zero, so a prediction at (d, 500) is d away exactly."""


# ----------------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------------


def label(
    joint: str,
    at: Optional[tuple[float, float]],
    clip: str = CLIP,
    frame: int = FRAME,
    kind: str = "contact",
) -> dict[str, str]:
    """One keypoint label row as the page writes it; ``at`` None is hidden."""
    return {
        "item": "k01", "clip_id": clip, "frame": str(frame), "kind": kind, "joint": joint,
        "visible": "0" if at is None else "1",
        "x": "" if at is None else repr(at[0]),
        "y": "" if at is None else repr(at[1]),
    }


def frame_labels(
    joints: dict[str, Optional[tuple[float, float]]],
    clip: str = CLIP,
    frame: int = FRAME,
    kind: str = "contact",
) -> list[dict[str, str]]:
    """Label rows for one frame, one per joint."""
    return [label(j, at, clip, frame, kind) for j, at in joints.items()]


def pose(**points: tuple[float, float, float]) -> list[dict[str, float]]:
    """17 COCO keypoints, each far from every label and detected, unless given."""
    out = []
    for name in el.COCO:
        x, y, c = points.get(name, (FAR[0], FAR[1], 1.0))
        out.append({"x": x, "y": y, "confidence": c})
    return out


def torso_labels(**extra: Optional[tuple[float, float]]) -> dict[str, Optional[tuple[float, float]]]:
    """The square torso plus the given joints."""
    joints: dict[str, Optional[tuple[float, float]]] = dict(SQUARE_TORSO)
    joints.update(extra)
    return joints


def tolerance(torso: float = SQUARE_TORSO_LENGTH) -> float:
    return el.PCK_FRACTION * torso


def wrist_group(summary: dict) -> dict:
    return summary["visibleJoints"]["joint:left_wrist"]


def score_wrist(prediction: tuple[float, float, float], **other: tuple[float, float, float]) -> dict:
    """Score one frame: the square torso and a left wrist at ``WRIST``."""
    summary = el.score_keypoints(
        frame_labels(torso_labels(left_wrist=WRIST)),
        {(CLIP, FRAME): pose(left_wrist=prediction, **other)},
    )
    return wrist_group(summary)


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def dataset(observations: list[dict], players: list[dict]) -> dict:
    """The parts of a dataset file ``setter_keypoints`` reads."""
    return {"players": players, "observations": observations}


def observation(track: int, frame: int, keypoints: object = "absent") -> dict:
    o: dict = {"frameIndex": frame, "trackId": track}
    if keypoints != "absent":
        o["keypoints"] = keypoints
    return o


def write_dataset(derived: Path, clip: str, data: dict) -> Path:
    path = derived / clip / "dataset.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def derived(tmp_path: Path, monkeypatch) -> Path:
    """Point ``DERIVED`` at an empty temporary folder."""
    path = tmp_path / "derived"
    path.mkdir()
    monkeypatch.setattr(el, "DERIVED", path)
    return path


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch, derived: Path) -> dict[str, Path]:
    """Point every input path at a temporary folder; nothing written yet."""
    paths = {
        "KEYPOINT_LABELS": tmp_path / "corpus" / "keypoint_labels.csv",
        "CONTACT_LABELS": tmp_path / "corpus" / "contact_labels.csv",
        "REVIEWED": tmp_path / "corpus" / "reviewed_features.csv",
        "RUN": derived / "corpus_run.csv",
    }
    for name, path in paths.items():
        monkeypatch.setattr(el, name, path)
    return paths


# ----------------------------------------------------------------------------
# The constants' claims
# ----------------------------------------------------------------------------


def test_coco_is_the_dataset_schema_s_keypoint_order():
    from src.dataset.schema import KEYPOINT_NAMES

    assert el.COCO == tuple(KEYPOINT_NAMES)


def test_min_confidence_is_the_pipeline_s_own_keypoint_gate():
    from src.config.loader import DEFAULT_CONFIG_PATH, load_config
    from src.features.extractor import CONFIG_KEY_MIN_CONFIDENCE

    assert el.MIN_CONFIDENCE == load_config(DEFAULT_CONFIG_PATH).get(CONFIG_KEY_MIN_CONFIDENCE)


def test_the_tolerances_are_distinct_and_increasing():
    # The within-count tests below rely on it.
    assert list(el.TOLERANCES) == sorted(set(el.TOLERANCES))


@pytest.mark.parametrize("joint, other", [
    ("left_wrist", "right_wrist"),
    ("right_wrist", "left_wrist"),
    ("left_shoulder", "right_shoulder"),
    ("right_hip", "left_hip"),
])
def test_other_side_swaps_left_and_right_of_the_same_joint(joint: str, other: str):
    assert el.other_side(joint) == other


# ----------------------------------------------------------------------------
# Torso length
# ----------------------------------------------------------------------------


def test_with_all_four_points_the_torso_is_between_the_midpoints_not_a_side():
    # Shoulder midpoint (20, 0), hip midpoint (20, 100): 100. Each side is
    # sqrt(10^2 + 100^2) = 100.4988, so a same-side reading would differ.
    labels = {
        "left_shoulder": (0.0, 0.0), "right_shoulder": (40.0, 0.0),
        "left_hip": (10.0, 100.0), "right_hip": (30.0, 100.0),
    }
    assert el.torso_length(labels) == pytest.approx(100.0)


def test_with_only_the_left_pair_the_torso_is_that_side():
    # A 3-4-5 triangle: (0, 0) to (30, 40) is 50.
    labels = {"left_shoulder": (0.0, 0.0), "right_shoulder": None,
              "left_hip": (30.0, 40.0), "right_hip": None}
    assert el.torso_length(labels) == pytest.approx(50.0)


def test_with_only_the_right_pair_the_torso_is_that_side():
    # (100, 100) to (160, 180) is 100.
    labels = {"left_shoulder": None, "right_shoulder": (100.0, 100.0),
              "left_hip": (5.0, 5.0), "right_hip": (160.0, 180.0)}
    assert el.torso_length(labels) == pytest.approx(100.0)


def test_a_shoulder_and_a_hip_on_opposite_sides_give_no_torso():
    labels = {"left_shoulder": (0.0, 0.0), "right_shoulder": None,
              "left_hip": None, "right_hip": (0.0, 100.0)}
    assert el.torso_length(labels) is None


def test_no_torso_points_give_no_torso():
    assert el.torso_length({"left_wrist": (1.0, 2.0)}) is None


def test_a_joint_missing_from_the_labels_counts_as_hidden():
    # The shipped k50 has no right_hip row at all.
    labels = {"left_shoulder": (0.0, 0.0), "right_shoulder": (40.0, 0.0), "left_hip": (30.0, 40.0)}
    assert el.torso_length(labels) == pytest.approx(50.0)


def test_a_point_at_the_origin_still_counts_as_visible():
    # (0, 0) is a real position, not a missing one.
    labels = {"left_shoulder": (0.0, 0.0), "left_hip": (0.0, 0.0),
              "right_shoulder": (0.0, 0.0), "right_hip": (0.0, 0.0)}
    assert el.torso_length(labels) == 0.0


# ----------------------------------------------------------------------------
# Detection and correctness
# ----------------------------------------------------------------------------


def test_a_point_at_exactly_min_confidence_is_detected():
    group = score_wrist((WRIST[0], WRIST[1], el.MIN_CONFIDENCE))
    assert group["detected"] == 1.0
    assert group["pck"] == 1.0


def test_a_point_just_under_min_confidence_is_not_detected():
    group = score_wrist((WRIST[0], WRIST[1], math.nextafter(el.MIN_CONFIDENCE, 0.0)))
    assert group["detected"] == 0.0


def test_a_point_exactly_the_tolerance_away_is_correct():
    group = score_wrist((tolerance(), WRIST[1], 1.0))
    assert group["medianPixelError"] == tolerance()
    assert group["pck"] == 1.0


def test_a_point_just_over_the_tolerance_is_wrong():
    group = score_wrist((math.nextafter(tolerance(), math.inf), WRIST[1], 1.0))
    assert group["pck"] == 0.0


def test_the_tolerance_scales_with_the_frame_s_torso():
    # A torso half as long halves the tolerance: a point 0.75 of the square
    # torso's tolerance away is correct there and wrong here.
    half = {"left_shoulder": (0.0, 0.0), "left_hip": (0.0, SQUARE_TORSO_LENGTH / 2),
            "right_shoulder": None, "right_hip": None}
    distance = 0.75 * tolerance()
    summary = el.score_keypoints(
        frame_labels({**half, "left_wrist": WRIST}),
        {(CLIP, FRAME): pose(left_wrist=(distance, WRIST[1], 1.0))},
    )
    assert wrist_group(summary)["pck"] == 0.0
    assert score_wrist((distance, WRIST[1], 1.0))["pck"] == 1.0


def test_each_frame_is_judged_by_its_own_torso():
    # Frame 1 has the square torso (tolerance t), frame 2 one twice as long
    # (tolerance 2t). The wrist is 1.5t off on both: right on frame 2 only.
    long_torso = {"left_shoulder": (0.0, 0.0), "left_hip": (0.0, 2 * SQUARE_TORSO_LENGTH),
                  "right_shoulder": None, "right_hip": None}
    distance = 1.5 * tolerance()
    labels = frame_labels(torso_labels(left_wrist=WRIST), frame=1) + frame_labels(
        {**long_torso, "left_wrist": WRIST}, frame=2)
    predicted = {(CLIP, 1): pose(left_wrist=(distance, WRIST[1], 1.0)),
                 (CLIP, 2): pose(left_wrist=(distance, WRIST[1], 1.0))}
    assert wrist_group(el.score_keypoints(labels, predicted))["pck"] == 0.5


def test_an_undetected_point_on_the_label_is_wrong_but_its_pixel_error_counts():
    # On the label to within 3 px, confidence zero.
    group = score_wrist((3.0, WRIST[1], 0.0))
    assert group["detected"] == 0.0
    assert group["pck"] == 0.0
    assert group["n"] == 1
    assert group["medianPixelError"] == 3.0


def test_the_pixel_error_is_the_euclidean_distance():
    # (30, 540) from (0, 500): a 30-40-50 triangle.
    assert score_wrist((30.0, 540.0, 1.0))["medianPixelError"] == pytest.approx(50.0)


def test_the_median_pixel_error_is_over_every_frame():
    labels = []
    predicted = {}
    for frame, dx in ((1, 1.0), (2, 3.0), (3, 90.0)):
        labels += frame_labels(torso_labels(left_wrist=WRIST), frame=frame)
        predicted[(CLIP, frame)] = pose(left_wrist=(dx, WRIST[1], 1.0))
    assert wrist_group(el.score_keypoints(labels, predicted))["medianPixelError"] == 3.0


# ----------------------------------------------------------------------------
# Swap tolerance
# ----------------------------------------------------------------------------


def test_a_point_only_the_other_side_matches_is_swap_correct_only():
    group = score_wrist(FAR + (1.0,), right_wrist=(WRIST[0], WRIST[1], 1.0))
    assert group["pck"] == 0.0
    assert group["pckSwapTolerant"] == 1.0


def test_the_other_side_matching_does_not_count_when_it_is_undetected():
    below = math.nextafter(el.MIN_CONFIDENCE, 0.0)
    group = score_wrist(FAR + (1.0,), right_wrist=(WRIST[0], WRIST[1], below))
    assert group["pckSwapTolerant"] == 0.0


def test_the_other_side_at_exactly_min_confidence_counts():
    group = score_wrist(FAR + (1.0,), right_wrist=(WRIST[0], WRIST[1], el.MIN_CONFIDENCE))
    assert group["pckSwapTolerant"] == 1.0


def test_the_other_side_just_over_the_tolerance_is_not_swap_correct():
    group = score_wrist(FAR + (1.0,), right_wrist=(math.nextafter(tolerance(), math.inf), WRIST[1], 1.0))
    assert group["pckSwapTolerant"] == 0.0


def test_a_correct_point_is_swap_correct_whatever_the_other_side_does():
    group = score_wrist((WRIST[0], WRIST[1], 1.0), right_wrist=FAR + (0.0,))
    assert group["pck"] == 1.0
    assert group["pckSwapTolerant"] == 1.0


def test_an_undetected_point_on_its_label_is_not_rescued_by_its_own_side():
    # Own point on the label but undetected; the other side far away.
    group = score_wrist((WRIST[0], WRIST[1], 0.0), right_wrist=FAR + (1.0,))
    assert group["pckSwapTolerant"] == 0.0


def test_the_swap_does_not_change_the_detected_share_or_the_pixel_error():
    group = score_wrist(FAR + (0.0,), right_wrist=(WRIST[0], WRIST[1], 1.0))
    assert group["detected"] == 0.0
    assert group["medianPixelError"] == pytest.approx(math.dist(WRIST, FAR))


# ----------------------------------------------------------------------------
# Hidden joints
# ----------------------------------------------------------------------------


def test_a_hidden_joint_placed_detected_is_counted_and_not_scored_as_visible():
    summary = el.score_keypoints(
        frame_labels(torso_labels(left_wrist=None)),
        {(CLIP, FRAME): pose(left_wrist=(WRIST[0], WRIST[1], 1.0))},
    )
    assert summary["hiddenJointsDetected"]["all"] == {"n": 1, "share": 1.0}
    assert summary["hiddenJointsDetected"]["joint:left_wrist"] == {"n": 1, "share": 1.0}
    assert "joint:left_wrist" not in summary["visibleJoints"]
    assert summary["visibleJoints"]["all"]["n"] == len(SQUARE_TORSO)


def test_hidden_joints_report_the_share_placed_detected():
    labels = []
    predicted = {}
    below = math.nextafter(el.MIN_CONFIDENCE, 0.0)
    for frame, confidence in ((1, el.MIN_CONFIDENCE), (2, below), (3, 0.0), (4, 1.0)):
        labels += frame_labels(torso_labels(left_wrist=None), frame=frame)
        predicted[(CLIP, frame)] = pose(left_wrist=(0.0, 0.0, confidence))
    hidden = el.score_keypoints(labels, predicted)["hiddenJointsDetected"]["joint:left_wrist"]
    assert hidden == {"n": 4, "share": 0.5}


def test_hidden_joints_are_reported_overall_and_per_joint_only():
    labels = frame_labels(torso_labels(left_wrist=None), clip=OTHER_MATCH_CLIP, kind="approach")
    summary = el.score_keypoints(labels, {(OTHER_MATCH_CLIP, FRAME): pose()})
    assert set(summary["hiddenJointsDetected"]) == {"all", "joint:left_wrist"}


def test_a_joint_with_no_row_is_judged_hidden_for_the_torso():
    # No right_hip row: the frame falls back to the left pair, 50 px (3-4-5),
    # so a wrist 0.75 of the square torso's tolerance off is wrong.
    joints = {"left_shoulder": (0.0, 0.0), "right_shoulder": (40.0, 0.0),
              "left_hip": (30.0, 40.0), "left_wrist": WRIST}
    distance = 0.75 * tolerance()
    summary = el.score_keypoints(frame_labels(joints),
                                 {(CLIP, FRAME): pose(left_wrist=(distance, WRIST[1], 1.0))})
    assert summary["framesWithoutTorso"] == 0
    assert wrist_group(summary)["pck"] == 0.0
    assert wrist_group(summary)["nScored"] == 1


def test_no_hidden_joints_report_no_hidden_group():
    summary = el.score_keypoints(frame_labels(torso_labels(left_wrist=WRIST)),
                                 {(CLIP, FRAME): pose()})
    assert summary["hiddenJointsDetected"] == {}


# ----------------------------------------------------------------------------
# Frames without a torso
# ----------------------------------------------------------------------------


def test_a_frame_without_a_torso_is_counted_and_its_joints_keep_their_pixel_error():
    no_torso = {"left_shoulder": (0.0, 0.0), "right_hip": (0.0, 100.0),
                "right_shoulder": None, "left_hip": None, "left_wrist": WRIST}
    summary = el.score_keypoints(
        frame_labels(no_torso),
        {(CLIP, FRAME): pose(left_wrist=(7.0, WRIST[1], 1.0))},
    )
    assert summary["framesWithoutTorso"] == 1
    group = wrist_group(summary)
    assert group["n"] == 1
    assert group["medianPixelError"] == 7.0
    assert group["nScored"] == 0
    assert group["pck"] is None
    assert group["pckSwapTolerant"] is None


def test_a_frame_without_a_torso_is_left_out_of_the_score_but_not_out_of_n():
    no_torso = {"left_shoulder": None, "right_shoulder": None, "left_hip": None,
                "right_hip": None, "left_wrist": WRIST}
    labels = frame_labels(torso_labels(left_wrist=WRIST), frame=1) + frame_labels(no_torso, frame=2)
    predicted = {(CLIP, 1): pose(left_wrist=(WRIST[0], WRIST[1], 1.0)),
                 (CLIP, 2): pose(left_wrist=FAR + (1.0,))}
    summary = el.score_keypoints(labels, predicted)
    group = wrist_group(summary)
    assert summary["framesWithoutTorso"] == 1
    assert (group["n"], group["nScored"], group["pck"]) == (2, 1, 1.0)


def test_frames_with_a_torso_are_not_counted_as_without():
    summary = el.score_keypoints(frame_labels(torso_labels()), {(CLIP, FRAME): pose()})
    assert summary["framesWithoutTorso"] == 0


# ----------------------------------------------------------------------------
# Grouping
# ----------------------------------------------------------------------------


def test_every_visible_joint_is_in_all_its_joint_its_kind_and_its_match():
    joints = {"left_wrist": WRIST, "right_elbow": (5.0, 5.0)}
    labels = frame_labels(joints, clip=CLIP, frame=1, kind="contact") + frame_labels(
        {"left_wrist": WRIST}, clip=OTHER_MATCH_CLIP, frame=2, kind="approach")
    predicted = {(CLIP, 1): pose(), (OTHER_MATCH_CLIP, 2): pose()}
    visible = el.score_keypoints(labels, predicted)["visibleJoints"]
    counts = {name: g["n"] for name, g in visible.items()}
    assert counts == {
        "all": 3,
        "joint:left_wrist": 2,
        "joint:right_elbow": 1,
        "kind:contact": 2,
        "kind:approach": 1,
        "match:usa-bra-vnl2026": 2,
        "match:usa-bul-vnl2026": 1,
    }


def test_each_joint_s_group_scores_that_joint_alone():
    # The left wrist is right and the right wrist wrong on the same frame.
    summary = el.score_keypoints(
        frame_labels(torso_labels(left_wrist=WRIST, right_wrist=(300.0, 300.0))),
        {(CLIP, FRAME): pose(left_wrist=(WRIST[0], WRIST[1], 1.0))},
    )
    visible = summary["visibleJoints"]
    assert visible["joint:left_wrist"]["pck"] == 1.0
    assert visible["joint:right_wrist"]["pck"] == 0.0


def test_the_frame_count_is_of_distinct_clip_and_frame_pairs():
    labels = (frame_labels(torso_labels(), frame=1) + frame_labels(torso_labels(), frame=2)
              + frame_labels(torso_labels(), clip=OTHER_MATCH_CLIP, frame=1))
    predicted = {(CLIP, 1): pose(), (CLIP, 2): pose(), (OTHER_MATCH_CLIP, 1): pose()}
    assert el.score_keypoints(labels, predicted)["frames"] == 3


def test_predictions_on_frames_nobody_labelled_are_ignored():
    labels = frame_labels(torso_labels(left_wrist=WRIST))
    predicted = {(CLIP, FRAME): pose(left_wrist=(WRIST[0], WRIST[1], 1.0)),
                 (CLIP, FRAME + 1): pose()}
    summary = el.score_keypoints(labels, predicted)
    assert summary["frames"] == 1
    assert wrist_group(summary)["n"] == 1


def test_a_labelled_frame_with_no_fr32_keypoints_is_refused_naming_clip_and_frame():
    labels = frame_labels(torso_labels(), frame=FRAME)
    with pytest.raises(el.LabelError,
                       match=rf"no FR-32 keypoints on the setter in {CLIP} at frame {FRAME}"):
        el.score_keypoints(labels, {(CLIP, FRAME + 1): pose()})


@pytest.mark.parametrize("value", ["2", "yes", ""])
def test_a_visible_cell_other_than_0_or_1_is_refused_naming_the_label_file(
    monkeypatch, tmp_path: Path, value: str
):
    path = tmp_path / "labels.csv"
    monkeypatch.setattr(el, "KEYPOINT_LABELS", path)
    row = label("right_elbow", WRIST)
    row.update(visible=value, item="k07")
    with pytest.raises(el.LabelError,
                       match=rf"^{path}: k07 right_elbow has visible {value!r}, not 0 or 1$"):
        el.score_keypoints([row], {(CLIP, FRAME): pose()})


def test_a_bad_visible_cell_is_refused_even_on_a_frame_with_no_keypoints():
    # Every label row is checked before any frame is scored.
    rows = frame_labels(torso_labels(), frame=1) + [label("left_wrist", WRIST, frame=2)]
    rows[-1]["visible"] = "2"
    with pytest.raises(el.LabelError, match="has visible '2', not 0 or 1"):
        el.score_keypoints(rows, {})


# ----------------------------------------------------------------------------
# setter_keypoints
# ----------------------------------------------------------------------------


def test_only_the_setter_s_observations_with_keypoints_are_taken(derived: Path):
    setter_points = pose(left_wrist=(1.0, 2.0, 0.9))
    other_points = pose(left_wrist=(3.0, 4.0, 0.9))
    write_dataset(derived, CLIP, dataset(
        observations=[
            observation(7, 10, setter_points),
            observation(7, 11),            # no keypoints field
            observation(7, 12, None),      # unmeasured
            observation(7, 13, []),        # empty
            observation(8, 10, other_points),
            observation(8, 14, other_points),
        ],
        players=[{"trackId": 7, "role": "SETTER"}, {"trackId": 8, "role": "OUTSIDE"},
                 {"trackId": 9}],
    ))
    assert el.setter_keypoints([CLIP]) == {(CLIP, 10): setter_points}


def test_keypoints_are_gathered_across_clips(derived: Path):
    points = pose()
    for clip, track in ((CLIP, 3), (OTHER_MATCH_CLIP, 5)):
        write_dataset(derived, clip, dataset([observation(track, 1, points)],
                                             [{"trackId": track, "role": "SETTER"}]))
    assert set(el.setter_keypoints([CLIP, OTHER_MATCH_CLIP])) == {(CLIP, 1), (OTHER_MATCH_CLIP, 1)}


@pytest.mark.parametrize("roles, count", [
    (["OUTSIDE", "LIBERO"], 0),
    (["SETTER", "SETTER"], 2),
])
def test_a_dataset_without_exactly_one_setter_is_refused(derived: Path, roles: list[str], count: int):
    path = write_dataset(derived, CLIP, dataset(
        [], [{"trackId": n, "role": role} for n, role in enumerate(roles)]))
    with pytest.raises(el.LabelError, match=rf"{path}.* has {count} SETTER tracks, not one"):
        el.setter_keypoints([CLIP])


def test_a_missing_dataset_is_refused_naming_it(derived: Path):
    path = derived / CLIP / "dataset.json"
    with pytest.raises(el.LabelError, match=rf"{path} cannot be read"):
        el.setter_keypoints([CLIP])


def test_a_dataset_that_is_not_json_is_refused_naming_it(derived: Path):
    path = derived / CLIP / "dataset.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(el.LabelError, match=rf"{path} cannot be read"):
        el.setter_keypoints([CLIP])


@pytest.mark.parametrize("data, key", [
    ({"observations": []}, "players"),
    ({"players": [{"trackId": 7, "role": "SETTER"}]}, "observations"),
    ({"players": [{"role": "SETTER"}], "observations": []}, "trackId"),
    ({"players": [{"trackId": 7, "role": "SETTER"}],
      "observations": [{"frameIndex": 1, "keypoints": [1]}]}, "trackId"),
    ({"players": [{"trackId": 7, "role": "SETTER"}],
      "observations": [{"trackId": 7, "keypoints": [1]}]}, "frameIndex"),
])
def test_a_dataset_missing_a_key_is_refused_naming_it_and_the_key(derived: Path, data: dict, key: str):
    path = write_dataset(derived, CLIP, data)
    with pytest.raises(el.LabelError, match=rf"^{path} is malformed: missing '{key}'$"):
        el.setter_keypoints([CLIP])


@pytest.mark.parametrize("data", [
    {"players": None, "observations": []},
    {"players": [{"trackId": 7, "role": "SETTER"}], "observations": None},
    ["not", "an", "object"],
])
def test_a_dataset_of_the_wrong_shape_is_refused_naming_it(derived: Path, data: object):
    path = write_dataset(derived, CLIP, data)  # type: ignore[arg-type]
    with pytest.raises(el.LabelError, match=rf"^{path} is malformed"):
        el.setter_keypoints([CLIP])


def test_a_setter_observation_without_keypoints_needs_no_frame_index(derived: Path):
    # Only observations whose keypoints are taken are asked for their frame.
    write_dataset(derived, CLIP, {"players": [{"trackId": 7, "role": "SETTER"}],
                                  "observations": [{"trackId": 7}]})
    assert el.setter_keypoints([CLIP]) == {}


# ----------------------------------------------------------------------------
# Contact scoring
# ----------------------------------------------------------------------------


def mark(clip: str, frame: Optional[int]) -> dict[str, str]:
    return {"item": "c01", "clip_id": clip, "contact_frame": "" if frame is None else str(frame)}


def run(clip: str, frame: Optional[int]) -> dict[str, str]:
    return {"clip_id": clip, "set_contact": "" if frame is None else str(frame)}


def review(clip: str, frame: Optional[int]) -> dict[str, str]:
    return {"clip_id": clip, "contact_frame": "" if frame is None else str(frame)}


def by_clip(rows: Sequence[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {r["clip_id"]: r for r in rows}


def contacts(marks: dict[str, Optional[int]], fr30: dict[str, Optional[int]],
             reviewed: Optional[dict[str, Optional[int]]] = None) -> dict:
    """Score marks against FR-30 and the review; the review defaults to the marks."""
    reviewed = marks if reviewed is None else reviewed
    return el.score_contacts(
        [mark(c, f) for c, f in marks.items()],
        by_clip([run(c, f) for c, f in fr30.items()]),
        by_clip([review(c, f) for c, f in reviewed.items()]),
    )


def test_errors_are_fr30_minus_the_mark_signed_and_sorted():
    marks = {"a": 200, "b": 200, "c": 200}
    out = contacts(marks, {"a": 203, "b": 198, "c": 200})
    assert out["fr30"]["errors"] == [-2, 0, 3]


def test_the_review_s_errors_are_the_review_minus_the_mark():
    marks = {"a": 200, "b": 100}
    out = contacts(marks, marks, reviewed={"a": 195, "b": 101})
    assert out["reviewed"]["errors"] == [-5, 1]
    assert out["fr30"]["errors"] == [0, 0]


def test_cant_tell_rows_are_counted_and_left_out():
    marks = {"a": 200, "b": None, "c": None}
    out = contacts(marks, {"a": 201})
    assert out["clips"] == 3
    assert out["cantTell"] == 2
    assert out["fr30"]["of"] == 1
    assert out["fr30"]["errors"] == [1]


def test_a_cant_tell_row_needs_no_fr30_or_review_frame():
    out = el.score_contacts([mark("a", None)], {}, {})
    assert out["fr30"]["of"] == 0
    assert out["reviewed"]["of"] == 0


def test_within_counts_the_errors_at_or_under_each_tolerance():
    # One error exactly at each tolerance, signs alternating, and one past the
    # largest: within t_i is then i + 1 of them.
    errors = [t if i % 2 else -t for i, t in enumerate(el.TOLERANCES)] + [max(el.TOLERANCES) + 1]
    marks = {f"clip{i}": 500 for i in range(len(errors))}
    fr30 = {f"clip{i}": 500 + e for i, e in enumerate(errors)}
    out = contacts(marks, fr30)
    assert out["fr30"]["within"] == {str(t): i + 1 for i, t in enumerate(el.TOLERANCES)}
    assert out["fr30"]["of"] == len(errors)


def test_the_median_absolute_error_is_of_the_sizes_not_the_signed_errors():
    # Errors -3, 1, 2: sizes 3, 1, 2, median 2 (the signed median is 1).
    out = contacts({"a": 10, "b": 10, "c": 10}, {"a": 7, "b": 11, "c": 12})
    assert out["fr30"]["medianAbsoluteError"] == 2


def test_an_even_count_takes_the_mean_of_the_middle_two_sizes():
    # Errors -4, 2: sizes 4, 2, median 3 (the signed median is -1).
    out = contacts({"a": 10, "b": 10}, {"a": 6, "b": 12})
    assert out["fr30"]["medianAbsoluteError"] == 3


def test_no_marked_clip_gives_no_median_and_zero_within():
    out = contacts({"a": None}, {})
    assert out["fr30"] == {"within": {str(t): 0 for t in el.TOLERANCES}, "of": 0,
                           "medianAbsoluteError": None, "errors": []}


def test_a_marked_clip_missing_from_the_run_is_refused_naming_it():
    with pytest.raises(el.LabelError, match=r"no fr30 contact frame for usa-bra-vnl2026/rally_0005"):
        el.score_contacts([mark("usa-bra-vnl2026/rally_0005", 202)], {},
                          by_clip([review("usa-bra-vnl2026/rally_0005", 202)]))


def test_a_marked_clip_fr30_left_empty_is_refused_naming_it():
    with pytest.raises(el.LabelError, match=r"no fr30 contact frame for a$"):
        contacts({"a": 202}, {"a": None})


def test_a_marked_clip_missing_from_the_review_is_refused_naming_it():
    with pytest.raises(el.LabelError, match=r"no reviewed contact frame for b$"):
        contacts({"a": 1, "b": 2}, {"a": 1, "b": 2}, reviewed={"a": 1})


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def write_everything(inputs: dict[str, Path], derived: Path) -> None:
    """One labelled frame with a correct left wrist, and two marked contacts."""
    write_csv(inputs["KEYPOINT_LABELS"], KEYPOINT_COLUMNS, frame_labels(torso_labels(left_wrist=WRIST)))
    write_dataset(derived, CLIP, dataset(
        [observation(4, FRAME, pose(left_wrist=(WRIST[0], WRIST[1], 1.0)))],
        [{"trackId": 4, "role": "SETTER"}]))
    write_csv(inputs["CONTACT_LABELS"], CONTACT_COLUMNS, [mark("a", 200), mark("b", None)])
    write_csv(inputs["RUN"], ("clip_id", "set_contact"), [run("a", 202), run("b", 50)])
    write_csv(inputs["REVIEWED"], ("clip_id", "contact_frame"), [review("a", 199), review("b", "")])


def test_main_prints_the_summary_and_exits_0(inputs: dict[str, Path], derived: Path, capsys):
    write_everything(inputs, derived)
    assert el.main([]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["keypoints"]["frames"] == 1
    assert summary["keypoints"]["visibleJoints"]["joint:left_wrist"]["pck"] == 1.0
    assert summary["contact"]["cantTell"] == 1
    assert summary["contact"]["fr30"]["errors"] == [2]
    assert summary["contact"]["reviewed"]["errors"] == [-1]


def test_output_writes_what_is_printed(inputs: dict[str, Path], derived: Path, tmp_path: Path, capsys):
    write_everything(inputs, derived)
    target = tmp_path / "out" / "nested" / "summary.json"
    assert el.main(["--output", str(target)]) == 0
    assert target.read_text(encoding="utf-8") == capsys.readouterr().out


@pytest.mark.parametrize("missing", ["KEYPOINT_LABELS", "CONTACT_LABELS", "RUN", "REVIEWED"])
def test_a_missing_input_exits_1_naming_it(inputs: dict[str, Path], derived: Path, capsys, missing: str):
    write_everything(inputs, derived)
    inputs[missing].unlink()
    assert el.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert f"{inputs[missing]} cannot be read" in captured.err


def test_a_missing_dataset_exits_1_naming_it(inputs: dict[str, Path], derived: Path, capsys):
    write_everything(inputs, derived)
    (derived / CLIP / "dataset.json").unlink()
    assert el.main([]) == 1
    assert f"{derived / CLIP / 'dataset.json'} cannot be read" in capsys.readouterr().err


# Each input's columns, as the page, the runner and the review write them.
COLUMNS_OF = {
    "KEYPOINT_LABELS": KEYPOINT_COLUMNS,
    "CONTACT_LABELS": CONTACT_COLUMNS,
    "RUN": ("clip_id", "set_contact"),
    "REVIEWED": ("clip_id", "contact_frame"),
}


def assert_refused(capsys, *fragments: str) -> None:
    """Exit 1 already asserted: nothing printed, one error line holding every fragment."""
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    for fragment in fragments:
        assert fragment in captured.err


def rewrite_without(path: Path, dropped: Sequence[str]) -> None:
    """Rewrite a CSV with some of its columns removed, rows kept."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = [c for c in (reader.fieldnames or []) if c not in dropped]
        rows = list(reader)
    write_csv(path, columns, rows)


@pytest.mark.parametrize("name, column", [
    (name, column) for name, columns in COLUMNS_OF.items() for column in columns
])
def test_an_input_lacking_a_column_exits_1_naming_the_file_and_the_column(
    inputs: dict[str, Path], derived: Path, capsys, name: str, column: str
):
    write_everything(inputs, derived)
    rewrite_without(inputs[name], [column])
    assert el.main([]) == 1
    assert_refused(capsys, f"{inputs[name]} lacks the column(s) {column}")


def test_every_column_an_input_lacks_is_named(inputs: dict[str, Path], derived: Path, capsys):
    write_everything(inputs, derived)
    rewrite_without(inputs["KEYPOINT_LABELS"], ["x", "y"])
    assert el.main([]) == 1
    assert_refused(capsys, f"{inputs['KEYPOINT_LABELS']} lacks the column(s) x, y")


def test_an_extra_column_is_not_refused(inputs: dict[str, Path], derived: Path):
    write_everything(inputs, derived)
    write_csv(inputs["RUN"], ("clip_id", "status", "set_contact"), [run("a", 202), run("b", 50)])
    assert el.main([]) == 0


def test_an_empty_label_file_lacks_every_column(inputs: dict[str, Path], derived: Path, capsys):
    write_everything(inputs, derived)
    inputs["CONTACT_LABELS"].write_text("", encoding="utf-8")
    assert el.main([]) == 1
    assert_refused(capsys, f"{inputs['CONTACT_LABELS']} lacks the column(s) {', '.join(CONTACT_COLUMNS)}")


@pytest.mark.parametrize("value", ["2", "true", "", " 1", "1.0"])
def test_a_visible_cell_other_than_0_or_1_exits_1_naming_the_file_item_and_joint(
    inputs: dict[str, Path], derived: Path, capsys, value: str
):
    write_everything(inputs, derived)
    rows = frame_labels(torso_labels(left_wrist=WRIST))
    rows[-1]["visible"] = value
    rows[-1]["item"] = "k42"
    write_csv(inputs["KEYPOINT_LABELS"], KEYPOINT_COLUMNS, rows)
    assert el.main([]) == 1
    assert_refused(capsys, f"{inputs['KEYPOINT_LABELS']}: k42 left_wrist has visible {value!r}, not 0 or 1")


def test_a_malformed_dataset_exits_1_naming_it(inputs: dict[str, Path], derived: Path, capsys):
    write_everything(inputs, derived)
    path = write_dataset(derived, CLIP, {"observations": []})
    assert el.main([]) == 1
    assert_refused(capsys, f"{path} is malformed: missing 'players'")


def test_no_output_file_is_written_when_the_inputs_are_unusable(inputs: dict[str, Path], derived: Path,
                                                               tmp_path: Path):
    write_everything(inputs, derived)
    inputs["RUN"].unlink()
    target = tmp_path / "summary.json"
    assert el.main(["--output", str(target)]) == 1
    assert not target.exists()


# ----------------------------------------------------------------------------
# The shipped labels
# ----------------------------------------------------------------------------


def read_shipped(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def test_the_shipped_keypoint_labels_are_as_the_page_writes_them():
    from tools.labelling import JOINTS

    columns, rows = read_shipped(SHIPPED_KEYPOINT_LABELS)
    assert tuple(columns) == KEYPOINT_COLUMNS
    assert rows
    with CLIPS_TABLE.open(newline="", encoding="utf-8") as handle:
        clips = {r["clip_id"] for r in csv.DictReader(handle)}
    for row in rows:
        where = f"{row['item']} {row['joint']}"
        assert row["joint"] in el.COCO, where
        assert row["joint"] in JOINTS, where
        assert row["kind"] in KINDS, where
        assert row["clip_id"] in clips, where
        int(row["frame"])
        assert row["visible"] in ("0", "1"), where
        if row["visible"] == "1":
            assert math.isfinite(float(row["x"])) and math.isfinite(float(row["y"])), where
        else:
            assert (row["x"], row["y"]) == ("", ""), where


def test_the_shipped_keypoint_labels_give_each_frame_one_item_and_no_joint_twice():
    _, rows = read_shipped(SHIPPED_KEYPOINT_LABELS)
    seen: dict[tuple[str, str], set[str]] = {}
    items: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        key = (row["clip_id"], row["frame"])
        assert row["joint"] not in seen.setdefault(key, set()), f"{key} {row['joint']} twice"
        seen[key].add(row["joint"])
        items.setdefault(key, set()).add(row["item"])
    assert all(len(v) == 1 for v in items.values())


def test_the_shipped_contact_labels_are_as_the_page_writes_them():
    columns, rows = read_shipped(SHIPPED_CONTACT_LABELS)
    assert tuple(columns) == CONTACT_COLUMNS
    assert rows
    with CLIPS_TABLE.open(newline="", encoding="utf-8") as handle:
        clips = {r["clip_id"] for r in csv.DictReader(handle)}
    for row in rows:
        assert row["clip_id"] in clips, row["item"]
        assert row["contact_frame"] == "" or int(row["contact_frame"]) >= 0, row["item"]
    assert len({r["clip_id"] for r in rows}) == len(rows)
