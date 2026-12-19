"""
Tests for ``tools/labelling.py``, the tool that builds the hand-labelling set.

What is checked here is the tool's own logic, from its module docstring: which
(clip, frame) pairs are keypoint candidates, how ``KEYPOINT_FRAMES`` are drawn
from them, which reviewed sets become contact clips and where their window of
``WINDOW_FRAMES`` sits, which box is the setter's, and what the page template
must hold for ``main`` to fill it and for the labels to download under the
names the docstring gives.

Every path the tool reads or writes is moved under ``tmp_path`` with
``monkeypatch``, so nothing reads ``data/`` and no video is opened (NFR-R8).
``main`` imports cv2 lazily; its tests put a stand-in module in
``sys.modules['cv2']`` that serves frames as objects carrying only a shape, so
no seam and no OpenCV is imported. The tool itself imports nothing beyond the
standard library, so importing it at the top of this file is safe.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import types
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

from src.config.loader import load_config
from src.dataset.schema import KEYPOINT_NAMES
from tools import labelling as lab
from tools.run_corpus import WIDTH_KEY

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"

# The reference footage's frame rate, measured by `python -m src.clip
# --count-frames` on rally_0001 (CONTEXT.md section 1: "30 fps"); every clip in
# the corpus is the same broadcast kind.
MEASURED_FPS = 30.0

# The docstring's "0.5 s" before the contact for the approach frame.
APPROACH_SECONDS = 0.5

# The docstring: "Decided by the developer 2026-12-19: 60 keypoint frames".
DEVELOPER_KEYPOINT_FRAMES = 60

BRAZIL = "usa-bra-vnl2026"
BULGARIA = "usa-bul-vnl2026"
OMAN = "jpn-oma-asia2026"

SETTER = 7
OTHER = 3
CONTACT = 200
BOX = {"x": 600.0, "y": 300.0, "width": 60.0, "height": 180.0}

RUN_COLUMNS = ("clip_id", "status", "set_contact", "setter_touched")
REVIEWED_COLUMNS = ("clip_id", "contact_frame")

SEEDS = range(300)
"""Enough seeds that every legal window offset turns up at least once."""


# ----------------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------------


def box_at(frame: int) -> dict[str, float]:
    """A box that differs from frame to frame, so a test can tell which was taken."""
    return {"x": float(frame), "y": 300.0, "width": 60.0, "height": 180.0}


def keypoints() -> list[dict[str, float]]:
    """Seventeen keypoints, as FR-32 writes them."""
    return [{"x": 1.0, "y": 2.0, "confidence": 0.9} for _ in KEYPOINT_NAMES]


def observation(frame: int, track: int, *, posed: bool, box: Optional[dict] = None) -> dict[str, Any]:
    """One observation; keypoints only when ``posed``."""
    entry: dict[str, Any] = {
        "frameIndex": frame,
        "trackId": track,
        "boundingBox": box if box is not None else box_at(frame),
        "courtPosition": {"x": 4.0, "y": 5.0},
    }
    if posed:
        entry["keypoints"] = keypoints()
    return entry


def write_dataset(
    derived: Path,
    clip: str,
    *,
    contact: Optional[int] = CONTACT,
    setters: Sequence[int] = (SETTER,),
    observations: Sequence[dict[str, Any]] = (),
    omit_contact: bool = False,
) -> Path:
    """Write ``derived/<clip>/dataset.json`` with only the fields the tool reads."""
    players = [{"trackId": t, "team": "NEAR", "slot": None, "role": "SETTER"} for t in setters]
    players.append({"trackId": OTHER, "team": "NEAR", "slot": None, "role": "UNKNOWN"})
    data: dict[str, Any] = {"players": players, "observations": list(observations)}
    if not omit_contact:
        data["setContact"] = contact
    path = derived / clip / "dataset.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def posed_both(contact: int = CONTACT) -> list[dict[str, Any]]:
    """The setter posed at the contact and at the approach frame."""
    return [
        observation(contact, SETTER, posed=True),
        observation(contact - lab.APPROACH_OFFSET, SETTER, posed=True),
    ]


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    """Write a CSV with a header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def run_row(clip: str, contact: object, touched: str = "True") -> dict[str, Any]:
    """A corpus_run.csv row."""
    return {"clip_id": clip, "status": "ok", "set_contact": contact, "setter_touched": touched}


def candidate(match: str, rally: int, kind: str, contact: int = CONTACT) -> dict[str, Any]:
    """A keypoint candidate as ``keypoint_candidates`` returns one."""
    frame = contact if kind == "contact" else contact - lab.APPROACH_OFFSET
    return {"clip": f"{match}/rally_{rally:04d}", "frame": frame, "kind": kind, "box": box_at(frame)}


def pool(match: str, contacts: int, approaches: int, first: int = 1) -> list[dict[str, Any]]:
    """``contacts`` contact candidates and ``approaches`` approach ones, from distinct clips."""
    found = [candidate(match, first + n, "contact") for n in range(contacts)]
    found += [candidate(match, first + n, "approach") for n in range(approaches)]
    return found


def key(item: dict[str, Any]) -> tuple[str, int]:
    """What identifies a chosen frame."""
    return item["clip"], item["frame"]


@pytest.fixture
def paths(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    """Every path the tool touches, moved under ``tmp_path``."""
    places = {
        "ROOT": tmp_path,
        "DERIVED": tmp_path / "derived",
        "MATCHES": tmp_path / "matches",
        "REVIEWED": tmp_path / "corpus" / "reviewed_features.csv",
        "RUN": tmp_path / "derived" / "corpus_run.csv",
        "OUT": tmp_path / "derived" / "labelling",
    }
    places["DERIVED"].mkdir(parents=True)
    for name, value in places.items():
        monkeypatch.setattr(lab, name, value)
    return places


def contact_inputs(
    paths: dict[str, Path],
    review: object,
    automatic: object,
    *,
    touched: str = "True",
    clip: str = f"{BRAZIL}/rally_0001",
    observations: Optional[Sequence[dict[str, Any]]] = None,
    setters: Sequence[int] = (SETTER,),
) -> None:
    """One reviewed row, its corpus_run row and its dataset."""
    write_csv(paths["REVIEWED"], REVIEWED_COLUMNS, [{"clip_id": clip, "contact_frame": review}])
    write_csv(paths["RUN"], RUN_COLUMNS, [run_row(clip, automatic, touched)])
    if observations is None:
        frames = [f for f in (review, automatic) if f != ""]
        observations = [observation(int(f), SETTER, posed=False) for f in frames]
    write_dataset(paths["DERIVED"], clip, setters=setters, observations=observations)


def window(clip: dict[str, Any]) -> range:
    """The frames a contact clip shows."""
    return range(clip["start"], clip["start"] + lab.WINDOW_FRAMES)


def interior(clip: dict[str, Any]) -> range:
    """The window without its first and last frame."""
    return range(clip["start"] + 1, clip["start"] + lab.WINDOW_FRAMES - 1)


# ----------------------------------------------------------------------------
# The constants' claims
# ----------------------------------------------------------------------------


def test_the_approach_frame_is_half_a_second_before_contact_at_the_footage_rate():
    assert lab.APPROACH_OFFSET / MEASURED_FPS == pytest.approx(APPROACH_SECONDS)


def test_sixty_keypoint_frames_are_drawn_as_the_developer_decided():
    assert lab.KEYPOINT_FRAMES == DEVELOPER_KEYPOINT_FRAMES


def test_the_analysis_width_is_the_one_the_runner_shrinks_frames_to():
    # The manifest maps a click back to the frame at the analysis size; that
    # size is the runner's, read from config. Shares no input with the tool.
    assert lab.MAX_WIDTH == load_config(DEFAULT_CONFIG).get(WIDTH_KEY)


def test_every_labelled_joint_is_a_keypoint_fr32_writes():
    assert set(lab.JOINTS) <= set(KEYPOINT_NAMES)


def test_the_joints_include_both_shoulders_and_both_hips_for_the_torso_length():
    # The scoring rule: 20% of shoulder midpoint to hip midpoint, from the labels.
    for joint in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
        assert joint in lab.JOINTS


# ----------------------------------------------------------------------------
# The page template
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("placeholder", ["__MANIFEST__", "__JOINTS__"])
def test_the_page_holds_each_placeholder_exactly_once(placeholder):
    assert lab.PAGE.count(placeholder) == 1


@pytest.mark.parametrize("name", ["keypoint_labels.csv", "contact_labels.csv"])
def test_the_page_downloads_the_labels_under_the_names_the_docstring_gives(name):
    assert f'download("{name}"' in lab.PAGE


# ----------------------------------------------------------------------------
# keypoint_candidates
# ----------------------------------------------------------------------------


def test_a_clip_offers_its_contact_and_its_approach_frame(paths):
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001", observations=posed_both())

    found = lab.keypoint_candidates()

    assert sorted((c["kind"], c["frame"]) for c in found) == [
        ("approach", CONTACT - lab.APPROACH_OFFSET),
        ("contact", CONTACT),
    ]
    assert {c["clip"] for c in found} == {f"{BRAZIL}/rally_0001"}


def test_both_usa_matches_offer_candidates_and_japan_oman_offers_none(paths):
    for match in (BRAZIL, BULGARIA, OMAN):
        write_dataset(paths["DERIVED"], f"{match}/rally_0001", observations=posed_both())

    matches = {c["clip"].split("/")[0] for c in lab.keypoint_candidates()}

    assert matches == {BRAZIL, BULGARIA}


@pytest.mark.parametrize("omit", [True, False], ids=["absent", "null"])
def test_a_clip_without_a_set_contact_offers_nothing(paths, omit):
    write_dataset(
        paths["DERIVED"], f"{BRAZIL}/rally_0001", contact=None, omit_contact=omit, observations=posed_both()
    )

    assert lab.keypoint_candidates() == []


@pytest.mark.parametrize("setters", [(), (SETTER, 9)], ids=["no setter", "two setters"])
def test_a_clip_without_exactly_one_setter_offers_nothing(paths, setters):
    observations = posed_both() + [observation(CONTACT, 9, posed=True)]
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001", setters=setters, observations=observations)

    assert lab.keypoint_candidates() == []


def test_frames_other_than_contact_and_approach_are_not_offered(paths):
    near_misses = [CONTACT - 1, CONTACT + 1, CONTACT - lab.APPROACH_OFFSET - 1, CONTACT - lab.APPROACH_OFFSET + 1]
    write_dataset(
        paths["DERIVED"], f"{BRAZIL}/rally_0001",
        observations=[observation(f, SETTER, posed=True) for f in near_misses],
    )

    assert lab.keypoint_candidates() == []


def test_a_frame_where_only_another_player_has_keypoints_is_not_offered(paths):
    write_dataset(
        paths["DERIVED"], f"{BRAZIL}/rally_0001",
        observations=[
            observation(CONTACT, SETTER, posed=False),
            observation(CONTACT, OTHER, posed=True),
            observation(CONTACT - lab.APPROACH_OFFSET, OTHER, posed=True),
        ],
    )

    assert lab.keypoint_candidates() == []


@pytest.mark.parametrize("empty", [None, []], ids=["null", "empty list"])
def test_a_setter_observation_with_empty_keypoints_is_not_offered(paths, empty):
    unposed = observation(CONTACT, SETTER, posed=False)
    unposed["keypoints"] = empty
    write_dataset(
        paths["DERIVED"], f"{BRAZIL}/rally_0001",
        observations=[unposed, observation(CONTACT - lab.APPROACH_OFFSET, SETTER, posed=True)],
    )

    assert [c["kind"] for c in lab.keypoint_candidates()] == ["approach"]


def test_a_candidate_carries_the_setters_box_at_its_own_frame(paths):
    contact_box = {"x": 11.0, "y": 22.0, "width": 33.0, "height": 44.0}
    approach_box = {"x": 55.0, "y": 66.0, "width": 77.0, "height": 88.0}
    write_dataset(
        paths["DERIVED"], f"{BRAZIL}/rally_0001",
        observations=[
            observation(CONTACT, OTHER, posed=True, box={"x": 1.0, "y": 1.0, "width": 1.0, "height": 1.0}),
            observation(CONTACT, SETTER, posed=True, box=contact_box),
            observation(CONTACT - lab.APPROACH_OFFSET, SETTER, posed=True, box=approach_box),
        ],
    )

    boxes = {c["kind"]: c["box"] for c in lab.keypoint_candidates()}

    assert boxes == {"contact": contact_box, "approach": approach_box}


def test_candidates_from_several_clips_name_each_clip_by_match_and_rally(paths):
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001", observations=posed_both())
    write_dataset(paths["DERIVED"], f"{BULGARIA}/rally_0042", observations=posed_both(150), contact=150)

    clips = {(c["clip"], c["frame"]) for c in lab.keypoint_candidates()}

    assert clips == {
        (f"{BRAZIL}/rally_0001", CONTACT),
        (f"{BRAZIL}/rally_0001", CONTACT - lab.APPROACH_OFFSET),
        (f"{BULGARIA}/rally_0042", 150),
        (f"{BULGARIA}/rally_0042", 150 - lab.APPROACH_OFFSET),
    }


# ----------------------------------------------------------------------------
# choose_keypoint_frames
# ----------------------------------------------------------------------------


def test_the_frames_are_split_evenly_between_two_matches_and_between_kinds():
    candidates = pool(BRAZIL, 40, 40) + pool(BULGARIA, 40, 40)

    chosen = lab.choose_keypoint_frames(candidates, random.Random(lab.SEED))

    assert len(chosen) == lab.KEYPOINT_FRAMES
    per_match = lab.KEYPOINT_FRAMES // 2
    for match in (BRAZIL, BULGARIA):
        mine = [c for c in chosen if c["clip"].startswith(match + "/")]
        assert len(mine) == per_match
        for kind in ("contact", "approach"):
            assert sum(c["kind"] == kind for c in mine) == per_match // 2


def test_three_matches_share_the_frames_evenly():
    candidates = pool(BRAZIL, 30, 30) + pool(BULGARIA, 30, 30) + pool(OMAN, 30, 30)

    chosen = lab.choose_keypoint_frames(candidates, random.Random(lab.SEED))

    for match in (BRAZIL, BULGARIA, OMAN):
        assert sum(c["clip"].startswith(match + "/") for c in chosen) == lab.KEYPOINT_FRAMES // 3


def test_a_kind_that_runs_short_is_filled_from_the_other_kind():
    per_match = lab.KEYPOINT_FRAMES // 2
    short = per_match // 2 - 5
    candidates = pool(BRAZIL, 40, short) + pool(BULGARIA, 40, 40)

    chosen = lab.choose_keypoint_frames(candidates, random.Random(lab.SEED))

    brazil = [c for c in chosen if c["clip"].startswith(BRAZIL + "/")]
    assert len(brazil) == per_match
    assert sum(c["kind"] == "approach" for c in brazil) == short
    assert sum(c["kind"] == "contact" for c in brazil) == per_match - short


def test_a_match_with_too_few_candidates_gives_all_it_has_and_the_other_match_its_half():
    per_match = lab.KEYPOINT_FRAMES // 2
    candidates = pool(BRAZIL, 4, 3) + pool(BULGARIA, 40, 40)

    chosen = lab.choose_keypoint_frames(candidates, random.Random(lab.SEED))

    assert sum(c["clip"].startswith(BRAZIL + "/") for c in chosen) == 7
    assert sum(c["clip"].startswith(BULGARIA + "/") for c in chosen) == per_match


def test_the_draw_is_the_same_for_the_same_seed():
    candidates = pool(BRAZIL, 40, 40) + pool(BULGARIA, 40, 40)

    first = lab.choose_keypoint_frames(candidates, random.Random(lab.SEED))
    second = lab.choose_keypoint_frames(list(candidates), random.Random(lab.SEED))

    assert [key(c) for c in first] == [key(c) for c in second]


def test_the_draw_depends_on_the_seed():
    # Guards the determinism test: a draw that ignored the generator would pass it.
    candidates = pool(BRAZIL, 40, 40) + pool(BULGARIA, 40, 40)

    draws = {
        tuple(key(c) for c in lab.choose_keypoint_frames(candidates, random.Random(seed)))
        for seed in range(5)
    }

    assert len(draws) > 1


def test_the_chosen_frames_are_sorted_by_clip_then_frame():
    candidates = pool(BRAZIL, 40, 40) + pool(BULGARIA, 40, 40)
    random.Random(1).shuffle(candidates)

    chosen = lab.choose_keypoint_frames(candidates, random.Random(lab.SEED))

    assert [key(c) for c in chosen] == sorted(key(c) for c in chosen)


def test_no_candidates_draw_no_frames():
    assert lab.choose_keypoint_frames([], random.Random(lab.SEED)) == []


@pytest.mark.parametrize("approaches", [0, 3, 40])
def test_no_frame_is_chosen_twice_and_every_one_is_a_candidate(approaches):
    candidates = pool(BRAZIL, 40, approaches) + pool(BULGARIA, 40, approaches)

    chosen = lab.choose_keypoint_frames(candidates, random.Random(lab.SEED))

    keys = [key(c) for c in chosen]
    assert len(keys) == len(set(keys))
    assert set(keys) <= {key(c) for c in candidates}


# ----------------------------------------------------------------------------
# contact_clips
# ----------------------------------------------------------------------------


def test_a_reviewed_set_fr30_also_found_becomes_a_contact_clip_with_the_setters_box(paths):
    contact_inputs(paths, CONTACT + 2, CONTACT)

    clips = lab.contact_clips(random.Random(lab.SEED))

    assert [c["clip"] for c in clips] == [f"{BRAZIL}/rally_0001"]
    assert clips[0]["box"] == box_at(CONTACT + 2)


@pytest.mark.parametrize("touched", ["False", ""], ids=["no setter contact", "unresolved"])
def test_a_set_fr30_did_not_find_is_not_a_contact_clip(paths, touched):
    contact_inputs(paths, CONTACT, "" if touched == "" else CONTACT, touched=touched)

    assert lab.contact_clips(random.Random(lab.SEED)) == []


def test_a_reviewed_row_without_a_contact_frame_is_not_a_contact_clip(paths):
    contact_inputs(paths, "", CONTACT)

    assert lab.contact_clips(random.Random(lab.SEED)) == []


def test_a_reviewed_clip_missing_from_the_run_is_not_a_contact_clip(paths):
    contact_inputs(paths, CONTACT, CONTACT)
    write_csv(paths["RUN"], RUN_COLUMNS, [run_row(f"{BRAZIL}/rally_0999", CONTACT)])

    assert lab.contact_clips(random.Random(lab.SEED)) == []


def test_only_the_qualifying_rows_of_a_mixed_review_become_clips(paths):
    rows = {
        f"{BRAZIL}/rally_0001": (CONTACT, CONTACT, "True"),
        f"{BRAZIL}/rally_0002": (CONTACT, CONTACT, "False"),
        f"{BRAZIL}/rally_0003": ("", CONTACT, "True"),
        f"{BULGARIA}/rally_0004": (CONTACT + 3, CONTACT, "True"),
    }
    write_csv(paths["REVIEWED"], REVIEWED_COLUMNS,
              [{"clip_id": c, "contact_frame": r} for c, (r, _, _) in rows.items()])
    write_csv(paths["RUN"], RUN_COLUMNS, [run_row(c, a, t) for c, (_, a, t) in rows.items()])
    for clip in rows:
        write_dataset(paths["DERIVED"], clip, observations=[observation(CONTACT, SETTER, posed=False)])

    clips = lab.contact_clips(random.Random(lab.SEED))

    assert sorted(c["clip"] for c in clips) == [f"{BRAZIL}/rally_0001", f"{BULGARIA}/rally_0004"]


@pytest.mark.parametrize("gap", range(0, lab.WINDOW_FRAMES - 2))
@pytest.mark.parametrize("later", ["review", "automatic"])
def test_a_close_pair_of_answers_both_lie_inside_the_window_off_its_ends(paths, gap, later):
    review, automatic = (CONTACT + gap, CONTACT) if later == "review" else (CONTACT, CONTACT + gap)
    contact_inputs(paths, review, automatic)

    for seed in range(40):
        (clip,) = lab.contact_clips(random.Random(seed))
        assert review in interior(clip)
        assert automatic in interior(clip)


@pytest.mark.parametrize("later", ["review", "automatic"])
def test_answers_window_frames_minus_two_apart_constrain_the_window_by_the_reviewed_frame_alone(paths, later):
    gap = lab.WINDOW_FRAMES - 2
    review, automatic = (CONTACT + gap, CONTACT) if later == "review" else (CONTACT, CONTACT + gap)
    contact_inputs(paths, review, automatic)

    starts = {lab.contact_clips(random.Random(seed))[0]["start"] for seed in SEEDS}

    # Every start holding the reviewed frame off the ends is drawn, whether or
    # not FR-30's frame is then inside: only the reviewed frame is held.
    assert starts == {review - offset for offset in range(1, lab.WINDOW_FRAMES - 1)}


@pytest.mark.parametrize("gap", [lab.WINDOW_FRAMES - 1, lab.WINDOW_FRAMES, 3 * lab.WINDOW_FRAMES])
@pytest.mark.parametrize("later", ["review", "automatic"])
def test_a_distant_pair_holds_only_the_reviewed_frame(paths, gap, later):
    review, automatic = (CONTACT + gap, CONTACT) if later == "review" else (CONTACT, CONTACT + gap)
    contact_inputs(paths, review, automatic)

    for seed in range(40):
        (clip,) = lab.contact_clips(random.Random(seed))
        assert review in interior(clip)
        assert automatic not in window(clip)


def test_the_reviewed_frame_is_never_on_the_windows_first_or_last_frame_and_not_pinned_anywhere(paths):
    contact_inputs(paths, CONTACT, CONTACT)

    offsets = set()
    for seed in SEEDS:
        (clip,) = lab.contact_clips(random.Random(seed))
        offsets.add(CONTACT - clip["start"])

    # Every interior offset turns up, so the answer's place gives nothing away,
    # and neither end ever does.
    assert offsets == set(range(1, lab.WINDOW_FRAMES - 1))


def test_a_window_that_would_start_before_frame_zero_starts_at_zero(paths):
    early = 5
    contact_inputs(paths, early, early)

    starts = [lab.contact_clips(random.Random(seed))[0]["start"] for seed in SEEDS]

    assert min(starts) == 0
    assert all(start >= 0 for start in starts)
    assert all(early in range(start, start + lab.WINDOW_FRAMES) for start in starts)


def test_a_reviewed_clip_with_no_dataset_file_is_skipped_and_the_others_kept(paths):
    good, missing = f"{BRAZIL}/rally_0001", f"{BRAZIL}/rally_0002"
    write_csv(paths["REVIEWED"], REVIEWED_COLUMNS,
              [{"clip_id": missing, "contact_frame": CONTACT}, {"clip_id": good, "contact_frame": CONTACT}])
    write_csv(paths["RUN"], RUN_COLUMNS, [run_row(missing, CONTACT), run_row(good, CONTACT)])
    write_dataset(paths["DERIVED"], good, observations=[observation(CONTACT, SETTER, posed=False)])

    clips = lab.contact_clips(random.Random(lab.SEED))

    assert [c["clip"] for c in clips] == [good]


def test_the_window_start_is_drawn_from_the_generator_given(paths):
    contact_inputs(paths, CONTACT, CONTACT)

    first = lab.contact_clips(random.Random(lab.SEED))
    second = lab.contact_clips(random.Random(lab.SEED))

    assert first == second


def test_the_box_is_taken_at_the_reviewed_frame_not_fr30s(paths):
    review, automatic = CONTACT + 10, CONTACT
    contact_inputs(
        paths, review, automatic,
        observations=[observation(review, SETTER, posed=False), observation(automatic, SETTER, posed=False)],
    )

    (clip,) = lab.contact_clips(random.Random(lab.SEED))

    assert clip["box"] == box_at(review)


@pytest.mark.parametrize("setters", [(), (SETTER, 9)], ids=["no setter", "two setters"])
def test_a_clip_without_a_setter_box_is_skipped_and_the_others_kept(paths, setters):
    good, bad = f"{BRAZIL}/rally_0001", f"{BRAZIL}/rally_0002"
    write_csv(paths["REVIEWED"], REVIEWED_COLUMNS,
              [{"clip_id": bad, "contact_frame": CONTACT}, {"clip_id": good, "contact_frame": CONTACT}])
    write_csv(paths["RUN"], RUN_COLUMNS, [run_row(bad, CONTACT), run_row(good, CONTACT)])
    write_dataset(paths["DERIVED"], bad, setters=setters, observations=[observation(CONTACT, SETTER, posed=False)])
    write_dataset(paths["DERIVED"], good, observations=[observation(CONTACT, SETTER, posed=False)])

    clips = lab.contact_clips(random.Random(lab.SEED))

    assert [c["clip"] for c in clips] == [good]


# ----------------------------------------------------------------------------
# setter_box
# ----------------------------------------------------------------------------


def test_the_setters_box_at_the_frame_itself_is_returned(paths):
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001", observations=[
        observation(f, SETTER, posed=False) for f in (CONTACT - 1, CONTACT, CONTACT + 1)
    ] + [observation(CONTACT, OTHER, posed=False, box={"x": 1.0, "y": 1.0, "width": 1.0, "height": 1.0})])

    assert lab.setter_box(f"{BRAZIL}/rally_0001", CONTACT) == box_at(CONTACT)


@pytest.mark.parametrize("seen, nearest", [
    ((CONTACT - 5, CONTACT + 2), CONTACT + 2),
    ((CONTACT - 2, CONTACT + 5), CONTACT - 2),
    ((CONTACT + 9,), CONTACT + 9),
])
def test_the_nearest_setter_observation_is_taken(paths, seen, nearest):
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001", observations=[
        observation(f, SETTER, posed=False) for f in seen
    ] + [observation(CONTACT, OTHER, posed=False)])

    assert lab.setter_box(f"{BRAZIL}/rally_0001", CONTACT) == box_at(nearest)


@pytest.mark.parametrize("order", ["earlier first", "later first"])
def test_a_tie_goes_to_the_earlier_frame(paths, order):
    frames = [CONTACT - 3, CONTACT + 3]
    if order == "later first":
        frames.reverse()
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001",
                  observations=[observation(f, SETTER, posed=False) for f in frames])

    assert lab.setter_box(f"{BRAZIL}/rally_0001", CONTACT) == box_at(CONTACT - 3)


@pytest.mark.parametrize("setters", [(), (SETTER, 9)], ids=["no setter", "two setters"])
def test_no_box_without_exactly_one_setter(paths, setters):
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001", setters=setters,
                  observations=[observation(CONTACT, SETTER, posed=False), observation(CONTACT, 9, posed=False)])

    assert lab.setter_box(f"{BRAZIL}/rally_0001", CONTACT) is None


def test_no_box_when_the_clip_has_no_dataset_file(paths):
    assert lab.setter_box(f"{BRAZIL}/rally_0001", CONTACT) is None


def test_no_box_when_the_setter_was_never_observed(paths):
    write_dataset(paths["DERIVED"], f"{BRAZIL}/rally_0001",
                  observations=[observation(CONTACT, OTHER, posed=False)])

    assert lab.setter_box(f"{BRAZIL}/rally_0001", CONTACT) is None


# ----------------------------------------------------------------------------
# main, with a stand-in cv2
# ----------------------------------------------------------------------------


class FakeImage:
    """A frame with only a shape; slicing it crops, as an array's does."""

    def __init__(self, width: int, height: int, *, origin: tuple[int, int] = (0, 0), source: Any = None):
        self.shape = (height, width, 3)
        self.origin = origin
        self.source = source

    def copy(self) -> "FakeImage":
        return FakeImage(self.shape[1], self.shape[0], origin=self.origin, source=self)

    def __getitem__(self, index: tuple[slice, slice]) -> "FakeImage":
        rows, columns = index
        height, width = self.shape[:2]
        y0, y1 = max(0, rows.start), min(height, rows.stop)
        x0, x1 = max(0, columns.start), min(width, columns.stop)
        return FakeImage(x1 - x0, y1 - y0, origin=(x0, y0), source=self)


def fake_cv2(frames_by_file: dict[str, tuple[int, int, int]]) -> tuple[types.ModuleType, dict[str, list]]:
    """A stand-in cv2 serving ``count`` frames of ``width`` x ``height`` per file name."""
    log: dict[str, list] = {"rectangles": [], "resized": [], "written": [], "reads": []}
    module = types.ModuleType("cv2")
    module.INTER_AREA, module.INTER_CUBIC, module.IMWRITE_JPEG_QUALITY = "area", "cubic", "quality"

    class VideoCapture:
        def __init__(self, path: str) -> None:
            self.count, self.width, self.height = frames_by_file.get(Path(path).name, (0, 0, 0))
            self.index = 0

        def read(self):
            if self.index >= self.count:
                return False, None
            self.index += 1
            log["reads"].append(self.index - 1)
            return True, FakeImage(self.width, self.height)

        def release(self) -> None:
            pass

    def resize(image, size, interpolation=None):
        log["resized"].append((image, size, interpolation))
        return FakeImage(size[0], size[1], source=image)

    def rectangle(image, start, end, colour, thickness):
        log["rectangles"].append((image, start, end, colour, thickness))

    def imwrite(path, image, params):
        log["written"].append((Path(path).name, image))
        return True

    module.VideoCapture, module.resize, module.rectangle, module.imwrite = VideoCapture, resize, rectangle, imwrite
    return module, log


def read_manifest(page: str) -> dict[str, Any]:
    """The manifest ``main`` wrote into the page."""
    start = page.index("const M = ") + len("const M = ")
    manifest, _ = json.JSONDecoder().raw_decode(page[start:])
    return manifest


def main_inputs(paths: dict[str, Path], *, box: dict[str, float] = BOX) -> str:
    """One Brazil clip with both keypoint frames posed and a reviewed contact."""
    clip = f"{BRAZIL}/rally_0001"
    observations = [observation(f, SETTER, posed=False, box=box) for f in range(CONTACT - 40, CONTACT + 40)]
    for o in observations:
        if o["frameIndex"] in (CONTACT, CONTACT - lab.APPROACH_OFFSET):
            o["keypoints"] = keypoints()
    write_dataset(paths["DERIVED"], clip, observations=observations)
    write_csv(paths["REVIEWED"], REVIEWED_COLUMNS, [{"clip_id": clip, "contact_frame": CONTACT + 1}])
    write_csv(paths["RUN"], RUN_COLUMNS, [run_row(clip, CONTACT)])
    return clip


def run_main(monkeypatch, frames_by_file):
    module, log = fake_cv2(frames_by_file)
    monkeypatch.setitem(sys.modules, "cv2", module)
    code = lab.main()
    return code, log


def test_main_fills_the_page_with_the_manifest_and_the_joints(paths, monkeypatch, capsys):
    main_inputs(paths)

    code, _ = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT + 80, 1280, 720)})

    page = (paths["OUT"] / "index.html").read_text(encoding="utf-8")
    assert code == 0
    assert "__MANIFEST__" not in page and "__JOINTS__" not in page
    assert f"JOINTS = {json.dumps(lab.JOINTS)}" in page
    manifest = read_manifest(page)
    assert len(manifest["keypoints"]) == 2 and len(manifest["contacts"]) == 1
    assert "wrote 2 keypoint frames and 1 contact clips" in capsys.readouterr().out


def test_a_keypoint_crops_origin_and_scale_map_the_setters_box_back_to_the_frame(paths, monkeypatch):
    main_inputs(paths)

    _, log = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT + 80, 1280, 720)})

    manifest = read_manifest((paths["OUT"] / "index.html").read_text(encoding="utf-8"))
    written = dict(log["written"])
    for item in manifest["keypoints"]:
        shown = written[Path(item["image"]).name]
        assert shown.shape[0] == lab.DISPLAY_HEIGHT
        margin = lab.CROP_MARGIN * BOX["height"] * item["scale"]
        # The box's corners, mapped from frame pixels to the displayed crop,
        # sit the margin inside it on every side (to a pixel of truncation).
        left = (BOX["x"] - item["x0"]) * item["scale"]
        top = (BOX["y"] - item["y0"]) * item["scale"]
        right = (BOX["x"] + BOX["width"] - item["x0"]) * item["scale"]
        bottom = (BOX["y"] + BOX["height"] - item["y0"]) * item["scale"]
        assert left == pytest.approx(margin, abs=item["scale"])
        assert top == pytest.approx(margin, abs=item["scale"])
        assert shown.shape[1] - right == pytest.approx(margin, abs=item["scale"])
        assert shown.shape[0] - bottom == pytest.approx(margin, abs=item["scale"])


def test_keypoint_crops_outline_fr5s_box_thinly_and_contact_crops_outline_nothing(paths, monkeypatch):
    main_inputs(paths)

    _, log = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT + 80, 1280, 720)})

    assert len(log["rectangles"]) == 2
    for _, start, end, _, thickness in log["rectangles"]:
        assert start == (round(BOX["x"]), round(BOX["y"]))
        assert end == (round(BOX["x"] + BOX["width"]), round(BOX["y"] + BOX["height"]))
        assert thickness == 1


def test_a_contact_clip_shows_its_whole_window_as_squares_raised_above_the_box(paths, monkeypatch):
    main_inputs(paths)

    _, log = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT + 80, 1280, 720)})

    manifest = read_manifest((paths["OUT"] / "index.html").read_text(encoding="utf-8"))
    (entry,) = manifest["contacts"]
    assert len(entry["images"]) == lab.WINDOW_FRAMES
    assert entry["start"] + 1 <= CONTACT + 1 <= entry["start"] + lab.WINDOW_FRAMES - 2
    written = dict(log["written"])
    side = lab.CONTACT_SQUARE * BOX["height"]
    for name in entry["images"]:
        crop = written[Path(name).name].source
        height, width = crop.shape[:2]
        assert width == pytest.approx(side, abs=1)
        assert height == pytest.approx(side, abs=1)
        centre_y = crop.origin[1] + height / 2
        box_centre_y = BOX["y"] + BOX["height"] / 2
        assert box_centre_y - centre_y == pytest.approx(lab.CONTACT_RAISE * BOX["height"], abs=1)
        assert written[Path(name).name].shape[0] == lab.DISPLAY_HEIGHT


def test_wide_frames_are_shrunk_to_the_analysis_width_before_cropping(paths, monkeypatch):
    main_inputs(paths)

    _, log = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT + 80, 1920, 1080)})

    outlined = [image for image, *_ in log["rectangles"]]
    assert outlined and all(image.shape[1] == lab.MAX_WIDTH for image in outlined)
    assert all(image.shape[0] == round(1080 * lab.MAX_WIDTH / 1920) for image in outlined)


def test_frames_are_read_only_as_far_as_the_last_one_needed(paths, monkeypatch):
    main_inputs(paths)

    _, log = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT + 400, 1280, 720)})

    manifest = read_manifest((paths["OUT"] / "index.html").read_text(encoding="utf-8"))
    last = max(
        [i["frame"] for i in manifest["keypoints"]]
        + [c["start"] + lab.WINDOW_FRAMES - 1 for c in manifest["contacts"]]
    )
    assert max(log["reads"]) == last


def test_a_keypoint_frame_past_the_clips_end_is_left_out_of_the_manifest(paths, monkeypatch):
    main_inputs(paths)

    # The clip ends after the approach frame and before the contact.
    _, _ = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT, 1280, 720)})

    manifest = read_manifest((paths["OUT"] / "index.html").read_text(encoding="utf-8"))
    assert [i["kind"] for i in manifest["keypoints"]] == ["approach"]


def test_a_contact_clip_whose_frames_run_out_keeps_the_frames_it_has(paths, monkeypatch):
    main_inputs(paths)
    # The clip's last frame is CONTACT + 1, the reviewed frame; every window
    # holding it off its ends runs past it.
    count = CONTACT + 2

    _, _ = run_main(monkeypatch, {"rally_0001.mp4": (count, 1280, 720)})

    manifest = read_manifest((paths["OUT"] / "index.html").read_text(encoding="utf-8"))
    (entry,) = manifest["contacts"]
    assert 0 < len(entry["images"]) < lab.WINDOW_FRAMES
    assert len(entry["images"]) == count - entry["start"]


def test_a_contact_clip_left_with_no_frames_is_not_written(paths, monkeypatch):
    main_inputs(paths)
    # The clip ends long before any window that holds the reviewed frame.
    _, _ = run_main(monkeypatch, {"rally_0001.mp4": (CONTACT - lab.WINDOW_FRAMES, 1280, 720)})

    manifest = read_manifest((paths["OUT"] / "index.html").read_text(encoding="utf-8"))
    assert manifest["contacts"] == []
